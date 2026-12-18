"""Hardened Docker/host sandbox execution, stream telemetry parsing, and single-case runner."""
from __future__ import annotations

import hashlib
import json
import os
import re
import signal
import subprocess
import time
from collections import Counter
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from bench_runner.static_judge import (
    CLAUDE_BIN,
    DEFAULT_PLAYWRIGHT_BROWSERS_DIR,
    DEFAULT_SANDBOX_IMAGE,
    NODE_BIN,
    NODE_ROOT,
    PROJECT,
    RENDER_BLENDER_PY,
    RENDER_THREEJS_CJS,
    _facade,
    _resolve_blender_path,
    judge_single_case,
    judge_single_case_active,
    resolve_effective_judge_mode,
)


def parse_claude_stream_telemetry(stream_path: Path) -> dict[str, Any]:
    turns = 0
    seen_msg_ids: set[str] = set()
    tool_counts: Counter[str] = Counter()
    read_image_count, render_runs = 0, 0
    usage: Counter[str] = Counter()
    stop_reason, is_error, num_turns_reported, total_cost_usd = None, None, None, None

    if not stream_path.is_file():
        return {
            "turns": 0, "tool_calls_total": 0, "write_count": 0, "edit_count": 0,
            "bash_count": 0, "read_count": 0, "read_image_count": 0, "render_runs": 0,
            "did_visual_refinement": False, "input_tokens": 0, "output_tokens": 0,
            "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0,
            "stop_reason": None, "is_error": True,
        }

    for raw in stream_path.read_text(encoding="utf-8", errors="replace").splitlines():
        ln = raw.strip()
        if not ln:
            continue
        try:
            ev = json.loads(ln)
        except json.JSONDecodeError:
            continue
        et = ev.get("type")
        if et == "assistant":
            msg = ev.get("message") if isinstance(ev.get("message"), dict) else {}
            mid = msg.get("id")
            if isinstance(mid, str) and mid:
                if mid not in seen_msg_ids:
                    seen_msg_ids.add(mid)
                    turns += 1
            else:
                turns += 1
            for blk in (msg.get("content") if isinstance(msg.get("content"), list) else []):
                if not isinstance(blk, dict) or blk.get("type") != "tool_use":
                    continue
                name = str(blk.get("name") or "")
                tool_counts[name] += 1
                inp = blk.get("input") if isinstance(blk.get("input"), dict) else {}
                if name == "Read":
                    fp = str(inp.get("file_path") or inp.get("path") or "")
                    if fp.lower().endswith((".png", ".jpg", ".jpeg", ".webp")):
                        read_image_count += 1
                elif name == "Bash" and "render.sh" in str(inp.get("command") or ""):
                    render_runs += 1
        elif et == "result":
            is_error = ev.get("is_error")
            stop_reason = ev.get("subtype") or ev.get("stop_reason")
            num_turns_reported = ev.get("num_turns")
            total_cost_usd = ev.get("total_cost_usd")
            u = ev.get("usage")
            if isinstance(u, dict):
                for k in ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"):
                    if isinstance(u.get(k), (int, float)):
                        usage[k] = int(u[k])

    return {
        "turns": int(num_turns_reported) if isinstance(num_turns_reported, int) and num_turns_reported > 0 else turns,
        "tool_calls_total": sum(tool_counts.values()),
        "write_count": tool_counts["Write"],
        "edit_count": tool_counts["Edit"],
        "bash_count": tool_counts["Bash"],
        "read_count": tool_counts["Read"],
        "read_image_count": read_image_count,
        "render_runs": render_runs,
        "did_visual_refinement": bool(read_image_count >= 1 and (tool_counts["Edit"] >= 1 or tool_counts["Write"] >= 2)),
        "input_tokens": int(usage["input_tokens"]),
        "output_tokens": int(usage["output_tokens"]),
        "cache_read_input_tokens": int(usage["cache_read_input_tokens"]),
        "cache_creation_input_tokens": int(usage["cache_creation_input_tokens"]),
        "stop_reason": stop_reason,
        "is_error": is_error,
        "total_cost_usd": total_cost_usd,
    }


def build_task_prompt(case: dict[str, Any], ws: Path, blender_ver_label: str) -> str:
    if case["track"] == "threejs":
        return (
            f"Workspace: `{ws}`.\n"
            f"Task ({case['tier']} · Three.js r180): {case['prompt']}\n\n"
            "Strict, efficient multi-turn visual workflow (do NOT waste turns inspecting external scripts or staging split files in /tmp):\n"
            "1. Immediately in your FIRST tool call, use `Write` to create `scene.html` — ONE complete standalone HTML file using Three.js r180 ES modules "
            "via `<script type=\"importmap\">` (`\"three\": \"https://cdn.jsdelivr.net/npm/three@0.180.0/build/three.module.js\"`, "
            "`\"three/addons/\": \"https://cdn.jsdelivr.net/npm/three@0.180.0/examples/jsm/\"`), with OrbitControls, shadows, "
            "procedural PBR materials/CanvasTextures, solidly grounded non-floating/non-clipping geometry, and smooth continuous animation.\n"
            "2. Run `Bash` with `./render.sh` (runs headless Chromium with local Three.js r180 and writes `renders/mid.png`, 3-frame `renders/strip.png`, interactive drag `renders/orbit.png`, and `renders/render.json`).\n"
            "3. Use `Read` on `renders/mid.png` and `renders/strip.png` to VISUALLY inspect your rendered 3D scene and animation.\n"
            "4. Fix any floating parts, clipping, poor camera framing, flat/dark lighting, weak motion, or JS errors using `Edit` on `scene.html`, "
            "then re-run `./render.sh` and re-inspect `renders/mid.png` via `Read` (at least 1 visual refinement pass).\n"
            "5. Finish with a brief summary of what you built and visually refined."
        )
    l4_extra = (
        " Include intentional atmospheric Cycles lighting, world sky/environment, and set `scene.camera` for a cinematic hero framing."
        if case["tier"] == "L4"
        else ""
    )
    return (
        f"Workspace: `{ws}`.\n"
        f"Task ({case['tier']} · Blender {blender_ver_label} Python): {case['prompt']}\n\n"
        "Strict, efficient multi-turn visual workflow (do NOT waste turns inspecting external scripts):\n"
        f"1. Immediately in your FIRST tool call, use `Write` to create `scene.py` — a complete standalone Blender {blender_ver_label} Python script "
        "(`bpy`, `bmesh`, `mathutils`, `math`, `numpy`) that clears default objects if needed, builds detailed multi-part procedural geometry grounded cleanly at `z=0` "
        f"(no floating/clipping parts), and assigns realistic Principled BSDF materials (NO removed Blender 3.x APIs).{l4_extra}\n"
        f"2. Run `Bash` with `./render.sh` (runs headless Blender {blender_ver_label} Cycles CPU, exports `renders/scene.glb`, and renders `renders/hero.png`, 2x2 multi-view `renders/views.png`, and `renders/render.json`).\n"
        "3. Use `Read` on `renders/views.png` and `renders/hero.png` to VISUALLY inspect all 4 camera angles (Front-3/4, Back-3/4, Side, Top-3/4).\n"
        "4. Fix any missing parts, floating geometry, intersection/clipping, awkward proportions, dark/flat shading, or Python tracebacks using `Edit` on `scene.py`, "
        "then re-run `./render.sh` and re-inspect via `Read` (at least 1 visual refinement pass).\n"
        "5. Finish with a brief summary of what you built and visually refined."
    )


def resolve_sandbox_network(base_url: str, mode: str) -> str:
    if mode in ("bridge", "host", "none"):
        return mode
    host = (urlparse(base_url).hostname or "").strip().lower()
    if host in ("127.0.0.1", "localhost", "::1"):
        return "host"
    return "bridge"


def build_docker_sandbox_cmd(
    *,
    container_name: str,
    image: str,
    network_mode: str,
    ws: Path,
    track: str,
    blender_bin: str,
    env_vars: dict[str, str],
    inner_cmd: list[str],
    memory: str = "16g",
    pids_limit: int = 512,
    playwright_browsers_dir: Path | None = None,
) -> list[str]:
    uid, gid = os.getuid(), os.getgid()
    pw_dir = (playwright_browsers_dir or DEFAULT_PLAYWRIGHT_BROWSERS_DIR).resolve()
    cmd: list[str] = [
        "docker", "run", "--rm", "--init", "--pull", "never",
        "--name", container_name, "--user", f"{uid}:{gid}",
        "--read-only", "--cap-drop", "ALL",
        "--security-opt", "no-new-privileges:true",
        "--memory", str(memory), "--pids-limit", str(pids_limit),
        "--shm-size", "1g", "--network", network_mode,
        "--tmpfs", "/tmp:rw,size=2g",
        "--tmpfs", f"/home/sandbox:rw,size=512m,uid={uid},gid={gid}",
        "-w", "/workspace",
        "-v", f"{ws.resolve()}:/workspace:rw",
        "-v", f"{NODE_ROOT.resolve()}:/opt/node:ro",
    ]
    if track == "threejs":
        cmd.extend([
            "-v", f"{(PROJECT / 'node_modules').resolve()}:/opt/bench/node_modules:ro",
            "-v", f"{RENDER_THREEJS_CJS.resolve()}:/opt/bench/scripts/render_threejs_multiturn.cjs:ro",
            "-v", f"{pw_dir}:/opt/ms-playwright:ro",
        ])
    else:
        blender_dir = _resolve_blender_path(blender_bin).parent
        cmd.extend([
            "-v", f"{blender_dir}:/opt/blender:ro",
            "-v", f"{RENDER_BLENDER_PY.resolve()}:/opt/bench/scripts/render_blender_multiview_v2.py:ro",
        ])

    for k, v in env_vars.items():
        cmd.extend(["-e", f"{k}={v}"])
    cmd.append(image)
    cmd.extend(inner_cmd)
    return cmd


def _docker_force_rm(container_name: str) -> None:
    try:
        subprocess.run(
            ["docker", "rm", "-f", container_name],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            timeout=15, check=False,
        )
    except Exception:
        pass


def _write_workspace_render_sh(ws: Path, renders_dir: Path, track: str, in_docker: bool, blender_bin: str) -> Path:
    render_sh = ws / "render.sh"
    if track == "threejs":
        body = (
            "\"/opt/node/bin/node\" \"/opt/bench/scripts/render_threejs_multiturn.cjs\" \"/workspace/scene.html\" \"/workspace/renders\"\n"
            if in_docker
            else f"\"{NODE_BIN}\" \"{RENDER_THREEJS_CJS}\" \"{ws}/scene.html\" \"{renders_dir}\"\n"
        )
    else:
        b_exe = Path(blender_bin).name
        body = (
            f"\"/opt/blender/{b_exe}\" --background --factory-startup --threads 8 --python \"/opt/bench/scripts/render_blender_multiview_v2.py\" -- \"/workspace/scene.py\" \"/workspace/renders\"\n"
            if in_docker
            else f"\"{blender_bin}\" --background --factory-startup --threads 8 --python \"{RENDER_BLENDER_PY}\" -- \"{ws}/scene.py\" \"{renders_dir}\"\n"
        )
    render_sh.write_text("#!/usr/bin/env bash\nset -euo pipefail\n" + body, encoding="utf-8")
    os.chmod(render_sh, 0o755)
    return render_sh


def _run_agent_process(
    *,
    cmd: list[str],
    ws: Path,
    base_url: str,
    in_docker: bool,
    container_name: str,
    timeout_s: int,
) -> tuple[int | None, bool, float]:
    env = os.environ.copy()
    for k in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "all_proxy"):
        env.pop(k, None)
    env["NO_PROXY"] = "*"
    if not in_docker:
        env["ANTHROPIC_BASE_URL"] = base_url.rstrip("/")
        env["ANTHROPIC_API_KEY"] = "EMPTY"
        env["ANTHROPIC_AUTH_TOKEN"] = "EMPTY"
        env["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"] = "1"
        env["DISABLE_TELEMETRY"] = "1"
        env["DISABLE_ERROR_REPORTING"] = "1"
        env.setdefault("AGENT_CONTEXT_WINDOW_TOKENS", "262144")
        env.setdefault("CLAUDE_CODE_AUTO_COMPACT_WINDOW", "208000")
        env.setdefault("CLAUDE_AUTOCOMPACT_PCT_OVERRIDE", "80")
        env.setdefault("CLAUDE_CODE_MAX_OUTPUT_TOKENS", "32768")
        env.setdefault("MAX_TOOL_RESULT_TOKENS", "16384")
        env["PATH"] = f"{NODE_ROOT / 'bin'}:{env.get('PATH', '')}"

    stream_p, stderr_p = ws / "stream.jsonl", ws / "stderr.log"
    t0 = time.monotonic()
    timed_out = False
    rc: int | None = None
    try:
        with stream_p.open("w", encoding="utf-8") as fout, stderr_p.open("w", encoding="utf-8") as ferr:
            proc = subprocess.Popen(cmd, cwd=str(ws), env=env, stdout=fout, stderr=ferr, start_new_session=True)
            try:
                rc = proc.wait(timeout=timeout_s)
            except subprocess.TimeoutExpired:
                timed_out = True
                if in_docker:
                    _docker_force_rm(container_name)
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait()
                rc = -9
    finally:
        if in_docker and (timed_out or rc is None):
            _docker_force_rm(container_name)
    return rc, timed_out, round(time.monotonic() - t0, 2)


def _ensure_final_render_exists(
    *,
    ws: Path,
    renders_dir: Path,
    render_sh: Path,
    track: str,
    in_docker: bool,
    container_name: str,
    sandbox_image: str,
    blender_bin: str,
    sandbox_memory: str,
    sandbox_pids_limit: int,
) -> dict[str, Any]:
    artifact_p = ws / ("scene.html" if track == "threejs" else "scene.py")
    render_json_p = renders_dir / "render.json"
    if artifact_p.is_file() and ((not render_json_p.is_file()) or artifact_p.stat().st_mtime > render_json_p.stat().st_mtime):
        try:
            if in_docker:
                fb_cname = f"{container_name}-fb"
                fb_cmd = build_docker_sandbox_cmd(
                    container_name=fb_cname, image=sandbox_image, network_mode="none",
                    ws=ws, track=track, blender_bin=blender_bin,
                    env_vars={
                        "HOME": "/home/sandbox", "TMPDIR": "/tmp", "LANG": "C.UTF-8",
                        "PATH": "/opt/node/bin:/usr/local/bin:/usr/bin:/bin",
                        "PLAYWRIGHT_BROWSERS_PATH": "/opt/ms-playwright", "BENCH_DOCKER_SANDBOX": "1",
                        "OMP_NUM_THREADS": "8", "OPENBLAS_NUM_THREADS": "8",
                        "MKL_NUM_THREADS": "8", "NUMEXPR_NUM_THREADS": "8",
                    },
                    inner_cmd=["/bin/bash", "/workspace/render.sh"],
                    memory=sandbox_memory, pids_limit=sandbox_pids_limit,
                )
                try:
                    subprocess.run(fb_cmd, cwd=str(ws), timeout=180, check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                except subprocess.TimeoutExpired:
                    _docker_force_rm(fb_cname)
                except BaseException:
                    _docker_force_rm(fb_cname)
                    raise
            else:
                subprocess.run([str(render_sh)], cwd=str(ws), timeout=180, check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except Exception:
            pass

    if render_json_p.is_file():
        try:
            return json.loads(render_json_p.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def _build_agent_cmd_and_env(
    *,
    case: dict[str, Any],
    ws: Path,
    model: str,
    base_url: str,
    effort: str,
    max_turns: int,
    blender_ver_label: str,
    in_docker: bool,
    sandbox_network: str,
    sandbox_image: str,
    blender_bin: str,
    sandbox_memory: str,
    sandbox_pids_limit: int,
) -> tuple[list[str], str, str, str]:
    effective_ws_display = Path("/workspace") if in_docker else ws
    task_prompt = build_task_prompt(case, effective_ws_display, blender_ver_label)
    claude_exe = "/opt/node/bin/claude" if in_docker else CLAUDE_BIN
    inner_cmd = [
        claude_exe, "-p", "--model", model, "--permission-mode", "bypassPermissions",
        "--tools", "Read,Write,Edit,Bash", "--allowed-tools", "Read,Write,Edit,Bash",
        "--setting-sources", "", "--strict-mcp-config", "--disable-slash-commands",
        "--no-session-persistence", "--max-turns", str(max_turns),
    ]
    if effort:
        inner_cmd.extend(["--effort", effort])
    inner_cmd.extend(["--output-format", "stream-json", "--verbose", task_prompt])

    net_mode = resolve_sandbox_network(base_url, sandbox_network) if in_docker else "host"
    cname_hash = hashlib.sha256(f"{ws}:{time.time_ns()}:{os.getpid()}".encode()).hexdigest()[:12]
    container_name = f"bench3d-{cname_hash}"
    if not in_docker:
        return inner_cmd, task_prompt, net_mode, container_name

    container_env = {
        "HOME": "/home/sandbox", "TMPDIR": "/tmp", "LANG": "C.UTF-8",
        "PATH": "/opt/node/bin:/usr/local/bin:/usr/bin:/bin",
        "NO_PROXY": "*", "no_proxy": "*",
        "ANTHROPIC_BASE_URL": base_url.rstrip("/"),
        "ANTHROPIC_API_KEY": "EMPTY", "ANTHROPIC_AUTH_TOKEN": "EMPTY",
        "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
        "DISABLE_TELEMETRY": "1", "DISABLE_ERROR_REPORTING": "1",
        "AGENT_CONTEXT_WINDOW_TOKENS": os.environ.get("AGENT_CONTEXT_WINDOW_TOKENS", "262144"),
        "CLAUDE_CODE_AUTO_COMPACT_WINDOW": os.environ.get("CLAUDE_CODE_AUTO_COMPACT_WINDOW", "208000"),
        "CLAUDE_AUTOCOMPACT_PCT_OVERRIDE": os.environ.get("CLAUDE_AUTOCOMPACT_PCT_OVERRIDE", "80"),
        "CLAUDE_CODE_MAX_OUTPUT_TOKENS": os.environ.get("CLAUDE_CODE_MAX_OUTPUT_TOKENS", "32768"),
        "MAX_TOOL_RESULT_TOKENS": os.environ.get("MAX_TOOL_RESULT_TOKENS", "16384"),
        "PLAYWRIGHT_BROWSERS_PATH": "/opt/ms-playwright", "BENCH_DOCKER_SANDBOX": "1",
        "OMP_NUM_THREADS": "8", "OPENBLAS_NUM_THREADS": "8",
        "MKL_NUM_THREADS": "8", "NUMEXPR_NUM_THREADS": "8",
    }
    cmd = build_docker_sandbox_cmd(
        container_name=container_name, image=sandbox_image, network_mode=net_mode,
        ws=ws, track=case["track"], blender_bin=blender_bin, env_vars=container_env,
        inner_cmd=inner_cmd, memory=sandbox_memory, pids_limit=sandbox_pids_limit,
    )
    return cmd, task_prompt, net_mode, container_name


def run_one_case(
    *,
    label: str,
    model: str,
    base_url: str,
    case: dict[str, Any],
    max_turns_override: int,
    timeout_override: int,
    effort: str,
    blender_bin: str,
    blender_ver_label: str,
    judge_cfg: dict[str, str] | None,
    runs_root: Path,
    sandbox: str = "host",
    sandbox_image: str = DEFAULT_SANDBOX_IMAGE,
    sandbox_network: str = "auto",
    sandbox_memory: str = "16g",
    sandbox_pids_limit: int = 512,
    judge_mode: str | None = None,
    active_max_steps: int = 5,
    diagnose_root_cause: bool = True,
    dry_run: bool = False,
) -> dict[str, Any]:
    safe_arm = re.sub(r"[^A-Za-z0-9_.-]+", "_", label)
    ws = runs_root / f"{case['id']}__{safe_arm}"
    prov_name = "none" if (not dry_run and judge_cfg is None) else (judge_cfg.get("provider", "default") if judge_cfg else "default")
    eff_judge_mode = resolve_effective_judge_mode(judge_mode, prov_name, sandbox)
    summary_p = ws / "summary.json"
    if not dry_run and summary_p.is_file():
        try:
            cached = json.loads(summary_p.read_text(encoding="utf-8"))
            if cached.get("case_id") == case["id"] and cached.get("arm_label") == label:
                print(
                    f"[SKIP cached] [{label}] {case['id']} ({case['tier']}) "
                    f"clean={cached.get('render', {}).get('runtime_clean')} VLM={cached.get('judge', {}).get('overall_score')}",
                    flush=True,
                )
                return cached
        except Exception:
            pass

    max_turns = max_turns_override if max_turns_override > 0 else int(case["recommended_max_turns"])
    timeout_s = timeout_override if timeout_override > 0 else int(case["recommended_timeout_s"])
    in_docker = sandbox == "docker"
    cmd, task_prompt, net_mode, container_name = _build_agent_cmd_and_env(
        case=case, ws=ws, model=model, base_url=base_url, effort=effort, max_turns=max_turns,
        blender_ver_label=blender_ver_label, in_docker=in_docker, sandbox_network=sandbox_network,
        sandbox_image=sandbox_image, blender_bin=blender_bin,
        sandbox_memory=sandbox_memory, sandbox_pids_limit=sandbox_pids_limit,
    )
    if dry_run:
        return {
            "dry_run": True, "case_id": case["id"], "track": case["track"], "tier": case["tier"],
            "arm_label": label, "model": model, "base_url": base_url, "sandbox": sandbox,
            "sandbox_image": sandbox_image if in_docker else None,
            "sandbox_network": net_mode if in_docker else None,
            "judge_mode": eff_judge_mode,
            "active_max_steps": active_max_steps if eff_judge_mode == "active" else None,
            "diagnose_root_cause": diagnose_root_cause if eff_judge_mode == "active" else None,
            "max_turns": max_turns, "timeout_s": timeout_s, "workspace": str(ws),
            "cmd_preview": cmd[:-1] + [f"<prompt:{len(task_prompt)}c>"],
        }

    ws.mkdir(parents=True, exist_ok=True)
    renders_dir = ws / "renders"
    renders_dir.mkdir(exist_ok=True)
    render_sh = _write_workspace_render_sh(ws, renders_dir, case["track"], in_docker, blender_bin)
    (ws / "command.json").write_text(
        json.dumps({
            "cmd": cmd[:-1] + ["<task_prompt>"], "base_url": base_url, "model": model,
            "effort": effort, "sandbox": sandbox, "sandbox_image": sandbox_image if in_docker else None,
            "sandbox_network": net_mode if in_docker else None, "max_turns": max_turns, "timeout_s": timeout_s,
        }, indent=2) + "\n",
        encoding="utf-8",
    )

    rc, timed_out, elapsed_s = _run_agent_process(
        cmd=cmd, ws=ws, base_url=base_url, in_docker=in_docker, container_name=container_name, timeout_s=timeout_s
    )
    rend = _ensure_final_render_exists(
        ws=ws, renders_dir=renders_dir, render_sh=render_sh, track=case["track"], in_docker=in_docker,
        container_name=container_name, sandbox_image=sandbox_image, blender_bin=blender_bin,
        sandbox_memory=sandbox_memory, sandbox_pids_limit=sandbox_pids_limit,
    )
    telem = parse_claude_stream_telemetry(ws / "stream.jsonl")
    active_fn = getattr(_facade(), "judge_single_case_active", judge_single_case_active)
    static_fn = getattr(_facade(), "judge_single_case", judge_single_case)
    if judge_cfg is not None and eff_judge_mode == "active":
        judge = active_fn(
            cfg=judge_cfg, case=case, ws=ws, arm_label=label, max_steps=active_max_steps,
            diagnose_root_cause=diagnose_root_cause, sandbox_image=sandbox_image,
            blender_bin=blender_bin, sandbox_memory=sandbox_memory, sandbox_pids_limit=sandbox_pids_limit,
        )
    else:
        judge = static_fn(judge_cfg, case, renders_dir, rend)
    (ws / "judge.json").write_text(json.dumps(judge, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    rec = {
        "case_id": case["id"], "track": case["track"], "tier": case["tier"],
        "category": case["category"], "title_zh": case["title_zh"], "arm_label": label,
        "model": model, "sandbox": sandbox, "judge_mode": judge.get("judge_mode") or eff_judge_mode,
        "workspace": str(ws), "rc": rc, "timed_out": timed_out, "elapsed_s": elapsed_s,
        "telemetry": telem, "render": rend, "judge": judge,
    }
    summary_p.write_text(json.dumps(rec, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"[DONE] [{label}] {case['id']} ({case['tier']}) turns={telem['turns']} out_tok={telem['output_tokens']} "
        f"clean={rend.get('runtime_clean')} non_empty={rend.get('canvas_non_empty')} "
        f"judge={rec['judge_mode']} VLM={judge.get('overall_score')} ({elapsed_s}s)",
        flush=True,
    )
    return rec
