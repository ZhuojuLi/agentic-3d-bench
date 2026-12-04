#!/usr/bin/env python3
"""End-to-end On-Policy Visual-Critique -> Surgical-Repair Flywheel Pilot Runner.

Stages:
  1. Zero-leak check against frozen benchmark `forbidden_keys.json`.
  2. `v0` Generation + Active Judge (`run_bench_3d_multiturn.py --sandbox docker --judge-mode active`),
     producing both `v0` 3D artifacts AND `agentic_judge.json` (Stage-1 shots + Stage-2 root_cause/fix_hint).
  3. On-Policy `v1` Surgical Repair: clones each `v0` workspace (`scene.py`/`scene.html`, `render.sh`,
     `renders/`, `judge_shots/`), feeds `build_surgical_repair_brief()` to the target agent model inside the
     exact same hardened Docker sandbox (`--max-turns 14`, `--effort high`), letting the model visually
     inspect and surgically repair lighting/materials/framing/alignment.
  4. `v1` Active Judge (`agentic_3d_judge.py --run-dir <out>/v1 ...`) scoring `v1` independently with
     the exact same multi-camera active inspector.
  5. Dataset Compilation (`build_visual_repair_flywheel.py compile-dataset`) emitting verified
     `rft_context_distilled.jsonl`, `dpo_visual_pairs.jsonl`, `flywheel_manifest.json`, and `PILOT_REPORT.md`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List

SCRIPT_DIR = Path(__file__).resolve().parent
SCRIPTS_ROOT = SCRIPT_DIR.parent
PROJECT_ROOT = SCRIPTS_ROOT.parent
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(SCRIPTS_ROOT))

import build_visual_repair_flywheel as fw  # noqa: E402
import run_bench_3d_multiturn as bench  # noqa: E402

DEFAULT_SEED_JSON = PROJECT_ROOT / "examples" / "visual_repair_seed_prompts.json"
DEFAULT_PILOT_CASES = [
    "vr_bl_l2_01_chrome_lever_espresso",
    "vr_bl_l2_02_glass_distillation_rig",
    "vr_bl_l3_01_candlelit_conservatory_dusk",
    "vr_bl_l4_01_bluehour_lighthouse_cottage",
    "vr_js_l2_01_cutaway_music_box_cylinder",
    "vr_js_l2_03_crystal_sand_hourglass_gimbal",
    "vr_js_l3_01_harbor_swing_bridge_tugboat",
    "vr_js_l4_01_cutaway_cathedral_carillon_tower",
]


def _run_cmd(cmd: List[str], *, env: Dict[str, str] | None = None, log_file: Path | None = None) -> int:
    print("[CMD]", " ".join(cmd[:14]) + (" ..." if len(cmd) > 14 else ""), flush=True)
    if log_file:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        with log_file.open("wb") as lf:
            proc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env, check=False)
            return proc.returncode
    proc = subprocess.run(cmd, env=env, check=False)
    return proc.returncode


def _clone_v0_to_v1(v0_ws: Path, v1_ws: Path, track: str) -> None:
    if v1_ws.exists():
        shutil.rmtree(v1_ws)
    v1_ws.mkdir(parents=True, exist_ok=True)
    art_name = "scene.py" if track == "blender" else "scene.html"
    for fname in (art_name, "render.sh"):
        src = v0_ws / fname
        if src.is_file():
            shutil.copy2(src, v1_ws / fname)
    # Copy v0 visual evidence into `v0_inspect/` so the agent can Read exact defect shots without clobbering new `renders/`
    v0_insp = v1_ws / "v0_inspect"
    v0_insp.mkdir(exist_ok=True)
    for sub in ("renders", "judge_shots"):
        src_dir = v0_ws / sub
        if src_dir.is_dir():
            shutil.copytree(src_dir, v0_insp / sub, dirs_exist_ok=True)
    (v1_ws / "renders").mkdir(exist_ok=True)


def run_one_surgical_repair(
    *,
    case: Dict[str, Any],
    v0_ws: Path,
    v1_ws: Path,
    model: str,
    base_url: str,
    effort: str,
    max_turns: int,
    timeout_s: int,
    blender_bin: str,
    sandbox_image: str,
    ctx_window: str,
    compact_window: str,
    dry_run: bool = False,
) -> Dict[str, Any]:
    cid = case["id"]
    track = case["track"]
    done_marker = v1_ws / "repair_meta.json"
    if not dry_run and done_marker.is_file():
        meta = json.loads(done_marker.read_text(encoding="utf-8"))
        if meta.get("status") == "ok":
            print(f"[SKIP cached v1 repair] {cid}", flush=True)
            return meta

    j0_path = v0_ws / "agentic_judge.json"
    if not j0_path.is_file():
        return {"case_id": cid, "status": "missing_v0_judge"}

    j0 = json.loads(j0_path.read_text(encoding="utf-8"))
    if not (j0.get("issues_found") or []):
        return {"case_id": cid, "status": "no_v0_issues_to_repair"}

    brief = fw.build_surgical_repair_brief(case["prompt"], track, j0, max_issues=4)
    # Point the agent at copied v0 defect shots inside /workspace/v0_inspect/
    shot_hints = []
    for iss in fw._sorted_issues(j0, max_issues=3):
        rel = str(iss.get("shot") or "").strip()
        if rel and (v0_ws / rel).is_file():
            shot_hints.append(f"`v0_inspect/{rel}`")
    shot_line = (
        f"First, use `Read` on {', '.join(shot_hints)} (from your previous render) to directly see these defects, "
        if shot_hints
        else "First, use `Read` on `v0_inspect/renders/` to inspect the previous render, "
    )
    target_file = "scene.py" if track == "blender" else "scene.html"
    repair_prompt = (
        f"Workspace: `/workspace` (already contains working `{target_file}` and `./render.sh` from your initial draft).\n\n"
        f"{brief}\n\n"
        "Strict surgical repair protocol (be fast and surgical — aim for 3 to 8 tool calls total):\n"
        f"1. {shot_line}and `Read` `{target_file}` only around the sections you need to modify.\n"
        f"2. Apply targeted `Edit` fixes to `{target_file}` addressing EVERY numbered defect above (lighting/exposure/denoising/PBR materials/camera framing/prompt details) WITHOUT breaking grounded geometry or runtime cleanliness.\n"
        "3. Run `Bash` with `./render.sh` to re-render into `renders/`.\n"
        f"4. Use `Read` on `renders/{'hero.png` and `renders/views.png' if track == 'blender' else 'mid.png` and `renders/strip.png'}` to verify the defects are visibly resolved. If any listed defect remains, do 1 more focused `Edit` + `./render.sh` + `Read`.\n"
        "5. Finish with a concise summary of exact code fixes applied."
    )

    if dry_run:
        return {"case_id": cid, "status": "dry_run", "v0_overall": j0.get("overall_score"), "v0_aesthetic": j0.get("aesthetic_lighting"), "issues": len(j0.get("issues_found") or [])}

    _clone_v0_to_v1(v0_ws, v1_ws, track)
    (v1_ws / "repair_prompt.txt").write_text(repair_prompt + "\n", encoding="utf-8")

    inner_cmd = [
        "/opt/node/bin/claude", "-p",
        "--model", model,
        "--permission-mode", "bypassPermissions",
        "--tools", "Read,Write,Edit,Bash",
        "--allowed-tools", "Read,Write,Edit,Bash",
        "--setting-sources", "",
        "--strict-mcp-config",
        "--disable-slash-commands",
        "--no-session-persistence",
        "--max-turns", str(max_turns),
    ]
    if effort:
        inner_cmd.extend(["--effort", effort])
    inner_cmd.extend(["--output-format", "stream-json", "--verbose", repair_prompt])

    net_mode = bench.resolve_sandbox_network(base_url, "auto")
    cname = "vrep-" + hashlib.sha256(f"{v1_ws}:{time.time_ns()}:{os.getpid()}".encode()).hexdigest()[:12]
    container_env = {
        "HOME": "/home/sandbox",
        "TMPDIR": "/tmp",
        "LANG": "C.UTF-8",
        "PATH": "/opt/node/bin:/usr/local/bin:/usr/bin:/bin",
        "NO_PROXY": "*",
        "no_proxy": "*",
        "ANTHROPIC_BASE_URL": base_url.rstrip("/"),
        "ANTHROPIC_API_KEY": "EMPTY",
        "ANTHROPIC_AUTH_TOKEN": "EMPTY",
        "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
        "DISABLE_TELEMETRY": "1",
        "DISABLE_ERROR_REPORTING": "1",
        "AGENT_CONTEXT_WINDOW_TOKENS": ctx_window,
        "CLAUDE_CODE_AUTO_COMPACT_WINDOW": compact_window,
        "CLAUDE_AUTOCOMPACT_PCT_OVERRIDE": "80",
        "CLAUDE_CODE_MAX_OUTPUT_TOKENS": "32768",
        "MAX_TOOL_RESULT_TOKENS": "16384",
        "PLAYWRIGHT_BROWSERS_PATH": "/opt/ms-playwright",
        "BENCH_DOCKER_SANDBOX": "1",
        "OMP_NUM_THREADS": "8",
        "OPENBLAS_NUM_THREADS": "8",
        "MKL_NUM_THREADS": "8",
        "NUMEXPR_NUM_THREADS": "8",
    }
    cmd = bench.build_docker_sandbox_cmd(
        container_name=cname,
        image=sandbox_image,
        network_mode=net_mode,
        ws=v1_ws,
        track=track,
        blender_bin=blender_bin,
        env_vars=container_env,
        inner_cmd=inner_cmd,
        memory="16g",
        pids_limit=512,
    )
    (v1_ws / "command.json").write_text(json.dumps({"cmd": cmd}, ensure_ascii=False, indent=2), encoding="utf-8")

    t0 = time.time()
    timed_out = False
    rc = -1
    stream_p = v1_ws / "stream.jsonl"
    stderr_p = v1_ws / "stderr.log"
    try:
        with stream_p.open("wb") as sf, stderr_p.open("wb") as ef:
            proc = subprocess.run(cmd, stdout=sf, stderr=ef, timeout=timeout_s, check=False)
            rc = proc.returncode
    except subprocess.TimeoutExpired:
        timed_out = True
        bench._docker_force_rm(cname)
    dt = round(time.time() - t0, 2)

    # Ensure fresh render exists in v1_ws/renders; if model edited without final render, run ./render.sh inside sandbox
    artifact_p = v1_ws / target_file
    render_json = v1_ws / "renders" / "render.json"
    need_render = (not render_json.is_file()) or (
        artifact_p.is_file() and artifact_p.stat().st_mtime > render_json.stat().st_mtime
    )
    if need_render and artifact_p.is_file():
        fb_cname = cname + "-r"
        fb_cmd = bench.build_docker_sandbox_cmd(
            container_name=fb_cname,
            image=sandbox_image,
            network_mode="none",
            ws=v1_ws,
            track=track,
            blender_bin=blender_bin,
            env_vars={
                "HOME": "/home/sandbox",
                "TMPDIR": "/tmp",
                "LANG": "C.UTF-8",
                "PATH": "/opt/node/bin:/usr/local/bin:/usr/bin:/bin",
                "PLAYWRIGHT_BROWSERS_PATH": "/opt/ms-playwright",
                "BENCH_DOCKER_SANDBOX": "1",
                "OMP_NUM_THREADS": "8",
                "OPENBLAS_NUM_THREADS": "8",
                "MKL_NUM_THREADS": "8",
                "NUMEXPR_NUM_THREADS": "8",
            },
            inner_cmd=["/bin/bash", "/workspace/render.sh"],
            memory="16g",
            pids_limit=512,
        )
        rc_render = -1
        try:
            with (v1_ws / "fallback_render.log").open("wb") as lf:
                proc_r = subprocess.run(fb_cmd, stdout=lf, stderr=subprocess.STDOUT, timeout=180, check=False)
                rc_render = proc_r.returncode
        except subprocess.TimeoutExpired:
            bench._docker_force_rm(fb_cname)
            rc_render = -9
        print(f"[v1 fallback render] {cid}: rc={rc_render}", flush=True)

    meta = {
        "case_id": cid,
        "track": track,
        "status": "ok" if (render_json.is_file() and not timed_out) else ("timeout" if timed_out else "no_render"),
        "rc": rc,
        "timed_out": timed_out,
        "elapsed_s": dt,
        "v0_overall": j0.get("overall_score"),
        "v0_aesthetic": j0.get("aesthetic_lighting"),
    }
    done_marker.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[v1 repair DONE] {cid}: status={meta['status']} rc={rc} dt={dt}s", flush=True)
    return meta


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed-json", type=Path, default=DEFAULT_SEED_JSON)
    ap.add_argument("--forbidden-json", type=Path, default=fw.DEFAULT_FORBIDDEN_JSON)
    ap.add_argument("--bench-cases-json", type=Path, default=fw.DEFAULT_BENCH_CASES_JSON)
    ap.add_argument("--cases", default=",".join(DEFAULT_PILOT_CASES))
    ap.add_argument("--base-url", default=os.environ.get("AGENT_BASE_URL", "http://127.0.0.1:8000"))
    ap.add_argument("--model", default=os.environ.get("AGENT_MODEL", "vlm-3d-coder"))
    ap.add_argument("--judge-provider", choices=["default", "openai", "kimi", "deepseek"], default="default")
    ap.add_argument("--effort", default="high")
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--v1-max-turns", type=int, default=14)
    ap.add_argument("--v1-timeout", type=int, default=600)
    ap.add_argument("--ctx-window", default="131072")
    ap.add_argument("--compact-window", default="96000")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--phase", choices=["all", "gpu-only", "post-gpu"], default="all")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    # 1. Hard zero-leak check
    seed_data = json.loads(args.seed_json.read_text(encoding="utf-8"))
    all_cases = {c["id"]: c for c in seed_data["cases"]}
    selected_ids = [x.strip() for x in args.cases.split(",") if x.strip()]
    selected_cases = [all_cases[cid] for cid in selected_ids]
    fidx = fw.load_forbidden_index(args.forbidden_json, args.bench_cases_json)
    cols = fw.check_prompts_zero_leak(selected_cases, fidx)
    if cols:
        raise SystemExit(f"HARD FAIL: benchmark leakage detected: {cols}")
    print(f"[ZERO-LEAK PASS] Selected {len(selected_cases)} cases ({sum(c['track']=='blender' for c in selected_cases)} Blender + {sum(c['track']=='threejs' for c in selected_cases)} Three.js)", flush=True)

    v0_dir = args.out_dir / "v0"
    v1_dir = args.out_dir / "v1"
    ds_dir = args.out_dir / "dataset"
    args.out_dir.mkdir(parents=True, exist_ok=True)

    env = dict(os.environ)
    env["AGENT_CONTEXT_WINDOW_TOKENS"] = args.ctx_window
    env["CLAUDE_CODE_AUTO_COMPACT_WINDOW"] = args.compact_window

    v1_runs = v1_dir / "runs"
    v1_runs.mkdir(parents=True, exist_ok=True)

    if args.phase in ("all", "gpu-only"):
        # 2. Phase 1: v0 generation + active judge (Stage 1 + Stage 2 root_cause/fix_hint)
        v0_cmd = [
            sys.executable,
            str(SCRIPTS_ROOT / "run_bench_3d_multiturn.py"),
            "--cases-json", str(args.seed_json),
            "--cases", ",".join(selected_ids),
            "--arm", f"Agent-v0={args.model}@{args.base_url}",
            "--effort", args.effort,
            "--concurrency-per-arm", str(args.concurrency),
            "--sandbox", "docker",
            "--judge-provider", args.judge_provider,
            "--judge-mode", "active",
            "--out-dir", str(v0_dir),
        ]
        if args.dry_run:
            v0_cmd.append("--dry-run")
        print("\n=== PHASE 1: v0 Generation + Active Multi-Camera Judge (Stage 1+2) ===", flush=True)
        rc0 = _run_cmd(v0_cmd, env=env)
        if rc0 != 0:
            raise SystemExit(f"Phase 1 (v0) failed with rc={rc0}")
        if args.dry_run:
            print("DRY-RUN COMPLETE: Phase 1 validated cleanly.")
            return 0

        # 3. Phase 2: On-Policy v1 Surgical Repair
        print("\n=== PHASE 2: On-Policy v1 Surgical Repair ===", flush=True)
        repair_metas: List[Dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            futs = [
                pool.submit(
                    run_one_surgical_repair,
                    case=c,
                    v0_ws=v0_dir / "runs" / f"{c['id']}__Agent-v0",
                    v1_ws=v1_runs / f"{c['id']}__Agent-v1",
                    model=args.model,
                    base_url=args.base_url,
                    effort=args.effort,
                    max_turns=args.v1_max_turns,
                    timeout_s=args.v1_timeout,
                    blender_bin=bench.DEFAULT_BLENDER_BIN,
                    sandbox_image=bench.DEFAULT_SANDBOX_IMAGE,
                    ctx_window=args.ctx_window,
                    compact_window=args.compact_window,
                )
                for c in selected_cases
            ]
            for fut in as_completed(futs):
                repair_metas.append(fut.result())

        if args.phase == "gpu-only":
            print("\n=== GPU-ONLY PHASES (1 & 2) COMPLETE — SAFE TO RELEASE INFERENCE GPUS ===", flush=True)
            return 0

    # 4. Phase 3: Active Multi-Camera Judge on v1
    print("\n=== PHASE 3: Active Multi-Camera Judge on v1 ===", flush=True)
    v1_judge_cmd = [
        sys.executable,
        str(SCRIPTS_ROOT / "agentic_3d_judge.py"),
        "--run-dir", str(v1_dir),
        "--cases-json", str(args.seed_json),
        "--cases", ",".join(selected_ids),
        "--judge-provider", args.judge_provider,
        "--concurrency", str(args.concurrency),
        "--resume",
    ]
    rc1 = _run_cmd(v1_judge_cmd, env=env)
    if rc1 != 0:
        print(f"[WARN] Phase 3 agentic_3d_judge exited rc={rc1}; continuing to compile available pairs", flush=True)

    # 5. Phase 4: Compile Verified Context-Distilled RFT + Turn-level DPO Dataset
    print("\n=== PHASE 4: Compile Verified RFT + DPO Dataset ===", flush=True)
    pairs_spec = {
        "pairs": [
            {
                "id": c["id"],
                "prompt": c["prompt"],
                "track": c["track"],
                "v0_dir": str(v0_dir / "runs" / f"{c['id']}__Agent-v0"),
                "v1_dir": str(v1_runs / f"{c['id']}__Agent-v1"),
            }
            for c in selected_cases
        ]
    }
    pairs_json = args.out_dir / "pairs_spec.json"
    pairs_json.write_text(json.dumps(pairs_spec, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    comp_cmd = [
        sys.executable,
        str(SCRIPT_DIR / "build_visual_repair_flywheel.py"),
        "compile-dataset",
        "--pairs-json", str(pairs_json),
        "--forbidden-json", str(args.forbidden_json),
        "--bench-cases-json", str(args.bench_cases_json),
        "--out-dir", str(ds_dir),
    ]
    rc2 = _run_cmd(comp_cmd)
    if rc2 != 0:
        raise SystemExit(f"Phase 4 compile-dataset failed with rc={rc2}")

    # 6. Emit concise Markdown pilot report
    manifest = json.loads((ds_dir / "flywheel_manifest.json").read_text(encoding="utf-8"))
    lines = [
        "# Visual-Critique -> Surgical-Repair Flywheel Pilot Report",
        "",
        f"- **Model**: `{args.model}` (`{args.base_url}`, effort=`{args.effort}`)",
        f"- **Cases**: `{manifest['total_pairs']}` (zero-leak verified)",
        f"- **Accepted Pairs (strict gate)**: **`{manifest['accepted_pairs']} / {manifest['total_pairs']}`** (`{manifest['accept_rate']*100:.1f}%`)",
        f"- **Mean Δ `aesthetic_lighting` (accepted)**: **`+{manifest['mean_delta_aesthetic']:.2f}`**",
        f"- **Mean Δ `overall_score` (accepted)**: **`+{manifest['mean_delta_overall']:.2f}`**",
        f"- **RFT JSONL**: `{manifest['rft_jsonl']}`",
        f"- **DPO JSONL**: `{manifest['dpo_jsonl']}`",
        "",
        "| Case ID | Track | v0 Overall -> v1 Overall (Δ) | v0 Aesthetic -> v1 Aesthetic (Δ) | v0 Align -> v1 Align | Hard Defect (v1) | Gate |",
        "|---|---|---:|---:|---:|:---:|---|",
    ]
    for a in manifest.get("audits") or []:
        if "v0_overall" in a:
            lines.append(
                f"| `{a['case_id']}` | {a['track']} | "
                f"{a['v0_overall']:.1f} -> {a['v1_overall']:.1f} ({a['delta_overall']:+.1f}) | "
                f"{a['v0_aesthetic']:.1f} -> {a['v1_aesthetic']:.1f} ({a['delta_aesthetic']:+.1f}) | "
                f"{a['v0_alignment']:.1f} -> {a['v1_alignment']:.1f} | "
                f"{a['v1_hard_defect']} | {'PASS' if a['accepted'] else a['reason']} |"
            )
        else:
            lines.append(f"| `{a['case_id']}` | - | - | - | - | - | {a.get('reason')} |")
    rep_path = args.out_dir / "PILOT_REPORT.md"
    rep_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n=== PILOT COMPLETE: {rep_path} ===", flush=True)
    print(rep_path.read_text(encoding="utf-8"), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
