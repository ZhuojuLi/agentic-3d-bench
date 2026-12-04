#!/usr/bin/env python3
"""
Unified Multi-Turn Visual Self-Refinement 3D Benchmark Runner & Judge (`agentic-3d-bench`).

Runs a multi-turn visual refinement workflow (Write -> ./render.sh -> Read renders -> Edit refine)
across BOTH Three.js (r180) and Blender (5.0 / 4.2), featuring:
  1. 4-tier difficulty ladder (L1/L2/L3/L4) for BOTH Three.js and Blender.
  2. Offline-resilient local Three.js r180 interception (zero external CDN/proxy flakes) + OrbitControls drag probe.
  3. Smart Blender multi-view renderer preserving L4 custom Cycles lighting & hero camera framing.
  4. Environment-driven API configuration (`JUDGE_*`, `OPENAI_*`, or `ANIM3D_*` via environment / `.env`).
  5. Full per-case & per-tier telemetry (turns, output/input tokens, visual reads, edits, latency) +
     Active Multi-Camera 3D Artifact Judge v2 (or legacy 5-dim static VLM judge) + optional 3-vote
     position-swapped blind pairwise GSB + publishable interactive HTML report.
"""
from __future__ import annotations

import argparse
import base64
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from typing import Any
from urllib.parse import urlparse
import urllib.request

PROJECT = Path(__file__).resolve().parent.parent
DEFAULT_CASES_JSON = PROJECT / "examples" / "sample_bench_cases.json"
NODE_ROOT = Path(os.environ.get("NODE_ROOT", "/usr/local"))
CLAUDE_BIN = os.environ.get("CLAUDE_BIN") or shutil.which("claude") or str(NODE_ROOT / "bin" / "claude")
NODE_BIN = os.environ.get("NODE_BIN") or shutil.which("node") or str(NODE_ROOT / "bin" / "node")
DEFAULT_BLENDER_BIN = os.environ.get("BLENDER_BIN", "blender")
DEFAULT_PLAYWRIGHT_BROWSERS_DIR = Path(os.environ.get("PLAYWRIGHT_BROWSERS_PATH") or (Path.home() / ".cache" / "ms-playwright"))
DEFAULT_SANDBOX_IMAGE = os.environ.get("SANDBOX_IMAGE", "bench-3d-sandbox:local")
RENDER_THREEJS_CJS = PROJECT / "scripts" / "render_threejs_multiturn.cjs"
RENDER_BLENDER_PY = PROJECT / "scripts" / "render_blender_multiview_v2.py"

DEFAULT_PROVIDER_MODELS = {
    "default": "gpt-4o",
    "openai": "gpt-4o",
    "kimi": "kimi-vlm",
    "deepseek": "deepseek-vlm",
}

PUBLISH_LOCK = threading.Lock()

THREEJS_JUDGE_SYSTEM = """You are a strict Art Director and 3D Technical QA Reviewer evaluating rendered Three.js r180 scenes.
You receive:
- Image 1: Full-res hero frame (mid.png, 960x540)
- Image 2: 3-frame contact strip (t=0.05s, t=2.0s, t=4.0s left-to-right)
- Image 3 (if present): Interactive camera drag verification frame (orbit.png)
- The user's original prompt, technical checklist, and runtime diagnostics.

Output ONLY ONE valid JSON object with exact keys:
{
  "subject_visibility": <int 1-10>,
  "geometry_physics": <int 1-10>,
  "aesthetic_lighting": <int 1-10>,
  "prompt_alignment": <int 1-10>,
  "animation_quality": <int 1-10>,
  "overall_score": <float 1.0-10.0>,
  "hard_defect": <bool>,
  "defect_tags": [<short strings>],
  "verdict_note": "<1-2 concise sentences citing concrete visual evidence>"
}"""

BLENDER_JUDGE_SYSTEM = """You are a strict Art Director and 3D Technical QA Reviewer evaluating procedural Blender Cycles 3D outputs.
You receive:
- Image 1: Hero view (hero.png, 768x512)
- Image 2: 2x2 multi-view diagnostic grid (views.png: Front-3/4, Back-3/4, Side, Top-3/4)
- The user's original prompt, technical checklist, and geometry/render diagnostics.

Output ONLY ONE valid JSON object with exact keys:
{
  "subject_visibility": <int 1-10>,
  "geometry_physics": <int 1-10>,
  "aesthetic_lighting": <int 1-10>,
  "prompt_alignment": <int 1-10>,
  "multiview_consistency": <int 1-10>,
  "overall_score": <float 1.0-10.0>,
  "hard_defect": <bool>,
  "defect_tags": [<short strings>],
  "verdict_note": "<1-2 concise sentences citing concrete multi-view visual evidence>"
}"""

PAIRWISE_JUDGE_SYSTEM = """You are a strict, impartial 3D Art Director doing a blind A/B comparison of two candidate renders for the same prompt.
Evaluate geometry fidelity, grounding (no floating/clipping), material & lighting realism, multi-view/animation quality, and prompt adherence.
Do NOT reward verbosity or artifacts; penalize blank/broken/floating outputs severely.

Output ONLY ONE valid JSON object with exact keys:
{
  "winner": "A" | "B" | "TIE",
  "margin": "clear" | "slight" | "tie",
  "reason": "<1-2 concise sentences citing concrete visual differences between Candidate A and Candidate B>"
}"""


def reject_symlink_chain(path: Path) -> None:
    cur = path
    for _ in range(len(path.parts) + 2):
        if cur.is_symlink():
            raise ValueError(f"Refusing symlink path in output chain: {cur}")
        if cur == cur.parent:
            break
        cur = cur.parent


def load_env_file(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if not path.is_file():
        return out
    for raw in path.read_text(encoding="utf-8").splitlines():
        ln = raw.strip()
        if not ln or ln.startswith("#") or "=" not in ln:
            continue
        k, v = ln.split("=", 1)
        out[k.strip()] = v.strip().strip('"').strip("'")
    return out


def resolve_judge_config(provider: str = "default") -> dict[str, str] | None:
    prov = (provider or "default").strip().lower()
    if prov == "none":
        return None
    if prov not in DEFAULT_PROVIDER_MODELS:
        raise ValueError(f"Unsupported judge provider: {provider!r}")
    env: dict[str, str] = {}
    env.update(load_env_file(PROJECT / ".env"))
    if prov not in ("default", "openai"):
        env.update(load_env_file(PROJECT / f".env.{prov}"))
    env.update(os.environ)

    prefix = prov.upper()
    base_url = (
        env.get(f"{prefix}_BASE_URL")
        or env.get("JUDGE_BASE_URL")
        or env.get("ANIM3D_BASE_URL")
        or env.get("OPENAI_BASE_URL")
        or ""
    ).rstrip("/")
    api_key = (
        env.get(f"{prefix}_API_KEY")
        or env.get("JUDGE_API_KEY")
        or env.get("ANIM3D_API_KEY")
        or env.get("OPENAI_API_KEY")
        or ""
    )
    model = (
        env.get(f"{prefix}_MODEL")
        or env.get("JUDGE_MODEL")
        or env.get("ANIM3D_MODEL")
        or env.get("OPENAI_MODEL")
        or DEFAULT_PROVIDER_MODELS[prov]
    )
    if not (base_url and api_key and model):
        raise RuntimeError(
            f"Missing judge API configuration for provider={provider!r}. "
            "Set JUDGE_BASE_URL/JUDGE_API_KEY/JUDGE_MODEL (or OPENAI_* / ANIM3D_*) via environment or .env."
        )
    return {"provider": prov, "base_url": base_url, "api_key": api_key, "model": model}


def _resolve_blender_path(blender_bin: str) -> Path:
    if os.path.sep in blender_bin:
        return Path(blender_bin).resolve()
    found = shutil.which(blender_bin)
    return Path(found).resolve() if found else Path("/usr/bin") / blender_bin


DEFAULT_JUDGE_MAX_TOKENS = 16384
PAIRWISE_JUDGE_MAX_TOKENS = 16384


def _call_vlm_json(
    cfg: dict[str, str],
    system_prompt: str,
    user_parts: list[dict[str, Any]],
    max_tokens: int = DEFAULT_JUDGE_MAX_TOKENS,
) -> dict[str, Any]:
    endpoint = cfg["base_url"]
    if not endpoint.endswith("/chat/completions"):
        endpoint = endpoint + "/chat/completions"
    payload = {
        "model": cfg["model"],
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_parts},
        ],
        "temperature": 0.1,
        "max_tokens": max(int(max_tokens), 1),
    }
    if "deepseek" in cfg["model"].lower():
        payload["reasoning_effort"] = "low"

    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    last_err = ""
    for attempt in range(3):
        try:
            req = urllib.request.Request(
                endpoint,
                data=json.dumps(payload).encode("utf-8"),
                headers={
                    "Authorization": f"Bearer {cfg['api_key']}",
                    "Content-Type": "application/json",
                },
            )
            with opener.open(req, timeout=180) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            choice = body["choices"][0]
            msg = choice["message"]
            txt = (msg.get("content") or "").strip()
            if not txt:
                finish_reason = choice.get("finish_reason")
                cur_mt = int(payload["max_tokens"])
                last_err = f"empty content (finish_reason={finish_reason}, max_tokens={cur_mt})"
                payload["max_tokens"] = 16384 if cur_mt < 16384 else min(32768, cur_mt + 4096)
                time.sleep(2 * (attempt + 1))
                continue
            m = re.search(r"(\{[\s\S]*\})", txt)
            parsed = json.loads(m.group(1) if m else txt)
            if isinstance(parsed, dict):
                return parsed
            last_err = f"non-dict JSON: {txt[:120]}"
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {exc}"
        time.sleep(2 * (attempt + 1))
    return {"error": last_err}


def _img_part(png_path: Path) -> dict[str, Any]:
    b64 = base64.b64encode(png_path.read_bytes()).decode("ascii")
    return {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}}


def resolve_effective_judge_mode(
    judge_mode: str | None, judge_provider: str, sandbox: str
) -> str:
    """Resolve effective judge mode: active by default when judge enabled & docker sandbox."""
    if judge_provider == "none" or judge_mode == "none":
        return "none"
    if judge_mode in ("active", "static"):
        return judge_mode
    return "active" if sandbox == "docker" else "static"


def judge_single_case_active(
    *,
    cfg: dict[str, str],
    case: dict[str, Any],
    ws: Path,
    arm_label: str,
    max_steps: int = 5,
    diagnose_root_cause: bool = True,
    sandbox_image: str = DEFAULT_SANDBOX_IMAGE,
    blender_bin: str = DEFAULT_BLENDER_BIN,
    sandbox_memory: str = "16g",
    sandbox_pids_limit: int = 512,
) -> dict[str, Any]:
    """Run Active Artifact Judge v2 inside offline Docker and return judge.json-compatible verdict."""
    scripts_dir = str(Path(__file__).resolve().parent)
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import agentic_3d_judge as aj

    active_res = aj.evaluate_single_case_active(
        cfg=cfg,
        case=case,
        ws=ws,
        arm_label=arm_label,
        out_case_dir=ws,
        max_steps=max_steps,
        diagnose_root_cause=diagnose_root_cause,
        sandbox_image=sandbox_image,
        blender_bin=blender_bin,
        sandbox_memory=sandbox_memory,
        sandbox_pids_limit=sandbox_pids_limit,
    )
    return aj.build_compatible_judge_json(active_res)


def judge_single_case(cfg: dict[str, str] | None, case: dict[str, Any], renders_dir: Path, rend: dict[str, Any]) -> dict[str, Any]:
    if cfg is None:
        return {"skipped": True, "overall_score": None, "hard_defect": not bool(rend.get("canvas_non_empty"))}

    track = case["track"]
    checklist_txt = "\n".join(f"- {item}" for item in (case.get("checklist") or []))
    if track == "threejs":
        hero_p = renders_dir / "mid.png"
        aux_p = renders_dir / "strip.png"
        orb_p = renders_dir / "orbit.png"
        if not rend.get("canvas_non_empty") or not hero_p.is_file():
            return {"overall_score": 1.0, "hard_defect": True, "defect_tags": ["blank_or_render_fail"], "verdict_note": "Render failed or blank canvas."}
        parts: list[dict[str, Any]] = [
            {
                "type": "text",
                "text": (
                    f"Tier: {case['tier']} ({case['category']})\n"
                    f"Prompt: {case['prompt']}\n"
                    f"Checklist:\n{checklist_txt}\n"
                    f"Diagnostics: runtime_clean={rend.get('runtime_clean')}, motion_detected={rend.get('motion_detected')} "
                    f"(rms={rend.get('motion_diff_rms')}), orbit_changed={rend.get('orbit_changed')} (rms={rend.get('orbit_diff_rms')}), "
                    f"errors={len(rend.get('errors') or [])}"
                ),
            },
            _img_part(hero_p),
        ]
        if aux_p.is_file():
            parts.append(_img_part(aux_p))
        if orb_p.is_file():
            parts.append(_img_part(orb_p))
        res = _call_vlm_json(cfg, THREEJS_JUDGE_SYSTEM, parts)
    else:
        hero_p = renders_dir / "hero.png"
        views_p = renders_dir / "views.png"
        if not rend.get("canvas_non_empty") or not hero_p.is_file():
            return {"overall_score": 1.0, "hard_defect": True, "defect_tags": ["blank_or_exec_fail"], "verdict_note": "Blender script failed or empty geometry."}
        parts = [
            {
                "type": "text",
                "text": (
                    f"Tier: {case['tier']} ({case['category']})\n"
                    f"Prompt: {case['prompt']}\n"
                    f"Checklist:\n{checklist_txt}\n"
                    f"Diagnostics: runtime_clean={rend.get('runtime_clean')}, meshes={rend.get('mesh_count')}, "
                    f"verts={rend.get('vertex_count')}, bbox_extents={rend.get('bbox_extents')}, "
                    f"custom_lights={rend.get('has_custom_lights')}, custom_cam={rend.get('used_custom_hero_camera')}"
                ),
            },
            _img_part(hero_p),
        ]
        if views_p.is_file():
            parts.append(_img_part(views_p))
        res = _call_vlm_json(cfg, BLENDER_JUDGE_SYSTEM, parts)

    if "overall_score" not in res:
        return {"overall_score": 0.0, "hard_defect": True, "defect_tags": ["judge_error"], "verdict_note": f"Judge failed: {res.get('error', 'unknown')}"}
    res["judge_model"] = cfg["model"]
    return res


def judge_pairwise_blind(
    cfg: dict[str, str],
    case: dict[str, Any],
    arm_a_label: str,
    rec_a: dict[str, Any],
    arm_b_label: str,
    rec_b: dict[str, Any],
    votes: int = 3,
) -> dict[str, Any]:
    """Position-swapped N-vote blind comparison between arm B (candidate) and arm A (baseline)."""
    track = case["track"]
    ra_dir = Path(rec_a["workspace"]) / "renders"
    rb_dir = Path(rec_b["workspace"]) / "renders"
    ok_a = bool(rec_a.get("render", {}).get("canvas_non_empty"))
    ok_b = bool(rec_b.get("render", {}).get("canvas_non_empty"))
    if ok_b and not ok_a:
        return {"verdict": "G", "votes": ["B"] * votes, "reason": f"{arm_b_label} rendered cleanly while {arm_a_label} failed/blank."}
    if ok_a and not ok_b:
        return {"verdict": "B", "votes": ["A"] * votes, "reason": f"{arm_a_label} rendered cleanly while {arm_b_label} failed/blank."}
    if not ok_a and not ok_b:
        return {"verdict": "S", "votes": ["TIE"] * votes, "reason": "Both arms failed or produced blank renders."}

    imgs_a = [ra_dir / ("mid.png" if track == "threejs" else "hero.png"), ra_dir / ("strip.png" if track == "threejs" else "views.png")]
    imgs_b = [rb_dir / ("mid.png" if track == "threejs" else "hero.png"), rb_dir / ("strip.png" if track == "threejs" else "views.png")]
    imgs_a = [p for p in imgs_a if p.is_file()]
    imgs_b = [p for p in imgs_b if p.is_file()]

    mapped_votes: list[str] = []
    reasons: list[str] = []
    for vi in range(votes):
        swapped = (vi % 2 == 1)
        first_imgs, second_imgs = (imgs_b, imgs_a) if swapped else (imgs_a, imgs_b)
        parts: list[dict[str, Any]] = [
            {
                "type": "text",
                "text": (
                    f"Track: {track} | Tier: {case['tier']}\nPrompt: {case['prompt']}\n"
                    "Compare Candidate A (first set of images) vs Candidate B (second set of images)."
                ),
            },
            {"type": "text", "text": "--- Candidate A ---"},
            *[_img_part(p) for p in first_imgs],
            {"type": "text", "text": "--- Candidate B ---"},
            *[_img_part(p) for p in second_imgs],
        ]
        res = _call_vlm_json(cfg, PAIRWISE_JUDGE_SYSTEM, parts, max_tokens=PAIRWISE_JUDGE_MAX_TOKENS)
        w = str(res.get("winner") or "TIE").upper()
        if w not in ("A", "B", "TIE"):
            w = "TIE"
        # Map back to arm_b_label vs arm_a_label: G = arm_b wins, B = arm_a wins, S = tie
        if w == "TIE":
            mapped = "S"
        elif (w == "B" and not swapped) or (w == "A" and swapped):
            mapped = "G"
        else:
            mapped = "B"
        mapped_votes.append(mapped)
        if res.get("reason"):
            reasons.append(str(res["reason"]))

    cnt = Counter(mapped_votes)
    if cnt["G"] > cnt["B"] and cnt["G"] >= 2:
        verdict = "G"
    elif cnt["B"] > cnt["G"] and cnt["B"] >= 2:
        verdict = "B"
    else:
        verdict = "S"
    return {
        "verdict": verdict,
        "candidate_arm": arm_b_label,
        "baseline_arm": arm_a_label,
        "votes": mapped_votes,
        "reason": reasons[0] if reasons else "",
    }


def parse_claude_stream_telemetry(stream_path: Path) -> dict[str, Any]:
    turns = 0
    seen_msg_ids: set[str] = set()
    tool_counts: Counter[str] = Counter()
    read_image_count = 0
    render_runs = 0
    usage = Counter()
    stop_reason = None
    is_error = None
    num_turns_reported = None
    total_cost_usd = None

    if not stream_path.is_file():
        return {
            "turns": 0,
            "tool_calls_total": 0,
            "write_count": 0,
            "edit_count": 0,
            "bash_count": 0,
            "read_count": 0,
            "read_image_count": 0,
            "render_runs": 0,
            "did_visual_refinement": False,
            "input_tokens": 0,
            "output_tokens": 0,
            "cache_read_input_tokens": 0,
            "cache_creation_input_tokens": 0,
            "stop_reason": None,
            "is_error": True,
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
            content = msg.get("content") if isinstance(msg.get("content"), list) else []
            for blk in content:
                if not isinstance(blk, dict):
                    continue
                if blk.get("type") == "tool_use":
                    name = str(blk.get("name") or "")
                    tool_counts[name] += 1
                    inp = blk.get("input") if isinstance(blk.get("input"), dict) else {}
                    if name == "Read":
                        fp = str(inp.get("file_path") or inp.get("path") or "")
                        if fp.lower().endswith((".png", ".jpg", ".jpeg", ".webp")):
                            read_image_count += 1
                    elif name == "Bash":
                        cmd = str(inp.get("command") or "")
                        if "render.sh" in cmd:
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
        "--name", container_name,
        "--user", f"{uid}:{gid}",
        "--read-only",
        "--cap-drop", "ALL",
        "--security-opt", "no-new-privileges:true",
        "--memory", str(memory),
        "--pids-limit", str(pids_limit),
        "--shm-size", "1g",
        "--network", network_mode,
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
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=15,
            check=False,
        )
    except Exception:
        pass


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
    eff_judge_mode = resolve_effective_judge_mode(
        judge_mode,
        "none" if (not dry_run and judge_cfg is None) else (judge_cfg.get("provider", "default") if judge_cfg else "default"),
        sandbox,
    )
    summary_p = ws / "summary.json"
    if not dry_run and summary_p.is_file():
        try:
            cached = json.loads(summary_p.read_text(encoding="utf-8"))
            if cached.get("case_id") == case["id"] and cached.get("arm_label") == label:
                print(
                    f"[SKIP cached] [{label}] {case['id']} ({case['tier']}) "
                    f"clean={cached.get('render', {}).get('runtime_clean')} "
                    f"VLM={cached.get('judge', {}).get('overall_score')}",
                    flush=True,
                )
                return cached
        except Exception:
            pass

    max_turns = max_turns_override if max_turns_override > 0 else int(case["recommended_max_turns"])
    timeout_s = timeout_override if timeout_override > 0 else int(case["recommended_timeout_s"])

    in_docker = sandbox == "docker"
    effective_ws_display = Path("/workspace") if in_docker else ws
    task_prompt = build_task_prompt(case, effective_ws_display, blender_ver_label)
    claude_exe = "/opt/node/bin/claude" if in_docker else CLAUDE_BIN
    inner_cmd = [
        claude_exe, "-p",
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
    inner_cmd.extend(["--output-format", "stream-json", "--verbose", task_prompt])

    net_mode = resolve_sandbox_network(base_url, sandbox_network) if in_docker else "host"
    cname_hash = hashlib.sha256(f"{ws}:{time.time_ns()}:{os.getpid()}".encode("utf-8")).hexdigest()[:12]
    container_name = f"bench3d-{cname_hash}"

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
        "AGENT_CONTEXT_WINDOW_TOKENS": os.environ.get("AGENT_CONTEXT_WINDOW_TOKENS", "262144"),
        "CLAUDE_CODE_AUTO_COMPACT_WINDOW": os.environ.get("CLAUDE_CODE_AUTO_COMPACT_WINDOW", "208000"),
        "CLAUDE_AUTOCOMPACT_PCT_OVERRIDE": os.environ.get("CLAUDE_AUTOCOMPACT_PCT_OVERRIDE", "80"),
        "CLAUDE_CODE_MAX_OUTPUT_TOKENS": os.environ.get("CLAUDE_CODE_MAX_OUTPUT_TOKENS", "32768"),
        "MAX_TOOL_RESULT_TOKENS": os.environ.get("MAX_TOOL_RESULT_TOKENS", "16384"),
        "PLAYWRIGHT_BROWSERS_PATH": "/opt/ms-playwright",
        "BENCH_DOCKER_SANDBOX": "1",
        "OMP_NUM_THREADS": "8",
        "OPENBLAS_NUM_THREADS": "8",
        "MKL_NUM_THREADS": "8",
        "NUMEXPR_NUM_THREADS": "8",
    }

    if in_docker:
        cmd = build_docker_sandbox_cmd(
            container_name=container_name,
            image=sandbox_image,
            network_mode=net_mode,
            ws=ws,
            track=case["track"],
            blender_bin=blender_bin,
            env_vars=container_env,
            inner_cmd=inner_cmd,
            memory=sandbox_memory,
            pids_limit=sandbox_pids_limit,
        )
    else:
        cmd = inner_cmd

    if dry_run:
        return {
            "dry_run": True,
            "case_id": case["id"],
            "track": case["track"],
            "tier": case["tier"],
            "arm_label": label,
            "model": model,
            "base_url": base_url,
            "sandbox": sandbox,
            "sandbox_image": sandbox_image if in_docker else None,
            "sandbox_network": net_mode if in_docker else None,
            "judge_mode": eff_judge_mode,
            "active_max_steps": active_max_steps if eff_judge_mode == "active" else None,
            "diagnose_root_cause": diagnose_root_cause if eff_judge_mode == "active" else None,
            "max_turns": max_turns,
            "timeout_s": timeout_s,
            "workspace": str(ws),
            "cmd_preview": cmd[:-1] + [f"<prompt:{len(task_prompt)}c>"],
        }

    ws.mkdir(parents=True, exist_ok=True)
    renders_dir = ws / "renders"
    renders_dir.mkdir(exist_ok=True)

    render_sh = ws / "render.sh"
    if case["track"] == "threejs":
        if in_docker:
            render_sh.write_text(
                "#!/usr/bin/env bash\nset -euo pipefail\n"
                "\"/opt/node/bin/node\" \"/opt/bench/scripts/render_threejs_multiturn.cjs\" \"/workspace/scene.html\" \"/workspace/renders\"\n",
                encoding="utf-8",
            )
        else:
            render_sh.write_text(
                "#!/usr/bin/env bash\nset -euo pipefail\n"
                f"\"{NODE_BIN}\" \"{RENDER_THREEJS_CJS}\" \"{ws}/scene.html\" \"{renders_dir}\"\n",
                encoding="utf-8",
            )
    else:
        if in_docker:
            blender_exe_name = Path(blender_bin).name
            render_sh.write_text(
                "#!/usr/bin/env bash\nset -euo pipefail\n"
                f"\"/opt/blender/{blender_exe_name}\" --background --factory-startup --threads 8 --python \"/opt/bench/scripts/render_blender_multiview_v2.py\" -- \"/workspace/scene.py\" \"/workspace/renders\"\n",
                encoding="utf-8",
            )
        else:
            render_sh.write_text(
                "#!/usr/bin/env bash\nset -euo pipefail\n"
                f"\"{blender_bin}\" --background --factory-startup --threads 8 --python \"{RENDER_BLENDER_PY}\" -- \"{ws}/scene.py\" \"{renders_dir}\"\n",
                encoding="utf-8",
            )
    os.chmod(render_sh, 0o755)
    (ws / "command.json").write_text(
        json.dumps(
            {
                "cmd": cmd[:-1] + ["<task_prompt>"],
                "base_url": base_url,
                "model": model,
                "effort": effort,
                "sandbox": sandbox,
                "sandbox_image": sandbox_image if in_docker else None,
                "sandbox_network": net_mode if in_docker else None,
                "max_turns": max_turns,
                "timeout_s": timeout_s,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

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

    stream_p = ws / "stream.jsonl"
    stderr_p = ws / "stderr.log"
    t0 = time.monotonic()
    timed_out = False
    rc: int | None = None
    try:
        with stream_p.open("w", encoding="utf-8") as fout, stderr_p.open("w", encoding="utf-8") as ferr:
            proc = subprocess.Popen(
                cmd,
                cwd=str(ws),
                env=env,
                stdout=fout,
                stderr=ferr,
                start_new_session=True,
            )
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
    elapsed_s = round(time.monotonic() - t0, 2)

    # Ensure final render exists if the model wrote scene.html / scene.py without re-running render.sh on last edit
    artifact_p = ws / ("scene.html" if case["track"] == "threejs" else "scene.py")
    render_json_p = renders_dir / "render.json"
    if artifact_p.is_file():
        need_render = (not render_json_p.is_file()) or (artifact_p.stat().st_mtime > render_json_p.stat().st_mtime)
        if need_render:
            try:
                if in_docker:
                    fb_cname = f"{container_name}-fb"
                    fb_cmd = build_docker_sandbox_cmd(
                        container_name=fb_cname,
                        image=sandbox_image,
                        network_mode="none",
                        ws=ws,
                        track=case["track"],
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
                        memory=sandbox_memory,
                        pids_limit=sandbox_pids_limit,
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

    rend = {}
    if render_json_p.is_file():
        try:
            rend = json.loads(render_json_p.read_text(encoding="utf-8"))
        except Exception:
            rend = {}

    telem = parse_claude_stream_telemetry(stream_p)
    if judge_cfg is not None and eff_judge_mode == "active":
        judge = judge_single_case_active(
            cfg=judge_cfg,
            case=case,
            ws=ws,
            arm_label=label,
            max_steps=active_max_steps,
            diagnose_root_cause=diagnose_root_cause,
            sandbox_image=sandbox_image,
            blender_bin=blender_bin,
            sandbox_memory=sandbox_memory,
            sandbox_pids_limit=sandbox_pids_limit,
        )
    else:
        judge = judge_single_case(judge_cfg, case, renders_dir, rend)
    (ws / "judge.json").write_text(json.dumps(judge, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    rec = {
        "case_id": case["id"],
        "track": case["track"],
        "tier": case["tier"],
        "category": case["category"],
        "title_zh": case["title_zh"],
        "arm_label": label,
        "model": model,
        "sandbox": sandbox,
        "judge_mode": judge.get("judge_mode") or eff_judge_mode,
        "workspace": str(ws),
        "rc": rc,
        "timed_out": timed_out,
        "elapsed_s": elapsed_s,
        "telemetry": telem,
        "render": rend,
        "judge": judge,
    }
    summary_p.write_text(json.dumps(rec, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"[DONE] [{label}] {case['id']} ({case['tier']}) turns={telem['turns']} out_tok={telem['output_tokens']} "
        f"clean={rend.get('runtime_clean')} non_empty={rend.get('canvas_non_empty')} "
        f"judge={rec['judge_mode']} VLM={judge.get('overall_score')} ({elapsed_s}s)",
        flush=True,
    )
    return rec


def aggregate_metrics(records: list[dict[str, Any]], arms: list[str]) -> dict[str, Any]:
    def _stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(rows)
        if n == 0:
            return {"n": 0}
        pass_n = sum(1 for r in rows if r.get("render", {}).get("runtime_clean") and r.get("render", {}).get("canvas_non_empty"))
        non_empty_n = sum(1 for r in rows if r.get("render", {}).get("canvas_non_empty"))
        vis_ref_n = sum(1 for r in rows if r.get("telemetry", {}).get("did_visual_refinement"))
        scores = [float(r["judge"]["overall_score"]) for r in rows if isinstance(r.get("judge", {}).get("overall_score"), (int, float))]
        turns = [int(r.get("telemetry", {}).get("turns") or 0) for r in rows]
        out_toks = [int(r.get("telemetry", {}).get("output_tokens") or 0) for r in rows]
        times = [float(r.get("elapsed_s") or 0.0) for r in rows]
        return {
            "n": n,
            "clean_pass": pass_n,
            "clean_pass_rate": round(pass_n / n * 100, 1),
            "non_empty": non_empty_n,
            "visual_refinement_rate": round(vis_ref_n / n * 100, 1),
            "mean_vlm": round(sum(scores) / len(scores), 2) if scores else None,
            "mean_turns": round(sum(turns) / n, 1),
            "mean_output_tokens": round(sum(out_toks) / n, 0),
            "mean_elapsed_s": round(sum(times) / n, 1),
        }

    out: dict[str, Any] = {}
    for arm in arms:
        arows = [r for r in records if r["arm_label"] == arm]
        by_track: dict[str, Any] = {}
        for tr in ("threejs", "blender"):
            trows = [r for r in arows if r["track"] == tr]
            if not trows:
                continue
            by_track[tr] = {
                "overall": _stats(trows),
                "by_tier": {tier: _stats([r for r in trows if r["tier"] == tier]) for tier in ("L1", "L2", "L3", "L4") if any(r["tier"] == tier for r in trows)},
            }
        out[arm] = {"overall": _stats(arows), "by_track": by_track}
    return out


def publish_html_dashboard(
    *,
    out_dir: Path,
    cases: list[dict[str, Any]],
    arms: list[str],
    records: list[dict[str, Any]],
    pairwise_map: dict[str, dict[str, Any]],
) -> Path:
    scripts_dir = str(Path(__file__).resolve().parent)
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from bench_3d_report_template import publish_bench_dashboard

    return publish_bench_dashboard(
        out_dir=out_dir,
        cases=cases,
        arms=arms,
        records=records,
        pairwise_map=pairwise_map,
    )


def parse_arm_spec(raw: str) -> tuple[str, str, str]:
    # Format: LABEL=MODEL@BASE_URL
    if "=" not in raw or "@" not in raw:
        raise ValueError(f"Invalid --arm spec {raw!r}; expected LABEL=MODEL@http://host:port")
    label, rest = raw.split("=", 1)
    model, base_url = rest.rsplit("@", 1)
    if not (label.strip() and model.strip() and base_url.startswith(("http://", "https://"))):
        raise ValueError(f"Invalid --arm spec {raw!r}")
    return label.strip(), model.strip(), base_url.strip()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run tiered Three.js + Blender multi-turn visual self-refinement benchmark.")
    ap.add_argument("--cases-json", type=Path, default=DEFAULT_CASES_JSON)
    ap.add_argument("--track", choices=["threejs", "blender", "both"], default="both")
    ap.add_argument("--tiers", default="L1,L2,L3,L4", help="Comma-separated difficulty tiers (default: L1,L2,L3,L4).")
    ap.add_argument("--cases", default="", help="Optional comma-separated case IDs filter.")
    ap.add_argument("--arm", action="append", required=True, help="Repeatable arm spec: LABEL=MODEL@http://127.0.0.1:PORT")
    ap.add_argument("--concurrency-per-arm", type=int, default=2)
    ap.add_argument("--max-turns", type=int, default=0, help="Override per-tier recommended max turns (0=use tier default).")
    ap.add_argument("--timeout", type=int, default=0, help="Override per-tier recommended timeout_s (0=use tier default).")
    ap.add_argument("--effort", default="medium", help="Claude Code --effort level (default: medium).")
    ap.add_argument("--blender-bin", default=DEFAULT_BLENDER_BIN, help="Path to Blender binary (default: $BLENDER_BIN or 'blender').")
    ap.add_argument("--sandbox", choices=["host", "docker"], default="host", help="Execution sandbox mode (host=dir isolation, docker=hard container isolation).")
    ap.add_argument("--sandbox-image", default=DEFAULT_SANDBOX_IMAGE, help=f"Local Docker image for --sandbox docker (default: {DEFAULT_SANDBOX_IMAGE}).")
    ap.add_argument("--sandbox-network", choices=["auto", "bridge", "host"], default="auto", help="Container network mode (auto=host for loopback base_url, bridge for LAN).")
    ap.add_argument("--sandbox-memory", default="16g", help="Per-container memory limit in docker sandbox mode (default: 16g).")
    ap.add_argument("--sandbox-pids-limit", type=int, default=512, help="Per-container PID limit in docker sandbox mode (default: 512).")
    ap.add_argument("--judge-provider", choices=["default", "openai", "kimi", "deepseek", "none"], default="default")
    ap.add_argument("--no-judge", action="store_true", help="Disable VLM judging (alias for --judge-provider none).")
    ap.add_argument(
        "--judge-mode",
        choices=["active", "static"],
        default=None,
        help="VLM judge mode: active (default when --sandbox docker and judge enabled) or static (legacy single-pass).",
    )
    ap.add_argument("--active-max-steps", type=int, default=5, help="Max active judge turns including final verdict (default: 5).")
    ap.add_argument(
        "--no-diagnose-root-cause",
        action="store_true",
        help="Disable Stage-2 frozen-score root-cause diagnosis in --judge-mode active.",
    )
    ap.add_argument("--pairwise", action="store_true", help="Run 3-vote position-swapped blind pairwise GSB (requires 2 arms).")
    ap.add_argument("--out-dir", type=Path, required=True, help="Real output directory (no symlinks).")
    ap.add_argument("--dry-run", action="store_true", help="Validate plan and print resolved tasks without launching agents.")
    args = ap.parse_args(argv)

    reject_symlink_chain(args.out_dir)
    arms = [parse_arm_spec(x) for x in args.arm]
    arm_labels = [a[0] for a in arms]
    effective_provider = "none" if args.no_judge else args.judge_provider
    effective_judge_mode = resolve_effective_judge_mode(args.judge_mode, effective_provider, args.sandbox)
    diagnose_root_cause = not args.no_diagnose_root_cause

    if (args.sandbox == "docker" or effective_judge_mode == "active") and not args.dry_run:
        chk = subprocess.run(["docker", "image", "inspect", args.sandbox_image], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        if chk.returncode != 0:
            raise SystemExit(
                f"Docker sandbox image {args.sandbox_image!r} not found locally. "
                f"Build it first: docker build --network host -f {PROJECT / 'docker' / 'Dockerfile.sandbox'} -t {args.sandbox_image} {PROJECT / 'docker'}"
            )

    doc = json.loads(args.cases_json.read_text(encoding="utf-8"))
    all_cases = doc["cases"]
    want_tiers = {t.strip().upper() for t in args.tiers.split(",") if t.strip()}
    want_ids = {cid.strip() for cid in args.cases.split(",") if cid.strip()}
    selected = [
        c for c in all_cases
        if (args.track == "both" or c["track"] == args.track)
        and c["tier"] in want_tiers
        and (not want_ids or c["id"] in want_ids)
    ]
    if not selected:
        raise SystemExit("No benchmark cases matched filter.")

    blender_ver_label = "5.0" if "5.0" in args.blender_bin else ("4.2" if "4.2" in args.blender_bin else "5.0")
    judge_cfg = None if args.dry_run else resolve_judge_config(effective_provider)

    runs_root = args.out_dir / "runs"
    if args.dry_run:
        plan = [
            run_one_case(
                label=lbl,
                model=mdl,
                base_url=url,
                case=c,
                max_turns_override=args.max_turns,
                timeout_override=args.timeout,
                effort=args.effort,
                blender_bin=args.blender_bin,
                blender_ver_label=blender_ver_label,
                judge_cfg=None,
                runs_root=runs_root,
                sandbox=args.sandbox,
                sandbox_image=args.sandbox_image,
                sandbox_network=args.sandbox_network,
                sandbox_memory=args.sandbox_memory,
                sandbox_pids_limit=args.sandbox_pids_limit,
                judge_mode=effective_judge_mode,
                active_max_steps=args.active_max_steps,
                diagnose_root_cause=diagnose_root_cause,
                dry_run=True,
            )
            for c in selected
            for lbl, mdl, url in arms
        ]
        print(json.dumps({
            "dry_run": True,
            "sandbox": args.sandbox,
            "judge_mode": effective_judge_mode,
            "active_max_steps": args.active_max_steps if effective_judge_mode == "active" else None,
            "diagnose_root_cause": diagnose_root_cause if effective_judge_mode == "active" else None,
            "selected_cases": len(selected),
            "arms": arm_labels,
            "total_jobs": len(plan),
            "sample_jobs": plan[:4],
        }, ensure_ascii=False, indent=2))
        return 0

    args.out_dir.mkdir(parents=True, exist_ok=True)
    runs_root.mkdir(parents=True, exist_ok=True)

    records: list[dict[str, Any]] = []
    rec_lock = threading.Lock()
    pairwise_map: dict[str, dict[str, Any]] = {}

    def _run_arm_pool(lbl: str, mdl: str, url: str) -> None:
        with ThreadPoolExecutor(max_workers=max(1, args.concurrency_per_arm)) as pool:
            futs = [
                pool.submit(
                    run_one_case,
                    label=lbl,
                    model=mdl,
                    base_url=url,
                    case=c,
                    max_turns_override=args.max_turns,
                    timeout_override=args.timeout,
                    effort=args.effort,
                    blender_bin=args.blender_bin,
                    blender_ver_label=blender_ver_label,
                    judge_cfg=judge_cfg,
                    runs_root=runs_root,
                    sandbox=args.sandbox,
                    sandbox_image=args.sandbox_image,
                    sandbox_network=args.sandbox_network,
                    sandbox_memory=args.sandbox_memory,
                    sandbox_pids_limit=args.sandbox_pids_limit,
                    judge_mode=effective_judge_mode,
                    active_max_steps=args.active_max_steps,
                    diagnose_root_cause=diagnose_root_cause,
                    dry_run=False,
                )
                for c in selected
            ]
            for fut in as_completed(futs):
                rec = fut.result()
                with rec_lock:
                    records.append(rec)
                    snap = list(records)
                with PUBLISH_LOCK:
                    publish_html_dashboard(out_dir=args.out_dir, cases=selected, arms=arm_labels, records=snap, pairwise_map=pairwise_map)

    with ThreadPoolExecutor(max_workers=len(arms)) as arm_pool:
        afuts = [arm_pool.submit(_run_arm_pool, lbl, mdl, url) for lbl, mdl, url in arms]
        for af in afuts:
            af.result()

    if args.pairwise and len(arm_labels) == 2 and judge_cfg is not None:
        by_key = {(r["case_id"], r["arm_label"]): r for r in records}
        with ThreadPoolExecutor(max_workers=4) as pw_pool:
            pw_futs = {}
            for c in selected:
                ra = by_key.get((c["id"], arm_labels[0]))
                rb = by_key.get((c["id"], arm_labels[1]))
                if ra and rb:
                    pw_futs[pw_pool.submit(judge_pairwise_blind, judge_cfg, c, arm_labels[0], ra, arm_labels[1], rb)] = c["id"]
            for fut in as_completed(pw_futs):
                pairwise_map[pw_futs[fut]] = fut.result()

    index_p = publish_html_dashboard(out_dir=args.out_dir, cases=selected, arms=arm_labels, records=records, pairwise_map=pairwise_map)
    summary_all = {
        "v": 1,
        "suite": doc.get("suite"),
        "sandbox": args.sandbox,
        "sandbox_image": args.sandbox_image if args.sandbox == "docker" else None,
        "judge_mode": effective_judge_mode,
        "diagnose_root_cause": diagnose_root_cause if effective_judge_mode == "active" else None,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "arms": arm_labels,
        "selected_cases": len(selected),
        "metrics": aggregate_metrics(records, arm_labels),
        "pairwise": pairwise_map,
        "report_html": str(index_p),
    }
    (args.out_dir / "summary_all.json").write_text(json.dumps(summary_all, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary_all, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
