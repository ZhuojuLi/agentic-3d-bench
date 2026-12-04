#!/usr/bin/env python3
"""
Decoupled Active Artifact Judge (`agentic_3d_judge.py`) for `agentic-3d-bench`.

Evaluates first-hand runnable 3D artifacts (`scene.html` for Three.js,
`renders/scene.glb` / `scene.py` for Blender) directly from benchmark run
directories by letting a multimodal VLM judge actively orbit,
zoom, pan, scrub time, click controls, and render custom camera viewpoints
inside a hardened offline Docker sandbox (`bench-3d-sandbox:local`,
`--network none --read-only --cap-drop ALL --user <uid>:<gid>`).

Modes:
  1. Single-arm active judge:
     python3 scripts/agentic_3d_judge.py --run-dir <run_out_dir> [--out-dir <out_dir>]
  2. Blind pairwise A/B active judge:
     python3 scripts/agentic_3d_judge.py --arm-dir A=<dir_a> --arm-dir B=<dir_b> --out-dir <audit_dir>
"""
from __future__ import annotations

import argparse
import base64
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import copy
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading
import time
import tokenize
from typing import Any
import urllib.request

PROJECT = Path(__file__).resolve().parent.parent
DEFAULT_CASES_JSON = PROJECT / "examples" / "sample_bench_cases.json"
NODE_ROOT = Path(os.environ.get("NODE_ROOT", "/usr/local"))
DEFAULT_BLENDER_BIN = os.environ.get("BLENDER_BIN", "blender")
DEFAULT_PLAYWRIGHT_BROWSERS_DIR = Path(
    os.environ.get("PLAYWRIGHT_BROWSERS_PATH") or (Path.home() / ".cache" / "ms-playwright")
)
DEFAULT_SANDBOX_IMAGE = os.environ.get("SANDBOX_IMAGE", "bench-3d-sandbox:local")
INSPECT_THREEJS_CJS = PROJECT / "scripts" / "judge_inspect_threejs.cjs"
INSPECT_BLENDER_PY = PROJECT / "scripts" / "judge_inspect_blender.py"

DEFAULT_PROVIDER_MODELS = {
    "default": "gpt-4o",
    "openai": "gpt-4o",
    "kimi": "kimi-vlm",
    "deepseek": "deepseek-vlm",
}

DEFAULT_JUDGE_MAX_TOKENS = 16384
DEFAULT_MAX_STEPS = 5
DEFAULT_INSPECTOR_TIMEOUT = 180

HOST_PATH_RE = re.compile(r"/(?:mnt|home|Users|tmp|var|opt/bench|usr/local)/[^\s\"'`,;)}\]]+")

THREEJS_ACTIVE_SYSTEM = """You are a strict Art Director and 3D Technical QA Reviewer actively inspecting a live first-hand Three.js r180 3D scene inside an isolated headless browser.
You NEVER see source code or model names — only real screenshots plus anonymized runtime/DOM/3D scene-graph telemetry captured on demand by your `inspect_threejs` tool.

Inspection Strategy:
- You start with an initial overview shot at t=1.0s plus runtime errors, discovered DOM `interactive_controls`, and anonymized `scene_telemetry` (`mesh_count`, `geometry_types` with segment params, `material_types` + `material_features` like transmission/metalness/canvas textures, `lights`, `subject_bbox`, and `motion_telemetry`).
- Use `inspect_threejs` across 2 to 4 targeted turns BEFORE emitting your final verdict:
  1. **Judge-owned camera (`set_camera`)**: Prefer `{type: "set_camera", azimuth_deg, elevation_deg, distance_scale, target_offset: [dx,dy,dz]}` to deterministically inspect rear (`180`), side (`90`), top (`elevation_deg=75`), ground-level (`elevation_deg=5`), and tight close-ups (`distance_scale=0.45..0.55`) — `set_camera` works even if the scene has no OrbitControls or auto-rotates the camera! (You may still use `orbit`/`zoom` to test interactive OrbitControls responsiveness.)
  2. **Animation & motion telemetry**: Scrub timestamps (`set_time`, e.g. `t_sec=0.2`, `2.5`, `4.5`) and cross-check both rendered frames AND deterministic `motion_telemetry` (`moving_part_count`, `top_moving_parts` translation/rotation/emissive deltas).
  3. **Procedural & structural verification**: Cross-check visual silhouettes with `scene_telemetry` (`geometry_types`, `material_features`, `lights`) to verify counts, Lathe/Tube/parametric geometry, canvas textures, metalness/transmission, and light setup without guessing.
  4. **Interactive HUD controls**: If `interactive_controls` exist, call `click` / `set_input` and check BOTH the visual shot AND `hud_state_diffs` to confirm controls truly mutate the 3D scene!
- Note: Each `inspect_threejs` call runs its `actions` sequence deterministically from the initial scene load (so chain `[set_camera(...), set_time(3.0)]` to view animation from a custom angle).

Grading Standards:
- Be strict and evidence-driven. Cite concrete visual and telemetry evidence from your inspection shots.
- Penalize floating/disconnected geometry, clipping/z-fighting, missing prompt parts, broken controls, blank/static frames, or JS console/page errors.

When you have gathered sufficient evidence, respond WITHOUT tool calls and output ONLY ONE valid JSON object with exact keys:
{
  "subject_visibility": <int 1-10>,
  "geometry_physics": <int 1-10>,
  "aesthetic_lighting": <int 1-10>,
  "prompt_alignment": <int 1-10>,
  "animation_quality": <int 1-10>,
  "overall_score": <float 1.0-10.0>,
  "hard_defect": <bool>,
  "defect_tags": [<short snake_case strings>],
  "issues_found": [
    {
      "severity": "critical" | "major" | "minor",
      "category": "geometry" | "grounding" | "material_lighting" | "prompt_alignment" | "animation" | "interactivity" | "runtime",
      "summary": "<concise actionable defect summary>",
      "evidence": "<concrete visual or diagnostic evidence observed>",
      "shot": "<exact relative shot path e.g. judge_shots/step01_rear_180.png>"
    }
  ],
  "verdict_note": "<2-3 concise sentences citing concrete active-inspection evidence>"
}"""

BLENDER_ACTIVE_SYSTEM = """You are a strict Art Director and 3D Technical QA Reviewer actively inspecting a live first-hand procedural Blender 3D artifact inside an isolated headless Blender 5.0 Cycles renderer (with OIDN denoising and high ray bounces enabled).
You NEVER see source code or model names — only real Cycles renders from your chosen camera angles plus exact 3D mesh-surface BVH grounding/contact telemetry (`contact_method`, `min_z_ground_gap`, `floating_part_count`, `floating_parts` with exact surface `gap_m` & `target_offset_hint`) and anonymized `light_inventory` & `material_node_summary`.

Inspection Strategy:
- You start with an initial hero view (48 samples, OIDN denoised) plus 3D BVH grounding, light, and material node diagnostics.
- Use `inspect_blender` across 2 to 4 targeted turns BEFORE emitting your final verdict:
  1. Ground-level contact view (`elevation_deg=5`, `target_offset=[0, 0, -0.4]`, `distance_scale=0.85`) to verify grounding at z=0 with zero floating or sinking, cross-checked against BVH `floating_parts`.
  2. Rear & top-down views (`azimuth_deg=180` or `220`, `elevation_deg=20`; `elevation_deg=80`) to expose backfaces, hollow interiors, and symmetry/proportions.
  3. Close-up joint/seam zoom (`distance_scale=0.45..0.55`, `lens_mm=70`, aiming at joints or any `floating_parts.target_offset_hint`).
  4. Source & lighting fairness: when `cycles_scene_available` is true, prefer `source="cycles_scene"` (preserves procedural shader nodes, emissives, custom lights, world sky, and `use_scene_camera=true`). Check `judge_lit`: if `judge_lit=true`, the scene had no lights/emissives/world sky of its own so fallback studio lights were added; if `judge_lit=false`, the lighting is 100% the scene's own (`light_inventory` shows warm/cool lights and `material_node_summary` shows shader nodes like `LayerWeight`/`Fresnel`/`Emission`/`TexNoise`). Use `source="glb"` only for fast clay geometry checks (never penalize colors from `.glb`).
- Coordinate guide: `azimuth_deg` 40=Front-3/4, 90=Side, 180=Rear, 220=Back-3/4; `elevation_deg` 5=ground-level, 22=3/4 eye-level, 80=top-down; `target_offset=[dx,dy,dz]` is in normalized subject-radius units (`-0.6` z = base/feet, `+0.6` z = top).

Grading Standards:
- Be strict and evidence-driven. Cite concrete visual and telemetry evidence from your custom viewpoints.
- Penalize real BVH-confirmed floating/disconnected geometry, clipping, missing prompt components, broken shading, or inconsistent back/top geometry. Do NOT penalize minor Monte Carlo variance if rendering is otherwise clean.

When you have gathered sufficient evidence, respond WITHOUT tool calls and output ONLY ONE valid JSON object with exact keys:
{
  "subject_visibility": <int 1-10>,
  "geometry_physics": <int 1-10>,
  "aesthetic_lighting": <int 1-10>,
  "prompt_alignment": <int 1-10>,
  "multiview_consistency": <int 1-10>,
  "overall_score": <float 1.0-10.0>,
  "hard_defect": <bool>,
  "defect_tags": [<short snake_case strings>],
  "issues_found": [
    {
      "severity": "critical" | "major" | "minor",
      "category": "geometry" | "grounding" | "material_lighting" | "prompt_alignment" | "multiview" | "runtime",
      "summary": "<concise actionable defect summary>",
      "evidence": "<concrete visual or 3D-geometry evidence observed>",
      "shot": "<exact relative shot path e.g. judge_shots/step01_ground_contact.png>"
    }
  ],
  "verdict_note": "<2-3 concise sentences citing concrete multi-angle active-inspection evidence>"
}"""

STAGE2_ROOT_CAUSE_SYSTEM = """You are a senior 3D Graphics Engineer performing Stage-2 technical root-cause diagnosis on ALREADY-FROZEN QA issues for training/SFT feedback.
IMPORTANT:
- All Stage-1 scores, subscores, hard_defect flags, and issue severities/summaries are PERMANENTLY FROZEN and cannot be altered.
- You receive the list of frozen Stage-1 issues (indexed 0..N-1) and the comment-stripped source code of the artifact.
- For each issue index, inspect the source code and identify the exact concrete technical root cause (e.g. wrong geometry constructor/segments, missing coordinate grounding offset, wrong material parameter/roughness/transmission, missing animation update, wrong shader node connection) and a 1-sentence actionable code fix hint.

Output ONLY ONE valid JSON object with exact keys:
{
  "diagnoses": [
    {
      "index": <int 0..N-1>,
      "root_cause": "<1-2 concise technical sentences citing exact code/parameter/math cause>",
      "fix_hint": "<1 concise concrete code fix>"
    }
  ]
}"""

PAIRWISE_ACTIVE_SYSTEM = """You are a strict, impartial 3D Art Director conducting a BLIND A/B active inspection comparing Candidate A vs Candidate B for the same 3D prompt.
You NEVER see model names, file paths, or source code — only first-hand rendered screenshots and runtime/3D diagnostics from your inspection tool calls.

Inspection Strategy:
- You start with initial overview renders and diagnostics for BOTH Candidate A and Candidate B.
- Actively inspect BOTH candidates using matched viewpoints/actions (pass `candidate="A"` and `candidate="B"`, optionally in parallel tool calls!) to compare:
  - Rear/backface completeness and silhouette accuracy
  - Ground contact (`z=0`), floating/disconnected parts, and close-up joint/seam quality
  - Material/lighting realism and prompt adherence
  - Animation dynamics / interactive controls (Three.js) or multi-view structural integrity & Cycles lighting (Blender)
- Be completely impartial. Do not favor Candidate A or B by position; penalize blank, broken, floating, or error-prone outputs severely.

When you have gathered sufficient comparative evidence, respond WITHOUT tool calls and output ONLY ONE valid JSON object with exact keys:
{
  "winner": "A" | "B" | "TIE",
  "margin": "clear" | "slight" | "tie",
  "candidate_a_score": <float 1.0-10.0>,
  "candidate_b_score": <float 1.0-10.0>,
  "candidate_a_defects": [<short snake_case strings>],
  "candidate_b_defects": [<short snake_case strings>],
  "reason": "<2-3 concise sentences citing concrete active-inspection differences between Candidate A and Candidate B>"
}"""


def reject_symlink_chain(path: Path) -> None:
    cur = path
    for _ in range(len(path.parts) + 2):
        if cur.is_symlink():
            raise ValueError(f"Refusing symlink path in output chain: {cur}")
        if cur == cur.parent:
            break
        cur = cur.parent


def sanitize_no_host_paths(obj: Any) -> Any:
    if isinstance(obj, str):
        return HOST_PATH_RE.sub("<redacted_path>", obj)
    if isinstance(obj, list):
        return [sanitize_no_host_paths(x) for x in obj]
    if isinstance(obj, dict):
        return {str(k): sanitize_no_host_paths(v) for k, v in obj.items()}
    return obj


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


def resolve_judge_config(provider: str = "default") -> dict[str, str]:
    prov = (provider or "default").strip().lower()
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


def parse_arm_dir_spec(raw: str) -> tuple[str, str | None, Path]:
    """Parse `LABEL=/path/to/run_dir` or `LABEL:SOURCE_ARM=/path/to/run_dir`."""
    if "=" not in raw:
        raise ValueError(f"Invalid --arm-dir spec {raw!r}; expected LABEL=/path/to/run_dir")
    lhs, rhs = raw.split("=", 1)
    lhs = lhs.strip()
    run_dir = Path(rhs.strip()).resolve()
    if ":" in lhs:
        label, source_arm = lhs.split(":", 1)
        label, source_arm = label.strip(), source_arm.strip()
    else:
        label, source_arm = lhs, None
    if not label:
        raise ValueError(f"Empty arm label in --arm-dir {raw!r}")
    return label, source_arm or None, run_dir


def assign_blind_slots(
    case_id: str, arm_a_label: str, arm_b_label: str, seed: int = 42
) -> dict[str, Any]:
    digest = hashlib.sha256(f"{seed}:{case_id}".encode("utf-8")).digest()
    swapped = bool(digest[0] & 1)
    if swapped:
        slot_to_arm = {"A": arm_b_label, "B": arm_a_label}
    else:
        slot_to_arm = {"A": arm_a_label, "B": arm_b_label}
    return {
        "swapped": swapped,
        "slot_to_arm": slot_to_arm,
        "arm_to_slot": {v: k for k, v in slot_to_arm.items()},
    }


def unblind_pairwise_verdict(
    winner_slot: str, swapped: bool, arm_a_label: str, arm_b_label: str
) -> dict[str, str]:
    w = str(winner_slot or "TIE").strip().upper()
    if w not in ("A", "B", "TIE"):
        w = "TIE"
    if w == "TIE":
        return {"winner_arm": "TIE", "verdict": "S"}
    # Consistent with run_bench_3d_multiturn: G = arm_b wins, B = arm_a wins, S = TIE
    if (w == "B" and not swapped) or (w == "A" and swapped):
        return {"winner_arm": arm_b_label, "verdict": "G"}
    return {"winner_arm": arm_a_label, "verdict": "B"}


def load_cases_catalog(cases_json: Path) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    doc = json.loads(cases_json.read_text(encoding="utf-8"))
    cases = list(doc.get("cases") or [])
    return cases, {c["id"]: c for c in cases}


def discover_run_artifacts(
    run_dir: Path,
    cases_map: dict[str, dict[str, Any]],
    source_arm_filter: str | None = None,
) -> list[dict[str, Any]]:
    """Discover first-hand runnable 3D artifacts under `<run_dir>/runs/<case>__<arm>/`."""
    runs_root = run_dir / "runs"
    if not runs_root.is_dir():
        return []
    discovered: list[dict[str, Any]] = []
    for ws in sorted(runs_root.iterdir()):
        if not ws.is_dir():
            continue
        case_id: str | None = None
        arm_label: str | None = None
        summary_p = ws / "summary.json"
        if summary_p.is_file():
            try:
                sdoc = json.loads(summary_p.read_text(encoding="utf-8"))
                case_id = sdoc.get("case_id")
                arm_label = sdoc.get("arm_label")
            except Exception:
                pass
        if not case_id or not arm_label:
            if "__" not in ws.name:
                continue
            cand_case, cand_arm = ws.name.rsplit("__", 1)
            if cand_case not in cases_map:
                continue
            case_id = case_id or cand_case
            arm_label = arm_label or cand_arm

        if case_id not in cases_map:
            continue
        if source_arm_filter and arm_label != source_arm_filter:
            continue

        case = cases_map[case_id]
        scene_html = ws / "scene.html"
        scene_glb = ws / "renders" / "scene.glb"
        scene_py = ws / "scene.py"
        discovered.append(
            {
                "case_id": case_id,
                "track": case["track"],
                "tier": case["tier"],
                "arm_label": arm_label,
                "run_dir_name": ws.name,
                "run_ws": ws.resolve(),
                "scene_html": scene_html.resolve() if scene_html.is_file() else None,
                "scene_glb": scene_glb.resolve() if scene_glb.is_file() else None,
                "scene_py": scene_py.resolve() if scene_py.is_file() else None,
            }
        )
    return discovered


def build_judge_sandbox_cmd(
    *,
    container_name: str,
    image: str,
    track: str,
    artifact_path: Path,
    artifact_container_name: str,
    out_dir: Path,
    inner_cmd: list[str],
    blender_bin: str = DEFAULT_BLENDER_BIN,
    memory: str = "16g",
    pids_limit: int = 512,
    playwright_browsers_dir: Path | None = None,
) -> list[str]:
    """Build hardened offline Docker run command for active artifact inspection."""
    uid, gid = os.getuid(), os.getgid()
    pw_dir = (playwright_browsers_dir or DEFAULT_PLAYWRIGHT_BROWSERS_DIR).resolve()

    env_vars = {
        "HOME": "/home/sandbox",
        "TMPDIR": "/tmp",
        "LANG": "C.UTF-8",
        "PATH": "/opt/node/bin:/usr/local/bin:/usr/bin:/bin",
        "BENCH_DOCKER_SANDBOX": "1",
        "OMP_NUM_THREADS": "8",
        "OPENBLAS_NUM_THREADS": "8",
        "MKL_NUM_THREADS": "8",
        "NUMEXPR_NUM_THREADS": "8",
    }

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
        "--network", "none",
        "--tmpfs", "/tmp:rw,size=2g",
        "--tmpfs", f"/home/sandbox:rw,size=512m,uid={uid},gid={gid}",
        "-w", "/judge_out",
        "-v", f"{artifact_path.resolve()}:/artifact/{artifact_container_name}:ro",
        "-v", f"{out_dir.resolve()}:/judge_out:rw",
    ]

    if track == "threejs":
        env_vars["PLAYWRIGHT_BROWSERS_PATH"] = "/opt/ms-playwright"
        cmd.extend([
            "-v", f"{NODE_ROOT.resolve()}:/opt/node:ro",
            "-v", f"{(PROJECT / 'node_modules').resolve()}:/opt/bench/node_modules:ro",
            "-v", f"{INSPECT_THREEJS_CJS.resolve()}:/opt/bench/scripts/judge_inspect_threejs.cjs:ro",
            "-v", f"{pw_dir}:/opt/ms-playwright:ro",
        ])
    elif track == "blender":
        blender_dir = _resolve_blender_path(blender_bin).parent
        cmd.extend([
            "-v", f"{blender_dir}:/opt/blender:ro",
            "-v", f"{INSPECT_BLENDER_PY.resolve()}:/opt/bench/scripts/judge_inspect_blender.py:ro",
        ])
    else:
        raise ValueError(f"Unsupported track: {track!r}")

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


def _make_container_name(tag: str) -> str:
    h = hashlib.sha256(f"{tag}:{time.time_ns()}:{os.getpid()}:{threading.get_ident()}".encode("utf-8")).hexdigest()[:12]
    return f"bench3d-judge-{h}"


def run_threejs_inspector(
    *,
    artifact_html: Path,
    shots_dir: Path,
    actions: list[dict[str, Any]],
    shot_prefix: str,
    prior_shot_name: str | None = None,
    sandbox_image: str = DEFAULT_SANDBOX_IMAGE,
    sandbox_memory: str = "16g",
    sandbox_pids_limit: int = 512,
    timeout_s: int = DEFAULT_INSPECTOR_TIMEOUT,
) -> dict[str, Any]:
    shots_dir.mkdir(parents=True, exist_ok=True)
    plan_name = f"._plan_{shot_prefix}.json"
    report_name = f"._report_{shot_prefix}.json"
    plan_path = shots_dir / plan_name
    report_path = shots_dir / report_name
    plan_doc: dict[str, Any] = {
        "shot_prefix": shot_prefix,
        "viewport": {"width": 960, "height": 540},
        "max_shots": 3,
        "actions": actions[:8],
    }
    if prior_shot_name and (shots_dir / prior_shot_name).is_file():
        plan_doc["prior_shot"] = f"/judge_out/{prior_shot_name}"

    plan_path.write_text(json.dumps(plan_doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    cname = _make_container_name(f"js:{shot_prefix}")
    inner_cmd = [
        "/opt/node/bin/node",
        "/opt/bench/scripts/judge_inspect_threejs.cjs",
        "/artifact/scene.html",
        "/judge_out",
        "--plan", f"/judge_out/{plan_name}",
        "--report", report_name,
    ]
    cmd = build_judge_sandbox_cmd(
        container_name=cname,
        image=sandbox_image,
        track="threejs",
        artifact_path=artifact_html,
        artifact_container_name="scene.html",
        out_dir=shots_dir,
        inner_cmd=inner_cmd,
        memory=sandbox_memory,
        pids_limit=sandbox_pids_limit,
    )

    timed_out = False
    stderr_tail = ""
    rc: int | None = None
    try:
        res = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        rc = res.returncode
        stderr_tail = (res.stderr or "")[-600:]
    except subprocess.TimeoutExpired:
        timed_out = True
        _docker_force_rm(cname)
        rc = -9
    except BaseException:
        _docker_force_rm(cname)
        raise
    finally:
        if timed_out or rc is None:
            _docker_force_rm(cname)

    report: dict[str, Any]
    if report_path.is_file():
        try:
            report = json.loads(report_path.read_text(encoding="utf-8"))
        except Exception as exc:
            report = {
                "inspector": "threejs_active_v1",
                "runtime_clean": False,
                "canvas_non_empty": False,
                "errors": [f"report_parse_error: {exc}"],
                "shots": [],
            }
    else:
        report = {
            "inspector": "threejs_active_v1",
            "runtime_clean": False,
            "canvas_non_empty": False,
            "errors": [f"inspector_failed(rc={rc}, timed_out={timed_out}): {stderr_tail}"],
            "shots": [],
        }

    for tmp_p in (plan_path, report_path):
        try:
            tmp_p.unlink(missing_ok=True)
        except OSError:
            pass
    return sanitize_no_host_paths(report)


def run_blender_inspector(
    *,
    artifact_glb: Path | None,
    artifact_py: Path | None,
    source: str,
    shots_dir: Path,
    views: list[dict[str, Any]],
    shot_prefix: str,
    sandbox_image: str = DEFAULT_SANDBOX_IMAGE,
    blender_bin: str = DEFAULT_BLENDER_BIN,
    sandbox_memory: str = "16g",
    sandbox_pids_limit: int = 512,
    timeout_s: int = DEFAULT_INSPECTOR_TIMEOUT,
) -> dict[str, Any]:
    shots_dir.mkdir(parents=True, exist_ok=True)
    eff_source = source if source in ("glb", "cycles_scene") else "glb"
    if eff_source == "glb" and artifact_glb is not None and artifact_glb.is_file():
        art_path = artifact_glb
        art_name = "scene.glb"
    elif eff_source == "cycles_scene" and artifact_py is not None and artifact_py.is_file():
        art_path = artifact_py
        art_name = "scene.py"
    elif artifact_glb is not None and artifact_glb.is_file():
        eff_source = "glb"
        art_path = artifact_glb
        art_name = "scene.glb"
    elif artifact_py is not None and artifact_py.is_file():
        eff_source = "cycles_scene"
        art_path = artifact_py
        art_name = "scene.py"
    else:
        return {
            "inspector": "blender_active_v1",
            "source": eff_source,
            "runtime_clean": False,
            "canvas_non_empty": False,
            "error": "No Blender artifact (scene.glb or scene.py) available.",
            "shots": [],
        }

    plan_name = f"._plan_{shot_prefix}.json"
    report_name = f"._report_{shot_prefix}.json"
    plan_path = shots_dir / plan_name
    report_path = shots_dir / report_name
    plan_doc = {
        "shot_prefix": shot_prefix,
        "source": eff_source,
        "views": views[:4],
    }
    plan_path.write_text(json.dumps(plan_doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    cname = _make_container_name(f"bl:{shot_prefix}")
    blender_exe = Path(blender_bin).name
    inner_cmd = [
        f"/opt/blender/{blender_exe}",
        "--background",
        "--factory-startup",
        "--threads", "8",
        "--python", "/opt/bench/scripts/judge_inspect_blender.py",
        "--",
        f"/artifact/{art_name}",
        "/judge_out",
        "--source", eff_source,
        "--plan", f"/judge_out/{plan_name}",
        "--report", report_name,
    ]
    cmd = build_judge_sandbox_cmd(
        container_name=cname,
        image=sandbox_image,
        track="blender",
        artifact_path=art_path,
        artifact_container_name=art_name,
        out_dir=shots_dir,
        inner_cmd=inner_cmd,
        blender_bin=blender_bin,
        memory=sandbox_memory,
        pids_limit=sandbox_pids_limit,
    )

    timed_out = False
    stderr_tail = ""
    rc: int | None = None
    try:
        res = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        rc = res.returncode
        stderr_tail = (res.stderr or "")[-600:]
    except subprocess.TimeoutExpired:
        timed_out = True
        _docker_force_rm(cname)
        rc = -9
    except BaseException:
        _docker_force_rm(cname)
        raise
    finally:
        if timed_out or rc is None:
            _docker_force_rm(cname)

    report: dict[str, Any]
    if report_path.is_file():
        try:
            report = json.loads(report_path.read_text(encoding="utf-8"))
        except Exception as exc:
            report = {
                "inspector": "blender_active_v1",
                "source": eff_source,
                "runtime_clean": False,
                "canvas_non_empty": False,
                "error": f"report_parse_error: {exc}",
                "shots": [],
            }
    else:
        report = {
            "inspector": "blender_active_v1",
            "source": eff_source,
            "runtime_clean": False,
            "canvas_non_empty": False,
            "error": f"inspector_failed(rc={rc}, timed_out={timed_out}): {stderr_tail}",
            "shots": [],
        }

    for tmp_p in (plan_path, report_path):
        try:
            tmp_p.unlink(missing_ok=True)
        except OSError:
            pass
    return sanitize_no_host_paths(report)


def get_tool_schemas(track: str, pairwise: bool = False) -> list[dict[str, Any]]:
    if track == "threejs":
        props: dict[str, Any] = {
            "reason": {
                "type": "string",
                "description": "Concise explanation of what geometry, lighting, animation, or UI behavior you are inspecting.",
            },
            "actions": {
                "type": "array",
                "minItems": 1,
                "maxItems": 6,
                "description": (
                    "Ordered sequence of deterministic browser actions starting from the initial scene load. "
                    "Chain e.g. [orbit, zoom] in one call to capture a zoomed rear close-up."
                ),
                "items": {
                    "type": "object",
                    "properties": {
                        "type": {
                            "type": "string",
                            "enum": ["overview", "set_camera", "orbit", "zoom", "pan", "set_time", "click", "set_input"],
                        },
                        "name": {"type": "string", "description": "Short shot label slug."},
                        "azimuth_deg": {"type": "number", "description": "For set_camera: horizontal angle in degrees (0=front +Z, 40=front-3/4, 90=right +X, 180=rear -Z, 270=left)."},
                        "elevation_deg": {"type": "number", "description": "For set_camera: vertical angle in degrees (5=ground-level, 22=3/4, 75=top-down)."},
                        "distance_scale": {"type": "number", "description": "For set_camera: distance multiplier (1.0=full subject, 0.45=tight close-up, 1.5=wide)."},
                        "target_offset": {
                            "type": "array",
                            "items": {"type": "number"},
                            "minItems": 3,
                            "maxItems": 3,
                            "description": "For set_camera: [dx, dy, dz] aim offset in normalized subject-radius units (Y-up: -0.5 y = base, +0.5 y = top).",
                        },
                        "fov_deg": {"type": "number", "description": "Optional camera vertical FOV in degrees for set_camera (18..90)."},
                        "dx": {"type": "number", "description": "Horizontal drag pixels for orbit/pan (e.g. 240=side, 420=rear)."},
                        "dy": {"type": "number", "description": "Vertical drag pixels for orbit/pan (negative raises view, positive lowers)."},
                        "steps": {"type": "integer", "description": "Interpolation steps (default 10 for drag, 4 for zoom)."},
                        "wheel_delta": {"type": "number", "description": "Scroll wheel delta for zoom (negative zooms IN, e.g. -380; positive zooms OUT)."},
                        "t_sec": {"type": "number", "description": "Target virtual clock timestamp in seconds (e.g. 0.2, 2.5, 4.5)."},
                        "dt_sec": {"type": "number", "description": "Relative virtual time advance in seconds."},
                        "selector": {"type": "string", "description": "CSS selector from interactive_controls for click/set_input."},
                        "x": {"type": "number", "description": "Optional viewport X coordinate for click/drag."},
                        "y": {"type": "number", "description": "Optional viewport Y coordinate for click/drag."},
                        "value": {"type": "string", "description": "New value for set_input (sliders/selects/checkboxes)."},
                        "capture": {"type": "boolean", "description": "Whether to capture a screenshot after this action."},
                    },
                    "required": ["type"],
                },
            },
        }
        req = ["reason", "actions"]
        if pairwise:
            props["candidate"] = {
                "type": "string",
                "enum": ["A", "B"],
                "description": "Which anonymized candidate ('A' or 'B') to inspect.",
            }
            req.append("candidate")
        return [
            {
                "type": "function",
                "function": {
                    "name": "inspect_threejs",
                    "description": (
                        "Actively orbit, zoom, pan, scrub animation time, or click/adjust UI controls on the live Three.js 3D scene "
                        "inside an isolated headless browser, returning fresh PNG screenshot(s) and runtime/DOM diagnostics."
                    ),
                    "parameters": {"type": "object", "properties": props, "required": req},
                },
            }
        ]

    # Blender tool schema
    props = {
        "reason": {
            "type": "string",
            "description": "Concise explanation of what viewpoint, seam, ground contact, or lighting aspect you are inspecting.",
        },
        "source": {
            "type": "string",
            "enum": ["glb", "cycles_scene"],
            "description": "'cycles_scene' (recommended when cycles_scene_available=true: preserves procedural Blender shader nodes, custom lights, world sky, and authored camera) or 'glb' (fast geometry-only path on scene.glb; strips procedural node colors).",
        },
        "views": {
            "type": "array",
            "minItems": 1,
            "maxItems": 3,
            "description": "1 to 3 custom Blender Cycles camera viewpoints to render.",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "Short view name slug (e.g. ground_front, rear_180, top_80, joint_closeup)."},
                    "azimuth_deg": {"type": "number", "description": "Horizontal angle in degrees (40=front-3/4, 90=side, 180=rear, 220=back-3/4)."},
                    "elevation_deg": {"type": "number", "description": "Vertical elevation in degrees (5=ground-level, 22=3/4 eye-level, 80=top-down)."},
                    "distance_scale": {"type": "number", "description": "Distance multiplier (1.0=full subject, 0.45=tight close-up, 1.5=wide)."},
                    "target_offset": {
                        "type": "array",
                        "items": {"type": "number"},
                        "minItems": 3,
                        "maxItems": 3,
                        "description": "[dx, dy, dz] aim offset in normalized subject-radius units (-0.6 z = base/feet, +0.6 z = top).",
                    },
                    "lens_mm": {"type": "number", "description": "Focal length in mm (default 50; 75-100 for tight close-ups)."},
                    "width": {"type": "integer", "description": "Render width in px (256..1024, default 640)."},
                    "height": {"type": "integer", "description": "Render height in px (256..1024, default 480)."},
                    "samples": {"type": "integer", "description": "Cycles CPU samples with OIDN denoising (16..64, default 32 inspection / 48 hero)."},
                    "use_scene_camera": {"type": "boolean", "description": "If true with source='cycles_scene', renders the scene's authored hero camera."},
                },
                "required": ["name"],
            },
        },
    }
    req = ["reason", "views"]
    if pairwise:
        props["candidate"] = {
            "type": "string",
            "enum": ["A", "B"],
            "description": "Which anonymized candidate ('A' or 'B') to inspect.",
        }
        req.append("candidate")
    return [
        {
            "type": "function",
            "function": {
                "name": "inspect_blender",
                "description": (
                    "Render judge-requested custom camera viewpoints on the live Blender 3D artifact inside an isolated headless Blender 5.0 "
                    "Cycles sandbox, returning fresh PNG screenshot(s) and 3D grounding/geometry telemetry."
                ),
                "parameters": {"type": "object", "properties": props, "required": req},
            },
        }
    ]


def _img_part(png_path: Path) -> dict[str, Any]:
    b64 = base64.b64encode(png_path.read_bytes()).decode("ascii")
    return {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}}


def call_vlm_chat(
    cfg: dict[str, str],
    messages: list[dict[str, Any]],
    *,
    tools: list[dict[str, Any]] | None = None,
    max_tokens: int = DEFAULT_JUDGE_MAX_TOKENS,
    temperature: float = 0.1,
) -> dict[str, Any]:
    """Call OpenAI-compatible multimodal chat completions with empty-content max_tokens escalation."""
    endpoint = cfg["base_url"].rstrip("/")
    if not endpoint.endswith("/chat/completions"):
        endpoint = endpoint + "/chat/completions"

    payload: dict[str, Any] = {
        "model": cfg["model"],
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max(int(max_tokens), 1),
    }
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"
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
            with opener.open(req, timeout=240) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            choice = body["choices"][0]
            msg = choice["message"]
            txt = (msg.get("content") or "").strip()
            tcs = msg.get("tool_calls") or []
            if not txt and not tcs:
                finish_reason = choice.get("finish_reason")
                cur_mt = int(payload["max_tokens"])
                last_err = f"empty content and no tool_calls (finish_reason={finish_reason}, max_tokens={cur_mt})"
                payload["max_tokens"] = 16384 if cur_mt < 16384 else min(32768, cur_mt + 8192)
                time.sleep(2 * (attempt + 1))
                continue
            return {
                "ok": True,
                "message": msg,
                "finish_reason": choice.get("finish_reason"),
                "usage": body.get("usage") or {},
            }
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {exc}"
        time.sleep(2 * (attempt + 1))
    return {"ok": False, "error": last_err}


def extract_json_dict(text: str) -> dict[str, Any] | None:
    s = (text or "").strip()
    if not s:
        return None
    # Strip markdown code fences if present
    fence = re.search(r"```(?:json)?\s*(\{[\s\S]*?\})\s*```", s, re.IGNORECASE)
    candidates = []
    if fence:
        candidates.append(fence.group(1))
    # Scan from first '{' to last '}'
    m = re.search(r"(\{[\s\S]*\})", s)
    if m:
        candidates.append(m.group(1))
    candidates.append(s)
    for cand in candidates:
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict):
                return obj
        except Exception:
            continue
    return None


def _clamp_int(v: Any, lo: int = 1, hi: int = 10, default: int = 5) -> int:
    try:
        return max(lo, min(hi, int(round(float(v)))))
    except Exception:
        return default


def _clamp_float(v: Any, lo: float = 1.0, hi: float = 10.0, default: float = 5.0) -> float:
    try:
        return round(max(lo, min(hi, float(v))), 2)
    except Exception:
        return default


def _normalize_issues_found(raw_issues: Any) -> list[dict[str, str]]:
    if not isinstance(raw_issues, list):
        return []
    out: list[dict[str, str]] = []
    valid_sev = {"critical", "major", "minor"}
    for item in raw_issues[:12]:
        if isinstance(item, str) and item.strip():
            out.append({
                "severity": "minor",
                "category": "geometry",
                "summary": item.strip()[:200],
                "evidence": "",
                "shot": "",
            })
            continue
        if not isinstance(item, dict):
            continue
        summary = str(item.get("summary") or item.get("issue") or item.get("title") or "").strip()[:240]
        evidence = str(item.get("evidence") or item.get("detail") or "").strip()[:500]
        if not summary and not evidence:
            continue
        sev = str(item.get("severity") or "minor").strip().lower()
        if sev not in valid_sev:
            sev = "major" if sev in ("high", "severe", "hard") else "minor"
        cat = str(item.get("category") or "geometry").strip().lower()[:40]
        shot = str(item.get("shot") or "").strip()[:120]
        if shot and not shot.startswith("judge_shots/") and shot.endswith(".png"):
            shot = f"judge_shots/{Path(shot).name}"
        out.append({
            "severity": sev,
            "category": cat,
            "summary": summary or evidence[:120],
            "evidence": evidence,
            "shot": shot,
        })
    return out


def _strip_shot_step_prefix(filename: str) -> str:
    """Strip one or more leading `candA_` / `stepNN_` / `cN_` prefixes from a shot filename."""
    s = Path(filename).name
    s = re.sub(r"^(?:cand[AB]_)?(?:step\d+_)+(?:c\d+_)?", "", s, flags=re.IGNORECASE)
    return s.lower()


def canonicalize_issue_shots(
    issues: list[dict[str, Any]], valid_shot_relpaths: list[str]
) -> list[dict[str, Any]]:
    """
    Resolve LLM step-prefix typos in `issues_found[].shot` against actual saved
    `judge_shots/*.png` relative paths (exact match -> unique suffix match -> unique basename match).
    """
    if not issues or not valid_shot_relpaths:
        return issues
    valid_set = set(valid_shot_relpaths)
    by_basename: dict[str, list[str]] = {}
    by_suffix: dict[str, list[str]] = {}
    for rel in valid_shot_relpaths:
        bn = Path(rel).name.lower()
        by_basename.setdefault(bn, []).append(rel)
        suf = _strip_shot_step_prefix(bn)
        if suf:
            by_suffix.setdefault(suf, []).append(rel)

    for item in issues:
        if not isinstance(item, dict):
            continue
        raw_shot = str(item.get("shot") or "").strip()
        if not raw_shot:
            continue
        norm = raw_shot
        if not norm.startswith("judge_shots/") and norm.endswith(".png"):
            norm = f"judge_shots/{Path(norm).name}"
        if norm in valid_set:
            item["shot"] = norm
            continue

        bn = Path(norm).name.lower()
        if bn in by_basename and len(by_basename[bn]) == 1:
            item["shot"] = by_basename[bn][0]
            continue

        suf = _strip_shot_step_prefix(bn)
        if suf and suf in by_suffix and len(by_suffix[suf]) == 1:
            item["shot"] = by_suffix[suf][0]
            continue

        # Fallback: check unique suffix containment (e.g. missing or extra step_ prefix)
        if suf and len(suf) >= 6:
            stem = suf[:-4] if suf.endswith(".png") else suf
            matches = [rel for rel in valid_shot_relpaths if stem in _strip_shot_step_prefix(rel)]
            if len(matches) == 1:
                item["shot"] = matches[0]
    return issues


def parse_single_verdict(text: str, track: str) -> dict[str, Any] | None:
    raw = extract_json_dict(text)
    if not raw or "overall_score" not in raw:
        return None
    fifth_key = "animation_quality" if track == "threejs" else "multiview_consistency"
    tags = raw.get("defect_tags")
    if not isinstance(tags, list):
        tags = []
    return {
        "subject_visibility": _clamp_int(raw.get("subject_visibility")),
        "geometry_physics": _clamp_int(raw.get("geometry_physics")),
        "aesthetic_lighting": _clamp_int(raw.get("aesthetic_lighting")),
        "prompt_alignment": _clamp_int(raw.get("prompt_alignment")),
        fifth_key: _clamp_int(raw.get(fifth_key, raw.get("animation_quality", raw.get("multiview_consistency")))),
        "overall_score": _clamp_float(raw.get("overall_score")),
        "hard_defect": bool(raw.get("hard_defect", False)),
        "defect_tags": [str(t).strip() for t in tags if str(t).strip()][:12],
        "issues_found": _normalize_issues_found(raw.get("issues_found")),
        "verdict_note": str(raw.get("verdict_note") or "").strip()[:1000],
    }


def parse_pairwise_verdict(text: str) -> dict[str, Any] | None:
    raw = extract_json_dict(text)
    if not raw or "winner" not in raw:
        return None
    w = str(raw.get("winner") or "TIE").strip().upper()
    if w not in ("A", "B", "TIE"):
        w = "TIE"
    margin = str(raw.get("margin") or ("tie" if w == "TIE" else "slight")).strip().lower()
    if margin not in ("clear", "slight", "tie"):
        margin = "tie" if w == "TIE" else "slight"
    def_a = raw.get("candidate_a_defects")
    def_b = raw.get("candidate_b_defects")
    return {
        "winner_slot": w,
        "margin": margin,
        "candidate_a_score": _clamp_float(raw.get("candidate_a_score")) if raw.get("candidate_a_score") is not None else None,
        "candidate_b_score": _clamp_float(raw.get("candidate_b_score")) if raw.get("candidate_b_score") is not None else None,
        "candidate_a_defects": [str(x).strip() for x in (def_a if isinstance(def_a, list) else []) if str(x).strip()][:10],
        "candidate_b_defects": [str(x).strip() for x in (def_b if isinstance(def_b, list) else []) if str(x).strip()][:10],
        "reason": str(raw.get("reason") or "").strip()[:1200],
    }


def _compact_diagnostics_for_llm(track: str, report: dict[str, Any], cycles_available: bool = False) -> dict[str, Any]:
    if track == "threejs":
        return {
            "runtime_clean": report.get("runtime_clean"),
            "has_canvas": report.get("has_canvas"),
            "canvas_non_empty": report.get("canvas_non_empty"),
            "pixel_stats": report.get("pixel_stats"),
            "pixel_diff_rms": report.get("pixel_diff_rms"),
            "console_errors": (report.get("console_errors") or [])[:5],
            "page_errors": (report.get("page_errors") or [])[:5],
            "action_errors": (report.get("action_errors") or [])[:5],
            "interactive_controls": (report.get("interactive_controls") or [])[:16],
            "scene_telemetry": report.get("scene_telemetry"),
            "motion_telemetry": (report.get("motion_telemetry") or [])[:4],
            "hud_state_diffs": (report.get("hud_state_diffs") or [])[:4],
            "shots": [
                {
                    "name": s.get("name"),
                    "action_type": s.get("action_type"),
                    "t_sec": s.get("t_sec"),
                    "canvas_non_empty": s.get("canvas_non_empty"),
                    "pixel_diff_rms": s.get("pixel_diff_rms"),
                }
                for s in (report.get("shots") or [])
            ],
        }
    return {
        "source": report.get("source"),
        "cycles_scene_available": cycles_available,
        "runtime_clean": report.get("runtime_clean"),
        "canvas_non_empty": report.get("canvas_non_empty"),
        "error": (report.get("error") or "")[:300] if report.get("error") else "",
        "mesh_count": report.get("mesh_count"),
        "vertex_count": report.get("vertex_count"),
        "face_count": report.get("face_count"),
        "bbox_min": report.get("bbox_min"),
        "bbox_max": report.get("bbox_max"),
        "bbox_extents": report.get("bbox_extents"),
        "subject_bbox_extents": report.get("subject_bbox_extents"),
        "min_z_ground_gap": report.get("min_z_ground_gap"),
        "ground_plane_detected": report.get("ground_plane_detected"),
        "contact_method": report.get("contact_method"),
        "contact_eps_m": report.get("contact_eps_m"),
        "total_parts_checked": report.get("total_parts_checked"),
        "grounded_part_count": report.get("grounded_part_count"),
        "floating_part_count": report.get("floating_part_count"),
        "has_floating_parts": report.get("has_floating_parts"),
        "floating_parts": (report.get("floating_parts") or [])[:6],
        "has_custom_lights": report.get("has_custom_lights"),
        "judge_lit": report.get("judge_lit"),
        "has_custom_camera": report.get("has_custom_camera"),
        "denoising_enabled": report.get("denoising_enabled"),
        "denoiser": report.get("denoiser"),
        "cycles_bounces": report.get("cycles_bounces"),
        "light_inventory": (report.get("light_inventory") or [])[:12],
        "material_node_summary": report.get("material_node_summary"),
        "shots": [
            {
                "name": s.get("name"),
                "azimuth_deg": s.get("azimuth_deg"),
                "elevation_deg": s.get("elevation_deg"),
                "distance_scale": s.get("distance_scale"),
                "target_offset": s.get("target_offset"),
                "used_scene_camera": s.get("used_scene_camera"),
                "judge_lit": s.get("judge_lit"),
                "samples": s.get("samples"),
                "mean_lum": s.get("mean_lum"),
                "center_std": s.get("center_std"),
                "canvas_non_empty": s.get("canvas_non_empty"),
            }
            for s in (report.get("shots") or [])
        ],
    }


def _build_assistant_history_msg(msg: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "role": "assistant",
        "content": msg.get("content") or "",
    }
    if msg.get("tool_calls"):
        out["tool_calls"] = msg["tool_calls"]
    if msg.get("reasoning_content") is not None:
        out["reasoning_content"] = msg["reasoning_content"]
    return out


def judge_single_artifact(
    *,
    cfg: dict[str, str],
    case: dict[str, Any],
    artifact: dict[str, Any],
    out_case_dir: Path,
    max_steps: int = DEFAULT_MAX_STEPS,
    sandbox_image: str = DEFAULT_SANDBOX_IMAGE,
    blender_bin: str = DEFAULT_BLENDER_BIN,
    sandbox_memory: str = "16g",
    sandbox_pids_limit: int = 512,
    inspector_timeout: int = DEFAULT_INSPECTOR_TIMEOUT,
) -> dict[str, Any]:
    t0 = time.monotonic()
    track = case["track"]
    shots_dir = out_case_dir / "judge_shots"
    shots_dir.mkdir(parents=True, exist_ok=True)
    inspection_log: list[dict[str, Any]] = []
    all_shot_relpaths: list[str] = []

    # Fast-fail if first-hand runnable artifact is missing completely
    if track == "threejs" and artifact["scene_html"] is None:
        return sanitize_no_host_paths({
            "subject_visibility": 1,
            "geometry_physics": 1,
            "aesthetic_lighting": 1,
            "prompt_alignment": 1,
            "animation_quality": 1,
            "overall_score": 1.0,
            "hard_defect": True,
            "defect_tags": ["missing_artifact"],
            "issues_found": [{"severity": "critical", "category": "runtime", "summary": "Missing scene.html artifact", "evidence": "First-hand scene.html file not found in run directory.", "shot": ""}],
            "verdict_note": "First-hand Three.js scene.html artifact is missing.",
            "judge_mode": "agentic_active_v1",
            "judge_model": cfg["model"],
            "case_id": case["id"],
            "track": track,
            "tier": case["tier"],
            "arm_label": artifact["arm_label"],
            "total_steps": 0,
            "total_shots": 0,
            "elapsed_s": round(time.monotonic() - t0, 2),
            "initial_diagnostics": {"error": "missing scene.html"},
            "inspection_log": [],
        })
    if track == "blender" and artifact["scene_glb"] is None and artifact["scene_py"] is None:
        return sanitize_no_host_paths({
            "subject_visibility": 1,
            "geometry_physics": 1,
            "aesthetic_lighting": 1,
            "prompt_alignment": 1,
            "multiview_consistency": 1,
            "overall_score": 1.0,
            "hard_defect": True,
            "defect_tags": ["missing_artifact"],
            "issues_found": [{"severity": "critical", "category": "runtime", "summary": "Missing Blender artifacts", "evidence": "Neither renders/scene.glb nor scene.py found in run directory.", "shot": ""}],
            "verdict_note": "First-hand Blender scene.glb and scene.py artifacts are missing.",
            "judge_mode": "agentic_active_v1",
            "judge_model": cfg["model"],
            "case_id": case["id"],
            "track": track,
            "tier": case["tier"],
            "arm_label": artifact["arm_label"],
            "total_steps": 0,
            "total_shots": 0,
            "elapsed_s": round(time.monotonic() - t0, 2),
            "initial_diagnostics": {"error": "missing scene.glb and scene.py"},
            "inspection_log": [],
        })

    # Step 0: Initial overview capture inside hardened offline Docker sandbox
    cycles_avail = bool(track == "blender" and artifact["scene_py"] is not None)
    last_shot_name: str | None = None
    if track == "threejs":
        init_actions = [{"type": "overview", "name": "overview", "t_sec": 1.0, "capture": True}]
        init_report = run_threejs_inspector(
            artifact_html=artifact["scene_html"],
            shots_dir=shots_dir,
            actions=init_actions,
            shot_prefix="step00",
            sandbox_image=sandbox_image,
            sandbox_memory=sandbox_memory,
            sandbox_pids_limit=sandbox_pids_limit,
            timeout_s=inspector_timeout,
        )
        init_params: dict[str, Any] = {"actions": init_actions}
    else:
        init_source = "cycles_scene" if artifact["scene_py"] is not None else "glb"
        init_views = [{
            "name": "hero",
            "azimuth_deg": 40.0,
            "elevation_deg": 24.0,
            "distance_scale": 1.15,
            "target_offset": [0.0, 0.0, 0.0],
            "lens_mm": 50.0,
            "width": 768,
            "height": 512,
            "samples": 48,
            "use_scene_camera": bool(init_source == "cycles_scene"),
        }]
        init_report = run_blender_inspector(
            artifact_glb=artifact["scene_glb"],
            artifact_py=artifact["scene_py"],
            source=init_source,
            shots_dir=shots_dir,
            views=init_views,
            shot_prefix="step00",
            sandbox_image=sandbox_image,
            blender_bin=blender_bin,
            sandbox_memory=sandbox_memory,
            sandbox_pids_limit=sandbox_pids_limit,
            timeout_s=inspector_timeout,
        )
        init_params = {"source": init_source, "views": init_views}

    init_diag = _compact_diagnostics_for_llm(track, init_report, cycles_available=cycles_avail)
    init_shot_rels: list[str] = []
    init_shot_paths: list[Path] = []
    for s in (init_report.get("shots") or []):
        fn = s.get("filename")
        if fn and (shots_dir / fn).is_file():
            init_shot_rels.append(f"judge_shots/{fn}")
            init_shot_paths.append(shots_dir / fn)
            last_shot_name = fn
    all_shot_relpaths.extend(init_shot_rels)
    inspection_log.append({
        "step": 0,
        "tool": "initial_overview",
        "reason": "Initial first-hand overview capture",
        "params": init_params,
        "diagnostics": init_diag,
        "shots": init_shot_rels,
    })

    checklist_txt = "\n".join(f"- {item}" for item in (case.get("checklist") or []))
    max_tool_turns = max(1, int(max_steps) - 1)
    init_shots_label = ", ".join(init_shot_rels) if init_shot_rels else "(none captured)"
    user_parts: list[dict[str, Any]] = [
        {
            "type": "text",
            "text": (
                f"Track: {track} | Tier: {case['tier']} ({case.get('category', '')})\n"
                f"Prompt: {case['prompt']}\n"
                f"Technical Checklist:\n{checklist_txt}\n\n"
                f"Initial Step 0 Overview Shot(s): {init_shots_label}\n"
                f"Initial Step 0 Overview Diagnostics:\n{json.dumps(init_diag, ensure_ascii=False, indent=2)}\n\n"
                f"You have up to {max_tool_turns} active inspection turns before your final JSON verdict. "
                "Inspect the scene actively (rear/side/top, ground contact, close-ups, animation timestamps, or UI controls) "
                "before delivering your strict JSON verdict with actionable `issues_found` citing exact `judge_shots/*.png` paths."
            ),
        },
        *[_img_part(p) for p in init_shot_paths],
    ]

    system_prompt = THREEJS_ACTIVE_SYSTEM if track == "threejs" else BLENDER_ACTIVE_SYSTEM
    tools = get_tool_schemas(track, pairwise=False)
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_parts},
    ]

    verdict: dict[str, Any] | None = None
    steps_taken = 0
    last_error = ""

    for turn_idx in range(1, max_steps + 1):
        allow_tools = turn_idx <= max_tool_turns
        resp = call_vlm_chat(
            cfg,
            messages,
            tools=tools if allow_tools else None,
            max_tokens=DEFAULT_JUDGE_MAX_TOKENS,
        )
        if not resp.get("ok"):
            last_error = str(resp.get("error") or "vlm_call_failed")
            break

        msg = resp["message"]
        tcs = msg.get("tool_calls") or []
        content_txt = (msg.get("content") or "").strip()

        if allow_tools and tcs:
            steps_taken += 1
            messages.append(_build_assistant_history_msg(msg))
            turn_new_images: list[tuple[str, Path]] = []

            for call_i, tc in enumerate(tcs[:2]):
                tc_id = tc.get("id") or f"call_{turn_idx}_{call_i}"
                fn_block = tc.get("function") or {}
                fn_name = str(fn_block.get("name") or "")
                raw_args = fn_block.get("arguments") or "{}"
                try:
                    args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                except Exception:
                    args = {}

                reason = str(args.get("reason") or f"step {turn_idx} inspection")
                prefix = f"step{turn_idx:02d}" if call_i == 0 else f"step{turn_idx:02d}_c{call_i}"

                if track == "threejs" and fn_name == "inspect_threejs":
                    actions = args.get("actions") if isinstance(args.get("actions"), list) and args.get("actions") else [{"type": "orbit", "dx": 240, "dy": -20, "name": "orbit", "capture": True}]
                    rep = run_threejs_inspector(
                        artifact_html=artifact["scene_html"],
                        shots_dir=shots_dir,
                        actions=actions,
                        shot_prefix=prefix,
                        prior_shot_name=last_shot_name,
                        sandbox_image=sandbox_image,
                        sandbox_memory=sandbox_memory,
                        sandbox_pids_limit=sandbox_pids_limit,
                        timeout_s=inspector_timeout,
                    )
                    call_params = {"actions": actions}
                elif track == "blender" and fn_name == "inspect_blender":
                    default_src = "cycles_scene" if artifact["scene_py"] is not None else "glb"
                    req_source = str(args.get("source") or default_src).strip().lower()
                    views = args.get("views") if isinstance(args.get("views"), list) and args.get("views") else [{"name": "rear", "azimuth_deg": 180, "elevation_deg": 20, "distance_scale": 1.0}]
                    rep = run_blender_inspector(
                        artifact_glb=artifact["scene_glb"],
                        artifact_py=artifact["scene_py"],
                        source=req_source,
                        shots_dir=shots_dir,
                        views=views,
                        shot_prefix=prefix,
                        sandbox_image=sandbox_image,
                        blender_bin=blender_bin,
                        sandbox_memory=sandbox_memory,
                        sandbox_pids_limit=sandbox_pids_limit,
                        timeout_s=inspector_timeout,
                    )
                    call_params = {"source": rep.get("source", req_source), "views": views}
                else:
                    rep = {"runtime_clean": False, "error": f"Unknown tool {fn_name!r} for track {track!r}", "shots": []}
                    call_params = args

                diag = _compact_diagnostics_for_llm(track, rep, cycles_available=cycles_avail)
                shot_rels: list[str] = []
                for s in (rep.get("shots") or []):
                    fn = s.get("filename")
                    if fn and (shots_dir / fn).is_file():
                        rel = f"judge_shots/{fn}"
                        shot_rels.append(rel)
                        turn_new_images.append((f"{s.get('name') or fn} ({rel})", shots_dir / fn))
                        last_shot_name = fn
                all_shot_relpaths.extend(shot_rels)

                inspection_log.append({
                    "step": turn_idx,
                    "tool": fn_name,
                    "reason": reason,
                    "params": call_params,
                    "diagnostics": diag,
                    "shots": shot_rels,
                })
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc_id,
                    "name": fn_name,
                    "content": json.dumps(diag, ensure_ascii=False),
                })

            remaining = max_tool_turns - turn_idx
            followup_text = (
                f"Attached are the {len(turn_new_images)} fresh screenshot(s) from inspection step {turn_idx}: "
                + ", ".join(lbl for lbl, _ in turn_new_images)
                + ". "
            )
            if remaining > 0:
                followup_text += (
                    f"You have {remaining} inspection turn(s) remaining. Call your inspection tool again if more angles/details are needed, "
                    "or emit ONLY your final strict JSON verdict now."
                )
            else:
                followup_text += (
                    "Your inspection budget is now complete. Output ONLY ONE valid JSON verdict object now (no markdown commentary outside JSON)."
                )
            messages.append({
                "role": "user",
                "content": [
                    {"type": "text", "text": followup_text},
                    *[_img_part(p) for _, p in turn_new_images],
                ],
            })
            continue

        # Model emitted text without tool calls -> try parsing verdict
        parsed = parse_single_verdict(content_txt, track)
        if parsed is not None:
            verdict = parsed
            break

        # Repair attempt if non-JSON text returned
        messages.append(_build_assistant_history_msg(msg))
        messages.append({
            "role": "user",
            "content": "Your previous response was not a valid JSON verdict matching the exact required schema. Output ONLY ONE valid JSON object with the exact required keys now.",
        })
        repair = call_vlm_chat(cfg, messages, tools=None, max_tokens=DEFAULT_JUDGE_MAX_TOKENS)
        if repair.get("ok"):
            parsed = parse_single_verdict((repair["message"].get("content") or "").strip(), track)
            if parsed is not None:
                verdict = parsed
                break
        last_error = f"invalid_verdict_json: {content_txt[:240]}"
        break

    if verdict is None:
        fifth_key = "animation_quality" if track == "threejs" else "multiview_consistency"
        verdict = {
            "subject_visibility": 1,
            "geometry_physics": 1,
            "aesthetic_lighting": 1,
            "prompt_alignment": 1,
            fifth_key: 1,
            "overall_score": 0.0,
            "hard_defect": True,
            "defect_tags": ["judge_error"],
            "issues_found": [],
            "verdict_note": f"Active judge failed: {last_error or 'no verdict emitted'}",
        }
    else:
        canonicalize_issue_shots(verdict.get("issues_found") or [], all_shot_relpaths)

    unique_shots = list(dict.fromkeys(all_shot_relpaths))
    result = {
        **verdict,
        "judge_mode": "agentic_active_v2",
        "judge_model": cfg["model"],
        "case_id": case["id"],
        "track": track,
        "tier": case["tier"],
        "arm_label": artifact["arm_label"],
        "total_steps": steps_taken,
        "total_shots": len(unique_shots),
        "judge_shots": unique_shots,
        "elapsed_s": round(time.monotonic() - t0, 2),
        "initial_diagnostics": init_diag,
        "inspection_log": inspection_log,
    }
    return sanitize_no_host_paths(result)


FROZEN_STAGE1_KEYS = (
    "subject_visibility",
    "geometry_physics",
    "aesthetic_lighting",
    "prompt_alignment",
    "animation_quality",
    "multiview_consistency",
    "overall_score",
    "hard_defect",
    "defect_tags",
    "verdict_note",
)


def _strip_js_comments_preserving_strings(src: str) -> str:
    """Strip // and /* */ comments while preserving single/double/template string literals."""
    out: list[str] = []
    i = 0
    n = len(src)
    while i < n:
        ch = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if ch in ("'", '"', "`"):
            quote = ch
            out.append(ch)
            i += 1
            while i < n:
                c = src[i]
                out.append(c)
                if c == "\\" and i + 1 < n:
                    out.append(src[i + 1])
                    i += 2
                    continue
                i += 1
                if c == quote:
                    break
            continue
        if ch == "/" and nxt == "/":
            i += 2
            while i < n and src[i] != "\n":
                i += 1
            continue
        if ch == "/" and nxt == "*":
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                if src[i] == "\n":
                    out.append("\n")
                i += 1
            i = min(n, i + 2)
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def strip_source_comments(code: str, track: str) -> str:
    """Strip all comments (<!-- -->, //, /* */, #) from source code prior to Stage-2 diagnosis."""
    if track == "blender":
        try:
            lines = code.splitlines(keepends=True)
            # Track exact byte/col spans of COMMENT tokens to remove without touching string literals
            comment_spans: dict[int, list[tuple[int, int]]] = {}
            tok_gen = tokenize.generate_tokens(io.StringIO(code).readline)
            for tok_type, _tok_str, start, end, _line in tok_gen:
                if tok_type == tokenize.COMMENT:
                    comment_spans.setdefault(start[0], []).append((start[1], end[1]))
            cleaned_lines: list[str] = []
            for lineno, ln in enumerate(lines, start=1):
                spans = comment_spans.get(lineno)
                if not spans:
                    cleaned_lines.append(ln)
                    continue
                buf = ln
                for sc, ec in sorted(spans, reverse=True):
                    buf = buf[:sc] + buf[ec:]
                cleaned_lines.append(buf.rstrip(" \t") + ("\n" if ln.endswith("\n") and not buf.endswith("\n") else ""))
            return "".join(cleaned_lines)
        except Exception:
            # Safe fallback if source file has a syntax error
            return "\n".join(re.sub(r"(?m)^\s*#.*$", "", ln) for ln in code.splitlines()) + "\n"

    # Three.js HTML: strip HTML comments first, then JS/CSS // and /* */ comments
    no_html = re.sub(r"<!--[\s\S]*?-->", "", code)
    return _strip_js_comments_preserving_strings(no_html)


def _frozen_stage1_signature(result: dict[str, Any]) -> str:
    core = {k: result.get(k) for k in FROZEN_STAGE1_KEYS if k in result}
    core["issues_core"] = [
        {
            "severity": item.get("severity"),
            "category": item.get("category"),
            "summary": item.get("summary"),
            "evidence": item.get("evidence"),
            "shot": item.get("shot"),
        }
        for item in (result.get("issues_found") or [])
        if isinstance(item, dict)
    ]
    return json.dumps(core, sort_keys=True, ensure_ascii=False)


def diagnose_root_causes_stage2(
    *,
    cfg: dict[str, str],
    track: str,
    stage1_result: dict[str, Any],
    artifact: dict[str, Any],
) -> dict[str, Any]:
    """
    Stage-2 root-cause diagnosis on ALREADY-FROZEN Stage-1 results.
    Deep-copies Stage-1 output, strips comments from source, attaches ONLY
    `root_cause` and `fix_hint` to existing issues, and programmatically asserts
    that all Stage-1 scores/verdict fields are byte-identical before and after.
    """
    t0 = time.monotonic()
    res = copy.deepcopy(stage1_result)
    before_sig = _frozen_stage1_signature(res)

    issues = res.get("issues_found") or []
    src_path = artifact.get("scene_html") if track == "threejs" else artifact.get("scene_py")
    if not issues or src_path is None or not Path(src_path).is_file():
        res["root_cause_diagnosis"] = {
            "ran": True,
            "skipped_reason": "no_issues" if not issues else "missing_source",
            "comments_stripped": True,
            "issues_diagnosed": 0,
            "stage1_scores_frozen_verified": True,
            "elapsed_s": round(time.monotonic() - t0, 2),
        }
        assert _frozen_stage1_signature(res) == before_sig
        return sanitize_no_host_paths(res)

    raw_code = Path(src_path).read_text(encoding="utf-8", errors="replace")
    stripped_code = strip_source_comments(raw_code, track)
    max_chars = 52000
    code_payload = stripped_code if len(stripped_code) <= max_chars else (stripped_code[:max_chars] + "\n/* [truncated] */")

    indexed_issues = [
        {
            "index": idx,
            "severity": item.get("severity"),
            "category": item.get("category"),
            "summary": item.get("summary"),
            "evidence": item.get("evidence"),
            "shot": item.get("shot"),
        }
        for idx, item in enumerate(issues)
    ]

    messages = [
        {"role": "system", "content": STAGE2_ROOT_CAUSE_SYSTEM},
        {
            "role": "user",
            "content": (
                f"Track: {track} | Case: {res.get('case_id')} ({res.get('tier')})\n"
                f"Frozen Stage-1 Issues (diagnose each index 0..{len(indexed_issues) - 1}):\n"
                f"{json.dumps(indexed_issues, ensure_ascii=False, indent=2)}\n\n"
                f"Comment-Stripped Source Code:\n```\n{code_payload}\n```"
            ),
        },
    ]

    resp = call_vlm_chat(cfg, messages, tools=None, max_tokens=DEFAULT_JUDGE_MAX_TOKENS, temperature=0.1)
    diagnosed_count = 0
    diag_error = ""
    if resp.get("ok"):
        parsed = extract_json_dict((resp["message"].get("content") or "").strip())
        diag_list = parsed.get("diagnoses") if isinstance(parsed, dict) else None
        if isinstance(diag_list, list):
            for entry in diag_list:
                if not isinstance(entry, dict):
                    continue
                try:
                    idx = int(entry.get("index"))
                except Exception:
                    continue
                if 0 <= idx < len(issues):
                    rc = str(entry.get("root_cause") or "").strip()[:600]
                    fh = str(entry.get("fix_hint") or "").strip()[:400]
                    if rc:
                        issues[idx]["root_cause"] = rc
                        if fh:
                            issues[idx]["fix_hint"] = fh
                        diagnosed_count += 1
        else:
            diag_error = "invalid_stage2_json"
    else:
        diag_error = str(resp.get("error") or "stage2_vlm_failed")

    after_sig = _frozen_stage1_signature(res)
    if before_sig != after_sig:
        raise AssertionError("Stage-2 root-cause diagnosis mutated frozen Stage-1 score/verdict fields!")

    res["root_cause_diagnosis"] = {
        "ran": True,
        "comments_stripped": True,
        "issues_total": len(issues),
        "issues_diagnosed": diagnosed_count,
        "stage1_scores_frozen_verified": True,
        "error": diag_error,
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
    return sanitize_no_host_paths(res)


def build_compatible_judge_json(active_result: dict[str, Any]) -> dict[str, Any]:
    """
    Build a `ws/judge.json`-compatible verdict payload from an Active Judge v2 result,
    preserving all legacy keys (`overall_score`, 5 subscores, `hard_defect`, `defect_tags`,
    `verdict_note`, `judge_model`) plus v2 active fields (`judge_mode="active_v2"`,
    `issues_found`, `inspection_log`, `judge_shots`, `stage2_root_cause`,
    `stage1_scores_frozen_verified`).
    """
    track = active_result.get("track") or ("threejs" if "animation_quality" in active_result else "blender")
    fifth_key = "animation_quality" if track == "threejs" else "multiview_consistency"
    shots = list(active_result.get("judge_shots") or [])
    if not shots:
        seen: list[str] = []
        for entry in active_result.get("inspection_log") or []:
            for s in entry.get("shots") or []:
                if s not in seen:
                    seen.append(s)
        shots = seen
    rcd = active_result.get("root_cause_diagnosis") or {}
    payload: dict[str, Any] = {
        "subject_visibility": active_result.get("subject_visibility"),
        "geometry_physics": active_result.get("geometry_physics"),
        "aesthetic_lighting": active_result.get("aesthetic_lighting"),
        "prompt_alignment": active_result.get("prompt_alignment"),
        fifth_key: active_result.get(fifth_key),
        "overall_score": active_result.get("overall_score"),
        "hard_defect": bool(active_result.get("hard_defect", False)),
        "defect_tags": list(active_result.get("defect_tags") or []),
        "verdict_note": str(active_result.get("verdict_note") or ""),
        "judge_model": active_result.get("judge_model"),
        "judge_mode": "active_v2",
        "total_steps": active_result.get("total_steps", 0),
        "total_shots": len(shots),
        "judge_shots": shots,
        "issues_found": copy.deepcopy(active_result.get("issues_found") or []),
        "inspection_log": copy.deepcopy(active_result.get("inspection_log") or []),
        "stage2_root_cause": copy.deepcopy(rcd) if rcd else None,
        "stage1_scores_frozen_verified": bool(rcd.get("stage1_scores_frozen_verified", True)),
    }
    return sanitize_no_host_paths(payload)


def evaluate_single_case_active(
    *,
    cfg: dict[str, str],
    case: dict[str, Any],
    ws: Path,
    arm_label: str,
    out_case_dir: Path | None = None,
    max_steps: int = DEFAULT_MAX_STEPS,
    diagnose_root_cause: bool = True,
    sandbox_image: str = DEFAULT_SANDBOX_IMAGE,
    blender_bin: str = DEFAULT_BLENDER_BIN,
    sandbox_memory: str = "16g",
    sandbox_pids_limit: int = 512,
    inspector_timeout: int = DEFAULT_INSPECTOR_TIMEOUT,
) -> dict[str, Any]:
    """
    Reusable single-case entry point for `run_bench_3d_multiturn.py --judge-mode active`.
    Runs Stage-1 black-box active inspection inside hardened offline Docker (`--network none`),
    optionally runs Stage-2 frozen-score root-cause diagnosis on comment-stripped source,
    writes `<out_case_dir>/agentic_judge.json` + `<out_case_dir>/judge_shots/*.png`,
    and returns the full active judge record.
    """
    ws_resolved = ws.resolve()
    target_dir = (out_case_dir or ws_resolved).resolve()
    target_dir.mkdir(parents=True, exist_ok=True)

    scene_html = ws_resolved / "scene.html"
    scene_glb = ws_resolved / "renders" / "scene.glb"
    scene_py = ws_resolved / "scene.py"
    artifact = {
        "case_id": case["id"],
        "track": case["track"],
        "tier": case["tier"],
        "arm_label": arm_label,
        "run_dir_name": ws_resolved.name,
        "run_ws": ws_resolved,
        "scene_html": scene_html if scene_html.is_file() else None,
        "scene_glb": scene_glb if scene_glb.is_file() else None,
        "scene_py": scene_py if scene_py.is_file() else None,
    }

    res = judge_single_artifact(
        cfg=cfg,
        case=case,
        artifact=artifact,
        out_case_dir=target_dir,
        max_steps=max_steps,
        sandbox_image=sandbox_image,
        blender_bin=blender_bin,
        sandbox_memory=sandbox_memory,
        sandbox_pids_limit=sandbox_pids_limit,
        inspector_timeout=inspector_timeout,
    )
    if diagnose_root_cause and "judge_error" not in (res.get("defect_tags") or []):
        res = diagnose_root_causes_stage2(
            cfg=cfg,
            track=case["track"],
            stage1_result=res,
            artifact=artifact,
        )
    (target_dir / "agentic_judge.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return res


def judge_pairwise_artifacts(
    *,
    cfg: dict[str, str],
    case: dict[str, Any],
    arm_a_label: str,
    art_a: dict[str, Any],
    arm_b_label: str,
    art_b: dict[str, Any],
    out_case_dir: Path,
    seed: int = 42,
    max_steps: int = DEFAULT_MAX_STEPS,
    sandbox_image: str = DEFAULT_SANDBOX_IMAGE,
    blender_bin: str = DEFAULT_BLENDER_BIN,
    sandbox_memory: str = "16g",
    sandbox_pids_limit: int = 512,
    inspector_timeout: int = DEFAULT_INSPECTOR_TIMEOUT,
) -> dict[str, Any]:
    t0 = time.monotonic()
    track = case["track"]
    shots_dir = out_case_dir / "judge_shots"
    shots_dir.mkdir(parents=True, exist_ok=True)

    blind = assign_blind_slots(case["id"], arm_a_label, arm_b_label, seed=seed)
    slot_artifacts = {
        "A": art_b if blind["swapped"] else art_a,
        "B": art_a if blind["swapped"] else art_b,
    }
    last_shot_by_slot: dict[str, str | None] = {"A": None, "B": None}
    inspection_log: list[dict[str, Any]] = []
    all_shot_relpaths: list[str] = []

    def _run_slot_inspector(slot: str, prefix: str, args: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any], list[tuple[str, Path]]]:
        art = slot_artifacts[slot]
        cycles_avail = bool(track == "blender" and art["scene_py"] is not None)
        if track == "threejs":
            if art["scene_html"] is None:
                rep = {"runtime_clean": False, "canvas_non_empty": False, "errors": ["missing scene.html"], "shots": []}
            else:
                actions = args.get("actions") if isinstance(args.get("actions"), list) and args.get("actions") else [{"type": "overview", "name": "overview", "t_sec": 1.0, "capture": True}]
                rep = run_threejs_inspector(
                    artifact_html=art["scene_html"],
                    shots_dir=shots_dir,
                    actions=actions,
                    shot_prefix=prefix,
                    prior_shot_name=last_shot_by_slot[slot],
                    sandbox_image=sandbox_image,
                    sandbox_memory=sandbox_memory,
                    sandbox_pids_limit=sandbox_pids_limit,
                    timeout_s=inspector_timeout,
                )
        else:
            req_src = str(args.get("source") or ("glb" if art["scene_glb"] is not None else "cycles_scene")).strip().lower()
            views = args.get("views") if isinstance(args.get("views"), list) and args.get("views") else [{"name": "hero", "azimuth_deg": 40.0, "elevation_deg": 24.0, "distance_scale": 1.0, "width": 640, "height": 480, "samples": 16}]
            rep = run_blender_inspector(
                artifact_glb=art["scene_glb"],
                artifact_py=art["scene_py"],
                source=req_src,
                shots_dir=shots_dir,
                views=views,
                shot_prefix=prefix,
                sandbox_image=sandbox_image,
                blender_bin=blender_bin,
                sandbox_memory=sandbox_memory,
                sandbox_pids_limit=sandbox_pids_limit,
                timeout_s=inspector_timeout,
            )
        diag = _compact_diagnostics_for_llm(track, rep, cycles_available=cycles_avail)
        imgs: list[tuple[str, Path]] = []
        for s in (rep.get("shots") or []):
            fn = s.get("filename")
            if fn and (shots_dir / fn).is_file():
                last_shot_by_slot[slot] = fn
                imgs.append((f"Candidate {slot} {s.get('name') or fn} (judge_shots/{fn})", shots_dir / fn))
        return rep, diag, imgs

    # Step 0: Overview for BOTH Candidate A and Candidate B
    init_diag_by_slot: dict[str, dict[str, Any]] = {}
    init_imgs_by_slot: dict[str, list[tuple[str, Path]]] = {}
    init_args = (
        {"actions": [{"type": "overview", "name": "overview", "t_sec": 1.0, "capture": True}]}
        if track == "threejs"
        else {"source": "glb", "views": [{"name": "hero", "azimuth_deg": 40.0, "elevation_deg": 24.0, "distance_scale": 1.0, "width": 640, "height": 480, "samples": 16}]}
    )
    for slot in ("A", "B"):
        _, diag, imgs = _run_slot_inspector(slot, f"cand{slot}_step00", init_args)
        init_diag_by_slot[slot] = diag
        init_imgs_by_slot[slot] = imgs
        rels = [f"judge_shots/{p.name}" for _, p in imgs]
        all_shot_relpaths.extend(rels)
        inspection_log.append({
            "step": 0,
            "candidate": slot,
            "tool": "initial_overview",
            "reason": f"Initial overview capture for Candidate {slot}",
            "params": init_args,
            "diagnostics": diag,
            "shots": rels,
        })

    checklist_txt = "\n".join(f"- {item}" for item in (case.get("checklist") or []))
    max_tool_turns = max(1, int(max_steps) - 1)
    user_parts: list[dict[str, Any]] = [
        {
            "type": "text",
            "text": (
                f"Track: {track} | Tier: {case['tier']} ({case.get('category', '')})\n"
                f"Prompt: {case['prompt']}\n"
                f"Technical Checklist:\n{checklist_txt}\n\n"
                f"--- Candidate A Initial Diagnostics ---\n{json.dumps(init_diag_by_slot['A'], ensure_ascii=False, indent=2)}\n"
            ),
        },
        *[_img_part(p) for _, p in init_imgs_by_slot["A"]],
        {
            "type": "text",
            "text": f"--- Candidate B Initial Diagnostics ---\n{json.dumps(init_diag_by_slot['B'], ensure_ascii=False, indent=2)}\n",
        },
        *[_img_part(p) for _, p in init_imgs_by_slot["B"]],
        {
            "type": "text",
            "text": (
                f"You have up to {max_tool_turns} active inspection turns to compare Candidate A vs Candidate B "
                "(you may issue matched tool calls for both 'A' and 'B' in the same turn) before outputting your blind JSON verdict."
            ),
        },
    ]

    tools = get_tool_schemas(track, pairwise=True)
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": PAIRWISE_ACTIVE_SYSTEM},
        {"role": "user", "content": user_parts},
    ]

    pw_verdict: dict[str, Any] | None = None
    steps_taken = 0
    last_error = ""

    for turn_idx in range(1, max_steps + 1):
        allow_tools = turn_idx <= max_tool_turns
        resp = call_vlm_chat(
            cfg,
            messages,
            tools=tools if allow_tools else None,
            max_tokens=DEFAULT_JUDGE_MAX_TOKENS,
        )
        if not resp.get("ok"):
            last_error = str(resp.get("error") or "vlm_call_failed")
            break
        msg = resp["message"]
        tcs = msg.get("tool_calls") or []
        content_txt = (msg.get("content") or "").strip()

        if allow_tools and tcs:
            steps_taken += 1
            messages.append(_build_assistant_history_msg(msg))
            turn_imgs: list[tuple[str, Path]] = []

            for call_i, tc in enumerate(tcs[:4]):
                tc_id = tc.get("id") or f"call_{turn_idx}_{call_i}"
                fn_block = tc.get("function") or {}
                fn_name = str(fn_block.get("name") or "")
                raw_args = fn_block.get("arguments") or "{}"
                try:
                    args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                except Exception:
                    args = {}

                slot = str(args.get("candidate") or "A").strip().upper()
                if slot not in ("A", "B"):
                    slot = "A"
                reason = str(args.get("reason") or f"step {turn_idx} inspection")
                prefix = f"cand{slot}_step{turn_idx:02d}" if call_i < 2 else f"cand{slot}_step{turn_idx:02d}_c{call_i}"
                _, diag, imgs = _run_slot_inspector(slot, prefix, args)
                rels = [f"judge_shots/{p.name}" for _, p in imgs]
                all_shot_relpaths.extend(rels)
                turn_imgs.extend(imgs)

                inspection_log.append({
                    "step": turn_idx,
                    "candidate": slot,
                    "tool": fn_name,
                    "reason": reason,
                    "params": {k: v for k, v in args.items() if k != "reason"},
                    "diagnostics": diag,
                    "shots": rels,
                })
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc_id,
                    "name": fn_name,
                    "content": json.dumps({"candidate": slot, **diag}, ensure_ascii=False),
                })

            remaining = max_tool_turns - turn_idx
            ftxt = (
                f"Attached are {len(turn_imgs)} fresh inspection screenshot(s): "
                + ", ".join(lbl for lbl, _ in turn_imgs)
                + ". "
            )
            if remaining > 0:
                ftxt += f"{remaining} inspection turn(s) remaining; inspect further or output ONLY your blind JSON verdict now."
            else:
                ftxt += "Inspection budget complete. Output ONLY ONE valid blind pairwise JSON verdict object now."
            messages.append({
                "role": "user",
                "content": [{"type": "text", "text": ftxt}, *[_img_part(p) for _, p in turn_imgs]],
            })
            continue

        parsed = parse_pairwise_verdict(content_txt)
        if parsed is not None:
            pw_verdict = parsed
            break

        messages.append(_build_assistant_history_msg(msg))
        messages.append({
            "role": "user",
            "content": "Your response was not valid JSON matching the pairwise schema. Output ONLY ONE valid JSON object now.",
        })
        repair = call_vlm_chat(cfg, messages, tools=None, max_tokens=DEFAULT_JUDGE_MAX_TOKENS)
        if repair.get("ok"):
            parsed = parse_pairwise_verdict((repair["message"].get("content") or "").strip())
            if parsed is not None:
                pw_verdict = parsed
                break
        last_error = f"invalid_pairwise_json: {content_txt[:240]}"
        break

    if pw_verdict is None:
        pw_verdict = {
            "winner_slot": "TIE",
            "margin": "tie",
            "candidate_a_score": None,
            "candidate_b_score": None,
            "candidate_a_defects": ["judge_error"],
            "candidate_b_defects": ["judge_error"],
            "reason": f"Pairwise active judge failed: {last_error or 'no verdict emitted'}",
            "judge_error": True,
        }

    unblinded = unblind_pairwise_verdict(
        pw_verdict["winner_slot"], blind["swapped"], arm_a_label, arm_b_label
    )
    return sanitize_no_host_paths({
        "judge_mode": "agentic_pairwise_blind_v1",
        "judge_model": cfg["model"],
        "case_id": case["id"],
        "track": track,
        "tier": case["tier"],
        "baseline_arm": arm_a_label,
        "candidate_arm": arm_b_label,
        "swapped": blind["swapped"],
        "slot_assignment": blind["slot_to_arm"],
        "verdict": unblinded["verdict"],
        "winner_arm": unblinded["winner_arm"],
        **pw_verdict,
        "total_steps": steps_taken,
        "total_shots": len(all_shot_relpaths),
        "elapsed_s": round(time.monotonic() - t0, 2),
        "inspection_log": inspection_log,
    })


def aggregate_single_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    def _stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(rows)
        if n == 0:
            return {"n": 0}
        valid = [r for r in rows if "judge_error" not in (r.get("defect_tags") or [])]
        scores = [float(r["overall_score"]) for r in valid if isinstance(r.get("overall_score"), (int, float))]
        hard_defects = sum(1 for r in rows if r.get("hard_defect"))
        issues_total = sum(len(r.get("issues_found") or []) for r in rows)
        steps = [int(r.get("total_steps") or 0) for r in rows]
        shots = [int(r.get("total_shots") or 0) for r in rows]
        elapsed = [float(r.get("elapsed_s") or 0.0) for r in rows]
        return {
            "n": n,
            "judged_ok": len(valid),
            "judge_errors": n - len(valid),
            "mean_overall_score": round(sum(scores) / len(scores), 2) if scores else None,
            "hard_defect_count": hard_defects,
            "total_issues_found": issues_total,
            "mean_steps": round(sum(steps) / n, 2),
            "mean_shots": round(sum(shots) / n, 2),
            "mean_elapsed_s": round(sum(elapsed) / n, 2),
        }

    arms = sorted({r["arm_label"] for r in records})
    by_arm: dict[str, Any] = {}
    for arm in arms:
        arows = [r for r in records if r["arm_label"] == arm]
        by_track: dict[str, Any] = {}
        for tr in ("threejs", "blender"):
            trows = [r for r in arows if r["track"] == tr]
            if not trows:
                continue
            by_track[tr] = {
                "overall": _stats(trows),
                "by_tier": {
                    tier: _stats([r for r in trows if r["tier"] == tier])
                    for tier in ("L1", "L2", "L3", "L4")
                    if any(r["tier"] == tier for r in trows)
                },
            }
        by_arm[arm] = {"overall": _stats(arows), "by_track": by_track}
    return {
        "mode": "single_arm",
        "arms": arms,
        "total_records": len(records),
        "metrics": by_arm,
        "cases": [
            {
                "case_id": r["case_id"],
                "arm_label": r["arm_label"],
                "track": r["track"],
                "tier": r["tier"],
                "overall_score": r.get("overall_score"),
                "hard_defect": r.get("hard_defect"),
                "total_steps": r.get("total_steps"),
                "total_shots": r.get("total_shots"),
                "elapsed_s": r.get("elapsed_s"),
                "defect_tags": r.get("defect_tags") or [],
                "issues_found_count": len(r.get("issues_found") or []),
            }
            for r in sorted(records, key=lambda x: (x["arm_label"], x["track"], x["tier"], x["case_id"]))
        ],
    }


def aggregate_pairwise_summary(
    records: list[dict[str, Any]], arm_a_label: str, arm_b_label: str
) -> dict[str, Any]:
    def _gsb(rows: list[dict[str, Any]]) -> dict[str, Any]:
        c = Counter(r.get("verdict", "S") for r in rows)
        n = len(rows)
        return {
            "n": n,
            "G": c["G"],
            "S": c["S"],
            "B": c["B"],
            "win_rate_pct": round((c["G"] + 0.5 * c["S"]) / n * 100.0, 1) if n else None,
            "mean_steps": round(sum(int(r.get("total_steps") or 0) for r in rows) / n, 2) if n else 0,
            "mean_shots": round(sum(int(r.get("total_shots") or 0) for r in rows) / n, 2) if n else 0,
        }

    by_track: dict[str, Any] = {}
    for tr in ("threejs", "blender"):
        trows = [r for r in records if r["track"] == tr]
        if trows:
            by_track[tr] = {
                "overall": _gsb(trows),
                "by_tier": {
                    tier: _gsb([r for r in trows if r["tier"] == tier])
                    for tier in ("L1", "L2", "L3", "L4")
                    if any(r["tier"] == tier for r in trows)
                },
            }
    return {
        "mode": "pairwise_blind",
        "baseline_arm": arm_a_label,
        "candidate_arm": arm_b_label,
        "overall": _gsb(records),
        "by_track": by_track,
        "cases": [
            {
                "case_id": r["case_id"],
                "track": r["track"],
                "tier": r["tier"],
                "verdict": r.get("verdict"),
                "winner_arm": r.get("winner_arm"),
                "margin": r.get("margin"),
                "swapped": r.get("swapped"),
                "total_steps": r.get("total_steps"),
                "total_shots": r.get("total_shots"),
            }
            for r in sorted(records, key=lambda x: (x["track"], x["tier"], x["case_id"]))
        ],
    }


def _is_valid_cached_judge(path: Path, pairwise: bool, require_root_cause: bool = False) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(doc, dict):
            return None
        if pairwise:
            if doc.get("judge_error") or "verdict" not in doc:
                return None
            return doc
        if "judge_error" in (doc.get("defect_tags") or []) or not isinstance(doc.get("overall_score"), (int, float)):
            return None
        if require_root_cause and not bool((doc.get("root_cause_diagnosis") or {}).get("ran")):
            return None
        return doc
    except Exception:
        return None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Decoupled Active Artifact VLM Judge v2 for agentic-3d-bench."
    )
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--run-dir",
        type=Path,
        help="Single-arm mode: benchmark run output directory containing runs/<case>__<arm>/.",
    )
    mode.add_argument(
        "--arm-dir",
        action="append",
        help="Blind pairwise A/B mode (pass twice): LABEL=/path/to/run_dir (or LABEL:SOURCE_ARM=/path).",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output directory for agentic_judge.json, judge_shots/, and agentic_summary.json. Required for --arm-dir; optional for --run-dir.",
    )
    ap.add_argument("--cases-json", type=Path, default=DEFAULT_CASES_JSON)
    ap.add_argument("--track", choices=["threejs", "blender", "both"], default="both")
    ap.add_argument("--tiers", default="L1,L2,L3,L4", help="Comma-separated tier filter (default: L1,L2,L3,L4).")
    ap.add_argument("--cases", default="", help="Optional comma-separated case IDs filter.")
    ap.add_argument("--arm", default="", help="Optional arm label filter in --run-dir mode.")
    ap.add_argument("--judge-provider", choices=["default", "openai", "kimi", "deepseek"], default="default")
    ap.add_argument("--max-steps", type=int, default=DEFAULT_MAX_STEPS, help="Max turns including final verdict (default: 5 = up to 4 inspection turns + verdict).")
    ap.add_argument("--concurrency", type=int, default=2, help="Parallel cases to judge concurrently (default: 2).")
    ap.add_argument("--resume", action="store_true", help="Skip cases that already have a valid agentic_judge.json.")
    ap.add_argument("--seed", type=int, default=42, help="Deterministic seed for blind A/B slot swap (default: 42).")
    ap.add_argument("--sandbox-image", default=DEFAULT_SANDBOX_IMAGE)
    ap.add_argument("--sandbox-memory", default="16g")
    ap.add_argument("--sandbox-pids-limit", type=int, default=512)
    ap.add_argument("--blender-bin", default=DEFAULT_BLENDER_BIN)
    ap.add_argument("--inspector-timeout", type=int, default=DEFAULT_INSPECTOR_TIMEOUT)
    ap.add_argument(
        "--diagnose-root-cause",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Stage 2 (default ON; disable with --no-diagnose-root-cause): after freezing Stage-1 scores/issues, run one text-only call on comment-stripped source to attach root_cause & fix_hint.",
    )
    ap.add_argument("--dry-run", action="store_true", help="Validate artifacts, blind slots, and Docker sandbox commands without running.")
    args = ap.parse_args(argv)

    want_tiers = {t.strip().upper() for t in args.tiers.split(",") if t.strip()}
    want_ids = {cid.strip() for cid in args.cases.split(",") if cid.strip()}
    _, cases_map = load_cases_catalog(args.cases_json)

    def _matches(c: dict[str, Any]) -> bool:
        return (
            (args.track == "both" or c["track"] == args.track)
            and c["tier"] in want_tiers
            and (not want_ids or c["id"] in want_ids)
        )

    if not args.dry_run:
        chk = subprocess.run(
            ["docker", "image", "inspect", args.sandbox_image],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )
        if chk.returncode != 0:
            raise SystemExit(
                f"Docker sandbox image {args.sandbox_image!r} not found locally."
            )

    if args.run_dir:
        run_dir = args.run_dir.resolve()
        out_root = args.out_dir.resolve() if args.out_dir else None
        if out_root is not None:
            reject_symlink_chain(out_root)
        else:
            reject_symlink_chain(run_dir)

        artifacts = [
            a
            for a in discover_run_artifacts(run_dir, cases_map, source_arm_filter=(args.arm or None))
            if _matches(cases_map[a["case_id"]])
        ]
        if not artifacts:
            raise SystemExit(f"No matching artifacts found under {run_dir / 'runs'}")

        if args.dry_run:
            previews = []
            for a in artifacts[:4]:
                c = cases_map[a["case_id"]]
                out_case = (out_root / "runs" / a["run_dir_name"]) if out_root else a["run_ws"]
                if c["track"] == "threejs" and a["scene_html"] is not None:
                    cmd_prev = build_judge_sandbox_cmd(
                        container_name="bench3d-judge-dryrun",
                        image=args.sandbox_image,
                        track="threejs",
                        artifact_path=a["scene_html"],
                        artifact_container_name="scene.html",
                        out_dir=out_case / "judge_shots",
                        inner_cmd=["/opt/node/bin/node", "/opt/bench/scripts/judge_inspect_threejs.cjs", "/artifact/scene.html", "/judge_out"],
                        memory=args.sandbox_memory,
                        pids_limit=args.sandbox_pids_limit,
                    )
                elif c["track"] == "blender" and (a["scene_glb"] is not None or a["scene_py"] is not None):
                    art_p = a["scene_glb"] or a["scene_py"]
                    art_nm = "scene.glb" if a["scene_glb"] is not None else "scene.py"
                    cmd_prev = build_judge_sandbox_cmd(
                        container_name="bench3d-judge-dryrun",
                        image=args.sandbox_image,
                        track="blender",
                        artifact_path=art_p,
                        artifact_container_name=art_nm,
                        out_dir=out_case / "judge_shots",
                        inner_cmd=[f"/opt/blender/{Path(args.blender_bin).name}", "--background", "--factory-startup", "--threads", "8", "--python", "/opt/bench/scripts/judge_inspect_blender.py", "--", f"/artifact/{art_nm}", "/judge_out"],
                        blender_bin=args.blender_bin,
                        memory=args.sandbox_memory,
                        pids_limit=args.sandbox_pids_limit,
                    )
                else:
                    cmd_prev = []
                previews.append({
                    "case_id": a["case_id"],
                    "arm_label": a["arm_label"],
                    "track": a["track"],
                    "tier": a["tier"],
                    "has_scene_html": a["scene_html"] is not None,
                    "has_scene_glb": a["scene_glb"] is not None,
                    "has_scene_py": a["scene_py"] is not None,
                    "sandbox_cmd_preview": cmd_prev,
                })
            print(json.dumps({
                "dry_run": True,
                "mode": "single_arm",
                "selected_jobs": len(artifacts),
                "max_steps": args.max_steps,
                "diagnose_root_cause": bool(args.diagnose_root_cause),
                "sandbox_image": args.sandbox_image,
                "sample_jobs": previews,
            }, ensure_ascii=False, indent=2))
            return 0

        cfg = resolve_judge_config(args.judge_provider)
        results: list[dict[str, Any]] = []

        def _worker(art: dict[str, Any]) -> dict[str, Any]:
            c = cases_map[art["case_id"]]
            out_case = (out_root / "runs" / art["run_dir_name"]) if out_root else art["run_ws"]
            out_case.mkdir(parents=True, exist_ok=True)
            judge_p = out_case / "agentic_judge.json"
            if args.resume:
                cached = _is_valid_cached_judge(judge_p, pairwise=False, require_root_cause=args.diagnose_root_cause)
                if cached is not None:
                    print(
                        f"[SKIP cached] [{art['arm_label']}] {art['case_id']} "
                        f"score={cached.get('overall_score')} steps={cached.get('total_steps')}",
                        flush=True,
                    )
                    return cached
            res = judge_single_artifact(
                cfg=cfg,
                case=c,
                artifact=art,
                out_case_dir=out_case,
                max_steps=args.max_steps,
                sandbox_image=args.sandbox_image,
                blender_bin=args.blender_bin,
                sandbox_memory=args.sandbox_memory,
                sandbox_pids_limit=args.sandbox_pids_limit,
                inspector_timeout=args.inspector_timeout,
            )
            if args.diagnose_root_cause and "judge_error" not in (res.get("defect_tags") or []):
                res = diagnose_root_causes_stage2(
                    cfg=cfg,
                    track=c["track"],
                    stage1_result=res,
                    artifact=art,
                )
            judge_p.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            rc_tag = ""
            if args.diagnose_root_cause:
                rcd = res.get("root_cause_diagnosis") or {}
                rc_tag = f" diag={rcd.get('issues_diagnosed', 0)}/{rcd.get('issues_total', len(res.get('issues_found') or []))}"
            print(
                f"[DONE] [{art['arm_label']}] {art['case_id']} ({art['tier']}) "
                f"score={res.get('overall_score')} hard_defect={res.get('hard_defect')} "
                f"steps={res.get('total_steps')} shots={res.get('total_shots')}{rc_tag} ({res.get('elapsed_s')}s)",
                flush=True,
            )
            return res

        with ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as pool:
            futs = [pool.submit(_worker, a) for a in artifacts]
            for fut in as_completed(futs):
                results.append(fut.result())

        summary_doc = sanitize_no_host_paths({
            "v": 1,
            "judge_mode": "agentic_active_v2",
            "diagnose_root_cause": bool(args.diagnose_root_cause),
            "judge_model": cfg["model"],
            "generated_at": datetime.now(timezone.utc).isoformat(),
            **aggregate_single_summary(results),
        })
        summary_target = (out_root or run_dir) / "agentic_summary.json"
        summary_target.parent.mkdir(parents=True, exist_ok=True)
        summary_target.write_text(json.dumps(summary_doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(summary_doc, ensure_ascii=False, indent=2))
        return 0

    # Blind Pairwise A/B Mode
    specs = [parse_arm_dir_spec(s) for s in (args.arm_dir or [])]
    if len(specs) != 2:
        ap.error("--arm-dir must be provided exactly twice for blind pairwise A/B mode")
    if not args.out_dir:
        ap.error("--out-dir is required when using --arm-dir")
    out_root = args.out_dir.resolve()
    reject_symlink_chain(out_root)

    (lbl_a, src_a, dir_a), (lbl_b, src_b, dir_b) = specs
    arts_a = {a["case_id"]: a for a in discover_run_artifacts(dir_a, cases_map, source_arm_filter=src_a)}
    arts_b = {a["case_id"]: a for a in discover_run_artifacts(dir_b, cases_map, source_arm_filter=src_b)}
    common_ids = [cid for cid in cases_map if cid in arts_a and cid in arts_b and _matches(cases_map[cid])]
    if not common_ids:
        raise SystemExit(f"No common matching cases between {lbl_a} and {lbl_b}")

    if args.dry_run:
        plan = []
        for cid in common_ids:
            blind = assign_blind_slots(cid, lbl_a, lbl_b, seed=args.seed)
            plan.append({
                "case_id": cid,
                "track": cases_map[cid]["track"],
                "tier": cases_map[cid]["tier"],
                "swapped": blind["swapped"],
                "slot_assignment": blind["slot_to_arm"],
            })
        print(json.dumps({
            "dry_run": True,
            "mode": "pairwise_blind",
            "baseline_arm": lbl_a,
            "candidate_arm": lbl_b,
            "seed": args.seed,
            "selected_cases": len(common_ids),
            "sample_plan": plan[:8],
        }, ensure_ascii=False, indent=2))
        return 0

    cfg = resolve_judge_config(args.judge_provider)
    out_root.mkdir(parents=True, exist_ok=True)
    pw_results: list[dict[str, Any]] = []

    def _pw_worker(cid: str) -> dict[str, Any]:
        c = cases_map[cid]
        out_case = out_root / "cases" / cid
        out_case.mkdir(parents=True, exist_ok=True)
        judge_p = out_case / "agentic_judge.json"
        if args.resume:
            cached = _is_valid_cached_judge(judge_p, pairwise=True)
            if cached is not None:
                print(f"[SKIP cached] [PW] {cid} verdict={cached.get('verdict')} winner={cached.get('winner_arm')}", flush=True)
                return cached
        res = judge_pairwise_artifacts(
            cfg=cfg,
            case=c,
            arm_a_label=lbl_a,
            art_a=arts_a[cid],
            arm_b_label=lbl_b,
            art_b=arts_b[cid],
            out_case_dir=out_case,
            seed=args.seed,
            max_steps=args.max_steps,
            sandbox_image=args.sandbox_image,
            blender_bin=args.blender_bin,
            sandbox_memory=args.sandbox_memory,
            sandbox_pids_limit=args.sandbox_pids_limit,
            inspector_timeout=args.inspector_timeout,
        )
        judge_p.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(
            f"[DONE] [PW] {cid} ({c['tier']}) verdict={res.get('verdict')} winner={res.get('winner_arm')} "
            f"margin={res.get('margin')} steps={res.get('total_steps')} shots={res.get('total_shots')} ({res.get('elapsed_s')}s)",
            flush=True,
        )
        return res

    with ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as pool:
        futs = [pool.submit(_pw_worker, cid) for cid in common_ids]
        for fut in as_completed(futs):
            pw_results.append(fut.result())

    summary_doc = sanitize_no_host_paths({
        "v": 1,
        "judge_mode": "agentic_pairwise_blind_v1",
        "judge_model": cfg["model"],
        "generated_at": datetime.now(timezone.utc).isoformat(),
        **aggregate_pairwise_summary(pw_results, lbl_a, lbl_b),
    })
    (out_root / "agentic_summary.json").write_text(json.dumps(summary_doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary_doc, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
