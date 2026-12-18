"""Judge system prompts, configuration resolution, blind slot assignment, and tool schemas."""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import sys
from pathlib import Path
from typing import Any

PROJECT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = PROJECT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import bench_config as _bcfg  # noqa: E402

_CFG = _bcfg.load_bench_config()
_JUDGE_DEFAULTS = _CFG.get("judge", {})
_SANDBOX_DEFAULTS = _CFG.get("sandbox", {})

DEFAULT_CASES_JSON = PROJECT / "examples" / "sample_bench_cases.json"
NODE_ROOT = Path(os.environ.get("NODE_ROOT", "/usr/local"))
DEFAULT_BLENDER_BIN = os.environ.get("BLENDER_BIN", str(_SANDBOX_DEFAULTS.get("blender_bin", "blender")))
DEFAULT_PLAYWRIGHT_BROWSERS_DIR = Path(
    os.environ.get("PLAYWRIGHT_BROWSERS_PATH") or (Path.home() / ".cache" / "ms-playwright")
)
DEFAULT_SANDBOX_IMAGE = os.environ.get("SANDBOX_IMAGE", str(_SANDBOX_DEFAULTS.get("image", "bench-3d-sandbox:local")))
INSPECT_THREEJS_CJS = SCRIPTS_DIR / "judge_inspect_threejs.cjs"
INSPECT_BLENDER_PY = SCRIPTS_DIR / "judge_inspect_blender.py"
INSPECT_BLENDER_BVH_PY = SCRIPTS_DIR / "blender_inspect_bvh.py"

DEFAULT_PROVIDER_MODELS: dict[str, str] = {
    "default": "gpt-4o",
    "openai": "gpt-4o",
    "kimi": "kimi-vlm",
    "deepseek": "deepseek-vlm",
    **{str(k): str(v) for k, v in (_JUDGE_DEFAULTS.get("providers") or {}).items()},
}

DEFAULT_JUDGE_MAX_TOKENS = int(_JUDGE_DEFAULTS.get("max_tokens", 16384))
DEFAULT_MAX_STEPS = int(_JUDGE_DEFAULTS.get("active_max_steps", 5))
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


def _facade() -> Any:
    return sys.modules.get("agentic_3d_judge")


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
    digest = hashlib.sha256(f"{seed}:{case_id}".encode()).digest()
    swapped = bool(digest[0] & 1)
    slot_to_arm = {"A": arm_b_label, "B": arm_a_label} if swapped else {"A": arm_a_label, "B": arm_b_label}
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
        scene_html, scene_glb, scene_py = ws / "scene.html", ws / "renders" / "scene.glb", ws / "scene.py"
        discovered.append({
            "case_id": case_id,
            "track": case["track"],
            "tier": case["tier"],
            "arm_label": arm_label,
            "run_dir_name": ws.name,
            "run_ws": ws.resolve(),
            "scene_html": scene_html.resolve() if scene_html.is_file() else None,
            "scene_glb": scene_glb.resolve() if scene_glb.is_file() else None,
            "scene_py": scene_py.resolve() if scene_py.is_file() else None,
        })
    return discovered


def _threejs_action_items_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "type": {
                "type": "string",
                "enum": ["overview", "set_camera", "orbit", "zoom", "pan", "set_time", "click", "set_input"],
            },
            "name": {"type": "string", "description": "Short shot label slug."},
            "azimuth_deg": {"type": "number", "description": "For set_camera: horizontal angle in degrees."},
            "elevation_deg": {"type": "number", "description": "For set_camera: vertical angle in degrees."},
            "distance_scale": {"type": "number", "description": "For set_camera: distance multiplier."},
            "target_offset": {
                "type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3,
                "description": "For set_camera: [dx, dy, dz] aim offset in normalized subject-radius units.",
            },
            "fov_deg": {"type": "number", "description": "Optional camera vertical FOV in degrees for set_camera."},
            "dx": {"type": "number", "description": "Horizontal drag pixels for orbit/pan."},
            "dy": {"type": "number", "description": "Vertical drag pixels for orbit/pan."},
            "steps": {"type": "integer", "description": "Interpolation steps."},
            "wheel_delta": {"type": "number", "description": "Scroll wheel delta for zoom."},
            "t_sec": {"type": "number", "description": "Target virtual clock timestamp in seconds."},
            "dt_sec": {"type": "number", "description": "Relative virtual time advance in seconds."},
            "selector": {"type": "string", "description": "CSS selector from interactive_controls."},
            "x": {"type": "number", "description": "Optional viewport X coordinate."},
            "y": {"type": "number", "description": "Optional viewport Y coordinate."},
            "value": {"type": "string", "description": "New value for set_input."},
            "capture": {"type": "boolean", "description": "Whether to capture a screenshot after this action."},
        },
        "required": ["type"],
    }


def _blender_view_items_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "name": {"type": "string", "description": "Short view name slug."},
            "azimuth_deg": {"type": "number", "description": "Horizontal angle in degrees."},
            "elevation_deg": {"type": "number", "description": "Vertical elevation in degrees."},
            "distance_scale": {"type": "number", "description": "Distance multiplier."},
            "target_offset": {
                "type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3,
                "description": "[dx, dy, dz] aim offset in normalized subject-radius units.",
            },
            "lens_mm": {"type": "number", "description": "Focal length in mm (default 50)."},
            "width": {"type": "integer", "description": "Render width in px (256..1024)."},
            "height": {"type": "integer", "description": "Render height in px (256..1024)."},
            "samples": {"type": "integer", "description": "Cycles CPU samples with OIDN denoising."},
            "use_scene_camera": {"type": "boolean", "description": "Renders the scene's authored hero camera."},
        },
        "required": ["name"],
    }


def get_tool_schemas(track: str, pairwise: bool = False) -> list[dict[str, Any]]:
    if track == "threejs":
        props: dict[str, Any] = {
            "reason": {"type": "string", "description": "Concise explanation of what you are inspecting."},
            "actions": {
                "type": "array", "minItems": 1, "maxItems": 6,
                "description": "Ordered sequence of deterministic browser actions starting from initial load.",
                "items": _threejs_action_items_schema(),
            },
        }
        req = ["reason", "actions"]
        if pairwise:
            props["candidate"] = {"type": "string", "enum": ["A", "B"], "description": "Which anonymized candidate to inspect."}
            req.append("candidate")
        return [{
            "type": "function",
            "function": {
                "name": "inspect_threejs",
                "description": "Actively inspect the live Three.js 3D scene inside an isolated headless browser.",
                "parameters": {"type": "object", "properties": props, "required": req},
            },
        }]

    props = {
        "reason": {"type": "string", "description": "Concise explanation of what viewpoint or contact you are inspecting."},
        "source": {
            "type": "string", "enum": ["glb", "cycles_scene"],
            "description": "'cycles_scene' (preserves Blender shader nodes & lights) or 'glb' (geometry-only).",
        },
        "views": {
            "type": "array", "minItems": 1, "maxItems": 3,
            "description": "1 to 3 custom Blender Cycles camera viewpoints to render.",
            "items": _blender_view_items_schema(),
        },
    }
    req = ["reason", "views"]
    if pairwise:
        props["candidate"] = {"type": "string", "enum": ["A", "B"], "description": "Which anonymized candidate to inspect."}
        req.append("candidate")
    return [{
        "type": "function",
        "function": {
            "name": "inspect_blender",
            "description": "Render custom camera viewpoints on the live Blender 3D artifact inside an isolated Cycles sandbox.",
            "parameters": {"type": "object", "properties": props, "required": req},
        },
    }]
