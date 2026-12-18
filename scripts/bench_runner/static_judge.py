"""VLM judge configuration, static single-case scoring, and blind pairwise GSB for `run_bench_3d_multiturn`."""
from __future__ import annotations

import base64
import json
import os
import re
import shutil
import sys
import time
import urllib.request
from collections import Counter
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
CLAUDE_BIN = os.environ.get("CLAUDE_BIN") or shutil.which("claude") or str(NODE_ROOT / "bin" / "claude")
NODE_BIN = os.environ.get("NODE_BIN") or shutil.which("node") or str(NODE_ROOT / "bin" / "node")
DEFAULT_BLENDER_BIN = os.environ.get("BLENDER_BIN", str(_SANDBOX_DEFAULTS.get("blender_bin", "blender")))
DEFAULT_PLAYWRIGHT_BROWSERS_DIR = Path(
    os.environ.get("PLAYWRIGHT_BROWSERS_PATH") or (Path.home() / ".cache" / "ms-playwright")
)
DEFAULT_SANDBOX_IMAGE = os.environ.get("SANDBOX_IMAGE", str(_SANDBOX_DEFAULTS.get("image", "bench-3d-sandbox:local")))
RENDER_THREEJS_CJS = SCRIPTS_DIR / "render_threejs_multiturn.cjs"
RENDER_BLENDER_PY = SCRIPTS_DIR / "render_blender_multiview_v2.py"

DEFAULT_PROVIDER_MODELS: dict[str, str] = {
    "default": "gpt-4o",
    "openai": "gpt-4o",
    "kimi": "kimi-vlm",
    "deepseek": "deepseek-vlm",
    **{str(k): str(v) for k, v in (_JUDGE_DEFAULTS.get("providers") or {}).items()},
}

DEFAULT_JUDGE_MAX_TOKENS = int(_JUDGE_DEFAULTS.get("max_tokens", 16384))
PAIRWISE_JUDGE_MAX_TOKENS = int(_JUDGE_DEFAULTS.get("pairwise_max_tokens", 16384))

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


def _facade() -> Any:
    return sys.modules.get("run_bench_3d_multiturn")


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


def _call_vlm_json(
    cfg: dict[str, str],
    system_prompt: str,
    user_parts: list[dict[str, Any]],
    max_tokens: int = DEFAULT_JUDGE_MAX_TOKENS,
) -> dict[str, Any]:
    endpoint = cfg["base_url"]
    if not endpoint.endswith("/chat/completions"):
        endpoint = endpoint + "/chat/completions"
    payload: dict[str, Any] = {
        "model": cfg["model"],
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_parts},
        ],
        "temperature": float(_JUDGE_DEFAULTS.get("temperature", 0.1)),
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
    max_steps: int = int(_JUDGE_DEFAULTS.get("active_max_steps", 5)),
    diagnose_root_cause: bool = bool(_JUDGE_DEFAULTS.get("diagnose_root_cause", True)),
    sandbox_image: str = DEFAULT_SANDBOX_IMAGE,
    blender_bin: str = DEFAULT_BLENDER_BIN,
    sandbox_memory: str = str(_SANDBOX_DEFAULTS.get("memory", "16g")),
    sandbox_pids_limit: int = int(_SANDBOX_DEFAULTS.get("pids_limit", 512)),
) -> dict[str, Any]:
    """Run Active Artifact Judge v2 inside offline Docker and return judge.json-compatible verdict."""
    if str(SCRIPTS_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPTS_DIR))
    import agentic_3d_judge as aj

    active_res = aj.evaluate_single_case_active(
        cfg=cfg, case=case, ws=ws, arm_label=arm_label, out_case_dir=ws,
        max_steps=max_steps, diagnose_root_cause=diagnose_root_cause,
        sandbox_image=sandbox_image, blender_bin=blender_bin,
        sandbox_memory=sandbox_memory, sandbox_pids_limit=sandbox_pids_limit,
    )
    return aj.build_compatible_judge_json(active_res)


def judge_single_case(
    cfg: dict[str, str] | None, case: dict[str, Any], renders_dir: Path, rend: dict[str, Any]
) -> dict[str, Any]:
    if cfg is None:
        return {"skipped": True, "overall_score": None, "hard_defect": not bool(rend.get("canvas_non_empty"))}

    call_fn = getattr(_facade(), "_call_vlm_json", _call_vlm_json)
    track = case["track"]
    checklist_txt = "\n".join(f"- {item}" for item in (case.get("checklist") or []))
    if track == "threejs":
        hero_p, aux_p, orb_p = renders_dir / "mid.png", renders_dir / "strip.png", renders_dir / "orbit.png"
        if not rend.get("canvas_non_empty") or not hero_p.is_file():
            return {"overall_score": 1.0, "hard_defect": True, "defect_tags": ["blank_or_render_fail"], "verdict_note": "Render failed or blank canvas."}
        parts: list[dict[str, Any]] = [
            {
                "type": "text",
                "text": (
                    f"Tier: {case['tier']} ({case['category']})\nPrompt: {case['prompt']}\nChecklist:\n{checklist_txt}\n"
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
        res = call_fn(cfg, THREEJS_JUDGE_SYSTEM, parts)
    else:
        hero_p, views_p = renders_dir / "hero.png", renders_dir / "views.png"
        if not rend.get("canvas_non_empty") or not hero_p.is_file():
            return {"overall_score": 1.0, "hard_defect": True, "defect_tags": ["blank_or_exec_fail"], "verdict_note": "Blender script failed or empty geometry."}
        parts = [
            {
                "type": "text",
                "text": (
                    f"Tier: {case['tier']} ({case['category']})\nPrompt: {case['prompt']}\nChecklist:\n{checklist_txt}\n"
                    f"Diagnostics: runtime_clean={rend.get('runtime_clean')}, meshes={rend.get('mesh_count')}, "
                    f"verts={rend.get('vertex_count')}, bbox_extents={rend.get('bbox_extents')}, "
                    f"custom_lights={rend.get('has_custom_lights')}, custom_cam={rend.get('used_custom_hero_camera')}"
                ),
            },
            _img_part(hero_p),
        ]
        if views_p.is_file():
            parts.append(_img_part(views_p))
        res = call_fn(cfg, BLENDER_JUDGE_SYSTEM, parts)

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
    votes: int = int(_JUDGE_DEFAULTS.get("pairwise_votes", 3)),
) -> dict[str, Any]:
    """Position-swapped N-vote blind comparison between arm B (candidate) and arm A (baseline)."""
    track = case["track"]
    ra_dir, rb_dir = Path(rec_a["workspace"]) / "renders", Path(rec_b["workspace"]) / "renders"
    ok_a = bool(rec_a.get("render", {}).get("canvas_non_empty"))
    ok_b = bool(rec_b.get("render", {}).get("canvas_non_empty"))
    if ok_b and not ok_a:
        return {"verdict": "G", "votes": ["B"] * votes, "reason": f"{arm_b_label} rendered cleanly while {arm_a_label} failed/blank."}
    if ok_a and not ok_b:
        return {"verdict": "B", "votes": ["A"] * votes, "reason": f"{arm_a_label} rendered cleanly while {arm_b_label} failed/blank."}
    if not ok_a and not ok_b:
        return {"verdict": "S", "votes": ["TIE"] * votes, "reason": "Both arms failed or produced blank renders."}

    names = ("mid.png", "strip.png") if track == "threejs" else ("hero.png", "views.png")
    imgs_a = [ra_dir / n for n in names if (ra_dir / n).is_file()]
    imgs_b = [rb_dir / n for n in names if (rb_dir / n).is_file()]
    call_fn = getattr(_facade(), "_call_vlm_json", _call_vlm_json)
    pw_max_tok = int(getattr(_facade(), "PAIRWISE_JUDGE_MAX_TOKENS", PAIRWISE_JUDGE_MAX_TOKENS))

    mapped_votes: list[str] = []
    reasons: list[str] = []
    for vi in range(votes):
        swapped = vi % 2 == 1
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
        res = call_fn(cfg, PAIRWISE_JUDGE_SYSTEM, parts, max_tokens=pw_max_tok)
        w = str(res.get("winner") or "TIE").upper()
        if w not in ("A", "B", "TIE"):
            w = "TIE"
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
