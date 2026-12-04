#!/usr/bin/env python3
"""
Reusable, publication-grade HTML showcase & report generator for `agentic-3d-bench`
(Three.js r180 + Blender Cycles, L1-L4 multi-turn evaluation).

Supports:
  - Single-arm runs, 2-arm side-by-side comparison (with optional 3-vote blind G/S/B),
    and multi-arm (N >= 2) comparison.
  - Drop-in library entry point:
        publish_bench_dashboard(
            *, out_dir, cases, arms, records, pairwise_map, title=None, subtitle=None
        ) -> Path
  - Standalone CLI modes:
      (a) Regenerate from an existing run directory without re-running models:
          python3 scripts/bench_3d_report_template.py --run-dir <out_dir>
      (b) Merge multiple independent run directories into one unified comparison showcase:
          python3 scripts/bench_3d_report_template.py \
              --arm-dir Model-Base=/path/to/run_base \
              --arm-dir Model-V2=/path/to/run_v2 \
              --out-dir /path/to/combined_report

Strict public-safe hygiene:
  Never emits host absolute paths (/mnt/..., /home/...), RFC-1918 private IPs (10.x,
  172.16-31.x, 192.168.x), API keys/tokens, or custom configured redaction terms into generated HTML/JSON.
"""
from __future__ import annotations

import argparse
import html as html_lib
import json
import os
from pathlib import Path
import re
import shutil
import sys
from datetime import datetime, timezone
from typing import Any

PROJECT = Path(__file__).resolve().parent.parent
DEFAULT_CASES_JSON = PROJECT / "examples" / "sample_bench_cases.json"
LOCAL_THREE_PKG = PROJECT / "node_modules" / "three"

THREE_CDN_MODULE = "https://cdn.jsdelivr.net/npm/three@0.180.0/build/three.module.js"
THREE_CDN_ADDONS = "https://cdn.jsdelivr.net/npm/three@0.180.0/examples/jsm/"
THREE_VENDOR_MODULE = "../vendor/three/build/three.module.js"
THREE_VENDOR_ADDONS = "../vendor/three/examples/jsm/"

TIERS = ("L1", "L2", "L3", "L4")
TRACKS = ("threejs", "blender")

TRACK_META = {
    "threejs": {"label": "Three.js", "short": "JS", "desc": "Three.js r180 实时交互场景"},
    "blender": {"label": "Blender", "short": "BL", "desc": "Blender Cycles 多视角建模场景"},
}

TIER_META = {
    "L1": {"short": "L1 基础几何", "color": "#0369a1", "bg": "#e0f2fe"},
    "L2": {"short": "L2 复杂机械", "color": "#0f766e", "bg": "#ccfbf1"},
    "L3": {"short": "L3 空间结构", "color": "#6d28d9", "bg": "#ede9fe"},
    "L4": {"short": "L4 高难场景", "color": "#b45309", "bg": "#fef3c7"},
}

# Accessible palette aligned with reference showcase (slate baseline + deep teal primary candidate)
ARM_PALETTE = [
    {"accent": "#64748b", "soft": "#f8fafc", "border": "#cbd5e1"},  # Arm 0 (Baseline in >=2 arm)
    {"accent": "#0f766e", "soft": "#ecfdf5", "border": "#99f6e4"},  # Arm 1 (Candidate / Single-arm primary)
    {"accent": "#4338ca", "soft": "#eef2ff", "border": "#c7d2fe"},  # Arm 2
    {"accent": "#c2410c", "soft": "#fff7ed", "border": "#fed7aa"},  # Arm 3
    {"accent": "#7e22ce", "soft": "#faf5ff", "border": "#e9d5ff"},  # Arm 4
    {"accent": "#0369a1", "soft": "#f0f9ff", "border": "#bae6fd"},  # Arm 5
]

SUBSCORE_DIMS = [
    ("subject_visibility", "主体可见度", "主体", None),
    ("geometry_physics", "几何与物理", "几何", None),
    ("aesthetic_lighting", "审美与光照", "审美", None),
    ("prompt_alignment", "指令还原度", "指令", None),
    ("animation_quality", "动画质量 (JS)", "动画", "threejs"),
    ("multiview_consistency", "多视角一致性 (BL)", "多视角", "blender"),
]

# Sanitization patterns (strict public-safe hygiene)
_RE_HOST_PATH = re.compile(
    r"(?:file://|(?<![A-Za-z0-9._/-]))(?:/mnt|/home|/root|/Users|/var/lib|/srv|/data)/[^\s\"'<>)\]},;`]+"
)
_RE_PRIVATE_IP = re.compile(
    r"(?<![0-9])(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}"
    r"|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}"
    r"|192\.168\.\d{1,3}\.\d{1,3})(?::\d{1,5})?(?![0-9])"
)
_RE_SK_KEY = re.compile(r"(?<![A-Za-z0-9])(?:sk|pk|rk|key)-[A-Za-z0-9_-]{12,}(?![A-Za-z0-9])")
_RE_VCS_TOKEN = re.compile(r"(?<![A-Za-z0-9])(?:gh" r"p_|gh" r"o_|gl" r"pat-)[A-Za-z0-9_-]{10,}(?![A-Za-z0-9])")
_RE_BEARER = re.compile(r"(?<![A-Za-z0-9])Bearer\s+[A-Za-z0-9._~+/=-]{12,}", re.IGNORECASE)
_RE_SECRET_KV = re.compile(
    r"(?i)(?<![A-Za-z0-9])(api[_-]?key|auth[_-]?token|access[_-]?token|secret[_-]?key|password)\s*([:=])\s*['\"]?[A-Za-z0-9._~+/=-]{8,}['\"]?"
)
_RE_SAFE_FILENAME_TAIL = re.compile(r"([A-Za-z0-9_.-]+\.(?:html|py|png|jpg|jpeg|webp|glb|json|js|mjs|cjs))$", re.IGNORECASE)


def _custom_redact_regex() -> re.Pattern[str] | None:
    raw = os.environ.get("BENCH_REDACT_TERMS", "").strip()
    if not raw:
        return None
    terms = [re.escape(t.strip()) for t in raw.split(",") if t.strip()]
    if not terms:
        return None
    return re.compile(r"(?i)(?<![A-Za-z0-9])(?:" + "|".join(terms) + r")(?![A-Za-z0-9])")


def reject_symlink_chain(path: Path) -> None:
    cur = path
    for _ in range(len(path.parts) + 2):
        if cur.is_symlink():
            raise ValueError(f"Refusing symlink path in output chain: {cur}")
        if cur == cur.parent:
            break
        cur = cur.parent


def _replace_host_path(match: re.Match[str], custom_re: re.Pattern[str] | None = None) -> str:
    raw = match.group(0)
    tail = _RE_SAFE_FILENAME_TAIL.search(raw)
    if tail:
        fname = tail.group(1)
        if custom_re is None or not custom_re.search(fname):
            return f"<path>/{fname}"
    return "<redacted-path>"


def sanitize_public_text(val: Any) -> str:
    """Scrub host paths, internal IPs, API keys/tokens, and optional BENCH_REDACT_TERMS from any text."""
    if val is None:
        return ""
    text = str(val)
    if not text:
        return ""
    custom_re = _custom_redact_regex()
    text = _RE_HOST_PATH.sub(lambda m: _replace_host_path(m, custom_re), text)
    text = _RE_PRIVATE_IP.sub("<redacted-ip>", text)
    text = _RE_BEARER.sub("Bearer <redacted-token>", text)
    text = _RE_SK_KEY.sub("<redacted-key>", text)
    text = _RE_VCS_TOKEN.sub("<redacted-token>", text)
    text = _RE_SECRET_KV.sub(r"\1\2<redacted-secret>", text)
    if custom_re is not None:
        text = custom_re.sub("<redacted>", text)
    return text


def _esc(val: Any) -> str:
    return html_lib.escape(sanitize_public_text(val), quote=True)


def _safe_slug(name: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", sanitize_public_text(name)).strip("_")
    return slug or "arm"


def _arm_style(arm_idx: int, total_arms: int) -> dict[str, str]:
    if total_arms == 1:
        return ARM_PALETTE[1]
    return ARM_PALETTE[arm_idx % len(ARM_PALETTE)]


def _is_num(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def _fmt_num(val: float | int | None, decimals: int = 1, suffix: str = "") -> str:
    if not _is_num(val):
        return "—"
    if decimals == 0:
        return f"{int(round(float(val))):,}{suffix}"
    return f"{float(val):.{decimals}f}{suffix}"


def _fmt_kb(size_bytes: int | float | None) -> str:
    if not size_bytes or size_bytes <= 0:
        return "0KB"
    kb = max(1, int(round(float(size_bytes) / 1024.0)))
    if kb >= 1024:
        return f"{kb / 1024.0:.1f}MB"
    return f"{kb}KB"


def _fmt_compact_int(val: int | float | None) -> str:
    if val is None:
        return "0"
    n = int(round(float(val)))
    if n >= 1_000_000:
        return f"{n / 1_000_000:.1f}M"
    if n >= 10_000:
        return f"{n / 1_000:.1f}K"
    return f"{n:,}"


def _record_status(rec: dict[str, Any] | None) -> str:
    if not rec:
        return "pending"
    rend = rec.get("render") or {}
    if bool(rend.get("runtime_clean") and rend.get("canvas_non_empty")):
        return "pass"
    if bool(rec.get("timed_out")):
        return "timeout"
    return "fail"


def _copy_if_changed(src: Path, dst: Path) -> None:
    if dst.is_file():
        try:
            s_st = src.stat()
            d_st = dst.stat()
            if s_st.st_size == d_st.st_size and int(s_st.st_mtime) == int(d_st.st_mtime):
                return
        except OSError:
            pass
    shutil.copy2(src, dst)


def _rewrite_importmap_json(raw_json: str, *, use_local_vendor: bool) -> str:
    try:
        obj = json.loads(raw_json)
    except Exception:
        return raw_json
    if not isinstance(obj, dict) or not isinstance(obj.get("imports"), dict):
        return raw_json

    target_mod = THREE_VENDOR_MODULE if use_local_vendor else THREE_CDN_MODULE
    target_addons = THREE_VENDOR_ADDONS if use_local_vendor else THREE_CDN_ADDONS
    imports = dict(obj["imports"])
    changed = False

    for key, val in list(imports.items()):
        if not isinstance(val, str):
            continue
        v = val.strip()
        is_local_three = bool(re.match(r"^(?:\.\.?/|/)?(?:__three__|vendor/three)/", v))
        is_cdn_three = bool(
            re.match(
                r"^https?://(?:cdn\.jsdelivr\.net|unpkg\.com|esm\.sh|cdnjs\.cloudflare\.com|threejs\.org)/.*three",
                v,
                re.IGNORECASE,
            )
        )
        if key == "three" and (is_local_three or (use_local_vendor and is_cdn_three)):
            imports[key] = target_mod
            changed = True
        elif key in ("three/addons/", "three/examples/jsm/") and (is_local_three or (use_local_vendor and is_cdn_three)):
            imports[key] = target_addons
            changed = True
        elif is_local_three:
            rel = re.sub(r"^(?:\.\.?/|/)?(?:__three__|vendor/three)/", "", v)
            if rel in ("three.module.js", "three.module.min.js", "three.core.js", "three.core.min.js"):
                rel = f"build/{rel}"
            elif rel.startswith("addons/"):
                rel = f"examples/jsm/{rel[len('addons/'):]}"
            prefix = "../vendor/three/" if use_local_vendor else "https://cdn.jsdelivr.net/npm/three@0.180.0/"
            imports[key] = prefix + rel
            changed = True

    if not changed:
        return raw_json
    obj["imports"] = imports
    return "\n" + json.dumps(obj, indent=2) + "\n"


def prepare_scene_html_for_report(raw_html: str, *, use_local_vendor: bool = False) -> str:
    """
    Make a copied Three.js `scene.html` safe and playable from `report/scenes/<name>.html`:
      - Rewrites internal `/__three__/` or `/vendor/three/` URLs to either `../vendor/three/`
        (when `use_local_vendor=True`) or `https://cdn.jsdelivr.net/npm/three@0.180.0/...`.
      - Injects a standard importmap if the file uses bare `from 'three'` with no importmap.
      - Scrubs any accidental host absolute paths, internal IPs, API keys, or custom redacted terms.
    """
    target_mod = THREE_VENDOR_MODULE if use_local_vendor else THREE_CDN_MODULE
    target_addons = THREE_VENDOR_ADDONS if use_local_vendor else THREE_CDN_ADDONS
    base_prefix = "../vendor/three/" if use_local_vendor else "https://cdn.jsdelivr.net/npm/three@0.180.0/"

    out = raw_html

    # 1. Normalize <script type="importmap"> JSON block if present
    im_re = re.compile(
        r"(<script\b[^>]*type\s*=\s*[\"']importmap[\"'][^>]*>)([\s\S]*?)(</script>)",
        re.IGNORECASE,
    )
    has_importmap = bool(im_re.search(out))
    if has_importmap:
        out = im_re.sub(
            lambda m: f"{m.group(1)}{_rewrite_importmap_json(m.group(2), use_local_vendor=use_local_vendor)}{m.group(3)}",
            out,
        )

    # 2. Rewrite any direct inline module URLs referencing /__three__/ or /vendor/three/
    def _rewrite_inline_three(match: re.Match[str]) -> str:
        quote = match.group(1)
        rel = match.group(2)
        if rel in ("three.module.js", "three.module.min.js", "three.core.js", "three.core.min.js"):
            rel = f"build/{rel}"
        elif rel.startswith("addons/"):
            rel = f"examples/jsm/{rel[len('addons/'):]}"
        return f"{quote}{base_prefix}{rel}{quote}"

    out = re.sub(
        r"([\"'])(?:\.\.?/|/)?(?:__three__|vendor/three)/([^\"']+)\1",
        _rewrite_inline_three,
        out,
    )

    # 3. If use_local_vendor, also rewrite direct CDN ESM imports outside importmap
    if use_local_vendor:
        out = re.sub(
            r"([\"'])https?://(?:cdn\.jsdelivr\.net/npm|unpkg\.com|esm\.sh)/three(?:@[^/\"']+)?/(build/[^\"']+|examples/jsm/[^\"']+)\1",
            lambda m: f"{m.group(1)}../vendor/three/{m.group(2)}{m.group(1)}",
            out,
            flags=re.IGNORECASE,
        )

    # 4. Inject importmap if bare 'three' imports exist without an importmap
    if not has_importmap and re.search(r"from\s+['\"]three(?:/addons/)?", out):
        inject = (
            '<script type="importmap">\n'
            + json.dumps({"imports": {"three": target_mod, "three/addons/": target_addons}}, indent=2)
            + "\n</script>\n"
        )
        if re.search(r"<head\b[^>]*>", out, re.IGNORECASE):
            out = re.sub(r"(<head\b[^>]*>)", lambda m: m.group(1) + "\n" + inject, out, count=1, flags=re.IGNORECASE)
        else:
            out = inject + out

    # 5. Public-safe leak scrubbing
    out = sanitize_public_text(out)
    return out


def _ensure_local_three_vendor(report_dir: Path) -> bool:
    """Copy local Three.js r180 ES module files into `report/vendor/three/` if available."""
    src_build = LOCAL_THREE_PKG / "build"
    src_jsm = LOCAL_THREE_PKG / "examples" / "jsm"
    if not (src_build / "three.module.js").is_file() or not src_jsm.is_dir():
        return False
    dst_root = report_dir / "vendor" / "three"
    dst_build = dst_root / "build"
    dst_jsm = dst_root / "examples" / "jsm"
    dst_build.mkdir(parents=True, exist_ok=True)
    for fname in ("three.module.js", "three.core.js", "three.module.min.js", "three.core.min.js"):
        src_f = src_build / fname
        if src_f.is_file():
            _copy_if_changed(src_f, dst_build / fname)
    if not (dst_jsm / "controls" / "OrbitControls.js").is_file():
        shutil.copytree(src_jsm, dst_jsm, dirs_exist_ok=True)
    return True


def _is_active_judge(jd: dict[str, Any] | None) -> bool:
    if not isinstance(jd, dict) or not jd:
        return False
    jm = str(jd.get("judge_mode") or "").lower()
    if "active" in jm or "agentic" in jm:
        return True
    return bool(
        jd.get("issues_found")
        or jd.get("inspection_log")
        or isinstance(jd.get("root_cause_diagnosis"), dict)
        or isinstance(jd.get("stage2_root_cause"), dict)
    )


def _stage2_diag_info(jd: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(jd, dict):
        return {"ran": False, "frozen_verified": False, "issues_diagnosed": 0, "issues_total": 0, "has_any_rc": False}
    rc = jd.get("root_cause_diagnosis")
    if not isinstance(rc, dict):
        rc = jd.get("stage2_root_cause")
    rc = rc if isinstance(rc, dict) else {}
    issues = [x for x in (jd.get("issues_found") or []) if isinstance(x, dict)]
    has_any_rc = any(bool(str(it.get("root_cause") or "").strip()) for it in issues)
    ran = bool(rc.get("ran")) or has_any_rc
    frozen = bool(rc.get("stage1_scores_frozen_verified")) or bool(jd.get("stage1_scores_frozen_verified"))
    return {
        "ran": ran,
        "frozen_verified": frozen,
        "issues_diagnosed": int(rc.get("issues_diagnosed") or sum(1 for it in issues if str(it.get("root_cause") or "").strip())),
        "issues_total": int(rc.get("issues_total") or len(issues)),
        "has_any_rc": has_any_rc,
    }


def _resolve_issue_shot(shot_ref: str, shots_list: list[dict[str, Any]]) -> dict[str, Any] | None:
    raw = str(shot_ref or "").strip()
    if not raw or not shots_list:
        return None
    raw_norm = raw.replace("\\", "/").lstrip("./")
    raw_base = Path(raw_norm).name
    for sh in shots_list:
        if sh.get("orig_rel") == raw_norm or sh.get("filename") == raw_base:
            return sh
    # Fallback: resolve LLM step-prefix typos (e.g. step03_foo.png -> step04_foo.png) by unique suffix
    stripped = re.sub(r"^step\d+_", "", raw_base)
    if stripped and stripped != raw_base:
        cands = [sh for sh in shots_list if re.sub(r"^step\d+_", "", str(sh.get("filename") or "")) == stripped]
        if len(cands) == 1:
            return cands[0]
    return None


def _collect_active_judge_shots(
    *,
    rec: dict[str, Any],
    cid: str,
    safe_arm: str,
    img_dir: Path,
) -> list[dict[str, Any]]:
    jd = rec.get("judge") or {}
    if not _is_active_judge(jd):
        return []
    base_raw = rec.get("active_judge_ws") or rec.get("workspace")
    if not base_raw:
        return []
    shots_dir = Path(str(base_raw)) / "judge_shots"
    if not shots_dir.is_dir():
        return []

    # Build step/reason metadata keyed by filename from inspection_log
    meta_by_name: dict[str, tuple[int | None, str, str]] = {}
    ordered_names: list[str] = []
    for entry in (jd.get("inspection_log") or []):
        if not isinstance(entry, dict):
            continue
        step_num = entry.get("step") if _is_num(entry.get("step")) else None
        tool_name = sanitize_public_text(entry.get("tool") or "")
        reason = sanitize_public_text(entry.get("reason") or "")
        for sref in (entry.get("shots") or []):
            fname = Path(str(sref)).name
            if not fname:
                continue
            if fname not in meta_by_name:
                meta_by_name[fname] = (int(step_num) if step_num is not None else None, tool_name, reason)
                ordered_names.append(fname)

    disk_pngs = sorted(p.name for p in shots_dir.glob("*.png") if p.is_file() and not p.is_symlink())
    for fname in disk_pngs:
        if fname not in meta_by_name:
            ordered_names.append(fname)

    out: list[dict[str, Any]] = []
    safe_cid = _safe_slug(cid)
    for fname in ordered_names:
        src = shots_dir / fname
        if not src.is_file() or src.is_symlink():
            continue
        dst_name = f"{safe_cid}__{safe_arm}__jshot__{_safe_slug(fname)}"
        _copy_if_changed(src, img_dir / dst_name)
        step_num, tool_name, reason = meta_by_name.get(fname, (None, "", ""))
        label = re.sub(r"\.png$", "", fname, flags=re.IGNORECASE)
        out.append(
            {
                "filename": fname,
                "orig_rel": f"judge_shots/{fname}",
                "label": sanitize_public_text(label),
                "img_rel": f"img/{dst_name}",
                "step": step_num,
                "tool": tool_name,
                "reason": reason,
            }
        )
    return out


def _compute_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {
            "n": 0,
            "clean_pass": 0,
            "clean_pass_rate": 0.0,
            "non_empty": 0,
            "non_empty_rate": 0.0,
            "timed_out": 0,
            "timeout_rate": 0.0,
            "fail_count": 0,
            "visual_refinement_count": 0,
            "visual_refinement_rate": 0.0,
            "mean_vlm": None,
            "mean_vlm_passed": None,
            "mean_vlm_static": None,
            "active_judge_count": 0,
            "stage2_frozen_count": 0,
            "total_issues": 0,
            "major_issues": 0,
            "total_judge_shots": 0,
            "mean_turns": 0.0,
            "mean_read_images": 0.0,
            "mean_edits": 0.0,
            "mean_output_tokens": 0.0,
            "mean_input_tokens": 0.0,
            "mean_elapsed_s": 0.0,
            "motion_rate": None,
            "orbit_rate": None,
            "subscores_all": {},
            "subscores_passed": {},
        }

    passed_rows = [r for r in rows if _record_status(r) == "pass"]
    pass_n = len(passed_rows)
    non_empty_n = sum(1 for r in rows if (r.get("render") or {}).get("canvas_non_empty"))
    timed_out_n = sum(1 for r in rows if bool(r.get("timed_out")))
    fail_n = n - pass_n
    vis_ref_n = sum(1 for r in rows if (r.get("telemetry") or {}).get("did_visual_refinement"))

    scores_all = [
        float(r["judge"]["overall_score"])
        for r in rows
        if _is_num((r.get("judge") or {}).get("overall_score"))
    ]
    scores_passed = [
        float(r["judge"]["overall_score"])
        for r in passed_rows
        if _is_num((r.get("judge") or {}).get("overall_score"))
    ]
    scores_static = [
        float(r["static_judge"]["overall_score"])
        for r in rows
        if _is_num((r.get("static_judge") or {}).get("overall_score"))
    ]
    active_count = sum(1 for r in rows if _is_active_judge(r.get("judge")))
    stage2_frozen_count = sum(1 for r in rows if _stage2_diag_info(r.get("judge"))["frozen_verified"])
    total_issues = sum(len((r.get("judge") or {}).get("issues_found") or []) for r in rows)
    major_issues = sum(
        sum(
            1
            for it in ((r.get("judge") or {}).get("issues_found") or [])
            if isinstance(it, dict) and str(it.get("severity") or "").lower() in ("major", "critical")
        )
        for r in rows
    )
    total_jshots = sum(int((r.get("judge") or {}).get("total_shots") or 0) for r in rows)

    turns = [int((r.get("telemetry") or {}).get("turns") or 0) for r in rows]
    reads = [int((r.get("telemetry") or {}).get("read_image_count") or 0) for r in rows]
    edits = [int((r.get("telemetry") or {}).get("edit_count") or 0) for r in rows]
    out_toks = [int((r.get("telemetry") or {}).get("output_tokens") or 0) for r in rows]
    in_toks = [int((r.get("telemetry") or {}).get("input_tokens") or 0) for r in rows]
    times = [float(r.get("elapsed_s") or 0.0) for r in rows]

    js_rows = [r for r in rows if r.get("track") == "threejs"]
    motion_rate = (
        round(sum(1 for r in js_rows if (r.get("render") or {}).get("motion_detected")) / len(js_rows) * 100, 1)
        if js_rows
        else None
    )
    orbit_rate = (
        round(sum(1 for r in js_rows if (r.get("render") or {}).get("orbit_changed")) / len(js_rows) * 100, 1)
        if js_rows
        else None
    )

    def _sub_avg(subset: list[dict[str, Any]]) -> dict[str, float | None]:
        res: dict[str, float | None] = {}
        for key, _, _, track_filter in SUBSCORE_DIMS:
            sub = [r for r in subset if track_filter is None or r.get("track") == track_filter]
            vals = [
                float(r["judge"][key])
                for r in sub
                if _is_num((r.get("judge") or {}).get(key))
            ]
            res[key] = round(sum(vals) / len(vals), 2) if vals else None
        return res

    return {
        "n": n,
        "clean_pass": pass_n,
        "clean_pass_rate": round(pass_n / n * 100.0, 1),
        "non_empty": non_empty_n,
        "non_empty_rate": round(non_empty_n / n * 100.0, 1),
        "timed_out": timed_out_n,
        "timeout_rate": round(timed_out_n / n * 100.0, 1),
        "fail_count": fail_n,
        "visual_refinement_count": vis_ref_n,
        "visual_refinement_rate": round(vis_ref_n / n * 100.0, 1),
        "mean_vlm": round(sum(scores_all) / len(scores_all), 2) if scores_all else None,
        "mean_vlm_passed": round(sum(scores_passed) / len(scores_passed), 2) if scores_passed else None,
        "mean_vlm_static": round(sum(scores_static) / len(scores_static), 2) if scores_static else None,
        "active_judge_count": active_count,
        "stage2_frozen_count": stage2_frozen_count,
        "total_issues": total_issues,
        "major_issues": major_issues,
        "total_judge_shots": total_jshots,
        "mean_turns": round(sum(turns) / n, 1),
        "mean_read_images": round(sum(reads) / n, 1),
        "mean_edits": round(sum(edits) / n, 1),
        "mean_output_tokens": round(sum(out_toks) / n, 0),
        "mean_input_tokens": round(sum(in_toks) / n, 0),
        "mean_elapsed_s": round(sum(times) / n, 1),
        "motion_rate": motion_rate,
        "orbit_rate": orbit_rate,
        "subscores_all": _sub_avg(rows),
        "subscores_passed": _sub_avg(passed_rows),
    }


def aggregate_dashboard_metrics(records: list[dict[str, Any]], arms: list[str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for arm in arms:
        arows = [r for r in records if r.get("arm_label") == arm]
        by_track: dict[str, Any] = {}
        for tr in TRACKS:
            trows = [r for r in arows if r.get("track") == tr]
            if not trows:
                continue
            by_tier = {
                tier: _compute_stats([r for r in trows if r.get("tier") == tier])
                for tier in TIERS
                if any(r.get("tier") == tier for r in trows)
            }
            by_track[tr] = {"overall": _compute_stats(trows), "by_tier": by_tier}
        out[arm] = {"overall": _compute_stats(arows), "by_track": by_track}
    return out


def compute_pairwise_summary(
    pairwise_map: dict[str, dict[str, Any]],
    cases: list[dict[str, Any]],
) -> dict[str, Any]:
    if not pairwise_map:
        return {"n": 0, "g": 0, "s": 0, "b": 0, "net_win_pct": 0.0, "by_track": {}, "by_tier": {}}

    case_by_id = {c["id"]: c for c in cases}

    def _tally(items: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(items)
        g = sum(1 for v in items if str(v.get("verdict") or "").upper() == "G")
        s = sum(1 for v in items if str(v.get("verdict") or "").upper() == "S")
        b = sum(1 for v in items if str(v.get("verdict") or "").upper() == "B")
        net = round((g - b) / max(1, n) * 100.0, 1)
        return {"n": n, "g": g, "s": s, "b": b, "net_win_pct": net}

    all_items = list(pairwise_map.values())
    by_track: dict[str, Any] = {}
    for tr in TRACKS:
        sub = [v for cid, v in pairwise_map.items() if (case_by_id.get(cid) or {}).get("track") == tr]
        if sub:
            by_track[tr] = _tally(sub)

    by_tier: dict[str, Any] = {}
    for tier in TIERS:
        sub = [v for cid, v in pairwise_map.items() if (case_by_id.get(cid) or {}).get("tier") == tier]
        if sub:
            by_tier[tier] = _tally(sub)

    res = _tally(all_items)
    res["by_track"] = by_track
    res["by_tier"] = by_tier
    return res


def _build_tier_svg_chart(agg: dict[str, Any], arms: list[str], cases: list[dict[str, Any]]) -> str:
    """Pure SVG grouped bar chart: Track x Tier VLM Mean Score (0-10)."""
    buckets: list[tuple[str, str, str, str]] = []
    for tr in TRACKS:
        for tier in TIERS:
            if any(c.get("track") == tr and c.get("tier") == tier for c in cases):
                buckets.append((tr, tier, f"{TRACK_META[tr]['short']} {tier}", TRACK_META[tr]["label"]))
    if not buckets:
        return ""

    w = 640
    h = 286
    left, right, top, bottom = 46, 20, 48, 54
    plot_w = w - left - right
    plot_h = h - top - bottom
    y0 = top + plot_h

    lines: list[str] = [
        f'<svg viewBox="0 0 {w} {h}" class="chart-svg" role="img" aria-label="Track x Tier VLM 均分对比">',
        '<text x="46" y="20" class="chart-title">分轨道 × 分难度档 VLM 均分（满分 10）</text>',
        '<text x="46" y="36" class="chart-sub">对比 Three.js / Blender 在 L1–L4 四档难度梯度下的综合质量表现</text>',
    ]

    # Legend (top right)
    leg_x = w - right
    for idx in range(len(arms) - 1, -1, -1):
        arm = arms[idx]
        st = _arm_style(idx, len(arms))
        lbl = sanitize_public_text(arm)[:18]
        item_w = max(68, len(lbl) * 6.8 + 20)
        leg_x -= item_w
        lines.append(f'<rect x="{leg_x:.1f}" y="10" width="10" height="10" rx="2" fill="{st["accent"]}" />')
        lines.append(f'<text x="{leg_x + 14:.1f}" y="19" class="legend-txt">{_esc(lbl)}</text>')

    # Horizontal gridlines 0..10
    for tick in (0, 2, 4, 6, 8, 10):
        ty = y0 - (tick / 10.0) * plot_h
        lines.append(f'<line x1="{left}" y1="{ty:.1f}" x2="{w - right}" y2="{ty:.1f}" class="grid-line" />')
        lines.append(f'<text x="{left - 6}" y="{ty + 3.5:.1f}" text-anchor="end" class="axis-lbl">{tick}</text>')
    lines.append(f'<line x1="{left}" y1="{y0:.1f}" x2="{w - right}" y2="{y0:.1f}" class="axis-base" />')

    group_w = plot_w / len(buckets)
    bar_gap = 3.0
    max_bar_w = 24.0
    n_arms = max(1, len(arms))
    bar_w = min(max_bar_w, max(6.0, (group_w * 0.72 - bar_gap * (n_arms - 1)) / n_arms))
    cluster_w = bar_w * n_arms + bar_gap * (n_arms - 1)

    for bi, (tr, tier, short_lbl, track_lbl) in enumerate(buckets):
        cx = left + group_w * (bi + 0.5)
        start_x = cx - cluster_w * 0.5
        for ai, arm in enumerate(arms):
            st = _arm_style(ai, len(arms))
            tstat = ((agg.get(arm, {}).get("by_track", {}).get(tr, {}) or {}).get("by_tier", {}) or {}).get(tier)
            val = tstat.get("mean_vlm") if tstat else None
            bx = start_x + ai * (bar_w + bar_gap)
            if _is_num(val):
                bh = max(2.0, (min(10.0, max(0.0, float(val))) / 10.0) * plot_h)
                by = y0 - bh
                lines.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" rx="3" fill="{st["accent"]}" />')
                lines.append(f'<text x="{bx + bar_w / 2:.1f}" y="{by - 4:.1f}" text-anchor="middle" class="bar-val">{val:.1f}</text>')
            else:
                lines.append(f'<rect x="{bx:.1f}" y="{y0 - 2:.1f}" width="{bar_w:.1f}" height="2" rx="1" fill="#cbd5e1" />')
        lines.append(f'<text x="{cx:.1f}" y="{y0 + 16:.1f}" text-anchor="middle" class="axis-x">{_esc(short_lbl)}</text>')
        lines.append(f'<text x="{cx:.1f}" y="{y0 + 29:.1f}" text-anchor="middle" class="axis-x-sub">{_esc(track_lbl)}</text>')

    lines.append("</svg>")
    return "\n".join(lines)


def _build_per_case_svg_chart(
    cases: list[dict[str, Any]],
    arms: list[str],
    by_key: dict[tuple[str, str], dict[str, Any]],
) -> str:
    """Pure SVG grouped bar chart: Per-case VLM Score (0-10), clickable to jump to case card."""
    if not cases:
        return ""

    n_cases = len(cases)
    n_arms = max(1, len(arms))
    left, right, top, bottom = 44, 18, 48, 56
    min_group_w = max(44.0, n_arms * 16.0 + 16.0)
    w = max(640, int(round(left + right + n_cases * min_group_w)))
    h = 286
    plot_w = w - left - right
    plot_h = h - top - bottom
    y0 = top + plot_h

    lines: list[str] = [
        f'<svg viewBox="0 0 {w} {h}" width="{w}" height="{h}" class="chart-svg chart-svg-scroll" role="img" aria-label="逐题 VLM 综合评分对比">',
        '<text x="44" y="20" class="chart-title">逐题 VLM 综合评分总览（点击柱状图跳转题目详情）</text>',
        f'<text x="44" y="36" class="chart-sub">共 {n_cases} 题 · 灰色短柱表示待运行或未打分</text>',
    ]

    leg_x = w - right
    for idx in range(len(arms) - 1, -1, -1):
        arm = arms[idx]
        st = _arm_style(idx, len(arms))
        lbl = sanitize_public_text(arm)[:18]
        item_w = max(68, len(lbl) * 6.8 + 20)
        leg_x -= item_w
        lines.append(f'<rect x="{leg_x:.1f}" y="10" width="10" height="10" rx="2" fill="{st["accent"]}" />')
        lines.append(f'<text x="{leg_x + 14:.1f}" y="19" class="legend-txt">{_esc(lbl)}</text>')

    for tick in (0, 2, 4, 6, 8, 10):
        ty = y0 - (tick / 10.0) * plot_h
        lines.append(f'<line x1="{left}" y1="{ty:.1f}" x2="{w - right}" y2="{ty:.1f}" class="grid-line" />')
        lines.append(f'<text x="{left - 6}" y="{ty + 3.5:.1f}" text-anchor="end" class="axis-lbl">{tick}</text>')
    lines.append(f'<line x1="{left}" y1="{y0:.1f}" x2="{w - right}" y2="{y0:.1f}" class="axis-base" />')

    group_w = plot_w / n_cases
    bar_gap = 2.5
    bar_w = min(20.0, max(6.0, (group_w * 0.72 - bar_gap * (n_arms - 1)) / n_arms))
    cluster_w = bar_w * n_arms + bar_gap * (n_arms - 1)

    for ci, case in enumerate(cases):
        cid = case["id"]
        cx = left + group_w * (ci + 0.5)
        start_x = cx - cluster_w * 0.5
        short_id = cid
        m = re.match(r"^(js|bl)_(l\d)_(\d+)_", cid)
        if m:
            short_id = f"{m.group(1)}_{m.group(2)}_{m.group(3)}"
        elif len(short_id) > 10:
            short_id = short_id[:10]

        lines.append(f'<a href="#case-{_esc(cid)}" class="svg-bar-link"><title>{_esc(cid)} · {_esc(case.get("title_zh", ""))}</title>')
        for ai, arm in enumerate(arms):
            st = _arm_style(ai, len(arms))
            rec = by_key.get((cid, arm))
            score = (rec.get("judge") or {}).get("overall_score") if rec else None
            bx = start_x + ai * (bar_w + bar_gap)
            if _is_num(score):
                bh = max(2.0, (min(10.0, max(0.0, float(score))) / 10.0) * plot_h)
                by = y0 - bh
                lines.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" rx="2.5" fill="{st["accent"]}" />')
                if bar_w >= 10.0:
                    lines.append(f'<text x="{bx + bar_w / 2:.1f}" y="{by - 3.5:.1f}" text-anchor="middle" class="bar-val">{float(score):.1f}</text>')
            else:
                lines.append(f'<rect x="{bx:.1f}" y="{y0 - 2:.1f}" width="{bar_w:.1f}" height="2" rx="1" fill="#cbd5e1" />')
        lines.append(f'<text x="{cx:.1f}" y="{y0 + 15:.1f}" text-anchor="middle" class="axis-x">{_esc(short_id)}</text>')
        lines.append(f'<text x="{cx:.1f}" y="{y0 + 28:.1f}" text-anchor="middle" class="axis-x-sub">{_esc(case.get("tier", ""))}</text>')
        lines.append("</a>")

    lines.append("</svg>")
    return "\n".join(lines)


def _render_kpi_cards(
    *,
    arms: list[str],
    agg: dict[str, Any],
    pw_summary: dict[str, Any],
) -> str:
    cards: list[str] = []

    def _delta_cls(val: float, higher_better: bool = True) -> str:
        if abs(val) < 1e-6:
            return "kpi-delta neutral"
        good = (val > 0) if higher_better else (val < 0)
        return "kpi-delta pos" if good else "kpi-delta neg"

    if len(arms) == 1:
        arm = arms[0]
        ov = agg[arm]["overall"]
        tr_parts = []
        for tr in TRACKS:
            tov = (agg[arm]["by_track"].get(tr) or {}).get("overall")
            if tov and tov["n"] > 0:
                tr_parts.append(f"{TRACK_META[tr]['label']} {tov['clean_pass']}/{tov['n']} ({tov['clean_pass_rate']}%)")
        cards.append(
            f"<div class='kpi-card'><div class='kpi-label'>Clean + Non-Empty 通过率</div>"
            f"<div class='kpi-pair'><span class='kpi-primary'>{ov['clean_pass']}/{ov['n']} ({ov['clean_pass_rate']}%)</span></div>"
            f"<div class='kpi-delta neutral'>{_esc(' · '.join(tr_parts) or '暂无样本')}</div></div>"
        )
        st_sub = (
            f"Static {_fmt_num(ov['mean_vlm_static'], 2)} → Active {_fmt_num(ov['mean_vlm'], 2)} ({ov['mean_vlm'] - ov['mean_vlm_static']:+.2f})"
            if (_is_num(ov.get("mean_vlm_static")) and _is_num(ov.get("mean_vlm")))
            else f"Non-Empty {ov['non_empty']}/{ov['n']} ({ov['non_empty_rate']}%)"
        )
        cards.append(
            f"<div class='kpi-card'><div class='kpi-label'>{'Active v2 VLM 均分' if ov.get('active_judge_count') else 'VLM 均分（全量 / 通过题）'}</div>"
            f"<div class='kpi-pair'><span class='kpi-primary'>{_fmt_num(ov['mean_vlm'], 2)}</span>"
            f"<span class='kpi-sub-val'>通过题 {_fmt_num(ov['mean_vlm_passed'], 2)}</span></div>"
            f"<div class='kpi-delta neutral'>{_esc(st_sub)}</div></div>"
        )
        cards.append(
            f"<div class='kpi-card'><div class='kpi-label'>视觉自查返修率（Read PNG + Edit）</div>"
            f"<div class='kpi-pair'><span class='kpi-primary'>{ov['visual_refinement_rate']}%</span>"
            f"<span class='kpi-sub-val'>均看图 {ov['mean_read_images']} 次</span></div>"
            f"<div class='kpi-delta neutral'>{ov['visual_refinement_count']}/{ov['n']} 题执行视觉返修</div></div>"
        )
        cards.append(
            f"<div class='kpi-card'><div class='kpi-label'>平均交互轮数 / Edit 次数</div>"
            f"<div class='kpi-pair'><span class='kpi-primary'>{ov['mean_turns']} 轮</span>"
            f"<span class='kpi-sub-val'>均 Edit {ov['mean_edits']} 次</span></div>"
            f"<div class='kpi-delta neutral'>均耗时 {ov['mean_elapsed_s']}s</div></div>"
        )
        cards.append(
            f"<div class='kpi-card'><div class='kpi-label'>平均输出 Tokens</div>"
            f"<div class='kpi-pair'><span class='kpi-primary'>{int(round(ov['mean_output_tokens'])):,} tok</span></div>"
            f"<div class='kpi-delta neutral'>超时 {ov['timed_out']}/{ov['n']} ({ov['timeout_rate']}%) · 失败 {ov['fail_count']} 题</div></div>"
        )
    elif len(arms) == 2:
        a0, a1 = arms[0], arms[1]
        o0, o1 = agg[a0]["overall"], agg[a1]["overall"]

        d_pass = o1["clean_pass_rate"] - o0["clean_pass_rate"]
        cards.append(
            f"<div class='kpi-card'><div class='kpi-label'>Clean + Non-Empty 通过率</div>"
            f"<div class='kpi-pair'><span class='kpi-primary'>{o1['clean_pass']}/{o1['n']} ({o1['clean_pass_rate']}%)</span>"
            f"<span class='kpi-base'>{_esc(a0)} {o0['clean_pass']}/{o0['n']} ({o0['clean_pass_rate']}%)</span></div>"
            f"<div class='{_delta_cls(d_pass, True)}'>{d_pass:+.1f} pp</div></div>"
        )

        v0, v1 = o0["mean_vlm"], o1["mean_vlm"]
        d_vlm = (v1 - v0) if (v0 is not None and v1 is not None) else None
        has_static_both = _is_num(o0.get("mean_vlm_static")) and _is_num(o1.get("mean_vlm_static"))
        vlm_lbl = "Active v2 VLM 均分（满分 10）" if (o0.get("active_judge_count") or o1.get("active_judge_count")) else "全量 VLM 均分（满分 10）"
        if d_vlm is not None and has_static_both:
            v_delta_html = (
                f"<div class='{_delta_cls(d_vlm, True)}'>{d_vlm:+.2f} 分 · "
                f"Static {o0['mean_vlm_static']:.2f} vs {o1['mean_vlm_static']:.2f}</div>"
            )
        elif d_vlm is not None:
            v_delta_html = (
                f"<div class='{_delta_cls(d_vlm, True)}'>{d_vlm:+.2f} 分 · 通过题 {_fmt_num(o0['mean_vlm_passed'], 2)} → {_fmt_num(o1['mean_vlm_passed'], 2)}</div>"
            )
        else:
            v_delta_html = "<div class='kpi-delta neutral'>等待 VLM 打分</div>"
        cards.append(
            f"<div class='kpi-card'><div class='kpi-label'>{vlm_lbl}</div>"
            f"<div class='kpi-pair'><span class='kpi-primary'>{_fmt_num(v1, 2)}</span>"
            f"<span class='kpi-base'>{_esc(a0)} {_fmt_num(v0, 2)}</span></div>"
            f"{v_delta_html}</div>"
        )

        d_vis = o1["visual_refinement_rate"] - o0["visual_refinement_rate"]
        cards.append(
            f"<div class='kpi-card'><div class='kpi-label'>视觉返修率（看图 + 改代码）</div>"
            f"<div class='kpi-pair'><span class='kpi-primary'>{o1['visual_refinement_rate']}%</span>"
            f"<span class='kpi-base'>{_esc(a0)} {o0['visual_refinement_rate']}%</span></div>"
            f"<div class='{_delta_cls(d_vis, True)}'>{d_vis:+.1f} pp · 均看图 {o0['mean_read_images']} → {o1['mean_read_images']} 次</div></div>"
        )

        d_turns = o1["mean_turns"] - o0["mean_turns"]
        cards.append(
            f"<div class='kpi-card'><div class='kpi-label'>平均交互轮数 / Edit</div>"
            f"<div class='kpi-pair'><span class='kpi-primary'>{o1['mean_turns']} 轮</span>"
            f"<span class='kpi-base'>{_esc(a0)} {o0['mean_turns']} 轮</span></div>"
            f"<div class='kpi-delta neutral'>{d_turns:+.1f} 轮 · 均 Edit {o0['mean_edits']} → {o1['mean_edits']} 次</div></div>"
        )

        d_tok = o1["mean_output_tokens"] - o0["mean_output_tokens"]
        cards.append(
            f"<div class='kpi-card'><div class='kpi-label'>平均输出 Tokens / 耗时</div>"
            f"<div class='kpi-pair'><span class='kpi-primary'>{int(round(o1['mean_output_tokens'])):,} tok</span>"
            f"<span class='kpi-base'>{_esc(a0)} {int(round(o0['mean_output_tokens'])):,}</span></div>"
            f"<div class='kpi-delta neutral'>{d_tok:+,.0f} tok · 均耗时 {o0['mean_elapsed_s']}s → {o1['mean_elapsed_s']}s</div></div>"
        )

        if pw_summary["n"] > 0:
            net = pw_summary["net_win_pct"]
            cards.append(
                f"<div class='kpi-card'><div class='kpi-label'>双盲 3 票 G/S/B 净胜率</div>"
                f"<div class='kpi-pair'><span class='kpi-primary'>{net:+.1f}%</span>"
                f"<span class='kpi-base'>G={pw_summary['g']} : S={pw_summary['s']} : B={pw_summary['b']}</span></div>"
                f"<div class='{_delta_cls(net, True)}'>{_esc(a1)} vs {_esc(a0)}（共 {pw_summary['n']} 题）</div></div>"
            )
        else:
            d_to = o1["timeout_rate"] - o0["timeout_rate"]
            cards.append(
                f"<div class='kpi-card'><div class='kpi-label'>超时率（Timeout）</div>"
                f"<div class='kpi-pair'><span class='kpi-primary'>{o1['timed_out']}/{o1['n']} ({o1['timeout_rate']}%)</span>"
                f"<span class='kpi-base'>{_esc(a0)} {o0['timed_out']}/{o0['n']} ({o0['timeout_rate']}%)</span></div>"
                f"<div class='{_delta_cls(d_to, False)}'>{d_to:+.1f} pp</div></div>"
            )
    else:
        # Multi-arm (N >= 3) compact KPI cards showing every arm
        metric_specs = [
            ("Clean Pass 通过率", lambda o: f"{o['clean_pass']}/{o['n']} ({o['clean_pass_rate']}%)"),
            ("全量 VLM 均分", lambda o: f"{_fmt_num(o['mean_vlm'], 2)} (过 {_fmt_num(o['mean_vlm_passed'], 2)})"),
            ("视觉返修率", lambda o: f"{o['visual_refinement_rate']}% (看图 {o['mean_read_images']})"),
            ("平均轮数 / Edit", lambda o: f"{o['mean_turns']}T / {o['mean_edits']}E"),
            ("平均输出 Tokens", lambda o: f"{int(round(o['mean_output_tokens'])):,} tok ({o['mean_elapsed_s']}s)"),
        ]
        for label, fn in metric_specs:
            rows_html = []
            for idx, arm in enumerate(arms):
                st = _arm_style(idx, len(arms))
                ov = agg[arm]["overall"]
                rows_html.append(
                    f"<div class='kpi-multi-row'><span class='arm-dot' style='background:{st['accent']}'></span>"
                    f"<span class='kpi-multi-name'>{_esc(arm)}</span><strong>{_esc(fn(ov))}</strong></div>"
                )
            cards.append(f"<div class='kpi-card'><div class='kpi-label'>{_esc(label)}</div><div class='kpi-multi-list'>{''.join(rows_html)}</div></div>")

    return f"<section class='kpi-grid'>{''.join(cards)}</section>"


def _render_pairwise_banner(arms: list[str], pw_summary: dict[str, Any]) -> str:
    if not pw_summary or pw_summary["n"] <= 0 or len(arms) < 2:
        return ""
    n = max(1, pw_summary["n"])
    g, s, b = pw_summary["g"], pw_summary["s"], pw_summary["b"]
    g_pct = g / n * 100.0
    s_pct = s / n * 100.0
    b_pct = b / n * 100.0
    net = pw_summary["net_win_pct"]
    net_cls = "pos" if net > 0 else ("neg" if net < 0 else "neutral")

    sub_chips = []
    for tr in TRACKS:
        ts = pw_summary["by_track"].get(tr)
        if ts:
            sub_chips.append(
                f"<span class='pw-chip'>{TRACK_META[tr]['label']}: "
                f"<strong>G={ts['g']} S={ts['s']} B={ts['b']}</strong> ({ts['net_win_pct']:+.1f}%)</span>"
            )
    for tier in TIERS:
        ts = pw_summary["by_tier"].get(tier)
        if ts:
            sub_chips.append(
                f"<span class='pw-chip'>{tier}: G={ts['g']} S={ts['s']} B={ts['b']}</span>"
            )

    return (
        "<section class='pw-banner'>"
        "<div class='pw-top'>"
        f"<div class='pw-title'>双盲换位 3 票对决（<strong>{_esc(arms[1])}</strong> vs <span>{_esc(arms[0])}</span>）</div>"
        f"<div class='pw-score'><span>G=<strong>{g}</strong> : S=<strong>{s}</strong> : B=<strong>{b}</strong></span>"
        f"<span class='pw-net {net_cls}'>净胜 {net:+.1f}%</span></div>"
        "</div>"
        "<div class='pw-bar' aria-label='G S B proportion bar'>"
        f"<div class='pw-seg-g' style='width:{g_pct:.1f}%' title='G ({g})'></div>"
        f"<div class='pw-seg-s' style='width:{s_pct:.1f}%' title='S ({s})'></div>"
        f"<div class='pw-seg-b' style='width:{b_pct:.1f}%' title='B ({b})'></div>"
        "</div>"
        f"<div class='pw-chips'>{''.join(sub_chips)}</div>"
        "</section>"
    )


def _render_matrix_table(agg: dict[str, Any], arms: list[str]) -> str:
    rows: list[str] = []
    for idx, arm in enumerate(arms):
        st = _arm_style(idx, len(arms))
        dot = f"<span class='arm-dot' style='background:{st['accent']}'></span>"
        ov_all = agg[arm]["overall"]
        rows.append(
            f"<tr class='overall-row'><td>{dot}<strong>{_esc(arm)}</strong></td><td><code>ALL</code></td>"
            f"<td><strong>全部 ({ov_all['n']})</strong></td>"
            f"<td><strong>{ov_all['clean_pass']}/{ov_all['n']} ({ov_all['clean_pass_rate']}%)</strong></td>"
            f"<td><strong>{_fmt_num(ov_all['mean_vlm'], 2)}</strong></td>"
            f"<td>{_fmt_num(ov_all['mean_vlm_passed'], 2)}</td>"
            f"<td>{ov_all['visual_refinement_rate']}%</td>"
            f"<td>{ov_all['mean_turns']}</td>"
            f"<td>{ov_all['mean_read_images']}</td>"
            f"<td>{int(round(ov_all['mean_output_tokens'])):,} tok</td>"
            f"<td>{ov_all['mean_elapsed_s']}s</td></tr>"
        )
        for tr in TRACKS:
            tr_obj = agg[arm]["by_track"].get(tr)
            if not tr_obj:
                continue
            ov = tr_obj["overall"]
            rows.append(
                f"<tr class='track-row'><td>{dot}<strong>{_esc(arm)}</strong></td>"
                f"<td><span class='track-pill track-{tr}'>{TRACK_META[tr]['label']}</span></td>"
                f"<td><strong>ALL ({ov['n']})</strong></td>"
                f"<td><strong>{ov['clean_pass']}/{ov['n']} ({ov['clean_pass_rate']}%)</strong></td>"
                f"<td><strong>{_fmt_num(ov['mean_vlm'], 2)}</strong></td>"
                f"<td>{_fmt_num(ov['mean_vlm_passed'], 2)}</td>"
                f"<td>{ov['visual_refinement_rate']}%</td>"
                f"<td>{ov['mean_turns']}</td>"
                f"<td>{ov['mean_read_images']}</td>"
                f"<td>{int(round(ov['mean_output_tokens'])):,} tok</td>"
                f"<td>{ov['mean_elapsed_s']}s</td></tr>"
            )
            for tier in TIERS:
                tst = tr_obj["by_tier"].get(tier)
                if not tst:
                    continue
                rows.append(
                    f"<tr><td class='sub-arm'>{_esc(arm)}</td><td><code>{tr}</code></td>"
                    f"<td><span class='tier-mini tier-{tier.lower()}'>{tier}</span> ({tst['n']})</td>"
                    f"<td>{tst['clean_pass']}/{tst['n']} ({tst['clean_pass_rate']}%)</td>"
                    f"<td>{_fmt_num(tst['mean_vlm'], 2)}</td>"
                    f"<td>{_fmt_num(tst['mean_vlm_passed'], 2)}</td>"
                    f"<td>{tst['visual_refinement_rate']}%</td>"
                    f"<td>{tst['mean_turns']}</td>"
                    f"<td>{tst['mean_read_images']}</td>"
                    f"<td>{int(round(tst['mean_output_tokens'])):,} tok</td>"
                    f"<td>{tst['mean_elapsed_s']}s</td></tr>"
                )

    return (
        "<div class='ctx-card'>"
        "<h3>Track × Tier（Three.js L1–L4 / Blender L1–L4）分级统计矩阵</h3>"
        "<div class='table-scroll'>"
        "<table class='mini-tbl matrix-tbl'>"
        "<thead><tr>"
        "<th>模型臂</th><th>轨道</th><th>难度档</th><th>Clean Pass</th>"
        "<th>VLM 全量</th><th>VLM 通过题</th><th>视觉返修率</th>"
        "<th>均轮数</th><th>均看图</th><th>均输出 Tok</th><th>均耗时</th>"
        "</tr></thead>"
        f"<tbody>{''.join(rows)}</tbody>"
        "</table></div></div>"
    )


def _render_subscore_table(agg: dict[str, Any], arms: list[str], cases: list[dict[str, Any]]) -> str:
    present_tracks = {c.get("track") for c in cases}
    active_dims = [d for d in SUBSCORE_DIMS if d[3] is None or d[3] in present_tracks]

    if len(arms) == 1:
        arm = arms[0]
        s_all = agg[arm]["overall"]["subscores_all"]
        s_pass = agg[arm]["overall"]["subscores_passed"]
        body = []
        for key, label, _, _ in active_dims:
            va, vp = s_all.get(key), s_pass.get(key)
            pct = min(100.0, max(0.0, float(va) * 10.0)) if _is_num(va) else 0.0
            body.append(
                f"<tr><td><strong>{_esc(label)}</strong></td>"
                f"<td><strong>{_fmt_num(va, 2)}</strong></td>"
                f"<td>{_fmt_num(vp, 2)}</td>"
                f"<td class='bar-cell'><div class='mini-bar'><div class='mini-bar-fill' style='width:{pct:.1f}%'></div></div></td></tr>"
            )
        return (
            "<div class='ctx-card'>"
            "<h3>VLM 五维子分拆解（0–10）</h3>"
            "<div class='table-scroll'><table class='mini-tbl'>"
            "<thead><tr><th>评估维度</th><th>全量均分</th><th>通过题均分</th><th style='width:34%'>分数条</th></tr></thead>"
            f"<tbody>{''.join(body)}</tbody></table></div></div>"
        )

    if len(arms) == 2:
        a0, a1 = arms[0], arms[1]
        s0_all, s1_all = agg[a0]["overall"]["subscores_all"], agg[a1]["overall"]["subscores_all"]
        s0_p, s1_p = agg[a0]["overall"]["subscores_passed"], agg[a1]["overall"]["subscores_passed"]
        body = []
        for key, label, _, _ in active_dims:
            v0, v1 = s0_all.get(key), s1_all.get(key)
            p0, p1 = s0_p.get(key), s1_p.get(key)

            def _dcell(x: float | None, y: float | None) -> str:
                if x is None or y is None:
                    return "<td>—</td>"
                d = y - x
                cls = "pos" if d > 0.005 else ("neg" if d < -0.005 else "")
                return f"<td class='{cls}'>{d:+.2f}</td>"

            body.append(
                f"<tr><td><strong>{_esc(label)}</strong></td>"
                f"<td>{_fmt_num(v0, 2)}</td><td><strong>{_fmt_num(v1, 2)}</strong></td>{_dcell(v0, v1)}"
                f"<td>{_fmt_num(p0, 2)}</td><td><strong>{_fmt_num(p1, 2)}</strong></td>{_dcell(p0, p1)}</tr>"
            )
        return (
            "<div class='ctx-card'>"
            "<h3>VLM 五维子分对比（0–10）</h3>"
            "<div class='table-scroll'><table class='mini-tbl'>"
            f"<thead><tr><th>维度</th><th>{_esc(a0)} 全量</th><th>{_esc(a1)} 全量</th><th>差值</th>"
            f"<th>{_esc(a0)} 通过</th><th>{_esc(a1)} 通过</th><th>差值</th></tr></thead>"
            f"<tbody>{''.join(body)}</tbody></table></div></div>"
        )

    # N >= 3 arms
    head_cols = "".join(f"<th>{_esc(arm)}</th>" for arm in arms)
    body = []
    for key, label, _, _ in active_dims:
        vals = [agg[arm]["overall"]["subscores_all"].get(key) for arm in arms]
        numeric = [v for v in vals if _is_num(v)]
        best = max(numeric) if numeric else None
        cells = []
        for v in vals:
            if _is_num(v) and best is not None and abs(v - best) < 1e-6:
                cells.append(f"<td class='pos'><strong>{v:.2f}</strong></td>")
            else:
                cells.append(f"<td>{_fmt_num(v, 2)}</td>")
        body.append(f"<tr><td><strong>{_esc(label)}</strong></td>{''.join(cells)}</tr>")
    return (
        "<div class='ctx-card'>"
        "<h3>VLM 五维子分横向对比（全量均值 · 0–10）</h3>"
        f"<div class='table-scroll'><table class='mini-tbl'><thead><tr><th>维度</th>{head_cols}</tr></thead>"
        f"<tbody>{''.join(body)}</tbody></table></div></div>"
    )


def _render_jump_toc(
    cases: list[dict[str, Any]],
    arms: list[str],
    by_key: dict[tuple[str, str], dict[str, Any]],
    pairwise_map: dict[str, dict[str, Any]],
) -> str:
    groups: list[str] = []
    for tr in TRACKS:
        tcases = [c for c in cases if c.get("track") == tr]
        if not tcases:
            continue
        links = []
        for c in tcases:
            cid = c["id"]
            statuses = [_record_status(by_key.get((cid, arm))) for arm in arms]
            if all(s == "pass" for s in statuses):
                dot_cls = "dot-pass"
            elif any(s == "pass" for s in statuses):
                dot_cls = "dot-mixed"
            elif all(s == "pending" for s in statuses):
                dot_cls = "dot-pending"
            else:
                dot_cls = "dot-fail"

            pw = pairwise_map.get(cid)
            pw_badge = ""
            if pw and pw.get("verdict") in ("G", "S", "B"):
                v = pw["verdict"]
                pw_badge = f"<span class='toc-gsb gsb-{v.lower()}'>{v}</span>"

            # Show primary arm score if available
            p_arm = arms[1] if len(arms) == 2 else arms[0]
            rec = by_key.get((cid, p_arm))
            sc = (rec.get("judge") or {}).get("overall_score") if rec else None
            sc_txt = f"<span class='toc-score'>{float(sc):.1f}</span>" if _is_num(sc) else ""

            links.append(
                f"<a class='toc-pill' href='#case-{_esc(cid)}' data-toc-id='{_esc(cid)}'>"
                f"<span class='toc-dot {dot_cls}'></span>"
                f"<span class='toc-tier'>{_esc(c.get('tier', ''))}</span>"
                f"<span class='toc-title'>{_esc(c.get('title_zh') or cid)}</span>"
                f"{sc_txt}{pw_badge}</a>"
            )
        groups.append(
            f"<div class='toc-group'><div class='toc-group-head'>"
            f"<span class='track-pill track-{tr}'>{TRACK_META[tr]['label']}</span>"
            f"<span class='toc-group-cnt'>{len(tcases)} 题</span></div>"
            f"<div class='toc-grid'>{''.join(links)}</div></div>"
        )
    if not groups:
        return ""
    return (
        "<details class='toc-card' open>"
        f"<summary>快速跳转目录（Jump TOC · 共 {len(cases)} 题）</summary>"
        f"<div class='toc-body'>{''.join(groups)}</div>"
        "</details>"
    )


def _render_filter_bar(
    cases: list[dict[str, Any]],
    arms: list[str],
    pairwise_map: dict[str, dict[str, Any]],
) -> str:
    n_all = len(cases)
    n_js = sum(1 for c in cases if c.get("track") == "threejs")
    n_bl = sum(1 for c in cases if c.get("track") == "blender")
    tier_counts = {t: sum(1 for c in cases if c.get("tier") == t) for t in TIERS}

    track_btns = [f"<button type='button' class='fbtn active' data-filter-track='all'>全部轨道 ({n_all})</button>"]
    if n_js:
        track_btns.append(f"<button type='button' class='fbtn' data-filter-track='threejs'>Three.js ({n_js})</button>")
    if n_bl:
        track_btns.append(f"<button type='button' class='fbtn' data-filter-track='blender'>Blender ({n_bl})</button>")

    tier_btns = ["<button type='button' class='fbtn active' data-filter-tier='all'>全部档位</button>"]
    for t in TIERS:
        if tier_counts[t]:
            tier_btns.append(f"<button type='button' class='fbtn' data-filter-tier='{t}'>{t} ({tier_counts[t]})</button>")

    status_btns = [
        "<button type='button' class='fbtn active' data-filter-status='all'>全部状态</button>",
        "<button type='button' class='fbtn' data-filter-status='pass'>PASS</button>",
        "<button type='button' class='fbtn' data-filter-status='fail'>FAIL / TIMEOUT</button>",
    ]
    if len(arms) == 2:
        status_btns.append(f"<button type='button' class='fbtn' data-filter-status='arm1win'>{_esc(arms[1])} 领先</button>")
        status_btns.append(f"<button type='button' class='fbtn' data-filter-status='arm0win'>{_esc(arms[0])} 领先</button>")
        if pairwise_map:
            status_btns.append("<button type='button' class='fbtn' data-filter-status='gsb_g'>盲评 G</button>")
            status_btns.append("<button type='button' class='fbtn' data-filter-status='gsb_s'>盲评 S</button>")
            status_btns.append("<button type='button' class='fbtn' data-filter-status='gsb_b'>盲评 B</button>")

    return (
        "<div class='filter-bar' id='filterBar'>"
        "<div class='filter-groups'>"
        f"<div class='filter-btns'>{''.join(track_btns)}</div>"
        f"<div class='filter-btns'>{''.join(tier_btns)}</div>"
        f"<div class='filter-btns'>{''.join(status_btns)}</div>"
        "</div>"
        "<div class='filter-right'>"
        "<input type='search' id='caseSearch' class='search-input' placeholder='搜索 case ID / 标题 / 缺陷标签…' aria-label='搜索用例' />"
        "<button type='button' class='btn-reset' id='resetFilters'>重置</button>"
        f"<div class='filter-count' id='filterCount'>当前显示 {n_all} / {n_all} 题</div>"
        "</div>"
        "</div>"
    )


def _subscore_pill_cls(val: Any) -> str:
    if not _is_num(val):
        return ""
    if val >= 8:
        return "sub-high"
    if val <= 4:
        return "sub-low"
    return ""


def _render_active_telemetry_diag(jd: dict[str, Any], track: str) -> str:
    init_d = jd.get("initial_diagnostics")
    if not isinstance(init_d, dict) or not init_d:
        return ""
    bits: list[str] = []
    if track == "threejs":
        st = init_d.get("scene_telemetry") if isinstance(init_d.get("scene_telemetry"), dict) else {}
        if st:
            bits.append(f"hook={st.get('hook_active')}")
            bits.append(f"meshes={st.get('mesh_count')}")
            mf = st.get("material_features") if isinstance(st.get("material_features"), dict) else {}
            if mf:
                bits.append(f"canvas_tex={mf.get('canvas_texture_count', 0)}")
        set_cam_cnt = sum(
            sum(1 for a in ((e.get("params") or {}).get("actions") or []) if isinstance(a, dict) and a.get("type") == "set_camera")
            for e in (jd.get("inspection_log") or [])
            if isinstance(e, dict)
        )
        if set_cam_cnt:
            bits.append(f"set_camera_calls={set_cam_cnt}")
    else:
        if init_d.get("contact_method"):
            bits.append(f"contact={init_d.get('contact_method')}")
        if init_d.get("total_parts_checked") is not None:
            bits.append(f"floating={init_d.get('floating_part_count', 0)}/{init_d.get('total_parts_checked')}")
        if init_d.get("denoising_enabled") is not None:
            bits.append(f"OIDN={init_d.get('denoising_enabled')}")
        if init_d.get("judge_lit") is not None:
            bits.append(f"judge_lit={init_d.get('judge_lit')}")
        lights = init_d.get("light_inventory") if isinstance(init_d.get("light_inventory"), list) else []
        if lights:
            bits.append(f"lights={len(lights)}")
        mats = init_d.get("material_node_summary") if isinstance(init_d.get("material_node_summary"), dict) else {}
        if mats.get("material_count") is not None:
            bits.append(f"materials={mats.get('material_count')}")
    if not bits:
        return ""
    return f"<li><strong>Active v2 Telemetry:</strong> <code>{_esc(', '.join(bits))}</code></li>"


def _render_arm_panel(
    *,
    case: dict[str, Any],
    arm: str,
    arm_idx: int,
    total_arms: int,
    rec: dict[str, Any] | None,
    imgs: dict[str, str],
    scene_info: dict[str, Any] | None,
    judge_shots: list[dict[str, Any]] | None = None,
) -> str:
    cid = case["id"]
    track = case["track"]
    st = _arm_style(arm_idx, total_arms)
    is_highlight = (total_arms == 2 and arm_idx == 1) or (total_arms == 1)
    panel_cls = "model-panel panel-highlight" if is_highlight else "model-panel"

    if not rec:
        return (
            f"<div class='{panel_cls}' style='--arm-accent:{st['accent']};--arm-border:{st['border']};--arm-soft:{st['soft']};'>"
            "<div class='panel-head'>"
            f"<div class='panel-title-row'><span class='arm-dot' style='background:{st['accent']}'></span>"
            f"<span class='model-name'>{_esc(arm)}</span><span class='badge badge-pending'>PENDING</span></div>"
            "<div class='vlm-pill'>VLM <strong>—</strong></div>"
            "</div>"
            "<div class='thumb-empty'><div><strong>待运行 / 暂无数据</strong><p>尚未生成该模型臂的评测记录</p></div></div>"
            "</div>"
        )

    rend = rec.get("render") or {}
    telem = rec.get("telemetry") or {}
    jd = rec.get("judge") or {}
    static_jd = rec.get("static_judge") or {}
    is_active = _is_active_judge(jd)
    s2_info = _stage2_diag_info(jd) if is_active else {"ran": False, "frozen_verified": False, "issues_diagnosed": 0, "issues_total": 0, "has_any_rc": False}
    shots_list = judge_shots or []
    status = _record_status(rec)

    badge_map = {
        "pass": ("badge-pass", "PASS"),
        "timeout": ("badge-timeout", "TIMEOUT"),
        "fail": ("badge-fail", "FAIL"),
    }
    b_cls, b_txt = badge_map.get(status, ("badge-fail", "FAIL"))
    timeout_extra_badge = "<span class='badge badge-timeout'>TIMEOUT</span>" if (status == "pass" and bool(rec.get("timed_out"))) else ""
    if is_active:
        if s2_info["ran"] and s2_info["frozen_verified"]:
            jmode_badge = "<span class='badge badge-active' title='Stage-1 黑盒主动巡查出分，分数冻结后 Stage-2 读码定因'>Active v2 · 阶段二根因 ✓</span>"
        elif s2_info["ran"]:
            jmode_badge = "<span class='badge badge-active'>Active v2 · 阶段二根因</span>"
        else:
            jmode_badge = "<span class='badge badge-active'>Active v2</span>"
    else:
        jmode_badge = "<span class='badge badge-static'>Static</span>"

    score = jd.get("overall_score")
    score_str = f"{float(score):.1f}" if _is_num(score) else "—"
    static_score = static_jd.get("overall_score")
    static_cmp_html = ""
    if is_active and _is_num(static_score) and _is_num(score):
        s_diff = float(score) - float(static_score)
        d_cls = "pos" if s_diff > 0.05 else ("neg" if s_diff < -0.05 else "")
        static_cmp_html = f"<span class='vlm-static-cmp'>Static {float(static_score):.1f} <b class='{d_cls}'>{s_diff:+.1f}</b></span>"

    hero_key = "mid.png" if track == "threejs" else "hero.png"
    aux_key = "strip.png" if track == "threejs" else "views.png"
    hero_rel = imgs.get(hero_key)
    aux_rel = imgs.get(aux_key)
    orbit_rel = imgs.get("orbit.png") if track == "threejs" else None

    # Hero media block
    if hero_rel:
        hero_cap = f"{cid} · {arm} · {'Hero Frame (mid.png)' if track == 'threejs' else 'Hero Render (hero.png)'}"
        hero_block = (
            f"<div class='thumb-wrap' data-zoom='{_esc(hero_rel)}' data-caption='{_esc(hero_cap)}'>"
            f"<img src='{_esc(hero_rel)}' alt='{_esc(hero_cap)}' loading='lazy' />"
            "<span class='zoom-hint'>点击放大</span></div>"
        )
    else:
        err_snip = ""
        if status == "timeout":
            err_snip = "运行超时，未生成有效渲染帧"
        elif track == "threejs" and rend.get("errors"):
            err_snip = sanitize_public_text("; ".join(str(e) for e in (rend.get("errors") or [])[:2]))[:180]
        elif rend.get("error"):
            err_snip = sanitize_public_text(str(rend.get("error")).splitlines()[-1])[:180]
        else:
            err_snip = "未生成渲染图或画布为空"
        hero_block = f"<div class='thumb-empty'><div><strong>无可用渲染帧</strong><p>{_esc(err_snip)}</p></div></div>"

    # Secondary strip / views block
    if aux_rel:
        aux_label = "3帧动画条带 · t=0.05s / 2.0s / 4.0s" if track == "threejs" else "2×2 多视角 · Front / Back / Side / Top"
        aux_cap = f"{cid} · {arm} · {aux_label}"
        aux_cls = "strip-wrap strip-views" if track == "blender" else "strip-wrap"
        aux_block = (
            f"<div class='{aux_cls}' data-zoom='{_esc(aux_rel)}' data-caption='{_esc(aux_cap)}'>"
            f"<img src='{_esc(aux_rel)}' alt='{_esc(aux_cap)}' loading='lazy' />"
            f"<span class='media-label'>{_esc(aux_label)}</span></div>"
        )
    else:
        aux_empty_lbl = "无 3 帧动画条带（strip.png）" if track == "threejs" else "无 2×2 多视角图（views.png）"
        aux_block = f"<div class='strip-empty'>{aux_empty_lbl}</div>"

    # Optional orbit verification image (Three.js)
    orbit_block = ""
    if orbit_rel:
        orb_ok = bool(rend.get("orbit_changed"))
        orb_rms = rend.get("orbit_diff_rms")
        orb_meta = f"Orbit 拖拽验证 · {'响应 ✓' if orb_ok else '无变化'}" + (f" (rms={orb_rms})" if orb_rms is not None else "")
        orb_cap = f"{cid} · {arm} · {orb_meta}"
        orbit_block = (
            f"<div class='orbit-row'>"
            f"<div class='orbit-thumb' data-zoom='{_esc(orbit_rel)}' data-caption='{_esc(orb_cap)}'>"
            f"<img src='{_esc(orbit_rel)}' alt='{_esc(orb_cap)}' loading='lazy' /></div>"
            f"<div class='orbit-meta'><strong>{_esc(orb_meta)}</strong>"
            f"<span>点击缩略图放大检查交互拖拽后视角</span></div></div>"
        )

    # 5-dim VLM judge scores
    dim_keys = (
        ("subject_visibility", "主体可见度", "主体"),
        ("geometry_physics", "几何与物理", "几何"),
        ("aesthetic_lighting", "审美与光照", "审美"),
        ("prompt_alignment", "指令还原度", "指令"),
        ("animation_quality", "动画质量", "动画") if track == "threejs" else ("multiview_consistency", "多视角一致性", "多视角"),
    )
    sub_pills = []
    for dk, dtitle, dshort in dim_keys:
        dv = jd.get(dk)
        dv_txt = str(int(round(float(dv)))) if _is_num(dv) else "—"
        sub_pills.append(
            f"<span class='sub-pill {_subscore_pill_cls(dv)}' title='{_esc(dtitle)}'>{_esc(dshort)} <b>{_esc(dv_txt)}</b></span>"
        )

    # Telemetry grid
    turns = int(telem.get("turns") or 0)
    out_tok = int(telem.get("output_tokens") or 0)
    read_img = int(telem.get("read_image_count") or 0)
    edit_cnt = int(telem.get("edit_count") or 0)
    elapsed_s = rec.get("elapsed_s")
    elapsed_txt = f"{float(elapsed_s):.1f}s" if _is_num(elapsed_s) else "—"
    vis_ref = bool(telem.get("did_visual_refinement"))

    if track == "threejs":
        mot_ok = bool(rend.get("motion_detected"))
        mot_rms = rend.get("motion_diff_rms")
        extra_lbl = "动画 / Orbit"
        extra_val = ("有动画" if mot_ok else "静态") + (f" ({mot_rms})" if mot_rms is not None else "")
        extra_cls = "metric-good" if mot_ok else "metric-warn"
    else:
        meshes = rend.get("mesh_count")
        verts = rend.get("vertex_count")
        extra_lbl = "几何规模"
        extra_val = f"{meshes or 0}M / {_fmt_compact_int(verts or 0)}V"
        extra_cls = "metric-good" if (meshes or 0) > 0 else "metric-warn"

    ref_cls = "metric-good" if vis_ref else ""
    metrics_html = (
        "<div class='metrics-grid'>"
        f"<div><span>轮数</span><b>{turns}T</b></div>"
        f"<div><span>输出 Tokens</span><b>{out_tok:,} tok</b></div>"
        f"<div class='{ref_cls}'><span>看图 / Edit</span><b>{read_img} 次 / {edit_cnt}E</b></div>"
        f"<div><span>耗时</span><b>{_esc(elapsed_txt)}</b></div>"
        f"<div class='{extra_cls}'><span>{_esc(extra_lbl)}</span><b>{_esc(extra_val)}</b></div>"
        f"<div class='{ref_cls}'><span>视觉返修</span><b>{'已返修 ✓' if vis_ref else '未返修'}</b></div>"
        "</div>"
    )

    # Defect tags
    defect_tags = [sanitize_public_text(t) for t in (jd.get("defect_tags") or []) if str(t).strip()]
    if defect_tags:
        chips_html = "".join(f"<span class='defect-chip'>{_esc(t)}</span>" for t in defect_tags)
    elif status == "pass" and not jd.get("hard_defect"):
        chips_html = "<span class='ok-chip'>无显著缺陷标签</span>"
    else:
        chips_html = ""

    # Judge note & Active v2 evidence shots + structured issues_found
    note = sanitize_public_text(jd.get("verdict_note") or "")
    note_html = f"<p class='verdict-note'>{_esc(note)}</p>" if note else ""

    jshots_html = ""
    if is_active and shots_list:
        step_cnt = int(jd.get("total_steps") or 0)
        shot_thumbs = []
        for sh in shots_list:
            step_lbl = f"Step {sh['step']}" if sh.get("step") is not None else "Shot"
            reason_bit = f" · {sh['reason']}" if sh.get("reason") else ""
            cap = f"{cid} · {arm} · 裁判证据图 {sh['label']} ({step_lbl}{reason_bit})"
            shot_thumbs.append(
                f"<div class='jshot-item' data-zoom='{_esc(sh['img_rel'])}' data-caption='{_esc(cap)}'>"
                f"<img src='{_esc(sh['img_rel'])}' alt='{_esc(sh['label'])}' loading='lazy' />"
                f"<span class='jshot-lbl' title='{_esc(cap)}'>{_esc(sh['label'])}</span></div>"
            )
        meta_step = f" · {step_cnt} 步主动巡查" if step_cnt else ""
        jshots_html = (
            "<details class='jshots-details' open>"
            f"<summary>裁判自拍证据图（{len(shots_list)} 张{meta_step} · 点击放大）</summary>"
            f"<div class='jshots-strip'>{''.join(shot_thumbs)}</div>"
            "</details>"
        )

    issues_html = ""
    raw_issues = [x for x in (jd.get("issues_found") or []) if isinstance(x, dict)]
    if is_active and raw_issues:
        issue_cards = []
        for idx_i, it in enumerate(raw_issues, 1):
            sev = str(it.get("severity") or "minor").lower()
            sev_cls = {"critical": "sev-critical", "major": "sev-major", "minor": "sev-minor"}.get(sev, "sev-info")
            cat = sanitize_public_text(it.get("category") or "general")
            summ = sanitize_public_text(it.get("summary") or "")
            evid = sanitize_public_text(it.get("evidence") or "")
            shot_ref = sanitize_public_text(it.get("shot") or "")
            rc_txt = sanitize_public_text(it.get("root_cause") or "")
            fix_txt = sanitize_public_text(it.get("fix_hint") or "")

            resolved = _resolve_issue_shot(shot_ref, shots_list)
            shot_btn = ""
            if resolved:
                s_cap = f"{cid} · {arm} · Issue #{idx_i} ({sev.upper()}) · {resolved['label']}"
                shot_btn = (
                    f"<button type='button' class='issue-shot-btn' data-zoom='{_esc(resolved['img_rel'])}' "
                    f"data-caption='{_esc(s_cap)}' data-zoom-alias='1'>📷 {_esc(resolved['label'])}</button>"
                )
            elif shot_ref:
                shot_btn = f"<span class='issue-shot-lbl'>📷 {_esc(Path(shot_ref).name)}</span>"

            rc_html = ""
            if rc_txt or fix_txt:
                rc_parts = []
                if rc_txt:
                    rc_parts.append(f"<div class='rc-row'><strong>代码根因 (Root Cause)：</strong>{_esc(rc_txt)}</div>")
                if fix_txt:
                    rc_parts.append(f"<div class='rc-row rc-fix'><strong>修复建议 (Fix Hint)：</strong>{_esc(fix_txt)}</div>")
                rc_html = (
                    "<details class='rc-details'>"
                    "<summary>展开代码根因 &amp; 修复建议 (Stage-2)</summary>"
                    f"<div class='rc-body'>{''.join(rc_parts)}</div>"
                    "</details>"
                )

            issue_cards.append(
                "<div class='issue-item'>"
                "<div class='issue-head'>"
                f"<span class='sev-badge {sev_cls}'>{_esc(sev.upper())}</span>"
                f"<span class='issue-cat'>{_esc(cat)}</span>"
                f"{shot_btn}"
                "</div>"
                f"<div class='issue-summary'>{_esc(summ)}</div>"
                + (f"<div class='issue-evidence'>{_esc(evid)}</div>" if evid else "")
                + f"{rc_html}</div>"
            )
        frozen_tag = " · 阶段一分数冻结 ✓" if s2_info["frozen_verified"] else ""
        issues_html = (
            "<div class='issues-box'>"
            f"<div class='issues-title'>发现的问题与代码根因（{len(issue_cards)} 项{frozen_tag}）</div>"
            f"<div class='issues-list'>{''.join(issue_cards)}</div>"
            "</div>"
        )

    diag_items: list[str] = []
    if rec.get("model"):
        diag_items.append(f"<li><strong>Model:</strong> <code>{_esc(rec.get('model'))}</code></li>")
    if jd.get("judge_model"):
        jm_lbl = f"{jd.get('judge_model')} ({jd.get('judge_mode')})" if jd.get("judge_mode") else str(jd.get("judge_model"))
        diag_items.append(f"<li><strong>Judge:</strong> <code>{_esc(jm_lbl)}</code></li>")
    active_telem_li = _render_active_telemetry_diag(jd, track) if is_active else ""
    if active_telem_li:
        diag_items.append(active_telem_li)
    diag_items.append(
        f"<li><strong>Telemetry:</strong> write={telem.get('write_count', 0)}, edit={edit_cnt}, "
        f"bash={telem.get('bash_count', 0)}, read={telem.get('read_count', 0)}, "
        f"render_runs={telem.get('render_runs', 0)}, input_tok={int(telem.get('input_tokens') or 0):,}, "
        f"cache_read={int(telem.get('cache_read_input_tokens') or 0):,}</li>"
    )
    if track == "threejs":
        ps = rend.get("pixel_stats") or {}
        diag_items.append(
            f"<li><strong>Render:</strong> runtime_clean={rend.get('runtime_clean')}, "
            f"canvas_non_empty={rend.get('canvas_non_empty')}, fg_ratio={ps.get('fg_ratio')}, "
            f"motion_rms={rend.get('motion_diff_rms')}, orbit_changed={rend.get('orbit_changed')} "
            f"(rms={rend.get('orbit_diff_rms')})</li>"
        )
        if rend.get("errors"):
            errs = "; ".join(sanitize_public_text(e) for e in (rend.get("errors") or [])[:4])
            diag_items.append(f"<li class='diag-err'><strong>Errors:</strong> <code>{_esc(errs)}</code></li>")
    else:
        diag_items.append(
            f"<li><strong>Blender:</strong> runtime_clean={rend.get('runtime_clean')}, "
            f"meshes={rend.get('mesh_count')}, verts={rend.get('vertex_count')}, faces={rend.get('face_count')}, "
            f"bbox={_esc(rend.get('bbox_extents'))}, custom_lights={rend.get('has_custom_lights')}, "
            f"custom_cam={rend.get('used_custom_hero_camera')}, glb={_fmt_kb(rend.get('glb_bytes'))}</li>"
        )
        if rend.get("error"):
            err_txt = sanitize_public_text(rend.get("error"))[-400:]
            diag_items.append(f"<li class='diag-err'><strong>Error:</strong> <code>{_esc(err_txt)}</code></li>")

    diag_html = (
        "<details class='diag-details'><summary>展开评委与渲染诊断详情</summary>"
        f"<ul class='diag-list'>{''.join(diag_items)}</ul></details>"
    )

    # Panel footer actions
    if track == "threejs":
        if scene_info and scene_info.get("rel_path"):
            s_rel = scene_info["rel_path"]
            s_kb = _fmt_kb(scene_info.get("size_bytes"))
            s_title = f"{cid} · {arm} · 交互式 Three.js 场景"
            foot_html = (
                "<div class='panel-foot'>"
                f"<button type='button' class='btn-scene btn-scene-preview' data-scene-url='{_esc(s_rel)}' data-scene-title='{_esc(s_title)}'>"
                "▶ 交互预览 3D 场景</button>"
                f"<a class='btn-scene-link' href='{_esc(s_rel)}' target='_blank' rel='noopener'>新窗口打开 (scene.html · {s_kb})</a>"
                "</div>"
            )
        else:
            foot_html = "<div class='panel-foot'><span class='btn-scene disabled'>无 scene.html</span></div>"
    else:
        glb_bytes = rend.get("glb_bytes") or 0
        cam_badge = " · 自定义机位 ✓" if rend.get("used_custom_hero_camera") else ""
        lit_badge = " · 自定义灯光 ✓" if rend.get("has_custom_lights") else ""
        foot_txt = (
            f"Blender Cycles · GLB {_fmt_kb(glb_bytes)}{cam_badge}{lit_badge}"
            if glb_bytes > 0
            else f"Blender Cycles · 未导出 GLB{cam_badge}{lit_badge}"
        )
        foot_html = f"<div class='panel-foot'><span class='btn-scene disabled'>{_esc(foot_txt)}</span></div>"

    media_inner = (
        f"<div class='media-stack'>{hero_block}{aux_block}{orbit_block}</div>"
        if total_arms != 1
        else f"<div class='media-single-grid'><div class='media-main'>{hero_block}{orbit_block}</div><div class='media-aux'>{aux_block}</div></div>"
    )

    return (
        f"<div class='{panel_cls}' style='--arm-accent:{st['accent']};--arm-border:{st['border']};--arm-soft:{st['soft']};'>"
        "<div class='panel-head'>"
        f"<div class='panel-title-row'><span class='arm-dot' style='background:{st['accent']}'></span>"
        f"<span class='model-name'>{_esc(arm)}</span><span class='badge {b_cls}'>{b_txt}</span>{timeout_extra_badge}{jmode_badge}</div>"
        f"<div class='vlm-pill-wrap'><div class='vlm-pill'>VLM <strong>{_esc(score_str)}</strong></div>{static_cmp_html}</div>"
        "</div>"
        f"{media_inner}"
        f"{jshots_html}"
        f"<div class='sub-row'>{''.join(sub_pills)}</div>"
        f"{metrics_html}"
        f"<div class='chips-row'>{chips_html}</div>"
        f"{note_html}"
        f"{issues_html}"
        f"{diag_html}"
        f"{foot_html}"
        "</div>"
    )


def _render_case_card(
    *,
    case: dict[str, Any],
    arms: list[str],
    by_key: dict[tuple[str, str], dict[str, Any]],
    rel_imgs: dict[tuple[str, str], dict[str, str]],
    rel_scenes: dict[tuple[str, str], dict[str, Any]],
    rel_jshots: dict[tuple[str, str], list[dict[str, Any]]] | None,
    pairwise: dict[str, Any] | None,
) -> str:
    cid = case["id"]
    track = case["track"]
    tier = case["tier"]
    title_zh = sanitize_public_text(case.get("title_zh") or cid)
    prompt = sanitize_public_text(case.get("prompt") or "")
    checklist = [sanitize_public_text(x) for x in (case.get("checklist") or []) if str(x).strip()]

    arm_statuses = [_record_status(by_key.get((cid, arm))) for arm in arms]
    if all(s == "pass" for s in arm_statuses):
        card_status = "pass"
    elif all(s == "pending" for s in arm_statuses):
        card_status = "pending"
    elif any(s == "pass" for s in arm_statuses):
        card_status = "mixed"
    else:
        card_status = "fail"

    # Winner / delta computation for 2-arm mode
    winner_attr = "na"
    delta_pill = ""
    score_summary_parts = []
    for arm in arms:
        rec = by_key.get((cid, arm))
        st_txt = _record_status(rec).upper()
        sc = (rec.get("judge") or {}).get("overall_score") if rec else None
        sc_txt = f"{float(sc):.1f}" if _is_num(sc) else "—"
        score_summary_parts.append(f"{_esc(arm)} <b>{_esc(sc_txt)}</b> ({st_txt})")

    if len(arms) == 2:
        r0, r1 = by_key.get((cid, arms[0])), by_key.get((cid, arms[1]))
        s0 = (r0.get("judge") or {}).get("overall_score") if r0 else None
        s1 = (r1.get("judge") or {}).get("overall_score") if r1 else None
        if _is_num(s0) and _is_num(s1):
            diff = float(s1) - float(s0)
            if diff > 0.05:
                winner_attr = "arm1"
                delta_pill = f"<span class='delta-pill pos'>{_esc(arms[1])} +{diff:.1f}</span>"
            elif diff < -0.05:
                winner_attr = "arm0"
                delta_pill = f"<span class='delta-pill neg'>{_esc(arms[0])} +{abs(diff):.1f}</span>"
            else:
                winner_attr = "tie"
                delta_pill = "<span class='delta-pill'>平分 0.0</span>"

    # Blind pairwise G/S/B badge & reason
    gsb_attr = "none"
    pw_badge = ""
    pw_reason_html = ""
    if pairwise and pairwise.get("verdict"):
        verdict = str(pairwise["verdict"]).upper()
        if verdict in ("G", "S", "B"):
            gsb_attr = verdict.lower()
            votes = ",".join(sanitize_public_text(v) for v in (pairwise.get("votes") or []))
            v_cls = {"G": "gsb-pill-g", "S": "gsb-pill-s", "B": "gsb-pill-b"}[verdict]
            pw_badge = f"<span class='gsb-pill {v_cls}'>盲评 {verdict}" + (f" ({_esc(votes)})" if votes else "") + "</span>"
            reason = sanitize_public_text(pairwise.get("reason") or "")
            if reason:
                pw_reason_html = f"<div class='pw-case-reason'><strong>双盲裁决说明：</strong>{_esc(reason)}</div>"

    # Search index text
    defect_tokens: list[str] = []
    for arm in arms:
        rec = by_key.get((cid, arm))
        if rec:
            jd_s = rec.get("judge") or {}
            for d in (jd_s.get("defect_tags") or []):
                defect_tokens.append(sanitize_public_text(d))
            for it in (jd_s.get("issues_found") or []):
                if isinstance(it, dict):
                    defect_tokens.append(sanitize_public_text(it.get("category") or ""))
                    defect_tokens.append(sanitize_public_text(it.get("summary") or "")[:120])
    search_blob = " ".join([cid, title_zh, track, tier, str(case.get("category") or ""), prompt[:260], " ".join(defect_tokens)]).lower()

    # Collapsible prompt + checklist
    prompt_preview = (prompt[:135] + "…") if len(prompt) > 135 else prompt
    chk_lis = "".join(f"<li>{_esc(item)}</li>" for item in checklist)
    meta_bits = []
    if case.get("category"):
        meta_bits.append(f"类别: <code>{_esc(case['category'])}</code>")
    if case.get("recommended_max_turns"):
        meta_bits.append(f"推荐上限: {int(case['recommended_max_turns'])} 轮")
    if case.get("recommended_timeout_s"):
        meta_bits.append(f"超时阈值: {int(case['recommended_timeout_s'])}s")
    prompt_block = (
        "<details class='prompt-details'>"
        f"<summary><span class='prompt-preview-lbl'>Prompt</span>"
        f"<span class='prompt-preview-txt'>{_esc(prompt_preview)}</span>"
        f"<span class='prompt-toggle-chip'>展开全文 &amp; 验收项 ({len(checklist)})</span></summary>"
        "<div class='prompt-body'>"
        f"<p class='case-prompt-full'>{_esc(prompt)}</p>"
        + (f"<div class='checklist-box'><strong>技术验收清单（Checklist）</strong><ul>{chk_lis}</ul></div>" if chk_lis else "")
        + (f"<div class='prompt-meta-row'>{' · '.join(meta_bits)}</div>" if meta_bits else "")
        + "</div></details>"
    )

    panes = [
        _render_arm_panel(
            case=case,
            arm=arm,
            arm_idx=idx,
            total_arms=len(arms),
            rec=by_key.get((cid, arm)),
            imgs=rel_imgs.get((cid, arm)) or {},
            scene_info=rel_scenes.get((cid, arm)),
            judge_shots=(rel_jshots or {}).get((cid, arm)) or [],
        )
        for idx, arm in enumerate(arms)
    ]
    grid_cls = "arm-grid arms-1" if len(arms) == 1 else ("arm-grid arms-2" if len(arms) == 2 else "arm-grid arms-multi")

    return (
        f"<article class='case-card' id='case-{_esc(cid)}' "
        f"data-case-id='{_esc(cid)}' data-track='{_esc(track)}' data-tier='{_esc(tier)}' "
        f"data-status='{_esc(card_status)}' data-winner='{_esc(winner_attr)}' "
        f"data-gsb='{_esc(gsb_attr)}' data-search='{_esc(search_blob)}'>"
        "<div class='case-head'>"
        "<div class='case-id-group'>"
        f"<span class='tier-mini tier-{tier.lower()}'>{_esc(tier)}</span>"
        f"<span class='track-pill track-{_esc(track)}'>{TRACK_META.get(track, {}).get('label', track)}</span>"
        f"<span class='case-title'>{_esc(title_zh)}</span>"
        f"<code class='case-id-code'>{_esc(cid)}</code>"
        f"{delta_pill}{pw_badge}"
        "</div>"
        f"<div class='case-score-summary'>{' vs '.join(score_summary_parts)}</div>"
        "</div>"
        f"{pw_reason_html}"
        f"{prompt_block}"
        f"<div class='{grid_cls}'>{''.join(panes)}</div>"
        "</article>"
    )


def _build_public_report_json(
    *,
    title: str,
    subtitle: str,
    generated_at: str,
    arms: list[str],
    cases: list[dict[str, Any]],
    records: list[dict[str, Any]],
    agg: dict[str, Any],
    pairwise_map: dict[str, dict[str, Any]],
    pw_summary: dict[str, Any],
    rel_imgs: dict[tuple[str, str], dict[str, str]],
    rel_scenes: dict[tuple[str, str], dict[str, Any]],
    rel_jshots: dict[tuple[str, str], list[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Build a strictly public-safe structured JSON snapshot (zero host paths/IPs/secrets)."""
    by_key = {(r["case_id"], r["arm_label"]): r for r in records}
    public_cases = []
    for c in cases:
        cid = c["id"]
        arm_entries = {}
        for arm in arms:
            rec = by_key.get((cid, arm))
            if not rec:
                arm_entries[arm] = {"status": "pending"}
                continue
            telem = rec.get("telemetry") or {}
            rend = rec.get("render") or {}
            jd = rec.get("judge") or {}
            static_jd = rec.get("static_judge") or {}
            shots_list = (rel_jshots or {}).get((cid, arm)) or []
            s2_info = _stage2_diag_info(jd) if _is_active_judge(jd) else None
            public_issues = []
            for it in (jd.get("issues_found") or []):
                if not isinstance(it, dict):
                    continue
                sref = sanitize_public_text(it.get("shot") or "")
                res_sh = _resolve_issue_shot(sref, shots_list)
                public_issues.append(
                    {
                        "severity": sanitize_public_text(it.get("severity") or ""),
                        "category": sanitize_public_text(it.get("category") or ""),
                        "summary": sanitize_public_text(it.get("summary") or ""),
                        "evidence": sanitize_public_text(it.get("evidence") or ""),
                        "shot": sref,
                        "shot_img": res_sh["img_rel"] if res_sh else None,
                        "root_cause": sanitize_public_text(it.get("root_cause") or ""),
                        "fix_hint": sanitize_public_text(it.get("fix_hint") or ""),
                    }
                )
            arm_entries[arm] = {
                "status": _record_status(rec),
                "model": sanitize_public_text(rec.get("model") or ""),
                "elapsed_s": rec.get("elapsed_s"),
                "timed_out": bool(rec.get("timed_out")),
                "telemetry": {
                    "turns": int(telem.get("turns") or 0),
                    "write_count": int(telem.get("write_count") or 0),
                    "edit_count": int(telem.get("edit_count") or 0),
                    "read_image_count": int(telem.get("read_image_count") or 0),
                    "render_runs": int(telem.get("render_runs") or 0),
                    "did_visual_refinement": bool(telem.get("did_visual_refinement")),
                    "input_tokens": int(telem.get("input_tokens") or 0),
                    "output_tokens": int(telem.get("output_tokens") or 0),
                },
                "render": {
                    "runtime_clean": bool(rend.get("runtime_clean")),
                    "canvas_non_empty": bool(rend.get("canvas_non_empty")),
                    "motion_detected": rend.get("motion_detected"),
                    "motion_diff_rms": rend.get("motion_diff_rms"),
                    "orbit_changed": rend.get("orbit_changed"),
                    "orbit_diff_rms": rend.get("orbit_diff_rms"),
                    "mesh_count": rend.get("mesh_count"),
                    "vertex_count": rend.get("vertex_count"),
                    "face_count": rend.get("face_count"),
                    "glb_bytes": rend.get("glb_bytes"),
                    "has_custom_lights": rend.get("has_custom_lights"),
                    "used_custom_hero_camera": rend.get("used_custom_hero_camera"),
                },
                "judge": {
                    "judge_mode": sanitize_public_text(jd.get("judge_mode") or ("active_v2" if _is_active_judge(jd) else "static")),
                    "overall_score": jd.get("overall_score"),
                    "static_overall_score": static_jd.get("overall_score") if _is_num(static_jd.get("overall_score")) else None,
                    "subject_visibility": jd.get("subject_visibility"),
                    "geometry_physics": jd.get("geometry_physics"),
                    "aesthetic_lighting": jd.get("aesthetic_lighting"),
                    "prompt_alignment": jd.get("prompt_alignment"),
                    "animation_quality": jd.get("animation_quality"),
                    "multiview_consistency": jd.get("multiview_consistency"),
                    "hard_defect": jd.get("hard_defect"),
                    "defect_tags": [sanitize_public_text(t) for t in (jd.get("defect_tags") or [])],
                    "verdict_note": sanitize_public_text(jd.get("verdict_note") or ""),
                    "total_steps": int(jd.get("total_steps") or 0) if _is_active_judge(jd) else None,
                    "total_shots": len(shots_list) if _is_active_judge(jd) else None,
                    "stage1_scores_frozen_verified": s2_info["frozen_verified"] if s2_info else None,
                    "issues_found": public_issues,
                },
                "assets": {
                    "images": rel_imgs.get((cid, arm)) or {},
                    "scene_html": (rel_scenes.get((cid, arm)) or {}).get("rel_path"),
                    "judge_shots": [
                        {"label": sh["label"], "img": sh["img_rel"], "step": sh["step"]}
                        for sh in shots_list
                    ],
                },
            }
        pw = pairwise_map.get(cid)
        public_pw = None
        if pw:
            public_pw = {
                "verdict": sanitize_public_text(pw.get("verdict") or ""),
                "votes": [sanitize_public_text(v) for v in (pw.get("votes") or [])],
                "reason": sanitize_public_text(pw.get("reason") or ""),
            }
        public_cases.append(
            {
                "id": cid,
                "track": c["track"],
                "tier": c["tier"],
                "category": sanitize_public_text(c.get("category") or ""),
                "title_zh": sanitize_public_text(c.get("title_zh") or cid),
                "prompt": sanitize_public_text(c.get("prompt") or ""),
                "checklist": [sanitize_public_text(x) for x in (c.get("checklist") or [])],
                "pairwise": public_pw,
                "arms": arm_entries,
            }
        )

    return {
        "schema_version": 1,
        "suite": "bench-3d-multiturn-v1",
        "title": sanitize_public_text(title),
        "subtitle": sanitize_public_text(subtitle),
        "generated_at": generated_at,
        "arms": [sanitize_public_text(a) for a in arms],
        "total_cases": len(cases),
        "completed_samples": len(records),
        "metrics": agg,
        "pairwise_summary": pw_summary,
        "cases": public_cases,
    }


CSS_STYLES = """
:root {
  --bg: #f4f6f9;
  --surface: #ffffff;
  --surface-alt: #f8fafc;
  --text: #0f172a;
  --body: #334155;
  --muted: #475569;
  --border: #e2e8f0;
  --base: #64748b;
  --primary: #0f766e;
  --primary-soft: #ecfdf5;
  --pos: #047857;
  --pos-bg: #d1fae5;
  --neg: #b91c1c;
  --neg-bg: #fee2e2;
  --warn: #b45309;
  --warn-bg: #fef3c7;
}
* { box-sizing: border-box; }
html { scroll-behavior: smooth; }
body {
  margin: 0;
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Hiragino Sans GB", "Microsoft YaHei", sans-serif;
  background: var(--bg);
  color: var(--text);
  line-height: 1.5;
  font-size: 14px;
}
.wrap { max-width: 1460px; margin: 0 auto; padding: 22px 20px 64px; }

.hero {
  background: linear-gradient(135deg, #0f172a 0%, #134e4a 100%);
  color: #f8fafc;
  border-radius: 14px;
  padding: 24px 28px;
  margin-bottom: 18px;
  box-shadow: 0 8px 24px rgba(15, 23, 42, 0.12);
}
.hero h1 { margin: 0 0 8px; font-size: 24px; font-weight: 800; letter-spacing: -0.01em; }
.hero p { margin: 0; color: #cbd5e1; font-size: 14px; }
.hero-meta { display: flex; flex-wrap: wrap; gap: 9px; margin-top: 14px; }
.hero-tag {
  background: rgba(255,255,255,0.12);
  border: 1px solid rgba(255,255,255,0.2);
  padding: 4px 11px;
  border-radius: 999px;
  font-size: 12px;
  color: #e2e8f0;
  font-variant-numeric: tabular-nums;
}

.pw-banner {
  background: var(--surface);
  border: 1px solid #99f6e4;
  border-radius: 12px;
  padding: 14px 18px;
  margin-bottom: 18px;
  box-shadow: 0 2px 6px rgba(15, 118, 110, 0.06);
}
.pw-top { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 10px; margin-bottom: 10px; }
.pw-title { font-size: 14.5px; color: var(--text); }
.pw-score { font-size: 14.5px; font-variant-numeric: tabular-nums; display: flex; align-items: center; gap: 10px; }
.pw-net { padding: 2px 9px; border-radius: 999px; font-size: 12.5px; font-weight: 700; }
.pw-net.pos { background: var(--pos-bg); color: var(--pos); }
.pw-net.neg { background: var(--neg-bg); color: var(--neg); }
.pw-net.neutral { background: var(--surface-alt); color: var(--muted); }
.pw-bar { height: 10px; border-radius: 999px; overflow: hidden; display: flex; background: #e2e8f0; margin-bottom: 10px; }
.pw-seg-g { background: #10b981; }
.pw-seg-s { background: #94a3b8; }
.pw-seg-b { background: #ef4444; }
.pw-chips { display: flex; flex-wrap: wrap; gap: 7px; }
.pw-chip { font-size: 12px; background: var(--surface-alt); border: 1px solid var(--border); border-radius: 6px; padding: 2px 8px; color: var(--muted); }

.kpi-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(215px, 1fr));
  gap: 13px;
  margin-bottom: 18px;
}
.kpi-card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 15px 17px;
  font-variant-numeric: tabular-nums;
}
.kpi-label { font-size: 12px; color: var(--muted); font-weight: 600; margin-bottom: 7px; }
.kpi-pair { display: flex; align-items: baseline; justify-content: space-between; gap: 8px; flex-wrap: wrap; }
.kpi-primary { font-size: 22px; font-weight: 800; color: var(--primary); }
.kpi-base, .kpi-sub-val { font-size: 13px; color: var(--base); font-weight: 600; }
.kpi-delta { margin-top: 6px; font-size: 12px; font-weight: 600; }
.kpi-delta.pos { color: var(--pos); }
.kpi-delta.neg { color: var(--neg); }
.kpi-delta.neutral { color: var(--muted); }
.kpi-multi-list { display: flex; flex-direction: column; gap: 5px; }
.kpi-multi-row { display: flex; align-items: center; gap: 6px; font-size: 12.5px; }
.kpi-multi-name { color: var(--muted); margin-right: auto; }

.arm-dot { display: inline-block; width: 9px; height: 9px; border-radius: 999px; flex-shrink: 0; }

.overview-stack { display: flex; flex-direction: column; gap: 16px; margin-bottom: 18px; }
.ctx-card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 16px 18px;
}
.ctx-card h3 { margin: 0 0 11px; font-size: 15px; font-weight: 700; }
.table-scroll { overflow-x: auto; }
.mini-tbl { width: 100%; border-collapse: collapse; font-size: 13px; font-variant-numeric: tabular-nums; }
.mini-tbl th, .mini-tbl td { padding: 7px 9px; border-bottom: 1px solid var(--border); text-align: right; white-space: nowrap; }
.mini-tbl th:first-child, .mini-tbl td:first-child,
.matrix-tbl th:nth-child(2), .matrix-tbl td:nth-child(2),
.matrix-tbl th:nth-child(3), .matrix-tbl td:nth-child(3) { text-align: left; }
.mini-tbl th { color: var(--muted); font-weight: 600; font-size: 12px; background: var(--surface-alt); }
.matrix-tbl td:first-child { display: flex; align-items: center; gap: 7px; }
.matrix-tbl tr.overall-row { background: #f0fdfa; }
.matrix-tbl tr.track-row { background: #f8fafc; }
.matrix-tbl td.sub-arm { padding-left: 24px; color: var(--muted); }
.pos { color: var(--pos); font-weight: 700; }
.neg { color: var(--neg); font-weight: 700; }
.bar-cell { min-width: 120px; }
.mini-bar { height: 8px; border-radius: 999px; background: #e2e8f0; overflow: hidden; }
.mini-bar-fill { height: 100%; background: var(--primary); border-radius: 999px; }

.charts-grid { display: grid; grid-template-columns: 1fr 1.15fr; gap: 16px; margin-bottom: 18px; }
@media (max-width: 1100px) { .charts-grid { grid-template-columns: 1fr; } }
.chart-card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 14px 16px;
  overflow: hidden;
}
.chart-scroll { overflow-x: auto; }
.chart-svg { width: 100%; height: auto; display: block; }
.chart-svg-scroll { width: auto; min-width: 100%; height: auto; }
.chart-title { font-size: 14px; font-weight: 700; fill: var(--text); }
.chart-sub { font-size: 11px; fill: var(--muted); }
.grid-line { stroke: #e2e8f0; stroke-dasharray: 3,3; }
.axis-base { stroke: #94a3b8; stroke-width: 1.2; }
.axis-lbl { font-size: 10px; fill: var(--muted); }
.legend-txt { font-size: 11px; fill: var(--text); font-weight: 600; }
.bar-val { font-size: 9.5px; fill: var(--text); font-weight: 700; }
.axis-x { font-size: 10px; fill: var(--text); font-weight: 600; }
.axis-x-sub { font-size: 8.5px; fill: var(--muted); }
.svg-bar-link { cursor: pointer; }
.svg-bar-link:hover rect { opacity: 0.82; }

.toc-card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 12px 16px;
  margin-bottom: 14px;
}
.toc-card summary { cursor: pointer; font-weight: 700; font-size: 14px; color: var(--text); user-select: none; }
.toc-body { margin-top: 12px; display: flex; flex-direction: column; gap: 12px; }
.toc-group-head { display: flex; align-items: center; gap: 8px; margin-bottom: 7px; }
.toc-group-cnt { font-size: 12px; color: var(--muted); font-weight: 600; }
.toc-grid { display: flex; flex-wrap: wrap; gap: 7px; }
.toc-pill {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  text-decoration: none;
  color: var(--text);
  background: var(--surface-alt);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 4px 9px;
  font-size: 12px;
  transition: border-color 0.15s, background 0.15s;
}
.toc-pill:hover { border-color: var(--primary); background: var(--primary-soft); }
.toc-pill.toc-dim { opacity: 0.36; }
.toc-dot { width: 7px; height: 7px; border-radius: 999px; }
.dot-pass { background: #10b981; }
.dot-mixed { background: #f59e0b; }
.dot-fail { background: #ef4444; }
.dot-pending { background: #94a3b8; }
.toc-tier { font-weight: 700; font-size: 11px; color: var(--muted); }
.toc-title { max-width: 170px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.toc-score { font-weight: 700; color: var(--primary); font-variant-numeric: tabular-nums; }
.toc-gsb { font-size: 10px; font-weight: 800; padding: 0 5px; border-radius: 4px; }
.gsb-g { background: var(--pos-bg); color: var(--pos); }
.gsb-s { background: var(--warn-bg); color: var(--warn); }
.gsb-b { background: var(--neg-bg); color: var(--neg); }

.filter-bar {
  position: sticky;
  top: 0;
  z-index: 25;
  background: rgba(244, 246, 249, 0.96);
  backdrop-filter: blur(8px);
  padding: 8px 0;
  margin-bottom: 16px;
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 7px;
  border-bottom: 1px solid var(--border);
}
.filter-groups { display: flex; flex-wrap: wrap; align-items: center; gap: 7px; }
.filter-btns { display: flex; flex-wrap: wrap; gap: 6px; padding-right: 10px; border-right: 1px solid var(--border); }
.filter-btns:last-child { border-right: none; padding-right: 0; }
.fbtn {
  border: 1px solid var(--border);
  background: var(--surface);
  color: var(--text);
  border-radius: 999px;
  padding: 5px 12px;
  font-size: 12.5px;
  font-weight: 600;
  cursor: pointer;
}
.fbtn:hover { border-color: var(--primary); }
.fbtn.active { background: var(--primary); color: #fff; border-color: var(--primary); }
.filter-right { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
.search-input {
  border: 1px solid var(--border);
  background: var(--surface);
  border-radius: 999px;
  padding: 6px 13px;
  font-size: 12.5px;
  min-width: 220px;
  color: var(--text);
}
.search-input:focus { outline: 2px solid rgba(15, 118, 110, 0.25); border-color: var(--primary); }
.btn-reset {
  border: 1px solid var(--border);
  background: var(--surface);
  color: var(--muted);
  border-radius: 999px;
  padding: 5px 11px;
  font-size: 12px;
  font-weight: 600;
  cursor: pointer;
}
.btn-reset:hover { color: var(--text); border-color: #94a3b8; }
.filter-count { font-size: 12.5px; color: var(--muted); font-weight: 600; font-variant-numeric: tabular-nums; }

.track-pill { font-size: 11px; font-weight: 700; padding: 2px 8px; border-radius: 6px; display: inline-block; }
.track-threejs { background: #e0f2fe; color: #0369a1; }
.track-blender { background: #ffedd5; color: #c2410c; }
.tier-mini { font-size: 11px; font-weight: 800; padding: 2px 7px; border-radius: 6px; display: inline-block; }
.tier-l1 { background: #e0f2fe; color: #0369a1; }
.tier-l2 { background: #ccfbf1; color: #0f766e; }
.tier-l3 { background: #ede9fe; color: #6d28d9; }
.tier-l4 { background: #fef3c7; color: #b45309; }

.case-card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 14px;
  padding: 18px 20px;
  margin-bottom: 18px;
  box-shadow: 0 2px 6px rgba(15, 23, 42, 0.03);
  scroll-margin-top: 148px;
}
.case-card.hidden { display: none; }
.case-head { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px; margin-bottom: 10px; }
.case-id-group { display: flex; align-items: center; flex-wrap: wrap; gap: 8px; }
.case-title { font-size: 17px; font-weight: 800; color: var(--text); }
.case-id-code { font-family: ui-monospace, Menlo, Consolas, monospace; font-size: 12px; background: var(--surface-alt); border: 1px solid var(--border); padding: 1px 6px; border-radius: 5px; color: var(--muted); }
.delta-pill { font-size: 12px; font-weight: 700; padding: 2px 9px; border-radius: 999px; background: #f1f5f9; color: var(--muted); }
.delta-pill.pos { background: var(--pos-bg); color: var(--pos); }
.delta-pill.neg { background: var(--neg-bg); color: var(--neg); }
.gsb-pill { font-size: 12px; font-weight: 700; padding: 2px 9px; border-radius: 999px; }
.gsb-pill-g { background: var(--pos-bg); color: var(--pos); }
.gsb-pill-s { background: var(--warn-bg); color: var(--warn); }
.gsb-pill-b { background: var(--neg-bg); color: var(--neg); }
.case-score-summary { font-size: 13px; color: var(--muted); font-variant-numeric: tabular-nums; }
.pw-case-reason {
  margin-bottom: 10px;
  padding: 8px 12px;
  background: #fffbeb;
  border: 1px solid #fde68a;
  border-radius: 8px;
  font-size: 12.5px;
  color: #78350f;
}

.prompt-details {
  margin-bottom: 14px;
  background: var(--surface-alt);
  border: 1px solid var(--border);
  border-left: 3px solid #94a3b8;
  border-radius: 8px;
  padding: 8px 12px;
}
.prompt-details summary {
  cursor: pointer;
  display: flex;
  align-items: center;
  gap: 8px;
  list-style: none;
  font-size: 13px;
  color: var(--body);
}
.prompt-details summary::-webkit-details-marker { display: none; }
.prompt-preview-lbl { font-size: 11px; font-weight: 800; text-transform: uppercase; background: #e2e8f0; color: #334155; padding: 1px 6px; border-radius: 4px; flex-shrink: 0; }
.prompt-preview-txt { flex: 1; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.prompt-toggle-chip { font-size: 11.5px; font-weight: 600; color: var(--primary); flex-shrink: 0; }
.prompt-body { margin-top: 10px; padding-top: 10px; border-top: 1px solid var(--border); }
.case-prompt-full { margin: 0 0 10px; font-size: 13px; color: var(--body); white-space: pre-wrap; }
.checklist-box { font-size: 12.5px; color: var(--body); }
.checklist-box ul { margin: 6px 0 0; padding-left: 18px; }
.checklist-box li { margin-bottom: 3px; }
.prompt-meta-row { margin-top: 8px; font-size: 12px; color: var(--muted); }

.arm-grid { display: grid; gap: 15px; }
.arm-grid.arms-1 { grid-template-columns: minmax(0, 1fr); }
.arm-grid.arms-2 { grid-template-columns: repeat(2, minmax(0, 1fr)); }
.arm-grid.arms-multi { grid-template-columns: repeat(auto-fit, minmax(360px, 1fr)); }
@media (max-width: 960px) { .arm-grid.arms-2 { grid-template-columns: minmax(0, 1fr); } }

.model-panel {
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 14px;
  background: #ffffff;
  display: flex;
  flex-direction: column;
  gap: 10px;
  min-width: 0;
}
.model-panel.panel-highlight {
  border-color: var(--arm-border, #99f6e4);
  background: #fcfffe;
}
.panel-head { display: flex; align-items: center; justify-content: space-between; gap: 8px; }
.panel-title-row { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
.model-name { font-size: 15px; font-weight: 800; }
.badge { font-size: 11px; font-weight: 800; padding: 2px 8px; border-radius: 999px; }
.badge-pass { background: var(--pos-bg); color: var(--pos); }
.badge-timeout { background: var(--warn-bg); color: var(--warn); }
.badge-fail { background: var(--neg-bg); color: var(--neg); }
.badge-pending { background: #e2e8f0; color: var(--muted); }
.vlm-pill { font-size: 13.5px; color: var(--muted); font-variant-numeric: tabular-nums; }
.vlm-pill strong { font-size: 18px; color: var(--text); }

.media-stack { display: flex; flex-direction: column; gap: 8px; }
.media-single-grid { display: grid; grid-template-columns: 1.15fr 0.85fr; gap: 10px; align-items: start; }
@media (max-width: 820px) { .media-single-grid { grid-template-columns: 1fr; } }
.media-main { display: flex; flex-direction: column; gap: 8px; }

.thumb-wrap, .strip-wrap {
  position: relative;
  border: 1px solid var(--border);
  border-radius: 8px;
  overflow: hidden;
  background: #0b1220;
  cursor: zoom-in;
}
.thumb-wrap img { width: 100%; aspect-ratio: 16/9; object-fit: contain; display: block; }
.strip-wrap img { width: 100%; max-height: 155px; object-fit: contain; display: block; background: #0b1220; }
.strip-wrap.strip-views img { max-height: 260px; }
.zoom-hint, .media-label {
  position: absolute;
  right: 8px;
  bottom: 7px;
  background: rgba(15, 23, 42, 0.76);
  color: #f8fafc;
  font-size: 11px;
  padding: 2px 7px;
  border-radius: 5px;
  pointer-events: none;
}
.media-label { right: auto; left: 8px; }
.thumb-empty {
  aspect-ratio: 16/9;
  border: 1px dashed #cbd5e1;
  border-radius: 8px;
  background: var(--surface-alt);
  display: flex;
  align-items: center;
  justify-content: center;
  text-align: center;
  padding: 16px;
  color: var(--muted);
  font-size: 13px;
}
.thumb-empty p { margin: 6px 0 0; font-size: 12px; color: var(--neg); }
.strip-empty {
  padding: 8px 10px;
  border: 1px dashed #cbd5e1;
  border-radius: 6px;
  text-align: center;
  font-size: 12px;
  color: var(--muted);
}

.orbit-row {
  display: flex;
  align-items: center;
  gap: 10px;
  padding: 6px 8px;
  border: 1px solid var(--border);
  border-radius: 8px;
  background: var(--surface-alt);
}
.orbit-thumb {
  width: 96px;
  flex-shrink: 0;
  border-radius: 6px;
  overflow: hidden;
  background: #0b1220;
  border: 1px solid var(--border);
  cursor: zoom-in;
}
.orbit-thumb img { width: 100%; aspect-ratio: 16/9; object-fit: cover; display: block; }
.orbit-meta { display: flex; flex-direction: column; font-size: 12px; color: var(--muted); }
.orbit-meta strong { color: var(--text); font-size: 12.5px; }

.sub-row { display: flex; flex-wrap: wrap; gap: 6px; }
.sub-pill {
  font-size: 11.5px;
  background: var(--surface-alt);
  border: 1px solid var(--border);
  border-radius: 6px;
  padding: 2px 7px;
  color: var(--muted);
  font-variant-numeric: tabular-nums;
}
.sub-pill b { color: var(--text); }
.sub-pill.sub-high { background: #ecfdf5; border-color: #a7f3d0; }
.sub-pill.sub-high b { color: var(--pos); }
.sub-pill.sub-low { background: #fff1f2; border-color: #fecdd3; }
.sub-pill.sub-low b { color: var(--neg); }

.metrics-grid {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 7px;
  background: var(--surface-alt);
  border: 1px solid #eef2f6;
  border-radius: 8px;
  padding: 8px 10px;
  font-size: 12px;
  font-variant-numeric: tabular-nums;
}
.metrics-grid div { display: flex; flex-direction: column; }
.metrics-grid span { color: var(--muted); font-size: 11px; }
.metrics-grid b { font-size: 12.5px; color: var(--text); }
.metric-good b { color: var(--pos); }
.metric-warn b { color: var(--neg); }

.chips-row { display: flex; flex-wrap: wrap; gap: 5px; }
.defect-chip { font-size: 11px; background: #fff1f2; color: #9f1239; border: 1px solid #fecdd3; border-radius: 5px; padding: 1px 6px; }
.ok-chip { font-size: 11px; background: var(--pos-bg); color: var(--pos); border-radius: 5px; padding: 1px 7px; font-weight: 600; }
.verdict-note { margin: 0; font-size: 12.5px; color: var(--body); }

.diag-details { font-size: 12px; color: var(--muted); }
.diag-details summary { cursor: pointer; font-weight: 600; user-select: none; }
.diag-list { margin: 6px 0 0; padding-left: 16px; display: flex; flex-direction: column; gap: 3px; }
.diag-list code { font-family: ui-monospace, Menlo, Consolas, monospace; font-size: 11.5px; word-break: break-word; }
.diag-err { color: var(--neg); }

.panel-foot { margin-top: auto; padding-top: 6px; display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }
.btn-scene {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  font-size: 12px;
  font-weight: 700;
  text-decoration: none;
  color: var(--primary);
  background: var(--primary-soft);
  border: 1px solid #99f6e4;
  border-radius: 7px;
  padding: 5px 11px;
  cursor: pointer;
}
.btn-scene:hover { background: #ccfbf1; }
.btn-scene.disabled { color: var(--muted); background: var(--surface-alt); border-color: var(--border); cursor: default; }
.btn-scene-link {
  font-size: 12px;
  font-weight: 600;
  color: var(--muted);
  text-decoration: none;
  padding: 4px 8px;
  border-radius: 6px;
  border: 1px solid var(--border);
  background: var(--surface);
}
.btn-scene-link:hover { color: var(--primary); border-color: #99f6e4; }

.empty-state {
  display: none;
  text-align: center;
  padding: 42px 20px;
  background: var(--surface);
  border: 1px dashed #cbd5e1;
  border-radius: 12px;
  color: var(--muted);
  font-size: 14px;
}
.empty-state.show { display: block; }

.modal {
  display: none;
  position: fixed;
  inset: 0;
  z-index: 100;
  background: rgba(2, 6, 23, 0.86);
  align-items: center;
  justify-content: center;
  padding: 22px;
}
.modal.open { display: flex; }
.modal-inner { max-width: 94vw; max-height: 92vh; text-align: center; position: relative; }
.modal-inner img { max-width: 90vw; max-height: 82vh; border-radius: 10px; background: #000; display: block; margin: 0 auto; }
.modal-cap { color: #e2e8f0; margin-top: 10px; font-size: 13px; }
.modal-close, .modal-nav {
  position: fixed;
  background: rgba(255,255,255,0.16);
  color: #fff;
  border: none;
  border-radius: 999px;
  cursor: pointer;
  display: flex;
  align-items: center;
  justify-content: center;
}
.modal-close { top: 16px; right: 20px; width: 38px; height: 38px; font-size: 22px; }
.modal-nav { top: 50%; transform: translateY(-50%); width: 42px; height: 42px; font-size: 24px; }
.modal-prev { left: 18px; }
.modal-next { right: 18px; }
.modal-close:hover, .modal-nav:hover { background: rgba(255,255,255,0.28); }

.scene-modal-card {
  width: min(94vw, 1180px);
  height: min(86vh, 760px);
  background: #0f172a;
  border: 1px solid #334155;
  border-radius: 12px;
  overflow: hidden;
  display: flex;
  flex-direction: column;
  box-shadow: 0 20px 50px rgba(0, 0, 0, 0.55);
}
.scene-modal-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  padding: 10px 14px;
  background: #1e293b;
  color: #f8fafc;
  font-size: 13.5px;
  font-weight: 700;
}
.scene-modal-actions { display: flex; align-items: center; gap: 8px; }
.scene-act-btn {
  background: rgba(255,255,255,0.12);
  color: #f8fafc;
  border: 1px solid rgba(255,255,255,0.2);
  border-radius: 6px;
  padding: 4px 10px;
  font-size: 12px;
  font-weight: 600;
  cursor: pointer;
  text-decoration: none;
}
.scene-act-btn:hover { background: rgba(255,255,255,0.22); }
#sceneFrame { flex: 1; width: 100%; border: 0; background: #020617; }
code { font-family: ui-monospace, Menlo, Consolas, monospace; font-size: 12px; }

/* Active Artifact Judge v2 styles */
.badge-active { background: #ccfbf1; color: #0f766e; border: 1px solid #99f6e4; }
.badge-static { background: #f1f5f9; color: #64748b; border: 1px solid #e2e8f0; }
.vlm-pill-wrap { display: flex; flex-direction: column; align-items: flex-end; gap: 1px; flex-shrink: 0; }
.vlm-static-cmp { font-size: 11px; color: var(--muted); font-variant-numeric: tabular-nums; white-space: nowrap; }
.vlm-static-cmp .pos { color: var(--pos); }
.vlm-static-cmp .neg { color: var(--neg); }

.jshots-details {
  border: 1px solid #cbd5e1;
  border-radius: 8px;
  background: #f8fafc;
  padding: 7px 10px;
  min-width: 0;
  max-width: 100%;
}
.jshots-details summary {
  cursor: pointer;
  font-size: 12px;
  font-weight: 700;
  color: var(--primary);
  user-select: none;
}
.jshots-strip {
  display: flex;
  gap: 8px;
  overflow-x: auto;
  padding: 8px 0 3px;
  scrollbar-width: thin;
}
.jshot-item {
  flex: 0 0 124px;
  border: 1px solid var(--border);
  border-radius: 6px;
  overflow: hidden;
  background: #0b1220;
  cursor: zoom-in;
  display: flex;
  flex-direction: column;
  transition: border-color 0.15s;
}
.jshot-item:hover { border-color: var(--primary); }
.jshot-item img { width: 100%; height: 74px; object-fit: cover; display: block; }
.jshot-lbl {
  font-family: ui-monospace, Menlo, Consolas, monospace;
  font-size: 10px;
  color: #e2e8f0;
  background: #0f172a;
  padding: 3px 5px;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}

.issues-box {
  border: 1px solid #e2e8f0;
  border-radius: 9px;
  background: #fcfdff;
  padding: 10px 11px;
  display: flex;
  flex-direction: column;
  gap: 8px;
}
.issues-title { font-size: 12.5px; font-weight: 800; color: var(--text); }
.issues-list { display: flex; flex-direction: column; gap: 8px; }
.issue-item {
  border: 1px solid var(--border);
  border-radius: 8px;
  background: #ffffff;
  padding: 8px 10px;
  display: flex;
  flex-direction: column;
  gap: 5px;
}
.issue-head { display: flex; align-items: center; flex-wrap: wrap; gap: 6px; }
.sev-badge { font-size: 10px; font-weight: 800; padding: 1px 6px; border-radius: 4px; letter-spacing: 0.03em; }
.sev-critical { background: #fee2e2; color: #991b1b; }
.sev-major { background: #ffe4e6; color: #be123c; }
.sev-minor { background: #fef3c7; color: #b45309; }
.sev-info { background: #e2e8f0; color: #475569; }
.issue-cat {
  font-family: ui-monospace, Menlo, Consolas, monospace;
  font-size: 11px;
  color: var(--muted);
  background: var(--surface-alt);
  border: 1px solid var(--border);
  padding: 1px 6px;
  border-radius: 4px;
}
.issue-shot-btn {
  margin-left: auto;
  font-family: ui-monospace, Menlo, Consolas, monospace;
  font-size: 10.5px;
  font-weight: 600;
  color: var(--primary);
  background: var(--primary-soft);
  border: 1px solid #99f6e4;
  border-radius: 5px;
  padding: 1px 7px;
  cursor: pointer;
}
.issue-shot-btn:hover { background: #ccfbf1; }
.issue-shot-lbl {
  margin-left: auto;
  font-family: ui-monospace, Menlo, Consolas, monospace;
  font-size: 10.5px;
  color: var(--muted);
}
.issue-summary { font-size: 12.5px; font-weight: 700; color: var(--text); line-height: 1.45; }
.issue-evidence { font-size: 12px; color: var(--body); line-height: 1.48; }
.rc-details { margin-top: 2px; font-size: 11.5px; color: var(--muted); }
.rc-details summary { cursor: pointer; font-weight: 700; color: #0f766e; user-select: none; }
.rc-body {
  margin-top: 5px;
  padding: 7px 9px;
  border-radius: 6px;
  background: #f8fafc;
  border-left: 2.5px solid #0f766e;
  display: flex;
  flex-direction: column;
  gap: 5px;
  color: var(--body);
  line-height: 1.5;
}
.rc-fix { color: #065f46; }
"""


JS_SCRIPT = """
(() => {
  const cards = Array.from(document.querySelectorAll('.case-card'));
  const tocPills = Array.from(document.querySelectorAll('.toc-pill'));
  const countEl = document.getElementById('filterCount');
  const emptyEl = document.getElementById('emptyState');
  const searchEl = document.getElementById('caseSearch');
  const resetBtn = document.getElementById('resetFilters');

  const state = { track: 'all', tier: 'all', status: 'all', q: '' };

  function matchStatus(card, st) {
    if (st === 'all') return true;
    const cs = card.dataset.status || '';
    const win = card.dataset.winner || '';
    const gsb = card.dataset.gsb || '';
    if (st === 'pass') return cs === 'pass' || cs === 'mixed';
    if (st === 'fail') return cs === 'fail' || cs === 'mixed';
    if (st === 'arm1win') return win === 'arm1';
    if (st === 'arm0win') return win === 'arm0';
    if (st === 'gsb_g') return gsb === 'g';
    if (st === 'gsb_s') return gsb === 's';
    if (st === 'gsb_b') return gsb === 'b';
    return true;
  }

  function applyFilters() {
    let shown = 0;
    const visibleIds = new Set();
    const q = state.q.trim().toLowerCase();
    cards.forEach((card) => {
      const okTrack = state.track === 'all' || card.dataset.track === state.track;
      const okTier = state.tier === 'all' || card.dataset.tier === state.tier;
      const okStatus = matchStatus(card, state.status);
      const okQuery = !q || (card.dataset.search || '').includes(q);
      const show = okTrack && okTier && okStatus && okQuery;
      card.classList.toggle('hidden', !show);
      if (show) {
        shown += 1;
        visibleIds.add(card.dataset.caseId);
      }
    });
    tocPills.forEach((pill) => {
      pill.classList.toggle('toc-dim', !visibleIds.has(pill.dataset.tocId));
    });
    if (countEl) countEl.textContent = `当前显示 ${shown} / ${cards.length} 题`;
    if (emptyEl) emptyEl.classList.toggle('show', shown === 0);
  }

  function bindFilterGroup(attrName, stateKey) {
    const btns = Array.from(document.querySelectorAll(`[data-filter-${attrName}]`));
    btns.forEach((btn) => {
      btn.addEventListener('click', () => {
        btns.forEach((b) => b.classList.remove('active'));
        btn.classList.add('active');
        state[stateKey] = btn.getAttribute(`data-filter-${attrName}`) || 'all';
        applyFilters();
      });
    });
  }
  bindFilterGroup('track', 'track');
  bindFilterGroup('tier', 'tier');
  bindFilterGroup('status', 'status');

  if (searchEl) {
    searchEl.addEventListener('input', () => {
      state.q = searchEl.value || '';
      applyFilters();
    });
  }
  if (resetBtn) {
    resetBtn.addEventListener('click', () => {
      state.track = 'all';
      state.tier = 'all';
      state.status = 'all';
      state.q = '';
      if (searchEl) searchEl.value = '';
      ['track', 'tier', 'status'].forEach((k) => {
        document.querySelectorAll(`[data-filter-${k}]`).forEach((b) => {
          b.classList.toggle('active', b.getAttribute(`data-filter-${k}`) === 'all');
        });
      });
      applyFilters();
    });
  }

  // Lightbox with Prev/Next navigation
  const imgModal = document.getElementById('imgModal');
  const modalImg = document.getElementById('modalImg');
  const modalCap = document.getElementById('modalCap');
  const zoomEls = Array.from(document.querySelectorAll('[data-zoom]'));
  let zoomIndex = -1;

  function visibleZoomEls() {
    return zoomEls.filter((el) => {
      if (el.dataset.zoomAlias === '1') return false;
      const card = el.closest('.case-card');
      return !card || !card.classList.contains('hidden');
    });
  }

  function openLightbox(el) {
    const list = visibleZoomEls();
    const targetSrc = el.dataset.zoom || '';
    zoomIndex = list.indexOf(el);
    if (zoomIndex < 0) {
      zoomIndex = list.findIndex((item) => (item.dataset.zoom || '') === targetSrc);
    }
    modalImg.src = targetSrc;
    modalCap.textContent = el.dataset.caption || '';
    imgModal.classList.add('open');
    imgModal.setAttribute('aria-hidden', 'false');
  }

  function stepLightbox(delta) {
    if (!imgModal.classList.contains('open')) return;
    const list = visibleZoomEls();
    if (!list.length) return;
    zoomIndex = (zoomIndex + delta + list.length) % list.length;
    const el = list[zoomIndex];
    modalImg.src = el.dataset.zoom || '';
    modalCap.textContent = el.dataset.caption || '';
  }

  function closeLightbox() {
    imgModal.classList.remove('open');
    imgModal.setAttribute('aria-hidden', 'true');
    modalImg.src = 'data:image/gif;base64,R0lGODlhAQABAIAAAAAAAP///ywAAAAAAQABAAACAUwAOw==';
  }

  zoomEls.forEach((el) => el.addEventListener('click', () => openLightbox(el)));
  const lbClose = document.getElementById('modalClose');
  const lbPrev = document.getElementById('modalPrev');
  const lbNext = document.getElementById('modalNext');
  if (lbClose) lbClose.addEventListener('click', closeLightbox);
  if (lbPrev) lbPrev.addEventListener('click', (e) => { e.stopPropagation(); stepLightbox(-1); });
  if (lbNext) lbNext.addEventListener('click', (e) => { e.stopPropagation(); stepLightbox(1); });
  if (imgModal) {
    imgModal.addEventListener('click', (e) => {
      if (e.target === imgModal) closeLightbox();
    });
  }

  // Interactive Three.js scene modal
  const sceneModal = document.getElementById('sceneModal');
  const sceneFrame = document.getElementById('sceneFrame');
  const sceneTitle = document.getElementById('sceneModalTitle');
  const sceneOpenLink = document.getElementById('sceneOpenTab');
  const sceneReloadBtn = document.getElementById('sceneReload');
  const sceneCloseBtn = document.getElementById('sceneClose');
  let activeSceneUrl = '';

  function openSceneModal(url, title) {
    activeSceneUrl = url;
    if (sceneTitle) sceneTitle.textContent = title || '3D 交互场景预览';
    if (sceneOpenLink) sceneOpenLink.href = url;
    if (sceneFrame) sceneFrame.src = url;
    sceneModal.classList.add('open');
    sceneModal.setAttribute('aria-hidden', 'false');
  }

  function closeSceneModal() {
    sceneModal.classList.remove('open');
    sceneModal.setAttribute('aria-hidden', 'true');
    activeSceneUrl = '';
    if (sceneFrame) sceneFrame.src = 'about:blank';
  }

  document.querySelectorAll('[data-scene-url]').forEach((btn) => {
    btn.addEventListener('click', () => {
      openSceneModal(btn.dataset.sceneUrl || '', btn.dataset.sceneTitle || '');
    });
  });
  if (sceneReloadBtn) {
    sceneReloadBtn.addEventListener('click', () => {
      if (sceneFrame && activeSceneUrl) {
        sceneFrame.src = 'about:blank';
        setTimeout(() => { if (activeSceneUrl) sceneFrame.src = activeSceneUrl; }, 30);
      }
    });
  }
  if (sceneCloseBtn) sceneCloseBtn.addEventListener('click', closeSceneModal);
  if (sceneModal) {
    sceneModal.addEventListener('click', (e) => {
      if (e.target === sceneModal) closeSceneModal();
    });
  }

  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') {
      if (sceneModal && sceneModal.classList.contains('open')) closeSceneModal();
      if (imgModal && imgModal.classList.contains('open')) closeLightbox();
    } else if (e.key === 'ArrowLeft') {
      stepLightbox(-1);
    } else if (e.key === 'ArrowRight') {
      stepLightbox(1);
    }
  });
})();
"""


def publish_bench_dashboard(
    *,
    out_dir: Path | str,
    cases: list[dict[str, Any]],
    arms: list[str],
    records: list[dict[str, Any]],
    pairwise_map: dict[str, dict[str, Any]] | None = None,
    title: str | None = None,
    subtitle: str | None = None,
    bundle_three: bool = False,
) -> Path:
    """
    Generate a self-contained, public-safe interactive HTML showcase in `<out_dir>/report/index.html`
    (plus `<out_dir>/report/report_data.json`, `<out_dir>/report/img/*`, and `<out_dir>/report/scenes/*`).

    Designed so `run_bench_3d_multiturn.py` can delegate directly to this function with zero breakage.
    """
    out_path = Path(out_dir)
    reject_symlink_chain(out_path)
    pairwise_map = pairwise_map or {}
    arms_clean = [sanitize_public_text(a) for a in arms]
    arm_rename = {orig: clean for orig, clean in zip(arms, arms_clean)}

    report_dir = out_path / "report"
    img_dir = report_dir / "img"
    scenes_dir = report_dir / "scenes"
    report_dir.mkdir(parents=True, exist_ok=True)
    img_dir.mkdir(parents=True, exist_ok=True)
    scenes_dir.mkdir(parents=True, exist_ok=True)

    use_local_vendor = _ensure_local_three_vendor(report_dir) if bundle_three else False

    # Normalize arm_label & auto-detect ws/agentic_judge.json if present on disk
    norm_records: list[dict[str, Any]] = []
    for r in records:
        nr = dict(r)
        orig_arm = str(r.get("arm_label") or "")
        nr["arm_label"] = arm_rename.get(orig_arm, sanitize_public_text(orig_arm))
        ws_raw = nr.get("workspace")
        ws_dir = Path(str(ws_raw)) if ws_raw else None
        if not _is_active_judge(nr.get("judge")) and ws_dir and (ws_dir / "agentic_judge.json").is_file():
            try:
                aj_doc = json.loads((ws_dir / "agentic_judge.json").read_text(encoding="utf-8"))
                if isinstance(aj_doc, dict) and aj_doc:
                    if nr.get("judge") and not nr.get("static_judge"):
                        nr["static_judge"] = nr["judge"]
                    nr["judge"] = aj_doc
                    nr.setdefault("active_judge_ws", str(ws_dir))
            except Exception:
                pass
        norm_records.append(nr)

    by_key = {(r["case_id"], r["arm_label"]): r for r in norm_records}

    # Copy render images, Active Judge v2 shots & Three.js scene.html assets into report/
    rel_imgs: dict[tuple[str, str], dict[str, str]] = {}
    rel_scenes: dict[tuple[str, str], dict[str, Any]] = {}
    rel_jshots: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for r in norm_records:
        cid, arm = r["case_id"], r["arm_label"]
        safe_arm = _safe_slug(arm)
        ws_raw = r.get("workspace")
        ws_dir = Path(ws_raw) if ws_raw else None
        rdir = (ws_dir / "renders") if ws_dir else None
        names = ("mid.png", "strip.png", "orbit.png") if r.get("track") == "threejs" else ("hero.png", "views.png")

        mapped: dict[str, str] = {}
        if rdir and rdir.is_dir():
            for fn in names:
                src = rdir / fn
                if src.is_file():
                    dst_name = f"{_safe_slug(cid)}__{safe_arm}__{fn}"
                    _copy_if_changed(src, img_dir / dst_name)
                    mapped[fn] = f"img/{dst_name}"
        rel_imgs[(cid, arm)] = mapped
        rel_jshots[(cid, arm)] = _collect_active_judge_shots(rec=r, cid=cid, safe_arm=safe_arm, img_dir=img_dir)

        if r.get("track") == "threejs" and ws_dir and ws_dir.is_dir():
            scene_src = ws_dir / "scene.html"
            if scene_src.is_file():
                dst_scene_name = f"{_safe_slug(cid)}__{safe_arm}.html"
                dst_scene_path = scenes_dir / dst_scene_name
                raw_scene = scene_src.read_text(encoding="utf-8", errors="replace")
                prepared = prepare_scene_html_for_report(raw_scene, use_local_vendor=use_local_vendor)
                dst_scene_path.write_text(prepared, encoding="utf-8")
                rel_scenes[(cid, arm)] = {
                    "rel_path": f"scenes/{dst_scene_name}",
                    "size_bytes": len(prepared.encode("utf-8")),
                }

    agg = aggregate_dashboard_metrics(norm_records, arms_clean)
    pw_summary = compute_pairwise_summary(pairwise_map, cases)
    now_utc = datetime.now(timezone.utc)
    generated_iso = now_utc.isoformat()
    generated_disp = now_utc.strftime("%Y-%m-%d %H:%M UTC")

    # Resolve Hero Title & Subtitle
    if title:
        hero_title = sanitize_public_text(title)
    elif len(arms_clean) == 1:
        hero_title = f"Bench-3D-Multiturn v1 · {arms_clean[0]} 视觉评测报告"
    elif len(arms_clean) == 2:
        hero_title = f"Bench-3D-Multiturn v1 · {arms_clean[0]} vs {arms_clean[1]} 对比评测报告"
    else:
        hero_title = f"Bench-3D-Multiturn v1 · {len(arms_clean)} 模型横向对比评测报告"

    n_js = sum(1 for c in cases if c.get("track") == "threejs")
    n_bl = sum(1 for c in cases if c.get("track") == "blender")
    if subtitle:
        hero_sub = sanitize_public_text(subtitle)
    else:
        hero_sub = (
            f"Three.js r180 ({n_js} 题) + Blender Cycles ({n_bl} 题) · "
            "L1–L4 四档难度多轮视觉自纠错评测 · Write → Render → Read PNG → Edit"
        )

    # Hero highlight pill tags
    hero_tags = [
        f"评测进度: {len(norm_records)} / {len(cases) * max(1, len(arms_clean))} 样本",
        f"更新时间: {generated_disp}",
    ]
    if len(arms_clean) == 1:
        ov = agg[arms_clean[0]]["overall"]
        hero_tags.append(f"Clean Pass: {ov['clean_pass']}/{ov['n']} ({ov['clean_pass_rate']}%)")
        hero_tags.append(f"VLM 均分: {_fmt_num(ov['mean_vlm'], 2)}")
        hero_tags.append(f"视觉返修率: {ov['visual_refinement_rate']}%")
    elif len(arms_clean) == 2:
        o0, o1 = agg[arms_clean[0]]["overall"], agg[arms_clean[1]]["overall"]
        hero_tags.append(f"通过率: {o0['clean_pass_rate']}% → {o1['clean_pass_rate']}% ({o1['clean_pass_rate'] - o0['clean_pass_rate']:+.1f} pp)")
        if o0["mean_vlm"] is not None and o1["mean_vlm"] is not None:
            hero_tags.append(f"VLM 均分: {o0['mean_vlm']:.2f} → {o1['mean_vlm']:.2f} ({o1['mean_vlm'] - o0['mean_vlm']:+.2f})")
        hero_tags.append(f"视觉返修率: {o0['visual_refinement_rate']}% → {o1['visual_refinement_rate']}%")
        if pw_summary["n"] > 0:
            hero_tags.append(f"双盲 G/S/B: {pw_summary['g']}:{pw_summary['s']}:{pw_summary['b']} ({pw_summary['net_win_pct']:+.1f}%)")
    else:
        hero_tags.append(f"模型臂: {' / '.join(arms_clean)}")

    tot_active = sum(agg[a]["overall"]["active_judge_count"] for a in arms_clean)
    tot_frozen = sum(agg[a]["overall"]["stage2_frozen_count"] for a in arms_clean)
    tot_jshots = sum(len(v) for v in rel_jshots.values())
    if tot_active > 0:
        f_txt = f" · 阶段二根因冻结 {tot_frozen}/{tot_active} ✓" if tot_frozen > 0 else ""
        s_txt = f" · {tot_jshots} 张证据图" if tot_jshots > 0 else ""
        hero_tags.append(f"Active Judge v2: {tot_active}/{len(norm_records)}{f_txt}{s_txt}")

    hero_tags_html = "".join(f"<span class='hero-tag'>{_esc(t)}</span>" for t in hero_tags)

    pw_banner_html = _render_pairwise_banner(arms_clean, pw_summary)
    kpi_html = _render_kpi_cards(arms=arms_clean, agg=agg, pw_summary=pw_summary)
    matrix_html = _render_matrix_table(agg, arms_clean)
    subscore_html = _render_subscore_table(agg, arms_clean, cases)
    tier_chart_svg = _build_tier_svg_chart(agg, arms_clean, cases)
    case_chart_svg = _build_per_case_svg_chart(cases, arms_clean, by_key)
    charts_html = ""
    if tier_chart_svg or case_chart_svg:
        charts_html = (
            "<section class='charts-grid'>"
            f"<div class='chart-card'>{tier_chart_svg}</div>"
            f"<div class='chart-card'><div class='chart-scroll'>{case_chart_svg}</div></div>"
            "</section>"
        )
    toc_html = _render_jump_toc(cases, arms_clean, by_key, pairwise_map)
    filter_bar_html = _render_filter_bar(cases, arms_clean, pairwise_map)

    cards_html = "".join(
        _render_case_card(
            case=c,
            arms=arms_clean,
            by_key=by_key,
            rel_imgs=rel_imgs,
            rel_scenes=rel_scenes,
            rel_jshots=rel_jshots,
            pairwise=pairwise_map.get(c["id"]),
        )
        for c in cases
    )

    page_html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>{_esc(hero_title)}</title>
  <style>{CSS_STYLES}</style>
</head>
<body>
  <div class="wrap">
    <header class="hero">
      <h1>{_esc(hero_title)}</h1>
      <p>{_esc(hero_sub)}</p>
      <div class="hero-meta">{hero_tags_html}</div>
    </header>

    {pw_banner_html}
    {kpi_html}

    <section class="overview-stack">
      {matrix_html}
      {subscore_html}
    </section>

    {charts_html}

    {toc_html}
    {filter_bar_html}

    <section id="caseList">
      {cards_html}
    </section>
    <div class="empty-state" id="emptyState">没有符合当前筛选条件的用例，请点击「重置」恢复查看全部题目。</div>
  </div>

  <div class="modal" id="imgModal" aria-hidden="true">
    <button type="button" class="modal-close" id="modalClose" title="关闭 (Esc)">&times;</button>
    <button type="button" class="modal-nav modal-prev" id="modalPrev" title="上一张 (←)">&#8249;</button>
    <button type="button" class="modal-nav modal-next" id="modalNext" title="下一张 (→)">&#8250;</button>
    <div class="modal-inner">
      <img id="modalImg" src="data:image/gif;base64,R0lGODlhAQABAIAAAAAAAP///ywAAAAAAQABAAACAUwAOw==" alt="Preview" />
      <div class="modal-cap" id="modalCap"></div>
    </div>
  </div>

  <div class="modal" id="sceneModal" aria-hidden="true">
    <div class="scene-modal-card">
      <div class="scene-modal-head">
        <span id="sceneModalTitle">3D 交互场景预览</span>
        <div class="scene-modal-actions">
          <button type="button" class="scene-act-btn" id="sceneReload">重新加载</button>
          <a class="scene-act-btn" id="sceneOpenTab" href="#" target="_blank" rel="noopener">新标签页打开</a>
          <button type="button" class="scene-act-btn" id="sceneClose">关闭 ×</button>
        </div>
      </div>
      <iframe id="sceneFrame" title="Interactive Three.js Scene Preview" src="about:blank"></iframe>
    </div>
  </div>

  <script>{JS_SCRIPT}</script>
</body>
</html>
"""

    # Write sanitized public report_data.json atomically
    public_json = _build_public_report_json(
        title=hero_title,
        subtitle=hero_sub,
        generated_at=generated_iso,
        arms=arms_clean,
        cases=cases,
        records=norm_records,
        agg=agg,
        pairwise_map=pairwise_map,
        pw_summary=pw_summary,
        rel_imgs=rel_imgs,
        rel_scenes=rel_scenes,
        rel_jshots=rel_jshots,
    )
    json_tmp = report_dir / ".report_data.json.tmp"
    json_tmp.write_text(json.dumps(public_json, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(json_tmp, report_dir / "report_data.json")

    # Write index.html atomically
    index_p = report_dir / "index.html"
    html_tmp = report_dir / ".index.html.tmp"
    html_tmp.write_text(page_html, encoding="utf-8")
    os.replace(html_tmp, index_p)
    return index_p


# ---------------------------------------------------------------------------
# Run loaders & multi-run merger for Standalone CLI
# ---------------------------------------------------------------------------

def _load_cases_catalog(cases_json: Path | None) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    if cases_json and cases_json.is_file():
        doc = json.loads(cases_json.read_text(encoding="utf-8"))
        cases = list(doc.get("cases") or [])
        return cases, {c["id"]: c for c in cases}
    return [], {}


def _load_records_from_run_dir(run_dir: Path) -> tuple[list[dict[str, Any]], list[str], dict[str, dict[str, Any]]]:
    """Load `runs/*/summary.json` and optional `summary_all.json` from a benchmark output directory."""
    if not run_dir.is_dir():
        raise FileNotFoundError(f"Run directory does not exist: {run_dir}")

    runs_sub = run_dir / "runs" if (run_dir / "runs").is_dir() else run_dir
    summary_files = sorted(runs_sub.glob("*/summary.json"))

    summary_all_arms: list[str] = []
    pairwise_map: dict[str, dict[str, Any]] = {}
    summary_all_p = run_dir / "summary_all.json"
    if summary_all_p.is_file():
        try:
            sa = json.loads(summary_all_p.read_text(encoding="utf-8"))
            if isinstance(sa.get("arms"), list):
                summary_all_arms = [str(a) for a in sa["arms"] if str(a).strip()]
            if isinstance(sa.get("pairwise"), dict):
                pairwise_map = dict(sa["pairwise"])
        except Exception:
            pass

    records: list[dict[str, Any]] = []
    discovered_arms: list[str] = []
    for sp in summary_files:
        try:
            rec = json.loads(sp.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(rec, dict) or not rec.get("case_id"):
            continue
        ws_parent = sp.parent
        ws_val = rec.get("workspace")
        if not ws_val or not Path(str(ws_val)).is_dir():
            rec["workspace"] = str(ws_parent)
        else:
            ws_parent = Path(str(ws_val))

        # Backfill render.json / judge.json if missing in summary.json
        if not rec.get("render"):
            rj = ws_parent / "renders" / "render.json"
            if rj.is_file():
                try:
                    rec["render"] = json.loads(rj.read_text(encoding="utf-8"))
                except Exception:
                    pass
        if not rec.get("judge"):
            jj = ws_parent / "judge.json"
            if jj.is_file():
                try:
                    rec["judge"] = json.loads(jj.read_text(encoding="utf-8"))
                except Exception:
                    pass

        arm_lbl = str(rec.get("arm_label") or "Arm")
        rec["arm_label"] = arm_lbl
        if arm_lbl not in discovered_arms:
            discovered_arms.append(arm_lbl)
        records.append(rec)

    arms = list(summary_all_arms)
    for a in discovered_arms:
        if a not in arms:
            arms.append(a)
    return records, arms, pairwise_map


def _select_ordered_cases(
    *,
    records: list[dict[str, Any]],
    catalog_list: list[dict[str, Any]],
    catalog_map: dict[str, dict[str, Any]],
    include_all_catalog: bool = False,
    track_filter: str = "both",
    tier_filter: set[str] | None = None,
    case_id_filter: set[str] | None = None,
) -> list[dict[str, Any]]:
    seen_ids = {r["case_id"] for r in records if r.get("case_id")}
    selected: list[dict[str, Any]] = []
    used_ids: set[str] = set()

    source_cases = catalog_list if (include_all_catalog or not seen_ids) else [c for c in catalog_list if c["id"] in seen_ids]
    for c in source_cases:
        selected.append(c)
        used_ids.add(c["id"])

    # Synthesize fallback case definitions for any custom case_ids absent from cases.json
    extra_by_id: dict[str, dict[str, Any]] = {}
    for r in records:
        cid = r.get("case_id")
        if cid and cid not in used_ids and cid not in extra_by_id:
            extra_by_id[cid] = {
                "id": cid,
                "track": r.get("track") or ("threejs" if str(cid).startswith("js_") else "blender"),
                "tier": r.get("tier") or "L1",
                "category": r.get("category") or "custom",
                "title_zh": r.get("title_zh") or cid,
                "prompt": r.get("prompt") or "",
                "checklist": r.get("checklist") or [],
            }
    for cid in sorted(extra_by_id):
        selected.append(extra_by_id[cid])

    # Apply optional CLI filters
    out = []
    for c in selected:
        if track_filter != "both" and c.get("track") != track_filter:
            continue
        if tier_filter and str(c.get("tier") or "").upper() not in tier_filter:
            continue
        if case_id_filter and c["id"] not in case_id_filter:
            continue
        out.append(c)
    return out


def parse_arm_dir_spec(raw: str) -> tuple[str, str | None, Path]:
    """
    Parse `--arm-dir` spec:
      - `LABEL=/path/to/run_dir`
      - `LABEL:SOURCE_ARM=/path/to/run_dir` (explicit source arm selector if dir has multiple arms)
    """
    if "=" not in raw:
        raise ValueError(f"Invalid --arm-dir spec {raw!r}; expected LABEL=/path/to/run_dir")
    lhs, rhs = raw.split("=", 1)
    lhs = lhs.strip()
    rhs = rhs.strip()
    if not lhs or not rhs:
        raise ValueError(f"Invalid --arm-dir spec {raw!r}; label and path must be non-empty")
    if ":" in lhs:
        label, source_arm = lhs.split(":", 1)
        label, source_arm = label.strip(), source_arm.strip()
        if not label or not source_arm:
            raise ValueError(f"Invalid --arm-dir spec {raw!r}")
    else:
        label, source_arm = lhs, None
    return label, source_arm, Path(rhs)


def load_pairwise_json(path: Path | None) -> dict[str, dict[str, Any]]:
    if not path:
        return {}
    doc = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(doc, dict) and isinstance(doc.get("pairwise"), dict):
        return dict(doc["pairwise"])
    if isinstance(doc, dict):
        return {k: v for k, v in doc.items() if isinstance(v, dict)}
    raise ValueError(f"Unsupported pairwise JSON format in {path}")


def merge_arm_dirs(
    arm_dir_specs: list[tuple[str, str | None, Path]],
    *,
    cases_json: Path | None = DEFAULT_CASES_JSON,
    pairwise_json: Path | None = None,
    include_all_catalog: bool = False,
    track_filter: str = "both",
    tier_filter: set[str] | None = None,
    case_id_filter: set[str] | None = None,
) -> tuple[list[dict[str, Any]], list[str], list[dict[str, Any]], dict[str, dict[str, Any]]]:
    catalog_list, catalog_map = _load_cases_catalog(cases_json)
    merged_records: list[dict[str, Any]] = []
    arms: list[str] = []

    for label, source_arm, run_dir in arm_dir_specs:
        if label in arms:
            raise ValueError(f"Duplicate arm label in --arm-dir: {label!r}")
        recs, discovered_arms, _ = _load_records_from_run_dir(run_dir)
        if source_arm is not None:
            chosen = [r for r in recs if r.get("arm_label") == source_arm]
            if not chosen:
                raise ValueError(f"Source arm {source_arm!r} not found in {run_dir} (available: {discovered_arms})")
        elif len(discovered_arms) <= 1:
            chosen = recs
        elif label in discovered_arms:
            chosen = [r for r in recs if r.get("arm_label") == label]
        else:
            raise ValueError(
                f"Run dir {run_dir} contains multiple arms {discovered_arms} and none matches {label!r}; "
                f"use '{label}:<SOURCE_ARM>={run_dir}' to disambiguate."
            )

        arms.append(label)
        for r in chosen:
            nr = dict(r)
            nr["arm_label"] = label
            merged_records.append(nr)

    selected_cases = _select_ordered_cases(
        records=merged_records,
        catalog_list=catalog_list,
        catalog_map=catalog_map,
        include_all_catalog=include_all_catalog,
        track_filter=track_filter,
        tier_filter=tier_filter,
        case_id_filter=case_id_filter,
    )
    selected_ids = {c["id"] for c in selected_cases}
    filtered_records = [r for r in merged_records if r.get("case_id") in selected_ids]
    pairwise_map = {cid: v for cid, v in load_pairwise_json(pairwise_json).items() if cid in selected_ids}
    return selected_cases, arms, filtered_records, pairwise_map


def parse_active_judge_dir_spec(raw: str) -> tuple[str, Path]:
    """Parse `--active-judge-dir` spec: `LABEL=/path/to/agentic_out_dir`."""
    if "=" not in raw:
        raise ValueError(f"Invalid --active-judge-dir spec {raw!r}; expected LABEL=/path/to/agentic_out_dir")
    label, rhs = raw.split("=", 1)
    label, rhs = label.strip(), rhs.strip()
    if not label or not rhs:
        raise ValueError(f"Invalid --active-judge-dir spec {raw!r}; label and path must be non-empty")
    return label, Path(rhs)


def overlay_active_judge_dirs(
    records: list[dict[str, Any]],
    active_specs: list[tuple[str, Path]],
) -> int:
    """
    Overlay standalone `agentic_3d_judge.py --out-dir` results onto loaded benchmark records.
    Preserves prior static judge verdict in `rec["static_judge"]` so Static -> Active v2 deltas display cleanly.
    """
    overlaid = 0
    for label, aj_root in active_specs:
        if not aj_root.is_dir():
            raise FileNotFoundError(f"Active judge directory does not exist: {aj_root}")
        runs_sub = aj_root / "runs" if (aj_root / "runs").is_dir() else aj_root
        aj_files = sorted(runs_sub.glob("*/agentic_judge.json"))
        by_case: dict[str, tuple[dict[str, Any], Path]] = {}
        for aj_p in aj_files:
            try:
                doc = json.loads(aj_p.read_text(encoding="utf-8"))
            except Exception:
                continue
            if not isinstance(doc, dict):
                continue
            cid = str(doc.get("case_id") or "")
            if not cid:
                cid = aj_p.parent.name.split("__", 1)[0]
            if not cid:
                continue
            doc_arm = str(doc.get("arm_label") or "")
            # Prefer exact arm_label match if multiple arms coexist in the same active dir
            if cid not in by_case or doc_arm == label:
                by_case[cid] = (doc, aj_p.parent)

        for r in records:
            if r.get("arm_label") != label:
                continue
            hit = by_case.get(str(r.get("case_id") or ""))
            if not hit:
                continue
            aj_doc, aj_ws = hit
            if r.get("judge") and not _is_active_judge(r.get("judge")) and not r.get("static_judge"):
                r["static_judge"] = r["judge"]
            r["judge"] = aj_doc
            r["active_judge_ws"] = str(aj_ws)
            overlaid += 1
    return overlaid


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Build or merge publication-grade HTML showcase reports for agentic-3d-bench."
    )
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--run-dir",
        type=Path,
        help="Regenerate <out_dir>/report/index.html from an existing benchmark run directory.",
    )
    mode.add_argument(
        "--arm-dir",
        action="append",
        help="Repeatable LABEL=/path/to/run_out_dir (or LABEL:SOURCE_ARM=/path) to merge independent runs.",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output root directory (writes <out_dir>/report/index.html). Required for --arm-dir; defaults to --run-dir.",
    )
    ap.add_argument("--cases-json", type=Path, default=DEFAULT_CASES_JSON, help="Path to cases.json catalog.")
    ap.add_argument("--pairwise-json", type=Path, default=None, help="Optional pairwise G/S/B JSON to attach.")
    ap.add_argument(
        "--active-judge-dir",
        action="append",
        default=[],
        help="Repeatable LABEL=/path/to/agentic_out_dir to overlay standalone Active Artifact Judge v2 verdicts & shots.",
    )
    ap.add_argument("--title", default=None, help="Custom hero report title.")
    ap.add_argument("--subtitle", default=None, help="Custom hero report subtitle.")
    ap.add_argument("--track", choices=["threejs", "blender", "both"], default="both")
    ap.add_argument("--tiers", default="", help="Optional comma-separated tier filter (e.g. L1,L2).")
    ap.add_argument("--cases", default="", help="Optional comma-separated case IDs filter.")
    ap.add_argument("--all-cases", action="store_true", help="Include all cases from cases.json even if pending.")
    ap.add_argument(
        "--bundle-three",
        action="store_true",
        help="Copy local Three.js r180 ES modules into report/vendor/three/ for 100%% offline 3D scene playback.",
    )
    args = ap.parse_args(argv)

    tier_filter = {t.strip().upper() for t in args.tiers.split(",") if t.strip()} if args.tiers else None
    case_id_filter = {c.strip() for c in args.cases.split(",") if c.strip()} if args.cases else None

    if args.run_dir:
        out_dir = args.out_dir or args.run_dir
        catalog_list, catalog_map = _load_cases_catalog(args.cases_json)
        records, arms, pairwise_map = _load_records_from_run_dir(args.run_dir)
        if args.pairwise_json:
            pairwise_map = load_pairwise_json(args.pairwise_json)
        if not arms:
            raise SystemExit(f"No runs/*/summary.json found under {args.run_dir}")
        cases = _select_ordered_cases(
            records=records,
            catalog_list=catalog_list,
            catalog_map=catalog_map,
            include_all_catalog=args.all_cases,
            track_filter=args.track,
            tier_filter=tier_filter,
            case_id_filter=case_id_filter,
        )
        sel_ids = {c["id"] for c in cases}
        records = [r for r in records if r.get("case_id") in sel_ids]
        pairwise_map = {k: v for k, v in pairwise_map.items() if k in sel_ids}
    else:
        if not args.out_dir:
            ap.error("--out-dir is required when using --arm-dir")
        out_dir = args.out_dir
        specs = [parse_arm_dir_spec(s) for s in (args.arm_dir or [])]
        cases, arms, records, pairwise_map = merge_arm_dirs(
            specs,
            cases_json=args.cases_json,
            pairwise_json=args.pairwise_json,
            include_all_catalog=args.all_cases,
            track_filter=args.track,
            tier_filter=tier_filter,
            case_id_filter=case_id_filter,
        )

    active_overlaid = 0
    if args.active_judge_dir:
        aj_specs = [parse_active_judge_dir_spec(s) for s in args.active_judge_dir]
        active_overlaid = overlay_active_judge_dirs(records, aj_specs)

    index_p = publish_bench_dashboard(
        out_dir=out_dir,
        cases=cases,
        arms=arms,
        records=records,
        pairwise_map=pairwise_map,
        title=args.title,
        subtitle=args.subtitle,
        bundle_three=args.bundle_three,
    )
    print(
        json.dumps(
            {
                "report_html": str(index_p),
                "report_data_json": str(index_p.parent / "report_data.json"),
                "arms": arms,
                "cases": len(cases),
                "records": len(records),
                "pairwise_cases": len(pairwise_map),
                "active_judge_overlaid": active_overlaid,
                "bundle_three": args.bundle_three,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
