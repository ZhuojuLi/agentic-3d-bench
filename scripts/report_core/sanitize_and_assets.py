"""Public-safe sanitization, formatting helpers, Three.js importmap preparation, and Active v2 shot staging."""
from __future__ import annotations

import html as html_lib
import json
import os
import re
import shutil
import sys
from pathlib import Path
from typing import Any

PROJECT = Path(__file__).resolve().parents[2]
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

ARM_PALETTE = [
    {"accent": "#64748b", "soft": "#f8fafc", "border": "#cbd5e1"},
    {"accent": "#0f766e", "soft": "#ecfdf5", "border": "#99f6e4"},
    {"accent": "#4338ca", "soft": "#eef2ff", "border": "#c7d2fe"},
    {"accent": "#c2410c", "soft": "#fff7ed", "border": "#fed7aa"},
    {"accent": "#7e22ce", "soft": "#faf5ff", "border": "#e9d5ff"},
    {"accent": "#0369a1", "soft": "#f0f9ff", "border": "#bae6fd"},
]

SUBSCORE_DIMS = [
    ("subject_visibility", "主体可见度", "主体", None),
    ("geometry_physics", "几何与物理", "几何", None),
    ("aesthetic_lighting", "审美与光照", "审美", None),
    ("prompt_alignment", "指令还原度", "指令", None),
    ("animation_quality", "动画质量 (JS)", "动画", "threejs"),
    ("multiview_consistency", "多视角一致性 (BL)", "多视角", "blender"),
]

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
_RE_SAFE_FILENAME_TAIL = re.compile(
    r"([A-Za-z0-9_.-]+\.(?:html|py|png|jpg|jpeg|webp|glb|json|js|mjs|cjs))$", re.IGNORECASE
)


def _facade() -> Any:
    return sys.modules.get("bench_3d_report_template")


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


def _fmt_num(val: float | None, decimals: int = 1, suffix: str = "") -> str:
    if not _is_num(val):
        return "—"
    assert val is not None
    if decimals == 0:
        return f"{int(round(float(val))):,}{suffix}"
    return f"{float(val):.{decimals}f}{suffix}"


def _fmt_kb(size_bytes: float | None) -> str:
    if not size_bytes or size_bytes <= 0:
        return "0KB"
    kb = max(1, int(round(float(size_bytes) / 1024.0)))
    if kb >= 1024:
        return f"{kb / 1024.0:.1f}MB"
    return f"{kb}KB"


def _fmt_compact_int(val: float | None) -> str:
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
            s_st, d_st = src.stat(), dst.stat()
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
                v, re.IGNORECASE,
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
                rel = f"examples/jsm/{rel.removeprefix('addons/')}"
            prefix = "../vendor/three/" if use_local_vendor else "https://cdn.jsdelivr.net/npm/three@0.180.0/"
            imports[key] = prefix + rel
            changed = True

    if not changed:
        return raw_json
    obj["imports"] = imports
    return "\n" + json.dumps(obj, indent=2) + "\n"


def prepare_scene_html_for_report(raw_html: str, *, use_local_vendor: bool = False) -> str:
    """Make a copied Three.js `scene.html` safe and playable from `report/scenes/<name>.html`."""
    target_mod = THREE_VENDOR_MODULE if use_local_vendor else THREE_CDN_MODULE
    target_addons = THREE_VENDOR_ADDONS if use_local_vendor else THREE_CDN_ADDONS
    base_prefix = "../vendor/three/" if use_local_vendor else "https://cdn.jsdelivr.net/npm/three@0.180.0/"

    out = raw_html
    im_re = re.compile(r"(<script\b[^>]*type\s*=\s*[\"']importmap[\"'][^>]*>)([\s\S]*?)(</script>)", re.IGNORECASE)
    has_importmap = bool(im_re.search(out))
    if has_importmap:
        out = im_re.sub(
            lambda m: f"{m.group(1)}{_rewrite_importmap_json(m.group(2), use_local_vendor=use_local_vendor)}{m.group(3)}",
            out,
        )

    def _rewrite_inline_three(match: re.Match[str]) -> str:
        quote, rel = match.group(1), match.group(2)
        if rel in ("three.module.js", "three.module.min.js", "three.core.js", "three.core.min.js"):
            rel = f"build/{rel}"
        elif rel.startswith("addons/"):
            rel = f"examples/jsm/{rel.removeprefix('addons/')}"
        return f"{quote}{base_prefix}{rel}{quote}"

    out = re.sub(r"([\"'])(?:\.\.?/|/)?(?:__three__|vendor/three)/([^\"']+)\1", _rewrite_inline_three, out)

    if use_local_vendor:
        out = re.sub(
            r"([\"'])https?://(?:cdn\.jsdelivr\.net/npm|unpkg\.com|esm\.sh)/three(?:@[^/\"']+)?/(build/[^\"']+|examples/jsm/[^\"']+)\1",
            lambda m: f"{m.group(1)}../vendor/three/{m.group(2)}{m.group(1)}",
            out, flags=re.IGNORECASE,
        )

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

    return sanitize_public_text(out)


def _ensure_local_three_vendor(report_dir: Path) -> bool:
    """Copy local Three.js r180 ES module files into `report/vendor/three/` if available."""
    pkg_dir = Path(getattr(_facade(), "LOCAL_THREE_PKG", LOCAL_THREE_PKG))
    src_build = pkg_dir / "build"
    src_jsm = pkg_dir / "examples" / "jsm"
    if not (src_build / "three.module.js").is_file() or not src_jsm.is_dir():
        return False
    dst_root = report_dir / "vendor" / "three"
    dst_build, dst_jsm = dst_root / "build", dst_root / "examples" / "jsm"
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
    stripped = re.sub(r"^step\d+_", "", raw_base)
    if stripped and stripped != raw_base:
        cands = [sh for sh in shots_list if re.sub(r"^step\d+_", "", str(sh.get("filename") or "")) == stripped]
        if len(cands) == 1:
            return cands[0]
    return None


def _collect_active_judge_shots(
    *, rec: dict[str, Any], cid: str, safe_arm: str, img_dir: Path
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

    meta_by_name: dict[str, tuple[int | None, str, str]] = {}
    ordered_names: list[str] = []
    for entry in (jd.get("inspection_log") or []):
        if not isinstance(entry, dict):
            continue
        step_num = int(entry["step"]) if _is_num(entry.get("step")) else None
        tool_name = sanitize_public_text(entry.get("tool") or "")
        reason = sanitize_public_text(entry.get("reason") or "")
        for sref in (entry.get("shots") or []):
            fname = Path(str(sref)).name
            if fname and fname not in meta_by_name:
                meta_by_name[fname] = (step_num, tool_name, reason)
                ordered_names.append(fname)

    for p in sorted(shots_dir.glob("*.png")):
        if p.is_file() and not p.is_symlink() and p.name not in meta_by_name:
            ordered_names.append(p.name)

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
        out.append({
            "filename": fname, "orig_rel": f"judge_shots/{fname}",
            "label": sanitize_public_text(label), "img_rel": f"img/{dst_name}",
            "step": step_num, "tool": tool_name, "reason": reason,
        })
    return out
