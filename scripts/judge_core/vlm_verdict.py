"""VLM multimodal chat client, JSON verdict parsers, shot canonicalization, and telemetry compaction."""
from __future__ import annotations

import base64
import json
import re
import time
import urllib.request
from pathlib import Path
from typing import Any

from judge_core.prompts_and_config import DEFAULT_JUDGE_MAX_TOKENS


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
    fence = re.search(r"```(?:json)?\s*(\{[\s\S]*?\})\s*```", s, re.IGNORECASE)
    candidates = []
    if fence:
        candidates.append(fence.group(1))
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
                "severity": "minor", "category": "geometry",
                "summary": item.strip()[:200], "evidence": "", "shot": "",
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
            "severity": sev, "category": cat,
            "summary": summary or evidence[:120], "evidence": evidence, "shot": shot,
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
    """Resolve LLM step-prefix typos in `issues_found[].shot` against actual saved `judge_shots/*.png`."""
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
    def_a, def_b = raw.get("candidate_a_defects"), raw.get("candidate_b_defects")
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
                    "name": s.get("name"), "action_type": s.get("action_type"),
                    "t_sec": s.get("t_sec"), "canvas_non_empty": s.get("canvas_non_empty"),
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
                "name": s.get("name"), "azimuth_deg": s.get("azimuth_deg"),
                "elevation_deg": s.get("elevation_deg"), "distance_scale": s.get("distance_scale"),
                "target_offset": s.get("target_offset"), "used_scene_camera": s.get("used_scene_camera"),
                "judge_lit": s.get("judge_lit"), "samples": s.get("samples"),
                "mean_lum": s.get("mean_lum"), "center_std": s.get("center_std"),
                "canvas_non_empty": s.get("canvas_non_empty"),
            }
            for s in (report.get("shots") or [])
        ],
    }


def _build_assistant_history_msg(msg: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {"role": "assistant", "content": msg.get("content") or ""}
    if msg.get("tool_calls"):
        out["tool_calls"] = msg["tool_calls"]
    if msg.get("reasoning_content") is not None:
        out["reasoning_content"] = msg["reasoning_content"]
    return out
