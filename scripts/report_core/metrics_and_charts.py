"""Dashboard metrics aggregation, SVG grouped bar charts, and public JSON snapshot builder."""
from __future__ import annotations

import re
from typing import Any

from report_core.sanitize_and_assets import (
    SUBSCORE_DIMS,
    TIERS,
    TRACK_META,
    TRACKS,
    _arm_style,
    _esc,
    _is_active_judge,
    _is_num,
    _record_status,
    _resolve_issue_shot,
    _stage2_diag_info,
    sanitize_public_text,
)

_EMPTY_STATS: dict[str, Any] = {
    "n": 0, "clean_pass": 0, "clean_pass_rate": 0.0, "non_empty": 0, "non_empty_rate": 0.0,
    "timed_out": 0, "timeout_rate": 0.0, "fail_count": 0, "visual_refinement_count": 0,
    "visual_refinement_rate": 0.0, "mean_vlm": None, "mean_vlm_passed": None, "mean_vlm_static": None,
    "active_judge_count": 0, "stage2_frozen_count": 0, "total_issues": 0, "major_issues": 0,
    "total_judge_shots": 0, "mean_turns": 0.0, "mean_read_images": 0.0, "mean_edits": 0.0,
    "mean_output_tokens": 0.0, "mean_input_tokens": 0.0, "mean_elapsed_s": 0.0,
    "motion_rate": None, "orbit_rate": None, "subscores_all": {}, "subscores_passed": {},
}


def _subscore_averages(subset: list[dict[str, Any]]) -> dict[str, float | None]:
    res: dict[str, float | None] = {}
    for key, _, _, track_filter in SUBSCORE_DIMS:
        sub = [r for r in subset if track_filter is None or r.get("track") == track_filter]
        vals = [float(r["judge"][key]) for r in sub if _is_num((r.get("judge") or {}).get(key))]
        res[key] = round(sum(vals) / len(vals), 2) if vals else None
    return res


def _compute_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return dict(_EMPTY_STATS, subscores_all={}, subscores_passed={})

    passed_rows = [r for r in rows if _record_status(r) == "pass"]
    pass_n = len(passed_rows)
    non_empty_n = sum(1 for r in rows if (r.get("render") or {}).get("canvas_non_empty"))
    timed_out_n = sum(1 for r in rows if bool(r.get("timed_out")))
    vis_ref_n = sum(1 for r in rows if (r.get("telemetry") or {}).get("did_visual_refinement"))

    scores_all = [float(r["judge"]["overall_score"]) for r in rows if _is_num((r.get("judge") or {}).get("overall_score"))]
    scores_passed = [float(r["judge"]["overall_score"]) for r in passed_rows if _is_num((r.get("judge") or {}).get("overall_score"))]
    scores_static = [float(r["static_judge"]["overall_score"]) for r in rows if _is_num((r.get("static_judge") or {}).get("overall_score"))]
    active_count = sum(1 for r in rows if _is_active_judge(r.get("judge")))
    stage2_frozen_count = sum(1 for r in rows if _stage2_diag_info(r.get("judge"))["frozen_verified"])
    total_issues = sum(len((r.get("judge") or {}).get("issues_found") or []) for r in rows)
    major_issues = sum(
        sum(
            1 for it in ((r.get("judge") or {}).get("issues_found") or [])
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
        if js_rows else None
    )
    orbit_rate = (
        round(sum(1 for r in js_rows if (r.get("render") or {}).get("orbit_changed")) / len(js_rows) * 100, 1)
        if js_rows else None
    )

    return {
        "n": n,
        "clean_pass": pass_n,
        "clean_pass_rate": round(pass_n / n * 100.0, 1),
        "non_empty": non_empty_n,
        "non_empty_rate": round(non_empty_n / n * 100.0, 1),
        "timed_out": timed_out_n,
        "timeout_rate": round(timed_out_n / n * 100.0, 1),
        "fail_count": n - pass_n,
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
        "subscores_all": _subscore_averages(rows),
        "subscores_passed": _subscore_averages(passed_rows),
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
                for tier in TIERS if any(r.get("tier") == tier for r in trows)
            }
            by_track[tr] = {"overall": _compute_stats(trows), "by_tier": by_tier}
        out[arm] = {"overall": _compute_stats(arows), "by_track": by_track}
    return out


def compute_pairwise_summary(
    pairwise_map: dict[str, dict[str, Any]], cases: list[dict[str, Any]]
) -> dict[str, Any]:
    if not pairwise_map:
        return {"n": 0, "g": 0, "s": 0, "b": 0, "net_win_pct": 0.0, "by_track": {}, "by_tier": {}}
    case_by_id = {c["id"]: c for c in cases}

    def _tally(items: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(items)
        g = sum(1 for v in items if str(v.get("verdict") or "").upper() == "G")
        s = sum(1 for v in items if str(v.get("verdict") or "").upper() == "S")
        b = sum(1 for v in items if str(v.get("verdict") or "").upper() == "B")
        return {"n": n, "g": g, "s": s, "b": b, "net_win_pct": round((g - b) / max(1, n) * 100.0, 1)}

    by_track = {
        tr: _tally(sub)
        for tr in TRACKS
        if (sub := [v for cid, v in pairwise_map.items() if (case_by_id.get(cid) or {}).get("track") == tr])
    }
    by_tier = {
        tier: _tally(sub)
        for tier in TIERS
        if (sub := [v for cid, v in pairwise_map.items() if (case_by_id.get(cid) or {}).get("tier") == tier])
    }
    res = _tally(list(pairwise_map.values()))
    res["by_track"] = by_track
    res["by_tier"] = by_tier
    return res


def _build_tier_svg_chart(agg: dict[str, Any], arms: list[str], cases: list[dict[str, Any]]) -> str:
    """Pure SVG grouped bar chart: Track x Tier VLM Mean Score (0-10)."""
    buckets = [
        (tr, tier, f"{TRACK_META[tr]['short']} {tier}", TRACK_META[tr]["label"])
        for tr in TRACKS for tier in TIERS
        if any(c.get("track") == tr and c.get("tier") == tier for c in cases)
    ]
    if not buckets:
        return ""

    w, h = 640, 286
    left, right, top, bottom = 46, 20, 48, 54
    plot_w, plot_h = w - left - right, h - top - bottom
    y0 = top + plot_h

    lines: list[str] = [
        f'<svg viewBox="0 0 {w} {h}" class="chart-svg" role="img" aria-label="Track x Tier VLM 均分对比">',
        '<text x="46" y="20" class="chart-title">分轨道 × 分难度档 VLM 均分（满分 10）</text>',
        '<text x="46" y="36" class="chart-sub">对比 Three.js / Blender 在 L1–L4 四档难度梯度下的综合质量表现</text>',
    ]
    leg_x = float(w - right)
    for idx in range(len(arms) - 1, -1, -1):
        st = _arm_style(idx, len(arms))
        lbl = sanitize_public_text(arms[idx])[:18]
        leg_x -= max(68.0, len(lbl) * 6.8 + 20.0)
        lines.append(f'<rect x="{leg_x:.1f}" y="10" width="10" height="10" rx="2" fill="{st["accent"]}" />')
        lines.append(f'<text x="{leg_x + 14:.1f}" y="19" class="legend-txt">{_esc(lbl)}</text>')

    for tick in (0, 2, 4, 6, 8, 10):
        ty = y0 - (tick / 10.0) * plot_h
        lines.append(f'<line x1="{left}" y1="{ty:.1f}" x2="{w - right}" y2="{ty:.1f}" class="grid-line" />')
        lines.append(f'<text x="{left - 6}" y="{ty + 3.5:.1f}" text-anchor="end" class="axis-lbl">{tick}</text>')
    lines.append(f'<line x1="{left}" y1="{y0:.1f}" x2="{w - right}" y2="{y0:.1f}" class="axis-base" />')

    group_w = plot_w / len(buckets)
    bar_gap, n_arms = 3.0, max(1, len(arms))
    bar_w = min(24.0, max(6.0, (group_w * 0.72 - bar_gap * (n_arms - 1)) / n_arms))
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
    cases: list[dict[str, Any]], arms: list[str], by_key: dict[tuple[str, str], dict[str, Any]]
) -> str:
    """Pure SVG grouped bar chart: Per-case VLM Score (0-10), clickable to jump to case card."""
    if not cases:
        return ""
    n_cases, n_arms = len(cases), max(1, len(arms))
    left, right, top, bottom = 44, 18, 48, 56
    w = max(640, int(round(left + right + n_cases * max(44.0, n_arms * 16.0 + 16.0))))
    h = 286
    plot_w, plot_h = w - left - right, h - top - bottom
    y0 = top + plot_h

    lines: list[str] = [
        f'<svg viewBox="0 0 {w} {h}" width="{w}" height="{h}" class="chart-svg chart-svg-scroll" role="img" aria-label="逐题 VLM 综合评分对比">',
        '<text x="44" y="20" class="chart-title">逐题 VLM 综合评分总览（点击柱状图跳转题目详情）</text>',
        f'<text x="44" y="36" class="chart-sub">共 {n_cases} 题 · 灰色短柱表示待运行或未打分</text>',
    ]
    leg_x = float(w - right)
    for idx in range(len(arms) - 1, -1, -1):
        st = _arm_style(idx, len(arms))
        lbl = sanitize_public_text(arms[idx])[:18]
        leg_x -= max(68.0, len(lbl) * 6.8 + 20.0)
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
        m = re.match(r"^(js|bl)_(l\d)_(\d+)_", cid)
        short_id = f"{m.group(1)}_{m.group(2)}_{m.group(3)}" if m else (cid[:10] if len(cid) > 10 else cid)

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


def _build_public_arm_entry(
    *,
    cid: str,
    arm: str,
    rec: dict[str, Any] | None,
    rel_imgs: dict[tuple[str, str], dict[str, str]],
    rel_scenes: dict[tuple[str, str], dict[str, Any]],
    rel_jshots: dict[tuple[str, str], list[dict[str, Any]]] | None,
) -> dict[str, Any]:
    if not rec:
        return {"status": "pending"}
    telem = rec.get("telemetry") or {}
    rend = rec.get("render") or {}
    jd = rec.get("judge") or {}
    static_jd = rec.get("static_judge") or {}
    shots_list = (rel_jshots or {}).get((cid, arm)) or []
    is_act = _is_active_judge(jd)
    s2_info = _stage2_diag_info(jd) if is_act else None
    public_issues = []
    for it in (jd.get("issues_found") or []):
        if not isinstance(it, dict):
            continue
        sref = sanitize_public_text(it.get("shot") or "")
        res_sh = _resolve_issue_shot(sref, shots_list)
        public_issues.append({
            "severity": sanitize_public_text(it.get("severity") or ""),
            "category": sanitize_public_text(it.get("category") or ""),
            "summary": sanitize_public_text(it.get("summary") or ""),
            "evidence": sanitize_public_text(it.get("evidence") or ""),
            "shot": sref,
            "shot_img": res_sh["img_rel"] if res_sh else None,
            "root_cause": sanitize_public_text(it.get("root_cause") or ""),
            "fix_hint": sanitize_public_text(it.get("fix_hint") or ""),
        })
    return {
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
            "judge_mode": sanitize_public_text(jd.get("judge_mode") or ("active_v2" if is_act else "static")),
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
            "total_steps": int(jd.get("total_steps") or 0) if is_act else None,
            "total_shots": len(shots_list) if is_act else None,
            "stage1_scores_frozen_verified": s2_info["frozen_verified"] if s2_info else None,
            "issues_found": public_issues,
        },
        "assets": {
            "images": rel_imgs.get((cid, arm)) or {},
            "scene_html": (rel_scenes.get((cid, arm)) or {}).get("rel_path"),
            "judge_shots": [{"label": sh["label"], "img": sh["img_rel"], "step": sh["step"]} for sh in shots_list],
        },
    }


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
        arm_entries = {
            arm: _build_public_arm_entry(
                cid=cid, arm=arm, rec=by_key.get((cid, arm)),
                rel_imgs=rel_imgs, rel_scenes=rel_scenes, rel_jshots=rel_jshots,
            )
            for arm in arms
        }
        pw = pairwise_map.get(cid)
        public_pw = (
            {
                "verdict": sanitize_public_text(pw.get("verdict") or ""),
                "votes": [sanitize_public_text(v) for v in (pw.get("votes") or [])],
                "reason": sanitize_public_text(pw.get("reason") or ""),
            }
            if pw else None
        )
        public_cases.append({
            "id": cid, "track": c["track"], "tier": c["tier"],
            "category": sanitize_public_text(c.get("category") or ""),
            "title_zh": sanitize_public_text(c.get("title_zh") or cid),
            "prompt": sanitize_public_text(c.get("prompt") or ""),
            "checklist": [sanitize_public_text(x) for x in (c.get("checklist") or [])],
            "pairwise": public_pw, "arms": arm_entries,
        })

    return {
        "schema_version": 1, "suite": "bench-3d-multiturn-v1",
        "title": sanitize_public_text(title), "subtitle": sanitize_public_text(subtitle),
        "generated_at": generated_at, "arms": [sanitize_public_text(a) for a in arms],
        "total_cases": len(cases), "completed_samples": len(records),
        "metrics": agg, "pairwise_summary": pw_summary, "cases": public_cases,
    }
