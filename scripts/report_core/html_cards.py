"""Per-case and per-arm HTML card renderers with Active Judge v2 overlays."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from report_core.sanitize_and_assets import (
    TRACK_META,
    _arm_style,
    _esc,
    _fmt_compact_int,
    _fmt_kb,
    _is_active_judge,
    _is_num,
    _record_status,
    _resolve_issue_shot,
    _stage2_diag_info,
    sanitize_public_text,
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


def _render_arm_media_inner(
    *,
    cid: str,
    arm: str,
    track: str,
    status: str,
    total_arms: int,
    rend: dict[str, Any],
    imgs: dict[str, str],
) -> str:
    hero_key = "mid.png" if track == "threejs" else "hero.png"
    aux_key = "strip.png" if track == "threejs" else "views.png"
    hero_rel = imgs.get(hero_key)
    aux_rel = imgs.get(aux_key)
    orbit_rel = imgs.get("orbit.png") if track == "threejs" else None

    if hero_rel:
        hero_cap = f"{cid} · {arm} · {'Hero Frame (mid.png)' if track == 'threejs' else 'Hero Render (hero.png)'}"
        hero_block = (
            f"<div class='thumb-wrap' data-zoom='{_esc(hero_rel)}' data-caption='{_esc(hero_cap)}'>"
            f"<img src='{_esc(hero_rel)}' alt='{_esc(hero_cap)}' loading='lazy' />"
            "<span class='zoom-hint'>点击放大</span></div>"
        )
    else:
        if status == "timeout":
            err_snip = "运行超时，未生成有效渲染帧"
        elif track == "threejs" and rend.get("errors"):
            err_snip = sanitize_public_text("; ".join(str(e) for e in (rend.get("errors") or [])[:2]))[:180]
        elif rend.get("error"):
            err_snip = sanitize_public_text(str(rend.get("error")).splitlines()[-1])[:180]
        else:
            err_snip = "未生成渲染图或画布为空"
        hero_block = f"<div class='thumb-empty'><div><strong>无可用渲染帧</strong><p>{_esc(err_snip)}</p></div></div>"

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
            "<span>点击缩略图放大检查交互拖拽后视角</span></div></div>"
        )

    if total_arms != 1:
        return f"<div class='media-stack'>{hero_block}{aux_block}{orbit_block}</div>"
    return f"<div class='media-single-grid'><div class='media-main'>{hero_block}{orbit_block}</div><div class='media-aux'>{aux_block}</div></div>"


def _render_arm_active_evidence(
    *,
    cid: str,
    arm: str,
    is_active: bool,
    jd: dict[str, Any],
    s2_info: dict[str, Any],
    shots_list: list[dict[str, Any]],
) -> tuple[str, str]:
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
            f"<div class='jshots-strip'>{''.join(shot_thumbs)}</div></details>"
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
            if resolved:
                s_cap = f"{cid} · {arm} · Issue #{idx_i} ({sev.upper()}) · {resolved['label']}"
                shot_btn = (
                    f"<button type='button' class='issue-shot-btn' data-zoom='{_esc(resolved['img_rel'])}' "
                    f"data-caption='{_esc(s_cap)}' data-zoom-alias='1'>📷 {_esc(resolved['label'])}</button>"
                )
            elif shot_ref:
                shot_btn = f"<span class='issue-shot-lbl'>📷 {_esc(Path(shot_ref).name)}</span>"
            else:
                shot_btn = ""

            rc_html = ""
            if rc_txt or fix_txt:
                rc_parts = []
                if rc_txt:
                    rc_parts.append(f"<div class='rc-row'><strong>代码根因 (Root Cause)：</strong>{_esc(rc_txt)}</div>")
                if fix_txt:
                    rc_parts.append(f"<div class='rc-row rc-fix'><strong>修复建议 (Fix Hint)：</strong>{_esc(fix_txt)}</div>")
                rc_html = (
                    "<details class='rc-details'><summary>展开代码根因 &amp; 修复建议 (Stage-2)</summary>"
                    f"<div class='rc-body'>{''.join(rc_parts)}</div></details>"
                )

            issue_cards.append(
                "<div class='issue-item'><div class='issue-head'>"
                f"<span class='sev-badge {sev_cls}'>{_esc(sev.upper())}</span>"
                f"<span class='issue-cat'>{_esc(cat)}</span>{shot_btn}</div>"
                f"<div class='issue-summary'>{_esc(summ)}</div>"
                + (f"<div class='issue-evidence'>{_esc(evid)}</div>" if evid else "")
                + f"{rc_html}</div>"
            )
        frozen_tag = " · 阶段一分数冻结 ✓" if s2_info["frozen_verified"] else ""
        issues_html = (
            "<div class='issues-box'>"
            f"<div class='issues-title'>发现的问题与代码根因（{len(issue_cards)} 项{frozen_tag}）</div>"
            f"<div class='issues-list'>{''.join(issue_cards)}</div></div>"
        )
    return jshots_html, issues_html


def _render_arm_diagnostics_and_footer(
    *,
    cid: str,
    arm: str,
    track: str,
    rec: dict[str, Any],
    rend: dict[str, Any],
    telem: dict[str, Any],
    jd: dict[str, Any],
    is_active: bool,
    scene_info: dict[str, Any] | None,
) -> tuple[str, str]:
    edit_cnt = int(telem.get("edit_count") or 0)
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

    if track == "threejs":
        if scene_info and scene_info.get("rel_path"):
            s_rel = scene_info["rel_path"]
            s_kb = _fmt_kb(scene_info.get("size_bytes"))
            s_title = f"{cid} · {arm} · 交互式 Three.js 场景"
            foot_html = (
                "<div class='panel-foot'>"
                f"<button type='button' class='btn-scene btn-scene-preview' data-scene-url='{_esc(s_rel)}' data-scene-title='{_esc(s_title)}'>"
                "▶ 交互预览 3D 场景</button>"
                f"<a class='btn-scene-link' href='{_esc(s_rel)}' target='_blank' rel='noopener'>新窗口打开 (scene.html · {s_kb})</a></div>"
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
    return diag_html, foot_html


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
    cid, track = case["id"], case["track"]
    st = _arm_style(arm_idx, total_arms)
    panel_cls = "model-panel panel-highlight" if ((total_arms == 2 and arm_idx == 1) or total_arms == 1) else "model-panel"

    if not rec:
        return (
            f"<div class='{panel_cls}' style='--arm-accent:{st['accent']};--arm-border:{st['border']};--arm-soft:{st['soft']};'>"
            "<div class='panel-head'>"
            f"<div class='panel-title-row'><span class='arm-dot' style='background:{st['accent']}'></span>"
            f"<span class='model-name'>{_esc(arm)}</span><span class='badge badge-pending'>PENDING</span></div>"
            "<div class='vlm-pill'>VLM <strong>—</strong></div></div>"
            "<div class='thumb-empty'><div><strong>待运行 / 暂无数据</strong><p>尚未生成该模型臂的评测记录</p></div></div></div>"
        )

    rend, telem, jd, static_jd = rec.get("render") or {}, rec.get("telemetry") or {}, rec.get("judge") or {}, rec.get("static_judge") or {}
    is_active = _is_active_judge(jd)
    s2_info = _stage2_diag_info(jd) if is_active else {"ran": False, "frozen_verified": False, "issues_diagnosed": 0, "issues_total": 0, "has_any_rc": False}
    shots_list = judge_shots or []
    status = _record_status(rec)

    b_cls, b_txt = {"pass": ("badge-pass", "PASS"), "timeout": ("badge-timeout", "TIMEOUT"), "fail": ("badge-fail", "FAIL")}.get(status, ("badge-fail", "FAIL"))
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

    media_inner = _render_arm_media_inner(cid=cid, arm=arm, track=track, status=status, total_arms=total_arms, rend=rend, imgs=imgs)
    jshots_html, issues_html = _render_arm_active_evidence(cid=cid, arm=arm, is_active=is_active, jd=jd, s2_info=s2_info, shots_list=shots_list)
    diag_html, foot_html = _render_arm_diagnostics_and_footer(
        cid=cid, arm=arm, track=track, rec=rec, rend=rend, telem=telem, jd=jd, is_active=is_active, scene_info=scene_info
    )

    dim_keys = (
        ("subject_visibility", "主体可见度", "主体"),
        ("geometry_physics", "几何与物理", "几何"),
        ("aesthetic_lighting", "审美与光照", "审美"),
        ("prompt_alignment", "指令还原度", "指令"),
        ("animation_quality", "动画质量", "动画") if track == "threejs" else ("multiview_consistency", "多视角一致性", "多视角"),
    )
    sub_pills = [
        f"<span class='sub-pill {_subscore_pill_cls(jd.get(dk))}' title='{_esc(dtitle)}'>{_esc(dshort)} <b>{_esc(str(int(round(float(jd[dk])))) if _is_num(jd.get(dk)) else '—')}</b></span>"
        for dk, dtitle, dshort in dim_keys
    ]

    turns, out_tok = int(telem.get("turns") or 0), int(telem.get("output_tokens") or 0)
    read_img, edit_cnt = int(telem.get("read_image_count") or 0), int(telem.get("edit_count") or 0)
    elapsed_s = rec.get("elapsed_s")
    elapsed_txt = f"{float(elapsed_s):.1f}s" if _is_num(elapsed_s) else "—"
    vis_ref = bool(telem.get("did_visual_refinement"))
    if track == "threejs":
        mot_ok, mot_rms = bool(rend.get("motion_detected")), rend.get("motion_diff_rms")
        extra_lbl, extra_cls = "动画 / Orbit", ("metric-good" if mot_ok else "metric-warn")
        extra_val = ("有动画" if mot_ok else "静态") + (f" ({mot_rms})" if mot_rms is not None else "")
    else:
        meshes, verts = rend.get("mesh_count"), rend.get("vertex_count")
        extra_lbl, extra_cls = "几何规模", ("metric-good" if (meshes or 0) > 0 else "metric-warn")
        extra_val = f"{meshes or 0}M / {_fmt_compact_int(verts or 0)}V"
    ref_cls = "metric-good" if vis_ref else ""
    metrics_html = (
        "<div class='metrics-grid'>"
        f"<div><span>轮数</span><b>{turns}T</b></div>"
        f"<div><span>输出 Tokens</span><b>{out_tok:,} tok</b></div>"
        f"<div class='{ref_cls}'><span>看图 / Edit</span><b>{read_img} 次 / {edit_cnt}E</b></div>"
        f"<div><span>耗时</span><b>{_esc(elapsed_txt)}</b></div>"
        f"<div class='{extra_cls}'><span>{_esc(extra_lbl)}</span><b>{_esc(extra_val)}</b></div>"
        f"<div class='{ref_cls}'><span>视觉返修</span><b>{'已返修 ✓' if vis_ref else '未返修'}</b></div></div>"
    )

    defect_tags = [sanitize_public_text(t) for t in (jd.get("defect_tags") or []) if str(t).strip()]
    if defect_tags:
        chips_html = "".join(f"<span class='defect-chip'>{_esc(t)}</span>" for t in defect_tags)
    elif status == "pass" and not jd.get("hard_defect"):
        chips_html = "<span class='ok-chip'>无显著缺陷标签</span>"
    else:
        chips_html = ""
    note = sanitize_public_text(jd.get("verdict_note") or "")
    note_html = f"<p class='verdict-note'>{_esc(note)}</p>" if note else ""

    return (
        f"<div class='{panel_cls}' style='--arm-accent:{st['accent']};--arm-border:{st['border']};--arm-soft:{st['soft']};'>"
        "<div class='panel-head'>"
        f"<div class='panel-title-row'><span class='arm-dot' style='background:{st['accent']}'></span>"
        f"<span class='model-name'>{_esc(arm)}</span><span class='badge {b_cls}'>{b_txt}</span>{timeout_extra_badge}{jmode_badge}</div>"
        f"<div class='vlm-pill-wrap'><div class='vlm-pill'>VLM <strong>{_esc(score_str)}</strong></div>{static_cmp_html}</div></div>"
        f"{media_inner}{jshots_html}"
        f"<div class='sub-row'>{''.join(sub_pills)}</div>"
        f"{metrics_html}<div class='chips-row'>{chips_html}</div>"
        f"{note_html}{issues_html}{diag_html}{foot_html}</div>"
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
    cid, track, tier = case["id"], case["track"], case["tier"]
    title_zh = sanitize_public_text(case.get("title_zh") or cid)
    prompt = sanitize_public_text(case.get("prompt") or "")
    checklist = [sanitize_public_text(x) for x in (case.get("checklist") or []) if str(x).strip()]

    arm_statuses = [_record_status(by_key.get((cid, arm))) for arm in arms]
    card_status = (
        "pass" if all(s == "pass" for s in arm_statuses)
        else "pending" if all(s == "pending" for s in arm_statuses)
        else "mixed" if any(s == "pass" for s in arm_statuses)
        else "fail"
    )

    winner_attr, delta_pill = "na", ""
    score_summary_parts = []
    for arm in arms:
        rec = by_key.get((cid, arm))
        sc = (rec.get("judge") or {}).get("overall_score") if rec else None
        sc_txt = f"{float(sc):.1f}" if _is_num(sc) else "—"
        score_summary_parts.append(f"{_esc(arm)} <b>{_esc(sc_txt)}</b> ({_record_status(rec).upper()})")

    if len(arms) == 2:
        r0, r1 = by_key.get((cid, arms[0])), by_key.get((cid, arms[1]))
        s0 = (r0.get("judge") or {}).get("overall_score") if r0 else None
        s1 = (r1.get("judge") or {}).get("overall_score") if r1 else None
        if _is_num(s0) and _is_num(s1):
            diff = float(s1) - float(s0)
            if diff > 0.05:
                winner_attr, delta_pill = "arm1", f"<span class='delta-pill pos'>{_esc(arms[1])} +{diff:.1f}</span>"
            elif diff < -0.05:
                winner_attr, delta_pill = "arm0", f"<span class='delta-pill neg'>{_esc(arms[0])} +{abs(diff):.1f}</span>"
            else:
                winner_attr, delta_pill = "tie", "<span class='delta-pill'>平分 0.0</span>"

    gsb_attr, pw_badge, pw_reason_html = "none", "", ""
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

    defect_tokens: list[str] = []
    for arm in arms:
        rec = by_key.get((cid, arm))
        if rec:
            jd_s = rec.get("judge") or {}
            defect_tokens.extend(sanitize_public_text(d) for d in (jd_s.get("defect_tags") or []))
            for it in (jd_s.get("issues_found") or []):
                if isinstance(it, dict):
                    defect_tokens.append(sanitize_public_text(it.get("category") or ""))
                    defect_tokens.append(sanitize_public_text(it.get("summary") or "")[:120])
    search_blob = " ".join([cid, title_zh, track, tier, str(case.get("category") or ""), prompt[:260], " ".join(defect_tokens)]).lower()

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
            case=case, arm=arm, arm_idx=idx, total_arms=len(arms),
            rec=by_key.get((cid, arm)), imgs=rel_imgs.get((cid, arm)) or {},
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
        "<div class='case-head'><div class='case-id-group'>"
        f"<span class='tier-mini tier-{tier.lower()}'>{_esc(tier)}</span>"
        f"<span class='track-pill track-{_esc(track)}'>{TRACK_META.get(track, {}).get('label', track)}</span>"
        f"<span class='case-title'>{_esc(title_zh)}</span>"
        f"<code class='case-id-code'>{_esc(cid)}</code>{delta_pill}{pw_badge}</div>"
        f"<div class='case-score-summary'>{' vs '.join(score_summary_parts)}</div></div>"
        f"{pw_reason_html}{prompt_block}<div class='{grid_cls}'>{''.join(panes)}</div></article>"
    )
