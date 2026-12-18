"""HTML section renderers: KPI cards, G/S/B banner, matrix/subscore tables, Jump TOC, and filter bar."""
from __future__ import annotations

from typing import Any

from report_core.sanitize_and_assets import (
    SUBSCORE_DIMS,
    TIERS,
    TRACK_META,
    TRACKS,
    _arm_style,
    _esc,
    _fmt_num,
    _is_num,
    _record_status,
)


def _delta_cls(val: float, higher_better: bool = True) -> str:
    if abs(val) < 1e-6:
        return "kpi-delta neutral"
    good = (val > 0) if higher_better else (val < 0)
    return "kpi-delta pos" if good else "kpi-delta neg"


def _render_kpi_single_arm(arm: str, agg: dict[str, Any]) -> list[str]:
    ov = agg[arm]["overall"]
    tr_parts = []
    for tr in TRACKS:
        tov = (agg[arm]["by_track"].get(tr) or {}).get("overall")
        if tov and tov["n"] > 0:
            tr_parts.append(f"{TRACK_META[tr]['label']} {tov['clean_pass']}/{tov['n']} ({tov['clean_pass_rate']}%)")
    st_sub = (
        f"Static {_fmt_num(ov['mean_vlm_static'], 2)} → Active {_fmt_num(ov['mean_vlm'], 2)} ({ov['mean_vlm'] - ov['mean_vlm_static']:+.2f})"
        if (_is_num(ov.get("mean_vlm_static")) and _is_num(ov.get("mean_vlm")))
        else f"Non-Empty {ov['non_empty']}/{ov['n']} ({ov['non_empty_rate']}%)"
    )
    return [
        f"<div class='kpi-card'><div class='kpi-label'>Clean + Non-Empty 通过率</div>"
        f"<div class='kpi-pair'><span class='kpi-primary'>{ov['clean_pass']}/{ov['n']} ({ov['clean_pass_rate']}%)</span></div>"
        f"<div class='kpi-delta neutral'>{_esc(' · '.join(tr_parts) or '暂无样本')}</div></div>",
        f"<div class='kpi-card'><div class='kpi-label'>{'Active v2 VLM 均分' if ov.get('active_judge_count') else 'VLM 均分（全量 / 通过题）'}</div>"
        f"<div class='kpi-pair'><span class='kpi-primary'>{_fmt_num(ov['mean_vlm'], 2)}</span>"
        f"<span class='kpi-sub-val'>通过题 {_fmt_num(ov['mean_vlm_passed'], 2)}</span></div>"
        f"<div class='kpi-delta neutral'>{_esc(st_sub)}</div></div>",
        f"<div class='kpi-card'><div class='kpi-label'>视觉自查返修率（Read PNG + Edit）</div>"
        f"<div class='kpi-pair'><span class='kpi-primary'>{ov['visual_refinement_rate']}%</span>"
        f"<span class='kpi-sub-val'>均看图 {ov['mean_read_images']} 次</span></div>"
        f"<div class='kpi-delta neutral'>{ov['visual_refinement_count']}/{ov['n']} 题执行视觉返修</div></div>",
        f"<div class='kpi-card'><div class='kpi-label'>平均交互轮数 / Edit 次数</div>"
        f"<div class='kpi-pair'><span class='kpi-primary'>{ov['mean_turns']} 轮</span>"
        f"<span class='kpi-sub-val'>均 Edit {ov['mean_edits']} 次</span></div>"
        f"<div class='kpi-delta neutral'>均耗时 {ov['mean_elapsed_s']}s</div></div>",
        f"<div class='kpi-card'><div class='kpi-label'>平均输出 Tokens</div>"
        f"<div class='kpi-pair'><span class='kpi-primary'>{int(round(ov['mean_output_tokens'])):,} tok</span></div>"
        f"<div class='kpi-delta neutral'>超时 {ov['timed_out']}/{ov['n']} ({ov['timeout_rate']}%) · 失败 {ov['fail_count']} 题</div></div>",
    ]


def _render_kpi_two_arms(a0: str, a1: str, agg: dict[str, Any], pw_summary: dict[str, Any]) -> list[str]:
    o0, o1 = agg[a0]["overall"], agg[a1]["overall"]
    d_pass = o1["clean_pass_rate"] - o0["clean_pass_rate"]
    v0, v1 = o0["mean_vlm"], o1["mean_vlm"]
    d_vlm = (v1 - v0) if (v0 is not None and v1 is not None) else None
    has_static_both = _is_num(o0.get("mean_vlm_static")) and _is_num(o1.get("mean_vlm_static"))
    vlm_lbl = "Active v2 VLM 均分（满分 10）" if (o0.get("active_judge_count") or o1.get("active_judge_count")) else "全量 VLM 均分（满分 10）"
    if d_vlm is not None and has_static_both:
        v_delta_html = f"<div class='{_delta_cls(d_vlm, True)}'>{d_vlm:+.2f} 分 · Static {o0['mean_vlm_static']:.2f} vs {o1['mean_vlm_static']:.2f}</div>"
    elif d_vlm is not None:
        v_delta_html = f"<div class='{_delta_cls(d_vlm, True)}'>{d_vlm:+.2f} 分 · 通过题 {_fmt_num(o0['mean_vlm_passed'], 2)} → {_fmt_num(o1['mean_vlm_passed'], 2)}</div>"
    else:
        v_delta_html = "<div class='kpi-delta neutral'>等待 VLM 打分</div>"

    d_vis = o1["visual_refinement_rate"] - o0["visual_refinement_rate"]
    d_turns = o1["mean_turns"] - o0["mean_turns"]
    d_tok = o1["mean_output_tokens"] - o0["mean_output_tokens"]
    cards = [
        f"<div class='kpi-card'><div class='kpi-label'>Clean + Non-Empty 通过率</div>"
        f"<div class='kpi-pair'><span class='kpi-primary'>{o1['clean_pass']}/{o1['n']} ({o1['clean_pass_rate']}%)</span>"
        f"<span class='kpi-base'>{_esc(a0)} {o0['clean_pass']}/{o0['n']} ({o0['clean_pass_rate']}%)</span></div>"
        f"<div class='{_delta_cls(d_pass, True)}'>{d_pass:+.1f} pp</div></div>",
        f"<div class='kpi-card'><div class='kpi-label'>{vlm_lbl}</div>"
        f"<div class='kpi-pair'><span class='kpi-primary'>{_fmt_num(v1, 2)}</span>"
        f"<span class='kpi-base'>{_esc(a0)} {_fmt_num(v0, 2)}</span></div>{v_delta_html}</div>",
        f"<div class='kpi-card'><div class='kpi-label'>视觉返修率（看图 + 改代码）</div>"
        f"<div class='kpi-pair'><span class='kpi-primary'>{o1['visual_refinement_rate']}%</span>"
        f"<span class='kpi-base'>{_esc(a0)} {o0['visual_refinement_rate']}%</span></div>"
        f"<div class='{_delta_cls(d_vis, True)}'>{d_vis:+.1f} pp · 均看图 {o0['mean_read_images']} → {o1['mean_read_images']} 次</div></div>",
        f"<div class='kpi-card'><div class='kpi-label'>平均交互轮数 / Edit</div>"
        f"<div class='kpi-pair'><span class='kpi-primary'>{o1['mean_turns']} 轮</span>"
        f"<span class='kpi-base'>{_esc(a0)} {o0['mean_turns']} 轮</span></div>"
        f"<div class='kpi-delta neutral'>{d_turns:+.1f} 轮 · 均 Edit {o0['mean_edits']} → {o1['mean_edits']} 次</div></div>",
        f"<div class='kpi-card'><div class='kpi-label'>平均输出 Tokens / 耗时</div>"
        f"<div class='kpi-pair'><span class='kpi-primary'>{int(round(o1['mean_output_tokens'])):,} tok</span>"
        f"<span class='kpi-base'>{_esc(a0)} {int(round(o0['mean_output_tokens'])):,}</span></div>"
        f"<div class='kpi-delta neutral'>{d_tok:+,.0f} tok · 均耗时 {o0['mean_elapsed_s']}s → {o1['mean_elapsed_s']}s</div></div>",
    ]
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
    return cards


def _render_kpi_cards(*, arms: list[str], agg: dict[str, Any], pw_summary: dict[str, Any]) -> str:
    if len(arms) == 1:
        cards = _render_kpi_single_arm(arms[0], agg)
    elif len(arms) == 2:
        cards = _render_kpi_two_arms(arms[0], arms[1], agg, pw_summary)
    else:
        metric_specs = [
            ("Clean Pass 通过率", lambda o: f"{o['clean_pass']}/{o['n']} ({o['clean_pass_rate']}%)"),
            ("全量 VLM 均分", lambda o: f"{_fmt_num(o['mean_vlm'], 2)} (过 {_fmt_num(o['mean_vlm_passed'], 2)})"),
            ("视觉返修率", lambda o: f"{o['visual_refinement_rate']}% (看图 {o['mean_read_images']})"),
            ("平均轮数 / Edit", lambda o: f"{o['mean_turns']}T / {o['mean_edits']}E"),
            ("平均输出 Tokens", lambda o: f"{int(round(o['mean_output_tokens'])):,} tok ({o['mean_elapsed_s']}s)"),
        ]
        cards = []
        for label, fn in metric_specs:
            rows_html = [
                f"<div class='kpi-multi-row'><span class='arm-dot' style='background:{_arm_style(idx, len(arms))['accent']}'></span>"
                f"<span class='kpi-multi-name'>{_esc(arm)}</span><strong>{_esc(fn(agg[arm]['overall']))}</strong></div>"
                for idx, arm in enumerate(arms)
            ]
            cards.append(f"<div class='kpi-card'><div class='kpi-label'>{_esc(label)}</div><div class='kpi-multi-list'>{''.join(rows_html)}</div></div>")
    return f"<section class='kpi-grid'>{''.join(cards)}</section>"


def _render_pairwise_banner(arms: list[str], pw_summary: dict[str, Any]) -> str:
    if not pw_summary or pw_summary["n"] <= 0 or len(arms) < 2:
        return ""
    n = max(1, pw_summary["n"])
    g, s, b = pw_summary["g"], pw_summary["s"], pw_summary["b"]
    g_pct, s_pct, b_pct = g / n * 100.0, s / n * 100.0, b / n * 100.0
    net = pw_summary["net_win_pct"]
    net_cls = "pos" if net > 0 else ("neg" if net < 0 else "neutral")

    sub_chips = [
        f"<span class='pw-chip'>{TRACK_META[tr]['label']}: <strong>G={ts['g']} S={ts['s']} B={ts['b']}</strong> ({ts['net_win_pct']:+.1f}%)</span>"
        for tr in TRACKS if (ts := pw_summary["by_track"].get(tr))
    ]
    sub_chips.extend(
        f"<span class='pw-chip'>{tier}: G={ts['g']} S={ts['s']} B={ts['b']}</span>"
        for tier in TIERS if (ts := pw_summary["by_tier"].get(tier))
    )
    return (
        "<section class='pw-banner'>"
        "<div class='pw-top'>"
        f"<div class='pw-title'>双盲换位 3 票对决（<strong>{_esc(arms[1])}</strong> vs <span>{_esc(arms[0])}</span>）</div>"
        f"<div class='pw-score'><span>G=<strong>{g}</strong> : S=<strong>{s}</strong> : B=<strong>{b}</strong></span>"
        f"<span class='pw-net {net_cls}'>净胜 {net:+.1f}%</span></div></div>"
        "<div class='pw-bar' aria-label='G S B proportion bar'>"
        f"<div class='pw-seg-g' style='width:{g_pct:.1f}%' title='G ({g})'></div>"
        f"<div class='pw-seg-s' style='width:{s_pct:.1f}%' title='S ({s})'></div>"
        f"<div class='pw-seg-b' style='width:{b_pct:.1f}%' title='B ({b})'></div></div>"
        f"<div class='pw-chips'>{''.join(sub_chips)}</div></section>"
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
            f"<td><strong>{_fmt_num(ov_all['mean_vlm'], 2)}</strong></td><td>{_fmt_num(ov_all['mean_vlm_passed'], 2)}</td>"
            f"<td>{ov_all['visual_refinement_rate']}%</td><td>{ov_all['mean_turns']}</td>"
            f"<td>{ov_all['mean_read_images']}</td><td>{int(round(ov_all['mean_output_tokens'])):,} tok</td>"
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
                f"<td><strong>{_fmt_num(ov['mean_vlm'], 2)}</strong></td><td>{_fmt_num(ov['mean_vlm_passed'], 2)}</td>"
                f"<td>{ov['visual_refinement_rate']}%</td><td>{ov['mean_turns']}</td>"
                f"<td>{ov['mean_read_images']}</td><td>{int(round(ov['mean_output_tokens'])):,} tok</td>"
                f"<td>{ov['mean_elapsed_s']}s</td></tr>"
            )
            for tier in TIERS:
                tst = tr_obj["by_tier"].get(tier)
                if tst:
                    rows.append(
                        f"<tr><td class='sub-arm'>{_esc(arm)}</td><td><code>{tr}</code></td>"
                        f"<td><span class='tier-mini tier-{tier.lower()}'>{tier}</span> ({tst['n']})</td>"
                        f"<td>{tst['clean_pass']}/{tst['n']} ({tst['clean_pass_rate']}%)</td>"
                        f"<td>{_fmt_num(tst['mean_vlm'], 2)}</td><td>{_fmt_num(tst['mean_vlm_passed'], 2)}</td>"
                        f"<td>{tst['visual_refinement_rate']}%</td><td>{tst['mean_turns']}</td>"
                        f"<td>{tst['mean_read_images']}</td><td>{int(round(tst['mean_output_tokens'])):,} tok</td>"
                        f"<td>{tst['mean_elapsed_s']}s</td></tr>"
                    )
    return (
        "<div class='ctx-card'><h3>Track × Tier（Three.js L1–L4 / Blender L1–L4）分级统计矩阵</h3>"
        "<div class='table-scroll'><table class='mini-tbl matrix-tbl'><thead><tr>"
        "<th>模型臂</th><th>轨道</th><th>难度档</th><th>Clean Pass</th>"
        "<th>VLM 全量</th><th>VLM 通过题</th><th>视觉返修率</th>"
        "<th>均轮数</th><th>均看图</th><th>均输出 Tok</th><th>均耗时</th>"
        f"</tr></thead><tbody>{''.join(rows)}</tbody></table></div></div>"
    )


def _render_subscore_table(agg: dict[str, Any], arms: list[str], cases: list[dict[str, Any]]) -> str:
    present_tracks = {c.get("track") for c in cases}
    active_dims = [d for d in SUBSCORE_DIMS if d[3] is None or d[3] in present_tracks]

    if len(arms) == 1:
        s_all, s_pass = agg[arms[0]]["overall"]["subscores_all"], agg[arms[0]]["overall"]["subscores_passed"]
        body = []
        for key, label, _, _ in active_dims:
            va, vp = s_all.get(key), s_pass.get(key)
            pct = min(100.0, max(0.0, float(va) * 10.0)) if _is_num(va) else 0.0
            body.append(
                f"<tr><td><strong>{_esc(label)}</strong></td><td><strong>{_fmt_num(va, 2)}</strong></td>"
                f"<td>{_fmt_num(vp, 2)}</td>"
                f"<td class='bar-cell'><div class='mini-bar'><div class='mini-bar-fill' style='width:{pct:.1f}%'></div></div></td></tr>"
            )
        return (
            "<div class='ctx-card'><h3>VLM 五维子分拆解（0–10）</h3><div class='table-scroll'><table class='mini-tbl'>"
            "<thead><tr><th>评估维度</th><th>全量均分</th><th>通过题均分</th><th style='width:34%'>分数条</th></tr></thead>"
            f"<tbody>{''.join(body)}</tbody></table></div></div>"
        )

    if len(arms) == 2:
        a0, a1 = arms[0], arms[1]
        s0_all, s1_all = agg[a0]["overall"]["subscores_all"], agg[a1]["overall"]["subscores_all"]
        s0_p, s1_p = agg[a0]["overall"]["subscores_passed"], agg[a1]["overall"]["subscores_passed"]

        def _dcell(x: float | None, y: float | None) -> str:
            if x is None or y is None:
                return "<td>—</td>"
            d = y - x
            cls = "pos" if d > 0.005 else ("neg" if d < -0.005 else "")
            return f"<td class='{cls}'>{d:+.2f}</td>"

        body = [
            f"<tr><td><strong>{_esc(label)}</strong></td>"
            f"<td>{_fmt_num(s0_all.get(key), 2)}</td><td><strong>{_fmt_num(s1_all.get(key), 2)}</strong></td>{_dcell(s0_all.get(key), s1_all.get(key))}"
            f"<td>{_fmt_num(s0_p.get(key), 2)}</td><td><strong>{_fmt_num(s1_p.get(key), 2)}</strong></td>{_dcell(s0_p.get(key), s1_p.get(key))}</tr>"
            for key, label, _, _ in active_dims
        ]
        return (
            "<div class='ctx-card'><h3>VLM 五维子分对比（0–10）</h3><div class='table-scroll'><table class='mini-tbl'>"
            f"<thead><tr><th>维度</th><th>{_esc(a0)} 全量</th><th>{_esc(a1)} 全量</th><th>差值</th>"
            f"<th>{_esc(a0)} 通过</th><th>{_esc(a1)} 通过</th><th>差值</th></tr></thead>"
            f"<tbody>{''.join(body)}</tbody></table></div></div>"
        )

    head_cols = "".join(f"<th>{_esc(arm)}</th>" for arm in arms)
    body = []
    for key, label, _, _ in active_dims:
        vals = [agg[arm]["overall"]["subscores_all"].get(key) for arm in arms]
        numeric = [v for v in vals if _is_num(v)]
        best = max(numeric) if numeric else None
        cells = [
            f"<td class='pos'><strong>{v:.2f}</strong></td>" if (_is_num(v) and best is not None and abs(v - best) < 1e-6) else f"<td>{_fmt_num(v, 2)}</td>"
            for v in vals
        ]
        body.append(f"<tr><td><strong>{_esc(label)}</strong></td>{''.join(cells)}</tr>")
    return (
        "<div class='ctx-card'><h3>VLM 五维子分横向对比（全量均值 · 0–10）</h3>"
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
            dot_cls = (
                "dot-pass" if all(s == "pass" for s in statuses)
                else "dot-mixed" if any(s == "pass" for s in statuses)
                else "dot-pending" if all(s == "pending" for s in statuses)
                else "dot-fail"
            )
            pw = pairwise_map.get(cid)
            pw_badge = f"<span class='toc-gsb gsb-{pw['verdict'].lower()}'>{pw['verdict']}</span>" if (pw and pw.get("verdict") in ("G", "S", "B")) else ""
            p_arm = arms[1] if len(arms) == 2 else arms[0]
            rec = by_key.get((cid, p_arm))
            sc = (rec.get("judge") or {}).get("overall_score") if rec else None
            sc_txt = f"<span class='toc-score'>{float(sc):.1f}</span>" if _is_num(sc) else ""
            links.append(
                f"<a class='toc-pill' href='#case-{_esc(cid)}' data-toc-id='{_esc(cid)}'>"
                f"<span class='toc-dot {dot_cls}'></span><span class='toc-tier'>{_esc(c.get('tier', ''))}</span>"
                f"<span class='toc-title'>{_esc(c.get('title_zh') or cid)}</span>{sc_txt}{pw_badge}</a>"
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
        f"<div class='toc-body'>{''.join(groups)}</div></details>"
    )


def _render_filter_bar(
    cases: list[dict[str, Any]], arms: list[str], pairwise_map: dict[str, dict[str, Any]]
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
            status_btns.extend([
                "<button type='button' class='fbtn' data-filter-status='gsb_g'>盲评 G</button>",
                "<button type='button' class='fbtn' data-filter-status='gsb_s'>盲评 S</button>",
                "<button type='button' class='fbtn' data-filter-status='gsb_b'>盲评 B</button>",
            ])
    return (
        "<div class='filter-bar' id='filterBar'><div class='filter-groups'>"
        f"<div class='filter-btns'>{''.join(track_btns)}</div>"
        f"<div class='filter-btns'>{''.join(tier_btns)}</div>"
        f"<div class='filter-btns'>{''.join(status_btns)}</div></div>"
        "<div class='filter-right'>"
        "<input type='search' id='caseSearch' class='search-input' placeholder='搜索 case ID / 标题 / 缺陷标签…' aria-label='搜索用例' />"
        "<button type='button' class='btn-reset' id='resetFilters'>重置</button>"
        f"<div class='filter-count' id='filterCount'>当前显示 {n_all} / {n_all} 题</div></div></div>"
    )
