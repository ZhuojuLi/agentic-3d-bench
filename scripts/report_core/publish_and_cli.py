"""Dashboard publisher, multi-run merger, Active Judge v2 directory overlay, and CLI entrypoint."""
from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from report_core.client_js import JS_SCRIPT
from report_core.html_cards import _render_case_card
from report_core.html_sections import (
    _render_filter_bar,
    _render_jump_toc,
    _render_kpi_cards,
    _render_matrix_table,
    _render_pairwise_banner,
    _render_subscore_table,
)
from report_core.metrics_and_charts import (
    _build_per_case_svg_chart,
    _build_public_report_json,
    _build_tier_svg_chart,
    aggregate_dashboard_metrics,
    compute_pairwise_summary,
)
from report_core.sanitize_and_assets import (
    DEFAULT_CASES_JSON,
    _collect_active_judge_shots,
    _copy_if_changed,
    _ensure_local_three_vendor,
    _esc,
    _fmt_num,
    _is_active_judge,
    _safe_slug,
    prepare_scene_html_for_report,
    reject_symlink_chain,
    sanitize_public_text,
)
from report_core.styles import CSS_STYLES


def _normalize_and_stage_assets(
    *,
    records: list[dict[str, Any]],
    arm_rename: dict[str, str],
    img_dir: Path,
    scenes_dir: Path,
    use_local_vendor: bool,
) -> tuple[
    list[dict[str, Any]],
    dict[tuple[str, str], dict[str, Any]],
    dict[tuple[str, str], dict[str, str]],
    dict[tuple[str, str], dict[str, Any]],
    dict[tuple[str, str], list[dict[str, Any]]],
]:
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
                raw_scene = scene_src.read_text(encoding="utf-8", errors="replace")
                prepared = prepare_scene_html_for_report(raw_scene, use_local_vendor=use_local_vendor)
                (scenes_dir / dst_scene_name).write_text(prepared, encoding="utf-8")
                rel_scenes[(cid, arm)] = {
                    "rel_path": f"scenes/{dst_scene_name}",
                    "size_bytes": len(prepared.encode("utf-8")),
                }

    return norm_records, by_key, rel_imgs, rel_scenes, rel_jshots


def _resolve_hero_header(
    *,
    title: str | None,
    subtitle: str | None,
    arms_clean: list[str],
    cases: list[dict[str, Any]],
    norm_records: list[dict[str, Any]],
    agg: dict[str, Any],
    pw_summary: dict[str, Any],
    rel_jshots: dict[tuple[str, str], list[dict[str, Any]]],
    generated_disp: str,
) -> tuple[str, str, str]:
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
    hero_sub = (
        sanitize_public_text(subtitle)
        if subtitle
        else f"Three.js r180 ({n_js} 题) + Blender Cycles ({n_bl} 题) · L1–L4 四档难度多轮视觉自纠错评测 · Write → Render → Read PNG → Edit"
    )

    hero_tags = [
        f"评测进度: {len(norm_records)} / {len(cases) * max(1, len(arms_clean))} 样本",
        f"更新时间: {generated_disp}",
    ]
    if len(arms_clean) == 1:
        ov = agg[arms_clean[0]]["overall"]
        hero_tags.extend([
            f"Clean Pass: {ov['clean_pass']}/{ov['n']} ({ov['clean_pass_rate']}%)",
            f"VLM 均分: {_fmt_num(ov['mean_vlm'], 2)}",
            f"视觉返修率: {ov['visual_refinement_rate']}%",
        ])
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
    return hero_title, hero_sub, hero_tags_html


def _assemble_dashboard_html(
    *,
    hero_title: str,
    hero_sub: str,
    hero_tags_html: str,
    pw_banner_html: str,
    kpi_html: str,
    matrix_html: str,
    subscore_html: str,
    charts_html: str,
    toc_html: str,
    filter_bar_html: str,
    cards_html: str,
) -> str:
    return f"""<!DOCTYPE html>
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
    <section class="overview-stack">{matrix_html}{subscore_html}</section>
    {charts_html}
    {toc_html}
    {filter_bar_html}
    <section id="caseList">{cards_html}</section>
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
    """Generate a self-contained, public-safe interactive HTML showcase in `<out_dir>/report/index.html`."""
    out_path = Path(out_dir)
    reject_symlink_chain(out_path)
    pairwise_map = pairwise_map or {}
    arms_clean = [sanitize_public_text(a) for a in arms]
    arm_rename = dict(zip(arms, arms_clean, strict=True))

    report_dir, img_dir, scenes_dir = out_path / "report", out_path / "report" / "img", out_path / "report" / "scenes"
    report_dir.mkdir(parents=True, exist_ok=True)
    img_dir.mkdir(parents=True, exist_ok=True)
    scenes_dir.mkdir(parents=True, exist_ok=True)

    use_local_vendor = _ensure_local_three_vendor(report_dir) if bundle_three else False
    norm_records, by_key, rel_imgs, rel_scenes, rel_jshots = _normalize_and_stage_assets(
        records=records, arm_rename=arm_rename, img_dir=img_dir, scenes_dir=scenes_dir, use_local_vendor=use_local_vendor
    )
    agg = aggregate_dashboard_metrics(norm_records, arms_clean)
    pw_summary = compute_pairwise_summary(pairwise_map, cases)
    now_utc = datetime.now(timezone.utc)
    generated_iso, generated_disp = now_utc.isoformat(), now_utc.strftime("%Y-%m-%d %H:%M UTC")
    hero_title, hero_sub, hero_tags_html = _resolve_hero_header(
        title=title, subtitle=subtitle, arms_clean=arms_clean, cases=cases,
        norm_records=norm_records, agg=agg, pw_summary=pw_summary,
        rel_jshots=rel_jshots, generated_disp=generated_disp,
    )

    tier_chart_svg = _build_tier_svg_chart(agg, arms_clean, cases)
    case_chart_svg = _build_per_case_svg_chart(cases, arms_clean, by_key)
    charts_html = (
        f"<section class='charts-grid'><div class='chart-card'>{tier_chart_svg}</div>"
        f"<div class='chart-card'><div class='chart-scroll'>{case_chart_svg}</div></div></section>"
        if (tier_chart_svg or case_chart_svg) else ""
    )
    cards_html = "".join(
        _render_case_card(
            case=c, arms=arms_clean, by_key=by_key, rel_imgs=rel_imgs,
            rel_scenes=rel_scenes, rel_jshots=rel_jshots, pairwise=pairwise_map.get(c["id"]),
        )
        for c in cases
    )
    page_html = _assemble_dashboard_html(
        hero_title=hero_title, hero_sub=hero_sub, hero_tags_html=hero_tags_html,
        pw_banner_html=_render_pairwise_banner(arms_clean, pw_summary),
        kpi_html=_render_kpi_cards(arms=arms_clean, agg=agg, pw_summary=pw_summary),
        matrix_html=_render_matrix_table(agg, arms_clean),
        subscore_html=_render_subscore_table(agg, arms_clean, cases),
        charts_html=charts_html,
        toc_html=_render_jump_toc(cases, arms_clean, by_key, pairwise_map),
        filter_bar_html=_render_filter_bar(cases, arms_clean, pairwise_map),
        cards_html=cards_html,
    )
    public_json = _build_public_report_json(
        title=hero_title, subtitle=hero_sub, generated_at=generated_iso,
        arms=arms_clean, cases=cases, records=norm_records, agg=agg,
        pairwise_map=pairwise_map, pw_summary=pw_summary,
        rel_imgs=rel_imgs, rel_scenes=rel_scenes, rel_jshots=rel_jshots,
    )
    json_tmp = report_dir / ".report_data.json.tmp"
    json_tmp.write_text(json.dumps(public_json, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(json_tmp, report_dir / "report_data.json")

    index_p = report_dir / "index.html"
    html_tmp = report_dir / ".index.html.tmp"
    html_tmp.write_text(page_html, encoding="utf-8")
    os.replace(html_tmp, index_p)
    return index_p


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

        if not rec.get("render") and (ws_parent / "renders" / "render.json").is_file():
            try:
                rec["render"] = json.loads((ws_parent / "renders" / "render.json").read_text(encoding="utf-8"))
            except Exception:
                pass
        if not rec.get("judge") and (ws_parent / "judge.json").is_file():
            try:
                rec["judge"] = json.loads((ws_parent / "judge.json").read_text(encoding="utf-8"))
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
    del catalog_map
    seen_ids = {r["case_id"] for r in records if r.get("case_id")}
    source_cases = catalog_list if (include_all_catalog or not seen_ids) else [c for c in catalog_list if c["id"] in seen_ids]
    selected = list(source_cases)
    used_ids = {c["id"] for c in selected}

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

    return [
        c for c in selected
        if (track_filter == "both" or c.get("track") == track_filter)
        and (not tier_filter or str(c.get("tier") or "").upper() in tier_filter)
        and (not case_id_filter or c["id"] in case_id_filter)
    ]


def parse_arm_dir_spec(raw: str) -> tuple[str, str | None, Path]:
    if "=" not in raw:
        raise ValueError(f"Invalid --arm-dir spec {raw!r}; expected LABEL=/path/to/run_dir")
    lhs, rhs = raw.split("=", 1)
    lhs, rhs = lhs.strip(), rhs.strip()
    if not lhs or not rhs:
        raise ValueError(f"Invalid --arm-dir spec {raw!r}; label and path must be non-empty")
    if ":" in lhs:
        label, source_arm = lhs.split(":", 1)
        label, source_arm = label.strip(), source_arm.strip()
        if not label or not source_arm:
            raise ValueError(f"Invalid --arm-dir spec {raw!r}")
        return label, source_arm, Path(rhs)
    return lhs, None, Path(rhs)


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
        merged_records.extend(dict(r, arm_label=label) for r in chosen)

    selected_cases = _select_ordered_cases(
        records=merged_records, catalog_list=catalog_list, catalog_map=catalog_map,
        include_all_catalog=include_all_catalog, track_filter=track_filter,
        tier_filter=tier_filter, case_id_filter=case_id_filter,
    )
    selected_ids = {c["id"] for c in selected_cases}
    filtered_records = [r for r in merged_records if r.get("case_id") in selected_ids]
    pairwise_map = {cid: v for cid, v in load_pairwise_json(pairwise_json).items() if cid in selected_ids}
    return selected_cases, arms, filtered_records, pairwise_map


def parse_active_judge_dir_spec(raw: str) -> tuple[str, Path]:
    if "=" not in raw:
        raise ValueError(f"Invalid --active-judge-dir spec {raw!r}; expected LABEL=/path/to/agentic_out_dir")
    label, rhs = raw.split("=", 1)
    label, rhs = label.strip(), rhs.strip()
    if not label or not rhs:
        raise ValueError(f"Invalid --active-judge-dir spec {raw!r}; label and path must be non-empty")
    return label, Path(rhs)


def overlay_active_judge_dirs(records: list[dict[str, Any]], active_specs: list[tuple[str, Path]]) -> int:
    """Overlay standalone `agentic_3d_judge.py --out-dir` results onto loaded benchmark records."""
    overlaid = 0
    for label, aj_root in active_specs:
        if not aj_root.is_dir():
            raise FileNotFoundError(f"Active judge directory does not exist: {aj_root}")
        runs_sub = aj_root / "runs" if (aj_root / "runs").is_dir() else aj_root
        by_case: dict[str, tuple[dict[str, Any], Path]] = {}
        for aj_p in sorted(runs_sub.glob("*/agentic_judge.json")):
            try:
                doc = json.loads(aj_p.read_text(encoding="utf-8"))
            except Exception:
                continue
            if not isinstance(doc, dict):
                continue
            cid = str(doc.get("case_id") or "") or aj_p.parent.name.split("__", 1)[0]
            if cid and (cid not in by_case or str(doc.get("arm_label") or "") == label):
                by_case[cid] = (doc, aj_p.parent)

        for r in records:
            if r.get("arm_label") != label:
                continue
            hit = by_case.get(str(r.get("case_id") or ""))
            if hit:
                aj_doc, aj_ws = hit
                if r.get("judge") and not _is_active_judge(r.get("judge")) and not r.get("static_judge"):
                    r["static_judge"] = r["judge"]
                r["judge"] = aj_doc
                r["active_judge_ws"] = str(aj_ws)
                overlaid += 1
    return overlaid


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build or merge publication-grade HTML showcase reports for agentic-3d-bench.")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run-dir", type=Path)
    mode.add_argument("--arm-dir", action="append")
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--cases-json", type=Path, default=DEFAULT_CASES_JSON)
    ap.add_argument("--pairwise-json", type=Path, default=None)
    ap.add_argument("--active-judge-dir", action="append", default=[])
    ap.add_argument("--title", default=None)
    ap.add_argument("--subtitle", default=None)
    ap.add_argument("--track", choices=["threejs", "blender", "both"], default="both")
    ap.add_argument("--tiers", default="")
    ap.add_argument("--cases", default="")
    ap.add_argument("--all-cases", action="store_true")
    ap.add_argument("--bundle-three", action="store_true")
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
            records=records, catalog_list=catalog_list, catalog_map=catalog_map,
            include_all_catalog=args.all_cases, track_filter=args.track,
            tier_filter=tier_filter, case_id_filter=case_id_filter,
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
            specs, cases_json=args.cases_json, pairwise_json=args.pairwise_json,
            include_all_catalog=args.all_cases, track_filter=args.track,
            tier_filter=tier_filter, case_id_filter=case_id_filter,
        )

    active_overlaid = (
        overlay_active_judge_dirs(records, [parse_active_judge_dir_spec(s) for s in args.active_judge_dir])
        if args.active_judge_dir else 0
    )
    index_p = publish_bench_dashboard(
        out_dir=out_dir, cases=cases, arms=arms, records=records,
        pairwise_map=pairwise_map, title=args.title, subtitle=args.subtitle,
        bundle_three=args.bundle_three,
    )
    print(json.dumps({
        "report_html": str(index_p),
        "report_data_json": str(index_p.parent / "report_data.json"),
        "arms": arms,
        "cases": len(cases),
        "records": len(records),
        "pairwise_cases": len(pairwise_map),
        "active_judge_overlaid": active_overlaid,
        "bundle_three": args.bundle_three,
    }, ensure_ascii=False, indent=2))
    return 0
