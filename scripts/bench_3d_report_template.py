#!/usr/bin/env python3
"""
Reusable, publication-grade HTML showcase & report generator for `agentic-3d-bench`
(Three.js r180 + Blender Cycles, L1-L4 multi-turn evaluation).

Thin facade re-exporting all symbols from `scripts/report_core/` so existing imports,
monkeypatches, and CLI invocations work unchanged.
"""
from __future__ import annotations

import sys
from pathlib import Path

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from report_core.client_js import JS_SCRIPT  # noqa: E402
from report_core.html_cards import (  # noqa: E402
    _render_active_telemetry_diag,
    _render_arm_panel,
    _render_case_card,
    _subscore_pill_cls,
)
from report_core.html_sections import (  # noqa: E402
    _render_filter_bar,
    _render_jump_toc,
    _render_kpi_cards,
    _render_matrix_table,
    _render_pairwise_banner,
    _render_subscore_table,
)
from report_core.metrics_and_charts import (  # noqa: E402
    _build_per_case_svg_chart,
    _build_public_report_json,
    _build_tier_svg_chart,
    _compute_stats,
    aggregate_dashboard_metrics,
    compute_pairwise_summary,
)
from report_core.publish_and_cli import (  # noqa: E402
    _load_cases_catalog,
    _load_records_from_run_dir,
    _select_ordered_cases,
    load_pairwise_json,
    main,
    merge_arm_dirs,
    overlay_active_judge_dirs,
    parse_active_judge_dir_spec,
    parse_arm_dir_spec,
    publish_bench_dashboard,
)
from report_core.sanitize_and_assets import (  # noqa: E402
    ARM_PALETTE,
    DEFAULT_CASES_JSON,
    LOCAL_THREE_PKG,
    PROJECT,
    SUBSCORE_DIMS,
    THREE_CDN_ADDONS,
    THREE_CDN_MODULE,
    THREE_VENDOR_ADDONS,
    THREE_VENDOR_MODULE,
    TIER_META,
    TIERS,
    TRACK_META,
    TRACKS,
    _arm_style,
    _collect_active_judge_shots,
    _copy_if_changed,
    _custom_redact_regex,
    _ensure_local_three_vendor,
    _esc,
    _fmt_compact_int,
    _fmt_kb,
    _fmt_num,
    _is_active_judge,
    _is_num,
    _record_status,
    _replace_host_path,
    _resolve_issue_shot,
    _rewrite_importmap_json,
    _safe_slug,
    _stage2_diag_info,
    prepare_scene_html_for_report,
    reject_symlink_chain,
    sanitize_public_text,
)
from report_core.styles import CSS_STYLES  # noqa: E402

__all__ = [
    "ARM_PALETTE",
    "CSS_STYLES",
    "DEFAULT_CASES_JSON",
    "JS_SCRIPT",
    "LOCAL_THREE_PKG",
    "PROJECT",
    "SUBSCORE_DIMS",
    "THREE_CDN_ADDONS",
    "THREE_CDN_MODULE",
    "THREE_VENDOR_ADDONS",
    "THREE_VENDOR_MODULE",
    "TIERS",
    "TIER_META",
    "TRACKS",
    "TRACK_META",
    "_arm_style",
    "_build_per_case_svg_chart",
    "_build_public_report_json",
    "_build_tier_svg_chart",
    "_collect_active_judge_shots",
    "_compute_stats",
    "_copy_if_changed",
    "_custom_redact_regex",
    "_ensure_local_three_vendor",
    "_esc",
    "_fmt_compact_int",
    "_fmt_kb",
    "_fmt_num",
    "_is_active_judge",
    "_is_num",
    "_load_cases_catalog",
    "_load_records_from_run_dir",
    "_record_status",
    "_render_active_telemetry_diag",
    "_render_arm_panel",
    "_render_case_card",
    "_render_filter_bar",
    "_render_jump_toc",
    "_render_kpi_cards",
    "_render_matrix_table",
    "_render_pairwise_banner",
    "_render_subscore_table",
    "_replace_host_path",
    "_resolve_issue_shot",
    "_rewrite_importmap_json",
    "_safe_slug",
    "_select_ordered_cases",
    "_stage2_diag_info",
    "_subscore_pill_cls",
    "aggregate_dashboard_metrics",
    "compute_pairwise_summary",
    "load_pairwise_json",
    "main",
    "merge_arm_dirs",
    "overlay_active_judge_dirs",
    "parse_active_judge_dir_spec",
    "parse_arm_dir_spec",
    "prepare_scene_html_for_report",
    "publish_bench_dashboard",
    "reject_symlink_chain",
    "sanitize_public_text",
]

if __name__ == "__main__":
    raise SystemExit(main())
