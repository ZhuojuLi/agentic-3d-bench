#!/usr/bin/env python3
"""
Decoupled Active Artifact Judge (`agentic_3d_judge.py`) for `agentic-3d-bench`.

Thin facade re-exporting 100% of symbols from `scripts/judge_core/` so existing imports,
monkeypatches, and CLI invocations work unchanged.
"""
from __future__ import annotations

import sys
import time
import urllib.request
from pathlib import Path

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from judge_core.pairwise_and_cli import (  # noqa: E402
    _is_valid_cached_judge,
    aggregate_pairwise_summary,
    aggregate_single_summary,
    judge_pairwise_artifacts,
    main,
)
from judge_core.prompts_and_config import (  # noqa: E402
    BLENDER_ACTIVE_SYSTEM,
    DEFAULT_BLENDER_BIN,
    DEFAULT_CASES_JSON,
    DEFAULT_INSPECTOR_TIMEOUT,
    DEFAULT_JUDGE_MAX_TOKENS,
    DEFAULT_MAX_STEPS,
    DEFAULT_PLAYWRIGHT_BROWSERS_DIR,
    DEFAULT_PROVIDER_MODELS,
    DEFAULT_SANDBOX_IMAGE,
    HOST_PATH_RE,
    INSPECT_BLENDER_BVH_PY,
    INSPECT_BLENDER_PY,
    INSPECT_THREEJS_CJS,
    NODE_ROOT,
    PAIRWISE_ACTIVE_SYSTEM,
    PROJECT,
    STAGE2_ROOT_CAUSE_SYSTEM,
    THREEJS_ACTIVE_SYSTEM,
    _resolve_blender_path,
    assign_blind_slots,
    discover_run_artifacts,
    get_tool_schemas,
    load_cases_catalog,
    load_env_file,
    parse_arm_dir_spec,
    reject_symlink_chain,
    resolve_judge_config,
    sanitize_no_host_paths,
    unblind_pairwise_verdict,
)
from judge_core.sandbox import (  # noqa: E402
    _docker_force_rm,
    _make_container_name,
    build_judge_sandbox_cmd,
    run_blender_inspector,
    run_threejs_inspector,
)
from judge_core.single_and_stage2 import (  # noqa: E402
    FROZEN_STAGE1_KEYS,
    _frozen_stage1_signature,
    _strip_js_comments_preserving_strings,
    build_compatible_judge_json,
    diagnose_root_causes_stage2,
    evaluate_single_case_active,
    judge_single_artifact,
    strip_source_comments,
)
from judge_core.vlm_verdict import (  # noqa: E402
    _build_assistant_history_msg,
    _clamp_float,
    _clamp_int,
    _compact_diagnostics_for_llm,
    _img_part,
    _normalize_issues_found,
    _strip_shot_step_prefix,
    call_vlm_chat,
    canonicalize_issue_shots,
    extract_json_dict,
    parse_pairwise_verdict,
    parse_single_verdict,
)

__all__ = [
    "BLENDER_ACTIVE_SYSTEM",
    "DEFAULT_BLENDER_BIN",
    "DEFAULT_CASES_JSON",
    "DEFAULT_INSPECTOR_TIMEOUT",
    "DEFAULT_JUDGE_MAX_TOKENS",
    "DEFAULT_MAX_STEPS",
    "DEFAULT_PLAYWRIGHT_BROWSERS_DIR",
    "DEFAULT_PROVIDER_MODELS",
    "DEFAULT_SANDBOX_IMAGE",
    "FROZEN_STAGE1_KEYS",
    "HOST_PATH_RE",
    "INSPECT_BLENDER_BVH_PY",
    "INSPECT_BLENDER_PY",
    "INSPECT_THREEJS_CJS",
    "NODE_ROOT",
    "PAIRWISE_ACTIVE_SYSTEM",
    "PROJECT",
    "STAGE2_ROOT_CAUSE_SYSTEM",
    "THREEJS_ACTIVE_SYSTEM",
    "_build_assistant_history_msg",
    "_clamp_float",
    "_clamp_int",
    "_compact_diagnostics_for_llm",
    "_docker_force_rm",
    "_frozen_stage1_signature",
    "_img_part",
    "_is_valid_cached_judge",
    "_make_container_name",
    "_normalize_issues_found",
    "_resolve_blender_path",
    "_strip_js_comments_preserving_strings",
    "_strip_shot_step_prefix",
    "aggregate_pairwise_summary",
    "aggregate_single_summary",
    "assign_blind_slots",
    "build_compatible_judge_json",
    "build_judge_sandbox_cmd",
    "call_vlm_chat",
    "canonicalize_issue_shots",
    "diagnose_root_causes_stage2",
    "discover_run_artifacts",
    "evaluate_single_case_active",
    "extract_json_dict",
    "get_tool_schemas",
    "judge_pairwise_artifacts",
    "judge_single_artifact",
    "load_cases_catalog",
    "load_env_file",
    "main",
    "parse_arm_dir_spec",
    "parse_pairwise_verdict",
    "parse_single_verdict",
    "reject_symlink_chain",
    "resolve_judge_config",
    "run_blender_inspector",
    "run_threejs_inspector",
    "sanitize_no_host_paths",
    "strip_source_comments",
    "time",
    "unblind_pairwise_verdict",
    "urllib",
]

if __name__ == "__main__":
    raise SystemExit(main())
