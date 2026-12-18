#!/usr/bin/env python3
"""
Unified Multi-Turn Visual Self-Refinement 3D Benchmark Runner & Judge (`agentic-3d-bench`).

Thin facade re-exporting all symbols from `scripts/bench_runner/` so existing imports,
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

from bench_runner.cli import (  # noqa: E402
    PUBLISH_LOCK,
    aggregate_metrics,
    main,
    parse_arm_spec,
    publish_html_dashboard,
)
from bench_runner.sandbox_exec import (  # noqa: E402
    _docker_force_rm,
    build_docker_sandbox_cmd,
    build_task_prompt,
    parse_claude_stream_telemetry,
    resolve_sandbox_network,
    run_one_case,
)
from bench_runner.static_judge import (  # noqa: E402
    BLENDER_JUDGE_SYSTEM,
    CLAUDE_BIN,
    DEFAULT_BLENDER_BIN,
    DEFAULT_CASES_JSON,
    DEFAULT_JUDGE_MAX_TOKENS,
    DEFAULT_PLAYWRIGHT_BROWSERS_DIR,
    DEFAULT_PROVIDER_MODELS,
    DEFAULT_SANDBOX_IMAGE,
    NODE_BIN,
    NODE_ROOT,
    PAIRWISE_JUDGE_MAX_TOKENS,
    PAIRWISE_JUDGE_SYSTEM,
    PROJECT,
    RENDER_BLENDER_PY,
    RENDER_THREEJS_CJS,
    THREEJS_JUDGE_SYSTEM,
    _call_vlm_json,
    _img_part,
    _resolve_blender_path,
    judge_pairwise_blind,
    judge_single_case,
    judge_single_case_active,
    load_env_file,
    reject_symlink_chain,
    resolve_effective_judge_mode,
    resolve_judge_config,
)

__all__ = [
    "BLENDER_JUDGE_SYSTEM",
    "CLAUDE_BIN",
    "DEFAULT_BLENDER_BIN",
    "DEFAULT_CASES_JSON",
    "DEFAULT_JUDGE_MAX_TOKENS",
    "DEFAULT_PLAYWRIGHT_BROWSERS_DIR",
    "DEFAULT_PROVIDER_MODELS",
    "DEFAULT_SANDBOX_IMAGE",
    "NODE_BIN",
    "NODE_ROOT",
    "PAIRWISE_JUDGE_MAX_TOKENS",
    "PAIRWISE_JUDGE_SYSTEM",
    "PROJECT",
    "PUBLISH_LOCK",
    "RENDER_BLENDER_PY",
    "RENDER_THREEJS_CJS",
    "THREEJS_JUDGE_SYSTEM",
    "_call_vlm_json",
    "_docker_force_rm",
    "_img_part",
    "_resolve_blender_path",
    "aggregate_metrics",
    "build_docker_sandbox_cmd",
    "build_task_prompt",
    "judge_pairwise_blind",
    "judge_single_case",
    "judge_single_case_active",
    "load_env_file",
    "main",
    "parse_arm_spec",
    "parse_claude_stream_telemetry",
    "publish_html_dashboard",
    "reject_symlink_chain",
    "resolve_effective_judge_mode",
    "resolve_judge_config",
    "resolve_sandbox_network",
    "run_one_case",
    "time",
    "urllib",
]

if __name__ == "__main__":
    raise SystemExit(main())
