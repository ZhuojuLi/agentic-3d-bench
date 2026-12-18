"""Configuration loader for judge, sandbox, scoring, and flywheel gate thresholds."""
from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_YAML = PROJECT_ROOT / "config.example.yaml"

DEFAULT_BENCH_CONFIG: dict[str, Any] = {
    "judge": {
        "default_provider": "default",
        "max_tokens": 16384,
        "pairwise_max_tokens": 16384,
        "temperature": 0.1,
        "active_max_steps": 5,
        "pairwise_votes": 3,
        "diagnose_root_cause": True,
        "providers": {
            "default": "gpt-4o",
            "openai": "gpt-4o",
            "kimi": "kimi-vlm",
            "deepseek": "deepseek-vlm",
        },
    },
    "sandbox": {
        "image": "bench-3d-sandbox:local",
        "memory": "16g",
        "pids_limit": 512,
        "shm_size": "1g",
        "blender_bin": "blender",
    },
    "scoring": {
        "non_empty_center_std_min": 3.5,
        "bvh_max_polys": 30000,
        "bvh_max_sample_verts": 360,
        "bvh_contact_eps_floor_m": 0.012,
    },
    "flywheel_gates": {
        "min_delta_aesthetic": 1.0,
        "min_delta_overall": 0.8,
        "min_v1_aesthetic": 7.0,
        "min_v1_overall": 7.5,
        "max_repair_issues": 4,
        "max_distilled_images": 3,
    },
}


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(merged.get(k), dict):
            merged[k] = _deep_merge(merged[k], v)
        else:
            merged[k] = copy.deepcopy(v)
    return merged


def _parse_scalar(raw: str) -> Any:
    val = raw.strip()
    if (val.startswith('"') and val.endswith('"')) or (val.startswith("'") and val.endswith("'")):
        return val[1:-1]
    low = val.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    try:
        return int(val)
    except ValueError:
        pass
    try:
        return float(val)
    except ValueError:
        return val


def _minimal_yaml_parse(text: str) -> dict[str, Any]:
    """Zero-dependency fallback parser for 2-3 level indented mapping YAML."""
    root: dict[str, Any] = {}
    stack: list[tuple[int, dict[str, Any]]] = [(-1, root)]
    for raw_line in text.splitlines():
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if "#" in raw_line:
            quote_cnt = 0
            cut_idx = -1
            for idx, ch in enumerate(raw_line):
                if ch in ('"', "'"):
                    quote_cnt += 1
                elif ch == "#" and quote_cnt % 2 == 0:
                    cut_idx = idx
                    break
            if cut_idx >= 0:
                raw_line = raw_line[:cut_idx]
        if ":" not in raw_line:
            continue
        indent = len(raw_line) - len(raw_line.lstrip(" "))
        key_part, val_part = raw_line.split(":", 1)
        key = key_part.strip()
        val_str = val_part.strip()
        while len(stack) > 1 and stack[-1][0] >= indent:
            stack.pop()
        parent = stack[-1][1]
        if not val_str:
            child: dict[str, Any] = {}
            parent[key] = child
            stack.append((indent, child))
        else:
            parent[key] = _parse_scalar(val_str)
    return root


def parse_yaml_text(text: str) -> dict[str, Any]:
    try:
        import yaml  # type: ignore

        loaded = yaml.safe_load(text)
        return loaded if isinstance(loaded, dict) else {}
    except ImportError:
        return _minimal_yaml_parse(text)


def load_bench_config(config_path: Path | str | None = None) -> dict[str, Any]:
    """Load merged configuration from `config_path`, `BENCH_3D_CONFIG`, or `config.example.yaml`."""
    resolved: Path | None = None
    if config_path is not None:
        resolved = Path(config_path)
    else:
        env_p = os.environ.get("BENCH_3D_CONFIG", "").strip()
        if env_p:
            resolved = Path(env_p)
        elif DEFAULT_CONFIG_YAML.is_file():
            resolved = DEFAULT_CONFIG_YAML

    if resolved is not None and resolved.is_file():
        override = parse_yaml_text(resolved.read_text(encoding="utf-8"))
        return _deep_merge(DEFAULT_BENCH_CONFIG, override)
    return copy.deepcopy(DEFAULT_BENCH_CONFIG)
