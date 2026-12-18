from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import pytest

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / "scripts"))

import bench_config as bcfg  # noqa: E402


def test_load_bench_config_defaults_and_override(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = bcfg.load_bench_config()
    assert cfg["judge"]["max_tokens"] == 16384
    assert cfg["judge"]["active_max_steps"] == 5
    assert cfg["flywheel_gates"]["min_v1_overall"] == 7.5
    assert cfg["sandbox"]["pids_limit"] == 512

    custom_yaml = tmp_path / "custom.yaml"
    custom_yaml.write_text(
        "judge:\n  active_max_steps: 7\nflywheel_gates:\n  min_v1_overall: 8.2\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("BENCH_3D_CONFIG", str(custom_yaml))
    over = bcfg.load_bench_config()
    assert over["judge"]["active_max_steps"] == 7
    assert over["judge"]["max_tokens"] == 16384
    assert over["flywheel_gates"]["min_v1_overall"] == 8.2

    fallback_parsed = bcfg._minimal_yaml_parse(
        '# comment\njudge:\n  active_max_steps: 6 # inline comment\n  diagnose_root_cause: false\n  default_provider: "openai"\n'
    )
    assert fallback_parsed["judge"]["active_max_steps"] == 6
    assert fallback_parsed["judge"]["diagnose_root_cause"] is False
    assert fallback_parsed["judge"]["default_provider"] == "openai"


def test_offline_synthetic_demo_completes_under_3s(tmp_path: Path) -> None:
    out_dir = tmp_path / "demo_out"
    t0 = time.perf_counter()
    res = subprocess.run(
        [sys.executable, str(PROJECT / "examples" / "run_synthetic_demo.py"), "--out-dir", str(out_dir)],
        capture_output=True,
        text=True,
        check=True,
    )
    wall_s = time.perf_counter() - t0
    assert wall_s < 3.0, f"Synthetic demo took {wall_s:.2f}s (> 3.0s budget)"

    doc = json.loads(res.stdout)
    assert doc["ok"] is True
    assert doc["sample_bench_cases"] == 4
    assert doc["seed_prompts_verified_zero_leak"] == 32
    assert doc["stage2_score_freeze_verified"] is True
    assert doc["flywheel_pair_accepted"] is True
    assert Path(doc["report_html"]).is_file()
    assert Path(doc["report_data_json"]).is_file()
    assert (out_dir / "dataset" / "rft_context_distilled.jsonl").is_file()
    assert (out_dir / "dataset" / "dpo_visual_pairs.jsonl").is_file()
