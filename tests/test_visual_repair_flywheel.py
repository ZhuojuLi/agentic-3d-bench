from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / "scripts" / "flywheel"))

import build_visual_repair_flywheel as fw  # noqa: E402


def test_seed_prompts_zero_leak() -> None:
    seed_path = PROJECT / "examples" / "visual_repair_seed_prompts.json"
    cases = json.loads(seed_path.read_text(encoding="utf-8"))["cases"]
    assert len(cases) == 32
    assert sum(1 for c in cases if c["track"] == "blender") == 16
    assert sum(1 for c in cases if c["track"] == "threejs") == 16

    fidx = fw.load_forbidden_index()
    assert len(fidx["ids"]) == 4
    assert len(fidx["keys"]) >= 8
    assert fw.check_prompts_zero_leak(cases, fidx) == []


def test_leak_detector_blocks_frozen_bench_case_and_prompt_hash() -> None:
    sample_cases = json.loads((PROJECT / "examples" / "sample_bench_cases.json").read_text(encoding="utf-8"))["cases"]
    fidx = fw.load_forbidden_index()

    bad_id = [{"id": sample_cases[0]["id"], "prompt": "completely unrelated prompt", "track": "threejs"}]
    cols_id = fw.check_prompts_zero_leak(bad_id, fidx)
    assert cols_id and cols_id[0]["reason"] == "case_id_in_forbidden_bench"

    # Prompt hash collision even with a brand-new ID and extra whitespace/casing
    bad_prompt = [
        {
            "id": "brand_new_synthetic_id",
            "prompt": "   " + sample_cases[2]["prompt"].upper().replace(" ", "  ") + "\n",
            "track": "blender",
        }
    ]
    cols_pr = fw.check_prompts_zero_leak(bad_prompt, fidx)
    assert cols_pr and cols_pr[0]["reason"] == "prompt_hash_in_forbidden_bench"


def test_repair_brief_and_context_distillation_and_dpo(tmp_path: Path) -> None:
    v0 = tmp_path / "v0"
    v1 = tmp_path / "v1"
    (v0 / "judge_shots").mkdir(parents=True)
    (v1 / "judge_shots").mkdir(parents=True)
    (v0 / "judge_shots" / "step00_hero.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    (v0 / "scene.py").write_text("import bpy\nscene.cycles.samples = 64\n", encoding="utf-8")
    (v1 / "scene.py").write_text(
        "import bpy\nscene.cycles.samples = 512\nscene.cycles.use_denoising = True\n",
        encoding="utf-8",
    )
    j0 = {
        "overall_score": 6.1,
        "aesthetic_lighting": 5.8,
        "prompt_alignment": 7.0,
        "geometry_physics": 8.0,
        "hard_defect": False,
        "issues_found": [
            {
                "severity": "major",
                "category": "material_lighting",
                "summary": "Heavy Cycles grain and dim twilight contrast.",
                "evidence": "The hero shot shows speckled noise across the dark wood.",
                "shot": "judge_shots/step00_hero.png",
                "root_cause": "Cycles uses only 64 samples without OIDN denoising.",
                "fix_hint": "Increase samples to 512 and enable scene.cycles.use_denoising = True.",
            }
        ],
    }
    j1 = {
        "overall_score": 8.2,
        "aesthetic_lighting": 8.0,
        "prompt_alignment": 8.3,
        "geometry_physics": 8.4,
        "hard_defect": False,
        "issues_found": [],
    }
    (v0 / "agentic_judge.json").write_text(json.dumps(j0), encoding="utf-8")
    (v1 / "agentic_judge.json").write_text(json.dumps(j1), encoding="utf-8")

    brief = fw.build_surgical_repair_brief("Render a moody dusk cabin.", "blender", j0)
    assert "use_denoising = True" in brief
    assert "material_lighting" in brief

    rft, dpo, meta = fw.evaluate_repair_pair(
        case_id="synthetic_cabin_01",
        prompt="Render a moody dusk cabin.",
        track="blender",
        v0_dir=v0,
        v1_dir=v1,
    )
    assert meta["accepted"] is True
    assert meta["delta_aesthetic"] == 2.2
    assert rft is not None and dpo is not None
    # Context distillation must strip judge mentions and preserve first-person visual critique
    assistant_v1 = rft["messages"][-1]["content"]
    assert "<think>" in assistant_v1
    assert "agentic_judge" not in assistant_v1.lower()
    assert "use_denoising = True" in assistant_v1
    assert "samples = 64" in dpo["rejected_response"]
    assert rft["images"] == [str(v0 / "judge_shots" / "step00_hero.png")]

    # Hard-defect v1 must be rejected
    j1_bad = dict(j1, hard_defect=True)
    (v1 / "agentic_judge.json").write_text(json.dumps(j1_bad), encoding="utf-8")
    rft2, dpo2, meta2 = fw.evaluate_repair_pair(
        case_id="synthetic_cabin_01",
        prompt="Render a moody dusk cabin.",
        track="blender",
        v0_dir=v0,
        v1_dir=v1,
    )
    assert rft2 is None and dpo2 is None and meta2["reason"] == "v1_has_hard_defect"

    # CLI check-leak & compile-dataset roundtrip
    (v1 / "agentic_judge.json").write_text(json.dumps(j1), encoding="utf-8")
    pairs_json = tmp_path / "pairs.json"
    pairs_json.write_text(
        json.dumps(
            {
                "pairs": [
                    {
                        "id": "synthetic_cabin_01",
                        "prompt": "Render a moody dusk cabin.",
                        "track": "blender",
                        "v0_dir": str(v0),
                        "v1_dir": str(v1),
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    ds_out = tmp_path / "dataset_out"
    res = subprocess.run(
        [
            sys.executable,
            str(PROJECT / "scripts" / "flywheel" / "build_visual_repair_flywheel.py"),
            "compile-dataset",
            "--pairs-json", str(pairs_json),
            "--out-dir", str(ds_out),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    manifest = json.loads(res.stdout)
    assert manifest["accepted_pairs"] == 1
    assert manifest["zero_leak_verified"] is True
    assert (ds_out / "rft_context_distilled.jsonl").is_file()
    assert (ds_out / "dpo_visual_pairs.jsonl").is_file()
    assert (ds_out / "flywheel_manifest.json").is_file()
