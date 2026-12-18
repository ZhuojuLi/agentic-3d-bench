from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / "tests"))
sys.path.insert(0, str(PROJECT / "scripts"))

import bench_3d_report_template as tpl  # noqa: E402
from _report_test_helpers import (  # noqa: E402
    _SYNTH_IP_10,
    _SYNTH_IP_172,
    _SYNTH_IP_192,
    TEMPLATE_SCRIPT,
    _assert_valid_html_and_js,
    _load_cases,
    _write_fake_active_judge,
    _write_fake_run_case,
)


def test_single_arm_dashboard_and_dropin_compatibility(tmp_path: Path) -> None:
    cases = _load_cases([
        "demo_js_l2_01_kinetic_pendulum_wave",
        "demo_js_l3_01_canal_lock_gate_diorama",
        "demo_bl_l2_01_brass_tripod_theodolite",
        "demo_bl_l3_01_autumn_teahouse_veranda",
    ])
    out_dir = tmp_path / "single_arm_out"
    recs = [
        _write_fake_run_case(run_root=out_dir, case=cases[0], arm_label="Model-Base", overall_score=8.4, output_tokens=4500),
        _write_fake_run_case(run_root=out_dir, case=cases[1], arm_label="Model-Base", status="timeout", overall_score=1.0, output_tokens=9200, read_images=0, edits=0),
        _write_fake_run_case(run_root=out_dir, case=cases[2], arm_label="Model-Base", overall_score=7.9, output_tokens=3800),
        _write_fake_run_case(run_root=out_dir, case=cases[3], arm_label="Model-Base", overall_score=8.8, output_tokens=6400),
    ]

    html_p = tpl.publish_bench_dashboard(
        out_dir=out_dir, cases=cases, arms=["Model-Base"], records=recs, pairwise_map={},
    )
    assert html_p == out_dir / "report" / "index.html"
    assert html_p.is_file()
    txt = html_p.read_text(encoding="utf-8")

    assert "Bench-3D-Multiturn v1" in txt
    assert "4,500 tok" in txt
    assert "8.4" in txt
    assert "Track × Tier" in txt
    assert "VLM 五维子分" in txt
    assert "快速跳转目录" in txt
    assert "data-filter-track='threejs'" in txt
    assert "data-filter-track='blender'" in txt
    assert "data-filter-tier='L2'" in txt
    assert "data-filter-tier='L3'" in txt
    assert "交互预览 3D 场景" in txt
    assert "Orbit 拖拽验证" in txt
    assert "pw-banner" not in txt.split("<body>", 1)[1]

    assert (out_dir / "report" / "img" / "demo_js_l2_01_kinetic_pendulum_wave__Model-Base__mid.png").is_file()
    assert (out_dir / "report" / "img" / "demo_js_l2_01_kinetic_pendulum_wave__Model-Base__strip.png").is_file()
    assert (out_dir / "report" / "img" / "demo_js_l2_01_kinetic_pendulum_wave__Model-Base__orbit.png").is_file()
    assert (out_dir / "report" / "img" / "demo_bl_l2_01_brass_tripod_theodolite__Model-Base__hero.png").is_file()
    assert (out_dir / "report" / "img" / "demo_bl_l2_01_brass_tripod_theodolite__Model-Base__views.png").is_file()
    copied_scene = out_dir / "report" / "scenes" / "demo_js_l2_01_kinetic_pendulum_wave__Model-Base.html"
    assert copied_scene.is_file()
    scene_txt = copied_scene.read_text(encoding="utf-8")
    assert "https://cdn.jsdelivr.net/npm/three@0.180.0/build/three.module.js" in scene_txt
    assert "/__three__/" not in scene_txt

    data = json.loads((out_dir / "report" / "report_data.json").read_text(encoding="utf-8"))
    assert data["total_cases"] == 4
    assert data["arms"] == ["Model-Base"]
    assert data["metrics"]["Model-Base"]["overall"]["clean_pass"] == 3
    assert data["metrics"]["Model-Base"]["overall"]["timed_out"] == 1

    _assert_valid_html_and_js(txt, tmp_path)


def test_two_arm_comparison_with_gsb_and_run_dir_cli(tmp_path: Path) -> None:
    cases = _load_cases([
        "demo_js_l2_01_kinetic_pendulum_wave",
        "demo_js_l3_01_canal_lock_gate_diorama",
        "demo_bl_l2_01_brass_tripod_theodolite",
        "demo_bl_l3_01_autumn_teahouse_veranda",
    ])
    run_dir = tmp_path / "two_arm_run"
    for c, s_a, s_b in [
        (cases[0], 6.2, 8.5),
        (cases[1], 1.0, 7.6),
        (cases[2], 8.1, 7.4),
        (cases[3], 7.0, 8.2),
    ]:
        _write_fake_run_case(
            run_root=run_dir, case=c, arm_label="Model-Base",
            status="timeout" if s_a <= 1.0 else "pass", overall_score=s_a, output_tokens=6200,
        )
        _write_fake_run_case(
            run_root=run_dir, case=c, arm_label="Model-V2",
            status="pass", overall_score=s_b, output_tokens=4900,
        )

    pairwise = {
        cases[0]["id"]: {"verdict": "G", "votes": ["G", "G", "G"], "reason": "Sharper metallic reflections and cleaner suspension symmetry."},
        cases[1]["id"]: {"verdict": "G", "votes": ["G", "G", "G"], "reason": "Candidate rendered cleanly while baseline timed out."},
        cases[2]["id"]: {"verdict": "B", "votes": ["B", "B", "S"], "reason": "Baseline had crisper tripod scale markings."},
        cases[3]["id"]: {"verdict": "S", "votes": ["G", "B", "S"], "reason": "Both arms comparable in golden-hour lighting depth."},
    }
    (run_dir / "summary_all.json").write_text(
        json.dumps({"arms": ["Model-Base", "Model-V2"], "pairwise": pairwise}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    moved_sp = run_dir / "runs" / f"{cases[0]['id']}__Model-Base" / "summary.json"
    moved_doc = json.loads(moved_sp.read_text(encoding="utf-8"))
    moved_doc["workspace"] = "/mnt/host_vol/user_a/nonexistent_old_location/case0"
    moved_sp.write_text(json.dumps(moved_doc), encoding="utf-8")

    res = subprocess.run(
        [sys.executable, str(TEMPLATE_SCRIPT), "--run-dir", str(run_dir)],
        capture_output=True, text=True, check=True,
    )
    cli_out = json.loads(res.stdout)
    assert cli_out["arms"] == ["Model-Base", "Model-V2"]
    assert cli_out["cases"] == 4
    assert cli_out["pairwise_cases"] == 4

    html_p = Path(cli_out["report_html"])
    txt = html_p.read_text(encoding="utf-8")
    assert "双盲换位 3 票对决" in txt
    assert "G=<strong>2</strong> : S=<strong>1</strong> : B=<strong>1</strong>" in txt
    assert "+25.0%" in txt
    assert "盲评 G (G,G,G)" in txt
    assert "Sharper metallic reflections and cleaner suspension symmetry." in txt
    assert "data-filter-status='gsb_g'" in txt
    assert "data-filter-status='arm1win'" in txt
    assert (run_dir / "report" / "img" / f"{cases[0]['id']}__Model-Base__mid.png").is_file()

    _assert_valid_html_and_js(txt, tmp_path)


def test_arm_dir_multi_run_merge_and_three_arms_cli(tmp_path: Path) -> None:
    cases = _load_cases([
        "demo_js_l2_01_kinetic_pendulum_wave",
        "demo_bl_l2_01_brass_tripod_theodolite",
        "demo_js_l3_01_canal_lock_gate_diorama",
    ])
    run_a, run_b, run_c = tmp_path / "run_base_only", tmp_path / "run_v2_only", tmp_path / "run_v3_only"
    for c in cases:
        _write_fake_run_case(run_root=run_a, case=c, arm_label="BaseOrig", overall_score=6.5, output_tokens=5100)
        _write_fake_run_case(run_root=run_b, case=c, arm_label="V2Orig", overall_score=8.3, output_tokens=4300)
        _write_fake_run_case(run_root=run_c, case=c, arm_label="V3Orig", overall_score=7.9, output_tokens=3900)

    pw_path = tmp_path / "pairwise_merge.json"
    pw_path.write_text(
        json.dumps({
            cases[0]["id"]: {"verdict": "G", "votes": ["G", "G", "S"], "reason": "Cleaner chrome specular reflections."},
            cases[1]["id"]: {"verdict": "G", "votes": ["G", "G", "G"], "reason": "Flush tripod grounding."},
        }),
        encoding="utf-8",
    )
    merged_2 = tmp_path / "merged_2arm"
    res2 = subprocess.run(
        [
            sys.executable, str(TEMPLATE_SCRIPT),
            "--arm-dir", f"Model-Base={run_a}",
            "--arm-dir", f"Model-V2={run_b}",
            "--pairwise-json", str(pw_path),
            "--title", "Custom Base vs V2 Merge",
            "--out-dir", str(merged_2),
        ],
        capture_output=True, text=True, check=True,
    )
    out2 = json.loads(res2.stdout)
    assert out2["arms"] == ["Model-Base", "Model-V2"]
    assert out2["cases"] == 3
    assert out2["records"] == 6
    txt2 = Path(out2["report_html"]).read_text(encoding="utf-8")
    assert "Custom Base vs V2 Merge" in txt2
    assert "Cleaner chrome specular reflections." in txt2
    assert (merged_2 / "report" / "img" / f"{cases[0]['id']}__Model-Base__mid.png").is_file()
    assert (merged_2 / "report" / "img" / f"{cases[0]['id']}__Model-V2__mid.png").is_file()
    _assert_valid_html_and_js(txt2, tmp_path)

    merged_3 = tmp_path / "merged_3arm"
    res3 = subprocess.run(
        [
            sys.executable, str(TEMPLATE_SCRIPT),
            "--arm-dir", f"Model-Base={run_a}",
            "--arm-dir", f"Model-V2={run_b}",
            "--arm-dir", f"Model-V3={run_c}",
            "--out-dir", str(merged_3),
        ],
        capture_output=True, text=True, check=True,
    )
    out3 = json.loads(res3.stdout)
    assert out3["arms"] == ["Model-Base", "Model-V2", "Model-V3"]
    assert out3["records"] == 9
    txt3 = Path(out3["report_html"]).read_text(encoding="utf-8")
    assert "arms-multi" in txt3
    assert "VLM 五维子分横向对比" in txt3
    _assert_valid_html_and_js(txt3, tmp_path)

    multi_dir = tmp_path / "multi_source"
    _write_fake_run_case(run_root=multi_dir, case=cases[0], arm_label="Alpha", overall_score=7.0)
    _write_fake_run_case(run_root=multi_dir, case=cases[0], arm_label="Beta", overall_score=8.0)
    with pytest.raises(ValueError, match="contains multiple arms"):
        tpl.merge_arm_dirs([("Renamed", None, multi_dir)])
    _sel_cases, sel_arms, sel_recs, _ = tpl.merge_arm_dirs([("Renamed", "Beta", multi_dir)])
    assert sel_arms == ["Renamed"]
    assert len(sel_recs) == 1
    assert sel_recs[0]["judge"]["overall_score"] == 8.0


def test_scene_html_importmap_and_bundle_three(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    bare_html = "<!doctype html><html><head><title>Bare</title></head><body><script type='module'>import * as THREE from 'three';</script></body></html>"
    prep_cdn = tpl.prepare_scene_html_for_report(bare_html, use_local_vendor=False)
    assert '<script type="importmap">' in prep_cdn
    assert tpl.THREE_CDN_MODULE in prep_cdn
    assert tpl.THREE_CDN_ADDONS in prep_cdn

    cdn_html = (
        '<!doctype html><html><head><script type="importmap">{"imports":{'
        '"three":"https://cdn.jsdelivr.net/npm/three@0.180.0/build/three.module.js",'
        '"three/addons/":"https://cdn.jsdelivr.net/npm/three@0.180.0/examples/jsm/"}}'
        "</script></head><body><script type='module'>import * as THREE from 'three';</script></body></html>"
    )
    prep_local = tpl.prepare_scene_html_for_report(cdn_html, use_local_vendor=True)
    assert "../vendor/three/build/three.module.js" in prep_local
    assert "../vendor/three/examples/jsm/" in prep_local
    assert "cdn.jsdelivr.net" not in prep_local

    fake_three = tmp_path / "stub_three"
    (fake_three / "build").mkdir(parents=True)
    (fake_three / "examples" / "jsm" / "controls").mkdir(parents=True)
    (fake_three / "build" / "three.module.js").write_text("export const REVISION = '180';\n", encoding="utf-8")
    (fake_three / "examples" / "jsm" / "controls" / "OrbitControls.js").write_text("export class OrbitControls {}\n", encoding="utf-8")
    monkeypatch.setattr(tpl, "LOCAL_THREE_PKG", fake_three)

    cases = _load_cases(["demo_js_l2_01_kinetic_pendulum_wave"])
    out_dir = tmp_path / "bundled_out"
    rec = _write_fake_run_case(run_root=out_dir, case=cases[0], arm_label="Bundled", scene_html=cdn_html)
    tpl.publish_bench_dashboard(out_dir=out_dir, cases=cases, arms=["Bundled"], records=[rec], pairwise_map={}, bundle_three=True)
    assert (out_dir / "report" / "vendor" / "three" / "build" / "three.module.js").is_file()
    assert (out_dir / "report" / "vendor" / "three" / "examples" / "jsm" / "controls" / "OrbitControls.js").is_file()
    scene_out = (out_dir / "report" / "scenes" / "demo_js_l2_01_kinetic_pendulum_wave__Bundled.html").read_text(encoding="utf-8")
    assert "../vendor/three/build/three.module.js" in scene_out


def test_strict_public_safe_zero_leak_hygiene(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BENCH_REDACT_TERMS", "alice_internal,bob_dev,charlie_ops")
    cases = _load_cases(["demo_js_l2_01_kinetic_pendulum_wave", "demo_bl_l2_01_brass_tripod_theodolite"])
    out_dir = tmp_path / "leak_audit"

    fake_sk_1 = "sk" + "-demosecret1122334455abcd"
    fake_sk_2 = "sk" + "-demolive9988776655443322"
    fake_jwt = "eyJ" + "hbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9"
    fake_api_secret = "DEMOSECRETTOKEN999888"

    toxic_scene = (
        "<!doctype html><html><head><title>Scene</title>"
        f"<!-- generated in /mnt/host_vol/user_a/ws by alice_internal on {_SYNTH_IP_172}:8000 key={fake_sk_1} -->"
        '<script type="importmap">{"imports":{"three":"https://cdn.jsdelivr.net/npm/three@0.180.0/build/three.module.js",'
        '"three/addons/":"https://cdn.jsdelivr.net/npm/three@0.180.0/examples/jsm/"}}</script></head>'
        "<body><script type='module'>const url = 'https://example.com/data/tex.png';</script></body></html>"
    )
    r0 = _write_fake_run_case(
        run_root=out_dir, case=cases[0], arm_label="ArmA",
        model="/mnt/host_vol/user_b/models/demo-base", scene_html=toxic_scene,
        verdict_note=f"Checked file /home/runner/workspace/mid.png from {_SYNTH_IP_172}:8000 with Bearer {fake_jwt} and bob_dev notes.",
        defect_tags=["leak_charlie_ops_test", f"host_{_SYNTH_IP_192}"],
        extra_render_errors=[f"Failed to load /mnt/host_vol/user_a/foo.js from {_SYNTH_IP_10}:8080"],
    )
    r1 = _write_fake_run_case(
        run_root=out_dir, case=cases[1], arm_label="ArmA", status="fail", overall_score=1.0,
        verdict_note=f"api_key={fake_api_secret} leaked by alice_internal",
        extra_blender_error=f'File "/mnt/host_vol/user_a/eval/scene.py", line 12: {fake_sk_2}',
    )
    pw = {
        cases[0]["id"]: {
            "verdict": "G", "votes": ["G", "G", "G"],
            "reason": f"Compared /mnt/host_vol/user_a/a vs {_SYNTH_IP_172} (bob_dev baseline).",
        }
    }

    html_p = tpl.publish_bench_dashboard(out_dir=out_dir, cases=cases, arms=["ArmA"], records=[r0, r1], pairwise_map=pw)
    artifacts = [
        html_p,
        out_dir / "report" / "report_data.json",
        out_dir / "report" / "scenes" / "demo_js_l2_01_kinetic_pendulum_wave__ArmA.html",
    ]
    forbidden_patterns = [
        r"/mnt/", r"/home/", r"172\.16\.", r"192\.168\.", re.escape(_SYNTH_IP_10),
        re.escape(fake_sk_1), re.escape(fake_sk_2), re.escape(fake_jwt), re.escape(fake_api_secret),
        r"(?i)alice_internal", r"(?i)bob_dev", r"(?i)charlie_ops",
    ]
    for fp in artifacts:
        content = fp.read_text(encoding="utf-8")
        for pat in forbidden_patterns:
            assert not re.search(pat, content), f"Leak pattern {pat!r} found in {fp.name}"

    scene_content = (out_dir / "report" / "scenes" / "demo_js_l2_01_kinetic_pendulum_wave__ArmA.html").read_text(encoding="utf-8")
    assert "https://cdn.jsdelivr.net/npm/three@0.180.0/build/three.module.js" in scene_content
    assert "https://example.com/data/tex.png" in scene_content


def test_edge_cases_partial_runs_backfill_filters_and_symlink_guard(tmp_path: Path) -> None:
    cases = _load_cases([
        "demo_js_l2_01_kinetic_pendulum_wave",
        "demo_js_l3_01_canal_lock_gate_diorama",
        "demo_bl_l2_01_brass_tripod_theodolite",
    ])
    run_dir = tmp_path / "partial_run"
    _write_fake_run_case(run_root=run_dir, case=cases[0], arm_label="Arm0", overall_score=7.5)
    _write_fake_run_case(run_root=run_dir, case=cases[0], arm_label="Arm1", overall_score=8.5)
    _write_fake_run_case(run_root=run_dir, case=cases[2], arm_label="Arm0", overall_score=8.0)

    sp = run_dir / "runs" / f"{cases[0]['id']}__Arm0" / "summary.json"
    doc = json.loads(sp.read_text(encoding="utf-8"))
    doc["render"] = {}
    doc["judge"] = {}
    sp.write_text(json.dumps(doc), encoding="utf-8")

    out_filtered = tmp_path / "filtered_out"
    res = subprocess.run(
        [
            sys.executable, str(TEMPLATE_SCRIPT),
            "--run-dir", str(run_dir), "--out-dir", str(out_filtered),
            "--track", "threejs", "--tiers", "L2",
        ],
        capture_output=True, text=True, check=True,
    )
    meta = json.loads(res.stdout)
    assert meta["cases"] == 1
    data = json.loads(Path(meta["report_data_json"]).read_text(encoding="utf-8"))
    assert data["cases"][0]["arms"]["Arm0"]["judge"]["overall_score"] == 7.5
    assert data["cases"][0]["arms"]["Arm0"]["render"]["runtime_clean"] is True

    recs, _arms, _ = tpl._load_records_from_run_dir(run_dir)
    recs[0]["judge"]["subject_visibility"] = True
    html_p = tpl.publish_bench_dashboard(
        out_dir=tmp_path / "partial_dash", cases=cases, arms=["Arm0", "Arm1"], records=recs, pairwise_map={},
    )
    txt = html_p.read_text(encoding="utf-8")
    assert "PENDING" in txt
    _assert_valid_html_and_js(txt, tmp_path)

    real_target = tmp_path / "real_dir"
    real_target.mkdir()
    sym_out = tmp_path / "sym_out"
    sym_out.symlink_to(real_target)
    with pytest.raises(ValueError, match="Refusing symlink"):
        tpl.publish_bench_dashboard(out_dir=sym_out, cases=cases[:1], arms=["Arm0"], records=[], pairwise_map={})


def test_active_judge_v2_overlay_auto_detect_and_zero_leak(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BENCH_REDACT_TERMS", "alice_internal,bob_dev")
    cases = _load_cases(["demo_js_l3_01_canal_lock_gate_diorama", "demo_bl_l3_01_autumn_teahouse_veranda"])
    run_a, run_b, aj_a, aj_b = tmp_path / "run_base", tmp_path / "run_v2", tmp_path / "aj_base", tmp_path / "aj_v2"
    fake_sk = "sk" + "-demosecretkey9988776655"

    for c, sa_st, sb_st, sa_ac, sb_ac in [(cases[0], 8.4, 7.5, 8.2, 8.4), (cases[1], 7.8, 7.6, 7.4, 7.6)]:
        _write_fake_run_case(run_root=run_a, case=c, arm_label="Model-Base", overall_score=sa_st, output_tokens=5200)
        _write_fake_run_case(run_root=run_b, case=c, arm_label="Model-V2", overall_score=sb_st, output_tokens=4800)
        _write_fake_active_judge(aj_root=aj_a, case=c, arm_label="Model-Base", overall_score=sa_ac)
        _write_fake_active_judge(
            aj_root=aj_b, case=c, arm_label="Model-V2", overall_score=sb_ac,
            issues=[{
                "severity": "major", "category": "geometry",
                "summary": f"Check /mnt/host_vol/user_a/scene.py leak on {_SYNTH_IP_172} by alice_internal",
                "evidence": f"Observed {fake_sk} in close-up.",
                "shot": "judge_shots/step03_front_feet_closeup.png",
                "root_cause": "Path /home/runner/workspace/bob_dev/code.py caused offset.",
                "fix_hint": f"Use clean relative offset without {_SYNTH_IP_192}.",
            }],
        )

    merged = tmp_path / "merged_active_v2"
    res = subprocess.run(
        [
            sys.executable, str(TEMPLATE_SCRIPT),
            "--arm-dir", f"Model-Base={run_a}", "--arm-dir", f"Model-V2={run_b}",
            "--active-judge-dir", f"Model-Base={aj_a}", "--active-judge-dir", f"Model-V2={aj_b}",
            "--cases", ",".join(c["id"] for c in cases), "--out-dir", str(merged),
        ],
        capture_output=True, text=True, check=True,
    )
    meta = json.loads(res.stdout)
    assert meta["active_judge_overlaid"] == 4
    assert meta["cases"] == 2

    html_txt = Path(meta["report_html"]).read_text(encoding="utf-8")
    data_txt = Path(meta["report_data_json"]).read_text(encoding="utf-8")
    data = json.loads(data_txt)

    assert "Active v2 · 阶段二根因 ✓" in html_txt
    assert "Static 7.5" in html_txt
    assert "+0.9" in html_txt
    assert "裁判自拍证据图" in html_txt
    assert "发现的问题与代码根因" in html_txt
    assert "展开代码根因 &amp; 修复建议 (Stage-2)" in html_txt
    assert "class='issue-shot-btn'" in html_txt
    assert "step04_front_feet_closeup.png" in html_txt
    assert (merged / "report" / "img" / f"{cases[1]['id']}__Model-V2__jshot__step04_front_feet_closeup.png").is_file()

    arm_j = data["cases"][1]["arms"]["Model-V2"]["judge"]
    assert arm_j["judge_mode"] == "agentic_active_v2"
    assert arm_j["static_overall_score"] == 7.6
    assert arm_j["stage1_scores_frozen_verified"] is True
    assert arm_j["issues_found"][0]["shot_img"].endswith("step04_front_feet_closeup.png")
    assert len(data["cases"][1]["arms"]["Model-V2"]["assets"]["judge_shots"]) == 2

    for pat in (r"/mnt/", r"/home/", r"172\.16\.", r"192\.168\.", re.escape(fake_sk), r"(?i)alice_internal", r"(?i)bob_dev"):
        assert not re.search(pat, html_txt), f"Leak {pat!r} in Active v2 HTML"
        assert not re.search(pat, data_txt), f"Leak {pat!r} in Active v2 report_data.json"

    _assert_valid_html_and_js(html_txt, tmp_path)

    inplace_root = tmp_path / "inplace_active"
    rec_in = _write_fake_run_case(run_root=inplace_root, case=cases[0], arm_label="Solo", overall_score=6.0)
    aj_ws = _write_fake_active_judge(aj_root=tmp_path / "tmp_aj_src", case=cases[0], arm_label="Solo", overall_score=8.1)
    ws_dest = Path(rec_in["workspace"])
    (ws_dest / "agentic_judge.json").write_text((aj_ws / "agentic_judge.json").read_text(encoding="utf-8"), encoding="utf-8")
    (ws_dest / "judge_shots").mkdir(exist_ok=True)
    for png in (aj_ws / "judge_shots").glob("*.png"):
        (ws_dest / "judge_shots" / png.name).write_bytes(png.read_bytes())

    html_in = tpl.publish_bench_dashboard(out_dir=inplace_root, cases=[cases[0]], arms=["Solo"], records=[rec_in], pairwise_map={})
    in_txt = html_in.read_text(encoding="utf-8")
    assert "Active v2 · 阶段二根因 ✓" in in_txt
    assert "Static 6.0" in in_txt
    assert "+2.1" in in_txt
