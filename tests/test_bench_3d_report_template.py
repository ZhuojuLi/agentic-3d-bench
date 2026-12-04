from __future__ import annotations

import base64
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys

import pytest

PROJECT = Path(__file__).resolve().parent.parent
SAMPLE_CASES_JSON = PROJECT / "examples" / "sample_bench_cases.json"
TEMPLATE_SCRIPT = PROJECT / "scripts" / "bench_3d_report_template.py"
NODE_BIN = shutil.which("node") or "node"

sys.path.insert(0, str(PROJECT / "scripts"))
import bench_3d_report_template as tpl  # noqa: E402

# Minimal valid 1x1 PNG (transparent/teal pixel)
TINY_PNG_BYTES = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
)


def _load_cases(ids: list[str]) -> list[dict]:
    doc = json.loads(SAMPLE_CASES_JSON.read_text(encoding="utf-8"))
    by_id = {c["id"]: c for c in doc["cases"]}
    return [by_id[cid] for cid in ids]


def _write_fake_run_case(
    *,
    run_root: Path,
    case: dict,
    arm_label: str,
    model: str = "DemoModel-v1",
    status: str = "pass",
    overall_score: float = 8.2,
    output_tokens: int = 4500,
    turns: int = 8,
    read_images: int = 3,
    edits: int = 2,
    elapsed_s: float = 95.4,
    with_orbit: bool = True,
    scene_html: str | None = None,
    verdict_note: str = "Clean geometry, solid grounding, and crisp material contrast.",
    defect_tags: list[str] | None = None,
    extra_render_errors: list[str] | None = None,
    extra_blender_error: str = "",
) -> dict:
    safe_arm = re.sub(r"[^A-Za-z0-9_.-]+", "_", arm_label)
    ws = run_root / "runs" / f"{case['id']}__{safe_arm}"
    rdir = ws / "renders"
    rdir.mkdir(parents=True, exist_ok=True)

    is_js = case["track"] == "threejs"
    ok = status == "pass"
    timed_out = status == "timeout"

    if ok:
        if is_js:
            (rdir / "mid.png").write_bytes(TINY_PNG_BYTES)
            (rdir / "strip.png").write_bytes(TINY_PNG_BYTES)
            if with_orbit:
                (rdir / "orbit.png").write_bytes(TINY_PNG_BYTES)
            default_scene = (
                "<!doctype html><html><head><meta charset='utf-8'><title>Demo</title>"
                '<script type="importmap">{"imports":{"three":"/__three__/build/three.module.js",'
                '"three/addons/":"/__three__/examples/jsm/"}}</script></head>'
                "<body><canvas></canvas><script type='module'>"
                "import * as THREE from 'three'; console.log(THREE.REVISION);"
                "</script></body></html>"
            )
            (ws / "scene.html").write_text(scene_html if scene_html is not None else default_scene, encoding="utf-8")
        else:
            (rdir / "hero.png").write_bytes(TINY_PNG_BYTES)
            (rdir / "views.png").write_bytes(TINY_PNG_BYTES)
            (ws / "scene.py").write_text("import bpy\n", encoding="utf-8")

    if is_js:
        rend = {
            "html_path": f"/mnt/host_vol/user_a/fake_ws/{case['id']}/scene.html",
            "three_version": "0.180.0-local",
            "runtime_clean": ok,
            "errors": extra_render_errors if extra_render_errors is not None else ([] if ok else ["pageerror: WebGL crash"]),
            "has_canvas": ok,
            "canvas_non_empty": ok,
            "pixel_stats": {"fg_ratio": 0.42 if ok else 0.0, "center_std": 28.5 if ok else 0.0, "canvas_non_empty": ok},
            "motion_detected": ok,
            "motion_diff_rms": 6.4 if ok else 0.0,
            "orbit_changed": ok and with_orbit,
            "orbit_diff_rms": 12.1 if (ok and with_orbit) else 0.0,
        }
        judge = {
            "subject_visibility": 9 if ok else 1,
            "geometry_physics": 8 if ok else 1,
            "aesthetic_lighting": 8 if ok else 1,
            "prompt_alignment": 8 if ok else 1,
            "animation_quality": 7 if ok else 1,
            "overall_score": overall_score,
            "hard_defect": not ok,
            "defect_tags": defect_tags if defect_tags is not None else ([] if ok else ["blank_canvas"]),
            "verdict_note": verdict_note,
            "judge_model": "vlm-judge-test",
        }
    else:
        rend = {
            "scene_py": f"/mnt/host_vol/user_a/fake_ws/{case['id']}/scene.py",
            "blender_version": "5.0.0",
            "runtime_clean": ok,
            "exec_ok": ok,
            "error": extra_blender_error if extra_blender_error else ("" if ok else "Traceback: NameError in /mnt/host_vol/user_b/scene.py"),
            "canvas_non_empty": ok,
            "mesh_count": 14 if ok else 0,
            "vertex_count": 6420 if ok else 0,
            "face_count": 5980 if ok else 0,
            "bbox_extents": [1.2, 1.1, 1.5] if ok else None,
            "glb_bytes": 184320 if ok else 0,
            "has_custom_lights": case["tier"] == "L3",
            "used_custom_hero_camera": case["tier"] == "L3",
        }
        judge = {
            "subject_visibility": 9 if ok else 1,
            "geometry_physics": 8 if ok else 1,
            "aesthetic_lighting": 8 if ok else 1,
            "prompt_alignment": 9 if ok else 1,
            "multiview_consistency": 8 if ok else 1,
            "overall_score": overall_score,
            "hard_defect": not ok,
            "defect_tags": defect_tags if defect_tags is not None else ([] if ok else ["exec_fail"]),
            "verdict_note": verdict_note,
            "judge_model": "vlm-judge-test",
        }

    rec = {
        "case_id": case["id"],
        "track": case["track"],
        "tier": case["tier"],
        "category": case["category"],
        "title_zh": case["title_zh"],
        "arm_label": arm_label,
        "model": model,
        "base_url": "http://172.16.9.20:8000",
        "workspace": str(ws),
        "rc": 0 if ok else (-9 if timed_out else 1),
        "timed_out": timed_out,
        "elapsed_s": elapsed_s,
        "telemetry": {
            "turns": turns,
            "tool_calls_total": turns + 2,
            "write_count": 1,
            "edit_count": edits,
            "bash_count": 2,
            "read_count": read_images,
            "read_image_count": read_images,
            "render_runs": 2,
            "did_visual_refinement": bool(read_images >= 1 and edits >= 1),
            "input_tokens": 18000,
            "output_tokens": output_tokens,
            "cache_read_input_tokens": 9000,
            "cache_creation_input_tokens": 400,
        },
        "render": rend,
        "judge": judge,
    }
    (rdir / "render.json").write_text(json.dumps(rend, ensure_ascii=False, indent=2), encoding="utf-8")
    (ws / "judge.json").write_text(json.dumps(judge, ensure_ascii=False, indent=2), encoding="utf-8")
    (ws / "summary.json").write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
    return rec


class _HTMLStructureValidator(HTMLParser):
    VOID_TAGS = {"meta", "link", "img", "input", "br", "hr", "source", "area", "base", "col", "embed", "param", "track", "wbr"}

    def __init__(self) -> None:
        super().__init__()
        self.stack: list[str] = []
        self.errors: list[str] = []
        self.scripts: list[str] = []
        self._in_script = False
        self._buf: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t == "script":
            self._in_script = True
            self._buf = []
        if t not in self.VOID_TAGS:
            self.stack.append(t)

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t == "script" and self._in_script:
            self.scripts.append("".join(self._buf))
            self._in_script = False
        if t in self.VOID_TAGS:
            return
        if not self.stack or self.stack[-1] != t:
            self.errors.append(f"Mismatched closing </{t}> (stack tail={self.stack[-3:]})")
            return
        self.stack.pop()

    def handle_data(self, data: str) -> None:
        if self._in_script:
            self._buf.append(data)


def _assert_valid_html_and_js(html_text: str, tmp_path: Path) -> None:
    assert html_text.lstrip().startswith("<!DOCTYPE html>")
    parser = _HTMLStructureValidator()
    parser.feed(html_text)
    parser.close()
    assert not parser.errors, f"HTML structure errors: {parser.errors}"
    assert not parser.stack, f"Unclosed HTML tags: {parser.stack}"
    assert len(parser.scripts) >= 1
    for idx, js_src in enumerate(parser.scripts):
        js_file = tmp_path / f"extracted_{idx}.js"
        js_file.write_text(js_src, encoding="utf-8")
        res = subprocess.run([NODE_BIN, "--check", str(js_file)], capture_output=True, text=True)
        assert res.returncode == 0, f"JS syntax error in script #{idx}: {res.stderr}"


def test_single_arm_dashboard_and_dropin_compatibility(tmp_path: Path):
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
        out_dir=out_dir,
        cases=cases,
        arms=["Model-Base"],
        records=recs,
        pairwise_map={},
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


def test_two_arm_comparison_with_gsb_and_run_dir_cli(tmp_path: Path):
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
            run_root=run_dir,
            case=c,
            arm_label="Model-Base",
            status="timeout" if s_a <= 1.0 else "pass",
            overall_score=s_a,
            output_tokens=6200,
        )
        _write_fake_run_case(
            run_root=run_dir,
            case=c,
            arm_label="Model-V2",
            status="pass",
            overall_score=s_b,
            output_tokens=4900,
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

    # Simulate moved run directory by rewriting workspace field to a non-existent path
    moved_sp = run_dir / "runs" / f"{cases[0]['id']}__Model-Base" / "summary.json"
    moved_doc = json.loads(moved_sp.read_text(encoding="utf-8"))
    moved_doc["workspace"] = "/mnt/host_vol/user_a/nonexistent_old_location/case0"
    moved_sp.write_text(json.dumps(moved_doc), encoding="utf-8")

    res = subprocess.run(
        [sys.executable, str(TEMPLATE_SCRIPT), "--run-dir", str(run_dir)],
        capture_output=True,
        text=True,
        check=True,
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


def test_arm_dir_multi_run_merge_and_three_arms_cli(tmp_path: Path):
    cases = _load_cases([
        "demo_js_l2_01_kinetic_pendulum_wave",
        "demo_bl_l2_01_brass_tripod_theodolite",
        "demo_js_l3_01_canal_lock_gate_diorama",
    ])
    run_a = tmp_path / "run_base_only"
    run_b = tmp_path / "run_v2_only"
    run_c = tmp_path / "run_v3_only"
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
            sys.executable,
            str(TEMPLATE_SCRIPT),
            "--arm-dir", f"Model-Base={run_a}",
            "--arm-dir", f"Model-V2={run_b}",
            "--pairwise-json", str(pw_path),
            "--title", "Custom Base vs V2 Merge",
            "--out-dir", str(merged_2),
        ],
        capture_output=True,
        text=True,
        check=True,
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
            sys.executable,
            str(TEMPLATE_SCRIPT),
            "--arm-dir", f"Model-Base={run_a}",
            "--arm-dir", f"Model-V2={run_b}",
            "--arm-dir", f"Model-V3={run_c}",
            "--out-dir", str(merged_3),
        ],
        capture_output=True,
        text=True,
        check=True,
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
    sel_cases, sel_arms, sel_recs, _ = tpl.merge_arm_dirs([("Renamed", "Beta", multi_dir)])
    assert sel_arms == ["Renamed"]
    assert len(sel_recs) == 1
    assert sel_recs[0]["judge"]["overall_score"] == 8.0


def test_scene_html_importmap_and_bundle_three(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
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

    # Offline stub Three.js package so bundle_three=True requires zero node_modules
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


def test_strict_public_safe_zero_leak_hygiene(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("BENCH_REDACT_TERMS", "alice_internal,bob_dev,charlie_ops")
    cases = _load_cases(["demo_js_l2_01_kinetic_pendulum_wave", "demo_bl_l2_01_brass_tripod_theodolite"])
    out_dir = tmp_path / "leak_audit"

    # Build synthetic secret tokens at runtime so test source holds zero raw credential literals
    fake_sk_1 = "sk" + "-demosecret1122334455abcd"
    fake_sk_2 = "sk" + "-demolive9988776655443322"
    fake_jwt = "eyJ" + "hbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9"
    fake_api_secret = "DEMOSECRETTOKEN999888"

    toxic_scene = (
        "<!doctype html><html><head><title>Scene</title>"
        f"<!-- generated in /mnt/host_vol/user_a/ws by alice_internal on 172.16.9.20:8000 key={fake_sk_1} -->"
        '<script type="importmap">{"imports":{"three":"https://cdn.jsdelivr.net/npm/three@0.180.0/build/three.module.js",'
        '"three/addons/":"https://cdn.jsdelivr.net/npm/three@0.180.0/examples/jsm/"}}</script></head>'
        "<body><script type='module'>const url = 'https://example.com/data/tex.png';</script></body></html>"
    )
    r0 = _write_fake_run_case(
        run_root=out_dir,
        case=cases[0],
        arm_label="ArmA",
        model="/mnt/host_vol/user_b/models/demo-base",
        scene_html=toxic_scene,
        verdict_note=f"Checked file /home/runner/workspace/mid.png from 172.16.9.20:8000 with Bearer {fake_jwt} and bob_dev notes.",
        defect_tags=["leak_charlie_ops_test", "host_192.168.1.50"],
        extra_render_errors=["Failed to load /mnt/host_vol/user_a/foo.js from 10.20.30.40:8080"],
    )
    r1 = _write_fake_run_case(
        run_root=out_dir,
        case=cases[1],
        arm_label="ArmA",
        status="fail",
        overall_score=1.0,
        verdict_note=f"api_key={fake_api_secret} leaked by alice_internal",
        extra_blender_error=f'File "/mnt/host_vol/user_a/eval/scene.py", line 12: {fake_sk_2}',
    )
    pw = {
        cases[0]["id"]: {
            "verdict": "G",
            "votes": ["G", "G", "G"],
            "reason": "Compared /mnt/host_vol/user_a/a vs 172.16.9.20 (bob_dev baseline).",
        }
    }

    html_p = tpl.publish_bench_dashboard(
        out_dir=out_dir,
        cases=cases,
        arms=["ArmA"],
        records=[r0, r1],
        pairwise_map=pw,
    )

    artifacts = [
        html_p,
        out_dir / "report" / "report_data.json",
        out_dir / "report" / "scenes" / "demo_js_l2_01_kinetic_pendulum_wave__ArmA.html",
    ]
    forbidden_patterns = [
        r"/mnt/",
        r"/home/",
        r"172\.16\.",
        r"192\.168\.",
        r"10\.20\.30\.40",
        re.escape(fake_sk_1),
        re.escape(fake_sk_2),
        re.escape(fake_jwt),
        re.escape(fake_api_secret),
        r"(?i)alice_internal",
        r"(?i)bob_dev",
        r"(?i)charlie_ops",
    ]

    for fp in artifacts:
        content = fp.read_text(encoding="utf-8")
        for pat in forbidden_patterns:
            assert not re.search(pat, content), f"Leak pattern {pat!r} found in {fp.name}"

    scene_content = (out_dir / "report" / "scenes" / "demo_js_l2_01_kinetic_pendulum_wave__ArmA.html").read_text(encoding="utf-8")
    assert "https://cdn.jsdelivr.net/npm/three@0.180.0/build/three.module.js" in scene_content
    assert "https://example.com/data/tex.png" in scene_content


def test_edge_cases_partial_runs_backfill_filters_and_symlink_guard(tmp_path: Path):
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
            sys.executable,
            str(TEMPLATE_SCRIPT),
            "--run-dir", str(run_dir),
            "--out-dir", str(out_filtered),
            "--track", "threejs",
            "--tiers", "L2",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    meta = json.loads(res.stdout)
    assert meta["cases"] == 1
    data = json.loads(Path(meta["report_data_json"]).read_text(encoding="utf-8"))
    assert data["cases"][0]["arms"]["Arm0"]["judge"]["overall_score"] == 7.5
    assert data["cases"][0]["arms"]["Arm0"]["render"]["runtime_clean"] is True

    recs, arms, _ = tpl._load_records_from_run_dir(run_dir)
    recs[0]["judge"]["subject_visibility"] = True  # must not be counted as 1.0
    html_p = tpl.publish_bench_dashboard(
        out_dir=tmp_path / "partial_dash",
        cases=cases,
        arms=["Arm0", "Arm1"],
        records=recs,
        pairwise_map={},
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


def _write_fake_active_judge(
    *,
    aj_root: Path,
    case: dict,
    arm_label: str,
    overall_score: float = 8.4,
    shots: list[str] | None = None,
    issues: list[dict] | None = None,
) -> Path:
    safe_arm = re.sub(r"[^A-Za-z0-9_.-]+", "_", arm_label)
    ws = aj_root / "runs" / f"{case['id']}__{safe_arm}"
    sdir = ws / "judge_shots"
    sdir.mkdir(parents=True, exist_ok=True)
    shot_files = shots or ["step00_hero.png", "step04_front_feet_closeup.png"]
    for fn in shot_files:
        (sdir / fn).write_bytes(TINY_PNG_BYTES)

    issue_list = issues if issues is not None else [
        {
            "severity": "major",
            "category": "geometry",
            "summary": "Fix subtle seam gap along the rear joint.",
            "evidence": "Close-up inspection revealed a small seam gap.",
            "shot": "judge_shots/step03_front_feet_closeup.png",  # deliberate step-prefix typo -> should resolve to step04!
            "root_cause": "Loft loop skipped closing vertex at u=2pi.",
            "fix_hint": "Wrap index modulo N when emitting final ring faces.",
        },
        {
            "severity": "minor",
            "category": "material_lighting",
            "summary": "Soften highlight intensity.",
            "evidence": "Specular peak clips slightly on rim.",
            "shot": "judge_shots/step00_hero.png",
            "root_cause": "Roughness hardcoded to 0.05 with high rim energy.",
            "fix_hint": "Increase roughness to 0.18.",
        },
    ]

    doc = {
        "subject_visibility": 9,
        "geometry_physics": 8,
        "aesthetic_lighting": 8,
        "prompt_alignment": 9,
        ("animation_quality" if case["track"] == "threejs" else "multiview_consistency"): 8,
        "overall_score": overall_score,
        "hard_defect": False,
        "defect_tags": ["rear_seam_gap"],
        "issues_found": issue_list,
        "verdict_note": "Active multi-angle inspection verified grounding and animation.",
        "judge_mode": "agentic_active_v2",
        "judge_model": "vlm-judge-demo",
        "case_id": case["id"],
        "track": case["track"],
        "tier": case["tier"],
        "arm_label": arm_label,
        "total_steps": 4,
        "total_shots": len(shot_files),
        "elapsed_s": 120.5,
        "initial_diagnostics": (
            {"scene_telemetry": {"hook_active": True, "mesh_count": 42, "material_features": {"canvas_texture_count": 3}}}
            if case["track"] == "threejs"
            else {"contact_method": "bvh_mesh_surface", "floating_part_count": 0, "total_parts_checked": 18, "denoising_enabled": True, "judge_lit": False, "light_inventory": [{"type": "AREA"}], "material_node_summary": {"material_count": 5}}
        ),
        "inspection_log": [
            {"step": 0, "tool": "initial_overview", "reason": "Overview capture", "params": {}, "shots": [f"judge_shots/{shot_files[0]}"]},
            {"step": 4, "tool": "inspect_threejs" if case["track"] == "threejs" else "inspect_blender", "reason": "Close-up joint check", "params": {"actions": [{"type": "set_camera"}]}, "shots": [f"judge_shots/{shot_files[-1]}"]},
        ],
        "root_cause_diagnosis": {
            "ran": True,
            "comments_stripped": True,
            "issues_total": len(issue_list),
            "issues_diagnosed": len(issue_list),
            "stage1_scores_frozen_verified": True,
            "error": "",
        },
    }
    (ws / "agentic_judge.json").write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    return ws


def test_active_judge_v2_overlay_auto_detect_and_zero_leak(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("BENCH_REDACT_TERMS", "alice_internal,bob_dev")
    cases = _load_cases([
        "demo_js_l3_01_canal_lock_gate_diorama",
        "demo_bl_l3_01_autumn_teahouse_veranda",
    ])
    run_a = tmp_path / "run_base"
    run_b = tmp_path / "run_v2"
    aj_a = tmp_path / "aj_base"
    aj_b = tmp_path / "aj_v2"

    fake_sk = "sk" + "-demosecretkey9988776655"

    for c, sa_st, sb_st, sa_ac, sb_ac in [
        (cases[0], 8.4, 7.5, 8.2, 8.4),
        (cases[1], 7.8, 7.6, 7.4, 7.6),
    ]:
        _write_fake_run_case(run_root=run_a, case=c, arm_label="Model-Base", overall_score=sa_st, output_tokens=5200)
        _write_fake_run_case(run_root=run_b, case=c, arm_label="Model-V2", overall_score=sb_st, output_tokens=4800)
        _write_fake_active_judge(aj_root=aj_a, case=c, arm_label="Model-Base", overall_score=sa_ac)
        _write_fake_active_judge(
            aj_root=aj_b,
            case=c,
            arm_label="Model-V2",
            overall_score=sb_ac,
            issues=[
                {
                    "severity": "major",
                    "category": "geometry",
                    "summary": "Check /mnt/host_vol/user_a/scene.py leak on 172.16.9.20 by alice_internal",
                    "evidence": f"Observed {fake_sk} in close-up.",
                    "shot": "judge_shots/step03_front_feet_closeup.png",
                    "root_cause": "Path /home/runner/workspace/bob_dev/code.py caused offset.",
                    "fix_hint": "Use clean relative offset without 192.168.1.50.",
                }
            ],
        )

    merged = tmp_path / "merged_active_v2"
    res = subprocess.run(
        [
            sys.executable,
            str(TEMPLATE_SCRIPT),
            "--arm-dir", f"Model-Base={run_a}",
            "--arm-dir", f"Model-V2={run_b}",
            "--active-judge-dir", f"Model-Base={aj_a}",
            "--active-judge-dir", f"Model-V2={aj_b}",
            "--cases", ",".join(c["id"] for c in cases),
            "--out-dir", str(merged),
        ],
        capture_output=True,
        text=True,
        check=True,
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

    # Automatic in-place ws/agentic_judge.json detection without --active-judge-dir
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
