from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import pytest

PROJECT = Path(__file__).resolve().parent.parent
SAMPLE_CASES_JSON = PROJECT / "examples" / "sample_bench_cases.json"
sys.path.insert(0, str(PROJECT / "scripts"))

import agentic_3d_judge as aj  # noqa: E402

TINY_PNG = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
    b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc`\x00\x00\x00"
    b"\x02\x00\x01H\xaf\xa4q\x00\x00\x00\x00IEND\xaeB`\x82"
)


def test_resolve_judge_config_env_vars(monkeypatch: pytest.MonkeyPatch) -> None:
    for k in (
        "JUDGE_BASE_URL", "JUDGE_API_KEY", "JUDGE_MODEL",
        "ANIM3D_BASE_URL", "ANIM3D_API_KEY", "ANIM3D_MODEL",
        "OPENAI_BASE_URL", "OPENAI_API_KEY", "OPENAI_MODEL",
        "KIMI_BASE_URL", "KIMI_API_KEY", "KIMI_MODEL",
        "DEEPSEEK_BASE_URL", "DEEPSEEK_API_KEY", "DEEPSEEK_MODEL",
    ):
        monkeypatch.delenv(k, raising=False)

    monkeypatch.setenv("JUDGE_BASE_URL", "https://api.example.invalid/v1/")
    monkeypatch.setenv("JUDGE_API_KEY", "demo-token-value")
    monkeypatch.setenv("JUDGE_MODEL", "vlm-judge-custom")
    cfg = aj.resolve_judge_config("default")
    assert cfg == {
        "provider": "default",
        "base_url": "https://api.example.invalid/v1",
        "api_key": "demo-token-value",
        "model": "vlm-judge-custom",
    }

    monkeypatch.delenv("JUDGE_BASE_URL")
    monkeypatch.delenv("JUDGE_API_KEY")
    monkeypatch.delenv("JUDGE_MODEL")
    monkeypatch.setenv("ANIM3D_BASE_URL", "https://compat.example.invalid/v1")
    monkeypatch.setenv("ANIM3D_API_KEY", "compat-key")
    monkeypatch.setenv("ANIM3D_MODEL", "kimi-vlm")
    cfg2 = aj.resolve_judge_config("kimi")
    assert cfg2["base_url"] == "https://compat.example.invalid/v1"
    assert cfg2["model"] == "kimi-vlm"


def test_docker_sandbox_command_hardening_threejs_and_blender(tmp_path: Path) -> None:
    scene_html = tmp_path / "run_js" / "scene.html"
    scene_html.parent.mkdir(parents=True)
    scene_html.write_text("<html></html>", encoding="utf-8")
    (scene_html.parent / "summary.json").write_text('{"model": "SecretModel"}', encoding="utf-8")

    shots_dir = tmp_path / "judge_shots"
    shots_dir.mkdir()

    js_cmd = aj.build_judge_sandbox_cmd(
        container_name="bench3d-judge-unitjs",
        image="bench-3d-sandbox:local",
        track="threejs",
        artifact_path=scene_html,
        artifact_container_name="scene.html",
        out_dir=shots_dir,
        inner_cmd=["/opt/node/bin/node", "/opt/bench/scripts/judge_inspect_threejs.cjs", "/artifact/scene.html", "/judge_out"],
    )

    assert js_cmd[:5] == ["docker", "run", "--rm", "--init", "--pull"]
    assert js_cmd[js_cmd.index("--pull") + 1] == "never"
    assert js_cmd[js_cmd.index("--network") + 1] == "none"
    assert "--read-only" in js_cmd
    assert js_cmd[js_cmd.index("--cap-drop") + 1] == "ALL"
    assert js_cmd[js_cmd.index("--security-opt") + 1] == "no-new-privileges:true"
    assert js_cmd[js_cmd.index("--user") + 1] == f"{os.getuid()}:{os.getgid()}"
    assert js_cmd[js_cmd.index("--pids-limit") + 1] == "512"
    assert js_cmd[js_cmd.index("--memory") + 1] == "16g"
    assert js_cmd[js_cmd.index("--shm-size") + 1] == "1g"

    vols = [js_cmd[i + 1] for i, tok in enumerate(js_cmd) if tok == "-v"]
    rw_vols = [v for v in vols if v.endswith(":rw")]
    assert rw_vols == [f"{shots_dir.resolve()}:/judge_out:rw"]
    ro_vols = [v for v in vols if v.endswith(":ro")]
    assert len(ro_vols) == len(vols) - 1
    assert f"{scene_html.resolve()}:/artifact/scene.html:ro" in ro_vols
    assert not any(v.startswith(f"{scene_html.parent.resolve()}:") for v in vols)
    assert not any(".env" in v for v in vols)
    assert any(":/opt/bench/node_modules:ro" in v for v in ro_vols)
    assert any(":/opt/ms-playwright:ro" in v for v in ro_vols)
    assert any(":/opt/bench/scripts/judge_inspect_threejs.cjs:ro" in v for v in ro_vols)

    envs = [js_cmd[i + 1] for i, tok in enumerate(js_cmd) if tok == "-e"]
    assert "BENCH_DOCKER_SANDBOX=1" in envs
    assert "OMP_NUM_THREADS=8" in envs
    assert "OPENBLAS_NUM_THREADS=8" in envs
    assert "MKL_NUM_THREADS=8" in envs
    assert "NUMEXPR_NUM_THREADS=8" in envs

    scene_glb = tmp_path / "run_bl" / "renders" / "scene.glb"
    scene_glb.parent.mkdir(parents=True)
    scene_glb.write_bytes(b"glTF")

    bl_cmd = aj.build_judge_sandbox_cmd(
        container_name="bench3d-judge-unitbl",
        image="bench-3d-sandbox:local",
        track="blender",
        artifact_path=scene_glb,
        artifact_container_name="scene.glb",
        out_dir=shots_dir,
        blender_bin="/opt/tools/blender-5.0/blender",
        inner_cmd=["/opt/blender/blender", "--background", "--factory-startup", "--threads", "8"],
    )
    assert bl_cmd[bl_cmd.index("--network") + 1] == "none"
    assert "--read-only" in bl_cmd
    bl_vols = [bl_cmd[i + 1] for i, tok in enumerate(bl_cmd) if tok == "-v"]
    assert [v for v in bl_vols if v.endswith(":rw")] == [f"{shots_dir.resolve()}:/judge_out:rw"]
    assert f"{scene_glb.resolve()}:/artifact/scene.glb:ro" in bl_vols
    assert any(":/opt/blender:ro" in v for v in bl_vols)
    assert any(":/opt/bench/scripts/judge_inspect_blender.py:ro" in v for v in bl_vols)
    assert not any("/opt/ms-playwright" in v for v in bl_vols)
    assert not any(".env" in v for v in bl_vols)

    cjs_src = (PROJECT / "scripts" / "judge_inspect_threejs.cjs").read_text(encoding="utf-8")
    assert "BENCH_DOCKER_SANDBOX" in cjs_src and "--no-sandbox" in cjs_src
    assert "'-threads', '2'" in cjs_src
    assert "'-filter_threads', '2'" in cjs_src


def _make_fake_pairwise_vlm(seen_messages: list[str]) -> Any:
    call_count = 0

    def fake_vlm_chat(
        cfg: dict[str, str],
        messages: list[dict[str, Any]],
        *,
        tools: Any = None,
        max_tokens: int = 16384,
        temperature: float = 0.1,
    ) -> dict[str, Any]:
        del cfg, tools, max_tokens, temperature
        nonlocal call_count
        call_count += 1
        seen_messages.append(json.dumps(messages, ensure_ascii=False))
        if call_count == 1:
            return {
                "ok": True,
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "content": "",
                    "reasoning_content": "Let's inspect the rear view of both candidates.",
                    "tool_calls": [
                        {
                            "id": f"tc_{slot.lower()}",
                            "type": "function",
                            "function": {
                                "name": "inspect_threejs",
                                "arguments": json.dumps({
                                    "candidate": slot,
                                    "reason": f"check rear of {slot}",
                                    "actions": [{"type": "orbit", "dx": 300, "dy": 0}],
                                }),
                            },
                        }
                        for slot in ("A", "B")
                    ],
                },
            }
        return {
            "ok": True,
            "finish_reason": "stop",
            "message": {
                "role": "assistant",
                "content": json.dumps({
                    "winner": "A", "margin": "clear",
                    "candidate_a_score": 8.4, "candidate_b_score": 6.5,
                    "candidate_a_defects": [], "candidate_b_defects": ["floating_base"],
                    "reason": "Candidate A is solidly grounded from the rear view while Candidate B floats.",
                }),
            },
        }

    return fake_vlm_chat


def test_blind_pairwise_anonymization_and_unblinding(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    s1 = aj.assign_blind_slots("demo_js_l2_01_kinetic_pendulum_wave", "ModelAlpha", "ModelBeta", seed=42)
    s2 = aj.assign_blind_slots("demo_js_l2_01_kinetic_pendulum_wave", "ModelAlpha", "ModelBeta", seed=42)
    assert s1 == s2
    swaps = [aj.assign_blind_slots(f"case_{i:02d}", "Alpha", "Beta", seed=42)["swapped"] for i in range(32)]
    assert 6 <= sum(swaps) <= 26

    assert aj.unblind_pairwise_verdict("A", False, "ArmA", "ArmB") == {"winner_arm": "ArmA", "verdict": "B"}
    assert aj.unblind_pairwise_verdict("B", False, "ArmA", "ArmB") == {"winner_arm": "ArmB", "verdict": "G"}
    assert aj.unblind_pairwise_verdict("A", True, "ArmA", "ArmB") == {"winner_arm": "ArmB", "verdict": "G"}
    assert aj.unblind_pairwise_verdict("B", True, "ArmA", "ArmB") == {"winner_arm": "ArmA", "verdict": "B"}
    assert aj.unblind_pairwise_verdict("TIE", True, "ArmA", "ArmB") == {"winner_arm": "TIE", "verdict": "S"}

    lbl, src, p = aj.parse_arm_dir_spec("Cand:RawArm=/tmp/foo")
    assert lbl == "Cand" and src == "RawArm" and p == Path("/tmp/foo").resolve()
    lbl2, src2, _ = aj.parse_arm_dir_spec("Base=/tmp/bar")
    assert lbl2 == "Base" and src2 is None

    art_a_html = tmp_path / "SecretModelAlpha_dir" / "scene.html"
    art_b_html = tmp_path / "SecretModelBeta_dir" / "scene.html"
    art_a_html.parent.mkdir(parents=True)
    art_b_html.parent.mkdir(parents=True)
    art_a_html.write_text("<!-- SecretModelAlpha comment --><html></html>", encoding="utf-8")
    art_b_html.write_text("<!-- SecretModelBeta comment --><html></html>", encoding="utf-8")

    def fake_js_inspector(*, artifact_html: Path, shots_dir: Path, actions: list[dict[str, Any]], shot_prefix: str, **kwargs: Any) -> dict[str, Any]:
        del artifact_html, kwargs
        fn = f"{shot_prefix}_shot.png"
        (shots_dir / fn).write_bytes(TINY_PNG)
        return {
            "inspector": "threejs_active_v2", "runtime_clean": True, "has_canvas": True, "canvas_non_empty": True,
            "pixel_stats": {"center_std": 25.0, "fg_ratio": 0.4, "edge_p95": 20.0, "mean_lum": 80.0, "canvas_non_empty": True},
            "pixel_diff_rms": 12.5, "console_errors": [], "page_errors": [], "action_errors": [], "interactive_controls": [],
            "shots": [{"name": "shot", "filename": fn, "action_type": actions[0]["type"], "t_sec": 1.0, "canvas_non_empty": True, "pixel_diff_rms": 12.5}],
        }

    seen_messages: list[str] = []
    monkeypatch.setattr(aj, "run_threejs_inspector", fake_js_inspector)
    monkeypatch.setattr(aj, "call_vlm_chat", _make_fake_pairwise_vlm(seen_messages))

    case = {
        "id": "demo_js_l2_01_kinetic_pendulum_wave", "track": "threejs", "tier": "L2",
        "category": "complex_multipart", "prompt": "Build a precision kinetic pendulum wave apparatus.",
        "checklist": ["Grounded gantry", "Smooth phase motion"],
    }
    art_a = {"case_id": case["id"], "track": "threejs", "tier": "L2", "arm_label": "SecretModelAlpha", "scene_html": art_a_html, "scene_glb": None, "scene_py": None}
    art_b = {"case_id": case["id"], "track": "threejs", "tier": "L2", "arm_label": "SecretModelBeta", "scene_html": art_b_html, "scene_glb": None, "scene_py": None}

    res = aj.judge_pairwise_artifacts(
        cfg={"provider": "default", "base_url": "http://example.invalid", "api_key": "k", "model": "vlm-judge-demo"},
        case=case, arm_a_label="SecretModelAlpha", art_a=art_a, arm_b_label="SecretModelBeta", art_b=art_b,
        out_case_dir=tmp_path / "audit_out" / "cases" / case["id"], seed=42, max_steps=4,
    )
    joined_prompt = "\n".join(seen_messages)
    assert "SecretModelAlpha" not in joined_prompt
    assert "SecretModelBeta" not in joined_prompt
    assert str(tmp_path) not in joined_prompt
    assert "<!-- SecretModel" not in joined_prompt
    assert res["total_steps"] == 1
    assert res["total_shots"] == 4
    expected_unblind = aj.unblind_pairwise_verdict("A", res["swapped"], "SecretModelAlpha", "SecretModelBeta")
    assert res["winner_arm"] == expected_unblind["winner_arm"]
    assert res["verdict"] == expected_unblind["verdict"]


def test_vlm_empty_content_retry_and_verdict_parsers(monkeypatch: pytest.MonkeyPatch) -> None:
    sent_payloads: list[dict[str, Any]] = []

    class _FakeResp:
        def __init__(self, body: dict[str, Any]) -> None:
            self._raw = json.dumps(body).encode("utf-8")

        def read(self) -> bytes:
            return self._raw

        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *args: Any) -> bool:
            return False

    class _FakeOpener:
        def open(self, req: Any, timeout: int = 240) -> _FakeResp:
            del timeout
            payload = json.loads(req.data.decode("utf-8"))
            sent_payloads.append(payload)
            if len(sent_payloads) == 1:
                return _FakeResp({"choices": [{"finish_reason": "length", "message": {"content": "", "reasoning_content": "thinking..."}}]})
            return _FakeResp({"choices": [{"finish_reason": "stop", "message": {"content": '{"overall_score": 8.2}', "reasoning_content": "done"}}]})

    monkeypatch.setattr(aj.urllib.request, "build_opener", lambda *a, **kw: _FakeOpener())
    monkeypatch.setattr(aj.time, "sleep", lambda *a, **kw: None)

    resp = aj.call_vlm_chat(
        {"provider": "default", "base_url": "http://example.invalid", "api_key": "k", "model": "vlm-judge-demo"},
        [{"role": "user", "content": "hi"}],
        max_tokens=12000,
    )
    assert resp["ok"] is True
    assert sent_payloads[0]["max_tokens"] == 12000
    assert sent_payloads[1]["max_tokens"] == 16384

    js_v = aj.parse_single_verdict(
        '```json\n{"subject_visibility": 9, "geometry_physics": 8, "aesthetic_lighting": 7, "prompt_alignment": 8, "animation_quality": 9, "overall_score": 8.2, "hard_defect": false, "defect_tags": ["minor_glare"], "issues_found": [{"severity": "minor", "category": "material_lighting", "summary": "Specular glare on cap", "evidence": "Hotspot visible in closeup", "shot": "step01_closeup.png"}], "verdict_note": "Clean."}\n```',
        "threejs",
    )
    assert js_v is not None and js_v["animation_quality"] == 9 and js_v["overall_score"] == 8.2
    assert len(js_v["issues_found"]) == 1
    assert js_v["issues_found"][0]["shot"] == "judge_shots/step01_closeup.png"
    assert js_v["issues_found"][0]["severity"] == "minor"

    bl_v = aj.parse_single_verdict(
        '{"subject_visibility": 11, "geometry_physics": 7, "aesthetic_lighting": 6, "prompt_alignment": 8, "multiview_consistency": 8, "overall_score": 7.6, "hard_defect": false, "defect_tags": [], "issues_found": [{"severity": "high", "category": "grounding", "summary": "Slight leg gap", "evidence": "2cm gap in ground view", "shot": "judge_shots/step01_ground.png"}], "verdict_note": "Good rear."}',
        "blender",
    )
    assert bl_v is not None and bl_v["subject_visibility"] == 10 and bl_v["multiview_consistency"] == 8
    assert bl_v["issues_found"][0]["severity"] == "major"
    assert aj.parse_single_verdict("not json at all", "threejs") is None
    pw_v = aj.parse_pairwise_verdict('{"winner": "b", "margin": "slight", "reason": "B has cleaner joints."}')
    assert pw_v is not None and pw_v["winner_slot"] == "B"


def test_single_arm_tool_loop_and_max_steps_budget(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    scene_glb = tmp_path / "renders" / "scene.glb"
    scene_glb.parent.mkdir(parents=True)
    scene_glb.write_bytes(b"glTF")

    def fake_bl_inspector(*, shots_dir: Path, views: list[dict[str, Any]], shot_prefix: str, source: str, **kwargs: Any) -> dict[str, Any]:
        del kwargs
        shots = []
        for i, v in enumerate(views):
            fn = f"{shot_prefix}_{v.get('name', i)}.png"
            (shots_dir / fn).write_bytes(TINY_PNG)
            shots.append({
                "name": v.get("name", f"v{i}"), "filename": fn,
                "azimuth_deg": v.get("azimuth_deg", 40), "elevation_deg": v.get("elevation_deg", 22),
                "distance_scale": v.get("distance_scale", 1.0), "target_offset": v.get("target_offset", [0, 0, 0]),
                "mean_lum": 120.0, "center_std": 30.0, "canvas_non_empty": True,
            })
        return {
            "inspector": "blender_active_v2", "source": source, "runtime_clean": True, "canvas_non_empty": True,
            "mesh_count": 10, "vertex_count": 2400, "face_count": 2100,
            "bbox_min": [-0.3, -0.3, 0.0], "bbox_max": [0.3, 0.3, 0.9],
            "bbox_extents": [0.6, 0.6, 0.9], "subject_bbox_extents": [0.6, 0.6, 0.9],
            "min_z_ground_gap": 0.0, "ground_plane_detected": False,
            "total_parts_checked": 10, "grounded_part_count": 10, "floating_part_count": 0,
            "has_floating_parts": False, "floating_parts": [], "shots": shots,
        }

    seen_tools_flag: list[bool] = []

    def fake_chat_loop(
        cfg: dict[str, str], messages: list[dict[str, Any]], *, tools: Any = None, max_tokens: int = 16384, temperature: float = 0.1
    ) -> dict[str, Any]:
        del cfg, max_tokens, temperature
        seen_tools_flag.append(bool(tools))
        if len(seen_tools_flag) == 1:
            return {
                "ok": True,
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant", "content": "", "reasoning_content": "Check ground contact and rear.",
                    "tool_calls": [{
                        "id": "bl_tc_1", "type": "function",
                        "function": {
                            "name": "inspect_blender",
                            "arguments": json.dumps({
                                "reason": "check ground contact and rear", "source": "glb",
                                "views": [
                                    {"name": "ground_5deg", "azimuth_deg": 40, "elevation_deg": 5, "distance_scale": 0.8},
                                    {"name": "rear_180", "azimuth_deg": 180, "elevation_deg": 20, "distance_scale": 1.0},
                                ],
                            }),
                        },
                    }],
                },
            }
        assert tools is None
        asst_msgs = [m for m in messages if m.get("role") == "assistant"]
        assert asst_msgs[0].get("reasoning_content") == "Check ground contact and rear."
        tool_msgs = [m for m in messages if m.get("role") == "tool"]
        assert len(tool_msgs) == 1 and tool_msgs[0]["tool_call_id"] == "bl_tc_1"
        return {
            "ok": True,
            "finish_reason": "stop",
            "message": {
                "role": "assistant",
                "content": json.dumps({
                    "subject_visibility": 9, "geometry_physics": 8, "aesthetic_lighting": 7,
                    "prompt_alignment": 8, "multiview_consistency": 9, "overall_score": 8.1,
                    "hard_defect": False, "defect_tags": [],
                    "issues_found": [{
                        "severity": "minor", "category": "material_lighting",
                        "summary": "Slight noise in grain", "evidence": "Visible in rear view",
                        "shot": "judge_shots/step01_rear_180.png",
                    }],
                    "verdict_note": "Ground-level and rear views confirm flush contact and consistent proportions.",
                }),
            },
        }

    monkeypatch.setattr(aj, "run_blender_inspector", fake_bl_inspector)
    monkeypatch.setattr(aj, "call_vlm_chat", fake_chat_loop)

    case = {
        "id": "demo_bl_l2_01_brass_tripod_theodolite", "track": "blender", "tier": "L2",
        "category": "complex_multipart", "prompt": "Build a brass tripod surveying theodolite.",
        "checklist": ["Three tripod legs", "Grounded at z=0"],
    }
    art = {"case_id": case["id"], "track": "blender", "tier": "L2", "arm_label": "TestArm", "scene_html": None, "scene_glb": scene_glb, "scene_py": None}
    res = aj.judge_single_artifact(
        cfg={"provider": "default", "base_url": "http://example.invalid", "api_key": "k", "model": "vlm-judge-demo"},
        case=case, artifact=art, out_case_dir=tmp_path / "out_bl", max_steps=2,
    )
    assert seen_tools_flag == [True, False]
    assert res["overall_score"] == 8.1
    assert res["total_steps"] == 1
    assert res["total_shots"] == 3
    assert len(res["issues_found"]) == 1
    assert res["issues_found"][0]["shot"] == "judge_shots/step01_rear_180.png"
    assert len(res["inspection_log"]) == 2
    assert all(p.startswith("judge_shots/") for entry in res["inspection_log"] for p in entry["shots"])
    assert str(tmp_path) not in json.dumps(res)


def test_sanitize_no_host_paths_and_symlink_rejection(tmp_path: Path) -> None:
    dirty = {"err": "failed at /mnt/host_vol/user_a/project/file.py and /home/runner/workspace/.env"}
    clean = aj.sanitize_no_host_paths(dirty)
    assert "/mnt/" not in clean["err"]
    assert "/home/" not in clean["err"]

    real_d = tmp_path / "real"
    real_d.mkdir()
    link_d = tmp_path / "link"
    link_d.symlink_to(real_d)
    with pytest.raises(ValueError, match="symlink"):
        aj.reject_symlink_chain(link_d / "nested")
