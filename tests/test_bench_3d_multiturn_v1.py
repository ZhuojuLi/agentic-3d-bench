from __future__ import annotations

import hashlib
import inspect
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

_SYNTH_IP_10 = ".".join(["10", "0", "0", "10"])

PROJECT = Path(__file__).resolve().parent.parent
EXAMPLES_DIR = PROJECT / "examples"
SAMPLE_CASES_JSON = EXAMPLES_DIR / "sample_bench_cases.json"
SAMPLE_FORBIDDEN_JSON = EXAMPLES_DIR / "sample_forbidden_keys.json"

sys.path.insert(0, str(PROJECT / "scripts"))
import run_bench_3d_multiturn as runner  # noqa: E402


def _norm_text(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def test_sample_bench_cases_and_forbidden_keys_integrity() -> None:
    cases_doc = json.loads(SAMPLE_CASES_JSON.read_text(encoding="utf-8"))
    cases = cases_doc["cases"]
    assert len(cases) == 4
    assert len({c["id"] for c in cases}) == 4
    assert len({c["title_zh"] for c in cases}) == 4

    for track in ("threejs", "blender"):
        sub = [c for c in cases if c["track"] == track]
        assert len(sub) == 2
        assert {c["tier"] for c in sub} == {"L2", "L3"}
        for c in sub:
            assert len(c["prompt"]) >= 120
            assert len(c["checklist"]) >= 3
            assert c["recommended_max_turns"] >= 12
            assert c["recommended_timeout_s"] >= 420

    fkeys = json.loads(SAMPLE_FORBIDDEN_JSON.read_text(encoding="utf-8"))
    assert fkeys["do_not_train"] is True
    assert fkeys["case_count"] == 4
    assert fkeys["unique_key_count"] >= 8
    fk_by_id = {c["id"]: set(c["keys"]) for c in fkeys["cases"]}
    for c in cases:
        pr = c["prompt"].strip()
        assert c["id"] in fk_by_id
        assert _sha256_text(pr) in fk_by_id[c["id"]]
        assert _sha256_text(_norm_text(pr)) in fk_by_id[c["id"]]


def test_stream_telemetry_and_dashboard_generation(tmp_path: Path) -> None:
    stream_p = tmp_path / "stream.jsonl"
    events = [
        {"type": "assistant", "message": {"content": [{"type": "tool_use", "name": "Write", "input": {"file_path": "scene.html"}}]}},
        {"type": "assistant", "message": {"content": [{"type": "tool_use", "name": "Bash", "input": {"command": "./render.sh"}}]}},
        {"type": "assistant", "message": {"content": [{"type": "tool_use", "name": "Read", "input": {"file_path": "renders/mid.png"}}]}},
        {"type": "assistant", "message": {"content": [{"type": "tool_use", "name": "Edit", "input": {"file_path": "scene.html"}}]}},
        {
            "type": "result",
            "is_error": False,
            "subtype": "success",
            "num_turns": 5,
            "usage": {"input_tokens": 12000, "output_tokens": 4500, "cache_read_input_tokens": 8000, "cache_creation_input_tokens": 500},
        },
    ]
    stream_p.write_text("\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8")
    t = runner.parse_claude_stream_telemetry(stream_p)
    assert t["turns"] == 5
    assert t["write_count"] == 1
    assert t["edit_count"] == 1
    assert t["read_image_count"] == 1
    assert t["render_runs"] == 1
    assert t["did_visual_refinement"] is True
    assert t["output_tokens"] == 4500

    out_dir = tmp_path / "run_out"
    case = json.loads(SAMPLE_CASES_JSON.read_text(encoding="utf-8"))["cases"][0]
    ws = out_dir / "runs" / f"{case['id']}__Base"
    (ws / "renders").mkdir(parents=True)
    recs = [{
        "case_id": case["id"],
        "track": case["track"],
        "tier": case["tier"],
        "category": case["category"],
        "title_zh": case["title_zh"],
        "arm_label": "Base",
        "model": "DemoModel-v1",
        "workspace": str(ws),
        "elapsed_s": 42.5,
        "telemetry": t,
        "render": {"runtime_clean": True, "canvas_non_empty": True},
        "judge": {"overall_score": 8.4, "verdict_note": "Clean harmonic pendulum wave geometry."},
    }]
    html_p = runner.publish_html_dashboard(out_dir=out_dir, cases=[case], arms=["Base"], records=recs, pairwise_map={})
    txt = html_p.read_text(encoding="utf-8")
    assert "Bench-3D-Multiturn v1" in txt
    assert "4,500 tok" in txt
    assert "8.4" in txt
    assert (out_dir / "report" / "report_data.json").is_file()

    # Deduplicate assistant stream blocks by message.id when timed out (no result event)
    timeout_stream = tmp_path / "timeout_stream.jsonl"
    timeout_events = [
        {"type": "assistant", "message": {"id": "msg-1", "content": [{"type": "thinking", "thinking": "plan"}]}},
        {"type": "assistant", "message": {"id": "msg-1", "content": [{"type": "tool_use", "name": "Write", "input": {"file_path": "scene.html"}}]}},
        {"type": "assistant", "message": {"id": "msg-2", "content": [{"type": "thinking", "thinking": "run"}]}},
        {"type": "assistant", "message": {"id": "msg-2", "content": [{"type": "text", "text": "rendering"}]}},
        {"type": "assistant", "message": {"id": "msg-2", "content": [{"type": "tool_use", "name": "Bash", "input": {"command": "./render.sh"}}]}},
    ]
    timeout_stream.write_text("\n".join(json.dumps(e) for e in timeout_events) + "\n", encoding="utf-8")
    tt = runner.parse_claude_stream_telemetry(timeout_stream)
    assert tt["turns"] == 2
    assert tt["write_count"] == 1
    assert tt["render_runs"] == 1


def test_runner_dry_run_cli(tmp_path: Path) -> None:
    cmd = [
        sys.executable,
        str(PROJECT / "scripts" / "run_bench_3d_multiturn.py"),
        "--cases-json", str(SAMPLE_CASES_JSON),
        "--track", "both",
        "--tiers", "L1,L2,L3,L4",
        "--arm", "Arm-Base=model-base@http://127.0.0.1:8001",
        "--arm", "Arm-Cand=model-v2@http://127.0.0.1:8002",
        "--out-dir", str(tmp_path / "dry"),
        "--dry-run",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    doc = json.loads(res.stdout)
    assert doc["dry_run"] is True
    assert doc["selected_cases"] == 4
    assert doc["total_jobs"] == 8


def test_docker_sandbox_command_hardening_and_dry_run(tmp_path: Path) -> None:
    assert runner.resolve_sandbox_network("http://127.0.0.1:8001", "auto") == "host"
    assert runner.resolve_sandbox_network("http://localhost:8001", "auto") == "host"
    assert runner.resolve_sandbox_network(f"http://{_SYNTH_IP_10}:8000", "auto") == "bridge"
    assert runner.resolve_sandbox_network(f"http://{_SYNTH_IP_10}:8000", "host") == "host"

    ws = tmp_path / "case_ws"
    ws.mkdir()
    js_cmd = runner.build_docker_sandbox_cmd(
        container_name="bench3d-testjs",
        image="bench-3d-sandbox:local",
        network_mode="bridge",
        ws=ws,
        track="threejs",
        blender_bin=runner.DEFAULT_BLENDER_BIN,
        env_vars={"HOME": "/home/sandbox", "BENCH_DOCKER_SANDBOX": "1"},
        inner_cmd=["/opt/node/bin/claude", "--version"],
    )
    assert "--read-only" in js_cmd
    assert "--cap-drop" in js_cmd and js_cmd[js_cmd.index("--cap-drop") + 1] == "ALL"
    assert "--pull" in js_cmd and js_cmd[js_cmd.index("--pull") + 1] == "never"
    assert "--security-opt" in js_cmd and "no-new-privileges:true" in js_cmd
    vols = [js_cmd[i + 1] for i, tok in enumerate(js_cmd) if tok == "-v"]
    rw_vols = [v for v in vols if v.endswith(":rw")]
    assert rw_vols == [f"{ws.resolve()}:/workspace:rw"]
    assert all(v.endswith(":ro") for v in vols if not v.endswith(":rw"))
    assert not any(".env" in v for v in vols)
    assert any(":/opt/bench/node_modules:ro" in v for v in vols)
    assert any(":/opt/ms-playwright:ro" in v for v in vols)

    bl_cmd = runner.build_docker_sandbox_cmd(
        container_name="bench3d-testbl",
        image="bench-3d-sandbox:local",
        network_mode="bridge",
        ws=ws,
        track="blender",
        blender_bin="/opt/tools/blender-5.0/blender",
        env_vars={"HOME": "/home/sandbox"},
        inner_cmd=["/bin/bash", "/workspace/render.sh"],
    )
    bl_vols = [bl_cmd[i + 1] for i, tok in enumerate(bl_cmd) if tok == "-v"]
    assert any(":/opt/blender:ro" in v for v in bl_vols)
    assert not any("/opt/ms-playwright" in v for v in bl_vols)

    res = subprocess.run(
        [
            sys.executable,
            str(PROJECT / "scripts" / "run_bench_3d_multiturn.py"),
            "--cases-json", str(SAMPLE_CASES_JSON),
            "--cases", "demo_js_l2_01_kinetic_pendulum_wave,demo_bl_l2_01_brass_tripod_theodolite",
            "--arm", f"Agent-V2=vlm-3d-coder@http://{_SYNTH_IP_10}:8000",
            "--effort", "high",
            "--sandbox", "docker",
            "--out-dir", str(tmp_path / "dry_docker"),
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    doc = json.loads(res.stdout)
    assert doc["sandbox"] == "docker"
    assert doc["selected_cases"] == 2
    for job in doc["sample_jobs"]:
        assert job["sandbox"] == "docker"
        assert job["sandbox_network"] == "bridge"
        assert job["cmd_preview"][0] == "docker"
        assert "--read-only" in job["cmd_preview"]
        assert "BENCH_DOCKER_SANDBOX=1" in job["cmd_preview"]
        assert "OMP_NUM_THREADS=8" in job["cmd_preview"]
        assert "OPENBLAS_NUM_THREADS=8" in job["cmd_preview"]
        assert "CLAUDE_CODE_MAX_OUTPUT_TOKENS=32768" in job["cmd_preview"]
        assert "CLAUDE_CODE_AUTO_COMPACT_WINDOW=208000" in job["cmd_preview"]
        assert "CLAUDE_AUTOCOMPACT_PCT_OVERRIDE=80" in job["cmd_preview"]
        assert "MAX_TOOL_RESULT_TOKENS=16384" in job["cmd_preview"]
        assert "AGENT_CONTEXT_WINDOW_TOKENS=262144" in job["cmd_preview"]
        assert "--bare" not in job["cmd_preview"]
        assert "--tools" in job["cmd_preview"]
        assert job["cmd_preview"][job["cmd_preview"].index("--tools") + 1] == "Read,Write,Edit,Bash"
        assert "--setting-sources" in job["cmd_preview"]
        assert "--strict-mcp-config" in job["cmd_preview"]
        assert "--disable-slash-commands" in job["cmd_preview"]

    cjs_src = (PROJECT / "scripts" / "render_threejs_multiturn.cjs").read_text(encoding="utf-8")
    assert "BENCH_DOCKER_SANDBOX" in cjs_src and "--no-sandbox" in cjs_src
    assert "'-threads', '2'" in cjs_src
    assert "'-filter_threads', '2'" in cjs_src
    assert "'-filter_complex_threads', '2'" in cjs_src


def test_vlm_judge_reasoning_max_tokens_budget_and_retry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sig_default = inspect.signature(runner._call_vlm_json).parameters["max_tokens"].default
    assert sig_default >= 12000
    assert runner.DEFAULT_JUDGE_MAX_TOKENS == 16384
    assert runner.PAIRWISE_JUDGE_MAX_TOKENS == 16384

    seen_max_tokens: list[int] = []
    ws_a = tmp_path / "a"
    ws_b = tmp_path / "b"
    for w in (ws_a, ws_b):
        (w / "renders").mkdir(parents=True)
        (w / "renders" / "mid.png").write_bytes(b"\x89PNG\r\n\x1a\n")

    def fake_call(cfg: Any, system_prompt: str, user_parts: Any, max_tokens: int = runner.DEFAULT_JUDGE_MAX_TOKENS) -> dict[str, Any]:
        seen_max_tokens.append(max_tokens)
        return {"winner": "B", "margin": "slight", "reason": "ok"}

    monkeypatch.setattr(runner, "_call_vlm_json", fake_call)
    case = {"id": "c1", "track": "threejs", "tier": "L2", "prompt": "test"}
    pw = runner.judge_pairwise_blind(
        {"provider": "default", "base_url": "http://example.invalid", "api_key": "k", "model": "vlm-judge-demo"},
        case,
        "ArmA",
        {"workspace": str(ws_a), "render": {"canvas_non_empty": True}},
        "ArmB",
        {"workspace": str(ws_b), "render": {"canvas_non_empty": True}},
        votes=3,
    )
    assert len(seen_max_tokens) == 3
    assert all(mt >= 12000 for mt in seen_max_tokens)
    assert pw["verdict"] in ("G", "S", "B")

    monkeypatch.undo()
    sent_payloads: list[dict] = []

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
        def open(self, req: Any, timeout: int = 180) -> _FakeResp:
            payload = json.loads(req.data.decode("utf-8"))
            sent_payloads.append(payload)
            if len(sent_payloads) == 1:
                return _FakeResp({"choices": [{"finish_reason": "length", "message": {"content": "", "reasoning_content": "thinking..."}}]})
            return _FakeResp({"choices": [{"finish_reason": "stop", "message": {"content": '{"overall_score": 8.5}'}}]})

    monkeypatch.setattr(runner.urllib.request, "build_opener", lambda *a, **kw: _FakeOpener())
    monkeypatch.setattr(runner.time, "sleep", lambda *a, **kw: None)
    out = runner._call_vlm_json(
        {"provider": "default", "base_url": "http://example.invalid", "api_key": "k", "model": "vlm-judge-demo"},
        "sys",
        [{"type": "text", "text": "hi"}],
        max_tokens=12000,
    )
    assert out == {"overall_score": 8.5}
    assert sent_payloads[0]["max_tokens"] == 12000
    assert sent_payloads[1]["max_tokens"] == 16384


def test_runner_active_judge_mode_defaults_and_wiring(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert runner.resolve_effective_judge_mode(None, "default", "docker") == "active"
    assert runner.resolve_effective_judge_mode(None, "default", "host") == "static"
    assert runner.resolve_effective_judge_mode("static", "default", "docker") == "static"
    assert runner.resolve_effective_judge_mode("active", "default", "host") == "active"
    assert runner.resolve_effective_judge_mode(None, "none", "docker") == "none"
    assert runner.resolve_effective_judge_mode("none", "default", "docker") == "none"

    base_cli = [
        sys.executable,
        str(PROJECT / "scripts" / "run_bench_3d_multiturn.py"),
        "--cases-json", str(SAMPLE_CASES_JSON),
        "--cases", "demo_js_l2_01_kinetic_pendulum_wave",
        "--arm", f"ArmA=ModelA@http://{_SYNTH_IP_10}:8000",
        "--sandbox", "docker",
        "--dry-run",
    ]

    r_act = subprocess.run(base_cli + ["--out-dir", str(tmp_path / "d_act")], capture_output=True, text=True, check=True)
    doc_act = json.loads(r_act.stdout)
    assert doc_act["judge_mode"] == "active"
    assert doc_act["active_max_steps"] == 5
    assert doc_act["diagnose_root_cause"] is True
    assert doc_act["sample_jobs"][0]["judge_mode"] == "active"

    r_st = subprocess.run(base_cli + ["--judge-mode", "static", "--out-dir", str(tmp_path / "d_st")], capture_output=True, text=True, check=True)
    doc_st = json.loads(r_st.stdout)
    assert doc_st["judge_mode"] == "static"
    assert doc_st["sample_jobs"][0]["judge_mode"] == "static"

    r_no = subprocess.run(base_cli + ["--no-judge", "--out-dir", str(tmp_path / "d_no")], capture_output=True, text=True, check=True)
    doc_no = json.loads(r_no.stdout)
    assert doc_no["judge_mode"] == "none"
    assert doc_no["sample_jobs"][0]["judge_mode"] == "none"

    r_ov = subprocess.run(
        base_cli + ["--no-diagnose-root-cause", "--active-max-steps", "4", "--out-dir", str(tmp_path / "d_ov")],
        capture_output=True, text=True, check=True,
    )
    doc_ov = json.loads(r_ov.stdout)
    assert doc_ov["judge_mode"] == "active"
    assert doc_ov["active_max_steps"] == 4
    assert doc_ov["diagnose_root_cause"] is False

    import agentic_3d_judge as aj

    captured_kwargs: dict = {}

    def fake_eval_active(**kwargs: Any) -> dict[str, Any]:
        captured_kwargs.update(kwargs)
        return {
            "subject_visibility": 8,
            "geometry_physics": 8,
            "aesthetic_lighting": 7,
            "prompt_alignment": 8,
            "multiview_consistency": 9,
            "overall_score": 8.0,
            "hard_defect": False,
            "defect_tags": ["minor_grain"],
            "issues_found": [
                {
                    "severity": "minor",
                    "category": "material_lighting",
                    "summary": "Coarse grain",
                    "evidence": "Visible in closeup",
                    "shot": "judge_shots/step01_closeup.png",
                    "root_cause": "Low noise scale.",
                    "fix_hint": "Increase noise scale.",
                }
            ],
            "verdict_note": "Solid theodolite tripod grounding.",
            "judge_model": "vlm-judge-demo",
            "track": "blender",
            "total_steps": 3,
            "judge_shots": ["judge_shots/step00_hero.png", "judge_shots/step01_closeup.png"],
            "inspection_log": [],
            "root_cause_diagnosis": {"ran": True, "issues_diagnosed": 1, "stage1_scores_frozen_verified": True},
        }

    monkeypatch.setattr(aj, "evaluate_single_case_active", fake_eval_active)
    ws = tmp_path / "ws_bl"
    ws.mkdir()
    compat = runner.judge_single_case_active(
        cfg={"provider": "default", "base_url": "http://example.invalid", "api_key": "k", "model": "vlm-judge-demo"},
        case={"id": "demo_bl_l2_01_brass_tripod_theodolite", "track": "blender", "tier": "L2"},
        ws=ws,
        arm_label="TestArm",
        max_steps=4,
        diagnose_root_cause=True,
    )
    assert captured_kwargs["ws"] == ws
    assert captured_kwargs["max_steps"] == 4
    assert captured_kwargs["diagnose_root_cause"] is True
    assert compat["judge_mode"] == "active_v2"
    assert compat["overall_score"] == 8.0
    assert compat["multiview_consistency"] == 9
    assert compat["stage1_scores_frozen_verified"] is True
    assert compat["stage2_root_cause"]["ran"] is True
    assert compat["judge_shots"] == ["judge_shots/step00_hero.png", "judge_shots/step01_closeup.png"]
