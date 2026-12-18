"""Shared fixtures and HTML/JS validators for `test_bench_3d_report_template.py`."""
from __future__ import annotations

import base64
import json
import re
import shutil
import subprocess
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

PROJECT = Path(__file__).resolve().parent.parent
SAMPLE_CASES_JSON = PROJECT / "examples" / "sample_bench_cases.json"
TEMPLATE_SCRIPT = PROJECT / "scripts" / "bench_3d_report_template.py"
NODE_BIN = shutil.which("node") or "node"

_SYNTH_IP_10 = ".".join(["10", "20", "30", "40"])
_SYNTH_IP_172 = ".".join(["172", "16", "9", "20"])
_SYNTH_IP_192 = ".".join(["192", "168", "1", "50"])

TINY_PNG_BYTES = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
)


def _load_cases(ids: list[str]) -> list[dict[str, Any]]:
    doc = json.loads(SAMPLE_CASES_JSON.read_text(encoding="utf-8"))
    by_id = {c["id"]: c for c in doc["cases"]}
    return [by_id[cid] for cid in ids]


def _build_fake_js_payloads(
    case: dict[str, Any],
    ok: bool,
    with_orbit: bool,
    overall_score: float,
    verdict_note: str,
    defect_tags: list[str] | None,
    extra_render_errors: list[str] | None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    errs = extra_render_errors if extra_render_errors is not None else ([] if ok else ["pageerror: WebGL crash"])
    rend = {
        "html_path": f"/mnt/host_vol/user_a/fake_ws/{case['id']}/scene.html",
        "three_version": "0.180.0-local",
        "runtime_clean": ok,
        "errors": errs,
        "has_canvas": ok,
        "canvas_non_empty": ok,
        "pixel_stats": {"fg_ratio": 0.42 if ok else 0.0, "center_std": 28.5 if ok else 0.0, "canvas_non_empty": ok},
        "motion_detected": ok,
        "motion_diff_rms": 6.4 if ok else 0.0,
        "orbit_changed": ok and with_orbit,
        "orbit_diff_rms": 12.1 if (ok and with_orbit) else 0.0,
    }
    score = 8 if ok else 1
    judge = {
        "subject_visibility": 9 if ok else 1,
        "geometry_physics": score,
        "aesthetic_lighting": score,
        "prompt_alignment": score,
        "animation_quality": 7 if ok else 1,
        "overall_score": overall_score,
        "hard_defect": not ok,
        "defect_tags": defect_tags if defect_tags is not None else ([] if ok else ["blank_canvas"]),
        "verdict_note": verdict_note,
        "judge_model": "vlm-judge-test",
    }
    return rend, judge


def _build_fake_bl_payloads(
    case: dict[str, Any],
    ok: bool,
    overall_score: float,
    verdict_note: str,
    defect_tags: list[str] | None,
    extra_blender_error: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    err = extra_blender_error or ("" if ok else "Traceback: NameError in /mnt/host_vol/user_b/scene.py")
    rend = {
        "scene_py": f"/mnt/host_vol/user_a/fake_ws/{case['id']}/scene.py",
        "blender_version": "5.0.0",
        "runtime_clean": ok,
        "exec_ok": ok,
        "error": err,
        "canvas_non_empty": ok,
        "mesh_count": 14 if ok else 0,
        "vertex_count": 6420 if ok else 0,
        "face_count": 5980 if ok else 0,
        "bbox_extents": [1.2, 1.1, 1.5] if ok else None,
        "glb_bytes": 184320 if ok else 0,
        "has_custom_lights": case["tier"] == "L3",
        "used_custom_hero_camera": case["tier"] == "L3",
    }
    score = 8 if ok else 1
    judge = {
        "subject_visibility": 9 if ok else 1,
        "geometry_physics": score,
        "aesthetic_lighting": score,
        "prompt_alignment": 9 if ok else 1,
        "multiview_consistency": score,
        "overall_score": overall_score,
        "hard_defect": not ok,
        "defect_tags": defect_tags if defect_tags is not None else ([] if ok else ["exec_fail"]),
        "verdict_note": verdict_note,
        "judge_model": "vlm-judge-test",
    }
    return rend, judge


def _write_fake_run_case(
    *,
    run_root: Path,
    case: dict[str, Any],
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
) -> dict[str, Any]:
    safe_arm = re.sub(r"[^A-Za-z0-9_.-]+", "_", arm_label)
    ws = run_root / "runs" / f"{case['id']}__{safe_arm}"
    rdir = ws / "renders"
    rdir.mkdir(parents=True, exist_ok=True)
    is_js, ok, timed_out = case["track"] == "threejs", status == "pass", status == "timeout"

    if ok and is_js:
        (rdir / "mid.png").write_bytes(TINY_PNG_BYTES)
        (rdir / "strip.png").write_bytes(TINY_PNG_BYTES)
        if with_orbit:
            (rdir / "orbit.png").write_bytes(TINY_PNG_BYTES)
        default_scene = (
            "<!doctype html><html><head><meta charset='utf-8'><title>Demo</title>"
            '<script type="importmap">{"imports":{"three":"/__three__/build/three.module.js",'
            '"three/addons/":"/__three__/examples/jsm/"}}</script></head>'
            "<body><canvas></canvas><script type='module'>"
            "import * as THREE from 'three'; console.log(THREE.REVISION);</script></body></html>"
        )
        (ws / "scene.html").write_text(scene_html if scene_html is not None else default_scene, encoding="utf-8")
    elif ok:
        (rdir / "hero.png").write_bytes(TINY_PNG_BYTES)
        (rdir / "views.png").write_bytes(TINY_PNG_BYTES)
        (ws / "scene.py").write_text("import bpy\n", encoding="utf-8")

    rend, judge = (
        _build_fake_js_payloads(case, ok, with_orbit, overall_score, verdict_note, defect_tags, extra_render_errors)
        if is_js
        else _build_fake_bl_payloads(case, ok, overall_score, verdict_note, defect_tags, extra_blender_error)
    )
    rec = {
        "case_id": case["id"], "track": case["track"], "tier": case["tier"],
        "category": case["category"], "title_zh": case["title_zh"], "arm_label": arm_label,
        "model": model, "base_url": f"http://{_SYNTH_IP_172}:8000", "workspace": str(ws),
        "rc": 0 if ok else (-9 if timed_out else 1), "timed_out": timed_out, "elapsed_s": elapsed_s,
        "telemetry": {
            "turns": turns, "tool_calls_total": turns + 2, "write_count": 1, "edit_count": edits,
            "bash_count": 2, "read_count": read_images, "read_image_count": read_images, "render_runs": 2,
            "did_visual_refinement": bool(read_images >= 1 and edits >= 1), "input_tokens": 18000,
            "output_tokens": output_tokens, "cache_read_input_tokens": 9000, "cache_creation_input_tokens": 400,
        },
        "render": rend, "judge": judge,
    }
    (rdir / "render.json").write_text(json.dumps(rend, ensure_ascii=False, indent=2), encoding="utf-8")
    (ws / "judge.json").write_text(json.dumps(judge, ensure_ascii=False, indent=2), encoding="utf-8")
    (ws / "summary.json").write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
    return rec


def _write_fake_active_judge(
    *,
    aj_root: Path,
    case: dict[str, Any],
    arm_label: str,
    overall_score: float = 8.4,
    shots: list[str] | None = None,
    issues: list[dict[str, Any]] | None = None,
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
            "severity": "major", "category": "geometry",
            "summary": "Fix subtle seam gap along the rear joint.",
            "evidence": "Close-up inspection revealed a small seam gap.",
            "shot": "judge_shots/step03_front_feet_closeup.png",
            "root_cause": "Loft loop skipped closing vertex at u=2pi.",
            "fix_hint": "Wrap index modulo N when emitting final ring faces.",
        },
        {
            "severity": "minor", "category": "material_lighting",
            "summary": "Soften highlight intensity.",
            "evidence": "Specular peak clips slightly on rim.",
            "shot": "judge_shots/step00_hero.png",
            "root_cause": "Roughness hardcoded to 0.05 with high rim energy.",
            "fix_hint": "Increase roughness to 0.18.",
        },
    ]
    doc = {
        "subject_visibility": 9, "geometry_physics": 8, "aesthetic_lighting": 8, "prompt_alignment": 9,
        ("animation_quality" if case["track"] == "threejs" else "multiview_consistency"): 8,
        "overall_score": overall_score, "hard_defect": False, "defect_tags": ["rear_seam_gap"],
        "issues_found": issue_list,
        "verdict_note": "Active multi-angle inspection verified grounding and animation.",
        "judge_mode": "agentic_active_v2", "judge_model": "vlm-judge-demo",
        "case_id": case["id"], "track": case["track"], "tier": case["tier"], "arm_label": arm_label,
        "total_steps": 4, "total_shots": len(shot_files), "elapsed_s": 120.5,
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
            "ran": True, "comments_stripped": True, "issues_total": len(issue_list),
            "issues_diagnosed": len(issue_list), "stage1_scores_frozen_verified": True, "error": "",
        },
    }
    (ws / "agentic_judge.json").write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    return ws


class _HTMLStructureValidator(HTMLParser):
    VOID_TAGS = frozenset({"meta", "link", "img", "input", "br", "hr", "source", "area", "base", "col", "embed", "param", "track", "wbr"})

    def __init__(self) -> None:
        super().__init__()
        self.stack: list[str] = []
        self.errors: list[str] = []
        self.scripts: list[str] = []
        self._in_script = False
        self._buf: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        del attrs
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
        res = subprocess.run([NODE_BIN, "--check", str(js_file)], capture_output=True, text=True, check=False)
        assert res.returncode == 0, f"JS syntax error in script #{idx}: {res.stderr}"
