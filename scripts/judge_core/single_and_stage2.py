"""Stage-1 single-artifact active inspection loop and Stage-2 frozen-score root-cause diagnosis."""
from __future__ import annotations

import copy
import io
import json
import re
import time
import tokenize
from pathlib import Path
from typing import Any

from judge_core.prompts_and_config import (
    BLENDER_ACTIVE_SYSTEM,
    DEFAULT_BLENDER_BIN,
    DEFAULT_INSPECTOR_TIMEOUT,
    DEFAULT_JUDGE_MAX_TOKENS,
    DEFAULT_MAX_STEPS,
    DEFAULT_SANDBOX_IMAGE,
    STAGE2_ROOT_CAUSE_SYSTEM,
    THREEJS_ACTIVE_SYSTEM,
    _facade,
    get_tool_schemas,
    sanitize_no_host_paths,
)
from judge_core.sandbox import run_blender_inspector, run_threejs_inspector
from judge_core.vlm_verdict import (
    _build_assistant_history_msg,
    _compact_diagnostics_for_llm,
    _img_part,
    call_vlm_chat,
    canonicalize_issue_shots,
    extract_json_dict,
    parse_single_verdict,
)

FROZEN_STAGE1_KEYS = (
    "subject_visibility",
    "geometry_physics",
    "aesthetic_lighting",
    "prompt_alignment",
    "animation_quality",
    "multiview_consistency",
    "overall_score",
    "hard_defect",
    "defect_tags",
    "verdict_note",
)


def _missing_artifact_result(
    *, cfg: dict[str, str], case: dict[str, Any], artifact: dict[str, Any], track: str, t0: float
) -> dict[str, Any]:
    fifth_key = "animation_quality" if track == "threejs" else "multiview_consistency"
    is_js = track == "threejs"
    return sanitize_no_host_paths({
        "subject_visibility": 1,
        "geometry_physics": 1,
        "aesthetic_lighting": 1,
        "prompt_alignment": 1,
        fifth_key: 1,
        "overall_score": 1.0,
        "hard_defect": True,
        "defect_tags": ["missing_artifact"],
        "issues_found": [{
            "severity": "critical",
            "category": "runtime",
            "summary": "Missing scene.html artifact" if is_js else "Missing Blender artifacts",
            "evidence": (
                "First-hand scene.html file not found in run directory."
                if is_js
                else "Neither renders/scene.glb nor scene.py found in run directory."
            ),
            "shot": "",
        }],
        "verdict_note": (
            "First-hand Three.js scene.html artifact is missing."
            if is_js
            else "First-hand Blender scene.glb and scene.py artifacts are missing."
        ),
        "judge_mode": "agentic_active_v1",
        "judge_model": cfg["model"],
        "case_id": case["id"],
        "track": track,
        "tier": case["tier"],
        "arm_label": artifact["arm_label"],
        "total_steps": 0,
        "total_shots": 0,
        "elapsed_s": round(time.monotonic() - t0, 2),
        "initial_diagnostics": {"error": "missing scene.html" if is_js else "missing scene.glb and scene.py"},
        "inspection_log": [],
    })


def _capture_single_initial_overview(
    *,
    track: str,
    artifact: dict[str, Any],
    shots_dir: Path,
    cycles_avail: bool,
    sandbox_image: str,
    blender_bin: str,
    sandbox_memory: str,
    sandbox_pids_limit: int,
    inspector_timeout: int,
) -> tuple[dict[str, Any], dict[str, Any], list[str], list[Path], str | None]:
    js_fn = getattr(_facade(), "run_threejs_inspector", run_threejs_inspector)
    bl_fn = getattr(_facade(), "run_blender_inspector", run_blender_inspector)
    if track == "threejs":
        init_actions = [{"type": "overview", "name": "overview", "t_sec": 1.0, "capture": True}]
        init_report = js_fn(
            artifact_html=artifact["scene_html"], shots_dir=shots_dir, actions=init_actions,
            shot_prefix="step00", sandbox_image=sandbox_image, sandbox_memory=sandbox_memory,
            sandbox_pids_limit=sandbox_pids_limit, timeout_s=inspector_timeout,
        )
        init_params: dict[str, Any] = {"actions": init_actions}
    else:
        init_source = "cycles_scene" if artifact["scene_py"] is not None else "glb"
        init_views = [{
            "name": "hero", "azimuth_deg": 40.0, "elevation_deg": 24.0, "distance_scale": 1.15,
            "target_offset": [0.0, 0.0, 0.0], "lens_mm": 50.0, "width": 768, "height": 512,
            "samples": 48, "use_scene_camera": bool(init_source == "cycles_scene"),
        }]
        init_report = bl_fn(
            artifact_glb=artifact["scene_glb"], artifact_py=artifact["scene_py"], source=init_source,
            shots_dir=shots_dir, views=init_views, shot_prefix="step00", sandbox_image=sandbox_image,
            blender_bin=blender_bin, sandbox_memory=sandbox_memory,
            sandbox_pids_limit=sandbox_pids_limit, timeout_s=inspector_timeout,
        )
        init_params = {"source": init_source, "views": init_views}

    init_diag = _compact_diagnostics_for_llm(track, init_report, cycles_available=cycles_avail)
    init_shot_rels: list[str] = []
    init_shot_paths: list[Path] = []
    last_shot_name: str | None = None
    for s in (init_report.get("shots") or []):
        fn = s.get("filename")
        if fn and (shots_dir / fn).is_file():
            init_shot_rels.append(f"judge_shots/{fn}")
            init_shot_paths.append(shots_dir / fn)
            last_shot_name = fn
    return init_params, init_diag, init_shot_rels, init_shot_paths, last_shot_name


def _execute_single_tool_calls(
    *,
    tcs: list[dict[str, Any]],
    turn_idx: int,
    max_tool_turns: int,
    track: str,
    artifact: dict[str, Any],
    shots_dir: Path,
    cycles_avail: bool,
    last_shot_name: str | None,
    sandbox_image: str,
    blender_bin: str,
    sandbox_memory: str,
    sandbox_pids_limit: int,
    inspector_timeout: int,
    messages: list[dict[str, Any]],
    inspection_log: list[dict[str, Any]],
    all_shot_relpaths: list[str],
) -> str | None:
    js_fn = getattr(_facade(), "run_threejs_inspector", run_threejs_inspector)
    bl_fn = getattr(_facade(), "run_blender_inspector", run_blender_inspector)
    turn_new_images: list[tuple[str, Path]] = []

    for call_i, tc in enumerate(tcs[:2]):
        tc_id = tc.get("id") or f"call_{turn_idx}_{call_i}"
        fn_block = tc.get("function") or {}
        fn_name = str(fn_block.get("name") or "")
        raw_args = fn_block.get("arguments") or "{}"
        try:
            args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
        except Exception:
            args = {}

        reason = str(args.get("reason") or f"step {turn_idx} inspection")
        prefix = f"step{turn_idx:02d}" if call_i == 0 else f"step{turn_idx:02d}_c{call_i}"

        if track == "threejs" and fn_name == "inspect_threejs":
            actions = (
                args["actions"]
                if isinstance(args.get("actions"), list) and args.get("actions")
                else [{"type": "orbit", "dx": 240, "dy": -20, "name": "orbit", "capture": True}]
            )
            rep = js_fn(
                artifact_html=artifact["scene_html"], shots_dir=shots_dir, actions=actions,
                shot_prefix=prefix, prior_shot_name=last_shot_name, sandbox_image=sandbox_image,
                sandbox_memory=sandbox_memory, sandbox_pids_limit=sandbox_pids_limit, timeout_s=inspector_timeout,
            )
            call_params: dict[str, Any] = {"actions": actions}
        elif track == "blender" and fn_name == "inspect_blender":
            default_src = "cycles_scene" if artifact["scene_py"] is not None else "glb"
            req_source = str(args.get("source") or default_src).strip().lower()
            views = (
                args["views"]
                if isinstance(args.get("views"), list) and args.get("views")
                else [{"name": "rear", "azimuth_deg": 180, "elevation_deg": 20, "distance_scale": 1.0}]
            )
            rep = bl_fn(
                artifact_glb=artifact["scene_glb"], artifact_py=artifact["scene_py"], source=req_source,
                shots_dir=shots_dir, views=views, shot_prefix=prefix, sandbox_image=sandbox_image,
                blender_bin=blender_bin, sandbox_memory=sandbox_memory,
                sandbox_pids_limit=sandbox_pids_limit, timeout_s=inspector_timeout,
            )
            call_params = {"source": rep.get("source", req_source), "views": views}
        else:
            rep = {"runtime_clean": False, "error": f"Unknown tool {fn_name!r} for track {track!r}", "shots": []}
            call_params = args

        diag = _compact_diagnostics_for_llm(track, rep, cycles_available=cycles_avail)
        shot_rels: list[str] = []
        for s in (rep.get("shots") or []):
            fn = s.get("filename")
            if fn and (shots_dir / fn).is_file():
                rel = f"judge_shots/{fn}"
                shot_rels.append(rel)
                turn_new_images.append((f"{s.get('name') or fn} ({rel})", shots_dir / fn))
                last_shot_name = fn
        all_shot_relpaths.extend(shot_rels)
        inspection_log.append({
            "step": turn_idx, "tool": fn_name, "reason": reason,
            "params": call_params, "diagnostics": diag, "shots": shot_rels,
        })
        messages.append({
            "role": "tool", "tool_call_id": tc_id, "name": fn_name,
            "content": json.dumps(diag, ensure_ascii=False),
        })

    remaining = max_tool_turns - turn_idx
    followup_text = (
        f"Attached are the {len(turn_new_images)} fresh screenshot(s) from inspection step {turn_idx}: "
        + ", ".join(lbl for lbl, _ in turn_new_images)
        + ". "
    )
    if remaining > 0:
        followup_text += (
            f"You have {remaining} inspection turn(s) remaining. Call your inspection tool again if more angles/details are needed, "
            "or emit ONLY your final strict JSON verdict now."
        )
    else:
        followup_text += "Your inspection budget is now complete. Output ONLY ONE valid JSON verdict object now (no markdown commentary outside JSON)."
    messages.append({
        "role": "user",
        "content": [{"type": "text", "text": followup_text}, *[_img_part(p) for _, p in turn_new_images]],
    })
    return last_shot_name


def _build_single_initial_messages(
    *,
    case: dict[str, Any],
    track: str,
    max_tool_turns: int,
    init_shot_rels: list[str],
    init_shot_paths: list[Path],
    init_diag: dict[str, Any],
) -> list[dict[str, Any]]:
    checklist_txt = "\n".join(f"- {item}" for item in (case.get("checklist") or []))
    init_shots_label = ", ".join(init_shot_rels) if init_shot_rels else "(none captured)"
    user_parts: list[dict[str, Any]] = [
        {
            "type": "text",
            "text": (
                f"Track: {track} | Tier: {case['tier']} ({case.get('category', '')})\n"
                f"Prompt: {case['prompt']}\nTechnical Checklist:\n{checklist_txt}\n\n"
                f"Initial Step 0 Overview Shot(s): {init_shots_label}\n"
                f"Initial Step 0 Overview Diagnostics:\n{json.dumps(init_diag, ensure_ascii=False, indent=2)}\n\n"
                f"You have up to {max_tool_turns} active inspection turns before your final JSON verdict. "
                "Inspect the scene actively (rear/side/top, ground contact, close-ups, animation timestamps, or UI controls) "
                "before delivering your strict JSON verdict with actionable `issues_found` citing exact `judge_shots/*.png` paths."
            ),
        },
        *[_img_part(p) for p in init_shot_paths],
    ]
    return [
        {"role": "system", "content": THREEJS_ACTIVE_SYSTEM if track == "threejs" else BLENDER_ACTIVE_SYSTEM},
        {"role": "user", "content": user_parts},
    ]


def judge_single_artifact(
    *,
    cfg: dict[str, str],
    case: dict[str, Any],
    artifact: dict[str, Any],
    out_case_dir: Path,
    max_steps: int = DEFAULT_MAX_STEPS,
    sandbox_image: str = DEFAULT_SANDBOX_IMAGE,
    blender_bin: str = DEFAULT_BLENDER_BIN,
    sandbox_memory: str = "16g",
    sandbox_pids_limit: int = 512,
    inspector_timeout: int = DEFAULT_INSPECTOR_TIMEOUT,
) -> dict[str, Any]:
    t0 = time.monotonic()
    track = case["track"]
    shots_dir = out_case_dir / "judge_shots"
    shots_dir.mkdir(parents=True, exist_ok=True)
    if (track == "threejs" and artifact["scene_html"] is None) or (
        track == "blender" and artifact["scene_glb"] is None and artifact["scene_py"] is None
    ):
        return _missing_artifact_result(cfg=cfg, case=case, artifact=artifact, track=track, t0=t0)

    cycles_avail = bool(track == "blender" and artifact["scene_py"] is not None)
    init_params, init_diag, init_shot_rels, init_shot_paths, last_shot_name = _capture_single_initial_overview(
        track=track, artifact=artifact, shots_dir=shots_dir, cycles_avail=cycles_avail,
        sandbox_image=sandbox_image, blender_bin=blender_bin, sandbox_memory=sandbox_memory,
        sandbox_pids_limit=sandbox_pids_limit, inspector_timeout=inspector_timeout,
    )
    all_shot_relpaths: list[str] = list(init_shot_rels)
    inspection_log: list[dict[str, Any]] = [{
        "step": 0, "tool": "initial_overview", "reason": "Initial first-hand overview capture",
        "params": init_params, "diagnostics": init_diag, "shots": init_shot_rels,
    }]

    max_tool_turns = max(1, int(max_steps) - 1)
    tools = get_tool_schemas(track, pairwise=False)
    messages = _build_single_initial_messages(
        case=case, track=track, max_tool_turns=max_tool_turns,
        init_shot_rels=init_shot_rels, init_shot_paths=init_shot_paths, init_diag=init_diag,
    )
    vlm_fn = getattr(_facade(), "call_vlm_chat", call_vlm_chat)
    verdict: dict[str, Any] | None = None
    steps_taken, last_error = 0, ""

    for turn_idx in range(1, max_steps + 1):
        allow_tools = turn_idx <= max_tool_turns
        resp = vlm_fn(cfg, messages, tools=tools if allow_tools else None, max_tokens=DEFAULT_JUDGE_MAX_TOKENS)
        if not resp.get("ok"):
            last_error = str(resp.get("error") or "vlm_call_failed")
            break
        msg = resp["message"]
        tcs = msg.get("tool_calls") or []
        content_txt = (msg.get("content") or "").strip()

        if allow_tools and tcs:
            steps_taken += 1
            messages.append(_build_assistant_history_msg(msg))
            last_shot_name = _execute_single_tool_calls(
                tcs=tcs, turn_idx=turn_idx, max_tool_turns=max_tool_turns, track=track,
                artifact=artifact, shots_dir=shots_dir, cycles_avail=cycles_avail,
                last_shot_name=last_shot_name, sandbox_image=sandbox_image, blender_bin=blender_bin,
                sandbox_memory=sandbox_memory, sandbox_pids_limit=sandbox_pids_limit,
                inspector_timeout=inspector_timeout, messages=messages,
                inspection_log=inspection_log, all_shot_relpaths=all_shot_relpaths,
            )
            continue

        parsed = parse_single_verdict(content_txt, track)
        if parsed is not None:
            verdict = parsed
            break
        messages.append(_build_assistant_history_msg(msg))
        messages.append({
            "role": "user",
            "content": "Your previous response was not a valid JSON verdict matching the exact required schema. Output ONLY ONE valid JSON object with the exact required keys now.",
        })
        repair = vlm_fn(cfg, messages, tools=None, max_tokens=DEFAULT_JUDGE_MAX_TOKENS)
        if repair.get("ok"):
            verdict = parse_single_verdict((repair["message"].get("content") or "").strip(), track)
            if verdict is not None:
                break
        last_error = f"invalid_verdict_json: {content_txt[:240]}"
        break

    if verdict is None:
        fifth_key = "animation_quality" if track == "threejs" else "multiview_consistency"
        verdict = {
            "subject_visibility": 1, "geometry_physics": 1, "aesthetic_lighting": 1,
            "prompt_alignment": 1, fifth_key: 1, "overall_score": 0.0,
            "hard_defect": True, "defect_tags": ["judge_error"], "issues_found": [],
            "verdict_note": f"Active judge failed: {last_error or 'no verdict emitted'}",
        }
    else:
        canonicalize_issue_shots(verdict.get("issues_found") or [], all_shot_relpaths)

    unique_shots = list(dict.fromkeys(all_shot_relpaths))
    return sanitize_no_host_paths({
        **verdict, "judge_mode": "agentic_active_v2", "judge_model": cfg["model"],
        "case_id": case["id"], "track": track, "tier": case["tier"], "arm_label": artifact["arm_label"],
        "total_steps": steps_taken, "total_shots": len(unique_shots), "judge_shots": unique_shots,
        "elapsed_s": round(time.monotonic() - t0, 2), "initial_diagnostics": init_diag,
        "inspection_log": inspection_log,
    })


def _strip_js_comments_preserving_strings(src: str) -> str:
    """Strip // and /* */ comments while preserving single/double/template string literals."""
    out: list[str] = []
    i, n = 0, len(src)
    while i < n:
        ch = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if ch in ("'", '"', "`"):
            quote = ch
            out.append(ch)
            i += 1
            while i < n:
                c = src[i]
                out.append(c)
                if c == "\\" and i + 1 < n:
                    out.append(src[i + 1])
                    i += 2
                    continue
                i += 1
                if c == quote:
                    break
            continue
        if ch == "/" and nxt == "/":
            i += 2
            while i < n and src[i] != "\n":
                i += 1
            continue
        if ch == "/" and nxt == "*":
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                if src[i] == "\n":
                    out.append("\n")
                i += 1
            i = min(n, i + 2)
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def strip_source_comments(code: str, track: str) -> str:
    """Strip all comments (<!-- -->, //, /* */, #) from source code prior to Stage-2 diagnosis."""
    if track == "blender":
        try:
            lines = code.splitlines(keepends=True)
            comment_spans: dict[int, list[tuple[int, int]]] = {}
            tok_gen = tokenize.generate_tokens(io.StringIO(code).readline)
            for tok_type, _tok_str, start, end, _line in tok_gen:
                if tok_type == tokenize.COMMENT:
                    comment_spans.setdefault(start[0], []).append((start[1], end[1]))
            cleaned_lines: list[str] = []
            for lineno, ln in enumerate(lines, start=1):
                spans = comment_spans.get(lineno)
                if not spans:
                    cleaned_lines.append(ln)
                    continue
                buf = ln
                for sc, ec in sorted(spans, reverse=True):
                    buf = buf[:sc] + buf[ec:]
                cleaned_lines.append(buf.rstrip(" \t") + ("\n" if ln.endswith("\n") and not buf.endswith("\n") else ""))
            return "".join(cleaned_lines)
        except Exception:
            return "\n".join(re.sub(r"(?m)^\s*#.*$", "", ln) for ln in code.splitlines()) + "\n"

    no_html = re.sub(r"<!--[\s\S]*?-->", "", code)
    return _strip_js_comments_preserving_strings(no_html)


def _frozen_stage1_signature(result: dict[str, Any]) -> str:
    core: dict[str, Any] = {k: result.get(k) for k in FROZEN_STAGE1_KEYS if k in result}
    core["issues_core"] = [
        {
            "severity": item.get("severity"),
            "category": item.get("category"),
            "summary": item.get("summary"),
            "evidence": item.get("evidence"),
            "shot": item.get("shot"),
        }
        for item in (result.get("issues_found") or [])
        if isinstance(item, dict)
    ]
    return json.dumps(core, sort_keys=True, ensure_ascii=False)


def diagnose_root_causes_stage2(
    *,
    cfg: dict[str, str],
    track: str,
    stage1_result: dict[str, Any],
    artifact: dict[str, Any],
) -> dict[str, Any]:
    """Stage-2 root-cause diagnosis on ALREADY-FROZEN Stage-1 results."""
    t0 = time.monotonic()
    res = copy.deepcopy(stage1_result)
    before_sig = _frozen_stage1_signature(res)

    issues = res.get("issues_found") or []
    src_path = artifact.get("scene_html") if track == "threejs" else artifact.get("scene_py")
    if not issues or src_path is None or not Path(src_path).is_file():
        res["root_cause_diagnosis"] = {
            "ran": True, "skipped_reason": "no_issues" if not issues else "missing_source",
            "comments_stripped": True, "issues_diagnosed": 0,
            "stage1_scores_frozen_verified": True, "elapsed_s": round(time.monotonic() - t0, 2),
        }
        assert _frozen_stage1_signature(res) == before_sig
        return sanitize_no_host_paths(res)

    raw_code = Path(src_path).read_text(encoding="utf-8", errors="replace")
    stripped_code = strip_source_comments(raw_code, track)
    max_chars = 52000
    code_payload = stripped_code if len(stripped_code) <= max_chars else (stripped_code[:max_chars] + "\n/* [truncated] */")

    indexed_issues = [
        {
            "index": idx, "severity": item.get("severity"), "category": item.get("category"),
            "summary": item.get("summary"), "evidence": item.get("evidence"), "shot": item.get("shot"),
        }
        for idx, item in enumerate(issues)
    ]
    messages = [
        {"role": "system", "content": STAGE2_ROOT_CAUSE_SYSTEM},
        {
            "role": "user",
            "content": (
                f"Track: {track} | Case: {res.get('case_id')} ({res.get('tier')})\n"
                f"Frozen Stage-1 Issues (diagnose each index 0..{len(indexed_issues) - 1}):\n"
                f"{json.dumps(indexed_issues, ensure_ascii=False, indent=2)}\n\n"
                f"Comment-Stripped Source Code:\n```\n{code_payload}\n```"
            ),
        },
    ]

    vlm_fn = getattr(_facade(), "call_vlm_chat", call_vlm_chat)
    resp = vlm_fn(cfg, messages, tools=None, max_tokens=DEFAULT_JUDGE_MAX_TOKENS, temperature=0.1)
    diagnosed_count, diag_error = 0, ""
    if resp.get("ok"):
        parsed = extract_json_dict((resp["message"].get("content") or "").strip())
        diag_list = parsed.get("diagnoses") if isinstance(parsed, dict) else None
        if isinstance(diag_list, list):
            for entry in diag_list:
                if not isinstance(entry, dict):
                    continue
                try:
                    idx = int(entry.get("index"))
                except Exception:
                    continue
                if 0 <= idx < len(issues):
                    rc = str(entry.get("root_cause") or "").strip()[:600]
                    fh = str(entry.get("fix_hint") or "").strip()[:400]
                    if rc:
                        issues[idx]["root_cause"] = rc
                        if fh:
                            issues[idx]["fix_hint"] = fh
                        diagnosed_count += 1
        else:
            diag_error = "invalid_stage2_json"
    else:
        diag_error = str(resp.get("error") or "stage2_vlm_failed")

    if before_sig != _frozen_stage1_signature(res):
        raise AssertionError("Stage-2 root-cause diagnosis mutated frozen Stage-1 score/verdict fields!")

    res["root_cause_diagnosis"] = {
        "ran": True, "comments_stripped": True, "issues_total": len(issues),
        "issues_diagnosed": diagnosed_count, "stage1_scores_frozen_verified": True,
        "error": diag_error, "elapsed_s": round(time.monotonic() - t0, 2),
    }
    return sanitize_no_host_paths(res)


def build_compatible_judge_json(active_result: dict[str, Any]) -> dict[str, Any]:
    """Build a `ws/judge.json`-compatible verdict payload from an Active Judge v2 result."""
    track = active_result.get("track") or ("threejs" if "animation_quality" in active_result else "blender")
    fifth_key = "animation_quality" if track == "threejs" else "multiview_consistency"
    shots = list(active_result.get("judge_shots") or [])
    if not shots:
        seen: list[str] = []
        for entry in active_result.get("inspection_log") or []:
            for s in entry.get("shots") or []:
                if s not in seen:
                    seen.append(s)
        shots = seen
    rcd = active_result.get("root_cause_diagnosis") or {}
    return sanitize_no_host_paths({
        "subject_visibility": active_result.get("subject_visibility"),
        "geometry_physics": active_result.get("geometry_physics"),
        "aesthetic_lighting": active_result.get("aesthetic_lighting"),
        "prompt_alignment": active_result.get("prompt_alignment"),
        fifth_key: active_result.get(fifth_key),
        "overall_score": active_result.get("overall_score"),
        "hard_defect": bool(active_result.get("hard_defect", False)),
        "defect_tags": list(active_result.get("defect_tags") or []),
        "verdict_note": str(active_result.get("verdict_note") or ""),
        "judge_model": active_result.get("judge_model"),
        "judge_mode": "active_v2",
        "total_steps": active_result.get("total_steps", 0),
        "total_shots": len(shots),
        "judge_shots": shots,
        "issues_found": copy.deepcopy(active_result.get("issues_found") or []),
        "inspection_log": copy.deepcopy(active_result.get("inspection_log") or []),
        "stage2_root_cause": copy.deepcopy(rcd) if rcd else None,
        "stage1_scores_frozen_verified": bool(rcd.get("stage1_scores_frozen_verified", True)),
    })


def evaluate_single_case_active(
    *,
    cfg: dict[str, str],
    case: dict[str, Any],
    ws: Path,
    arm_label: str,
    out_case_dir: Path | None = None,
    max_steps: int = DEFAULT_MAX_STEPS,
    diagnose_root_cause: bool = True,
    sandbox_image: str = DEFAULT_SANDBOX_IMAGE,
    blender_bin: str = DEFAULT_BLENDER_BIN,
    sandbox_memory: str = "16g",
    sandbox_pids_limit: int = 512,
    inspector_timeout: int = DEFAULT_INSPECTOR_TIMEOUT,
) -> dict[str, Any]:
    """Reusable single-case entry point for `run_bench_3d_multiturn.py --judge-mode active`."""
    ws_resolved = ws.resolve()
    target_dir = (out_case_dir or ws_resolved).resolve()
    target_dir.mkdir(parents=True, exist_ok=True)

    scene_html = ws_resolved / "scene.html"
    scene_glb = ws_resolved / "renders" / "scene.glb"
    scene_py = ws_resolved / "scene.py"
    artifact = {
        "case_id": case["id"], "track": case["track"], "tier": case["tier"],
        "arm_label": arm_label, "run_dir_name": ws_resolved.name, "run_ws": ws_resolved,
        "scene_html": scene_html if scene_html.is_file() else None,
        "scene_glb": scene_glb if scene_glb.is_file() else None,
        "scene_py": scene_py if scene_py.is_file() else None,
    }
    judge_fn = getattr(_facade(), "judge_single_artifact", judge_single_artifact)
    stage2_fn = getattr(_facade(), "diagnose_root_causes_stage2", diagnose_root_causes_stage2)

    res = judge_fn(
        cfg=cfg, case=case, artifact=artifact, out_case_dir=target_dir, max_steps=max_steps,
        sandbox_image=sandbox_image, blender_bin=blender_bin, sandbox_memory=sandbox_memory,
        sandbox_pids_limit=sandbox_pids_limit, inspector_timeout=inspector_timeout,
    )
    if diagnose_root_cause and "judge_error" not in (res.get("defect_tags") or []):
        res = stage2_fn(cfg=cfg, track=case["track"], stage1_result=res, artifact=artifact)
    (target_dir / "agentic_judge.json").write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return res
