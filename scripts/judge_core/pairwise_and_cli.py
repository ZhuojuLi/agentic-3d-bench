"""Blind pairwise A/B active judge, summary aggregators, and CLI entrypoint for `agentic_3d_judge`."""
from __future__ import annotations

import argparse
import json
import subprocess
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from judge_core.prompts_and_config import (
    DEFAULT_BLENDER_BIN,
    DEFAULT_CASES_JSON,
    DEFAULT_INSPECTOR_TIMEOUT,
    DEFAULT_JUDGE_MAX_TOKENS,
    DEFAULT_MAX_STEPS,
    DEFAULT_SANDBOX_IMAGE,
    PAIRWISE_ACTIVE_SYSTEM,
    _facade,
    assign_blind_slots,
    discover_run_artifacts,
    get_tool_schemas,
    load_cases_catalog,
    parse_arm_dir_spec,
    reject_symlink_chain,
    resolve_judge_config,
    sanitize_no_host_paths,
    unblind_pairwise_verdict,
)
from judge_core.sandbox import build_judge_sandbox_cmd, run_blender_inspector, run_threejs_inspector
from judge_core.single_and_stage2 import diagnose_root_causes_stage2, judge_single_artifact
from judge_core.vlm_verdict import (
    _build_assistant_history_msg,
    _compact_diagnostics_for_llm,
    _img_part,
    call_vlm_chat,
    parse_pairwise_verdict,
)


def _run_pairwise_slot_inspector(
    *,
    slot: str,
    prefix: str,
    args: dict[str, Any],
    track: str,
    slot_artifacts: dict[str, dict[str, Any]],
    last_shot_by_slot: dict[str, str | None],
    shots_dir: Path,
    sandbox_image: str,
    blender_bin: str,
    sandbox_memory: str,
    sandbox_pids_limit: int,
    inspector_timeout: int,
) -> tuple[dict[str, Any], dict[str, Any], list[tuple[str, Path]]]:
    js_fn = getattr(_facade(), "run_threejs_inspector", run_threejs_inspector)
    bl_fn = getattr(_facade(), "run_blender_inspector", run_blender_inspector)
    art = slot_artifacts[slot]
    cycles_avail = bool(track == "blender" and art["scene_py"] is not None)
    if track == "threejs":
        if art["scene_html"] is None:
            rep = {"runtime_clean": False, "canvas_non_empty": False, "errors": ["missing scene.html"], "shots": []}
        else:
            actions = (
                args["actions"]
                if isinstance(args.get("actions"), list) and args.get("actions")
                else [{"type": "overview", "name": "overview", "t_sec": 1.0, "capture": True}]
            )
            rep = js_fn(
                artifact_html=art["scene_html"], shots_dir=shots_dir, actions=actions,
                shot_prefix=prefix, prior_shot_name=last_shot_by_slot[slot], sandbox_image=sandbox_image,
                sandbox_memory=sandbox_memory, sandbox_pids_limit=sandbox_pids_limit, timeout_s=inspector_timeout,
            )
    else:
        req_src = str(args.get("source") or ("glb" if art["scene_glb"] is not None else "cycles_scene")).strip().lower()
        views = (
            args["views"]
            if isinstance(args.get("views"), list) and args.get("views")
            else [{"name": "hero", "azimuth_deg": 40.0, "elevation_deg": 24.0, "distance_scale": 1.0, "width": 640, "height": 480, "samples": 16}]
        )
        rep = bl_fn(
            artifact_glb=art["scene_glb"], artifact_py=art["scene_py"], source=req_src,
            shots_dir=shots_dir, views=views, shot_prefix=prefix, sandbox_image=sandbox_image,
            blender_bin=blender_bin, sandbox_memory=sandbox_memory,
            sandbox_pids_limit=sandbox_pids_limit, timeout_s=inspector_timeout,
        )
    diag = _compact_diagnostics_for_llm(track, rep, cycles_available=cycles_avail)
    imgs: list[tuple[str, Path]] = []
    for s in (rep.get("shots") or []):
        fn = s.get("filename")
        if fn and (shots_dir / fn).is_file():
            last_shot_by_slot[slot] = fn
            imgs.append((f"Candidate {slot} {s.get('name') or fn} (judge_shots/{fn})", shots_dir / fn))
    return rep, diag, imgs


def _execute_pairwise_tool_calls(
    *,
    tcs: list[dict[str, Any]],
    turn_idx: int,
    max_tool_turns: int,
    track: str,
    slot_artifacts: dict[str, dict[str, Any]],
    last_shot_by_slot: dict[str, str | None],
    shots_dir: Path,
    sandbox_image: str,
    blender_bin: str,
    sandbox_memory: str,
    sandbox_pids_limit: int,
    inspector_timeout: int,
    messages: list[dict[str, Any]],
    inspection_log: list[dict[str, Any]],
    all_shot_relpaths: list[str],
) -> None:
    turn_imgs: list[tuple[str, Path]] = []
    for call_i, tc in enumerate(tcs[:4]):
        tc_id = tc.get("id") or f"call_{turn_idx}_{call_i}"
        fn_block = tc.get("function") or {}
        fn_name = str(fn_block.get("name") or "")
        raw_args = fn_block.get("arguments") or "{}"
        try:
            args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
        except Exception:
            args = {}

        slot = str(args.get("candidate") or "A").strip().upper()
        if slot not in ("A", "B"):
            slot = "A"
        reason = str(args.get("reason") or f"step {turn_idx} inspection")
        prefix = f"cand{slot}_step{turn_idx:02d}" if call_i < 2 else f"cand{slot}_step{turn_idx:02d}_c{call_i}"
        _, diag, imgs = _run_pairwise_slot_inspector(
            slot=slot, prefix=prefix, args=args, track=track, slot_artifacts=slot_artifacts,
            last_shot_by_slot=last_shot_by_slot, shots_dir=shots_dir, sandbox_image=sandbox_image,
            blender_bin=blender_bin, sandbox_memory=sandbox_memory,
            sandbox_pids_limit=sandbox_pids_limit, inspector_timeout=inspector_timeout,
        )
        rels = [f"judge_shots/{p.name}" for _, p in imgs]
        all_shot_relpaths.extend(rels)
        turn_imgs.extend(imgs)

        inspection_log.append({
            "step": turn_idx, "candidate": slot, "tool": fn_name, "reason": reason,
            "params": {k: v for k, v in args.items() if k != "reason"},
            "diagnostics": diag, "shots": rels,
        })
        messages.append({
            "role": "tool", "tool_call_id": tc_id, "name": fn_name,
            "content": json.dumps({"candidate": slot, **diag}, ensure_ascii=False),
        })

    remaining = max_tool_turns - turn_idx
    ftxt = (
        f"Attached are {len(turn_imgs)} fresh inspection screenshot(s): "
        + ", ".join(lbl for lbl, _ in turn_imgs)
        + ". "
    )
    if remaining > 0:
        ftxt += f"{remaining} inspection turn(s) remaining; inspect further or output ONLY your blind JSON verdict now."
    else:
        ftxt += "Inspection budget complete. Output ONLY ONE valid blind pairwise JSON verdict object now."
    messages.append({
        "role": "user",
        "content": [{"type": "text", "text": ftxt}, *[_img_part(p) for _, p in turn_imgs]],
    })


def _build_pairwise_initial_messages(
    *,
    case: dict[str, Any],
    track: str,
    max_tool_turns: int,
    init_diag_by_slot: dict[str, dict[str, Any]],
    init_imgs_by_slot: dict[str, list[tuple[str, Path]]],
) -> list[dict[str, Any]]:
    checklist_txt = "\n".join(f"- {item}" for item in (case.get("checklist") or []))
    user_parts: list[dict[str, Any]] = [
        {
            "type": "text",
            "text": (
                f"Track: {track} | Tier: {case['tier']} ({case.get('category', '')})\n"
                f"Prompt: {case['prompt']}\nTechnical Checklist:\n{checklist_txt}\n\n"
                f"--- Candidate A Initial Diagnostics ---\n{json.dumps(init_diag_by_slot['A'], ensure_ascii=False, indent=2)}\n"
            ),
        },
        *[_img_part(p) for _, p in init_imgs_by_slot["A"]],
        {"type": "text", "text": f"--- Candidate B Initial Diagnostics ---\n{json.dumps(init_diag_by_slot['B'], ensure_ascii=False, indent=2)}\n"},
        *[_img_part(p) for _, p in init_imgs_by_slot["B"]],
        {
            "type": "text",
            "text": (
                f"You have up to {max_tool_turns} active inspection turns to compare Candidate A vs Candidate B "
                "(you may issue matched tool calls for both 'A' and 'B' in the same turn) before outputting your blind JSON verdict."
            ),
        },
    ]
    return [
        {"role": "system", "content": PAIRWISE_ACTIVE_SYSTEM},
        {"role": "user", "content": user_parts},
    ]


def judge_pairwise_artifacts(
    *,
    cfg: dict[str, str],
    case: dict[str, Any],
    arm_a_label: str,
    art_a: dict[str, Any],
    arm_b_label: str,
    art_b: dict[str, Any],
    out_case_dir: Path,
    seed: int = 42,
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

    blind = assign_blind_slots(case["id"], arm_a_label, arm_b_label, seed=seed)
    slot_artifacts = {"A": art_b if blind["swapped"] else art_a, "B": art_a if blind["swapped"] else art_b}
    last_shot_by_slot: dict[str, str | None] = {"A": None, "B": None}
    inspection_log: list[dict[str, Any]] = []
    all_shot_relpaths: list[str] = []

    init_diag_by_slot: dict[str, dict[str, Any]] = {}
    init_imgs_by_slot: dict[str, list[tuple[str, Path]]] = {}
    init_args = (
        {"actions": [{"type": "overview", "name": "overview", "t_sec": 1.0, "capture": True}]}
        if track == "threejs"
        else {"source": "glb", "views": [{"name": "hero", "azimuth_deg": 40.0, "elevation_deg": 24.0, "distance_scale": 1.0, "width": 640, "height": 480, "samples": 16}]}
    )
    for slot in ("A", "B"):
        _, diag, imgs = _run_pairwise_slot_inspector(
            slot=slot, prefix=f"cand{slot}_step00", args=init_args, track=track,
            slot_artifacts=slot_artifacts, last_shot_by_slot=last_shot_by_slot, shots_dir=shots_dir,
            sandbox_image=sandbox_image, blender_bin=blender_bin, sandbox_memory=sandbox_memory,
            sandbox_pids_limit=sandbox_pids_limit, inspector_timeout=inspector_timeout,
        )
        init_diag_by_slot[slot], init_imgs_by_slot[slot] = diag, imgs
        rels = [f"judge_shots/{p.name}" for _, p in imgs]
        all_shot_relpaths.extend(rels)
        inspection_log.append({
            "step": 0, "candidate": slot, "tool": "initial_overview",
            "reason": f"Initial overview capture for Candidate {slot}",
            "params": init_args, "diagnostics": diag, "shots": rels,
        })

    max_tool_turns = max(1, int(max_steps) - 1)
    tools = get_tool_schemas(track, pairwise=True)
    messages = _build_pairwise_initial_messages(
        case=case, track=track, max_tool_turns=max_tool_turns,
        init_diag_by_slot=init_diag_by_slot, init_imgs_by_slot=init_imgs_by_slot,
    )
    vlm_fn = getattr(_facade(), "call_vlm_chat", call_vlm_chat)
    pw_verdict: dict[str, Any] | None = None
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
            _execute_pairwise_tool_calls(
                tcs=tcs, turn_idx=turn_idx, max_tool_turns=max_tool_turns, track=track,
                slot_artifacts=slot_artifacts, last_shot_by_slot=last_shot_by_slot, shots_dir=shots_dir,
                sandbox_image=sandbox_image, blender_bin=blender_bin, sandbox_memory=sandbox_memory,
                sandbox_pids_limit=sandbox_pids_limit, inspector_timeout=inspector_timeout,
                messages=messages, inspection_log=inspection_log, all_shot_relpaths=all_shot_relpaths,
            )
            continue

        parsed = parse_pairwise_verdict(content_txt)
        if parsed is not None:
            pw_verdict = parsed
            break
        messages.append(_build_assistant_history_msg(msg))
        messages.append({
            "role": "user",
            "content": "Your response was not valid JSON matching the pairwise schema. Output ONLY ONE valid JSON object now.",
        })
        repair = vlm_fn(cfg, messages, tools=None, max_tokens=DEFAULT_JUDGE_MAX_TOKENS)
        if repair.get("ok"):
            pw_verdict = parse_pairwise_verdict((repair["message"].get("content") or "").strip())
            if pw_verdict is not None:
                break
        last_error = f"invalid_pairwise_json: {content_txt[:240]}"
        break

    if pw_verdict is None:
        pw_verdict = {
            "winner_slot": "TIE", "margin": "tie", "candidate_a_score": None, "candidate_b_score": None,
            "candidate_a_defects": ["judge_error"], "candidate_b_defects": ["judge_error"],
            "reason": f"Pairwise active judge failed: {last_error or 'no verdict emitted'}",
            "judge_error": True,
        }
    unblinded = unblind_pairwise_verdict(pw_verdict["winner_slot"], blind["swapped"], arm_a_label, arm_b_label)
    return sanitize_no_host_paths({
        "judge_mode": "agentic_pairwise_blind_v1", "judge_model": cfg["model"],
        "case_id": case["id"], "track": track, "tier": case["tier"],
        "baseline_arm": arm_a_label, "candidate_arm": arm_b_label,
        "swapped": blind["swapped"], "slot_assignment": blind["slot_to_arm"],
        "verdict": unblinded["verdict"], "winner_arm": unblinded["winner_arm"],
        **pw_verdict, "total_steps": steps_taken, "total_shots": len(all_shot_relpaths),
        "elapsed_s": round(time.monotonic() - t0, 2), "inspection_log": inspection_log,
    })


def aggregate_single_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    def _stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(rows)
        if n == 0:
            return {"n": 0}
        valid = [r for r in rows if "judge_error" not in (r.get("defect_tags") or [])]
        scores = [float(r["overall_score"]) for r in valid if isinstance(r.get("overall_score"), (int, float))]
        return {
            "n": n, "judged_ok": len(valid), "judge_errors": n - len(valid),
            "mean_overall_score": round(sum(scores) / len(scores), 2) if scores else None,
            "hard_defect_count": sum(1 for r in rows if r.get("hard_defect")),
            "total_issues_found": sum(len(r.get("issues_found") or []) for r in rows),
            "mean_steps": round(sum(int(r.get("total_steps") or 0) for r in rows) / n, 2),
            "mean_shots": round(sum(int(r.get("total_shots") or 0) for r in rows) / n, 2),
            "mean_elapsed_s": round(sum(float(r.get("elapsed_s") or 0.0) for r in rows) / n, 2),
        }

    arms = sorted({r["arm_label"] for r in records})
    by_arm: dict[str, Any] = {}
    for arm in arms:
        arows = [r for r in records if r["arm_label"] == arm]
        by_track: dict[str, Any] = {}
        for tr in ("threejs", "blender"):
            trows = [r for r in arows if r["track"] == tr]
            if trows:
                by_track[tr] = {
                    "overall": _stats(trows),
                    "by_tier": {
                        tier: _stats([r for r in trows if r["tier"] == tier])
                        for tier in ("L1", "L2", "L3", "L4") if any(r["tier"] == tier for r in trows)
                    },
                }
        by_arm[arm] = {"overall": _stats(arows), "by_track": by_track}
    return {
        "mode": "single_arm", "arms": arms, "total_records": len(records), "metrics": by_arm,
        "cases": [
            {
                "case_id": r["case_id"], "arm_label": r["arm_label"], "track": r["track"], "tier": r["tier"],
                "overall_score": r.get("overall_score"), "hard_defect": r.get("hard_defect"),
                "total_steps": r.get("total_steps"), "total_shots": r.get("total_shots"),
                "elapsed_s": r.get("elapsed_s"), "defect_tags": r.get("defect_tags") or [],
                "issues_found_count": len(r.get("issues_found") or []),
            }
            for r in sorted(records, key=lambda x: (x["arm_label"], x["track"], x["tier"], x["case_id"]))
        ],
    }


def aggregate_pairwise_summary(
    records: list[dict[str, Any]], arm_a_label: str, arm_b_label: str
) -> dict[str, Any]:
    def _gsb(rows: list[dict[str, Any]]) -> dict[str, Any]:
        c = Counter(r.get("verdict", "S") for r in rows)
        n = len(rows)
        return {
            "n": n, "G": c["G"], "S": c["S"], "B": c["B"],
            "win_rate_pct": round((c["G"] + 0.5 * c["S"]) / n * 100.0, 1) if n else None,
            "mean_steps": round(sum(int(r.get("total_steps") or 0) for r in rows) / n, 2) if n else 0,
            "mean_shots": round(sum(int(r.get("total_shots") or 0) for r in rows) / n, 2) if n else 0,
        }

    by_track: dict[str, Any] = {}
    for tr in ("threejs", "blender"):
        trows = [r for r in records if r["track"] == tr]
        if trows:
            by_track[tr] = {
                "overall": _gsb(trows),
                "by_tier": {
                    tier: _gsb([r for r in trows if r["tier"] == tier])
                    for tier in ("L1", "L2", "L3", "L4") if any(r["tier"] == tier for r in trows)
                },
            }
    return {
        "mode": "pairwise_blind", "baseline_arm": arm_a_label, "candidate_arm": arm_b_label,
        "overall": _gsb(records), "by_track": by_track,
        "cases": [
            {
                "case_id": r["case_id"], "track": r["track"], "tier": r["tier"],
                "verdict": r.get("verdict"), "winner_arm": r.get("winner_arm"), "margin": r.get("margin"),
                "swapped": r.get("swapped"), "total_steps": r.get("total_steps"), "total_shots": r.get("total_shots"),
            }
            for r in sorted(records, key=lambda x: (x["track"], x["tier"], x["case_id"]))
        ],
    }


def _is_valid_cached_judge(path: Path, pairwise: bool, require_root_cause: bool = False) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(doc, dict):
            return None
        if pairwise:
            return None if (doc.get("judge_error") or "verdict" not in doc) else doc
        if "judge_error" in (doc.get("defect_tags") or []) or not isinstance(doc.get("overall_score"), (int, float)):
            return None
        if require_root_cause and not bool((doc.get("root_cause_diagnosis") or {}).get("ran")):
            return None
        return doc
    except Exception:
        return None


def _build_judge_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Decoupled Active Artifact VLM Judge v2 for agentic-3d-bench.")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run-dir", type=Path, help="Single-arm mode: benchmark run output directory.")
    mode.add_argument("--arm-dir", action="append", help="Blind pairwise A/B mode (pass twice): LABEL=/path.")
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--cases-json", type=Path, default=DEFAULT_CASES_JSON)
    ap.add_argument("--track", choices=["threejs", "blender", "both"], default="both")
    ap.add_argument("--tiers", default="L1,L2,L3,L4")
    ap.add_argument("--cases", default="")
    ap.add_argument("--arm", default="")
    ap.add_argument("--judge-provider", choices=["default", "openai", "kimi", "deepseek"], default="default")
    ap.add_argument("--max-steps", type=int, default=DEFAULT_MAX_STEPS)
    ap.add_argument("--concurrency", type=int, default=2)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--sandbox-image", default=DEFAULT_SANDBOX_IMAGE)
    ap.add_argument("--sandbox-memory", default="16g")
    ap.add_argument("--sandbox-pids-limit", type=int, default=512)
    ap.add_argument("--blender-bin", default=DEFAULT_BLENDER_BIN)
    ap.add_argument("--inspector-timeout", type=int, default=DEFAULT_INSPECTOR_TIMEOUT)
    ap.add_argument("--diagnose-root-cause", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--dry-run", action="store_true")
    return ap


def _run_single_arm_cli(
    args: argparse.Namespace, cases_map: dict[str, dict[str, Any]], matches_fn: Any
) -> int:
    run_dir = args.run_dir.resolve()
    out_root = args.out_dir.resolve() if args.out_dir else None
    reject_symlink_chain(out_root if out_root is not None else run_dir)

    artifacts = [
        a for a in discover_run_artifacts(run_dir, cases_map, source_arm_filter=(args.arm or None))
        if matches_fn(cases_map[a["case_id"]])
    ]
    if not artifacts:
        raise SystemExit(f"No matching artifacts found under {run_dir / 'runs'}")

    if args.dry_run:
        previews = []
        for a in artifacts[:4]:
            c = cases_map[a["case_id"]]
            out_case = (out_root / "runs" / a["run_dir_name"]) if out_root else a["run_ws"]
            if c["track"] == "threejs" and a["scene_html"] is not None:
                cmd_prev = build_judge_sandbox_cmd(
                    container_name="bench3d-judge-dryrun", image=args.sandbox_image, track="threejs",
                    artifact_path=a["scene_html"], artifact_container_name="scene.html",
                    out_dir=out_case / "judge_shots",
                    inner_cmd=["/opt/node/bin/node", "/opt/bench/scripts/judge_inspect_threejs.cjs", "/artifact/scene.html", "/judge_out"],
                    memory=args.sandbox_memory, pids_limit=args.sandbox_pids_limit,
                )
            elif c["track"] == "blender" and (a["scene_glb"] is not None or a["scene_py"] is not None):
                art_p = a["scene_glb"] or a["scene_py"]
                art_nm = "scene.glb" if a["scene_glb"] is not None else "scene.py"
                cmd_prev = build_judge_sandbox_cmd(
                    container_name="bench3d-judge-dryrun", image=args.sandbox_image, track="blender",
                    artifact_path=art_p, artifact_container_name=art_nm, out_dir=out_case / "judge_shots",
                    inner_cmd=[f"/opt/blender/{Path(args.blender_bin).name}", "--background", "--factory-startup", "--threads", "8", "--python", "/opt/bench/scripts/judge_inspect_blender.py", "--", f"/artifact/{art_nm}", "/judge_out"],
                    blender_bin=args.blender_bin, memory=args.sandbox_memory, pids_limit=args.sandbox_pids_limit,
                )
            else:
                cmd_prev = []
            previews.append({
                "case_id": a["case_id"], "arm_label": a["arm_label"], "track": a["track"], "tier": a["tier"],
                "has_scene_html": a["scene_html"] is not None, "has_scene_glb": a["scene_glb"] is not None,
                "has_scene_py": a["scene_py"] is not None, "sandbox_cmd_preview": cmd_prev,
            })
        print(json.dumps({
            "dry_run": True, "mode": "single_arm", "selected_jobs": len(artifacts),
            "max_steps": args.max_steps, "diagnose_root_cause": bool(args.diagnose_root_cause),
            "sandbox_image": args.sandbox_image, "sample_jobs": previews,
        }, ensure_ascii=False, indent=2))
        return 0

    cfg = resolve_judge_config(args.judge_provider)
    judge_fn = getattr(_facade(), "judge_single_artifact", judge_single_artifact)
    stage2_fn = getattr(_facade(), "diagnose_root_causes_stage2", diagnose_root_causes_stage2)

    def _worker(art: dict[str, Any]) -> dict[str, Any]:
        c = cases_map[art["case_id"]]
        out_case = (out_root / "runs" / art["run_dir_name"]) if out_root else art["run_ws"]
        out_case.mkdir(parents=True, exist_ok=True)
        judge_p = out_case / "agentic_judge.json"
        if args.resume:
            cached = _is_valid_cached_judge(judge_p, pairwise=False, require_root_cause=args.diagnose_root_cause)
            if cached is not None:
                print(f"[SKIP cached] [{art['arm_label']}] {art['case_id']} score={cached.get('overall_score')} steps={cached.get('total_steps')}", flush=True)
                return cached
        res = judge_fn(
            cfg=cfg, case=c, artifact=art, out_case_dir=out_case, max_steps=args.max_steps,
            sandbox_image=args.sandbox_image, blender_bin=args.blender_bin,
            sandbox_memory=args.sandbox_memory, sandbox_pids_limit=args.sandbox_pids_limit,
            inspector_timeout=args.inspector_timeout,
        )
        if args.diagnose_root_cause and "judge_error" not in (res.get("defect_tags") or []):
            res = stage2_fn(cfg=cfg, track=c["track"], stage1_result=res, artifact=art)
        judge_p.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        rc_tag = ""
        if args.diagnose_root_cause:
            rcd = res.get("root_cause_diagnosis") or {}
            rc_tag = f" diag={rcd.get('issues_diagnosed', 0)}/{rcd.get('issues_total', len(res.get('issues_found') or []))}"
        print(
            f"[DONE] [{art['arm_label']}] {art['case_id']} ({art['tier']}) score={res.get('overall_score')} "
            f"hard_defect={res.get('hard_defect')} steps={res.get('total_steps')} shots={res.get('total_shots')}{rc_tag} ({res.get('elapsed_s')}s)",
            flush=True,
        )
        return res

    results: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as pool:
        for fut in as_completed([pool.submit(_worker, a) for a in artifacts]):
            results.append(fut.result())

    summary_doc = sanitize_no_host_paths({
        "v": 1, "judge_mode": "agentic_active_v2", "diagnose_root_cause": bool(args.diagnose_root_cause),
        "judge_model": cfg["model"], "generated_at": datetime.now(timezone.utc).isoformat(),
        **aggregate_single_summary(results),
    })
    summary_target = (out_root or run_dir) / "agentic_summary.json"
    summary_target.parent.mkdir(parents=True, exist_ok=True)
    summary_target.write_text(json.dumps(summary_doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary_doc, ensure_ascii=False, indent=2))
    return 0


def _run_pairwise_cli(
    ap: argparse.ArgumentParser,
    args: argparse.Namespace,
    cases_map: dict[str, dict[str, Any]],
    matches_fn: Any,
) -> int:
    specs = [parse_arm_dir_spec(s) for s in (args.arm_dir or [])]
    if len(specs) != 2:
        ap.error("--arm-dir must be provided exactly twice for blind pairwise A/B mode")
    if not args.out_dir:
        ap.error("--out-dir is required when using --arm-dir")
    out_root = args.out_dir.resolve()
    reject_symlink_chain(out_root)

    (lbl_a, src_a, dir_a), (lbl_b, src_b, dir_b) = specs
    arts_a = {a["case_id"]: a for a in discover_run_artifacts(dir_a, cases_map, source_arm_filter=src_a)}
    arts_b = {a["case_id"]: a for a in discover_run_artifacts(dir_b, cases_map, source_arm_filter=src_b)}
    common_ids = [cid for cid in cases_map if cid in arts_a and cid in arts_b and matches_fn(cases_map[cid])]
    if not common_ids:
        raise SystemExit(f"No common matching cases between {lbl_a} and {lbl_b}")

    if args.dry_run:
        plan = [
            {
                "case_id": cid, "track": cases_map[cid]["track"], "tier": cases_map[cid]["tier"],
                "swapped": assign_blind_slots(cid, lbl_a, lbl_b, seed=args.seed)["swapped"],
                "slot_assignment": assign_blind_slots(cid, lbl_a, lbl_b, seed=args.seed)["slot_to_arm"],
            }
            for cid in common_ids
        ]
        print(json.dumps({
            "dry_run": True, "mode": "pairwise_blind", "baseline_arm": lbl_a, "candidate_arm": lbl_b,
            "seed": args.seed, "selected_cases": len(common_ids), "sample_plan": plan[:8],
        }, ensure_ascii=False, indent=2))
        return 0

    cfg = resolve_judge_config(args.judge_provider)
    out_root.mkdir(parents=True, exist_ok=True)
    pw_fn = getattr(_facade(), "judge_pairwise_artifacts", judge_pairwise_artifacts)

    def _pw_worker(cid: str) -> dict[str, Any]:
        c = cases_map[cid]
        out_case = out_root / "cases" / cid
        out_case.mkdir(parents=True, exist_ok=True)
        judge_p = out_case / "agentic_judge.json"
        if args.resume:
            cached = _is_valid_cached_judge(judge_p, pairwise=True)
            if cached is not None:
                print(f"[SKIP cached] [PW] {cid} verdict={cached.get('verdict')} winner={cached.get('winner_arm')}", flush=True)
                return cached
        res = pw_fn(
            cfg=cfg, case=c, arm_a_label=lbl_a, art_a=arts_a[cid], arm_b_label=lbl_b, art_b=arts_b[cid],
            out_case_dir=out_case, seed=args.seed, max_steps=args.max_steps,
            sandbox_image=args.sandbox_image, blender_bin=args.blender_bin,
            sandbox_memory=args.sandbox_memory, sandbox_pids_limit=args.sandbox_pids_limit,
            inspector_timeout=args.inspector_timeout,
        )
        judge_p.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(
            f"[DONE] [PW] {cid} ({c['tier']}) verdict={res.get('verdict')} winner={res.get('winner_arm')} "
            f"margin={res.get('margin')} steps={res.get('total_steps')} shots={res.get('total_shots')} ({res.get('elapsed_s')}s)",
            flush=True,
        )
        return res

    pw_results: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as pool:
        for fut in as_completed([pool.submit(_pw_worker, cid) for cid in common_ids]):
            pw_results.append(fut.result())

    summary_doc = sanitize_no_host_paths({
        "v": 1, "judge_mode": "agentic_pairwise_blind_v1", "judge_model": cfg["model"],
        "generated_at": datetime.now(timezone.utc).isoformat(),
        **aggregate_pairwise_summary(pw_results, lbl_a, lbl_b),
    })
    (out_root / "agentic_summary.json").write_text(json.dumps(summary_doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary_doc, ensure_ascii=False, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = _build_judge_argparser()
    args = ap.parse_args(argv)
    want_tiers = {t.strip().upper() for t in args.tiers.split(",") if t.strip()}
    want_ids = {cid.strip() for cid in args.cases.split(",") if cid.strip()}
    _, cases_map = load_cases_catalog(args.cases_json)

    def _matches(c: dict[str, Any]) -> bool:
        return (
            (args.track == "both" or c["track"] == args.track)
            and c["tier"] in want_tiers
            and (not want_ids or c["id"] in want_ids)
        )

    if not args.dry_run:
        chk = subprocess.run(
            ["docker", "image", "inspect", args.sandbox_image],
            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, check=False,
        )
        if chk.returncode != 0:
            raise SystemExit(f"Docker sandbox image {args.sandbox_image!r} not found locally.")

    if args.run_dir:
        return _run_single_arm_cli(args, cases_map, _matches)
    return _run_pairwise_cli(ap, args, cases_map, _matches)
