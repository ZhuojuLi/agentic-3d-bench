"""Metrics aggregation, dashboard publishing wrapper, and CLI entrypoint for `run_bench_3d_multiturn`."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from bench_runner.sandbox_exec import run_one_case
from bench_runner.static_judge import (
    DEFAULT_BLENDER_BIN,
    DEFAULT_CASES_JSON,
    DEFAULT_SANDBOX_IMAGE,
    PROJECT,
    SCRIPTS_DIR,
    _facade,
    judge_pairwise_blind,
    reject_symlink_chain,
    resolve_effective_judge_mode,
    resolve_judge_config,
)

PUBLISH_LOCK = threading.Lock()


def aggregate_metrics(records: list[dict[str, Any]], arms: list[str]) -> dict[str, Any]:
    def _stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(rows)
        if n == 0:
            return {"n": 0}
        pass_n = sum(
            1 for r in rows
            if r.get("render", {}).get("runtime_clean") and r.get("render", {}).get("canvas_non_empty")
        )
        non_empty_n = sum(1 for r in rows if r.get("render", {}).get("canvas_non_empty"))
        vis_ref_n = sum(1 for r in rows if r.get("telemetry", {}).get("did_visual_refinement"))
        scores = [
            float(r["judge"]["overall_score"])
            for r in rows
            if isinstance(r.get("judge", {}).get("overall_score"), (int, float))
        ]
        turns = [int(r.get("telemetry", {}).get("turns") or 0) for r in rows]
        out_toks = [int(r.get("telemetry", {}).get("output_tokens") or 0) for r in rows]
        times = [float(r.get("elapsed_s") or 0.0) for r in rows]
        return {
            "n": n,
            "clean_pass": pass_n,
            "clean_pass_rate": round(pass_n / n * 100, 1),
            "non_empty": non_empty_n,
            "visual_refinement_rate": round(vis_ref_n / n * 100, 1),
            "mean_vlm": round(sum(scores) / len(scores), 2) if scores else None,
            "mean_turns": round(sum(turns) / n, 1),
            "mean_output_tokens": round(sum(out_toks) / n, 0),
            "mean_elapsed_s": round(sum(times) / n, 1),
        }

    out: dict[str, Any] = {}
    for arm in arms:
        arows = [r for r in records if r["arm_label"] == arm]
        by_track: dict[str, Any] = {}
        for tr in ("threejs", "blender"):
            trows = [r for r in arows if r["track"] == tr]
            if not trows:
                continue
            by_track[tr] = {
                "overall": _stats(trows),
                "by_tier": {
                    tier: _stats([r for r in trows if r["tier"] == tier])
                    for tier in ("L1", "L2", "L3", "L4")
                    if any(r["tier"] == tier for r in trows)
                },
            }
        out[arm] = {"overall": _stats(arows), "by_track": by_track}
    return out


def publish_html_dashboard(
    *,
    out_dir: Path,
    cases: list[dict[str, Any]],
    arms: list[str],
    records: list[dict[str, Any]],
    pairwise_map: dict[str, dict[str, Any]],
) -> Path:
    if str(SCRIPTS_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPTS_DIR))
    from bench_3d_report_template import publish_bench_dashboard

    return publish_bench_dashboard(
        out_dir=out_dir, cases=cases, arms=arms, records=records, pairwise_map=pairwise_map
    )


def parse_arm_spec(raw: str) -> tuple[str, str, str]:
    if "=" not in raw or "@" not in raw:
        raise ValueError(f"Invalid --arm spec {raw!r}; expected LABEL=MODEL@http://host:port")
    label, rest = raw.split("=", 1)
    model, base_url = rest.rsplit("@", 1)
    if not (label.strip() and model.strip() and base_url.startswith(("http://", "https://"))):
        raise ValueError(f"Invalid --arm spec {raw!r}")
    return label.strip(), model.strip(), base_url.strip()


def _build_runner_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Run tiered Three.js + Blender multi-turn visual self-refinement benchmark.")
    ap.add_argument("--cases-json", type=Path, default=DEFAULT_CASES_JSON)
    ap.add_argument("--track", choices=["threejs", "blender", "both"], default="both")
    ap.add_argument("--tiers", default="L1,L2,L3,L4", help="Comma-separated difficulty tiers (default: L1,L2,L3,L4).")
    ap.add_argument("--cases", default="", help="Optional comma-separated case IDs filter.")
    ap.add_argument("--arm", action="append", required=True, help="Repeatable arm spec: LABEL=MODEL@http://127.0.0.1:PORT")
    ap.add_argument("--concurrency-per-arm", type=int, default=2)
    ap.add_argument("--max-turns", type=int, default=0, help="Override per-tier recommended max turns (0=use tier default).")
    ap.add_argument("--timeout", type=int, default=0, help="Override per-tier recommended timeout_s (0=use tier default).")
    ap.add_argument("--effort", default="medium", help="Claude Code --effort level (default: medium).")
    ap.add_argument("--blender-bin", default=DEFAULT_BLENDER_BIN)
    ap.add_argument("--sandbox", choices=["host", "docker"], default="host")
    ap.add_argument("--sandbox-image", default=DEFAULT_SANDBOX_IMAGE)
    ap.add_argument("--sandbox-network", choices=["auto", "bridge", "host"], default="auto")
    ap.add_argument("--sandbox-memory", default="16g")
    ap.add_argument("--sandbox-pids-limit", type=int, default=512)
    ap.add_argument("--judge-provider", choices=["default", "openai", "kimi", "deepseek", "none"], default="default")
    ap.add_argument("--no-judge", action="store_true", help="Disable VLM judging (alias for --judge-provider none).")
    ap.add_argument("--judge-mode", choices=["active", "static"], default=None)
    ap.add_argument("--active-max-steps", type=int, default=5)
    ap.add_argument("--no-diagnose-root-cause", action="store_true")
    ap.add_argument("--pairwise", action="store_true")
    ap.add_argument("--out-dir", type=Path, required=True, help="Real output directory (no symlinks).")
    ap.add_argument("--dry-run", action="store_true")
    return ap


def _run_benchmark_pools(
    *,
    args: argparse.Namespace,
    arms: list[tuple[str, str, str]],
    arm_labels: list[str],
    selected: list[dict[str, Any]],
    blender_ver_label: str,
    judge_cfg: dict[str, str] | None,
    runs_root: Path,
    effective_judge_mode: str,
    diagnose_root_cause: bool,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    records: list[dict[str, Any]] = []
    rec_lock = threading.Lock()
    pairwise_map: dict[str, dict[str, Any]] = {}
    run_case_fn = getattr(_facade(), "run_one_case", run_one_case)
    pub_fn = getattr(_facade(), "publish_html_dashboard", publish_html_dashboard)
    pw_fn = getattr(_facade(), "judge_pairwise_blind", judge_pairwise_blind)

    def _run_arm_pool(lbl: str, mdl: str, url: str) -> None:
        with ThreadPoolExecutor(max_workers=max(1, args.concurrency_per_arm)) as pool:
            futs = [
                pool.submit(
                    run_case_fn, label=lbl, model=mdl, base_url=url, case=c,
                    max_turns_override=args.max_turns, timeout_override=args.timeout, effort=args.effort,
                    blender_bin=args.blender_bin, blender_ver_label=blender_ver_label, judge_cfg=judge_cfg,
                    runs_root=runs_root, sandbox=args.sandbox, sandbox_image=args.sandbox_image,
                    sandbox_network=args.sandbox_network, sandbox_memory=args.sandbox_memory,
                    sandbox_pids_limit=args.sandbox_pids_limit, judge_mode=effective_judge_mode,
                    active_max_steps=args.active_max_steps, diagnose_root_cause=diagnose_root_cause, dry_run=False,
                )
                for c in selected
            ]
            for fut in as_completed(futs):
                rec = fut.result()
                with rec_lock:
                    records.append(rec)
                    snap = list(records)
                with PUBLISH_LOCK:
                    pub_fn(out_dir=args.out_dir, cases=selected, arms=arm_labels, records=snap, pairwise_map=pairwise_map)

    with ThreadPoolExecutor(max_workers=len(arms)) as arm_pool:
        for af in [arm_pool.submit(_run_arm_pool, lbl, mdl, url) for lbl, mdl, url in arms]:
            af.result()

    if args.pairwise and len(arm_labels) == 2 and judge_cfg is not None:
        by_key = {(r["case_id"], r["arm_label"]): r for r in records}
        with ThreadPoolExecutor(max_workers=4) as pw_pool:
            pw_futs = {}
            for c in selected:
                ra, rb = by_key.get((c["id"], arm_labels[0])), by_key.get((c["id"], arm_labels[1]))
                if ra and rb:
                    pw_futs[pw_pool.submit(pw_fn, judge_cfg, c, arm_labels[0], ra, arm_labels[1], rb)] = c["id"]
            for fut in as_completed(pw_futs):
                pairwise_map[pw_futs[fut]] = fut.result()
    return records, pairwise_map


def main(argv: list[str] | None = None) -> int:
    args = _build_runner_argparser().parse_args(argv)
    reject_symlink_chain(args.out_dir)
    arms = [parse_arm_spec(x) for x in args.arm]
    arm_labels = [a[0] for a in arms]
    effective_provider = "none" if args.no_judge else args.judge_provider
    effective_judge_mode = resolve_effective_judge_mode(args.judge_mode, effective_provider, args.sandbox)
    diagnose_root_cause = not args.no_diagnose_root_cause

    if (args.sandbox == "docker" or effective_judge_mode == "active") and not args.dry_run:
        chk = subprocess.run(
            ["docker", "image", "inspect", args.sandbox_image],
            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, check=False,
        )
        if chk.returncode != 0:
            raise SystemExit(
                f"Docker sandbox image {args.sandbox_image!r} not found locally. "
                f"Build it first: docker build --network host -f {PROJECT / 'docker' / 'Dockerfile.sandbox'} -t {args.sandbox_image} {PROJECT / 'docker'}"
            )

    doc = json.loads(args.cases_json.read_text(encoding="utf-8"))
    want_tiers = {t.strip().upper() for t in args.tiers.split(",") if t.strip()}
    want_ids = {cid.strip() for cid in args.cases.split(",") if cid.strip()}
    selected = [
        c for c in doc["cases"]
        if (args.track == "both" or c["track"] == args.track)
        and c["tier"] in want_tiers
        and (not want_ids or c["id"] in want_ids)
    ]
    if not selected:
        raise SystemExit("No benchmark cases matched filter.")

    blender_ver_label = "5.0" if "5.0" in args.blender_bin else ("4.2" if "4.2" in args.blender_bin else "5.0")
    judge_cfg = None if args.dry_run else resolve_judge_config(effective_provider)
    runs_root = args.out_dir / "runs"

    if args.dry_run:
        plan = [
            run_one_case(
                label=lbl, model=mdl, base_url=url, case=c,
                max_turns_override=args.max_turns, timeout_override=args.timeout, effort=args.effort,
                blender_bin=args.blender_bin, blender_ver_label=blender_ver_label, judge_cfg=None,
                runs_root=runs_root, sandbox=args.sandbox, sandbox_image=args.sandbox_image,
                sandbox_network=args.sandbox_network, sandbox_memory=args.sandbox_memory,
                sandbox_pids_limit=args.sandbox_pids_limit, judge_mode=effective_judge_mode,
                active_max_steps=args.active_max_steps, diagnose_root_cause=diagnose_root_cause, dry_run=True,
            )
            for c in selected
            for lbl, mdl, url in arms
        ]
        print(json.dumps({
            "dry_run": True, "sandbox": args.sandbox, "judge_mode": effective_judge_mode,
            "active_max_steps": args.active_max_steps if effective_judge_mode == "active" else None,
            "diagnose_root_cause": diagnose_root_cause if effective_judge_mode == "active" else None,
            "selected_cases": len(selected), "arms": arm_labels,
            "total_jobs": len(plan), "sample_jobs": plan[:4],
        }, ensure_ascii=False, indent=2))
        return 0

    args.out_dir.mkdir(parents=True, exist_ok=True)
    runs_root.mkdir(parents=True, exist_ok=True)
    records, pairwise_map = _run_benchmark_pools(
        args=args, arms=arms, arm_labels=arm_labels, selected=selected,
        blender_ver_label=blender_ver_label, judge_cfg=judge_cfg, runs_root=runs_root,
        effective_judge_mode=effective_judge_mode, diagnose_root_cause=diagnose_root_cause,
    )
    pub_fn = getattr(_facade(), "publish_html_dashboard", publish_html_dashboard)
    index_p = pub_fn(out_dir=args.out_dir, cases=selected, arms=arm_labels, records=records, pairwise_map=pairwise_map)
    summary_all = {
        "v": 1, "suite": doc.get("suite"), "sandbox": args.sandbox,
        "sandbox_image": args.sandbox_image if args.sandbox == "docker" else None,
        "judge_mode": effective_judge_mode,
        "diagnose_root_cause": diagnose_root_cause if effective_judge_mode == "active" else None,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "arms": arm_labels, "selected_cases": len(selected),
        "metrics": aggregate_metrics(records, arm_labels),
        "pairwise": pairwise_map, "report_html": str(index_p),
    }
    (args.out_dir / "summary_all.json").write_text(json.dumps(summary_all, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary_all, ensure_ascii=False, indent=2))
    return 0
