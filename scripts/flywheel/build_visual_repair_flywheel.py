#!/usr/bin/env python3
"""Visual-Critique -> Surgical-Repair Context-Distillation & DPO Post-Training Flywheel.

Connects our decoupled active 3D inspector (`agentic_3d_judge.py`, Stage 1 visual shots
+ Stage 2 `root_cause` & `fix_hint`) to multimodal post-training formats (`ms-swift` / OpenAI messages):

1. `check-leak`:
   Hard-verifies a prompt file against frozen benchmark `forbidden_keys.json` (and case IDs/prompts)
   so zero benchmark leakage can ever enter training data.
2. `build-repair-brief`:
   Reads a completed `v0` artifact directory + its `agentic_judge.json` and emits an on-policy
   surgical repair instruction targeting `critical` + `major` issues (especially `material_lighting`
   and `prompt_alignment`).
3. `compile-dataset`:
   Pairs verified `(v0_dir, v1_dir)` runs (each with its own `agentic_judge.json`), enforces strict
   quality & gain gates (`v1.hard_defect == False`, `v1.aesthetic_lighting >= min_v1_aesthetic`,
   `Δaesthetic >= min_delta` or `Δoverall >= min_delta`), and exports:
     - `rft_context_distilled.jsonl`: Multimodal `messages` where the external judge is
       completely stripped and distilled into the model's own `<think>` visual self-critique + surgical
       code patch (jointly training Visual Critic + Visual Coder).
     - `dpo_visual_pairs.jsonl`: Turn-level DPO preference pairs (`chosen = v1`, `rejected = v0`)
       compatible with `ms-swift` Megatron/PyTorch DPO (`messages` + `rejected_response`).
     - `flywheel_manifest.json`: Auditable stats, defect-category coverage, and SHA-256 digests.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "scripts"))

import bench_config as _bcfg  # noqa: E402

_FW_DEFAULTS = _bcfg.load_bench_config().get("flywheel_gates", {})
DEFAULT_FORBIDDEN_JSON = PROJECT / "examples" / "sample_forbidden_keys.json"
DEFAULT_BENCH_CASES_JSON = PROJECT / "examples" / "sample_bench_cases.json"

SEVERITY_ORDER = {"critical": 0, "major": 1, "minor": 2}
PRIORITY_CATEGORIES = {
    "material_lighting": 0,
    "prompt_alignment": 1,
    "geometry": 2,
    "grounding": 3,
    "runtime": 4,
    "animation": 5,
    "interactivity": 6,
}


def _norm_text(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_forbidden_index(
    forbidden_json: Path = DEFAULT_FORBIDDEN_JSON,
    bench_cases_json: Path | None = DEFAULT_BENCH_CASES_JSON,
) -> dict[str, set[str]]:
    keys: set[str] = set()
    ids: set[str] = set()
    prompts_norm: set[str] = set()
    if forbidden_json.is_file():
        d = json.loads(forbidden_json.read_text(encoding="utf-8"))
        for c in d.get("cases") or []:
            if c.get("id"):
                ids.add(str(c["id"]).strip().lower())
            for k in c.get("keys") or []:
                keys.add(str(k).strip().lower())
    if bench_cases_json and bench_cases_json.is_file():
        d = json.loads(bench_cases_json.read_text(encoding="utf-8"))
        case_list = d if isinstance(d, list) else (d.get("cases") or [])
        for c in case_list:
            if c.get("id"):
                ids.add(str(c["id"]).strip().lower())
            pr = c.get("prompt") or ""
            if pr:
                pn = _norm_text(pr)
                prompts_norm.add(pn)
                keys.add(_sha256_text(pn))
                keys.add(_sha256_text(pr.strip()))
    return {"keys": keys, "ids": ids, "prompts_norm": prompts_norm}


def check_prompts_zero_leak(
    cases: list[dict[str, Any]],
    forbidden_idx: dict[str, set[str]],
) -> list[dict[str, str]]:
    collisions: list[dict[str, str]] = []
    seen_ids: set[str] = set()
    seen_prompts: set[str] = set()
    for c in cases:
        cid = str(c.get("id") or "").strip()
        cid_l = cid.lower()
        pr = str(c.get("prompt") or "").strip()
        pn = _norm_text(pr)
        h_raw = _sha256_text(pr)
        h_norm = _sha256_text(pn)
        if cid_l in forbidden_idx["ids"]:
            collisions.append({"id": cid, "reason": "case_id_in_forbidden_bench"})
        if pn in forbidden_idx["prompts_norm"] or h_raw in forbidden_idx["keys"] or h_norm in forbidden_idx["keys"]:
            collisions.append({"id": cid, "reason": "prompt_hash_in_forbidden_bench"})
        if cid_l in seen_ids:
            collisions.append({"id": cid, "reason": "duplicate_id_in_input"})
        if pn in seen_prompts:
            collisions.append({"id": cid, "reason": "duplicate_prompt_in_input"})
        seen_ids.add(cid_l)
        seen_prompts.add(pn)
    return collisions


def _sorted_issues(judge: dict[str, Any], max_issues: int = 5) -> list[dict[str, Any]]:
    issues = list(judge.get("issues_found") or [])
    issues.sort(
        key=lambda x: (
            SEVERITY_ORDER.get(str(x.get("severity", "minor")).lower(), 9),
            PRIORITY_CATEGORIES.get(str(x.get("category", "")).lower(), 9),
        )
    )
    return issues[:max_issues]


def build_surgical_repair_brief(
    prompt: str,
    track: str,
    judge_v0: dict[str, Any],
    *,
    max_issues: int = int(_FW_DEFAULTS.get("max_repair_issues", 4)),
) -> str:
    """Build an on-policy surgical repair instruction from agentic_judge.json."""
    issues = _sorted_issues(judge_v0, max_issues=max_issues)
    target_file = "scene.py" if track == "blender" else "scene.html"
    lines = [
        f"You are performing a surgical 1-2 turn visual quality upgrade on `{target_file}` for the task:",
        f"> {prompt}",
        "",
        f"Current render scores: overall={judge_v0.get('overall_score')}, "
        f"aesthetic_lighting={judge_v0.get('aesthetic_lighting')}, "
        f"prompt_alignment={judge_v0.get('prompt_alignment')}, "
        f"geometry_physics={judge_v0.get('geometry_physics')}.",
        "",
        "Fix ONLY the verified defects below (preserve working grounded geometry and clean runtime):",
    ]
    for idx, iss in enumerate(issues, 1):
        lines.append(
            f"{idx}. [{iss.get('severity', 'major').upper()} | {iss.get('category', 'general')}] "
            f"{iss.get('summary', '').strip()}"
        )
        if iss.get("evidence"):
            lines.append(f"   - Visual observation: {iss['evidence'].strip()}")
        if iss.get("root_cause"):
            lines.append(f"   - Code root cause: {iss['root_cause'].strip()}")
        if iss.get("fix_hint"):
            lines.append(f"   - Surgical fix: {iss['fix_hint'].strip()}")
    lines.extend(
        [
            "",
            "After applying minimal targeted edits, re-run `./render.sh` and inspect the updated renders to confirm every listed lighting, material, framing, and alignment defect is resolved with zero runtime errors.",
        ]
    )
    return "\n".join(lines)


def _select_primary_shots(
    v0_dir: Path,
    judge_v0: dict[str, Any],
    max_images: int = int(_FW_DEFAULTS.get("max_distilled_images", 3)),
) -> list[str]:
    """Select up to `max_images` real render images illustrating the top defects."""
    picked: list[str] = []
    seen: set[str] = set()
    for iss in _sorted_issues(judge_v0, max_issues=5):
        rel = str(iss.get("shot") or "").strip()
        if rel:
            cand = v0_dir / rel
            if cand.is_file() and str(cand) not in seen:
                picked.append(str(cand))
                seen.add(str(cand))
                if len(picked) >= max_images:
                    return picked
    for fallback in [
        "judge_shots/step00_hero.png",
        "judge_shots/step00_overview.png",
        "renders/hero.png",
        "renders/views.png",
        "renders/mid.png",
        "renders/orbit.png",
    ]:
        cand = v0_dir / fallback
        if cand.is_file() and str(cand) not in seen:
            picked.append(str(cand))
            seen.add(str(cand))
            if len(picked) >= max_images:
                return picked
    return picked


def _read_artifact_source(run_dir: Path, track: str) -> str | None:
    names = ["scene.py", "build_scene.py"] if track == "blender" else ["scene.html", "index.html"]
    for name in names:
        for cand in (run_dir / name, run_dir / "workspace" / name):
            if cand.is_file():
                return cand.read_text(encoding="utf-8", errors="replace")
    return None


def _distill_self_critique_thought(judge_v0: dict[str, Any], track: str) -> str:
    """Context distillation: convert external judge evidence into first-person Visual Critic <think>.

    Strictly omits any mention of external judges, scores, rubrics, or JSON schemas.
    """
    issues = _sorted_issues(judge_v0, max_issues=4)
    target = "scene.py" if track == "blender" else "scene.html"
    bullets = [
        f"Inspecting the rendered views of my current `{target}`, I notice several concrete visual and fidelity issues that I need to fix directly:"
    ]
    for idx, iss in enumerate(issues, 1):
        ev = (iss.get("evidence") or iss.get("summary") or "").strip()
        rc = (iss.get("root_cause") or "").strip()
        fh = (iss.get("fix_hint") or "").strip()
        line = f"{idx}. Visual defect ({iss.get('category', 'visual')}): {ev}"
        if rc:
            line += f" Looking at my code, this happens because {rc[0].lower() + rc[1:] if len(rc) > 1 else rc}"
        if fh:
            line += f" Plan: {fh}"
        bullets.append(line)
    bullets.append(
        f"I will apply these targeted lighting, material, framing, and detail fixes to `{target}` while keeping the grounded geometry and clean runtime intact."
    )
    return "\n".join(bullets)


def _format_code_response(thought: str, code: str, track: str) -> str:
    lang = "python" if track == "blender" else "html"
    return f"<think>\n{thought}\n</think>\n```{lang}\n{code.rstrip()}\n```"


def _build_distilled_samples(
    *,
    case_id: str,
    prompt: str,
    track: str,
    code_v0: str,
    code_v1: str,
    j0: dict[str, Any],
    images: list[str],
    meta: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    thought = _distill_self_critique_thought(j0, track)
    lang = "python" if track == "blender" else "html"
    target = "scene.py" if track == "blender" else "scene.html"
    img_tags = "\n".join("<image>" for _ in images)
    user_repair_turn = (
        f"Here are the rendered views of your current draft:\n{img_tags}\n\n"
        "Critically inspect the lighting, exposure, Cycles/PBR materials, camera framing, and prompt alignment "
        f"in these renders, then provide the complete upgraded `{target}` resolving every visual defect."
    )
    chosen_resp = _format_code_response(thought, code_v1, track)
    rejected_resp = _format_code_response(
        "The initial render looks acceptable as-is; keeping the current lighting, material, and framing setup.",
        code_v0,
        track,
    )
    system_msg = (
        "You are an expert 3D graphics engineer and technical art director. "
        "When shown rendered views of your own 3D code, carefully diagnose visual, lighting, material, "
        "framing, and prompt-alignment defects before applying precise surgical code upgrades."
    )
    messages = [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": f"```{lang}\n{code_v0.rstrip()}\n```"},
        {"role": "user", "content": user_repair_turn},
        {"role": "assistant", "content": chosen_resp},
    ]
    cats = sorted({str(x.get("category", "")) for x in (j0.get("issues_found") or []) if x.get("category")})
    rft_sample = {
        "id": f"{case_id}__visual_repair_rft",
        "messages": messages,
        "images": images,
        "meta": {"source": "visual_repair_flywheel", **meta, "categories_fixed": cats},
    }
    dpo_sample = {
        "id": f"{case_id}__visual_repair_dpo",
        "messages": list(messages),
        "rejected_response": rejected_resp,
        "images": images,
        "meta": {"source": "visual_repair_flywheel", **meta},
    }
    return rft_sample, dpo_sample


def evaluate_repair_pair(
    *,
    case_id: str,
    prompt: str,
    track: str,
    v0_dir: Path,
    v1_dir: Path,
    min_delta_aesthetic: float = float(_FW_DEFAULTS.get("min_delta_aesthetic", 1.0)),
    min_delta_overall: float = float(_FW_DEFAULTS.get("min_delta_overall", 0.8)),
    min_v1_aesthetic: float = float(_FW_DEFAULTS.get("min_v1_aesthetic", 7.0)),
    min_v1_overall: float = float(_FW_DEFAULTS.get("min_v1_overall", 7.5)),
) -> tuple[dict[str, Any] | None, dict[str, Any] | None, dict[str, Any]]:
    """Validate one (v0, v1) pair and return (rft_sample, dpo_sample, audit_meta)."""
    j0_path, j1_path = v0_dir / "agentic_judge.json", v1_dir / "agentic_judge.json"
    if not j0_path.is_file() or not j1_path.is_file():
        return None, None, {"case_id": case_id, "accepted": False, "reason": "missing_agentic_judge_json"}

    j0 = json.loads(j0_path.read_text(encoding="utf-8"))
    j1 = json.loads(j1_path.read_text(encoding="utf-8"))
    code_v0 = _read_artifact_source(v0_dir, track)
    code_v1 = _read_artifact_source(v1_dir, track)
    if not code_v0 or not code_v1:
        return None, None, {"case_id": case_id, "accepted": False, "reason": "missing_source_artifact"}
    if code_v0.strip() == code_v1.strip():
        return None, None, {"case_id": case_id, "accepted": False, "reason": "identical_v0_v1_code"}

    a0, a1 = float(j0.get("aesthetic_lighting") or 0.0), float(j1.get("aesthetic_lighting") or 0.0)
    o0, o1 = float(j0.get("overall_score") or 0.0), float(j1.get("overall_score") or 0.0)
    p0, p1 = float(j0.get("prompt_alignment") or 0.0), float(j1.get("prompt_alignment") or 0.0)
    da, do, dp = round(a1 - a0, 3), round(o1 - o0, 3), round(p1 - p0, 3)

    meta: dict[str, Any] = {
        "case_id": case_id, "track": track,
        "v0_overall": o0, "v1_overall": o1, "delta_overall": do,
        "v0_aesthetic": a0, "v1_aesthetic": a1, "delta_aesthetic": da,
        "v0_alignment": p0, "v1_alignment": p1, "delta_alignment": dp,
        "v1_hard_defect": bool(j1.get("hard_defect")),
    }
    if bool(j1.get("hard_defect")):
        meta.update({"accepted": False, "reason": "v1_has_hard_defect"})
        return None, None, meta
    if a1 < min_v1_aesthetic or o1 < min_v1_overall:
        meta.update({"accepted": False, "reason": "v1_below_absolute_quality_floor"})
        return None, None, meta
    if da < min_delta_aesthetic and do < min_delta_overall:
        meta.update({"accepted": False, "reason": "insufficient_verified_gain"})
        return None, None, meta
    if o1 < o0:
        meta.update({"accepted": False, "reason": "overall_regression"})
        return None, None, meta

    images = _select_primary_shots(v0_dir, j0)
    if not images:
        meta.update({"accepted": False, "reason": "no_v0_render_images_found"})
        return None, None, meta

    rft_sample, dpo_sample = _build_distilled_samples(
        case_id=case_id, prompt=prompt, track=track, code_v0=code_v0,
        code_v1=code_v1, j0=j0, images=images, meta=meta,
    )
    meta.update({"accepted": True, "reason": "ok", "image_count": len(images)})
    return rft_sample, dpo_sample, meta


def cmd_check_leak(args: argparse.Namespace) -> int:
    data = json.loads(args.prompts_json.read_text(encoding="utf-8"))
    cases = data if isinstance(data, list) else (data.get("cases") or [])
    fidx = load_forbidden_index(args.forbidden_json, args.bench_cases_json)
    collisions = check_prompts_zero_leak(cases, fidx)
    res = {
        "prompts_file": str(args.prompts_json),
        "case_count": len(cases),
        "tracks": dict(Counter(c.get("track") for c in cases)),
        "tiers": dict(Counter(c.get("tier") for c in cases)),
        "forbidden_keys_loaded": len(fidx["keys"]),
        "forbidden_ids_loaded": len(fidx["ids"]),
        "collisions": collisions,
        "zero_leak_ok": len(collisions) == 0,
    }
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0 if res["zero_leak_ok"] else 1


def cmd_build_repair_brief(args: argparse.Namespace) -> int:
    judge = json.loads((args.v0_dir / "agentic_judge.json").read_text(encoding="utf-8"))
    brief = build_surgical_repair_brief(args.prompt, args.track, judge, max_issues=args.max_issues)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(brief + "\n", encoding="utf-8")
    else:
        print(brief)
    return 0


def cmd_compile_dataset(args: argparse.Namespace) -> int:
    pairs_spec = json.loads(args.pairs_json.read_text(encoding="utf-8"))
    pairs = pairs_spec if isinstance(pairs_spec, list) else (pairs_spec.get("pairs") or [])
    fidx = load_forbidden_index(args.forbidden_json, args.bench_cases_json)
    collisions = check_prompts_zero_leak(pairs, fidx)
    if collisions:
        raise SystemExit(f"HARD FAIL: benchmark leakage detected in compile-dataset input: {collisions}")

    rft_rows: list[dict[str, Any]] = []
    dpo_rows: list[dict[str, Any]] = []
    audits: list[dict[str, Any]] = []

    for item in pairs:
        rft, dpo, meta = evaluate_repair_pair(
            case_id=item["id"],
            prompt=item["prompt"],
            track=item["track"],
            v0_dir=Path(item["v0_dir"]),
            v1_dir=Path(item["v1_dir"]),
            min_delta_aesthetic=args.min_delta_aesthetic,
            min_delta_overall=args.min_delta_overall,
            min_v1_aesthetic=args.min_v1_aesthetic,
            min_v1_overall=args.min_v1_overall,
        )
        audits.append(meta)
        if rft and dpo:
            rft_rows.append(rft)
            dpo_rows.append(dpo)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rft_path = args.out_dir / "rft_context_distilled.jsonl"
    dpo_path = args.out_dir / "dpo_visual_pairs.jsonl"
    rft_text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rft_rows)
    dpo_text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in dpo_rows)
    rft_path.write_text(rft_text, encoding="utf-8")
    dpo_path.write_text(dpo_text, encoding="utf-8")

    acc = [a for a in audits if a.get("accepted")]
    manifest = {
        "v": 1,
        "total_pairs": len(pairs),
        "accepted_pairs": len(acc),
        "accept_rate": round(len(acc) / max(len(pairs), 1), 4),
        "zero_leak_verified": True,
        "mean_delta_aesthetic": round(sum(a["delta_aesthetic"] for a in acc) / len(acc), 3) if acc else 0.0,
        "mean_delta_overall": round(sum(a["delta_overall"] for a in acc) / len(acc), 3) if acc else 0.0,
        "rejection_reasons": dict(Counter(a.get("reason") for a in audits if not a.get("accepted"))),
        "rft_jsonl": str(rft_path),
        "rft_sha256": _sha256_text(rft_text),
        "dpo_jsonl": str(dpo_path),
        "dpo_sha256": _sha256_text(dpo_text),
        "audits": audits,
    }
    (args.out_dir / "flywheel_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({k: v for k, v in manifest.items() if k != "audits"}, ensure_ascii=False, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_leak = sub.add_parser("check-leak")
    p_leak.add_argument("--prompts-json", type=Path, required=True)
    p_leak.add_argument("--forbidden-json", type=Path, default=DEFAULT_FORBIDDEN_JSON)
    p_leak.add_argument("--bench-cases-json", type=Path, default=DEFAULT_BENCH_CASES_JSON)
    p_leak.set_defaults(func=cmd_check_leak)

    p_brief = sub.add_parser("build-repair-brief")
    p_brief.add_argument("--v0-dir", type=Path, required=True)
    p_brief.add_argument("--prompt", required=True)
    p_brief.add_argument("--track", choices=["threejs", "blender"], required=True)
    p_brief.add_argument("--max-issues", type=int, default=4)
    p_brief.add_argument("--out", type=Path, default=None)
    p_brief.set_defaults(func=cmd_build_repair_brief)

    p_comp = sub.add_parser("compile-dataset")
    p_comp.add_argument("--pairs-json", type=Path, required=True)
    p_comp.add_argument("--out-dir", type=Path, required=True)
    p_comp.add_argument("--forbidden-json", type=Path, default=DEFAULT_FORBIDDEN_JSON)
    p_comp.add_argument("--bench-cases-json", type=Path, default=DEFAULT_BENCH_CASES_JSON)
    p_comp.add_argument("--min-delta-aesthetic", type=float, default=float(_FW_DEFAULTS.get("min_delta_aesthetic", 1.0)))
    p_comp.add_argument("--min-delta-overall", type=float, default=float(_FW_DEFAULTS.get("min_delta_overall", 0.8)))
    p_comp.add_argument("--min-v1-aesthetic", type=float, default=float(_FW_DEFAULTS.get("min_v1_aesthetic", 7.0)))
    p_comp.add_argument("--min-v1-overall", type=float, default=float(_FW_DEFAULTS.get("min_v1_overall", 7.5)))
    p_comp.set_defaults(func=cmd_compile_dataset)

    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
