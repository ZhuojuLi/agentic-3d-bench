# agentic-3d-bench
[![CI](https://github.com/ZhuojuLi/agentic-3d-bench/actions/workflows/ci.yml/badge.svg)](https://github.com/ZhuojuLi/agentic-3d-bench/actions/workflows/ci.yml) ![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue) ![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-green)
Hardened multi-turn 3D code-agent benchmark, two-stage black-box active multi-camera judge, and context-distilled visual-repair flywheel for Three.js r180 and Blender Cycles.
```mermaid
flowchart LR
  A["Hardened Sandbox<br/>--read-only · --cap-drop ALL"] --> B["3D Artifact<br/>scene.html / scene.glb / scene.py"]
  B --> S1["Stage 1: Black-Box Active Judge (--network none)<br/>set_camera · Timeline/HUD Diff · BVH Contact · OIDN"]
  S1 --> F["Frozen Stage-1 Verdict & Issues<br/>0 source code · 0 model names · blind A/B"]
  F --> S2["Stage 2: Comment-Stripped Diagnosis<br/>root_cause + fix_hint (byte-frozen score check)"]
  S2 --> R["Sanitized HTML Report + Distilled RFT / DPO"]
```
```bash
pip install -e ".[dev]"
pytest -q
python examples/run_synthetic_demo.py --out-dir /tmp/agentic_3d_demo
```

## What
`agentic-3d-bench` evaluates and improves multi-turn visual self-refinement 3D coding agents (`Write -> ./render.sh -> Read PNG -> Edit`) across **Three.js r180** and **Blender 4.2+/5.0+ Cycles** (`L1–L4`). It provides a container-hardened harness, a two-stage active multi-camera VLM judge, a zero-leak HTML report generator, and an on-policy `Visual-Critique -> Surgical-Repair` flywheel.

## Why
Single-view static grading misses occluded backfaces, floating parts (`z > 0`), mesh intersections, and broken controls. Conversely, exposing raw source code directly to a VLM judge invites comment-injection bias and leaks code style into visual scores. Decoupling Stage-1 black-box active multi-camera inspection from Stage-2 comment-stripped root-cause diagnosis preserves blind scoring while producing code-level training signal.

## Quickstart
Offline CPU test suite, zero-leak repository audit, and `<1s` synthetic demo (no GPU, Docker, or API key needed):
```bash
pip install -e ".[dev]"
pytest -q && python scripts/check_sanitization.py
python examples/run_synthetic_demo.py --out-dir /tmp/agentic_3d_demo
```
Live evaluation with Docker, Blender/Chromium, and an OpenAI-compatible VLM judge (`.env.example` -> `.env`):
```bash
docker build -f docker/Dockerfile.sandbox -t bench-3d-sandbox:local docker
python scripts/run_bench_3d_multiturn.py --cases-json examples/sample_bench_cases.json \
  --arm Candidate=your-model@http://127.0.0.1:8000 --sandbox docker --judge-mode active --out-dir ./runs/demo
```

## Architecture
- **Hardened Harness (`scripts/run_bench_3d_multiturn.py`, `scripts/bench_runner/`)**: Runs agents under `--read-only --cap-drop ALL --pids-limit 512` with local Three.js r180 interception and 4-view Blender Cycles + `.glb` export.
- **Two-Stage Active Judge v2 (`scripts/agentic_3d_judge.py`, `scripts/judge_core/`)**:
  - **Stage 1 (`--network none` Inspection)**: `judge_inspect_threejs.cjs` provides `set_camera`, clock scrubbing, and HUD diffs; `judge_inspect_blender.py` + `blender_inspect_bvh.py` compute `BVHTree` surface gaps (`gap_m`), OIDN renders, and anonymized light/shader telemetry for 5-D single-arm and blind A/B verdicts.
  - **Stage 2 (Frozen-Score Diagnosis)**: Strips comments (`strip_source_comments`), diagnoses `root_cause` + `fix_hint`, and asserts byte-identical Stage-1 score signatures (`_frozen_stage1_signature`).
- **Report Generator (`scripts/bench_3d_report_template.py`, `scripts/report_core/`)**: Emits static HTML + `report_data.json` while scrubbing host paths, RFC-1918 IPs, and tokens.
- **Visual-Repair Flywheel (`scripts/flywheel/`)**: Blocks SHA-256 benchmark collisions (`check-leak`), builds repair briefs, and compiles gated `(v0, v1)` pairs into context-distilled RFT and turn-level DPO JSONL.

## Verified Results
| Check / Artifact | Verified Metric |
|---|---|
| Offline test suite (`tests/`) | **32 / 32 passed** (`100%`, ~2.5s on CPU) |
| Repository hygiene scan (`scripts/check_sanitization.py`) | **0 findings** |
| Sample benchmark catalog (`examples/sample_bench_cases.json`) | **4 cases** (`2` Three.js + `2` Blender, `L2–L3`), **8** SHA-256 forbidden hashes |
| Visual-repair seed pool (`examples/visual_repair_seed_prompts.json`) | **32 prompts** (`16` Three.js + `16` Blender, `L2–L4`), **0** benchmark collisions |
| Synthetic quickstart (`examples/run_synthetic_demo.py`) | **< 0.2s** CPU runtime; Stage-1 score-freeze verified; HTML + RFT/DPO emitted |

## Limitations
- Offline tests and `run_synthetic_demo.py` run on CPU; live 3D rendering requires Docker, Blender 4.2+/5.0+, and Node.js (`playwright-core`, `three@0.180.0`).
- Private suites, raw trajectories, and `.env` secrets are excluded.

## License
Apache-2.0. See [LICENSE](LICENSE).
