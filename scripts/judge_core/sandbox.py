"""Hardened offline Docker sandbox execution for Three.js and Blender active inspectors."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

from judge_core.prompts_and_config import (
    DEFAULT_BLENDER_BIN,
    DEFAULT_INSPECTOR_TIMEOUT,
    DEFAULT_PLAYWRIGHT_BROWSERS_DIR,
    DEFAULT_SANDBOX_IMAGE,
    INSPECT_BLENDER_BVH_PY,
    INSPECT_BLENDER_PY,
    INSPECT_THREEJS_CJS,
    NODE_ROOT,
    PROJECT,
    _resolve_blender_path,
    sanitize_no_host_paths,
)


def build_judge_sandbox_cmd(
    *,
    container_name: str,
    image: str,
    track: str,
    artifact_path: Path,
    artifact_container_name: str,
    out_dir: Path,
    inner_cmd: list[str],
    blender_bin: str = DEFAULT_BLENDER_BIN,
    memory: str = "16g",
    pids_limit: int = 512,
    playwright_browsers_dir: Path | None = None,
) -> list[str]:
    """Build hardened offline Docker run command for active artifact inspection."""
    uid, gid = os.getuid(), os.getgid()
    pw_dir = (playwright_browsers_dir or DEFAULT_PLAYWRIGHT_BROWSERS_DIR).resolve()

    env_vars = {
        "HOME": "/home/sandbox",
        "TMPDIR": "/tmp",
        "LANG": "C.UTF-8",
        "PATH": "/opt/node/bin:/usr/local/bin:/usr/bin:/bin",
        "BENCH_DOCKER_SANDBOX": "1",
        "OMP_NUM_THREADS": "8",
        "OPENBLAS_NUM_THREADS": "8",
        "MKL_NUM_THREADS": "8",
        "NUMEXPR_NUM_THREADS": "8",
    }

    cmd: list[str] = [
        "docker", "run", "--rm", "--init", "--pull", "never",
        "--name", container_name,
        "--user", f"{uid}:{gid}",
        "--read-only",
        "--cap-drop", "ALL",
        "--security-opt", "no-new-privileges:true",
        "--memory", str(memory),
        "--pids-limit", str(pids_limit),
        "--shm-size", "1g",
        "--network", "none",
        "--tmpfs", "/tmp:rw,size=2g",
        "--tmpfs", f"/home/sandbox:rw,size=512m,uid={uid},gid={gid}",
        "-w", "/judge_out",
        "-v", f"{artifact_path.resolve()}:/artifact/{artifact_container_name}:ro",
        "-v", f"{out_dir.resolve()}:/judge_out:rw",
    ]

    if track == "threejs":
        env_vars["PLAYWRIGHT_BROWSERS_PATH"] = "/opt/ms-playwright"
        cmd.extend([
            "-v", f"{NODE_ROOT.resolve()}:/opt/node:ro",
            "-v", f"{(PROJECT / 'node_modules').resolve()}:/opt/bench/node_modules:ro",
            "-v", f"{INSPECT_THREEJS_CJS.resolve()}:/opt/bench/scripts/judge_inspect_threejs.cjs:ro",
            "-v", f"{pw_dir}:/opt/ms-playwright:ro",
        ])
    elif track == "blender":
        blender_dir = _resolve_blender_path(blender_bin).parent
        cmd.extend([
            "-v", f"{blender_dir}:/opt/blender:ro",
            "-v", f"{INSPECT_BLENDER_PY.resolve()}:/opt/bench/scripts/judge_inspect_blender.py:ro",
            "-v", f"{INSPECT_BLENDER_BVH_PY.resolve()}:/opt/bench/scripts/blender_inspect_bvh.py:ro",
        ])
    else:
        raise ValueError(f"Unsupported track: {track!r}")

    for k, v in env_vars.items():
        cmd.extend(["-e", f"{k}={v}"])
    cmd.append(image)
    cmd.extend(inner_cmd)
    return cmd


def _docker_force_rm(container_name: str) -> None:
    try:
        subprocess.run(
            ["docker", "rm", "-f", container_name],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=15,
            check=False,
        )
    except Exception:
        pass


def _make_container_name(tag: str) -> str:
    h = hashlib.sha256(f"{tag}:{time.time_ns()}:{os.getpid()}:{threading.get_ident()}".encode()).hexdigest()[:12]
    return f"bench3d-judge-{h}"


def _exec_container_and_read_report(
    *,
    cmd: list[str],
    cname: str,
    plan_path: Path,
    report_path: Path,
    timeout_s: int,
    fallback_inspector: str,
    extra_fallback_fields: dict[str, Any] | None = None,
    list_errors: bool = False,
) -> dict[str, Any]:
    timed_out = False
    stderr_tail = ""
    rc: int | None = None
    try:
        res = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout_s, check=False
        )
        rc = res.returncode
        stderr_tail = (res.stderr or "")[-600:]
    except subprocess.TimeoutExpired:
        timed_out = True
        _docker_force_rm(cname)
        rc = -9
    except BaseException:
        _docker_force_rm(cname)
        raise
    finally:
        if timed_out or rc is None:
            _docker_force_rm(cname)

    extra = extra_fallback_fields or {}
    report: dict[str, Any]
    if report_path.is_file():
        try:
            report = json.loads(report_path.read_text(encoding="utf-8"))
        except Exception as exc:
            err_val = [f"report_parse_error: {exc}"] if list_errors else f"report_parse_error: {exc}"
            report = {
                "inspector": fallback_inspector,
                **extra,
                "runtime_clean": False,
                "canvas_non_empty": False,
                ("errors" if list_errors else "error"): err_val,
                "shots": [],
            }
    else:
        msg = f"inspector_failed(rc={rc}, timed_out={timed_out}): {stderr_tail}"
        report = {
            "inspector": fallback_inspector,
            **extra,
            "runtime_clean": False,
            "canvas_non_empty": False,
            ("errors" if list_errors else "error"): [msg] if list_errors else msg,
            "shots": [],
        }

    for tmp_p in (plan_path, report_path):
        try:
            tmp_p.unlink(missing_ok=True)
        except OSError:
            pass
    return sanitize_no_host_paths(report)


def run_threejs_inspector(
    *,
    artifact_html: Path,
    shots_dir: Path,
    actions: list[dict[str, Any]],
    shot_prefix: str,
    prior_shot_name: str | None = None,
    sandbox_image: str = DEFAULT_SANDBOX_IMAGE,
    sandbox_memory: str = "16g",
    sandbox_pids_limit: int = 512,
    timeout_s: int = DEFAULT_INSPECTOR_TIMEOUT,
) -> dict[str, Any]:
    shots_dir.mkdir(parents=True, exist_ok=True)
    plan_name = f"._plan_{shot_prefix}.json"
    report_name = f"._report_{shot_prefix}.json"
    plan_path, report_path = shots_dir / plan_name, shots_dir / report_name
    plan_doc: dict[str, Any] = {
        "shot_prefix": shot_prefix,
        "viewport": {"width": 960, "height": 540},
        "max_shots": 3,
        "actions": actions[:8],
    }
    if prior_shot_name and (shots_dir / prior_shot_name).is_file():
        plan_doc["prior_shot"] = f"/judge_out/{prior_shot_name}"

    plan_path.write_text(json.dumps(plan_doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    cname = _make_container_name(f"js:{shot_prefix}")
    inner_cmd = [
        "/opt/node/bin/node",
        "/opt/bench/scripts/judge_inspect_threejs.cjs",
        "/artifact/scene.html",
        "/judge_out",
        "--plan", f"/judge_out/{plan_name}",
        "--report", report_name,
    ]
    cmd = build_judge_sandbox_cmd(
        container_name=cname, image=sandbox_image, track="threejs",
        artifact_path=artifact_html, artifact_container_name="scene.html",
        out_dir=shots_dir, inner_cmd=inner_cmd,
        memory=sandbox_memory, pids_limit=sandbox_pids_limit,
    )
    return _exec_container_and_read_report(
        cmd=cmd, cname=cname, plan_path=plan_path, report_path=report_path,
        timeout_s=timeout_s, fallback_inspector="threejs_active_v1", list_errors=True,
    )


def run_blender_inspector(
    *,
    artifact_glb: Path | None,
    artifact_py: Path | None,
    source: str,
    shots_dir: Path,
    views: list[dict[str, Any]],
    shot_prefix: str,
    sandbox_image: str = DEFAULT_SANDBOX_IMAGE,
    blender_bin: str = DEFAULT_BLENDER_BIN,
    sandbox_memory: str = "16g",
    sandbox_pids_limit: int = 512,
    timeout_s: int = DEFAULT_INSPECTOR_TIMEOUT,
) -> dict[str, Any]:
    shots_dir.mkdir(parents=True, exist_ok=True)
    eff_source = source if source in ("glb", "cycles_scene") else "glb"
    if eff_source == "glb" and artifact_glb is not None and artifact_glb.is_file():
        art_path, art_name = artifact_glb, "scene.glb"
    elif eff_source == "cycles_scene" and artifact_py is not None and artifact_py.is_file():
        art_path, art_name = artifact_py, "scene.py"
    elif artifact_glb is not None and artifact_glb.is_file():
        eff_source, art_path, art_name = "glb", artifact_glb, "scene.glb"
    elif artifact_py is not None and artifact_py.is_file():
        eff_source, art_path, art_name = "cycles_scene", artifact_py, "scene.py"
    else:
        return {
            "inspector": "blender_active_v1",
            "source": eff_source,
            "runtime_clean": False,
            "canvas_non_empty": False,
            "error": "No Blender artifact (scene.glb or scene.py) available.",
            "shots": [],
        }

    plan_name = f"._plan_{shot_prefix}.json"
    report_name = f"._report_{shot_prefix}.json"
    plan_path, report_path = shots_dir / plan_name, shots_dir / report_name
    plan_doc = {"shot_prefix": shot_prefix, "source": eff_source, "views": views[:4]}
    plan_path.write_text(json.dumps(plan_doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    cname = _make_container_name(f"bl:{shot_prefix}")
    blender_exe = Path(blender_bin).name
    inner_cmd = [
        f"/opt/blender/{blender_exe}", "--background", "--factory-startup", "--threads", "8",
        "--python", "/opt/bench/scripts/judge_inspect_blender.py", "--",
        f"/artifact/{art_name}", "/judge_out", "--source", eff_source,
        "--plan", f"/judge_out/{plan_name}", "--report", report_name,
    ]
    cmd = build_judge_sandbox_cmd(
        container_name=cname, image=sandbox_image, track="blender",
        artifact_path=art_path, artifact_container_name=art_name,
        out_dir=shots_dir, inner_cmd=inner_cmd, blender_bin=blender_bin,
        memory=sandbox_memory, pids_limit=sandbox_pids_limit,
    )
    return _exec_container_and_read_report(
        cmd=cmd, cname=cname, plan_path=plan_path, report_path=report_path,
        timeout_s=timeout_s, fallback_inspector="blender_active_v1",
        extra_fallback_fields={"source": eff_source}, list_errors=False,
    )
