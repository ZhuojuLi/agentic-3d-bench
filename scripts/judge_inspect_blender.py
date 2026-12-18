#!/usr/bin/env python3
"""
Active Offline Headless Blender 5.0 Artifact Inspector (v2) for `agentic_3d_judge.py`.

Upgrades over v1 (fairness & telemetry):
  (a) Mesh-surface BVH contact/floating check (`mathutils.bvhtree.BVHTree`) with AABB pre-filter
      and exact surface `gap_m` reporting via `blender_inspect_bvh`.
  (b) Cycles OIDN denoising (`OPENIMAGEDENOISE` with safe fallback), high ray bounces
      (`max>=8`, `transmission>=8`, `transparent>=8`, `volume>=2`), and sane default samples
      (32 inspection / 48 hero) so L3/L4 glass, iridescence, and dusk scenes render cleanly.
  (c) Smart lighting preservation: never injects studio lights when LIGHT objects, strong
      emissive materials (>0.5), or non-default world sky/env illumination exist; sets explicit
      `judge_lit` flag whenever studio lights are injected, and exports anonymized
      `light_inventory` & `material_node_summary` (zero user/model names!).
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import sys
import time
import traceback
from collections import Counter
from pathlib import Path
from typing import Any

import bpy
import mathutils
import numpy as np
from mathutils.bvhtree import BVHTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blender_inspect_bvh import (  # noqa: E402
    MAX_BVH_POLYS,
    MAX_SAMPLE_VERTS,
    _aabb_gap,
    _analyze_geometry_and_grounding,
    _build_mesh_bvh,
    _bvh_surface_distance,
    _clamp,
    _split_mesh_islands_with_bvh,
)

__all__ = [
    "BVHTree",
    "MAX_BVH_POLYS",
    "MAX_SAMPLE_VERTS",
    "_aabb_gap",
    "_analyze_geometry_and_grounding",
    "_build_mesh_bvh",
    "_bvh_surface_distance",
    "_clamp",
    "_split_mesh_islands_with_bvh",
    "main",
]


def _sanitize_slug(raw: Any, fallback: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9_-]+", "_", str(raw or "").strip()).strip("_")[:48]
    return s or fallback


def _parse_cli() -> tuple[Path, Path, dict[str, Any]]:
    if "--" not in sys.argv:
        raise SystemExit(
            "Usage: blender -b --factory-startup --threads 8 -P judge_inspect_blender.py -- <input_path> <out_dir> [--plan <plan.json>]"
        )
    argv = sys.argv[sys.argv.index("--") + 1 :]
    pos: list[str] = []
    opts: dict[str, Any] = {
        "source": None,
        "plan_path": None,
        "plan_json": None,
        "report_name": "inspect_report.json",
        "prefix": "",
    }
    i = 0
    while i < len(argv):
        tok = argv[i]
        if tok == "--source" and i + 1 < len(argv):
            opts["source"] = argv[i + 1].strip().lower()
            i += 2
        elif tok == "--plan" and i + 1 < len(argv):
            opts["plan_path"] = argv[i + 1]
            i += 2
        elif tok == "--plan-json" and i + 1 < len(argv):
            opts["plan_json"] = argv[i + 1]
            i += 2
        elif tok == "--report" and i + 1 < len(argv):
            opts["report_name"] = Path(argv[i + 1]).name
            i += 2
        elif tok == "--prefix" and i + 1 < len(argv):
            opts["prefix"] = _sanitize_slug(argv[i + 1], "")
            i += 2
        elif not tok.startswith("-"):
            pos.append(tok)
            i += 1
        else:
            i += 1
    if len(pos) < 2:
        raise SystemExit("Expected <input_path> and <out_dir>")
    return Path(pos[0]).resolve(), Path(pos[1]).resolve(), opts


def _load_plan(opts: dict[str, Any]) -> dict[str, Any]:
    raw: Any = None
    if opts.get("plan_path"):
        raw = json.loads(Path(opts["plan_path"]).read_text(encoding="utf-8"))
    elif opts.get("plan_json"):
        raw = json.loads(opts["plan_json"])
    else:
        raw = {
            "views": [
                {
                    "name": "hero", "azimuth_deg": 40.0, "elevation_deg": 24.0,
                    "distance_scale": 1.15, "target_offset": [0.0, 0.0, 0.0],
                    "lens_mm": 50.0, "width": 768, "height": 512, "samples": 48,
                }
            ]
        }
    if isinstance(raw, list):
        raw = {"views": raw}
    if not isinstance(raw, dict):
        raw = {"views": []}
    views = raw.get("views")
    if not isinstance(views, list) or not views:
        views = [{"name": "hero", "azimuth_deg": 40.0, "elevation_deg": 24.0, "distance_scale": 1.15, "samples": 48}]
    return {
        "shot_prefix": opts.get("prefix") or _sanitize_slug(raw.get("shot_prefix") or "", ""),
        "source": opts.get("source") or (str(raw.get("source") or "").strip().lower() or None),
        "views": views[:6],
    }


def _color_temp_tag(rgb: tuple[float, ...]) -> str:
    r, _, b = rgb[0], rgb[1], rgb[2]
    if r > b + 0.08:
        return "warm"
    if b > r + 0.08:
        return "cool"
    return "neutral"


def _inspect_principled_node(node: Any) -> tuple[bool, bool, bool, bool]:
    mat_emissive = False
    em_st = node.inputs.get("Emission Strength")
    em_col = node.inputs.get("Emission Color") or node.inputs.get("Emission")
    if em_st is not None:
        em_bright = True
        if em_col is not None and not em_col.is_linked:
            em_bright = sum(list(em_col.default_value[:3])) > 0.02
        if em_bright and (em_st.is_linked or float(em_st.default_value) > 0.5):
            mat_emissive = True
    tr = node.inputs.get("Transmission Weight") or node.inputs.get("Transmission")
    mat_trans = bool(tr is not None and (tr.is_linked or float(tr.default_value) > 0.05))
    mt = node.inputs.get("Metallic")
    mat_metal = bool(mt is not None and (mt.is_linked or float(mt.default_value) >= 0.5))
    ct = node.inputs.get("Coat Weight") or node.inputs.get("Clearcoat")
    an = node.inputs.get("Anisotropic")
    mat_irid = bool(
        (ct is not None and (ct.is_linked or float(ct.default_value) > 0.1))
        or (an is not None and (an.is_linked or float(an.default_value) > 0.1))
    )
    return mat_emissive, mat_trans, mat_metal, mat_irid


def _inspect_world_telemetry() -> dict[str, Any]:
    world = bpy.context.scene.world
    world_has_nodes = bool(world and world.node_tree)
    world_bg_strength = 0.0
    world_has_sky_or_env = False
    world_has_volume = False
    world_is_non_default = False

    if world and world.node_tree:
        for node in world.node_tree.nodes:
            if node.bl_idname in ("ShaderNodeTexSky", "ShaderNodeTexEnvironment", "ShaderNodeTexGradient", "ShaderNodeTexNoise"):
                world_has_sky_or_env = True
            elif node.bl_idname in ("ShaderNodeVolumeScatter", "ShaderNodeVolumePrincipled"):
                world_has_volume = True
            elif node.bl_idname == "ShaderNodeBackground":
                st = node.inputs.get("Strength")
                col_in = node.inputs.get("Color")
                if st is not None:
                    world_bg_strength = round(float(st.default_value), 3) if not st.is_linked else 1.0
                if col_in is not None and col_in.is_linked:
                    world_has_sky_or_env = True
                    world_is_non_default = True
                elif col_in is not None:
                    c = list(col_in.default_value[:3])
                    if max(abs(x - 0.050876) for x in c) > 0.03 or abs(world_bg_strength - 1.0) > 0.05:
                        world_is_non_default = True
    return {
        "world_has_nodes": world_has_nodes,
        "world_bg_strength": world_bg_strength,
        "world_has_sky_or_env": world_has_sky_or_env,
        "world_has_volume": world_has_volume,
        "world_is_non_default": world_is_non_default,
    }


def _collect_lighting_and_material_telemetry() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Collect 100% anonymized light & shader node telemetry (zero user/model names)."""
    lights_out: list[dict[str, Any]] = []
    for obj in bpy.data.objects:
        if obj.type != "LIGHT" or obj.hide_render or obj.data is None:
            continue
        col = tuple(round(float(c), 3) for c in obj.data.color[:3])
        lights_out.append({
            "type": str(obj.data.type),
            "energy": round(float(obj.data.energy), 2),
            "color_rgb": list(col),
            "color_temp_tag": _color_temp_tag(col),
        })

    used_mats: set[bpy.types.Material] = set()
    for obj in bpy.data.objects:
        if obj.hide_render or obj.type not in {"MESH", "CURVE", "SURFACE", "META", "FONT"}:
            continue
        for slot in getattr(obj, "material_slots", ()):
            if slot.material is not None:
                used_mats.add(slot.material)

    node_counts: Counter[str] = Counter()
    emissive_count, transmissive_count, metallic_count, iridescent_count = 0, 0, 0, 0

    for mat in used_mats:
        if not mat.node_tree:
            continue
        m_em, m_tr, m_mt, m_ir = False, False, False, False
        for node in mat.node_tree.nodes:
            node_counts[node.bl_idname.replace("ShaderNode", "")] += 1
            if node.bl_idname == "ShaderNodeEmission":
                st = node.inputs.get("Strength")
                if st is not None and (st.is_linked or float(st.default_value) > 0.5):
                    m_em = True
            elif node.bl_idname == "ShaderNodeBsdfGlass":
                m_tr = True
            elif node.bl_idname in ("ShaderNodeLayerWeight", "ShaderNodeFresnel"):
                m_ir = True
            elif node.bl_idname == "ShaderNodeBsdfPrincipled":
                pe, pt, pm, pi = _inspect_principled_node(node)
                m_em, m_tr, m_mt, m_ir = m_em or pe, m_tr or pt, m_mt or pm, m_ir or pi
        emissive_count += int(m_em)
        transmissive_count += int(m_tr)
        metallic_count += int(m_mt)
        iridescent_count += int(m_ir)

    mat_summary = {
        "material_count": len(used_mats),
        "node_type_counts": dict(sorted(node_counts.items())),
        "emissive_material_count": emissive_count,
        "transmissive_material_count": transmissive_count,
        "metallic_material_count": metallic_count,
        "iridescent_or_fresnel_count": iridescent_count,
        **_inspect_world_telemetry(),
    }
    return lights_out[:20], mat_summary


def _ensure_lighting_and_world(
    center: mathutils.Vector,
    radius: float,
    light_inventory: list[dict[str, Any]],
    mat_summary: dict[str, Any],
) -> tuple[bool, bool]:
    """Preserve author lighting/emissives/world sky whenever present. Returns `(has_custom_lights, judge_lit)`."""
    has_world_lighting = bool(
        mat_summary.get("world_has_sky_or_env")
        or (mat_summary.get("world_is_non_default") and mat_summary.get("world_bg_strength", 0.0) >= 0.35)
    )
    if len(light_inventory) > 0 or mat_summary.get("emissive_material_count", 0) > 0 or has_world_lighting:
        return True, False

    scene = bpy.context.scene
    if scene.world is None:
        scene.world = bpy.data.worlds.new("JudgeWorld")
    world = scene.world
    if world.node_tree is None:
        world.use_nodes = True
    bg = world.node_tree.nodes.get("Background") if world.node_tree else None
    if bg is not None:
        bg.inputs[0].default_value = (0.18, 0.20, 0.24, 1.0)
        bg.inputs[1].default_value = 0.9

    sun_data = bpy.data.lights.new("JudgeKeySun", type="SUN")
    sun_data.energy = 3.0
    sun_data.angle = math.radians(4.0)
    sun_obj = bpy.data.objects.new("JudgeKeySun", sun_data)
    scene.collection.objects.link(sun_obj)
    key_pos = center + mathutils.Vector((2.0 * radius, -2.0 * radius, 2.8 * radius))
    sun_obj.location = key_pos
    sun_obj.rotation_euler = (center - key_pos).to_track_quat("-Z", "Y").to_euler()

    area_scale = max(0.3, radius * radius)
    for name, offset, energy, color in [
        ("JudgeFill", (-2.6 * radius, -1.8 * radius, 1.6 * radius), 180.0 * area_scale, (0.85, 0.92, 1.0)),
        ("JudgeRim", (-1.5 * radius, 2.8 * radius, 2.2 * radius), 240.0 * area_scale, (1.0, 0.95, 0.88)),
        ("JudgeBackFill", (1.6 * radius, 2.4 * radius, 1.2 * radius), 110.0 * area_scale, (0.92, 0.95, 1.0)),
    ]:
        ldata = bpy.data.lights.new(name, type="AREA")
        ldata.energy, ldata.size, ldata.color = energy, max(0.5, radius * 1.4), color
        lobj = bpy.data.objects.new(name, ldata)
        scene.collection.objects.link(lobj)
        lobj.location = center + mathutils.Vector(offset)
        lobj.rotation_euler = (center - lobj.location).to_track_quat("-Z", "Y").to_euler()
    return False, True


def _configure_cycles_quality(scene: bpy.types.Scene) -> dict[str, Any]:
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.max_bounces = max(int(getattr(scene.cycles, "max_bounces", 0)), 8)
    scene.cycles.diffuse_bounces = max(int(getattr(scene.cycles, "diffuse_bounces", 0)), 4)
    scene.cycles.glossy_bounces = max(int(getattr(scene.cycles, "glossy_bounces", 0)), 4)
    scene.cycles.transmission_bounces = max(int(getattr(scene.cycles, "transmission_bounces", 0)), 8)
    scene.cycles.transparent_max_bounces = max(int(getattr(scene.cycles, "transparent_max_bounces", 0)), 8)
    scene.cycles.volume_bounces = max(int(getattr(scene.cycles, "volume_bounces", 0)), 2)

    denoising_enabled, denoiser_used = False, "NONE"
    try:
        scene.cycles.use_denoising = True
        try:
            scene.cycles.denoiser = "OPENIMAGEDENOISE"
        except Exception:
            pass
        if getattr(scene.cycles, "use_denoising", False):
            denoising_enabled = True
            denoiser_used = str(getattr(scene.cycles, "denoiser", "OPENIMAGEDENOISE"))
    except Exception:
        denoising_enabled = False
        try:
            scene.cycles.use_denoising = False
        except Exception:
            pass

    return {
        "denoising_enabled": denoising_enabled,
        "denoiser": denoiser_used,
        "cycles_bounces": {
            "max_bounces": int(scene.cycles.max_bounces),
            "diffuse_bounces": int(scene.cycles.diffuse_bounces),
            "glossy_bounces": int(scene.cycles.glossy_bounces),
            "transmission_bounces": int(scene.cycles.transmission_bounces),
            "transparent_max_bounces": int(scene.cycles.transparent_max_bounces),
            "volume_bounces": int(scene.cycles.volume_bounces),
        },
    }


def _look_at(cam_obj: bpy.types.Object, target: mathutils.Vector, dist: float, az_deg: float, el_deg: float) -> None:
    az = math.radians(az_deg)
    el = math.radians(_clamp(el_deg, -89.0, 89.0))
    cam_obj.location = (
        target.x + dist * math.cos(el) * math.cos(az),
        target.y - dist * math.cos(el) * math.sin(az),
        target.z + dist * math.sin(el),
    )
    cam_obj.rotation_euler = (target - cam_obj.location).to_track_quat("-Z", "Y").to_euler()


def _image_pixel_metrics(png_path: Path, expected_w: int, expected_h: int) -> tuple[float, float, bool]:
    img = bpy.data.images.load(str(png_path), check_existing=False)
    try:
        arr = np.asarray(img.pixels[:], dtype=np.float32).reshape((expected_h, expected_w, 4))
    finally:
        bpy.data.images.remove(img)
    rgb = np.clip(arr[:, :, :3], 0.0, 1.0) * 255.0
    lum = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    h, w = lum.shape
    crop = lum[int(h * 0.1) : int(h * 0.9), int(w * 0.1) : int(w * 0.9)]
    mean_lum = float(crop.mean()) if crop.size else 0.0
    center_std = float(crop.std()) if crop.size else 0.0
    return mean_lum, center_std, center_std >= 3.5


def _render_plan_views(
    *,
    scene: bpy.types.Scene,
    plan: dict[str, Any],
    out_dir: Path,
    center: mathutils.Vector,
    radius: float,
    user_cam: bpy.types.Object | None,
    judge_lit: bool,
    cycles_info: dict[str, Any],
) -> list[dict[str, Any]]:
    cam_data = bpy.data.cameras.new("_JudgeCam")
    cam_data.clip_start = max(0.002, radius * 0.003)
    cam_data.clip_end = max(1000.0, radius * 60.0)
    cam_obj = bpy.data.objects.new("_JudgeCam", cam_data)
    scene.collection.objects.link(cam_obj)

    base_dist = max(0.4, radius * 2.9)
    used_names: set[str] = set()
    prefix = plan["shot_prefix"]
    shots: list[dict[str, Any]] = []

    for vi, raw_view in enumerate(plan["views"]):
        v = raw_view if isinstance(raw_view, dict) else {}
        vname = _sanitize_slug(v.get("name") or f"view_{vi}", f"view_{vi}")
        stem = f"{prefix}_{vname}" if prefix else vname
        suffix = 1
        while stem in used_names:
            stem = f"{prefix}_{vname}_{suffix}" if prefix else f"{vname}_{suffix}"
            suffix += 1
        used_names.add(stem)
        filename = f"{stem}.png"
        out_png = out_dir / filename

        az_deg = float(v.get("azimuth_deg", 40.0))
        el_deg = _clamp(float(v.get("elevation_deg", 22.0)), -89.0, 89.0)
        dist_scale = _clamp(float(v.get("distance_scale", 1.0)), 0.2, 4.0)
        lens_mm = _clamp(float(v.get("lens_mm", 50.0)), 18.0, 150.0)
        width = int(_clamp(float(v.get("width", 640)), 256, 1024))
        height = int(_clamp(float(v.get("height", 480)), 256, 1024))
        use_scene_cam = bool(v.get("use_scene_camera", False)) and user_cam is not None
        default_samples = 48 if (use_scene_cam or vname in ("hero", "authored_hero")) else 32
        samples = int(_clamp(float(v.get("samples", default_samples)), 16, 64))

        raw_off = v.get("target_offset")
        off_norm = (
            [_clamp(float(raw_off[k]), -1.5, 1.5) for k in range(3)]
            if isinstance(raw_off, (list, tuple)) and len(raw_off) == 3
            else [0.0, 0.0, 0.0]
        )
        target = center + mathutils.Vector((off_norm[0] * radius, off_norm[1] * radius, off_norm[2] * radius))
        dist = max(0.15, base_dist * dist_scale)

        scene.render.resolution_x, scene.render.resolution_y = width, height
        scene.cycles.samples = samples
        scene.render.filepath = str(out_png)
        used_scene_cam_actual = False
        try:
            if use_scene_cam:
                scene.camera = user_cam
                bpy.ops.render.render(write_still=True)
                mean_lum, center_std, non_empty_px = _image_pixel_metrics(out_png, width, height)
                if non_empty_px:
                    used_scene_cam_actual = True
                else:
                    cam_data.lens = lens_mm
                    _look_at(cam_obj, target, dist, az_deg, el_deg)
                    scene.camera = cam_obj
                    bpy.ops.render.render(write_still=True)
                    mean_lum, center_std, non_empty_px = _image_pixel_metrics(out_png, width, height)
            else:
                cam_data.lens = lens_mm
                _look_at(cam_obj, target, dist, az_deg, el_deg)
                scene.camera = cam_obj
                bpy.ops.render.render(write_still=True)
                mean_lum, center_std, non_empty_px = _image_pixel_metrics(out_png, width, height)
        except Exception:
            if not cycles_info.get("denoising_enabled"):
                raise
            scene.cycles.use_denoising = False
            cycles_info["denoising_enabled"] = False
            cycles_info["denoiser"] = "FALLBACK_OFF"
            cam_data.lens = lens_mm
            _look_at(cam_obj, target, dist, az_deg, el_deg)
            scene.camera = user_cam if use_scene_cam else cam_obj
            bpy.ops.render.render(write_still=True)
            mean_lum, center_std, non_empty_px = _image_pixel_metrics(out_png, width, height)
            used_scene_cam_actual = bool(use_scene_cam and non_empty_px)

        digest = hashlib.sha256(out_png.read_bytes()).hexdigest()[:16]
        shots.append({
            "name": vname, "filename": filename, "used_scene_camera": used_scene_cam_actual,
            "judge_lit": judge_lit, "azimuth_deg": round(az_deg, 2), "elevation_deg": round(el_deg, 2),
            "distance_scale": round(dist_scale, 3), "target_offset": [round(x, 3) for x in off_norm],
            "lens_mm": round(lens_mm, 1), "width": width, "height": height, "samples": samples,
            "mean_lum": round(mean_lum, 2), "center_std": round(center_std, 2),
            "canvas_non_empty": non_empty_px, "sha256": digest,
        })
    return shots


def main() -> None:
    t0 = time.time()
    input_path, out_dir, opts = _parse_cli()
    out_dir.mkdir(parents=True, exist_ok=True)
    plan = _load_plan(opts)
    source = plan["source"] or ("cycles_scene" if input_path.suffix.lower() == ".py" else "glb")

    bpy.ops.wm.read_factory_settings(use_empty=True)
    exec_ok, err_msg = False, ""
    try:
        if source == "cycles_scene":
            code = input_path.read_text(encoding="utf-8")
            exec(compile(code, str(input_path), "exec"), {"__name__": "__main__", "__file__": str(input_path)})
        else:
            bpy.ops.import_scene.gltf(filepath=str(input_path))
        bpy.context.view_layer.update()
        exec_ok = True
    except Exception:
        err_msg = traceback.format_exc()

    stats, sub_mins, sub_maxs = _analyze_geometry_and_grounding()
    light_inventory, mat_summary = _collect_lighting_and_material_telemetry()
    has_custom_lights, judge_lit, has_custom_camera = False, False, False
    cycles_info: dict[str, Any] = {"denoising_enabled": False, "denoiser": "NONE", "cycles_bounces": {}}
    shots: list[dict[str, Any]] = []

    if exec_ok and stats["non_empty_geom"]:
        center = mathutils.Vector([(sub_mins[k] + sub_maxs[k]) * 0.5 for k in range(3)])
        ext = [sub_maxs[k] - sub_mins[k] for k in range(3)]
        radius = max(0.1, 0.5 * math.sqrt(sum(e * e for e in ext)))
        has_custom_lights, judge_lit = _ensure_lighting_and_world(center, radius, light_inventory, mat_summary)

        scene = bpy.context.scene
        user_cam = scene.camera if (scene.camera is not None and scene.camera.type == "CAMERA") else None
        has_custom_camera = user_cam is not None
        cycles_info = _configure_cycles_quality(scene)
        scene.render.image_settings.file_format = "PNG"
        scene.render.image_settings.color_mode = "RGBA"
        scene.render.resolution_percentage = 100
        shots = _render_plan_views(
            scene=scene, plan=plan, out_dir=out_dir, center=center, radius=radius,
            user_cam=user_cam, judge_lit=judge_lit, cycles_info=cycles_info,
        )

    report = {
        "inspector": "blender_active_v2",
        "source": source,
        "blender_version": bpy.app.version_string,
        "runtime_clean": bool(exec_ok and not err_msg and stats["non_empty_geom"]),
        "exec_ok": exec_ok,
        "error": err_msg[:1200] if err_msg else "",
        "canvas_non_empty": any(s["canvas_non_empty"] for s in shots),
        "has_custom_lights": has_custom_lights,
        "judge_lit": judge_lit,
        "has_custom_camera": has_custom_camera,
        "denoising_enabled": cycles_info["denoising_enabled"],
        "denoiser": cycles_info["denoiser"],
        "cycles_bounces": cycles_info["cycles_bounces"],
        "light_inventory": light_inventory,
        "material_node_summary": mat_summary,
        "shots": shots,
        "elapsed_s": round(time.time() - t0, 2),
        **stats,
    }
    report_path = out_dir / opts["report_name"]
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("JUDGE_BLENDER_REPORT_OK:", opts["report_name"], flush=True)


if __name__ == "__main__":
    main()
