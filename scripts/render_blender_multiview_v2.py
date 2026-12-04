#!/usr/bin/env python3
"""
Headless Blender 5.0 / 4.2 procedural script executor, GLB exporter, and smart 4-view Cycles renderer.

Features for L1-L4 procedural & full Cycles scenes:
  - Executes `<scene.py>`, gathers mesh/vertex/face/bbox diagnostics, and exports `scene.glb`.
  - Smart lighting: preserves model's own lights & world sky when present (critical for L4 dusk/interior
    scenes), and injects balanced 3-point studio lighting + neutral world when bare objects have no lights.
  - Smart framing:
      * If the script sets an intentional `scene.camera` (e.g., L4 diorama/interior hero angle), uses it
        for `hero.png` (768x512); falls back to auto Front-3/4 framing if unset or blank.
      * Computes a subject-focused bounding box (excluding huge background/sky/floor slabs when
        `mesh_count >= 5`) so the 2x2 diagnostic grid `views.png` (960x720: Front-3/4, Back-3/4, Side, Top-3/4)
        frames the hero subject cleanly instead of zooming out to an infinite backdrop.
  - Emits structured `render.json` including `has_custom_lights` and `has_custom_camera`.

Usage:
  blender --background --factory-startup --threads 8 --python render_blender_multiview_v2.py -- <scene.py> <out_dir>
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import statistics
import sys
import time
import traceback

import bpy
import mathutils
import numpy as np


def _parse_args() -> tuple[Path, Path]:
    if "--" not in sys.argv:
        raise SystemExit("Usage: blender -b --factory-startup -P render_blender_multiview_v2.py -- <scene.py> <out_dir>")
    args = sys.argv[sys.argv.index("--") + 1 :]
    if len(args) < 2:
        raise SystemExit("Expected <scene.py> and <out_dir>")
    return Path(args[0]).resolve(), Path(args[1]).resolve()


def _gather_geometry_stats():
    depsgraph = bpy.context.evaluated_depsgraph_get()
    geom_types = {"MESH", "CURVE", "SURFACE", "META", "FONT"}
    mesh_count = 0
    vertex_count = 0
    face_count = 0
    all_mins = [math.inf, math.inf, math.inf]
    all_maxs = [-math.inf, -math.inf, -math.inf]
    per_obj_boxes: list[tuple[str, list[float], list[float], float]] = []

    for obj in bpy.data.objects:
        if obj.type not in geom_types or obj.hide_render:
            continue
        eval_obj = obj.evaluated_get(depsgraph)
        me = None
        try:
            me = eval_obj.to_mesh()
        except Exception:
            me = None
        if me is None or len(me.vertices) == 0:
            if me is not None:
                eval_obj.to_mesh_clear()
            continue
        mesh_count += 1
        vertex_count += len(me.vertices)
        face_count += len(me.polygons)
        mw = eval_obj.matrix_world
        omins = [math.inf, math.inf, math.inf]
        omaxs = [-math.inf, -math.inf, -math.inf]
        for corner in eval_obj.bound_box:
            wc = mw @ mathutils.Vector(corner)
            for k in range(3):
                v = float(wc[k])
                if v < omins[k]:
                    omins[k] = v
                if v > omaxs[k]:
                    omaxs[k] = v
                if v < all_mins[k]:
                    all_mins[k] = v
                if v > all_maxs[k]:
                    all_maxs[k] = v
        eval_obj.to_mesh_clear()
        if all(math.isfinite(x) for x in omins + omaxs):
            diag = math.sqrt(sum((omaxs[k] - omins[k]) ** 2 for k in range(3)))
            per_obj_boxes.append((obj.name.lower(), omins, omaxs, diag))

    non_empty = mesh_count > 0 and vertex_count > 0 and all(math.isfinite(x) for x in all_mins + all_maxs)

    # Subject-focused bbox: exclude huge sky domes / backdrop planes so 4-view camera stays well-framed
    sub_mins, sub_maxs = list(all_mins), list(all_maxs)
    if non_empty and len(per_obj_boxes) >= 5:
        diags = [b[3] for b in per_obj_boxes if b[3] > 1e-4]
        med_d = statistics.median(diags) if diags else 1.0
        kept = [
            b for b in per_obj_boxes
            if not (any(tok in b[0] for tok in ("skydome", "sky_dome", "backdrop", "infinity", "horizon")) and b[3] > med_d * 4.0)
            and b[3] <= max(med_d * 18.0, 25.0)
        ]
        if kept and len(kept) < len(per_obj_boxes):
            sub_mins = [min(b[1][k] for b in kept) for k in range(3)]
            sub_maxs = [max(b[2][k] for b in kept) for k in range(3)]

    stats = {
        "mesh_count": mesh_count,
        "vertex_count": vertex_count,
        "face_count": face_count,
        "bbox_min": [round(x, 4) for x in all_mins] if non_empty else None,
        "bbox_max": [round(x, 4) for x in all_maxs] if non_empty else None,
        "bbox_extents": [round(all_maxs[k] - all_mins[k], 4) for k in range(3)] if non_empty else None,
        "subject_bbox_extents": [round(sub_maxs[k] - sub_mins[k], 4) for k in range(3)] if non_empty else None,
        "non_empty_geom": non_empty,
    }
    return stats, sub_mins, sub_maxs


def _ensure_lighting_and_world(center: mathutils.Vector, radius: float) -> bool:
    scene = bpy.context.scene
    existing_lights = [o for o in bpy.data.objects if o.type == "LIGHT" and not o.hide_render]
    has_custom_lights = len(existing_lights) > 0

    if scene.world is None:
        world = bpy.data.worlds.new("EvalWorld")
        scene.world = world
    else:
        world = scene.world
    if not world.use_nodes:
        world.use_nodes = True
        bg = world.node_tree.nodes.get("Background")
        if bg is not None and not has_custom_lights:
            bg.inputs[0].default_value = (0.18, 0.20, 0.24, 1.0)
            bg.inputs[1].default_value = 0.9

    if has_custom_lights:
        return True

    sun_data = bpy.data.lights.new("EvalKeySun", type="SUN")
    sun_data.energy = 3.0
    sun_data.angle = math.radians(4.0)
    sun_obj = bpy.data.objects.new("EvalKeySun", sun_data)
    scene.collection.objects.link(sun_obj)
    key_pos = center + mathutils.Vector((2.0 * radius, -2.0 * radius, 2.8 * radius))
    sun_obj.location = key_pos
    sun_obj.rotation_euler = (center - key_pos).to_track_quat("-Z", "Y").to_euler()

    area_scale = max(0.3, radius * radius)
    for name, offset, energy, color in [
        ("EvalFill", (-2.6 * radius, -1.8 * radius, 1.6 * radius), 180.0 * area_scale, (0.85, 0.92, 1.0)),
        ("EvalRim", (-1.5 * radius, 2.8 * radius, 2.2 * radius), 240.0 * area_scale, (1.0, 0.95, 0.88)),
    ]:
        ldata = bpy.data.lights.new(name, type="AREA")
        ldata.energy = energy
        ldata.size = max(0.5, radius * 1.4)
        ldata.color = color
        lobj = bpy.data.objects.new(name, ldata)
        scene.collection.objects.link(lobj)
        lobj.location = center + mathutils.Vector(offset)
        lobj.rotation_euler = (center - lobj.location).to_track_quat("-Z", "Y").to_euler()
    return False


def _look_at(cam_obj, center: mathutils.Vector, dist: float, az_deg: float, el_deg: float) -> None:
    az = math.radians(az_deg)
    el = math.radians(el_deg)
    x = center.x + dist * math.cos(el) * math.cos(az)
    y = center.y - dist * math.cos(el) * math.sin(az)
    z = center.z + dist * math.sin(el)
    cam_obj.location = (x, y, z)
    direction = center - cam_obj.location
    cam_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


def _load_rgba_array(png_path: Path, expected_w: int, expected_h: int) -> np.ndarray:
    img = bpy.data.images.load(str(png_path), check_existing=False)
    try:
        arr = np.asarray(img.pixels[:], dtype=np.float32).reshape((expected_h, expected_w, 4))
        return arr
    finally:
        bpy.data.images.remove(img)


def _save_rgba_array(arr: np.ndarray, out_path: Path) -> None:
    h, w, _ = arr.shape
    img = bpy.data.images.new("_tmp_stitch", width=w, height=h, alpha=True)
    try:
        img.pixels.foreach_set(arr.ravel())
        img.filepath_raw = str(out_path)
        img.file_format = "PNG"
        img.save()
    finally:
        bpy.data.images.remove(img)


def _image_pixel_metrics(arr: np.ndarray) -> tuple[float, float, bool]:
    rgb = np.clip(arr[:, :, :3], 0.0, 1.0) * 255.0
    lum = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    h, w = lum.shape
    crop = lum[int(h * 0.1) : int(h * 0.9), int(w * 0.1) : int(w * 0.9)]
    mean_lum = float(crop.mean()) if crop.size else 0.0
    center_std = float(crop.std()) if crop.size else 0.0
    return mean_lum, center_std, center_std >= 3.5


def main() -> None:
    t0 = time.time()
    scene_py, out_dir = _parse_args()
    out_dir.mkdir(parents=True, exist_ok=True)
    render_json_p = out_dir / "render.json"
    hero_p = out_dir / "hero.png"
    views_p = out_dir / "views.png"
    glb_p = out_dir / "scene.glb"

    for p in (hero_p, views_p, glb_p):
        if p.exists():
            p.unlink()

    bpy.ops.wm.read_factory_settings(use_empty=True)

    exec_ok = False
    err_msg = ""
    try:
        code = scene_py.read_text(encoding="utf-8")
        ns = {"__name__": "__main__", "__file__": str(scene_py)}
        exec(compile(code, str(scene_py), "exec"), ns)
        bpy.context.view_layer.update()
        exec_ok = True
    except Exception:
        err_msg = traceback.format_exc()

    stats, mins, maxs = _gather_geometry_stats()
    glb_bytes = 0
    canvas_non_empty = False
    mean_lum = 0.0
    center_std = 0.0
    has_custom_lights = False
    has_custom_camera = False
    used_custom_hero_camera = False

    if exec_ok and stats["non_empty_geom"]:
        try:
            bpy.ops.export_scene.gltf(filepath=str(glb_p), export_format="GLB")
            if glb_p.is_file():
                glb_bytes = glb_p.stat().st_size
        except Exception as exc:
            err_msg = (err_msg + "\n" if err_msg else "") + f"GLB export warning: {exc}"

        center = mathutils.Vector([(mins[k] + maxs[k]) * 0.5 for k in range(3)])
        ext = [maxs[k] - mins[k] for k in range(3)]
        radius = max(0.1, 0.5 * math.sqrt(sum(e * e for e in ext)))

        has_custom_lights = _ensure_lighting_and_world(center, radius)

        scene = bpy.context.scene
        user_cam = scene.camera if (scene.camera is not None and scene.camera.type == "CAMERA") else None
        has_custom_camera = user_cam is not None

        scene.render.engine = "CYCLES"
        scene.cycles.device = "CPU"
        scene.cycles.samples = 16
        scene.cycles.use_denoising = False
        scene.cycles.max_bounces = 4
        scene.cycles.diffuse_bounces = 2
        scene.cycles.glossy_bounces = 2
        scene.render.image_settings.file_format = "PNG"
        scene.render.image_settings.color_mode = "RGBA"
        scene.render.resolution_percentage = 100

        eval_cam_data = bpy.data.cameras.new("_EvalCam")
        eval_cam_data.lens = 50.0
        eval_cam_data.clip_start = max(0.005, radius * 0.005)
        eval_cam_data.clip_end = max(1000.0, radius * 50.0)
        eval_cam_obj = bpy.data.objects.new("_EvalCam", eval_cam_data)
        scene.collection.objects.link(eval_cam_obj)

        dist = max(0.4, radius * 2.9)

        # Render hero.png (768x512): honor user's custom camera if non-blank; else auto 3/4
        scene.render.resolution_x = 768
        scene.render.resolution_y = 512
        if user_cam is not None:
            scene.camera = user_cam
            scene.render.filepath = str(hero_p)
            bpy.ops.render.render(write_still=True)
            hero_arr = _load_rgba_array(hero_p, 768, 512)
            mean_lum, center_std, canvas_non_empty = _image_pixel_metrics(hero_arr)
            if canvas_non_empty:
                used_custom_hero_camera = True
            else:
                scene.camera = eval_cam_obj
                _look_at(eval_cam_obj, center, dist, 40.0, 24.0)
                bpy.ops.render.render(write_still=True)
                hero_arr = _load_rgba_array(hero_p, 768, 512)
                mean_lum, center_std, canvas_non_empty = _image_pixel_metrics(hero_arr)
        else:
            scene.camera = eval_cam_obj
            _look_at(eval_cam_obj, center, dist, 40.0, 24.0)
            scene.render.filepath = str(hero_p)
            bpy.ops.render.render(write_still=True)
            hero_arr = _load_rgba_array(hero_p, 768, 512)
            mean_lum, center_std, canvas_non_empty = _image_pixel_metrics(hero_arr)

        # Render 2x2 diagnostic grid views.png (960x720) with _EvalCam
        scene.camera = eval_cam_obj
        vw, vh = 480, 360
        scene.render.resolution_x = vw
        scene.render.resolution_y = vh
        view_specs = [
            (40.0, 22.0),   # top-left: Front-3/4
            (220.0, 22.0),  # top-right: Back-3/4
            (90.0, 12.0),   # bottom-left: Side
            (-35.0, 52.0),  # bottom-right: Top-3/4
        ]
        tiles = []
        tmp_paths = []
        for vi, (az, el) in enumerate(view_specs):
            vp = out_dir / f"_tmp_view_{vi}.png"
            _look_at(eval_cam_obj, center, dist, az, el)
            scene.render.filepath = str(vp)
            bpy.ops.render.render(write_still=True)
            tiles.append(_load_rgba_array(vp, vw, vh))
            tmp_paths.append(vp)

        # Blender pixel arrays are bottom-to-top, so row0 (top) goes into higher y slice
        grid = np.zeros((vh * 2, vw * 2, 4), dtype=np.float32)
        grid[vh : vh * 2, 0:vw, :] = tiles[0]
        grid[vh : vh * 2, vw : vw * 2, :] = tiles[1]
        grid[0:vh, 0:vw, :] = tiles[2]
        grid[0:vh, vw : vw * 2, :] = tiles[3]
        _save_rgba_array(grid, views_p)

        for vp in tmp_paths:
            try:
                vp.unlink()
            except OSError:
                pass

    report = {
        "scene_py": str(scene_py),
        "blender_version": bpy.app.version_string,
        "runtime_clean": bool(exec_ok and not err_msg and stats["non_empty_geom"]),
        "exec_ok": exec_ok,
        "error": err_msg,
        "canvas_non_empty": canvas_non_empty,
        "mean_lum": round(mean_lum, 2),
        "center_std": round(center_std, 2),
        "glb_bytes": glb_bytes,
        "has_custom_lights": has_custom_lights,
        "has_custom_camera": has_custom_camera,
        "used_custom_hero_camera": used_custom_hero_camera,
        "elapsed_s": round(time.time() - t0, 2),
        **stats,
    }
    render_json_p.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
