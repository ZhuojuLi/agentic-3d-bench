#!/usr/bin/env python3
"""Non-invasive Blender 4.2 multi-angle inspection epilogue.

Passed after a model's `scene.py` via:
    blender --background --python-exit-code 1 --python scene.py --python blender_multiview_epilogue.py

If hero `os.environ["OUT_PNG"]` was rendered successfully, computes the robust
3D bounding box of the scene's hero mesh objects and renders 3 additional
inspection angles into the same directory:
  - view_side.png  (90 deg side profile)
  - view_back.png  (180 deg opposite 3/4 view)
  - view_top.png   (elevated 58 deg top-down overview)

Wrapped completely in try/except so it can NEVER break a passing hero render.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path


def _render_extra_views() -> dict[str, str]:
    import bpy  # type: ignore
    from mathutils import Vector  # type: ignore

    out_png = os.environ.get("OUT_PNG", "").strip()
    if not out_png:
        return {}
    hero = Path(out_png)
    if not hero.is_file() or hero.stat().st_size < 1000:
        return {}

    scene = bpy.context.scene
    depsgraph = bpy.context.evaluated_depsgraph_get()

    # Gather world-space bounding boxes of all mesh objects
    mesh_boxes: list[tuple[float, list[Vector]]] = []
    for obj in scene.objects:
        if obj.type != "MESH" or obj.hide_render:
            continue
        eval_obj = obj.evaluated_get(depsgraph)
        if not eval_obj.bound_box:
            continue
        corners = [eval_obj.matrix_world @ Vector(c) for c in eval_obj.bound_box]
        xs = [v.x for v in corners]
        ys = [v.y for v in corners]
        zs = [v.z for v in corners]
        diag = math.sqrt((max(xs) - min(xs)) ** 2 + (max(ys) - min(ys)) ** 2 + (max(zs) - min(zs)) ** 2)
        if diag > 1e-4:
            mesh_boxes.append((diag, corners))

    if not mesh_boxes:
        return {}

    # Exclude giant backdrop/ground planes (> 5x median mesh diagonal) when multiple meshes exist
    diags = sorted(d for d, _ in mesh_boxes)
    med_diag = diags[len(diags) // 2]
    hero_corners: list[Vector] = []
    if len(mesh_boxes) >= 3:
        for d, cs in mesh_boxes:
            if d <= max(med_diag * 5.0, 2.0):
                hero_corners.extend(cs)
    if not hero_corners:
        for _, cs in mesh_boxes:
            hero_corners.extend(cs)

    min_v = Vector((min(v.x for v in hero_corners), min(v.y for v in hero_corners), min(v.z for v in hero_corners)))
    max_v = Vector((max(v.x for v in hero_corners), max(v.y for v in hero_corners), max(v.z for v in hero_corners)))
    center = (min_v + max_v) * 0.5
    size = max_v - min_v
    radius = max(size.length * 0.5, 0.5)

    # Match existing hero camera azimuth if available so side/back are truly orthogonal & opposite
    base_az = -math.pi * 0.25
    orig_cam = scene.camera
    if orig_cam is not None:
        rel = orig_cam.location - center
        if math.hypot(rel.x, rel.y) > 1e-3:
            base_az = math.atan2(rel.y, rel.x)

    cam_data = bpy.data.cameras.new("_InspectCam")
    cam_data.lens = 42.0
    cam_data.clip_start = 0.05
    cam_data.clip_end = max(1000.0, radius * 40.0)
    cam_obj = bpy.data.objects.new("_InspectCam", cam_data)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    # Fast inspection preview settings (keep lighting/materials faithful to hero)
    scene.render.resolution_x = 640
    scene.render.resolution_y = 480
    scene.render.resolution_percentage = 100
    if scene.render.engine == "CYCLES":
        scene.cycles.samples = min(int(getattr(scene.cycles, "samples", 16) or 16), 12)
        scene.cycles.use_denoising = True

    dist = radius * 2.55
    angles = [
        ("view_side", base_az + math.pi * 0.5, math.radians(18.0)),
        ("view_back", base_az + math.pi, math.radians(22.0)),
        ("view_top", base_az + math.pi * 0.15, math.radians(58.0)),
    ]

    rendered: dict[str, str] = {}
    for name, az, elev in angles:
        pos = Vector((
            center.x + dist * math.cos(elev) * math.cos(az),
            center.y + dist * math.cos(elev) * math.sin(az),
            center.z + dist * math.sin(elev),
        ))
        cam_obj.location = pos
        direction = center - pos
        cam_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
        out_p = hero.parent / f"{name}.png"
        scene.render.filepath = str(out_p)
        bpy.ops.render.render(write_still=True)
        if out_p.is_file() and out_p.stat().st_size > 1000:
            rendered[name] = str(out_p)

    scene.camera = orig_cam
    return rendered


if __name__ == "__main__":
    try:
        views = _render_extra_views()
        print("MULTIVIEW_PNGS:", json.dumps(views, ensure_ascii=False))
    except Exception as exc:
        print(f"MULTIVIEW_WARN: {type(exc).__name__}: {exc}")
