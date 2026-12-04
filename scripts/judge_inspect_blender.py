#!/usr/bin/env python3
"""
Active Offline Headless Blender 5.0 Artifact Inspector (v2) for `agentic_3d_judge.py`.

Upgrades over v1 (fairness & telemetry):
  (a) Mesh-surface BVH contact/floating check (`mathutils.bvhtree.BVHTree`) with AABB pre-filter
      and exact surface `gap_m` reporting instead of AABB-only overlap.
  (b) Cycles OIDN denoising (`OPENIMAGEDENOISE` with safe fallback), high ray bounces
      (`max>=8`, `transmission>=8`, `transparent>=8`, `volume>=2`), and sane default samples
      (32 inspection / 48 hero) so L3/L4 glass, iridescence, and dusk scenes render cleanly.
  (c) Smart lighting preservation: never injects studio lights when LIGHT objects, strong
      emissive materials (>0.5), or non-default world sky/env illumination exist; sets explicit
      `judge_lit` flag whenever studio lights are injected, and exports anonymized
      `light_inventory` & `material_node_summary` (zero user/model names!).

Usage:
  blender --background --factory-startup --threads 8 --python judge_inspect_blender.py -- \
    <input_path> <out_dir> [--source glb|cycles_scene] [--plan <plan.json> | --plan-json '<json>'] \
    [--report <report.json>] [--prefix <prefix>]
"""
from __future__ import annotations

from collections import Counter, deque
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import sys
import time
import traceback
from typing import Any

import bpy
import mathutils
from mathutils.bvhtree import BVHTree
import numpy as np

MAX_BVH_POLYS = 30000
MAX_SAMPLE_VERTS = 360


def _clamp(val: float, lo: float, hi: float) -> float:
    if not math.isfinite(val):
        return lo
    return max(lo, min(hi, val))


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
                    "name": "hero",
                    "azimuth_deg": 40.0,
                    "elevation_deg": 24.0,
                    "distance_scale": 1.15,
                    "target_offset": [0.0, 0.0, 0.0],
                    "lens_mm": 50.0,
                    "width": 768,
                    "height": 512,
                    "samples": 48,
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


def _build_mesh_bvh(wpts: np.ndarray, me: bpy.types.Mesh) -> tuple[BVHTree | None, list[mathutils.Vector]]:
    n_verts = len(wpts)
    if n_verts == 0:
        return None, []
    step_v = max(1, n_verts // MAX_SAMPLE_VERTS)
    sample_pts = [mathutils.Vector((float(p[0]), float(p[1]), float(p[2]))) for p in wpts[::step_v][:MAX_SAMPLE_VERTS]]

    n_polys = len(me.polygons)
    if n_polys == 0:
        return None, sample_pts
    try:
        verts_list = [(float(p[0]), float(p[1]), float(p[2])) for p in wpts]
        if n_polys <= MAX_BVH_POLYS:
            polys_list = [tuple(poly.vertices) for poly in me.polygons if len(poly.vertices) >= 3]
        else:
            stride = max(1, n_polys // MAX_BVH_POLYS)
            polys_list = [
                tuple(me.polygons[i].vertices)
                for i in range(0, n_polys, stride)
                if len(me.polygons[i].vertices) >= 3
            ]
        if not polys_list:
            return None, sample_pts
        bvh = BVHTree.FromPolygons(verts_list, polys_list, all_triangles=False)
        return bvh, sample_pts
    except Exception:
        return None, sample_pts


def _split_mesh_islands_with_bvh(
    wpts: np.ndarray, me: bpy.types.Mesh, base_label: str
) -> list[dict[str, Any]]:
    """Split a merged single-object mesh into connected vertex islands with per-island BVH."""
    n_verts = len(wpts)
    if n_verts == 0:
        return []
    n_edges = len(me.edges)
    if n_edges == 0 or n_verts > 40000:
        omins = wpts.min(axis=0).tolist()
        omaxs = wpts.max(axis=0).tolist()
        diag = math.sqrt(sum((omaxs[k] - omins[k]) ** 2 for k in range(3)))
        bvh, samples = _build_mesh_bvh(wpts, me)
        return [{"label": base_label, "mins": omins, "maxs": omaxs, "diag": diag, "bvh": bvh, "samples": samples}]

    edge_verts = np.empty(n_edges * 2, dtype=np.int32)
    me.edges.foreach_get("vertices", edge_verts)
    parent = list(range(n_verts))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i in range(0, len(edge_verts), 2):
        ra = find(int(edge_verts[i]))
        rb = find(int(edge_verts[i + 1]))
        if ra != rb:
            parent[rb] = ra

    groups: dict[int, list[int]] = {}
    for v in range(n_verts):
        groups.setdefault(find(v), []).append(v)

    if len(groups) <= 1 or len(groups) > 48:
        omins = wpts.min(axis=0).tolist()
        omaxs = wpts.max(axis=0).tolist()
        diag = math.sqrt(sum((omaxs[k] - omins[k]) ** 2 for k in range(3)))
        bvh, samples = _build_mesh_bvh(wpts, me)
        return [{"label": base_label, "mins": omins, "maxs": omaxs, "diag": diag, "bvh": bvh, "samples": samples}]

    # Map vertex -> island root to build per-island polygon lists for BVH
    v_to_root = {v: find(v) for v in range(n_verts)}
    polys_by_root: dict[int, list[tuple[int, ...]]] = {r: [] for r in groups}
    for poly in me.polygons:
        if len(poly.vertices) >= 3:
            r = v_to_root.get(poly.vertices[0])
            if r in polys_by_root:
                polys_by_root[r].append(tuple(poly.vertices))

    verts_list_all = [(float(p[0]), float(p[1]), float(p[2])) for p in wpts]
    parts: list[dict[str, Any]] = []
    for idx, (r, v_indices) in enumerate(groups.items()):
        sub = wpts[v_indices]
        omins = sub.min(axis=0).tolist()
        omaxs = sub.max(axis=0).tolist()
        diag = math.sqrt(sum((omaxs[k] - omins[k]) ** 2 for k in range(3)))
        if diag <= 1e-4:
            continue
        step_v = max(1, len(sub) // MAX_SAMPLE_VERTS)
        samples = [mathutils.Vector((float(p[0]), float(p[1]), float(p[2]))) for p in sub[::step_v][:MAX_SAMPLE_VERTS]]
        bvh = None
        plist = polys_by_root.get(r) or []
        if plist and len(plist) <= MAX_BVH_POLYS:
            try:
                bvh = BVHTree.FromPolygons(verts_list_all, plist, all_triangles=False)
            except Exception:
                bvh = None
        parts.append({"label": f"{base_label}_island_{idx}", "mins": omins, "maxs": omaxs, "diag": diag, "bvh": bvh, "samples": samples})
    return parts


def _aabb_gap(a: dict[str, Any], b: dict[str, Any]) -> float:
    d2 = 0.0
    for k in range(3):
        if a["maxs"][k] < b["mins"][k]:
            g = b["mins"][k] - a["maxs"][k]
            d2 += g * g
        elif b["maxs"][k] < a["mins"][k]:
            g = a["mins"][k] - b["maxs"][k]
            d2 += g * g
    return math.sqrt(d2)


def _bvh_surface_distance(a: dict[str, Any], b: dict[str, Any], search_cap: float) -> float:
    """Compute exact minimum mesh-surface distance between two parts using BVHTree."""
    if _aabb_gap(a, b) > search_cap:
        return math.inf
    bvh_a: BVHTree | None = a.get("bvh")
    bvh_b: BVHTree | None = b.get("bvh")
    if bvh_a is None or bvh_b is None:
        return _aabb_gap(a, b)
    if bvh_a.overlap(bvh_b):
        return 0.0
    best = math.inf
    for pt in a.get("samples") or ():
        _, _, _, dist = bvh_b.find_nearest(pt, min(best, search_cap))
        if dist is not None and dist < best:
            best = float(dist)
            if best <= 1e-4:
                return 0.0
    for pt in b.get("samples") or ():
        _, _, _, dist = bvh_a.find_nearest(pt, min(best, search_cap))
        if dist is not None and dist < best:
            best = float(dist)
            if best <= 1e-4:
                return 0.0
    return best


def _analyze_geometry_and_grounding() -> tuple[dict[str, Any], list[float], list[float]]:
    depsgraph = bpy.context.evaluated_depsgraph_get()
    geom_types = {"MESH", "CURVE", "SURFACE", "META", "FONT"}
    mesh_count = 0
    vertex_count = 0
    face_count = 0
    all_mins = [math.inf, math.inf, math.inf]
    all_maxs = [-math.inf, -math.inf, -math.inf]
    obj_records: list[dict[str, Any]] = []
    raw_eval_entries: list[tuple[bpy.types.Object, np.ndarray, bpy.types.Mesh]] = []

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

        n_verts = len(me.vertices)
        coords = np.empty(n_verts * 3, dtype=np.float64)
        me.vertices.foreach_get("co", coords)
        pts = coords.reshape((n_verts, 3))
        mw = np.asarray(eval_obj.matrix_world, dtype=np.float64)
        wpts = pts @ mw[:3, :3].T + mw[:3, 3]

        omins = wpts.min(axis=0).tolist()
        omaxs = wpts.max(axis=0).tolist()
        if not all(math.isfinite(x) for x in omins + omaxs):
            eval_obj.to_mesh_clear()
            continue

        mesh_count += 1
        vertex_count += n_verts
        face_count += len(me.polygons)
        for k in range(3):
            all_mins[k] = min(all_mins[k], omins[k])
            all_maxs[k] = max(all_maxs[k], omaxs[k])
        diag = math.sqrt(sum((omaxs[k] - omins[k]) ** 2 for k in range(3)))
        bvh, samples = _build_mesh_bvh(wpts, me)
        obj_records.append(
            {
                "label": f"obj_{mesh_count:03d}",
                "name_lower": obj.name.lower(),
                "mins": omins,
                "maxs": omaxs,
                "diag": diag,
                "verts": n_verts,
                "bvh": bvh,
                "samples": samples,
            }
        )
        if len(raw_eval_entries) < 3:
            raw_eval_entries.append((eval_obj, wpts, me))
        else:
            eval_obj.to_mesh_clear()

    non_empty = mesh_count > 0 and vertex_count > 0 and all(math.isfinite(x) for x in all_mins + all_maxs)
    if not non_empty:
        for eval_obj, _, _ in raw_eval_entries:
            eval_obj.to_mesh_clear()
        empty_stats = {
            "mesh_count": 0,
            "vertex_count": 0,
            "face_count": 0,
            "bbox_min": None,
            "bbox_max": None,
            "bbox_extents": None,
            "subject_bbox_min": None,
            "subject_bbox_max": None,
            "subject_bbox_extents": None,
            "min_z_ground_gap": None,
            "all_min_z": None,
            "ground_plane_detected": False,
            "contact_method": "bvh_mesh_surface",
            "total_parts_checked": 0,
            "grounded_part_count": 0,
            "floating_part_count": 0,
            "has_floating_parts": False,
            "floating_parts": [],
            "non_empty_geom": False,
        }
        return empty_stats, [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]

    # Identify backdrop/skydome and studio floor planes
    diags = [r["diag"] for r in obj_records if r["diag"] > 1e-4]
    med_d = statistics.median(diags) if diags else 1.0
    backdrop_indices: set[int] = set()
    ground_plane_indices: set[int] = set()

    if len(obj_records) >= 2:
        for idx, rec in enumerate(obj_records):
            ext_x = rec["maxs"][0] - rec["mins"][0]
            ext_y = rec["maxs"][1] - rec["mins"][1]
            ext_z = rec["maxs"][2] - rec["mins"][2]
            horiz = max(ext_x, ext_y)
            nm = rec["name_lower"]
            if len(obj_records) >= 5 and (
                (any(tok in nm for tok in ("skydome", "sky_dome", "backdrop", "infinity", "horizon")) and rec["diag"] > med_d * 3.5)
                or rec["diag"] > max(med_d * 18.0, 25.0)
            ):
                backdrop_indices.add(idx)
                continue
            is_flat = ext_z <= max(0.08, 0.045 * horiz)
            is_near_bottom = rec["mins"][2] <= all_mins[2] + max(0.15, 0.08 * (all_maxs[2] - all_mins[2]))
            named_floor = any(tok in nm for tok in ("floor", "ground", "stage", "studio_plane", "sweep", "cyclorama"))
            if is_flat and is_near_bottom and (horiz >= max(med_d * 3.0, 2.5) or (named_floor and horiz >= max(med_d * 1.6, 1.2))):
                ground_plane_indices.add(idx)

    excluded_for_subject = set(backdrop_indices)
    if len(obj_records) - len(backdrop_indices) - len(ground_plane_indices) >= 1:
        non_bg_non_floor = [obj_records[i] for i in range(len(obj_records)) if i not in backdrop_indices and i not in ground_plane_indices]
        if non_bg_non_floor:
            sub_span_x = max(r["maxs"][0] for r in non_bg_non_floor) - min(r["mins"][0] for r in non_bg_non_floor)
            sub_span_y = max(r["maxs"][1] for r in non_bg_non_floor) - min(r["mins"][1] for r in non_bg_non_floor)
            sub_horiz = max(sub_span_x, sub_span_y, 0.1)
            for gi in ground_plane_indices:
                gr = obj_records[gi]
                g_horiz = max(gr["maxs"][0] - gr["mins"][0], gr["maxs"][1] - gr["mins"][1])
                if g_horiz >= sub_horiz * 1.8:
                    excluded_for_subject.add(gi)

    subject_recs = [obj_records[i] for i in range(len(obj_records)) if i not in excluded_for_subject]
    if not subject_recs:
        subject_recs = obj_records
    sub_mins = [min(r["mins"][k] for r in subject_recs) for k in range(3)]
    sub_maxs = [max(r["maxs"][k] for r in subject_recs) for k in range(3)]
    sub_ext = [sub_maxs[k] - sub_mins[k] for k in range(3)]
    sub_center = [(sub_mins[k] + sub_maxs[k]) * 0.5 for k in range(3)]
    sub_diag = max(0.05, math.sqrt(sum(e * e for e in sub_ext)))
    sub_radius = max(0.1, 0.5 * sub_diag)

    ground_plane_detected = len(ground_plane_indices) > 0
    ground_plane_recs = [obj_records[i] for i in ground_plane_indices]
    ground_ref_z = max(r["maxs"][2] for r in ground_plane_recs) if ground_plane_detected else 0.0

    # Assemble parts with BVH trees (split islands if <= 3 objects)
    parts_for_check: list[dict[str, Any]] = []
    if len(subject_recs) <= 3 and len(raw_eval_entries) == len(obj_records):
        for idx, (eval_obj, wpts, me) in enumerate(raw_eval_entries):
            if idx not in excluded_for_subject:
                parts_for_check.extend(_split_mesh_islands_with_bvh(wpts, me, obj_records[idx]["label"]))
    else:
        for r in subject_recs:
            parts_for_check.append(r)

    for eval_obj, _, _ in raw_eval_entries:
        eval_obj.to_mesh_clear()

    contact_eps = max(0.012, 0.012 * sub_diag)
    n_parts = len(parts_for_check)
    base_z = sub_mins[2]
    bvh_parts_count = sum(1 for p in parts_for_check if p.get("bvh") is not None)

    # Seed BFS from parts touching either the subject's lowest base or a detected ground plane mesh via BVH
    grounded: set[int] = set()
    q: deque[int] = deque()
    for i, p in enumerate(parts_for_check):
        touches_base = p["mins"][2] <= base_z + contact_eps
        touches_floor = False
        if ground_plane_detected:
            if p["mins"][2] <= ground_ref_z + contact_eps:
                touches_floor = True
            else:
                for gr in ground_plane_recs:
                    if _bvh_surface_distance(p, gr, contact_eps) <= contact_eps:
                        touches_floor = True
                        break
        if touches_base or touches_floor:
            grounded.add(i)
            q.append(i)

    # Mesh-level BVH contact graph traversal
    while q:
        cur = q.popleft()
        pa = parts_for_check[cur]
        for nxt in range(n_parts):
            if nxt in grounded:
                continue
            if _bvh_surface_distance(pa, parts_for_check[nxt], contact_eps) <= contact_eps:
                grounded.add(nxt)
                q.append(nxt)

    floating_parts: list[dict[str, Any]] = []
    search_cap = max(2.0, sub_diag * 2.0)
    for i, p in enumerate(parts_for_check):
        if i in grounded:
            continue
        best_gap = math.inf
        for gi in grounded:
            d = _bvh_surface_distance(p, parts_for_check[gi], min(best_gap, search_cap))
            if d < best_gap:
                best_gap = d
        for gr in ground_plane_recs:
            d = _bvh_surface_distance(p, gr, min(best_gap, search_cap))
            if d < best_gap:
                best_gap = d
        if not math.isfinite(best_gap):
            best_gap = max(0.0, p["mins"][2] - (ground_ref_z if ground_plane_detected else 0.0))
        p_center = [(p["mins"][k] + p["maxs"][k]) * 0.5 for k in range(3)]
        offset_norm = [round(_clamp((p_center[k] - sub_center[k]) / sub_radius, -1.5, 1.5), 3) for k in range(3)]
        floating_parts.append(
            {
                "part": f"part_{i:02d}",
                "min_z": round(p["mins"][2], 4),
                "gap_m": round(best_gap, 4),
                "target_offset_hint": offset_norm,
                "extents": [round(p["maxs"][k] - p["mins"][k], 4) for k in range(3)],
            }
        )
    floating_parts.sort(key=lambda x: x["gap_m"], reverse=True)

    min_z_ground_gap = round(sub_mins[2] - (ground_ref_z if ground_plane_detected else 0.0), 4)

    stats = {
        "mesh_count": mesh_count,
        "vertex_count": vertex_count,
        "face_count": face_count,
        "bbox_min": [round(x, 4) for x in all_mins],
        "bbox_max": [round(x, 4) for x in all_maxs],
        "bbox_extents": [round(all_maxs[k] - all_mins[k], 4) for k in range(3)],
        "subject_bbox_min": [round(x, 4) for x in sub_mins],
        "subject_bbox_max": [round(x, 4) for x in sub_maxs],
        "subject_bbox_extents": [round(e, 4) for e in sub_ext],
        "all_min_z": round(all_mins[2], 4),
        "min_z_ground_gap": min_z_ground_gap,
        "ground_plane_detected": ground_plane_detected,
        "contact_method": "bvh_mesh_surface" if bvh_parts_count > 0 else "aabb_fallback",
        "bvh_parts_count": bvh_parts_count,
        "contact_eps_m": round(contact_eps, 4),
        "total_parts_checked": n_parts,
        "grounded_part_count": len(grounded),
        "floating_part_count": len(floating_parts),
        "has_floating_parts": len(floating_parts) > 0,
        "floating_parts": floating_parts[:8],
        "non_empty_geom": True,
    }
    return stats, sub_mins, sub_maxs


def _color_temp_tag(rgb: tuple[float, float, float]) -> str:
    r, _, b = rgb
    if r > b + 0.08:
        return "warm"
    if b > r + 0.08:
        return "cool"
    return "neutral"


def _collect_lighting_and_material_telemetry() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Collect 100% anonymized light & shader node telemetry (zero user/model names)."""
    lights_out: list[dict[str, Any]] = []
    for obj in bpy.data.objects:
        if obj.type != "LIGHT" or obj.hide_render or obj.data is None:
            continue
        col = tuple(round(float(c), 3) for c in obj.data.color[:3])
        lights_out.append(
            {
                "type": str(obj.data.type),
                "energy": round(float(obj.data.energy), 2),
                "color_rgb": list(col),
                "color_temp_tag": _color_temp_tag(col),
            }
        )

    used_mats: set[bpy.types.Material] = set()
    for obj in bpy.data.objects:
        if obj.hide_render or obj.type not in {"MESH", "CURVE", "SURFACE", "META", "FONT"}:
            continue
        for slot in getattr(obj, "material_slots", ()):
            if slot.material is not None:
                used_mats.add(slot.material)

    node_counts: Counter[str] = Counter()
    emissive_count = 0
    transmissive_count = 0
    metallic_count = 0
    iridescent_count = 0

    for mat in used_mats:
        if not mat.node_tree:
            continue
        mat_emissive = False
        mat_trans = False
        mat_metal = False
        mat_irid = False
        for node in mat.node_tree.nodes:
            short = node.bl_idname.replace("ShaderNode", "")
            node_counts[short] += 1
            if node.bl_idname == "ShaderNodeEmission":
                st = node.inputs.get("Strength")
                if st is not None and (st.is_linked or float(st.default_value) > 0.5):
                    mat_emissive = True
            elif node.bl_idname == "ShaderNodeBsdfGlass":
                mat_trans = True
            elif node.bl_idname in ("ShaderNodeLayerWeight", "ShaderNodeFresnel"):
                mat_irid = True
            elif node.bl_idname == "ShaderNodeBsdfPrincipled":
                em_st = node.inputs.get("Emission Strength")
                em_col = node.inputs.get("Emission Color") or node.inputs.get("Emission")
                if em_st is not None:
                    em_bright = True
                    if em_col is not None and not em_col.is_linked:
                        cvals = list(em_col.default_value[:3])
                        em_bright = sum(cvals) > 0.02
                    if em_bright and (em_st.is_linked or float(em_st.default_value) > 0.5):
                        mat_emissive = True
                tr = node.inputs.get("Transmission Weight") or node.inputs.get("Transmission")
                if tr is not None and (tr.is_linked or float(tr.default_value) > 0.05):
                    mat_trans = True
                mt = node.inputs.get("Metallic")
                if mt is not None and (mt.is_linked or float(mt.default_value) >= 0.5):
                    mat_metal = True
                ct = node.inputs.get("Coat Weight") or node.inputs.get("Clearcoat")
                an = node.inputs.get("Anisotropic")
                if (ct is not None and (ct.is_linked or float(ct.default_value) > 0.1)) or (
                    an is not None and (an.is_linked or float(an.default_value) > 0.1)
                ):
                    mat_irid = True
        if mat_emissive:
            emissive_count += 1
        if mat_trans:
            transmissive_count += 1
        if mat_metal:
            metallic_count += 1
        if mat_irid:
            iridescent_count += 1

    scene = bpy.context.scene
    world = scene.world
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
                    # Blender factory default background color is ~0.050876 gray at strength 1.0
                    diff_default = max(abs(x - 0.050876) for x in c)
                    if diff_default > 0.03 or abs(world_bg_strength - 1.0) > 0.05:
                        world_is_non_default = True

    mat_summary = {
        "material_count": len(used_mats),
        "node_type_counts": dict(sorted(node_counts.items())),
        "emissive_material_count": emissive_count,
        "transmissive_material_count": transmissive_count,
        "metallic_material_count": metallic_count,
        "iridescent_or_fresnel_count": iridescent_count,
        "world_has_nodes": world_has_nodes,
        "world_bg_strength": world_bg_strength,
        "world_has_sky_or_env": world_has_sky_or_env,
        "world_has_volume": world_has_volume,
        "world_is_non_default": world_is_non_default,
    }
    return lights_out[:20], mat_summary


def _ensure_lighting_and_world(
    center: mathutils.Vector,
    radius: float,
    light_inventory: list[dict[str, Any]],
    mat_summary: dict[str, Any],
) -> tuple[bool, bool]:
    """
    Preserve author lighting/emissives/world sky whenever present.
    Returns `(has_custom_lights, judge_lit)`.
    """
    has_light_objects = len(light_inventory) > 0
    has_emissive_lighting = mat_summary.get("emissive_material_count", 0) > 0
    has_world_lighting = bool(
        mat_summary.get("world_has_sky_or_env")
        or (mat_summary.get("world_is_non_default") and mat_summary.get("world_bg_strength", 0.0) >= 0.35)
    )
    has_custom_lighting = has_light_objects or has_emissive_lighting or has_world_lighting
    if has_custom_lighting:
        return True, False

    scene = bpy.context.scene
    if scene.world is None:
        world = bpy.data.worlds.new("JudgeWorld")
        scene.world = world
    else:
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
        ldata.energy = energy
        ldata.size = max(0.5, radius * 1.4)
        ldata.color = color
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

    denoising_enabled = False
    denoiser_used = "NONE"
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
    x = target.x + dist * math.cos(el) * math.cos(az)
    y = target.y - dist * math.cos(el) * math.sin(az)
    z = target.z + dist * math.sin(el)
    cam_obj.location = (x, y, z)
    direction = target - cam_obj.location
    cam_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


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


def main() -> None:
    t0 = time.time()
    input_path, out_dir, opts = _parse_cli()
    out_dir.mkdir(parents=True, exist_ok=True)
    plan = _load_plan(opts)

    source = plan["source"]
    if not source:
        source = "cycles_scene" if input_path.suffix.lower() == ".py" else "glb"

    bpy.ops.wm.read_factory_settings(use_empty=True)

    exec_ok = False
    err_msg = ""
    try:
        if source == "cycles_scene":
            code = input_path.read_text(encoding="utf-8")
            ns = {"__name__": "__main__", "__file__": str(input_path)}
            exec(compile(code, str(input_path), "exec"), ns)
            bpy.context.view_layer.update()
            exec_ok = True
        else:
            bpy.ops.import_scene.gltf(filepath=str(input_path))
            bpy.context.view_layer.update()
            exec_ok = True
    except Exception:
        err_msg = traceback.format_exc()

    stats, sub_mins, sub_maxs = _analyze_geometry_and_grounding()
    light_inventory, mat_summary = _collect_lighting_and_material_telemetry()
    has_custom_lights = False
    judge_lit = False
    has_custom_camera = False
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

        cam_data = bpy.data.cameras.new("_JudgeCam")
        cam_data.clip_start = max(0.002, radius * 0.003)
        cam_data.clip_end = max(1000.0, radius * 60.0)
        cam_obj = bpy.data.objects.new("_JudgeCam", cam_data)
        scene.collection.objects.link(cam_obj)

        base_dist = max(0.4, radius * 2.9)
        used_names: set[str] = set()
        prefix = plan["shot_prefix"]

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
            if isinstance(raw_off, (list, tuple)) and len(raw_off) == 3:
                off_norm = [_clamp(float(raw_off[k]), -1.5, 1.5) for k in range(3)]
            else:
                off_norm = [0.0, 0.0, 0.0]

            target = center + mathutils.Vector(
                (off_norm[0] * radius, off_norm[1] * radius, off_norm[2] * radius)
            )
            dist = max(0.15, base_dist * dist_scale)

            scene.render.resolution_x = width
            scene.render.resolution_y = height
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
            except Exception as render_exc:
                # Graceful OIDN fallback if denoiser raises inside headless container
                if cycles_info.get("denoising_enabled"):
                    scene.cycles.use_denoising = False
                    cycles_info["denoising_enabled"] = False
                    cycles_info["denoiser"] = "FALLBACK_OFF"
                    cam_data.lens = lens_mm
                    _look_at(cam_obj, target, dist, az_deg, el_deg)
                    scene.camera = user_cam if use_scene_cam else cam_obj
                    bpy.ops.render.render(write_still=True)
                    mean_lum, center_std, non_empty_px = _image_pixel_metrics(out_png, width, height)
                    used_scene_cam_actual = bool(use_scene_cam and non_empty_px)
                else:
                    raise render_exc

            digest = hashlib.sha256(out_png.read_bytes()).hexdigest()[:16]
            shots.append(
                {
                    "name": vname,
                    "filename": filename,
                    "used_scene_camera": used_scene_cam_actual,
                    "judge_lit": judge_lit,
                    "azimuth_deg": round(az_deg, 2),
                    "elevation_deg": round(el_deg, 2),
                    "distance_scale": round(dist_scale, 3),
                    "target_offset": [round(x, 3) for x in off_norm],
                    "lens_mm": round(lens_mm, 1),
                    "width": width,
                    "height": height,
                    "samples": samples,
                    "mean_lum": round(mean_lum, 2),
                    "center_std": round(center_std, 2),
                    "canvas_non_empty": non_empty_px,
                    "sha256": digest,
                }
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
