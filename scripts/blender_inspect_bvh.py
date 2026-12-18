"""BVH mesh-surface contact and grounding analysis for headless Blender 5.0 inspection."""
from __future__ import annotations

import math
import statistics
from collections import deque
from typing import Any

import bpy
import mathutils
import numpy as np
from mathutils.bvhtree import BVHTree

MAX_BVH_POLYS = 30000
MAX_SAMPLE_VERTS = 360


def _clamp(val: float, lo: float, hi: float) -> float:
    if not math.isfinite(val):
        return lo
    return max(lo, min(hi, val))


def _build_mesh_bvh(wpts: np.ndarray, me: bpy.types.Mesh) -> tuple[BVHTree | None, list[mathutils.Vector]]:
    n_verts = len(wpts)
    if n_verts == 0:
        return None, []
    step_v = max(1, n_verts // MAX_SAMPLE_VERTS)
    sample_pts = [
        mathutils.Vector((float(p[0]), float(p[1]), float(p[2])))
        for p in wpts[::step_v][:MAX_SAMPLE_VERTS]
    ]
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
        ra, rb = find(int(edge_verts[i])), find(int(edge_verts[i + 1]))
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
        omins, omaxs = sub.min(axis=0).tolist(), sub.max(axis=0).tolist()
        diag = math.sqrt(sum((omaxs[k] - omins[k]) ** 2 for k in range(3)))
        if diag <= 1e-4:
            continue
        step_v = max(1, len(sub) // MAX_SAMPLE_VERTS)
        samples = [
            mathutils.Vector((float(p[0]), float(p[1]), float(p[2])))
            for p in sub[::step_v][:MAX_SAMPLE_VERTS]
        ]
        bvh = None
        plist = polys_by_root.get(r) or []
        if plist and len(plist) <= MAX_BVH_POLYS:
            try:
                bvh = BVHTree.FromPolygons(verts_list_all, plist, all_triangles=False)
            except Exception:
                bvh = None
        parts.append({
            "label": f"{base_label}_island_{idx}",
            "mins": omins, "maxs": omaxs, "diag": diag, "bvh": bvh, "samples": samples,
        })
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


def _collect_eval_mesh_records() -> tuple[
    int, int, int, list[float], list[float],
    list[dict[str, Any]], list[tuple[bpy.types.Object, np.ndarray, bpy.types.Mesh]],
]:
    depsgraph = bpy.context.evaluated_depsgraph_get()
    geom_types = {"MESH", "CURVE", "SURFACE", "META", "FONT"}
    mesh_count, vertex_count, face_count = 0, 0, 0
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
        omins, omaxs = wpts.min(axis=0).tolist(), wpts.max(axis=0).tolist()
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
        obj_records.append({
            "label": f"obj_{mesh_count:03d}", "name_lower": obj.name.lower(),
            "mins": omins, "maxs": omaxs, "diag": diag, "verts": n_verts,
            "bvh": bvh, "samples": samples,
        })
        if len(raw_eval_entries) < 3:
            raw_eval_entries.append((eval_obj, wpts, me))
        else:
            eval_obj.to_mesh_clear()

    return mesh_count, vertex_count, face_count, all_mins, all_maxs, obj_records, raw_eval_entries


def _classify_backdrop_and_floor(
    obj_records: list[dict[str, Any]], all_mins: list[float], all_maxs: list[float]
) -> tuple[set[int], set[int]]:
    diags = [r["diag"] for r in obj_records if r["diag"] > 1e-4]
    med_d = statistics.median(diags) if diags else 1.0
    backdrop_indices: set[int] = set()
    ground_plane_indices: set[int] = set()

    if len(obj_records) >= 2:
        for idx, rec in enumerate(obj_records):
            ext_x, ext_y, ext_z = (rec["maxs"][k] - rec["mins"][k] for k in range(3))
            horiz = max(ext_x, ext_y)
            nm = rec["name_lower"]
            is_sky = any(tok in nm for tok in ("skydome", "sky_dome", "backdrop", "infinity", "horizon"))
            if len(obj_records) >= 5 and ((is_sky and rec["diag"] > med_d * 3.5) or rec["diag"] > max(med_d * 18.0, 25.0)):
                backdrop_indices.add(idx)
                continue
            is_flat = ext_z <= max(0.08, 0.045 * horiz)
            is_near_bottom = rec["mins"][2] <= all_mins[2] + max(0.15, 0.08 * (all_maxs[2] - all_mins[2]))
            named_floor = any(tok in nm for tok in ("floor", "ground", "stage", "studio_plane", "sweep", "cyclorama"))
            if is_flat and is_near_bottom and (horiz >= max(med_d * 3.0, 2.5) or (named_floor and horiz >= max(med_d * 1.6, 1.2))):
                ground_plane_indices.add(idx)

    excluded_for_subject = set(backdrop_indices)
    if len(obj_records) - len(backdrop_indices) - len(ground_plane_indices) >= 1:
        non_bg = [
            obj_records[i] for i in range(len(obj_records))
            if i not in backdrop_indices and i not in ground_plane_indices
        ]
        if non_bg:
            sub_span_x = max(r["maxs"][0] for r in non_bg) - min(r["mins"][0] for r in non_bg)
            sub_span_y = max(r["maxs"][1] for r in non_bg) - min(r["mins"][1] for r in non_bg)
            sub_horiz = max(sub_span_x, sub_span_y, 0.1)
            for gi in ground_plane_indices:
                gr = obj_records[gi]
                g_horiz = max(gr["maxs"][0] - gr["mins"][0], gr["maxs"][1] - gr["mins"][1])
                if g_horiz >= sub_horiz * 1.8:
                    excluded_for_subject.add(gi)
    return excluded_for_subject, ground_plane_indices


def _traverse_bvh_grounding(
    *,
    parts_for_check: list[dict[str, Any]],
    ground_plane_recs: list[dict[str, Any]],
    ground_plane_detected: bool,
    ground_ref_z: float,
    sub_mins: list[float],
    sub_center: list[float],
    sub_diag: float,
    sub_radius: float,
) -> tuple[set[int], list[dict[str, Any]], float]:
    contact_eps = max(0.012, 0.012 * sub_diag)
    n_parts = len(parts_for_check)
    base_z = sub_mins[2]
    grounded: set[int] = set()
    q: deque[int] = deque()

    for i, p in enumerate(parts_for_check):
        touches_base = p["mins"][2] <= base_z + contact_eps
        touches_floor = False
        if ground_plane_detected:
            if p["mins"][2] <= ground_ref_z + contact_eps:
                touches_floor = True
            else:
                touches_floor = any(_bvh_surface_distance(p, gr, contact_eps) <= contact_eps for gr in ground_plane_recs)
        if touches_base or touches_floor:
            grounded.add(i)
            q.append(i)

    while q:
        cur = q.popleft()
        pa = parts_for_check[cur]
        for nxt in range(n_parts):
            if nxt not in grounded and _bvh_surface_distance(pa, parts_for_check[nxt], contact_eps) <= contact_eps:
                grounded.add(nxt)
                q.append(nxt)

    floating_parts: list[dict[str, Any]] = []
    search_cap = max(2.0, sub_diag * 2.0)
    for i, p in enumerate(parts_for_check):
        if i in grounded:
            continue
        best_gap = math.inf
        for gi in grounded:
            best_gap = min(best_gap, _bvh_surface_distance(p, parts_for_check[gi], min(best_gap, search_cap)))
        for gr in ground_plane_recs:
            best_gap = min(best_gap, _bvh_surface_distance(p, gr, min(best_gap, search_cap)))
        if not math.isfinite(best_gap):
            best_gap = max(0.0, p["mins"][2] - (ground_ref_z if ground_plane_detected else 0.0))
        p_center = [(p["mins"][k] + p["maxs"][k]) * 0.5 for k in range(3)]
        offset_norm = [round(_clamp((p_center[k] - sub_center[k]) / sub_radius, -1.5, 1.5), 3) for k in range(3)]
        floating_parts.append({
            "part": f"part_{i:02d}",
            "min_z": round(p["mins"][2], 4),
            "gap_m": round(best_gap, 4),
            "target_offset_hint": offset_norm,
            "extents": [round(p["maxs"][k] - p["mins"][k], 4) for k in range(3)],
        })
    floating_parts.sort(key=lambda x: x["gap_m"], reverse=True)
    return grounded, floating_parts, contact_eps


def _analyze_geometry_and_grounding() -> tuple[dict[str, Any], list[float], list[float]]:
    (
        mesh_count, vertex_count, face_count, all_mins, all_maxs, obj_records, raw_eval_entries,
    ) = _collect_eval_mesh_records()
    non_empty = mesh_count > 0 and vertex_count > 0 and all(math.isfinite(x) for x in all_mins + all_maxs)
    if not non_empty:
        for eval_obj, _, _ in raw_eval_entries:
            eval_obj.to_mesh_clear()
        empty_stats = {
            "mesh_count": 0, "vertex_count": 0, "face_count": 0,
            "bbox_min": None, "bbox_max": None, "bbox_extents": None,
            "subject_bbox_min": None, "subject_bbox_max": None, "subject_bbox_extents": None,
            "min_z_ground_gap": None, "all_min_z": None, "ground_plane_detected": False,
            "contact_method": "bvh_mesh_surface", "total_parts_checked": 0,
            "grounded_part_count": 0, "floating_part_count": 0,
            "has_floating_parts": False, "floating_parts": [], "non_empty_geom": False,
        }
        return empty_stats, [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]

    excluded_for_subject, ground_plane_indices = _classify_backdrop_and_floor(obj_records, all_mins, all_maxs)
    subject_recs = [obj_records[i] for i in range(len(obj_records)) if i not in excluded_for_subject] or obj_records
    sub_mins = [min(r["mins"][k] for r in subject_recs) for k in range(3)]
    sub_maxs = [max(r["maxs"][k] for r in subject_recs) for k in range(3)]
    sub_ext = [sub_maxs[k] - sub_mins[k] for k in range(3)]
    sub_center = [(sub_mins[k] + sub_maxs[k]) * 0.5 for k in range(3)]
    sub_diag = max(0.05, math.sqrt(sum(e * e for e in sub_ext)))
    sub_radius = max(0.1, 0.5 * sub_diag)

    ground_plane_detected = len(ground_plane_indices) > 0
    ground_plane_recs = [obj_records[i] for i in ground_plane_indices]
    ground_ref_z = max(r["maxs"][2] for r in ground_plane_recs) if ground_plane_detected else 0.0

    parts_for_check: list[dict[str, Any]] = []
    if len(subject_recs) <= 3 and len(raw_eval_entries) == len(obj_records):
        for idx, (_eval_obj, wpts, me) in enumerate(raw_eval_entries):
            if idx not in excluded_for_subject:
                parts_for_check.extend(_split_mesh_islands_with_bvh(wpts, me, obj_records[idx]["label"]))
    else:
        parts_for_check.extend(subject_recs)
    for eval_obj, _, _ in raw_eval_entries:
        eval_obj.to_mesh_clear()

    bvh_parts_count = sum(1 for p in parts_for_check if p.get("bvh") is not None)
    grounded, floating_parts, contact_eps = _traverse_bvh_grounding(
        parts_for_check=parts_for_check, ground_plane_recs=ground_plane_recs,
        ground_plane_detected=ground_plane_detected, ground_ref_z=ground_ref_z,
        sub_mins=sub_mins, sub_center=sub_center, sub_diag=sub_diag, sub_radius=sub_radius,
    )
    stats = {
        "mesh_count": mesh_count, "vertex_count": vertex_count, "face_count": face_count,
        "bbox_min": [round(x, 4) for x in all_mins],
        "bbox_max": [round(x, 4) for x in all_maxs],
        "bbox_extents": [round(all_maxs[k] - all_mins[k], 4) for k in range(3)],
        "subject_bbox_min": [round(x, 4) for x in sub_mins],
        "subject_bbox_max": [round(x, 4) for x in sub_maxs],
        "subject_bbox_extents": [round(e, 4) for e in sub_ext],
        "all_min_z": round(all_mins[2], 4),
        "min_z_ground_gap": round(sub_mins[2] - (ground_ref_z if ground_plane_detected else 0.0), 4),
        "ground_plane_detected": ground_plane_detected,
        "contact_method": "bvh_mesh_surface" if bvh_parts_count > 0 else "aabb_fallback",
        "bvh_parts_count": bvh_parts_count,
        "contact_eps_m": round(contact_eps, 4),
        "total_parts_checked": len(parts_for_check),
        "grounded_part_count": len(grounded),
        "floating_part_count": len(floating_parts),
        "has_floating_parts": len(floating_parts) > 0,
        "floating_parts": floating_parts[:8],
        "non_empty_geom": True,
    }
    return stats, sub_mins, sub_maxs
