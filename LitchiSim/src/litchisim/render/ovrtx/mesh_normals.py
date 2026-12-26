"""Split smooth vertex fans at sharp creases while preserving face-corner UV order."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

# MuJoCo mjtGeom enum constants (avoids hard mujoco import requirement here)
MJGEOM_PLANE = 0
MJGEOM_CYLINDER = 5
MJGEOM_BOX = 6
MJGEOM_MESH = 7

# Empirically calibrated crease thresholds (from dihedral histograms of SHARPA/FR3/tomato/plate)
DEFAULT_MECHANICAL_CREASE_DEG = 38.0  # Dead valley (35-42 deg): smooth shells, sharp 45-deg CNC chamfers & 90-deg slots
DEFAULT_ORGANIC_CREASE_DEG = 60.0  # Smooth organic fruit/vine curvature & glazed ceramic dish transition, crisp plate rim
DEFAULT_CYLINDER_CREASE_DEG = 40.0  # Smooth curved barrel, razor-sharp 90-deg endcaps


def weld_vertices(
    verts: np.ndarray, weld_tol: float = 1e-6
) -> tuple[np.ndarray, np.ndarray]:
    """Weld coincident vertices within `weld_tol` meters.

    Uses exact `np.unique` collapse first (instantly collapses 3*F STL triangle soup),
    followed by `cKDTree.query_pairs(r=weld_tol)` + connected components so vertices
    straddling a grid cell boundary are never missed.

    Returns:
        welded_verts: (V_w, 3) float64 mean position of each welded vertex cluster.
        vert_map:     (V,) int32 mapping original vertex index -> welded vertex index.
    """
    v64 = np.ascontiguousarray(verts, dtype=np.float64)
    n_v = len(v64)
    if n_v == 0:
        return np.empty((0, 3), dtype=np.float64), np.empty((0,), dtype=np.int32)

    # Fast exact duplicate collapse (handles binary STL triangle soup in ~1 ms)
    # Using structured view on contiguous float64 is ~5x faster than np.unique(axis=0).
    v_view = v64.view(np.dtype((np.void, v64.dtype.itemsize * 3))).ravel()
    _, uniq_idx, inv_exact = np.unique(v_view, return_index=True, return_inverse=True)
    uniq_v = v64[uniq_idx]
    n_u = len(uniq_v)

    if weld_tol <= 0.0 or n_u <= 1:
        return uniq_v, inv_exact.astype(np.int32, copy=False)

    # Tolerance-based welding on unique vertices via cKDTree
    tree = cKDTree(uniq_v)
    pairs = tree.query_pairs(r=float(weld_tol), output_type="ndarray")
    if len(pairs) == 0:
        return uniq_v, inv_exact.astype(np.int32, copy=False)

    # Connected components over close vertex pairs
    rows = np.concatenate([pairs[:, 0], pairs[:, 1]])
    cols = np.concatenate([pairs[:, 1], pairs[:, 0]])
    data = np.ones(len(rows), dtype=np.int8)
    adj = coo_matrix((data, (rows, cols)), shape=(n_u, n_u))
    n_comp, comp_u = connected_components(adj, directed=False, return_labels=True)

    # Compute cluster centroid for each welded vertex
    counts = np.bincount(comp_u, minlength=n_comp).astype(np.float64)
    welded = np.empty((n_comp, 3), dtype=np.float64)
    for ax in range(3):
        welded[:, ax] = (
            np.bincount(comp_u, weights=uniq_v[:, ax], minlength=n_comp) / counts
        )

    vert_map = comp_u[inv_exact].astype(np.int32, copy=False)
    return welded, vert_map


def _compute_face_normals_and_angles(
    verts64: np.ndarray,
    faces: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute unit face normals `(F, 3)`, interior corner angles `(F, 3)`, and valid mask `(F,)`."""
    p0 = verts64[faces[:, 0]]
    p1 = verts64[faces[:, 1]]
    p2 = verts64[faces[:, 2]]

    e01 = p1 - p0
    e12 = p2 - p1
    e20 = p0 - p2

    raw_n = np.cross(e01, -e20)
    len_n = np.linalg.norm(raw_n, axis=1)
    valid = len_n > 1e-15

    fn = np.zeros_like(raw_n)
    fn[valid] = raw_n[valid] / len_n[valid, None]
    fn[~valid] = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    # Interior triangle angles for angle-weighted vertex normal accumulation
    l01 = np.maximum(np.linalg.norm(e01, axis=1, keepdims=True), 1e-15)
    l12 = np.maximum(np.linalg.norm(e12, axis=1, keepdims=True), 1e-15)
    l20 = np.maximum(np.linalg.norm(e20, axis=1, keepdims=True), 1e-15)
    u01 = e01 / l01
    u12 = e12 / l12
    u20 = e20 / l20

    th0 = np.arccos(np.clip(np.sum(u01 * (-u20), axis=1), -1.0, 1.0))
    th1 = np.arccos(np.clip(np.sum(u12 * (-u01), axis=1), -1.0, 1.0))
    th2 = np.arccos(np.clip(np.sum(u20 * (-u12), axis=1), -1.0, 1.0))
    angles = np.stack([th0, th1, th2], axis=1)
    angles[~valid] = 0.0
    return fn, angles, valid


def _smooth_corner_components(
    verts: np.ndarray,
    faces: np.ndarray,
    *,
    crease_angle_deg: float = DEFAULT_MECHANICAL_CREASE_DEG,
    weld_tol: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Core vectorized crease-angle corner-component solver.

    Returns:
        welded_verts: (V_w, 3) float64
        wf:           (F, 3) int32 welded face vertex indices
        comp_id:      (3*F,) int32 smooth component id per face-corner (`3*f + c`)
        comp_normals: (n_comp, 3) float32 unit normal per smooth component
        comp_wvert:   (n_comp,) int32 welded vertex id of each smooth component
    """
    verts, faces = np.asarray(verts), np.asarray(faces)
    if verts.ndim != 2 or verts.shape[1] != 3 or not np.isfinite(verts).all():
        raise ValueError("Expected finite XYZ vertices")
    if (
        faces.ndim != 2
        or faces.shape[1] != 3
        or not np.issubdtype(faces.dtype, np.integer)
    ):
        raise ValueError("Expected integer triangle indices")
    if faces.size and (faces.min() < 0 or faces.max() >= len(verts)):
        raise ValueError("Triangle index outside vertex array")
    if not 0 <= crease_angle_deg <= 180 or not np.isfinite(weld_tol) or weld_tol < 0:
        raise ValueError(
            "Expected a crease angle in [0, 180] and nonnegative finite weld tolerance"
        )
    faces_i32 = np.ascontiguousarray(faces, dtype=np.int32)
    n_f = len(faces_i32)
    n_corners = 3 * n_f
    if n_f == 0:
        return (
            np.empty((0, 3), dtype=np.float64),
            np.empty((0, 3), dtype=np.int32),
            np.empty((0,), dtype=np.int32),
            np.empty((0, 3), dtype=np.float32),
            np.empty((0,), dtype=np.int32),
        )

    v64 = np.ascontiguousarray(verts, dtype=np.float64)
    fn, corner_angles, valid_face = _compute_face_normals_and_angles(v64, faces_i32)

    # Zero-crease fast path: every face-corner is its own flat component
    if crease_angle_deg <= 0.0:
        welded_verts, vert_map = weld_vertices(v64, weld_tol=weld_tol)
        wf = vert_map[faces_i32]
        comp_id = np.arange(n_corners, dtype=np.int32)
        comp_normals = np.repeat(fn, 3, axis=0).astype(np.float32)
        comp_wvert = wf.reshape(-1)
        return welded_verts, wf, comp_id, comp_normals, comp_wvert

    welded_verts, vert_map = weld_vertices(v64, weld_tol=weld_tol)
    n_wv = len(welded_verts)
    wf = vert_map[faces_i32]  # (F, 3)

    # Build 3*F half-edges with canonical (w_lo, w_hi) keys and matching global corner IDs
    f_idx = np.arange(n_f, dtype=np.int32)
    # Edge 0: (c0, c1), Edge 1: (c1, c2), Edge 2: (c2, c0)
    wa = np.concatenate([wf[:, 0], wf[:, 1], wf[:, 2]])
    wb = np.concatenate([wf[:, 1], wf[:, 2], wf[:, 0]])
    ca = np.concatenate([3 * f_idx + 0, 3 * f_idx + 1, 3 * f_idx + 2])
    cb = np.concatenate([3 * f_idx + 1, 3 * f_idx + 2, 3 * f_idx + 0])
    ef = np.concatenate([f_idx, f_idx, f_idx])

    # Drop degenerate zero-length welded edges and edges from degenerate faces
    keep = (wa != wb) & valid_face[ef]
    wa, wb, ca, cb, ef = wa[keep], wb[keep], ca[keep], cb[keep], ef[keep]

    swap = wa > wb
    w_lo = np.where(swap, wb, wa)
    w_hi = np.where(swap, wa, wb)
    c_lo = np.where(swap, cb, ca)
    c_hi = np.where(swap, ca, cb)

    # Sort edges by undirected key `(w_lo, w_hi)`
    stride = np.int64(n_wv + 1)
    keys = w_lo.astype(np.int64) * stride + w_hi.astype(np.int64)
    order = np.argsort(keys, kind="mergesort")
    keys_s = keys[order]
    ef_s = ef[order]
    c_lo_s = c_lo[order]
    c_hi_s = c_hi[order]

    # Identify shared edge groups
    n_e = len(keys_s)
    if n_e >= 2:
        diff = np.empty(n_e + 1, dtype=bool)
        diff[0] = True
        diff[-1] = True
        diff[1:-1] = keys_s[1:] != keys_s[:-1]
        bounds = np.flatnonzero(diff)
        starts = bounds[:-1]
        counts = np.diff(bounds)

        # Fast vectorized manifold path: counts == 2
        s2 = starts[counts == 2]
        ia_list = [s2]
        ib_list = [s2 + 1]

        # Non-manifold edges (counts > 2): enumerate pairs (capped at 16 to avoid O(k^2) blowup on bad geometry)
        nm_mask = counts > 2
        if np.any(nm_mask):
            nm_starts = starts[nm_mask]
            nm_counts = counts[nm_mask]
            nm_a = []
            nm_b = []
            for st, cnt in zip(nm_starts.tolist(), nm_counts.tolist()):
                c_lim = min(cnt, 16)
                for i in range(c_lim):
                    for j in range(i + 1, c_lim):
                        nm_a.append(st + i)
                        nm_b.append(st + j)
            if nm_a:
                ia_list.append(np.asarray(nm_a, dtype=np.int64))
                ib_list.append(np.asarray(nm_b, dtype=np.int64))

        ia = np.concatenate(ia_list)
        ib = np.concatenate(ib_list)
    else:
        ia = np.empty((0,), dtype=np.int64)
        ib = np.empty((0,), dtype=np.int64)

    # Filter shared edges by crease-angle threshold
    cos_thresh = math.cos(math.radians(float(crease_angle_deg)))
    if len(ia) > 0:
        fa = ef_s[ia]
        fb = ef_s[ib]
        dots = np.sum(fn[fa] * fn[fb], axis=1)
        smooth = (fa != fb) & (dots > cos_thresh)
        ia_sm = ia[smooth]
        ib_sm = ib[smooth]
    else:
        ia_sm = ia
        ib_sm = ib

    # Connect matching corners at both endpoints (w_lo and w_hi) of every smooth edge
    if len(ia_sm) > 0:
        u_nodes = np.concatenate([c_lo_s[ia_sm], c_hi_s[ia_sm]])
        v_nodes = np.concatenate([c_lo_s[ib_sm], c_hi_s[ib_sm]])
        rows = np.concatenate([u_nodes, v_nodes])
        cols = np.concatenate([v_nodes, u_nodes])
        data = np.ones(len(rows), dtype=np.int8)
        graph = coo_matrix((data, (rows, cols)), shape=(n_corners, n_corners))
        n_comp, comp_id = connected_components(
            graph, directed=False, return_labels=True
        )
        comp_id = comp_id.astype(np.int32, copy=False)
    else:
        n_comp = n_corners
        comp_id = np.arange(n_corners, dtype=np.int32)

    # Accumulate angle-weighted face normals per smooth component
    w_flat = corner_angles.reshape(-1)  # (3*F,)
    fn_corners = np.repeat(fn, 3, axis=0)  # (3*F, 3)
    w_fn = fn_corners * w_flat[:, None]

    sum_n = np.empty((n_comp, 3), dtype=np.float64)
    for ax in range(3):
        sum_n[:, ax] = np.bincount(comp_id, weights=w_fn[:, ax], minlength=n_comp)

    norms = np.linalg.norm(sum_n, axis=1)
    good = norms > 1e-12
    comp_normals = np.empty((n_comp, 3), dtype=np.float64)
    comp_normals[good] = sum_n[good] / norms[good, None]
    if not np.all(good):
        # Fallback for any degenerate/zero-weight component: take first corner's face normal
        first_corner = np.empty(n_comp, dtype=np.int32)
        first_corner[comp_id] = np.arange(n_corners, dtype=np.int32)
        bad_ids = np.flatnonzero(~good)
        comp_normals[bad_ids] = fn_corners[first_corner[bad_ids]]

    # Map each component to its welded vertex index
    comp_wvert = np.empty(n_comp, dtype=np.int32)
    comp_wvert[comp_id] = wf.reshape(-1)

    return welded_verts, wf, comp_id, comp_normals.astype(np.float32), comp_wvert


def compute_crease_split_normals(
    verts: np.ndarray,
    faces: np.ndarray,
    *,
    crease_angle_deg: float = DEFAULT_MECHANICAL_CREASE_DEG,
    weld_tol: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute minimal crease-split smooth vertex normals (`interpolation = "vertex"`).

    Vertices on smooth curved regions are welded and share one angle-weighted smooth
    normal; vertices along sharp creases (`dihedral >= crease_angle_deg`) are split
    into one vertex per smooth incident fan.

    Exact face and corner ordering `(f, 0), (f, 1), (f, 2)` is preserved so any
    face-varying UV attribute (`primvars:st`) requires ZERO remapping.

    Returns:
        split_verts:   (V_split, 3) float32
        split_faces:   (F, 3) int32
        split_normals: (V_split, 3) float32 unit normals
    """
    welded_verts, _wf, comp_id, comp_normals, comp_wvert = _smooth_corner_components(
        verts, faces, crease_angle_deg=crease_angle_deg, weld_tol=weld_tol
    )
    split_verts = welded_verts[comp_wvert].astype(np.float32)
    split_faces = comp_id.reshape(-1, 3).astype(np.int32)
    return split_verts, split_faces, comp_normals


def compute_facevarying_crease_normals(
    verts: np.ndarray,
    faces: np.ndarray,
    *,
    crease_angle_deg: float = DEFAULT_MECHANICAL_CREASE_DEG,
    weld_tol: float = 1e-6,
) -> np.ndarray:
    """Compute crease-split smooth normals in USD `faceVarying` layout `(3*F, 3)`.

    Keeps original `(verts, faces)` topology untouched while assigning exact smooth
    angle-weighted normals per face-corner (`faces.reshape(-1)` order).
    """
    _wv, _wf, comp_id, comp_normals, _cw = _smooth_corner_components(
        verts, faces, crease_angle_deg=crease_angle_deg, weld_tol=weld_tol
    )
    return comp_normals[comp_id].astype(np.float32, copy=False)


def choose_crease_angle_deg(
    geom_name: str,
    mat_name: str = "",
    geom_type: int = MJGEOM_MESH,
) -> float:
    """Category-aware crease-angle policy (degrees; `0.0` means flat crisp edges).

    Calibrated from dihedral angle histograms across all 91 unique visible meshes in
    the dual-FR3 + SHARPA harvest scene:
      - Boxes / planes / room architecture / rectangular boxes / gold rack: `0.0 deg`
      - Cylinders (wrist mount sleeves): `40.0 deg` (smooth curved barrel, sharp 90-deg caps)
      - SHARPA hands / fingers / distal shells / gel pads / FR3 links / mechanical parts:
        `38.0 deg` (dead valley 35-42 deg: silky curved shells, razor-sharp 45-deg CNC
        chamfers and 90-deg mechanical slots/cutouts)
      - Organic fruits / vine / glazed ceramic plate: `60.0 deg` (100% seamless organic
        curvature and smooth ceramic bowl transition, crisp 86-180 deg outer rim)
    """
    if geom_type in (MJGEOM_BOX, MJGEOM_PLANE):
        return 0.0
    if geom_type == MJGEOM_CYLINDER:
        return DEFAULT_CYLINDER_CREASE_DEG

    s = f"{geom_name} {mat_name}".lower()

    # Explicitly flat architectural / rectangular props (preserve crisp 90-deg edges, skip extra normals)
    if any(
        k in s
        for k in (
            "tomato_box",
            "gold_rack",
            "workbench",
            "blue_platform",
            "blue_foot",
            "room_wall",
            "back_wall",
            "front_wall",
            "left_wall",
            "right_wall",
            "room_floor",
            "vis_floor",
            "cabinet",
            "blind",
        )
    ):
        return 0.0

    # Organic fruits, vines, and curved ceramic tableware
    if any(
        k in s
        for k in (
            "tomato",
            "fruit",
            "mat_skin",
            "skin",
            "stem",
            "vine",
            "pedicel",
            "grape",
            "leaf",
            "plate",
            "ceramic",
        )
    ):
        return DEFAULT_ORGANIC_CREASE_DEG

    # Mechanical CAD assemblies (SHARPA hands, fingers, DP shells, gel pads, FR3 arms, mounts)
    if any(
        k in s
        for k in (
            "sharpa",
            "fr3",
            "dual_arm",
            "vis_left_",
            "vis_right_",
            "finger",
            "thumb",
            "palm",
            "wrist",
            "flange",
            "elastomer",
            "_dp",
            "_pp",
            "_mp",
            "_mc",
            "mount",
            "joint",
        )
    ):
        return DEFAULT_MECHANICAL_CREASE_DEG

    return DEFAULT_MECHANICAL_CREASE_DEG


def compute_mesh_dihedral_stats(
    verts: np.ndarray,
    faces: np.ndarray,
    *,
    weld_tol: float = 1e-6,
) -> dict[str, Any]:
    """Compute weld rate and shared-edge dihedral angle summary for a triangle mesh."""
    v64 = np.ascontiguousarray(verts, dtype=np.float64)
    faces_i32 = np.ascontiguousarray(faces, dtype=np.int32)
    welded, vmap = weld_vertices(v64, weld_tol=weld_tol)
    n_wv = len(welded)
    wf = vmap[faces_i32]
    fn, _, valid = _compute_face_normals_and_angles(v64, faces_i32)

    edges = np.vstack([wf[:, [0, 1]], wf[:, [1, 2]], wf[:, [2, 0]]])
    fids = np.tile(np.arange(len(faces_i32), dtype=np.int32), 3)
    ok = (edges[:, 0] != edges[:, 1]) & valid[fids]
    edges, fids = edges[ok], fids[ok]
    lo = np.minimum(edges[:, 0], edges[:, 1])
    hi = np.maximum(edges[:, 0], edges[:, 1])
    keys = lo.astype(np.int64) * (n_wv + 1) + hi.astype(np.int64)
    order = np.argsort(keys)
    ks, fs = keys[order], fids[order]
    same = ks[:-1] == ks[1:]
    fa, fb = fs[:-1][same], fs[1:][same]
    dots = np.clip(np.sum(fn[fa] * fn[fb], axis=1), -1.0, 1.0)
    angles = np.degrees(np.arccos(dots))

    return {
        "raw_verts": len(v64),
        "welded_verts": int(n_wv),
        "weld_reduction_pct": round(float((1.0 - n_wv / max(len(v64), 1)) * 100.0), 2),
        "num_faces": len(faces_i32),
        "num_shared_edges": len(angles),
        "dihedral_p50_deg": round(float(np.percentile(angles, 50)), 2)
        if len(angles)
        else 0.0,
        "dihedral_p80_deg": round(float(np.percentile(angles, 80)), 2)
        if len(angles)
        else 0.0,
        "dihedral_p90_deg": round(float(np.percentile(angles, 90)), 2)
        if len(angles)
        else 0.0,
        "pct_lt_35deg": round(float(np.mean(angles < 35.0) * 100.0), 2)
        if len(angles)
        else 0.0,
        "pct_35_42deg": round(
            float(np.mean((angles >= 35.0) & (angles < 42.0)) * 100.0), 2
        )
        if len(angles)
        else 0.0,
        "pct_42_50deg": round(
            float(np.mean((angles >= 42.0) & (angles < 50.0)) * 100.0), 2
        )
        if len(angles)
        else 0.0,
        "pct_ge_60deg": round(float(np.mean(angles >= 60.0) * 100.0), 2)
        if len(angles)
        else 0.0,
    }
