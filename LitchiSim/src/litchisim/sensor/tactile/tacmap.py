"""TacMap geometry-consistent penetration depth sensor for Newton/Warp.

Implements Sharpa TacMap's normal-projection penetration depth representation
on curved fingertip elastomer pads. Geometry adapted from zchJo/LitChiMimic
PR #4, commit 007bfe9fb1a4c90582e9d71d3d370dd5e19e5417:
  1. Each sensing pad builds a curved (H, W) surface grid of body-local points
     and outward unit surface normals (either ray-projected onto the authored
     pad mesh/primitive or loaded from an explicit calibrated NPZ grid).
  2. Each step transforms every pad's curved grid into world space using live
     Newton body transforms and evaluates volumetric penetration depth along the
     inward surface normal against every bound counterpart collision geometry
     (exact closed-form analytic primitives and Warp BVH triangle meshes).
  3. Outputs a persistent batch-first device tensor ``float32 [N, S, 1, H, W]``
     in metres, matching the canonical dense tactile image layout.
"""

from __future__ import annotations

import fnmatch
import math
from pathlib import Path
from typing import Any

import numpy as np


_GEO_SPHERE = 0
_GEO_BOX = 1
_GEO_CAPSULE = 2
_GEO_CYLINDER = 3
_GEO_ELLIPSOID = 4
_GEO_MESH = 5

_GEO_NAME_TO_CODE = {
    "SPHERE": _GEO_SPHERE,
    "BOX": _GEO_BOX,
    "CAPSULE": _GEO_CAPSULE,
    "CYLINDER": _GEO_CYLINDER,
    "ELLIPSOID": _GEO_ELLIPSOID,
    "MESH": _GEO_MESH,
    "CONVEX_MESH": _GEO_MESH,
}


def _quat_xyzw_to_rotmat(q: np.ndarray) -> np.ndarray:
    x, y, z, w = [float(v) for v in np.asarray(q, dtype=np.float64).reshape(4)]
    n = math.sqrt(x * x + y * y + z * z + w * w)
    if n <= 1.0e-12:
        return np.eye(3, dtype=np.float64)
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
        [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
        [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
    ], dtype=np.float64)


def _normalize_vec(v: np.ndarray, name: str) -> np.ndarray:
    vec = np.asarray(v, dtype=np.float64).reshape(3)
    norm = float(np.linalg.norm(vec))
    if not math.isfinite(norm) or norm <= 1.0e-8:
        raise ValueError(f"{name} must be a finite nonzero 3-vector")
    return vec / norm


def _ensure_outward_winding(vertices: np.ndarray, indices: np.ndarray) -> np.ndarray:
    """Orient closed mesh triangles consistently outward (positive signed volume)."""
    verts = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
    tris = np.asarray(indices, dtype=np.int32).reshape(-1, 3)
    if len(tris) == 0:
        return tris.reshape(-1)
    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]
    signed_vol_6 = float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))))
    if signed_vol_6 < 0.0:
        tris = tris[:, [0, 2, 1]].copy()
    return tris.reshape(-1)


def build_primitive_surface_mesh(
    geo_type_name: str, scale: np.ndarray, subdivisions: int = 24
) -> tuple[np.ndarray, np.ndarray]:
    """Build a closed outward-facing triangle mesh for an analytic primitive."""
    kind = str(geo_type_name).upper()
    s = np.asarray(scale, dtype=np.float64).reshape(-1)
    if kind in {"SPHERE", "ELLIPSOID"}:
        rx = float(s[0])
        ry = float(s[1]) if kind == "ELLIPSOID" and len(s) >= 3 else rx
        rz = float(s[2]) if kind == "ELLIPSOID" and len(s) >= 3 else rx
        n_lat = max(8, subdivisions)
        n_lon = max(12, subdivisions * 2)
        verts = [[0.0, 0.0, rz]]
        for i in range(1, n_lat):
            theta = math.pi * i / n_lat
            st, ct = math.sin(theta), math.cos(theta)
            for j in range(n_lon):
                phi = 2.0 * math.pi * j / n_lon
                verts.append([rx * st * math.cos(phi), ry * st * math.sin(phi), rz * ct])
        verts.append([0.0, 0.0, -rz])
        faces = []
        for j in range(n_lon):
            jn = (j + 1) % n_lon
            faces.append([0, 1 + j, 1 + jn])
        for i in range(n_lat - 2):
            row0 = 1 + i * n_lon
            row1 = 1 + (i + 1) * n_lon
            for j in range(n_lon):
                jn = (j + 1) % n_lon
                faces.append([row0 + j, row1 + j, row1 + jn])
                faces.append([row0 + j, row1 + jn, row0 + jn])
        bot = len(verts) - 1
        last_row = 1 + (n_lat - 2) * n_lon
        for j in range(n_lon):
            jn = (j + 1) % n_lon
            faces.append([last_row + j, bot, last_row + jn])
        v_arr = np.asarray(verts, dtype=np.float32)
        f_arr = _ensure_outward_winding(v_arr, np.asarray(faces, dtype=np.int32))
        return v_arr, f_arr

    if kind == "BOX":
        hx, hy, hz = float(s[0]), float(s[1]), float(s[2])
        v_arr = np.array([
            [-hx, -hy, -hz], [hx, -hy, -hz], [hx, hy, -hz], [-hx, hy, -hz],
            [-hx, -hy, hz], [hx, -hy, hz], [hx, hy, hz], [-hx, hy, hz],
        ], dtype=np.float32)
        faces = np.array([
            [0, 2, 1], [0, 3, 2],
            [4, 5, 6], [4, 6, 7],
            [0, 1, 5], [0, 5, 4],
            [2, 3, 7], [2, 7, 6],
            [0, 4, 7], [0, 7, 3],
            [1, 2, 6], [1, 6, 5],
        ], dtype=np.int32)
        return v_arr, _ensure_outward_winding(v_arr, faces)

    if kind == "CYLINDER":
        r, hh = float(s[0]), float(s[1])
        n_seg = max(16, subdivisions * 2)
        verts = [[0.0, 0.0, hh], [0.0, 0.0, -hh]]
        for j in range(n_seg):
            phi = 2.0 * math.pi * j / n_seg
            verts.append([r * math.cos(phi), r * math.sin(phi), hh])
        for j in range(n_seg):
            phi = 2.0 * math.pi * j / n_seg
            verts.append([r * math.cos(phi), r * math.sin(phi), -hh])
        faces = []
        top_ring = 2
        bot_ring = 2 + n_seg
        for j in range(n_seg):
            jn = (j + 1) % n_seg
            faces.append([0, top_ring + j, top_ring + jn])
            faces.append([1, bot_ring + jn, bot_ring + j])
            faces.append([top_ring + j, bot_ring + j, bot_ring + jn])
            faces.append([top_ring + j, bot_ring + jn, top_ring + jn])
        v_arr = np.asarray(verts, dtype=np.float32)
        return v_arr, _ensure_outward_winding(v_arr, np.asarray(faces, dtype=np.int32))

    if kind == "CAPSULE":
        r, hh = float(s[0]), float(s[1])
        n_hemi = max(6, subdivisions // 2)
        n_lon = max(16, subdivisions * 2)
        verts = [[0.0, 0.0, hh + r]]
        rings = []
        # Top hemisphere (excluding pole)
        for i in range(1, n_hemi + 1):
            theta = (0.5 * math.pi) * i / n_hemi
            st, ct = math.sin(theta), math.cos(theta)
            ring_start = len(verts)
            for j in range(n_lon):
                phi = 2.0 * math.pi * j / n_lon
                verts.append([r * st * math.cos(phi), r * st * math.sin(phi), hh + r * ct])
            rings.append(ring_start)
        # Bottom hemisphere (excluding south pole)
        for i in range(0, n_hemi):
            theta = 0.5 * math.pi + (0.5 * math.pi) * i / n_hemi
            st, ct = math.sin(theta), math.cos(theta)
            ring_start = len(verts)
            for j in range(n_lon):
                phi = 2.0 * math.pi * j / n_lon
                verts.append([r * st * math.cos(phi), r * st * math.sin(phi), -hh + r * ct])
            rings.append(ring_start)
        bot = len(verts)
        verts.append([0.0, 0.0, -hh - r])
        faces = []
        for j in range(n_lon):
            jn = (j + 1) % n_lon
            faces.append([0, rings[0] + j, rings[0] + jn])
        for r_idx in range(len(rings) - 1):
            r0, r1 = rings[r_idx], rings[r_idx + 1]
            for j in range(n_lon):
                jn = (j + 1) % n_lon
                faces.append([r0 + j, r1 + j, r1 + jn])
                faces.append([r0 + j, r1 + jn, r0 + jn])
        for j in range(n_lon):
            jn = (j + 1) % n_lon
            faces.append([rings[-1] + j, bot, rings[-1] + jn])
        v_arr = np.asarray(verts, dtype=np.float32)
        return v_arr, _ensure_outward_winding(v_arr, np.asarray(faces, dtype=np.int32))

    raise ValueError(f"Unsupported TacMap primitive geometry: {geo_type_name}")


def _ray_mesh_first_hit_numpy(
    origins: np.ndarray,
    direction: np.ndarray,
    v0: np.ndarray,
    e1: np.ndarray,
    e2: np.ndarray,
    face_normals: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized Moller-Trumbore first-hit query for shared ray direction."""
    # origins: [M, 3], direction: [3], v0/e1/e2: [F, 3]
    num_rays = origins.shape[0]
    best_t = np.full(num_rays, np.inf, dtype=np.float64)
    best_normal = np.zeros((num_rays, 3), dtype=np.float64)
    hit_mask = np.zeros(num_rays, dtype=bool)
    if len(v0) == 0:
        return hit_mask, best_t, best_normal

    d = np.asarray(direction, dtype=np.float64).reshape(3)
    h = np.cross(d[None, :], e2)  # [F, 3]
    a = np.einsum("ij,ij->i", e1, h)  # [F]
    valid_f = np.abs(a) > 1.0e-12
    if not np.any(valid_f):
        return hit_mask, best_t, best_normal

    v0 = v0[valid_f]
    e1 = e1[valid_f]
    e2 = e2[valid_f]
    h = h[valid_f]
    inv_a = 1.0 / a[valid_f]
    fn = face_normals[valid_f]

    # Process in chunks to keep memory bounded even on dense meshes.
    chunk = 256
    for start in range(0, num_rays, chunk):
        end = min(num_rays, start + chunk)
        ro = origins[start:end]  # [B, 3]
        s = ro[:, None, :] - v0[None, :, :]  # [B, F, 3]
        u = np.einsum("bfi,fi->bf", s, h) * inv_a[None, :]
        q = np.cross(s, e1[None, :, :])
        v = np.einsum("bfi,i->bf", q, d) * inv_a[None, :]
        t = np.einsum("bfi,fi->bf", q, e2) * inv_a[None, :]
        eps = 1.0e-7
        ok = (u >= -eps) & (v >= -eps) & (u + v <= 1.0 + eps) & (t > 1.0e-7)
        t_masked = np.where(ok, t, np.inf)
        min_idx = np.argmin(t_masked, axis=1)
        min_t = t_masked[np.arange(end - start), min_idx]
        found = np.isfinite(min_t)
        hit_mask[start:end] = found
        best_t[start:end] = min_t
        best_normal[start:end] = np.where(found[:, None], fn[min_idx], 0.0)
    return hit_mask, best_t, best_normal


def build_curved_pad_grid_from_mesh(
    vertices: np.ndarray,
    indices: np.ndarray,
    height: int,
    width: int,
    *,
    surface_offset_m: float = 0.0,
    normal_axis: np.ndarray | None = None,
    u_axis: np.ndarray | None = None,
    uv_coverage: float = 0.92,
    elliptical_mask: bool = False,
    body_offset_hint: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample a curved (H, W) surface point & outward-normal grid on a pad mesh.

    Returns:
      points: float32 [H, W, 3] in shape-local coordinates (including surface_offset_m)
      normals: float32 [H, W, 3] outward unit surface normals in shape-local coordinates
      mask: float32 [H, W] in {0.0, 1.0}
    """
    if height <= 0 or width <= 0:
        raise ValueError("TacMap grid height and width must be positive")
    if not math.isfinite(surface_offset_m) or surface_offset_m < 0.0:
        raise ValueError("surface_offset_m must be finite and nonnegative")
    if not (0.1 <= uv_coverage <= 1.0):
        raise ValueError("uv_coverage must lie in [0.1, 1.0]")

    verts = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
    tris = _ensure_outward_winding(verts, indices).reshape(-1, 3)
    if len(verts) < 3 or len(tris) < 1:
        raise ValueError("Sensor pad mesh must contain at least one triangle")

    centroid = verts.mean(axis=0)
    centered = verts - centroid
    _, _, vt = np.linalg.svd(centered, full_matrices=False)

    if normal_axis is not None:
        n_axis = _normalize_vec(normal_axis, "normal_axis")
    else:
        # Thinnest principal axis of an elastomer cap is perpendicular to the pad.
        n_axis = _normalize_vec(vt[2], "inferred normal_axis")
        if body_offset_hint is not None:
            hint = np.asarray(body_offset_hint, dtype=np.float64).reshape(3)
            if float(np.linalg.norm(hint)) > 1.0e-6 and float(np.dot(n_axis, hint)) < 0.0:
                n_axis = -n_axis

    if u_axis is not None:
        t_u = np.asarray(u_axis, dtype=np.float64).reshape(3)
        t_u = t_u - np.dot(t_u, n_axis) * n_axis
        t_u = _normalize_vec(t_u, "u_axis")
    else:
        # Project primary principal axis orthogonal to n_axis.
        cand = vt[0] - np.dot(vt[0], n_axis) * n_axis
        if float(np.linalg.norm(cand)) < 1.0e-6:
            cand = vt[1] - np.dot(vt[1], n_axis) * n_axis
        if float(np.linalg.norm(cand)) < 1.0e-6:
            fallback = np.array([1.0, 0.0, 0.0]) if abs(n_axis[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
            cand = fallback - np.dot(fallback, n_axis) * n_axis
        t_u = _normalize_vec(cand, "inferred u_axis")
    t_v = _normalize_vec(np.cross(n_axis, t_u), "v_axis")

    proj_u = centered @ t_u
    proj_v = centered @ t_v
    proj_n = centered @ n_axis
    u_min, u_max = float(proj_u.min()), float(proj_u.max())
    v_min, v_max = float(proj_v.min()), float(proj_v.max())
    u_center = 0.5 * (u_min + u_max)
    v_center = 0.5 * (v_min + v_max)
    u_half = 0.5 * (u_max - u_min) * float(uv_coverage)
    v_half = 0.5 * (v_max - v_min) * float(uv_coverage)
    n_outer = float(proj_n.max()) + max(0.05, float(proj_n.max() - proj_n.min()) + 0.02)

    us = np.linspace(-1.0, 1.0, width, dtype=np.float64)
    vs = np.linspace(-1.0, 1.0, height, dtype=np.float64)
    uu, vv = np.meshgrid(us, vs, indexing="xy")  # [H, W]
    flat_u = (u_center + uu.reshape(-1) * u_half)
    flat_v = (v_center + vv.reshape(-1) * v_half)
    origins = (
        centroid[None, :]
        + flat_u[:, None] * t_u[None, :]
        + flat_v[:, None] * t_v[None, :]
        + n_outer * n_axis[None, :]
    )

    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]
    e1 = v1 - v0
    e2 = v2 - v0
    fn = np.cross(e1, e2)
    fn_norm = np.linalg.norm(fn, axis=1, keepdims=True)
    fn = np.where(fn_norm > 1.0e-12, fn / np.maximum(fn_norm, 1.0e-12), n_axis[None, :])

    ray_dir = -n_axis
    hits, hit_t, hit_n = _ray_mesh_first_hit_numpy(origins, ray_dir, v0, e1, e2, fn)

    # Orient hit normals consistently outward along +n_axis.
    flip = np.einsum("ij,j->i", hit_n, n_axis) < 0.0
    hit_n = np.where(flip[:, None], -hit_n, hit_n)
    hit_n_norm = np.linalg.norm(hit_n, axis=1, keepdims=True)
    hit_n = np.where(hit_n_norm > 1.0e-8, hit_n / np.maximum(hit_n_norm, 1.0e-8), n_axis[None, :])

    safe_t = np.where(hits, hit_t, 0.0)
    hit_points = np.where(
        hits[:, None],
        origins + safe_t[:, None] * ray_dir[None, :] + float(surface_offset_m) * hit_n,
        centroid[None, :],
    )
    mask = hits.astype(np.float32).reshape(height, width)
    if elliptical_mask:
        ellipse = ((uu * uu + vv * vv) <= 1.0).astype(np.float32)
        mask = mask * ellipse

    if float(mask.sum()) == 0.0:
        raise ValueError("TacMap curved pad ray-projection produced zero valid surface pixels")

    return (
        hit_points.reshape(height, width, 3).astype(np.float32),
        hit_n.reshape(height, width, 3).astype(np.float32),
        mask.astype(np.float32),
    )


def load_calibrated_pad_grid(
    grid_file: str | Path,
    num_pads: int,
    height: int,
    width: int,
    surface_offset_m: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load explicit calibrated TacMap surface points & normals from an NPZ file."""
    path = Path(grid_file).resolve(strict=True)
    with np.load(path, allow_pickle=False) as data:
        if "points" not in data or "normals" not in data:
            raise ValueError(f"TacMap grid file {path} must contain 'points' and 'normals'")
        points = np.asarray(data["points"], dtype=np.float32)
        normals = np.asarray(data["normals"], dtype=np.float32)
        mask = (
            np.asarray(data["mask"], dtype=np.float32)
            if "mask" in data
            else np.ones(points.shape[:-1], dtype=np.float32)
        )
    if points.ndim == 3:
        points = np.broadcast_to(points[None], (num_pads, *points.shape)).copy()
        normals = np.broadcast_to(normals[None], (num_pads, *normals.shape)).copy()
        mask = np.broadcast_to(mask[None], (num_pads, *mask.shape)).copy()
    expected = (num_pads, height, width, 3)
    if points.shape != expected or normals.shape != expected or mask.shape != (num_pads, height, width):
        raise ValueError(
            f"TacMap grid file {path} shape mismatch: expected {expected}, got {points.shape}"
        )
    norms = np.linalg.norm(normals, axis=-1, keepdims=True)
    if not np.all(np.isfinite(points)) or not np.all(np.isfinite(normals)) or np.any(norms[mask > 0] <= 1.0e-6):
        raise ValueError(f"TacMap grid file {path} contains invalid points or normals")
    normals = np.where(norms > 1.0e-8, normals / np.maximum(norms, 1.0e-8), 0.0)
    points = points + float(surface_offset_m) * normals
    return points.astype(np.float32), normals.astype(np.float32), (mask > 0.5).astype(np.float32)


def load_sharpa_tacmap_npy_dir(
    npy_dir: str | Path,
    pad_labels: list[str],
    *,
    resolution_step: int = 10,
    correction_scale: float = 1.0e-3,
    surface_offset_m: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load official Sharpa Wave 240x240 TacMap point/normal NPY files.

    Maps thumb pads (label containing 'thumb') to ``tactileSensor_map_TH_*.npy``
    and four-finger pads to ``tactileSensor_map_4F_*_origin.npy`` (or
    ``tactileSensor_map_4F_*.npy``). Zero-normal pixels are masked invalid.
    """
    root = Path(npy_dir).resolve(strict=True)
    step = int(resolution_step)
    if step <= 0:
        raise ValueError("resolution_step must be a positive integer")
    scale = float(correction_scale)
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError("correction_scale must be finite and positive")

    th_pt = root / "tactileSensor_map_TH_point.npy"
    th_nm = root / "tactileSensor_map_TH_normal.npy"
    ff_pt = root / "tactileSensor_map_4F_point_origin.npy"
    ff_nm = root / "tactileSensor_map_4F_normal_origin.npy"
    if not ff_pt.exists():
        ff_pt = root / "tactileSensor_map_4F_point.npy"
        ff_nm = root / "tactileSensor_map_4F_normal.npy"

    def _load_pair(pt_path: Path, nm_path: Path):
        if not pt_path.exists() or not nm_path.exists():
            raise FileNotFoundError(f"Missing official Sharpa TacMap NPY pair: {pt_path}, {nm_path}")
        pts = np.asarray(np.load(pt_path)[::step, ::step, :], dtype=np.float32) * scale
        nrm = np.asarray(np.load(nm_path)[::step, ::step, :], dtype=np.float32)
        norms = np.linalg.norm(nrm, axis=-1, keepdims=True)
        valid = (norms[..., 0] > 1.0e-3) & np.all(np.isfinite(pts), axis=-1) & np.all(np.isfinite(nrm), axis=-1)
        nrm_unit = np.where(valid[..., None], nrm / np.maximum(norms, 1.0e-8), 0.0)
        pts_shifted = np.where(valid[..., None], pts + float(surface_offset_m) * nrm_unit, 0.0)
        return pts_shifted.astype(np.float32), nrm_unit.astype(np.float32), valid.astype(np.float32)

    th_grid = _load_pair(th_pt, th_nm)
    ff_grid = _load_pair(ff_pt, ff_nm)
    pts_list, nrm_list, msk_list = [], [], []
    for label in pad_labels:
        grid = th_grid if "thumb" in label.lower() else ff_grid
        pts_list.append(grid[0].copy())
        nrm_list.append(grid[1].copy())
        msk_list.append(grid[2].copy())
    return np.stack(pts_list, axis=0), np.stack(nrm_list, axis=0), np.stack(msk_list, axis=0)


def transform_pad_grid_to_body_frame(
    points_shape: np.ndarray,
    normals_shape: np.ndarray,
    shape_pos: np.ndarray,
    shape_quat_xyzw: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert shape-local curved grid points/normals into body-local coordinates."""
    rot = _quat_xyzw_to_rotmat(shape_quat_xyzw)
    pos = np.asarray(shape_pos, dtype=np.float64).reshape(3)
    pts = np.asarray(points_shape, dtype=np.float64) @ rot.T + pos
    nrm = np.asarray(normals_shape, dtype=np.float64) @ rot.T
    norms = np.linalg.norm(nrm, axis=-1, keepdims=True)
    nrm = np.where(norms > 1.0e-8, nrm / np.maximum(norms, 1.0e-8), 0.0)
    return pts.astype(np.float32), nrm.astype(np.float32)


def gaussian_kernel_1d(sigma: float) -> np.ndarray:
    """Return normalized 1D Gaussian kernel weights for elastomer membrane smoothing."""
    sigma = float(sigma)
    if not math.isfinite(sigma) or sigma < 0.0:
        raise ValueError("smoothing_sigma must be finite and nonnegative")
    if sigma == 0.0:
        return np.array([1.0], dtype=np.float32)
    radius = max(1, int(math.ceil(3.0 * sigma)))
    coords = np.arange(-radius, radius + 1, dtype=np.float64)
    weights = np.exp(-0.5 * (coords / sigma) ** 2)
    weights /= weights.sum()
    return weights.astype(np.float32)


def _primitive_penetration_numpy(
    geo_code: int, scale: np.ndarray, p_loc: np.ndarray, d_loc: np.ndarray
) -> float:
    """Exact inward-ray exit depth for a point inside an analytic primitive."""
    px, py, pz = float(p_loc[0]), float(p_loc[1]), float(p_loc[2])
    dx, dy, dz = float(d_loc[0]), float(d_loc[1]), float(d_loc[2])

    if geo_code == _GEO_SPHERE:
        r = float(scale[0])
        c = px * px + py * py + pz * pz - r * r
        if c >= 0.0:
            return 0.0
        b = px * dx + py * dy + pz * dz
        return max(0.0, -b + math.sqrt(max(0.0, b * b - c)))

    if geo_code == _GEO_ELLIPSOID:
        rx, ry, rz = float(scale[0]), float(scale[1]), float(scale[2])
        if rx <= 0.0 or ry <= 0.0 or rz <= 0.0:
            return 0.0
        psx, psy, psz = px / rx, py / ry, pz / rz
        c = psx * psx + psy * psy + psz * psz - 1.0
        if c >= 0.0:
            return 0.0
        dsx, dsy, dsz = dx / rx, dy / ry, dz / rz
        a = dsx * dsx + dsy * dsy + dsz * dsz
        if a <= 1.0e-12:
            return 0.0
        b = psx * dsx + psy * dsy + psz * dsz
        return max(0.0, (-b + math.sqrt(max(0.0, b * b - a * c))) / a)

    if geo_code == _GEO_BOX:
        hx, hy, hz = float(scale[0]), float(scale[1]), float(scale[2])
        if abs(px) >= hx or abs(py) >= hy or abs(pz) >= hz:
            return 0.0
        t_exit = math.inf
        for p_k, d_k, h_k in ((px, dx, hx), (py, dy, hy), (pz, dz, hz)):
            if d_k > 1.0e-8:
                t_exit = min(t_exit, (h_k - p_k) / d_k)
            elif d_k < -1.0e-8:
                t_exit = min(t_exit, (-h_k - p_k) / d_k)
        return 0.0 if not math.isfinite(t_exit) else max(0.0, t_exit)

    if geo_code == _GEO_CYLINDER:
        r, hh = float(scale[0]), float(scale[1])
        c_rad = px * px + py * py - r * r
        if c_rad >= 0.0 or abs(pz) >= hh:
            return 0.0
        t_exit = math.inf
        a_rad = dx * dx + dy * dy
        if a_rad > 1.0e-12:
            b_rad = px * dx + py * dy
            t_exit = min(t_exit, (-b_rad + math.sqrt(max(0.0, b_rad * b_rad - a_rad * c_rad))) / a_rad)
        if dz > 1.0e-8:
            t_exit = min(t_exit, (hh - pz) / dz)
        elif dz < -1.0e-8:
            t_exit = min(t_exit, (-hh - pz) / dz)
        return 0.0 if not math.isfinite(t_exit) else max(0.0, t_exit)

    if geo_code == _GEO_CAPSULE:
        r, hh = float(scale[0]), float(scale[1])
        cz = max(-hh, min(hh, pz))
        if px * px + py * py + (pz - cz) ** 2 >= r * r:
            return 0.0
        best = 0.0
        # Exit through cylinder barrel [-hh, +hh]
        a_rad = dx * dx + dy * dy
        c_rad = px * px + py * py - r * r
        if a_rad > 1.0e-12:
            b_rad = px * dx + py * dy
            disc = b_rad * b_rad - a_rad * c_rad
            if disc >= 0.0:
                t_cyl = (-b_rad + math.sqrt(disc)) / a_rad
                if t_cyl > 0.0 and abs(pz + t_cyl * dz) <= hh + 1.0e-7:
                    best = max(best, t_cyl)
        # Exit through end cap spheres centered at (0, 0, +hh) and (0, 0, -hh)
        for cap_z in (hh, -hh):
            ocz = pz - cap_z
            b_s = px * dx + py * dy + ocz * dz
            c_s = px * px + py * py + ocz * ocz - r * r
            disc = b_s * b_s - c_s
            if disc >= 0.0:
                t_s = -b_s + math.sqrt(disc)
                if t_s > 0.0:
                    best = max(best, t_s)
        return best

    return 0.0


def compute_penetration_depth_numpy(
    pad_points_world: np.ndarray,
    pad_normals_world: np.ndarray,
    pad_mask: np.ndarray,
    counterparts: list[dict[str, Any]],
    max_depth_m: float,
) -> np.ndarray:
    """Reference CPU implementation of TacMap normal-projection penetration depth.

    Args:
      pad_points_world: [S, H, W, 3] world-frame pad surface points.
      pad_normals_world: [S, H, W, 3] world-frame outward unit pad normals.
      pad_mask: [S, H, W] validity mask in {0, 1}.
      counterparts: list of dicts with keys:
        - geo_type: one of SPHERE/BOX/CAPSULE/CYLINDER/ELLIPSOID/MESH/CONVEX_MESH
        - pos: [3] world position of shape origin
        - quat_xyzw: [4] world orientation (xyzw)
        - scale: [3] shape scale
        - vertices / indices: required for MESH / CONVEX_MESH (unscaled local)
      max_depth_m: saturation depth in metres.

    Returns:
      float32 [S, 1, H, W] penetration depth map in metres.
    """
    s_count, height, width, _ = pad_points_world.shape
    out = np.zeros((s_count, 1, height, width), dtype=np.float32)

    prepared = []
    for item in counterparts:
        code = _GEO_NAME_TO_CODE[str(item["geo_type"]).upper()]
        rot = _quat_xyzw_to_rotmat(item["quat_xyzw"])
        pos = np.asarray(item["pos"], dtype=np.float64).reshape(3)
        scale = np.asarray(item["scale"], dtype=np.float64).reshape(3)
        entry = {"code": code, "rot": rot, "pos": pos, "scale": scale}
        if code == _GEO_MESH:
            verts = np.asarray(item["vertices"], dtype=np.float64).reshape(-1, 3)
            tris = _ensure_outward_winding(verts, item["indices"]).reshape(-1, 3)
            v0 = verts[tris[:, 0]]
            v1 = verts[tris[:, 1]]
            v2 = verts[tris[:, 2]]
            e1 = v1 - v0
            e2 = v2 - v0
            fn = np.cross(e1, e2)
            fn_norm = np.linalg.norm(fn, axis=1, keepdims=True)
            fn = np.where(fn_norm > 1.0e-12, fn / np.maximum(fn_norm, 1.0e-12), 0.0)
            entry.update({"v0": v0, "e1": e1, "e2": e2, "fn": fn})
        prepared.append(entry)

    for s in range(s_count):
        for i in range(height):
            for j in range(width):
                if pad_mask[s, i, j] <= 0.5:
                    continue
                p_w = np.asarray(pad_points_world[s, i, j], dtype=np.float64)
                n_w = np.asarray(pad_normals_world[s, i, j], dtype=np.float64)
                best = 0.0
                for obj in prepared:
                    p_loc = obj["rot"].T @ (p_w - obj["pos"])
                    d_loc = -(obj["rot"].T @ n_w)
                    if obj["code"] != _GEO_MESH:
                        d_val = _primitive_penetration_numpy(obj["code"], obj["scale"], p_loc, d_loc)
                    else:
                        sc = obj["scale"]
                        if np.any(sc <= 1.0e-8):
                            d_val = 0.0
                        else:
                            pm = p_loc / sc
                            dm_un = d_loc / sc
                            dm_len = float(np.linalg.norm(dm_un))
                            if dm_len <= 1.0e-12:
                                d_val = 0.0
                            else:
                                inv_len = 1.0 / dm_len
                                dm = dm_un * inv_len
                                hits, hit_t, hit_n = _ray_mesh_first_hit_numpy(
                                    pm[None, :], dm, obj["v0"], obj["e1"], obj["e2"], obj["fn"]
                                )
                                # Ray started inside closed outward-wound mesh iff first hit exits via backface.
                                if hits[0] and float(np.dot(dm, hit_n[0])) > 0.0:
                                    d_val = float(hit_t[0]) * inv_len
                                else:
                                    d_val = 0.0
                    if d_val > best:
                        best = d_val
                out[s, 0, i, j] = min(best, float(max_depth_m))
    return out


def _shape_bound_radius(geo_code: int, scale: np.ndarray, vertices: np.ndarray | None) -> float:
    s = np.asarray(scale, dtype=np.float64)
    if geo_code == _GEO_SPHERE:
        return float(s[0])
    if geo_code == _GEO_ELLIPSOID:
        return float(max(s[0], s[1], s[2]))
    if geo_code == _GEO_BOX:
        return float(math.sqrt(s[0] ** 2 + s[1] ** 2 + s[2] ** 2))
    if geo_code == _GEO_CYLINDER:
        return float(math.sqrt(s[0] ** 2 + s[1] ** 2))
    if geo_code == _GEO_CAPSULE:
        return float(s[0] + s[1])
    if geo_code == _GEO_MESH and vertices is not None and len(vertices) > 0:
        scaled = np.asarray(vertices, dtype=np.float64).reshape(-1, 3) * s[None, :]
        return float(np.linalg.norm(scaled, axis=1).max())
    return 1.0


def _match_shapes_per_world(
    shape_labels: list[str],
    shape_world: np.ndarray,
    num_envs: int,
    patterns: list[str],
    *,
    expect_one_per_pattern: bool,
) -> tuple[np.ndarray, list[str]]:
    """Group matches by Newton world ID, preserving configured pad order."""
    if num_envs < 1 or len(shape_world) != len(shape_labels):
        raise ValueError("invalid TacMap world or shape count")
    rows = [[] for _ in range(num_envs)]
    for pattern in patterns:
        matches = [[] for _ in rows]
        for idx, (name, world) in enumerate(zip(shape_labels, shape_world)):
            if not fnmatch.fnmatchcase(name, pattern):
                continue
            if world == -1:
                if expect_one_per_pattern and num_envs > 1:
                    raise ValueError(f"shared/global sensing pad matched {pattern!r}")
                for row in matches:
                    row.append(idx)
            elif 0 <= world < num_envs:
                matches[int(world)].append(idx)
            else:
                raise ValueError(f"shape {name!r} has invalid world {world}")
        for row, matched in zip(rows, matches):
            if expect_one_per_pattern and (len(matched) != 1 or matched[0] in row):
                raise ValueError(f"expected one distinct pad per world for {pattern!r}")
            row.extend(idx for idx in matched if idx not in row)
    if not rows[0] or any(len(row) != len(rows[0]) for row in rows):
        raise ValueError(f"TacMap requires matched shapes in every world for {patterns!r}")
    return np.asarray(rows, dtype=np.int32), [shape_labels[i] for i in rows[0]]


_WARP_KERNEL_CACHE: Any = None


def _get_warp_kernel():
    return _get_warp_kernels()[0]


def _get_warp_kernels():
    """Lazily compile the batched Warp TacMap penetration kernel."""
    global _WARP_KERNEL_CACHE
    if _WARP_KERNEL_CACHE is not None:
        return _WARP_KERNEL_CACHE

    import warp as wp

    @wp.func
    def _primitive_depth_wp(
        geo_code: int, scale: wp.vec3, p_loc: wp.vec3, d_loc: wp.vec3
    ) -> float:
        px = p_loc[0]
        py = p_loc[1]
        pz = p_loc[2]
        dx = d_loc[0]
        dy = d_loc[1]
        dz = d_loc[2]

        if geo_code == 0:  # SPHERE
            r = scale[0]
            c = px * px + py * py + pz * pz - r * r
            if c >= 0.0:
                return 0.0
            b = px * dx + py * dy + pz * dz
            return wp.max(0.0, -b + wp.sqrt(wp.max(0.0, b * b - c)))

        if geo_code == 1:  # BOX
            hx = scale[0]
            hy = scale[1]
            hz = scale[2]
            if wp.abs(px) >= hx or wp.abs(py) >= hy or wp.abs(pz) >= hz:
                return 0.0
            t_exit = float(1.0e9)
            if dx > 1.0e-8:
                t_exit = wp.min(t_exit, (hx - px) / dx)
            elif dx < -1.0e-8:
                t_exit = wp.min(t_exit, (-hx - px) / dx)
            if dy > 1.0e-8:
                t_exit = wp.min(t_exit, (hy - py) / dy)
            elif dy < -1.0e-8:
                t_exit = wp.min(t_exit, (-hy - py) / dy)
            if dz > 1.0e-8:
                t_exit = wp.min(t_exit, (hz - pz) / dz)
            elif dz < -1.0e-8:
                t_exit = wp.min(t_exit, (-hz - pz) / dz)
            if t_exit >= 1.0e8:
                return 0.0
            return wp.max(0.0, t_exit)

        if geo_code == 2:  # CAPSULE (Z axis)
            r = scale[0]
            hh = scale[1]
            cz = wp.clamp(pz, -hh, hh)
            if px * px + py * py + (pz - cz) * (pz - cz) >= r * r:
                return 0.0
            best = float(0.0)
            a_rad = dx * dx + dy * dy
            c_rad = px * px + py * py - r * r
            if a_rad > 1.0e-12:
                b_rad = px * dx + py * dy
                disc = b_rad * b_rad - a_rad * c_rad
                if disc >= 0.0:
                    t_cyl = (-b_rad + wp.sqrt(disc)) / a_rad
                    if t_cyl > 0.0 and wp.abs(pz + t_cyl * dz) <= hh + 1.0e-7:
                        best = wp.max(best, t_cyl)
            # Top sphere cap (+hh)
            ocz_p = pz - hh
            b_p = px * dx + py * dy + ocz_p * dz
            c_p = px * px + py * py + ocz_p * ocz_p - r * r
            disc_p = b_p * b_p - c_p
            if disc_p >= 0.0:
                t_p = -b_p + wp.sqrt(disc_p)
                if t_p > 0.0:
                    best = wp.max(best, t_p)
            # Bottom sphere cap (-hh)
            ocz_m = pz + hh
            b_m = px * dx + py * dy + ocz_m * dz
            c_m = px * px + py * py + ocz_m * ocz_m - r * r
            disc_m = b_m * b_m - c_m
            if disc_m >= 0.0:
                t_m = -b_m + wp.sqrt(disc_m)
                if t_m > 0.0:
                    best = wp.max(best, t_m)
            return best

        if geo_code == 3:  # CYLINDER (Z axis)
            r = scale[0]
            hh = scale[1]
            c_rad = px * px + py * py - r * r
            if c_rad >= 0.0 or wp.abs(pz) >= hh:
                return 0.0
            t_exit = float(1.0e9)
            a_rad = dx * dx + dy * dy
            if a_rad > 1.0e-12:
                b_rad = px * dx + py * dy
                t_exit = wp.min(
                    t_exit,
                    (-b_rad + wp.sqrt(wp.max(0.0, b_rad * b_rad - a_rad * c_rad))) / a_rad,
                )
            if dz > 1.0e-8:
                t_exit = wp.min(t_exit, (hh - pz) / dz)
            elif dz < -1.0e-8:
                t_exit = wp.min(t_exit, (-hh - pz) / dz)
            if t_exit >= 1.0e8:
                return 0.0
            return wp.max(0.0, t_exit)

        if geo_code == 4:  # ELLIPSOID
            rx = scale[0]
            ry = scale[1]
            rz = scale[2]
            if rx <= 0.0 or ry <= 0.0 or rz <= 0.0:
                return 0.0
            psx = px / rx
            psy = py / ry
            psz = pz / rz
            c = psx * psx + psy * psy + psz * psz - 1.0
            if c >= 0.0:
                return 0.0
            dsx = dx / rx
            dsy = dy / ry
            dsz = dz / rz
            a = dsx * dsx + dsy * dsy + dsz * dsz
            if a <= 1.0e-12:
                return 0.0
            b = psx * dsx + psy * dsy + psz * dsz
            return wp.max(0.0, (-b + wp.sqrt(wp.max(0.0, b * b - a * c))) / a)

        return 0.0

    @wp.func
    def _depth_for_shape(
        w: int, c: int, p_w: wp.vec3, n_w: wp.vec3,
        body_q: wp.array(dtype=wp.transform), shape_body: wp.array(dtype=int),
        shape_transform: wp.array(dtype=wp.transform), shape_scale: wp.array(dtype=wp.vec3),
        counterpart_shapes: wp.array2d(dtype=int), counterpart_geo_codes: wp.array2d(dtype=int),
        counterpart_mesh_ids: wp.array2d(dtype=wp.uint64), counterpart_bound_radii: wp.array2d(dtype=float),
    ):
        c_shape = counterpart_shapes[w, c]
        c_body = shape_body[c_shape]
        xform_c = shape_transform[c_shape]
        if c_body >= 0:
            xform_c = wp.transform_multiply(body_q[c_body], xform_c)

        c_pos = wp.transform_get_translation(xform_c)
        diff = p_w - c_pos
        bound_r = counterpart_bound_radii[w, c]
        if wp.dot(diff, diff) > bound_r * bound_r:
            return 0.0

        xform_inv = wp.transform_inverse(xform_c)
        p_loc = wp.transform_point(xform_inv, p_w)
        d_loc = -wp.transform_vector(xform_inv, n_w)
        geo_code = counterpart_geo_codes[w, c]
        scale = shape_scale[c_shape]

        d_val = float(0.0)
        if geo_code != 5:  # analytic primitive
            d_val = _primitive_depth_wp(geo_code, scale, p_loc, d_loc)
        else:
            mesh_id = counterpart_mesh_ids[w, c]
            if mesh_id != wp.uint64(0) and scale[0] > 1.0e-8 and scale[1] > 1.0e-8 and scale[2] > 1.0e-8:
                pm = wp.vec3(p_loc[0] / scale[0], p_loc[1] / scale[1], p_loc[2] / scale[2])
                dm_un = wp.vec3(d_loc[0] / scale[0], d_loc[1] / scale[1], d_loc[2] / scale[2])
                dm_len = wp.length(dm_un)
                if dm_len > 1.0e-12:
                    inv_len = 1.0 / dm_len
                    dm = dm_un * inv_len
                    max_t = 2.0 * bound_r * dm_len + 1.0
                    q = wp.mesh_query_ray(mesh_id, pm, dm, max_t)
                    if q.result and wp.dot(dm, q.normal) > 0.0:
                        d_val = q.t * inv_len
        return d_val

    @wp.kernel
    def tacmap_penetration_kernel(
        body_q: wp.array(dtype=wp.transform),
        shape_body: wp.array(dtype=int),
        shape_transform: wp.array(dtype=wp.transform),
        shape_scale: wp.array(dtype=wp.vec3),
        pad_bodies: wp.array2d(dtype=int),
        pad_points_local: wp.array3d(dtype=wp.vec3),
        pad_normals_local: wp.array3d(dtype=wp.vec3),
        pad_mask: wp.array3d(dtype=float),
        counterpart_shapes: wp.array2d(dtype=int),
        counterpart_geo_codes: wp.array2d(dtype=int),
        counterpart_mesh_ids: wp.array2d(dtype=wp.uint64),
        counterpart_bound_radii: wp.array2d(dtype=float),
        num_counterparts: int,
        max_depth_m: float,
        out_depth: wp.array4d(dtype=float),
    ):
        w, s, i, j = wp.tid()
        if pad_mask[s, i, j] <= 0.5:
            out_depth[w, s, i, j] = 0.0
            return

        pad_body_idx = pad_bodies[w, s]
        xform_pad = body_q[pad_body_idx]
        p_w = wp.transform_point(xform_pad, pad_points_local[s, i, j])
        n_w = wp.transform_vector(xform_pad, pad_normals_local[s, i, j])

        best = float(0.0)
        for c in range(num_counterparts):
            d_val = _depth_for_shape(
                w, c, p_w, n_w, body_q, shape_body, shape_transform, shape_scale,
                counterpart_shapes, counterpart_geo_codes, counterpart_mesh_ids, counterpart_bound_radii,
            )
            if d_val > best:
                best = d_val

        out_depth[w, s, i, j] = wp.min(best, max_depth_m)

    @wp.kernel
    def _select_contact(
        body_q: wp.array(dtype=wp.transform),
        shape_body: wp.array(dtype=int),
        shape_transform: wp.array(dtype=wp.transform),
        shape_scale: wp.array(dtype=wp.vec3),
        pad_bodies: wp.array2d(dtype=int),
        pad_points_local: wp.array3d(dtype=wp.vec3),
        pad_normals_local: wp.array3d(dtype=wp.vec3),
        pad_mask: wp.array3d(dtype=float),
        counterpart_shapes: wp.array2d(dtype=int),
        counterpart_geo_codes: wp.array2d(dtype=int),
        counterpart_mesh_ids: wp.array2d(dtype=wp.uint64),
        counterpart_bound_radii: wp.array2d(dtype=float),
        num_counterparts: int,
        max_depth_m: float,
        winner: wp.array4d(dtype=int),
    ):
        w, s, i, j = wp.tid()
        # -1 denotes empty/masked, -2 denotes the constant, saturated branch.
        if pad_mask[s, i, j] <= 0.5:
            winner[w, s, i, j] = -1
            return
        pad_body_idx = pad_bodies[w, s]
        xform_pad = body_q[pad_body_idx]
        p_w = wp.transform_point(xform_pad, pad_points_local[s, i, j])
        n_w = wp.transform_vector(xform_pad, pad_normals_local[s, i, j])
        best = float(0.0)
        selected = int(-1)
        for c in range(num_counterparts):
            depth = _depth_for_shape(
                w, c, p_w, n_w, body_q, shape_body, shape_transform, shape_scale,
                counterpart_shapes, counterpart_geo_codes, counterpart_mesh_ids, counterpart_bound_radii,
            )
            if depth > best:
                best = depth
                selected = c
        if best >= max_depth_m:
            selected = -2
        winner[w, s, i, j] = selected

    @wp.kernel
    def _evaluate_contact(
        body_q: wp.array(dtype=wp.transform),
        shape_body: wp.array(dtype=int),
        shape_transform: wp.array(dtype=wp.transform),
        shape_scale: wp.array(dtype=wp.vec3),
        pad_bodies: wp.array2d(dtype=int),
        pad_points_local: wp.array3d(dtype=wp.vec3),
        pad_normals_local: wp.array3d(dtype=wp.vec3),
        pad_mask: wp.array3d(dtype=float),
        counterpart_shapes: wp.array2d(dtype=int),
        counterpart_geo_codes: wp.array2d(dtype=int),
        counterpart_mesh_ids: wp.array2d(dtype=wp.uint64),
        counterpart_bound_radii: wp.array2d(dtype=float),
        num_counterparts: int,
        max_depth_m: float,
        winner: wp.array4d(dtype=int),
        out_depth: wp.array4d(dtype=float),
    ):
        w, s, i, j = wp.tid()
        c = winner[w, s, i, j]
        if c == -2:
            out_depth[w, s, i, j] = max_depth_m
            return
        if c < 0:
            out_depth[w, s, i, j] = 0.0
            return
        pad_body_idx = pad_bodies[w, s]
        xform_pad = body_q[pad_body_idx]
        p_w = wp.transform_point(xform_pad, pad_points_local[s, i, j])
        n_w = wp.transform_vector(xform_pad, pad_normals_local[s, i, j])
        out_depth[w, s, i, j] = _depth_for_shape(
            w, c, p_w, n_w, body_q, shape_body, shape_transform, shape_scale,
            counterpart_shapes, counterpart_geo_codes, counterpart_mesh_ids, counterpart_bound_radii,
        )

    _WARP_KERNEL_CACHE = (tacmap_penetration_kernel, _select_contact, _evaluate_contact)
    return _WARP_KERNEL_CACHE


class NewtonTacMapSensor:
    """GPU-resident TacMap penetration depth sensor over a Newton Model/State."""

    def __init__(self, sim_model, raw_state, num_envs: int, device, config: dict[str, Any]):
        import newton
        import torch
        import torch.nn.functional as F
        import warp as wp

        self._sim_model = sim_model
        self._raw_state = raw_state
        self._num_envs = int(num_envs)
        self._device = device
        self._F = F

        self._height = int(config.get("height", 24))
        self._width = int(config.get("width", 24))
        self._max_depth_m = float(config.get("max_depth_m", 0.005))
        self._surface_offset_m = float(config.get("surface_offset_m", 0.001))
        self._smoothing_sigma = float(config.get("smoothing_sigma", 0.0))
        self._decimation = int(config.get("decimation", 1))
        self._uv_coverage = float(config.get("uv_coverage", 0.92))
        self._elliptical_mask = bool(config.get("elliptical_mask", False))
        if self._height <= 0 or self._width <= 0:
            raise ValueError("TacMap height and width must be positive")
        if not math.isfinite(self._max_depth_m) or self._max_depth_m <= 0.0:
            raise ValueError("TacMap max_depth_m must be finite and positive")
        if self._decimation <= 0:
            raise ValueError("TacMap decimation must be positive")

        sensing_patterns = config.get("sensing_shapes")
        if isinstance(sensing_patterns, str):
            sensing_patterns = [sensing_patterns]
        if not sensing_patterns:
            raise ValueError("TacMap requires non-empty sensing_shapes")
        counterpart_patterns = config.get("counterpart_shapes")
        if isinstance(counterpart_patterns, str):
            counterpart_patterns = [counterpart_patterns]
        if not counterpart_patterns:
            raise ValueError("TacMap requires non-empty counterpart_shapes")

        shape_labels = list(sim_model.shape_label)
        shape_world = sim_model.shape_world.numpy()
        shape_body_np = sim_model.shape_body.numpy()
        shape_type_np = sim_model.shape_type.numpy()
        shape_scale_np = sim_model.shape_scale.numpy()
        shape_xform_np = sim_model.shape_transform.numpy()

        pad_shapes, pad_labels = _match_shapes_per_world(
            shape_labels, shape_world, self._num_envs, list(sensing_patterns), expect_one_per_pattern=True
        )
        counterpart_shapes, counterpart_labels = _match_shapes_per_world(
            shape_labels, shape_world, self._num_envs, list(counterpart_patterns), expect_one_per_pattern=False
        )
        self._num_pads = pad_shapes.shape[1]
        self._num_counterparts = counterpart_shapes.shape[1]
        pad_bodies = shape_body_np[pad_shapes].astype(np.int32)
        if np.any(pad_bodies < 0):
            raise ValueError("TacMap sensing shapes must belong to moving/articulated bodies")

        # Build curved pad grids in body-local coordinates.
        grid_file = config.get("grid_file")
        sharpa_npy_dir = config.get("sharpa_npy_dir")
        normal_axes = config.get("normal_axes")
        u_axes = config.get("u_axes")
        if sharpa_npy_dir is not None:
            pts_shape, nrm_shape, pad_mask_np = load_sharpa_tacmap_npy_dir(
                sharpa_npy_dir,
                pad_labels,
                resolution_step=int(config.get("resolution_step", max(1, 240 // self._height))),
                correction_scale=float(config.get("correction_scale", 1.0e-3)),
                surface_offset_m=self._surface_offset_m,
            )
            if pts_shape.shape[1:3] != (self._height, self._width):
                raise ValueError(
                    f"sharpa_npy_dir downsampled grid shape {pts_shape.shape[1:3]} does not match "
                    f"configured (height, width)=({self._height}, {self._width})"
                )
        elif grid_file is not None:
            pts_shape, nrm_shape, pad_mask_np = load_calibrated_pad_grid(
                grid_file, self._num_pads, self._height, self._width, self._surface_offset_m
            )
        else:
            pts_list, nrm_list, msk_list = [], [], []
            for s in range(self._num_pads):
                sh_idx = int(pad_shapes[0, s])
                geo_name = newton.GeoType(int(shape_type_np[sh_idx])).name
                if geo_name in {"MESH", "CONVEX_MESH"}:
                    src = sim_model.shape_source[sh_idx]
                    if src is None:
                        raise ValueError(f"TacMap sensing mesh {pad_labels[s]} has no source geometry")
                    verts = np.asarray(src.vertices, dtype=np.float32) * shape_scale_np[sh_idx][None, :]
                    inds = np.asarray(src.indices, dtype=np.int32)
                else:
                    verts, inds = build_primitive_surface_mesh(geo_name, shape_scale_np[sh_idx])
                n_axis = None
                if normal_axes is not None:
                    n_axis = normal_axes[s] if isinstance(normal_axes[0], (list, tuple, np.ndarray)) else normal_axes
                u_axis = None
                if u_axes is not None:
                    u_axis = u_axes[s] if isinstance(u_axes[0], (list, tuple, np.ndarray)) else u_axes
                pts_s, nrm_s, msk_s = build_curved_pad_grid_from_mesh(
                    verts,
                    inds,
                    self._height,
                    self._width,
                    surface_offset_m=self._surface_offset_m,
                    normal_axis=n_axis,
                    u_axis=u_axis,
                    uv_coverage=self._uv_coverage,
                    elliptical_mask=self._elliptical_mask,
                    body_offset_hint=shape_xform_np[sh_idx, :3],
                )
                pts_list.append(pts_s)
                nrm_list.append(nrm_s)
                msk_list.append(msk_s)
            pts_shape = np.stack(pts_list, axis=0)
            nrm_shape = np.stack(nrm_list, axis=0)
            pad_mask_np = np.stack(msk_list, axis=0)

        pts_body = np.zeros_like(pts_shape)
        nrm_body = np.zeros_like(nrm_shape)
        for s in range(self._num_pads):
            sh_idx = int(pad_shapes[0, s])
            pts_body[s], nrm_body[s] = transform_pad_grid_to_body_frame(
                pts_shape[s], nrm_shape[s], shape_xform_np[sh_idx, :3], shape_xform_np[sh_idx, 3:7]
            )

        # Build deduplicated Warp BVH meshes and metadata for counterpart shapes.
        self._wp_meshes: list[Any] = []
        source_to_mesh_id: dict[int, int] = {}
        geo_codes = np.zeros((self._num_envs, self._num_counterparts), dtype=np.int32)
        mesh_ids = np.zeros((self._num_envs, self._num_counterparts), dtype=np.uint64)
        bound_radii = np.zeros((self._num_envs, self._num_counterparts), dtype=np.float32)

        for w in range(self._num_envs):
            for c in range(self._num_counterparts):
                sh_idx = int(counterpart_shapes[w, c])
                geo_name = newton.GeoType(int(shape_type_np[sh_idx])).name
                if geo_name not in _GEO_NAME_TO_CODE:
                    raise ValueError(f"Unsupported TacMap counterpart geometry: {geo_name}")
                code = _GEO_NAME_TO_CODE[geo_name]
                geo_codes[w, c] = code
                verts_for_bound = None
                if code == _GEO_MESH:
                    src = sim_model.shape_source[sh_idx]
                    if src is None:
                        raise ValueError(f"TacMap counterpart mesh {shape_labels[sh_idx]} has no source")
                    verts_for_bound = np.asarray(src.vertices, dtype=np.float32)
                    key = id(src)
                    if key not in source_to_mesh_id:
                        inds = _ensure_outward_winding(verts_for_bound, src.indices)
                        wp_mesh = wp.Mesh(
                            points=wp.array(verts_for_bound.astype(np.float32), dtype=wp.vec3, device=device),
                            indices=wp.array(inds.astype(np.int32), dtype=wp.int32, device=device),
                        )
                        self._wp_meshes.append(wp_mesh)
                        source_to_mesh_id[key] = int(wp_mesh.id)
                    mesh_ids[w, c] = source_to_mesh_id[key]
                bound_radii[w, c] = (
                    _shape_bound_radius(code, shape_scale_np[sh_idx], verts_for_bound)
                    + self._max_depth_m
                    + 1.0e-4
                )

        self._pad_bodies = wp.array(pad_bodies, dtype=wp.int32, device=device)
        self._pad_points_local = wp.array(pts_body, dtype=wp.vec3, device=device)
        self._pad_normals_local = wp.array(nrm_body, dtype=wp.vec3, device=device)
        self._pad_mask = wp.array(pad_mask_np, dtype=wp.float32, device=device)
        self._counterpart_shapes = wp.array(counterpart_shapes, dtype=wp.int32, device=device)
        self._counterpart_geo_codes = wp.array(geo_codes, dtype=wp.int32, device=device)
        self._counterpart_mesh_ids = wp.array(mesh_ids, dtype=wp.uint64, device=device)
        self._counterpart_bound_radii = wp.array(bound_radii, dtype=wp.float32, device=device)

        self._out_wp = wp.zeros(
            (self._num_envs, self._num_pads, self._height, self._width),
            dtype=wp.float32,
            device=device,
        )
        self._out_raw_torch = wp.to_torch(self._out_wp).unsqueeze(2)  # [N, S, 1, H, W]
        self._torch_device = self._out_raw_torch.device
        self._pad_mask_torch = torch.as_tensor(
            pad_mask_np, dtype=torch.float32, device=self._torch_device
        )[None, :, None, :, :]

        self._smooth_kernel_h = None
        self._smooth_kernel_w = None
        self._out_smooth_torch = None
        if self._smoothing_sigma > 0.0:
            k1d = torch.as_tensor(
                gaussian_kernel_1d(self._smoothing_sigma),
                dtype=torch.float32,
                device=self._torch_device,
            )
            self._smooth_kernel_h = k1d.view(1, 1, -1, 1)
            self._smooth_kernel_w = k1d.view(1, 1, 1, -1)
            self._out_smooth_torch = torch.zeros_like(self._out_raw_torch)

        self._kernel = _get_warp_kernel()
        self._last_sample_step = None
        self._dirty = True
        self._metadata = {
            "pad_labels": tuple(pad_labels),
            "pad_body_ids": tuple(int(v) for v in pad_bodies[0]),
            "counterpart_labels": tuple(counterpart_labels),
            "height": self._height,
            "width": self._width,
            "num_pads": self._num_pads,
            "max_depth_m": self._max_depth_m,
            "surface_offset_m": self._surface_offset_m,
            "smoothing_sigma": self._smoothing_sigma,
            "decimation": self._decimation,
            "valid_pixel_counts": tuple(int(m.sum()) for m in pad_mask_np),
        }

    @property
    def metadata(self) -> dict[str, Any]:
        return dict(self._metadata)

    def evaluate_depth(self, body_q, *, pad_points_local=None, pad_normals_local=None):
        """Return fresh raw depth [world, pad, row, col] in metres for wp.Tape.

        Use Newton xyzw poses and body-local metre grids with unit normals.
        Calibration may supply differentiable poses or pad grids. The caller
        owns these inputs and must keep their values fixed until backward.
        The first maximum wins ties. Hard contact switches are one-sided;
        outside and saturated pixels have zero derivative. The geometry and
        BVHs are static. Filtering, decimation and acquisition noise belong
        to the downstream readout, outside this raw geometry operation.
        """
        import warp as wp

        points = self._pad_points_local if pad_points_local is None else pad_points_local
        normals = self._pad_normals_local if pad_normals_local is None else pad_normals_local
        for value, expected in ((body_q, self._raw_state.body_q),
                                (points, self._pad_points_local),
                                (normals, self._pad_normals_local)):
            if (value.shape, value.dtype, value.device) != (expected.shape, expected.dtype, expected.device):
                raise ValueError("TacMap pose/grid shape, dtype and device must match the bound sensor")
        shape = (self._num_envs, self._num_pads, self._height, self._width)
        winner = wp.empty(shape, dtype=int, device=self._device)
        out = wp.empty(shape, dtype=float, device=self._device, requires_grad=True)
        args = [body_q, self._sim_model.shape_body, self._sim_model.shape_transform,
                self._sim_model.shape_scale, self._pad_bodies, points, normals, self._pad_mask,
                self._counterpart_shapes, self._counterpart_geo_codes, self._counterpart_mesh_ids,
                self._counterpart_bound_radii, self._num_counterparts, self._max_depth_m]
        _, select, evaluate = _get_warp_kernels()
        wp.launch(select, shape, inputs=args, outputs=[winner], device=self._device, record_tape=False)
        wp.launch(evaluate, shape, inputs=[*args, winner], outputs=[out], device=self._device)
        return out

    def evaluate_image(self, body_q, *, smoothing_sigma_px=None, blur_radius_px=0):
        """Differentiable float32 [world, pad, 1, row, col] image for PyTorch.

        body_q contains body-to-world metres and unit xyzw quaternions [B, 7]
        in Newton's flattened body order. Optional scalar Gaussian sigma is
        in pixels; a fixed positive radius keeps the convolution support
        constant during calibration. No decimation, quantization or noise.
        """
        import contextlib
        import torch
        import torch.nn.functional as F
        import warp as wp

        if (body_q.dtype != torch.float32 or body_q.device != self._torch_device
                or tuple(body_q.shape) != (self._raw_state.body_q.shape[0], 7)):
            raise ValueError("expected float32 Newton body poses [body,7] on sensor device")

        def stream():
            if body_q.is_cuda:
                return wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(body_q.device)))
            return contextlib.nullcontext()

        class DepthFunction(torch.autograd.Function):
            @staticmethod
            def forward(ctx, poses):
                with stream():
                    # Warp owns its adjoints. Do not alias the caller's .grad.
                    q = wp.from_torch(poses.detach().contiguous(), dtype=wp.transform,
                                      requires_grad=ctx.needs_input_grad[0])
                    if ctx.needs_input_grad[0]:
                        with wp.Tape() as tape:
                            depth = self.evaluate_depth(q)
                        ctx.tape, ctx.q, ctx.depth = tape, q, depth
                        ctx.save_for_backward(poses)
                    else:
                        depth = self.evaluate_depth(q)
                    return wp.to_torch(depth).detach()

            @staticmethod
            @torch.autograd.function.once_differentiable
            def backward(ctx, seed):
                # Access saved_tensors to catch in-place changes to the poses.
                _ = ctx.saved_tensors
                with stream():
                    ctx.tape.zero()
                    ctx.tape.backward(grads={ctx.depth: wp.from_torch(seed.contiguous())})
                    return wp.to_torch(ctx.q.grad).detach().clone()

        image = DepthFunction.apply(body_q).unsqueeze(2)
        if smoothing_sigma_px is None:
            if blur_radius_px != 0:
                raise ValueError("blur radius requires a sigma")
            return image
        if type(blur_radius_px) is not int or blur_radius_px < 1:
            raise ValueError("smoothing requires a positive integer blur radius")
        sigma = torch.as_tensor(smoothing_sigma_px, device=image.device, dtype=image.dtype)
        if sigma.ndim != 0 or not bool(torch.isfinite(sigma) & (sigma > 0)):
            raise ValueError("smoothing sigma must be a finite positive scalar")
        x = torch.arange(-blur_radius_px, blur_radius_px + 1, device=image.device, dtype=image.dtype)
        k = torch.softmax(-0.5 * (x / sigma).square(), dim=0)
        flat = image.flatten(0, 1)
        smooth = F.conv2d(flat, k.view(1, 1, 1, -1), padding=(0, blur_radius_px))
        smooth = F.conv2d(smooth, k.view(1, 1, -1, 1), padding=(blur_radius_px, 0))
        return smooth.reshape_as(image) * self._pad_mask_torch

    def mark_dirty(self):
        self._dirty = True

    def sample(self, step: int | None = None):
        """Evaluate or return held TacMap penetration depth tensor [N, S, 1, H, W] (m)."""
        import warp as wp

        # Supplying the simulator clock makes extra recorder reads idempotent.
        if step is None and self._decimation != 1:
            raise ValueError("TacMap decimation requires an explicit simulation step")
        should_refresh = (step is None or self._dirty or self._last_sample_step is None
                          or step < self._last_sample_step
                          or step // self._decimation != self._last_sample_step // self._decimation)
        if should_refresh:
            wp.launch(
                kernel=self._kernel,
                dim=(self._num_envs, self._num_pads, self._height, self._width),
                inputs=[
                    self._raw_state.body_q,
                    self._sim_model.shape_body,
                    self._sim_model.shape_transform,
                    self._sim_model.shape_scale,
                    self._pad_bodies,
                    self._pad_points_local,
                    self._pad_normals_local,
                    self._pad_mask,
                    self._counterpart_shapes,
                    self._counterpart_geo_codes,
                    self._counterpart_mesh_ids,
                    self._counterpart_bound_radii,
                    self._num_counterparts,
                    self._max_depth_m,
                    self._out_wp,
                ],
                device=self._device,
            )
            if self._smooth_kernel_h is not None:
                flat = self._out_raw_torch.reshape(
                    self._num_envs * self._num_pads, 1, self._height, self._width
                )
                pad_r = self._smooth_kernel_h.shape[2] // 2
                blurred = self._F.conv2d(flat, self._smooth_kernel_h, padding=(pad_r, 0))
                blurred = self._F.conv2d(blurred, self._smooth_kernel_w, padding=(0, pad_r))
                blurred = blurred.reshape_as(self._out_raw_torch) * self._pad_mask_torch
                self._out_smooth_torch.copy_(blurred.clamp_(0.0, self._max_depth_m))
            self._dirty = False
            self._last_sample_step = step

        if self._out_smooth_torch is not None:
            return self._out_smooth_torch
        return self._out_raw_torch

    def close(self):
        self._wp_meshes = []
        self._out_wp = None
        self._out_raw_torch = None
        self._out_smooth_torch = None
