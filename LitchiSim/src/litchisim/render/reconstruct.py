"""Reconstruct a triangle surface from each frame of recorded particles.

The command line writes a PLY sequence and timing manifest. Call
reconstruct_frame directly to export the same surface to a renderer.

Algorithm
---------
For each frame:
  1. Build a 3D occupancy grid around the particles' bounding box.
  2. Accumulate a density field on the grid using Wendland-C2 kernels
     centred on each particle. This gives a smooth scalar field where
     high values = dense liquid and low values = air.
  3. Run marching cubes at an iso-value to extract the surface mesh.

Notes
-----
* Each frame is independent — we sample positions to the grid *in particle-local*
  coordinates, then shift the result back. This keeps the marching-cubes grid
  size small even when particles travel through a large volume.
* The kernel radius (`h_support`) and `iso_value` jointly control surface
  smoothness vs tightness. Defaults tuned for particle_radius=5mm so the
  surface hugs the liquid without gaps between particles.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import trimesh
from loguru import logger
from skimage import measure
from scipy.spatial import cKDTree


def reconstruct_frame(
    points: np.ndarray,
    *,
    particle_radius: float,
    voxel_size: float,
    h_support: float,
    iso_value: float,
    pad: float,
    grid_origin: np.ndarray | None = None,
) -> trimesh.Trimesh | None:
    """Build a surface mesh from one frame's particles.

    ``grid_origin`` optionally anchors the sampling lattice in world space so
    moving bounds do not change its phase. The default preserves the existing
    tight, particle-relative grid used by single-frame consumers.
    """
    if len(points) == 0:
        return None

    # Bounding box with padding so the iso-surface isn't clipped at the edge.
    lo = points.min(axis=0) - pad
    hi = points.max(axis=0) + pad
    if grid_origin is not None:
        # Keep the sampling lattice stationary as the fluid bounds change.
        origin = np.asarray(grid_origin, dtype=float)
        if origin.shape != (3,) or not np.isfinite(origin).all():
            raise ValueError("grid_origin must contain three finite world coordinates")
        lo = origin + np.floor((lo - origin) / voxel_size) * voxel_size
    dims = np.ceil((hi - lo) / voxel_size).astype(np.int32) + 1
    dims = np.maximum(dims, 2)

    # Coordinate grids (voxel-centred) in WORLD coords.
    xs = lo[0] + np.arange(dims[0]) * voxel_size
    ys = lo[1] + np.arange(dims[1]) * voxel_size
    zs = lo[2] + np.arange(dims[2]) * voxel_size
    # (Nx,Ny,Nz,3) grid of voxel centres
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    grid_pts = np.stack([gx, gy, gz], axis=-1).reshape(-1, 3)

    # Accumulate the same compact Wendland-C2 kernel in batches of nearby pairs.
    tree = cKDTree(points)
    density = np.zeros(len(grid_pts), dtype=np.float32)
    chunk = 4096
    for i in range(0, len(grid_pts), chunk):
        query = grid_pts[i : i + chunk]
        neighbors = tree.sparse_distance_matrix(cKDTree(query), h_support, output_type="coo_matrix")
        t = neighbors.data / h_support
        weights = (1.0 - t) ** 4 * (1.0 + 4.0 * t)
        density[i : i + len(query)] = np.bincount(neighbors.col, weights=weights, minlength=len(query))

    density = density.reshape(dims[0], dims[1], dims[2])

    if density.max() < iso_value:
        return None

    # Marching cubes returns verts in grid-index space, so we rescale + shift.
    verts, faces, _normals, _vals = measure.marching_cubes(
        density, level=iso_value, spacing=(voxel_size, voxel_size, voxel_size)
    )
    verts = verts + lo  # grid-space → world-space

    m = trimesh.Trimesh(vertices=verts, faces=faces, process=True)
    return m


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, default=Path("outputs/shaker_cache.npz"))
    ap.add_argument("--out-dir", type=Path, default=Path("outputs/liquid"))
    ap.add_argument("--voxel-size", type=float, default=0.004,
                    help="grid voxel size in metres (default 4mm)")
    ap.add_argument("--h-support", type=float, default=0.015,
                    help="kernel support radius in metres (default 15mm)")
    ap.add_argument("--iso-value", type=float, default=0.5,
                    help="marching-cubes iso value; higher = tighter surface")
    ap.add_argument("--pad", type=float, default=0.015, help="grid padding (m)")
    ap.add_argument("--limit", type=int, default=None, help="only process first N frames")
    ap.add_argument("--every", type=int, default=1,
                    help="subsample every Nth recorded frame (e.g. 8 → 125→~15 Hz)")
    args = ap.parse_args()

    d = np.load(args.cache, allow_pickle=True)
    meta = json.loads(str(d["meta"]))
    radii = meta.get("particle_radii", {}) or {}
    particle_radius = float(next(iter(radii.values()), 0.005))
    times = d["times"]
    particles = d["particles"]       # (F, N, 3)
    F = particles.shape[0]
    logger.info("loaded {} frames, {} particles each (r={}mm)",
                F, particles.shape[1], particle_radius * 1000)

    args.out_dir.mkdir(parents=True, exist_ok=True)

    selected = list(range(0, F, args.every))
    if args.limit is not None:
        selected = selected[: args.limit]
    logger.info("reconstructing {} frames → {}", len(selected), args.out_dir)

    written = 0
    skipped = 0
    for out_idx, f_idx in enumerate(selected):
        pts = particles[f_idx]
        m = reconstruct_frame(
            pts,
            particle_radius=particle_radius,
            voxel_size=args.voxel_size,
            h_support=args.h_support,
            iso_value=args.iso_value,
            pad=args.pad,
        )
        if m is None:
            skipped += 1
            continue
        path = args.out_dir / f"frame_{out_idx:04d}.ply"
        m.export(path)
        written += 1
        if out_idx % 25 == 0:
            logger.info("  frame {:4d}/{}  t={:.2f}s  verts={} faces={}",
                        out_idx, len(selected), times[f_idx], len(m.vertices), len(m.faces))

    # Write a manifest so the renderer knows the frame→time mapping.
    # fps_effective must be the rate at which these reconstructed frames should
    # play back in real-time: 1 / dt_between_successive_outputs.
    cache_dt = float(meta["dt"]) * float(meta["every"])   # seconds between cached samples
    out_dt = cache_dt * args.every                        # seconds between reconstructed frames
    manifest = {
        "source_cache": str(args.cache),
        "voxel_size": args.voxel_size,
        "h_support": args.h_support,
        "iso_value": args.iso_value,
        "pad": args.pad,
        "every": args.every,
        "fps_effective": 1.0 / out_dt,
        "selected_frames": [int(f) for f in selected],
        "times": [float(times[f]) for f in selected],
        "written": written,
        "skipped": skipped,
    }
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    logger.info("done: wrote {} meshes, skipped {} empty frames", written, skipped)


if __name__ == "__main__":
    main()
