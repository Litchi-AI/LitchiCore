"""Exact shovel-surface queries for particle checks and density reconstruction.

These queries do not change particle state. The renderer rejects penetrating
captures before masking density whose nearest source lies across a solid wall.
"""
from __future__ import annotations

import numpy as np
import warp as wp

from .shovel import collider_mesh


@wp.kernel
def _distance(points: wp.array(dtype=wp.vec3), mesh: wp.uint64,
              pose: wp.transform, distances: wp.array(dtype=float)):
    i = wp.tid()
    p = wp.transform_point(wp.transform_inverse(pose), points[i])
    q = wp.mesh_query_point_sign_winding_number(mesh, p, 0.04)
    d = float(0.04)
    if q.result:
        d = q.sign * wp.length(p - wp.mesh_eval_position(mesh, q.face, q.u, q.v))
    distances[i] = d


@wp.kernel
def _mask(field: wp.array3d(dtype=float), lo: wp.vec3, voxel: float,
          mesh: wp.uint64, pose: wp.transform, bounds_lo: wp.vec3, bounds_hi: wp.vec3,
          points: wp.array(dtype=wp.vec3), grid: wp.uint64, h: float):
    i, j, k = wp.tid()
    if field[i, j, k] <= 0.0:
        return
    world = lo + voxel * wp.vec3(float(i), float(j), float(k))
    p = wp.transform_point(wp.transform_inverse(pose), world)
    if p[0] < bounds_lo[0] or p[1] < bounds_lo[1] or p[2] < bounds_lo[2]:
        return
    if p[0] > bounds_hi[0] or p[1] > bounds_hi[1] or p[2] > bounds_hi[2]:
        return
    q = wp.mesh_query_point_sign_winding_number(mesh, p, h)
    if not q.result:
        return
    d = q.sign * wp.length(p - wp.mesh_eval_position(mesh, q.face, q.u, q.v))
    if d < 0.001:
        field[i, j, k] = 0.0
        return
    # A density kernel must not bleed through a thin wall to its other side.
    # The nearest measured particle establishes which side supports this voxel.
    nearest = int(-1)
    best = h * h
    for n in wp.hash_grid_query(grid, world, h):
        d2 = wp.length_sq(points[n] - world)
        if d2 < best:
            best = d2
            nearest = n
    if nearest >= 0 and best > 1.0e-12:
        source = wp.transform_point(wp.transform_inverse(pose), points[nearest])
        ray = wp.mesh_query_ray(mesh, source, wp.normalize(p - source), wp.sqrt(best))
        if ray.result and ray.t < wp.sqrt(best) - 1.0e-5:
            field[i, j, k] = 0.0


class ToolSurface:
    def __init__(self, spec, device="cuda:0"):
        m = collider_mesh(spec)
        self.mesh = wp.Mesh(wp.array(np.asarray(m.vertices, np.float32), dtype=wp.vec3, device=device),
                            wp.array(np.asarray(m.faces, np.int32).ravel(), dtype=wp.int32, device=device),
                            support_winding_number=True)
        self.bounds = m.bounds
        self.device = device
        self.grid = wp.HashGrid(128, 128, 128, device=device)

    def distances(self, points, pose):
        out = wp.empty(len(points), dtype=float, device=self.device)
        wp.launch(_distance, len(points), inputs=[points, self.mesh.id, pose, out], device=self.device)
        return out.numpy()

    def mask(self, field, lo, voxel, points, pose, h):
        self.grid.build(points, h)
        wp.launch(_mask, dim=field.shape,
                  inputs=[field, wp.vec3(*lo), voxel, self.mesh.id, pose,
                          wp.vec3(*(self.bounds[0] - h)), wp.vec3(*(self.bounds[1] + h)),
                          points, self.grid.id, h], device=self.device)
