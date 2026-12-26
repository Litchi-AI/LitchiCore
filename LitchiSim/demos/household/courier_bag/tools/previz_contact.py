"""Penetration queries for the clay previz: points against posed collision meshes, on the GPU with Warp.

``depth`` is how far a point lies inside a closed mesh (winding-number sign, 0 outside). ``push_out`` moves points
that are inside a mesh, or closer to its surface than ``offset``, to the surface plus ``offset`` along the face
normal: the cheap "film wraps around the finger" used by the previz.
"""
from __future__ import annotations

import numpy as np
import warp as wp


@wp.kernel
def _query(mesh: wp.uint64, points: wp.array(dtype=wp.vec3), rot: wp.mat33, pos: wp.vec3, max_dist: float,
           offset: float, depth: wp.array(dtype=float), moved: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    p_world = points[i]
    p = wp.transpose(rot) @ (p_world - pos)
    depth[i] = 0.0
    moved[i] = p_world
    q = wp.mesh_query_point_sign_winding_number(mesh, p, max_dist)
    if q.result:
        c = wp.mesh_eval_position(mesh, q.face, q.u, q.v)
        d = wp.length(p - c)
        # outward: from an inside point through its closest surface point, or from the surface to an outside one
        n = wp.mesh_eval_face_normal(mesh, q.face)
        if d > 1.0e-7:
            n = (p - c) / d
            if q.sign < 0.0:
                n = -n
        if q.sign < 0.0:
            depth[i] = d
            moved[i] = rot @ (c + offset * n) + pos
        elif d < offset:
            moved[i] = rot @ (c + offset * n) + pos


class Solids:
    """Warp meshes for a list of solids (objects with .vertices, .faces, .name) in their own frames."""

    def __init__(self, solids, device="cuda:0"):
        wp.init()
        self.device = device
        self.solids = list(solids)
        self.meshes = [wp.Mesh(points=wp.array(np.asarray(s.vertices, np.float32), dtype=wp.vec3, device=device),
                               indices=wp.array(np.asarray(s.faces, np.int32).ravel(), dtype=int, device=device))
                       for s in self.solids]
        self.extent = [float(np.linalg.norm(np.ptp(s.vertices, axis=0))) for s in self.solids]
        self.centre = [np.asarray(s.vertices, np.float64).mean(axis=0) for s in self.solids]

    def query(self, k, rot, pos, points, offset=0.0):
        """(depth, moved) of world points against solid k posed at (rot, pos)."""
        points = np.asarray(points, np.float32)
        # skip points that cannot be near this solid
        centre = rot @ self.centre[k] + pos
        reach = 0.5 * self.extent[k] + offset + 1e-3
        near = np.flatnonzero(np.einsum("ij,ij->i", points - centre, points - centre) < reach * reach)
        depth = np.zeros(len(points), np.float64)
        moved = points.astype(np.float64).copy()
        if len(near) == 0:
            return depth, moved
        p = wp.array(points[near], dtype=wp.vec3, device=self.device)
        d = wp.zeros(len(near), dtype=float, device=self.device)
        m = wp.zeros(len(near), dtype=wp.vec3, device=self.device)
        inputs = [self.meshes[k].id, p, wp.mat33(*np.asarray(rot, np.float32).ravel()),
                  wp.vec3(*np.asarray(pos, np.float32)), float(reach), float(offset), d, m]
        wp.launch(_query, dim=len(near), inputs=inputs, device=self.device)
        depth[near] = d.numpy()
        moved[near] = m.numpy()
        return depth, moved


class ShirtSolid:
    """One closed mesh whose vertices move every frame (the folded T-shirt), refitted in place."""

    def __init__(self, faces, device="cuda:0"):
        wp.init()
        self.device = device
        self.faces = np.asarray(faces, np.int32)
        self.mesh = None

    def update(self, points):
        points = np.asarray(points, np.float32)
        if self.mesh is None:
            self.mesh = wp.Mesh(points=wp.array(points, dtype=wp.vec3, device=self.device),
                                indices=wp.array(self.faces.ravel(), dtype=int, device=self.device))
        else:
            self.mesh.points.assign(points)
            self.mesh.refit()
        self.centre = points.mean(axis=0)
        self.radius = float(np.linalg.norm(points - self.centre, axis=1).max())

    def query(self, points, offset=0.0):
        points = np.asarray(points, np.float32)
        depth = np.zeros(len(points), np.float64)
        moved = points.astype(np.float64).copy()
        reach = self.radius + offset + 1e-3
        near = np.flatnonzero(np.einsum("ij,ij->i", points - self.centre, points - self.centre) < reach * reach)
        if len(near) == 0:
            return depth, moved
        d = wp.zeros(len(near), dtype=float, device=self.device)
        m = wp.zeros(len(near), dtype=wp.vec3, device=self.device)
        inputs = [self.mesh.id, wp.array(points[near], dtype=wp.vec3, device=self.device),
                  wp.mat33(1, 0, 0, 0, 1, 0, 0, 0, 1), wp.vec3(0, 0, 0), float(reach), float(offset), d, m]
        wp.launch(_query, dim=len(near), inputs=inputs, device=self.device)
        depth[near] = d.numpy()
        moved[near] = m.numpy()
        return depth, moved
