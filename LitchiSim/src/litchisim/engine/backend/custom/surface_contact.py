"""Conservative continuous bounds for postsolve peel corrections."""
from __future__ import annotations

import numpy as np

from .surface_neighborhood import LocalFaceNeighborhood


def intrinsic_contact_exclusions(rest_vertices_m: np.ndarray, faces: np.ndarray,
                                edges: np.ndarray, *, particle_count: int,
                                radius_m: float) -> tuple[dict, dict]:
    """Exclude only primitives whose incident face pairs are all local.

    Nonmesh particles are attachment helpers, not additional peel geometry.
    They must never produce self-contact against the real triangle surface.
    """
    local = LocalFaceNeighborhood(rest_vertices_m, faces, radius_m=radius_m)
    faces = np.asarray(faces, dtype=np.int32)
    edges = np.asarray(edges, dtype=np.int32)
    vertex_count = len(rest_vertices_m)
    if (particle_count < vertex_count or edges.ndim != 2 or edges.shape[1] != 2
            or np.any(edges < 0) or np.any(edges >= vertex_count)):
        raise ValueError("intrinsic contact filters require source-order mesh edges")
    face_local = np.array([[local.is_local(a, b) for b in range(len(faces))]
                           for a in range(len(faces))], dtype=bool)
    incident = [set() for _ in range(vertex_count)]
    for index, face in enumerate(faces):
        for vertex in face:
            incident[int(vertex)].add(index)
    vertex_triangle = {}
    for vertex in range(particle_count):
        if vertex >= vertex_count or not incident[vertex]:
            vertex_triangle[vertex] = set(range(len(faces)))
        else:
            excluded = face_local[list(incident[vertex])].all(axis=0)
            vertex_triangle[vertex] = set(map(int, np.flatnonzero(excluded)))
    edge_faces = []
    for a,b in edges:
        adjacent = sorted(incident[int(a)] & incident[int(b)])
        if not 1 <= len(adjacent) <= 2:
            raise ValueError("intrinsic contact filtering requires manifold mesh edges")
        edge_faces.append([adjacent[0], adjacent[-1]])
    edge_faces = np.asarray(edge_faces, dtype=np.int32)
    edge_local = np.ones((len(edges), len(edges)), dtype=bool)
    for a in range(2):
        for b in range(2):
            edge_local &= face_local[edge_faces[:, a, None], edge_faces[None, :, b]]
    edge_edge = {index: set(map(int, np.flatnonzero(row)))
                 for index,row in enumerate(edge_local)}
    return vertex_triangle, edge_edge


class ContinuousCorrectionGuard:
    """Keep a uniform correction path clear of intrinsically nonlocal faces.

    Each accepted interval has a fixed separating axis for every swept face
    pair. Vertex projections vary linearly, so its bound covers the entire
    interval, including crossings with clear endpoints. Recomputing axes
    permits conservative advancement toward the proposed state. A common
    scale preserves the material proposal's linear deformation-gradient path.
    """

    def __init__(self, rest_vertices_m: np.ndarray, faces: np.ndarray, *,
                 radius_m: float, clearance_m: float = 2e-7):
        local = LocalFaceNeighborhood(rest_vertices_m, faces, radius_m=radius_m)
        self.faces = np.asarray(faces, dtype=np.int32)
        self.vertex_count = len(rest_vertices_m)
        if not np.isfinite(clearance_m) or clearance_m <= 0:
            raise ValueError("continuous correction clearance must be positive")
        self.clearance_m = float(clearance_m)
        pairs = [(a, b) for a in range(len(self.faces))
                 for b in range(a+1, len(self.faces)) if not local.is_local(a, b)]
        self.pairs = np.asarray(pairs, dtype=np.int32).reshape(-1, 2)

    @staticmethod
    def _axes(first: np.ndarray, second: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        edges_a = np.roll(first, -1, axis=1)-first
        edges_b = np.roll(second, -1, axis=1)-second
        normal_a = np.cross(edges_a[:, 0], edges_a[:, 1])
        normal_b = np.cross(edges_b[:, 0], edges_b[:, 1])
        axes = np.concatenate((normal_a[:, None], normal_b[:, None],
            np.cross(edges_a[:, :, None], edges_b[:, None, :]).reshape(-1, 9, 3),
            np.cross(normal_a[:, None], edges_a),
            np.cross(normal_b[:, None], edges_b)), axis=1)
        lengths = np.linalg.norm(axes, axis=-1)
        valid = lengths > 1e-15
        return axes / np.maximum(lengths[:, :, None], 1e-30), valid

    def limit(self, before_m: np.ndarray, proposed_m: np.ndarray) -> np.ndarray:
        before = np.asarray(before_m, dtype=np.float64)
        proposed = np.asarray(proposed_m, dtype=np.float64)
        expected = (self.vertex_count, 3)
        if (before.shape != expected or proposed.shape != expected
                or not np.isfinite(before).all() or not np.isfinite(proposed).all()):
            raise ValueError("continuous correction needs finite source-order vertices")
        displacement = proposed-before
        if not np.any(displacement) or not len(self.pairs):
            return proposed.astype(np.float32)
        start, end = before[self.faces], proposed[self.faces]
        low = np.minimum(start.min(axis=1), end.min(axis=1))
        high = np.maximum(start.max(axis=1), end.max(axis=1))
        a, b = self.pairs.T
        swept = np.all((low[a] <= high[b]+self.clearance_m)
                       & (low[b] <= high[a]+self.clearance_m), axis=1)
        a, b = a[swept], b[swept]
        if not len(a):
            return proposed.astype(np.float32)
        velocity_a, velocity_b = displacement[self.faces[a]], displacement[self.faces[b]]
        alpha = 0.
        for _ in range(16):
            first = start[a] + alpha*velocity_a
            second = start[b] + alpha*velocity_b
            axes, valid_axis = self._axes(first, second)
            pa = np.einsum('mvc,mkc->mkv', first, axes)
            pb = np.einsum('mvc,mkc->mkv', second, axes)
            separation = pb.min(axis=2)-pa.max(axis=2)
            reverse = pa.min(axis=2)-pb.max(axis=2)
            sign = np.where(separation >= reverse, 1., -1.)
            separated = (np.maximum(separation, reverse) > self.clearance_m) & valid_axis
            va = np.einsum('mvc,mkc->mkv', velocity_a, axes)
            vb = np.einsum('mvc,mkc->mkv', velocity_b, axes)
            gaps = (pb[:, :, None, :]-pa[:, :, :, None])*sign[:, :, None, None]
            closing = (va[:, :, :, None]-vb[:, :, None, :])*sign[:, :, None, None]
            limits = np.full_like(gaps, np.inf)
            np.divide(gaps-self.clearance_m, closing, out=limits, where=closing > 1e-15)
            # Any separating axis certifies an interval; every face pair must
            # have at least one such certificate over the accepted interval.
            axis_bound = np.min(limits, axis=(2, 3))
            pair_bound = np.max(np.where(separated, axis_bound, 0.), axis=1)
            step = float(np.min(pair_bound))
            remaining = 1.-alpha
            if step >= remaining:
                return proposed.astype(np.float32)
            if step <= 1e-8:
                break
            alpha += .9*step
        return (before+alpha*displacement).astype(np.float32)
