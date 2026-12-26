"""Position-based tensile strain limiter for the fixed-topology peel shell."""
from __future__ import annotations

import numpy as np


class EdgeStrainLimiter:
    def __init__(self, rest_vertices_m: np.ndarray, triangles: np.ndarray,
                 pinned_ids: np.ndarray, *, max_ratio: float = 1.2,
                 iterations: int = 20):
        rest = np.asarray(rest_vertices_m, dtype=np.float64)
        faces = np.asarray(triangles, dtype=np.int32)
        if (rest.ndim != 2 or rest.shape[1] != 3 or faces.ndim != 2
                or faces.shape[1] != 3 or not np.isfinite(rest).all()
                or max_ratio <= 1 or iterations < 1):
            raise ValueError("strain limiter requires finite triangular rest mesh")
        edges = np.unique(np.sort(np.concatenate(
            (faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]])), axis=1), axis=0)
        lengths = np.linalg.norm(rest[edges[:, 1]]-rest[edges[:, 0]], axis=1)
        if np.any(lengths <= 1e-12):
            raise ValueError("strain limiter found degenerate rest edge")
        pins = np.asarray(pinned_ids, dtype=np.int32)
        if np.any(pins < 0) or np.any(pins >= len(rest)):
            raise ValueError("strain limiter has out-of-range pin")
        self.edges = edges
        self.rest_lengths_m = lengths
        self.max_ratio = float(max_ratio)
        self.iterations = int(iterations)
        self.weights = np.ones(len(rest), dtype=np.float64)
        self.weights[pins] = 0.

    def ratios(self, vertices_m: np.ndarray) -> np.ndarray:
        vertices = np.asarray(vertices_m, dtype=np.float64)
        if vertices.shape != (len(self.weights), 3):
            raise ValueError("strain vertices must retain source ordering")
        return np.linalg.norm(vertices[self.edges[:, 1]]-
                              vertices[self.edges[:, 0]], axis=1)/self.rest_lengths_m

    def project(self, vertices_m: np.ndarray) -> np.ndarray:
        vertices = np.asarray(vertices_m, dtype=np.float64).copy()
        if vertices.shape != (len(self.weights), 3) or not np.isfinite(vertices).all():
            raise ValueError("strain projection requires finite source-order vertices")
        i, j = self.edges.T
        wi, wj = self.weights[i], self.weights[j]
        denom = np.maximum(wi+wj, 1e-12)
        limit = self.max_ratio*self.rest_lengths_m
        for _ in range(self.iterations):
            delta = vertices[j]-vertices[i]
            length = np.linalg.norm(delta, axis=1)
            active = (length > limit) & (wi+wj > 0)
            if not active.any():
                break
            correction = ((np.maximum(length-limit, 0.)/
                           np.maximum(length, 1e-12))[:, None]*delta)
            accum = np.zeros_like(vertices)
            count = np.zeros(len(vertices), dtype=np.float64)
            np.add.at(accum, i[active], (wi[active]/denom[active])[:, None]*correction[active])
            np.add.at(accum, j[active], -(wj[active]/denom[active])[:, None]*correction[active])
            np.add.at(count, i[active], (wi[active] > 0).astype(float))
            np.add.at(count, j[active], (wj[active] > 0).astype(float))
            vertices += accum/np.maximum(count[:, None], 1.)
        return vertices.astype(np.float32)


class TriangleStrainLimiter:
    """Cap the principal in-plane stretch missed by an edge-only limiter.

    A long thin triangle can stretch strongly across its short altitude while
    all three edge ratios remain modest. The batched local SVD projects each
    triangle's 3x2 deformation gradient toward a tensile bound; shared vertex
    corrections are averaged and pinned vertices are never moved.
    """

    def __init__(self, rest_vertices_m: np.ndarray, triangles: np.ndarray,
                 pinned_ids: np.ndarray, *, max_ratio: float = 1.2,
                 iterations: int = 20, relaxation: float = .5):
        rest = np.asarray(rest_vertices_m, dtype=np.float64)
        faces = np.asarray(triangles, dtype=np.int32)
        pins = np.asarray(pinned_ids, dtype=np.int32)
        if (rest.ndim != 2 or rest.shape[1] != 3 or faces.ndim != 2
                or faces.shape[1] != 3 or not np.isfinite(rest).all()
                or faces.min() < 0 or faces.max() >= len(rest)
                or np.any(pins < 0) or np.any(pins >= len(rest))
                or max_ratio <= 1 or iterations < 1
                or not 0 < relaxation <= 1):
            raise ValueError("triangle strain limiter needs a finite rest mesh")
        triangles_rest = rest[faces]
        edge_a = triangles_rest[:, 1]-triangles_rest[:, 0]
        edge_b = triangles_rest[:, 2]-triangles_rest[:, 0]
        first = edge_a/np.linalg.norm(edge_a, axis=1)[:, None]
        normal = np.cross(edge_a, edge_b)
        double_area = np.linalg.norm(normal, axis=1)
        if np.any(double_area <= 1e-12):
            raise ValueError("triangle strain limiter found a degenerate face")
        normal /= double_area[:, None]
        second = np.cross(normal, first)
        rest_basis = np.stack((
            np.stack((np.einsum("ij,ij->i", edge_a, first),
                      np.einsum("ij,ij->i", edge_b, first)), axis=1),
            np.stack((np.einsum("ij,ij->i", edge_a, second),
                      np.einsum("ij,ij->i", edge_b, second)), axis=1)), axis=1)
        self.faces = faces
        self.rest_basis = rest_basis
        self.inverse_rest_basis = np.linalg.inv(rest_basis)
        self.free = np.ones(len(rest), dtype=bool)
        self.free[pins] = False
        self.max_ratio = float(max_ratio)
        self.iterations = int(iterations)
        self.relaxation = float(relaxation)

    def singular_values(self, vertices_m: np.ndarray) -> np.ndarray:
        vertices = np.asarray(vertices_m, dtype=np.float64)
        if vertices.shape != (len(self.free), 3) or not np.isfinite(vertices).all():
            raise ValueError("triangle strain state has wrong shape or nonfinite values")
        triangles = vertices[self.faces]
        current_edges = np.stack((triangles[:, 1]-triangles[:, 0],
                                  triangles[:, 2]-triangles[:, 0]), axis=-1)
        deformation = current_edges @ self.inverse_rest_basis
        return np.linalg.svd(deformation, compute_uv=False)

    def project(self, vertices_m: np.ndarray) -> np.ndarray:
        vertices = np.asarray(vertices_m, dtype=np.float64).copy()
        if vertices.shape != (len(self.free), 3) or not np.isfinite(vertices).all():
            raise ValueError("triangle strain projection needs finite source-order vertices")
        for _ in range(self.iterations):
            triangles = vertices[self.faces]
            current_edges = np.stack((triangles[:, 1]-triangles[:, 0],
                                      triangles[:, 2]-triangles[:, 0]), axis=-1)
            deformation = current_edges @ self.inverse_rest_basis
            left, stretch, right = np.linalg.svd(deformation, full_matrices=False)
            active = stretch[:, 0] > self.max_ratio
            if not np.any(active):
                break
            target = ((left[active] * np.minimum(stretch[active],
                                                 self.max_ratio)[:, None, :])
                      @ right[active])
            edges = target @ self.rest_basis[active]
            center = triangles[active].mean(axis=1)
            first = center-(edges[:, :, 0]+edges[:, :, 1])/3
            desired = np.stack((first, first+edges[:, :, 0],
                                first+edges[:, :, 1]), axis=1)
            ids = self.faces[active]
            correction = desired-triangles[active]
            weight = self.free[ids].astype(np.float64)
            accumulated = np.zeros_like(vertices)
            counts = np.zeros(len(vertices), dtype=np.float64)
            np.add.at(accumulated, ids.ravel(), (correction*weight[:, :, None]).reshape(-1, 3))
            np.add.at(counts, ids.ravel(), weight.ravel())
            vertices += self.relaxation * accumulated/np.maximum(counts[:, None], 1.)
        return vertices.astype(np.float32)
