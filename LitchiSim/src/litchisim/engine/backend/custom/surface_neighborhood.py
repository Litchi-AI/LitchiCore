"""Intrinsic neighborhood used to separate local folds from self contact."""
from __future__ import annotations

import heapq

import numpy as np


class LocalFaceNeighborhood:
    """Shortest-path face proximity on the undeformed triangle sheet."""

    def __init__(self, rest_vertices_m: np.ndarray, faces: np.ndarray,
                 *, radius_m: float):
        rest = np.asarray(rest_vertices_m, dtype=float)
        triangles = np.asarray(faces, dtype=np.int32)
        if (rest.ndim != 2 or rest.shape[1] != 3
                or triangles.ndim != 2 or triangles.shape[1] != 3
                or triangles.min() < 0 or triangles.max() >= len(rest)
                or not np.isfinite(rest).all() or radius_m < 0):
            raise ValueError("local face neighborhood needs a valid rest mesh")
        self.faces = triangles
        self.radius_m = float(radius_m)
        self.graph = [{} for _ in range(len(rest))]
        for a, b in np.concatenate((triangles[:, [0, 1]],
                                    triangles[:, [1, 2]],
                                    triangles[:, [2, 0]])):
            length = float(np.linalg.norm(rest[b]-rest[a]))
            if length <= 0:
                raise ValueError("rest mesh contains a zero-length edge")
            self.graph[a][b] = min(self.graph[a].get(b, float("inf")), length)
            self.graph[b][a] = min(self.graph[b].get(a, float("inf")), length)
        self.cache: dict[int, set[int]] = {}

    def _near(self, start: int) -> set[int]:
        if start not in self.cache:
            distance = {start: 0.}
            queue = [(0., start)]
            while queue:
                cost, vertex = heapq.heappop(queue)
                if cost > self.radius_m:
                    break
                if cost != distance[vertex]:
                    continue
                for neighbor, length in self.graph[vertex].items():
                    next_cost = cost+length
                    if (next_cost <= self.radius_m
                            and next_cost < distance.get(neighbor, float("inf"))):
                        distance[neighbor] = next_cost
                        heapq.heappush(queue, (next_cost, neighbor))
            self.cache[start] = set(distance)
        return self.cache[start]

    def is_local(self, first_face: int, second_face: int) -> bool:
        target = set(map(int, self.faces[second_face]))
        return any(not self._near(int(vertex)).isdisjoint(target)
                   for vertex in self.faces[first_face])
