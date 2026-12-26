"""Bidirectional film / payload intersection checks for each sampled frame."""

import numpy as np
import warp as wp
from demos.laboratory.trash_bag.mesh import edges
from demos.laboratory.trash_bag.metrics import crossings


class Surface:
    def __init__(self, faces, device):
        edge = edges(faces)
        self.points = wp.zeros(int(faces.max()) + 1, dtype=wp.vec3, device=device)
        self.mesh = wp.Mesh(points=self.points, indices=wp.array(faces.ravel(), dtype=int, device=device))
        self.edges = wp.array(edge, dtype=int, device=device)
        self.hits = wp.zeros(len(edge), dtype=int, device=device)

    def update(self, points):
        self.points.assign(np.ascontiguousarray(points, np.float32))
        self.mesh.refit()

    def through(self, other):
        wp.launch(
            crossings,
            dim=len(self.hits),
            device=self.hits.device,
            inputs=[other.mesh.id, self.points, self.edges, wp.vec3(0.0), self.hits],
        )
        return int(self.hits.numpy().sum())


class Intersections:
    """Keep topology resident across changing surface positions."""

    def __init__(self, tris, fruit_faces, device):
        self.film = Surface(tris, device)
        stride = int(fruit_faces.max()) + 1
        self.load = Surface(np.vstack([fruit_faces + i * stride for i in range(3)]), device)

    def __call__(self, film, skins):
        self.film.update(film)
        self.load.update(skins.reshape(-1, 3))
        return self.load.through(self.film) + self.film.through(self.load)
