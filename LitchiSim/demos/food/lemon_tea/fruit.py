"""Uncut orchard lemons, partially flattened at the point of support."""

import numpy as np

RADIUS = np.array([0.034, 0.023, 0.021])
BOTTOM = 0.017
START = np.array([[0.0, 0.0, BOTTOM], [-0.148, 0.128, BOTTOM]])


class Fruit:
    def __init__(self, pitch):
        self.pitch = pitch
        self.origin = np.r_[-np.ceil(RADIUS[:2] / pitch) - 2, -1.5] * pitch - [
            0,
            0,
            BOTTOM,
        ]
        self.dims = tuple(np.ceil((RADIUS - self.origin) / pitch).astype(int) + 3)
        pts = self.origin + np.indices(self.dims).reshape(3, -1).T * pitch
        d = (1.0 - np.linalg.norm(pts / RADIUS, axis=1)) * RADIUS[-1]
        self.body = np.minimum(d, pts[:, 2] + BOTTOM).astype(np.float32)
        self.cells = np.flatnonzero(self.body > 0).astype(np.int32)
        self.xyz = pts[self.cells].astype(np.float32)
        self.count = len(self.body)
        self.nodes = len(self.cells)
        self.rind = d[self.cells] < 0.0026
