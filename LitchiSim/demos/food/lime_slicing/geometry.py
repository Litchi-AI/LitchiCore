"""A single, uncut material field. The tool path is not an input to this module."""

import numpy as np

CENTERS = np.array([[-0.053, 0.074], [0.046, -0.080]])
RADIUS = np.array([0.046, 0.033, 0.030])
BOTTOM = 0.0255
GRIP = 0.019
BLADE_LENGTH = 0.182


def wedge():
    from scipy.spatial import ConvexHull

    p = np.array(
        [
            (x, y, z)
            for y in (-0.091, 0.091)
            for x, z in (
                (-0.00006, 0.0),
                (0.00006, 0.0),
                (0.00030, 0.063),
                (-0.0017, 0.063),
                (-0.0017, 0.012),
            )
        ],
        np.float32,
    )
    hull = ConvexHull(p)
    t = hull.simplices.copy()
    a, b, c = p[t].transpose(1, 0, 2)
    mask = (np.cross(b - a, c - a) * hull.equations[:, :3]).sum(1) < 0.0
    t[mask, 1:3] = t[mask, 2:0:-1]
    return p, t


class Stock:
    def __init__(self, pitch):
        self.pitch = float(pitch)
        if not 0.0008 <= pitch <= 0.0025:
            raise ValueError("Choose a spacing of 0.8 to 2.5 mm")
        self.origin = np.array(
            [
                -np.ceil(RADIUS[0] / pitch) * pitch - 2 * pitch,
                -np.ceil(RADIUS[1] / pitch) * pitch - 2 * pitch,
                -BOTTOM - 1.5 * pitch,
            ],
            np.float32,
        )
        self.dims = tuple(np.ceil((RADIUS - self.origin) / pitch).astype(int) + 3)
        index = np.indices(self.dims).reshape(3, -1).T
        p = self.origin + self.pitch * index
        d = (1.0 - np.linalg.norm(p / RADIUS, axis=1)) * min(RADIUS)
        # The two ends and a small flat base are trimmed before placement.
        self.body = np.minimum.reduce(
            [d, p[:, 2] + BOTTOM, 0.045 - p[:, 0], p[:, 0] + 0.042]
        ).astype(np.float32)
        self.cells = np.flatnonzero(self.body > 0.0).astype(np.int32)
        self.grid = p.astype(np.float32)
        self.count = len(self.body)
        self.nodes = len(self.cells)
        self.xyz = p[self.cells]
        self.rind = (d[self.cells] < 0.0026).astype(np.int32)
