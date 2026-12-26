"""Massless fiber markers bridge a loaded adhesive contact and peel from the sleeve."""

import numpy as np
from scipy.spatial.transform import Rotation
from .garment import surface
from .textile import lint_mesh


class SleeveLint:
    def __init__(self, shift):
        ys = (
            np.array(
                [0.054, 0.069, 0.071, 0.084, 0.107, 0.114, 0.118, 0.138, 0.153, 0.155, 0.175, 0.185]
            )
            + shift
        )
        angles = [0.21, -0.25, 0.32, -0.09, -0.24, 0.16, 0.32, -0.19, -0.185, 0.11, 0.27, -0.15]
        # Two hairs on the side are outside the swept crown of the sleeve.
        sites = list(zip(ys, angles)) + [(0.105, 1.26), (0.147, 1.34)]
        frames = []
        for y, a in sites:
            u = surface(y, a + 0.001) - surface(y, a - 0.001)
            along = surface(y + 0.001, a) - surface(y - 0.001, a)
            u /= np.linalg.norm(u)
            n = np.cross(u, along)
            n /= np.linalg.norm(n)
            frames.append(np.column_stack((u, np.cross(n, u), n)))
        self.cloth_basis = np.asarray(frames)
        self.local = np.asarray([surface(y, a) for y, a in sites]) + self.cloth_basis[:, :, 2] * 0.00055
        n = len(sites)
        self.picked = np.zeros(n, bool)
        self.anchor = np.zeros((n, 3))
        self.initial_rot = np.repeat(np.eye(3)[None], n, axis=0)
        self.damage = np.zeros(n)

    def register(self, frontend):
        for i in range(len(self.local)):
            vertices, faces, colors = lint_mesh(i)
            frontend.add_mesh(f"tuft_{i}", vertices, faces, vertex_colors=colors, solid=True)
            if hasattr(frontend, "set_source_metadata"):
                frontend.set_source_metadata(f"tuft_{i}", {"pbr": {"roughness": 0.95}})

    def snapshot(self, frontend, arm, barrel):
        a = arm.xmat.reshape(3, 3)
        b = barrel.xmat.reshape(3, 3)
        sleeve = self.local @ a.T + arm.xpos
        roll = self.anchor @ b.T + barrel.xpos
        pos = sleeve + (roll - sleeve) * self.damage[:, None]
        for i, p in enumerate(pos):
            rot = b @ self.initial_rot[i] if self.picked[i] else a @ self.cloth_basis[i]
            frontend.update_pose(f"tuft_{i}", p, Rotation.from_matrix(rot).as_quat())
