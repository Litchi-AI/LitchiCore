"""Material-space browned crumb and rounded section on the solved radial strips."""

import numpy as np
from scipy.interpolate import CubicSpline

from demos.food.meat_cutting.materials import normalized_noise

from .bending import RADIUS, ROOT, SECTORS


def crumb_image(browned, batch):
    rng = np.random.default_rng((831 if browned else 943) + 17 * batch)
    shape = (512, 512)
    y, x = np.mgrid[-1:1:512j, -1:1:512j]
    wide = normalized_noise(rng, shape, (14, 14))
    fleck = normalized_noise(rng, shape, (3.5, 3.5))
    fine = normalized_noise(rng, shape, (1, 1))
    radius = np.hypot(x, y) + .014 * wide
    color = np.array([161, 84, 29] if browned else [223, 176, 102])
    shade = 11 * wide + 6 * fleck + 3 * fine
    pores = np.clip((fleck - 1.28) * 1.7, 0, 1) * np.clip(fine + .9, 0, 1)
    pale = np.clip((radius - .83) * 8 + .15 * fleck, 0, 1)
    image = color + (shade - 44 * pores)[..., None]
    rim = [220, 158, 87] + (.6 * shade - 22 * pores)[..., None]
    return np.uint8(np.clip(image + pale[..., None] * (rim - image), 0, 255))


class PancakeSurface:
    """Interpolate the measured hinge angles periodically around the disk."""

    def __init__(self, index):
        count = 64
        theta = np.arange(count) * (2 * np.pi / count)
        self.xy = np.column_stack((np.cos(theta), np.sin(theta)))
        a = np.eye(SECTORS)
        self.weights = CubicSpline(
            np.arange(SECTORS + 1), np.vstack((a, a[0])), bc_type="periodic"
        )(theta * SECTORS / (2 * np.pi))
        # Near-planar center, cooked crumb, and rounded outer edge. Both faces
        # share exactly the same outer ring and each uses its own albedo.
        fractions = np.array([.16, .32, .40, .48, .57, .68, .76, .84, .91, .96, .988, 1.])
        self.thickness = np.array([7.1, 7.1, 7.0, 6.9, 6.8, 6.15, 5.7, 5.0, 4.2, 3.35, 2.0, 0.])[:, None] * .001
        uneven = np.cos(3 * theta - index * 4) + .5 * np.sin(8 * theta + index) + .3 * np.cos(13 * theta)
        self.radius = RADIUS * fractions[:, None] * (1 + .009 * uneven)
        self.extension = np.maximum(self.radius - ROOT, 0.)
        j = np.arange(count)
        start = np.column_stack((np.zeros_like(j), j + 1, np.roll(j, -1) + 1))
        inner = np.arange((len(fractions)-1)*count).reshape(-1, count) + 1
        a, b = inner.ravel(), np.roll(inner, -1, axis=1).ravel()
        self.faces = np.vstack((start, np.column_stack((a, a+count, b+count)),
                                np.column_stack((a, b+count, b))))
        uv = (self.radius[..., None] * self.xy).reshape(-1, 2)
        self.uv = np.vstack((np.zeros(2), uv)) / (2.04 * RADIUS) + .5
        self.index = index

    def samples(self, cake, angles):
        # A section rotates about the local tangent of its hinge. Adjacent
        # samples at a hinge direction follow that body's rotation exactly.
        tilt = self.weights @ angles
        rotation = cake.xmat.reshape(3, 3)
        c, s = np.cos(tilt), np.sin(tilt)
        for side in (1, -1):
            thickness = side * self.thickness
            r = self.radius + self.extension * (c - 1) + np.where(self.extension > 0, thickness * s, 0.)
            z = -self.extension * s + thickness * np.where(self.extension > 0, c, 1.)
            v = np.dstack((r[..., None] * self.xy, z))
            tangent = np.roll(v, -1, axis=1) - np.roll(v, 1, axis=1)
            normals = side * np.cross(np.gradient(v, axis=0), tangent)
            normals /= np.maximum(np.linalg.norm(normals, axis=2, keepdims=True), 1.e-12)
            vertices = np.vstack(([0, 0, .0071 * side], v.reshape(-1, 3)))
            normals = np.vstack(([0, 0, side], normals.reshape(-1, 3)))
            name = f"crumb_{self.index}_{'top' if side == 1 else 'base'}"
            yield name, vertices @ rotation.T + cake.xpos, normals @ rotation.T, side < 0

    def register(self, frontend, cake, angles):
        for name, v, n, browned in self.samples(cake, angles):
            frontend.add_deformable_mesh(
                name, v, self.faces[:, ::-1] if browned else self.faces, solid=True,
                normals=n, color=(1., 1., 1.), texcoords=self.uv,
                albedo_texture=crumb_image(browned, self.index),
            )
            frontend.set_source_metadata(name, {"pbr": {"roughness": .78}})

    def update(self, frontend, cake, angles):
        for name, v, n, _ in self.samples(cake, angles):
            frontend.update_mesh(name, v, n)
            frontend.update_pose(name, np.zeros(3), np.array([0., 0., 0., 1.]))
