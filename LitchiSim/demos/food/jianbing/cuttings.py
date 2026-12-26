"""Rest geometry and material samples of chopped greens, seeds and pepper."""

import numpy as np
from scipy.spatial.transform import Rotation

from .station import S0, M, pose

ONION, SESAME, CHILI, HERB, CURL = range(5)
NAMES = ("scallion", "sesame", "chili", "cilantro", "split_scallion")
SHAPES = ((2, 11), (2, 4), (4, 5), (6, 7), (2, 11))


def patch(kind, rng):
    """Mid-surface in mm, contact patch radius, half thickness and mass in mg."""
    ny, nx = SHAPES[kind]
    y, x = np.mgrid[:ny, :nx]
    x = x - (nx - 1) / 2
    y = y - (ny - 1) / 2
    s = rng.uniform(0.88, 1.12)
    if kind in (ONION, CURL):
        whole = kind == ONION
        arc = 1.0 if whole else rng.uniform(0.51, 0.82)
        a = x * (2 * np.pi / nx) * arc
        phase = rng.uniform(-np.pi, np.pi)
        r = s * rng.uniform(1.92, 2.65) * (1.0 if whole else 1.16)
        rho = r * (1 + 0.083 * np.cos(3 * a + phase) + 0.051 * y * np.cos(a))
        u = rho * np.cos(a)
        v = rho * np.sin(a) * rng.uniform(0.56, 0.97)
        width = rng.uniform(0.78, 1.73)
        w = (
            y * width * (1 + 0.23 * np.sin(a + phase))
            + u * rng.uniform(-0.46, 0.46)
            + 0.17 * np.cos(2 * a + phase)
        )
        if not whole:
            w += 0.15 * x
        q = np.stack([u, v, w], -1)
        rad = rng.uniform(0.48, 0.735) if whole else rng.uniform(0.42, 0.62)
        return q, rad, rad, 32.0 * s * (rad / 0.61) ** 1.6 * (width / 1.24) * arc
    if kind == SESAME:
        q = np.stack([x * 0.71, y * (0.80 - x * 0.079), 0.11 - 0.075 * x * x], -1)
        return s * q, 0.42 * s, 0.395 * s, 2.9 * s**3
    if kind == CHILI:
        u = x * s * 0.84 + rng.uniform(-0.31, 0.31) * y
        v = (
            y
            * rng.uniform(0.52, 0.89)
            * (1 - 0.055 * x * x + rng.uniform(-0.17, 0.17) * x)
        )
        u += rng.uniform(-0.16, 0.16, x.shape)
        v += rng.uniform(-0.12, 0.12, y.shape)
        w = rng.uniform(-0.08, 0.11) * x * x + 0.066 * x * y
        return np.stack([u, v, w], -1), 0.46, 0.19, 4.3 * s
    # Folded across the midrib, tapered and notched at the lobes.
    u = x * s * 1.04 + 0.058 * y * y
    v = y * (1.0 - 0.04 * x * x) * np.array([0.41, 1.1, 0.64, 1.14, 0.78, 1.16, 0.61])
    v *= rng.uniform(0.74, 1.16, (1, nx))
    u += rng.uniform(-0.14, 0.14, x.shape)
    w = (0.13 * np.abs(v) + 0.092 * u * v + 0.07 * u * u) * rng.uniform(-1.3, 1.3)
    return np.stack([u, v, w], -1), 0.555, 0.125, 7.8 * s


def topology(k, start):
    ny, nx = SHAPES[k]
    loop = k == ONION
    for y in range(ny):
        for x in range(nx):
            i = start + y * nx + x
            for dx, dy, w in [
                (1, 0, 1.0),
                (0, 1, 1.0),
                (1, 1, 0.52),
                (-1, 1, 0.52),
                (2, 0, 0.28),
                (0, 2, 0.28),
            ]:
                if y + dy < ny and (loop or 0 <= x + dx < nx):
                    yield i, start + (y + dy) * nx + (x + dx) % nx, w
            if loop or (k == CURL and x + 4 < nx):
                # Longer chords supply the bending stiffness of a cut tube.
                yield i, start + y * nx + (x + 4) % nx, 0.064


def faces(k, start=0):
    ny, nx = SHAPES[k]
    a = np.arange(nx * ny).reshape(ny, nx) + start
    if k == ONION:
        a = np.c_[a, a[:, 0]]
    i, j, k, l = [v.ravel() for v in (a[:-1, :-1], a[:-1, 1:], a[1:, 1:], a[1:, :-1])]
    return np.vstack([np.c_[i, j, k], np.c_[i, k, l]])


def pack(bounds, rng):
    # Fit separated bounding spheres into a real hemispherical ladle.
    p = np.zeros((len(bounds), 3))
    placed = []
    for i in np.argsort(-bounds):
        r = bounds[i]
        for _ in range(100):
            a = rng.uniform([-23, -23, -24], [23, 23, 11], (180, 3))
            a = a[np.linalg.norm(a, axis=1) < 24.9 - r]
            if placed:
                d = np.linalg.norm(a[:, None] - p[placed], axis=2)
                a = a[(d > r + bounds[placed] + 0.08).all(1)]
            if len(a):
                p[i] = a[0]
                placed.append(i)
                break
        else:
            raise ValueError("Portion exceeds ladle capacity")
    return p


class Cuttings:
    def __init__(self):
        rng = np.random.default_rng(173)
        self.kind = np.repeat(np.arange(5), [38, 54, 23, 23, 20])
        self.start = np.cumsum([0] + [np.prod(SHAPES[k]) for k in self.kind])
        self.owner = np.repeat(np.arange(len(self.kind)), np.diff(self.start))
        self.sizes = np.diff(self.start)
        pieces = []
        edges = []
        tri = []
        data = []
        bounds = []
        for j, k in enumerate(self.kind):
            q, rad, skin, mass = patch(k, rng)
            q = q.reshape(-1, 3)
            q -= q.mean(0)
            q = q @ Rotation.random(random_state=rng).as_matrix()
            pieces.append(q)
            bounds.append(np.linalg.norm(q, axis=1).max() + rad)
            data.extend([[rad * M, skin * M, mass * 1e-6 / len(q)]] * len(q))
            edges.extend(topology(k, self.start[j]))
            tri.append(faces(k, self.start[j]))
        self.rest = np.vstack(pieces) * M
        pos = pack(np.array(bounds), rng) * M
        self.x = S0[:3] * M + (self.rest + pos[self.owner]) @ pose(S0).T
        self.rad, self.skin, self.mass = np.array(data).T
        self.tri = np.vstack(tri).astype(np.int32)
        i, j, w = np.array(edges).T
        i, j = i.astype(int), j.astype(int)
        self.edges = np.c_[i, j]
        self.length = np.linalg.norm(self.x[i] - self.x[j], axis=1)
        # Each strip has the same mass per sample. Scale stiffness with
        # sample mass to set distinct axial response times for each tissue.
        omega = np.array([6950, 11200, 6900, 5100, 5500])[self.kind[self.owner[i]]]
        stiffness = self.mass[i] * omega**2 * w
        loss = np.array([0.47, 0.21, 0.28, 0.26, 0.41])[self.kind[self.owner[i]]]
        viscosity = self.mass[i] * omega * loss * np.sqrt(w)
        ids = np.r_[i, j]
        order = np.argsort(ids, kind="stable")
        self.offsets = np.r_[0, np.cumsum(np.bincount(ids))]
        self.other = np.r_[j, i][order]
        self.bonds = np.tile(np.c_[self.length, stiffness, viscosity], (2, 1))[order]

    def centers(self, x):
        return np.add.reduceat(x, self.start[:-1], axis=-2) / self.sizes[:, None]
