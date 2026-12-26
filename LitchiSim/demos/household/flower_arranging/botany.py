"""Rest surfaces shared by contact patches and replay, in stem-local millimetres."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from demos.industrial.insole_trimming import geometry as g


@dataclass(frozen=True)
class Blade:
    name: str
    section: int
    grid: np.ndarray
    color: int
    count: int
    branch: np.ndarray | None = None

    @property
    def rows(self):
        return np.linspace(0, len(self.grid) - 1, self.count + 1).astype(int)

    @property
    def centres(self):
        return self.grid[self.rows, self.grid.shape[1] // 2]

    @property
    def kind(self):
        return self.name.split("_", 1)[0].rstrip("0123456789")


@lru_cache(maxsize=6)
def organs(j, step):
    return tuple(blossom(j, step)) + tuple(foliage(j, step))


def blossom(j, step):
    rng = np.random.default_rng(133 + j)
    origin = np.array([0.0, 0.0, step + 13.0])
    # Layers spiral out from a tight centre. Each surface curves back over the rim.
    t, u = np.mgrid[0:1:22j, -1:1:27j]
    roll = rng.random() * 3
    for layer, (number, rad, high, arc, flare) in enumerate(
        [
            (4, 3.6, 24, 1.62, 0.2),
            (5, 7.6, 25.5, 1.12, 0.6),
            (5, 12.3, 26.4, 1.07, 1.7),
            (6, 17.5, 25.2, 0.92, 3.1),
            (6, 22.5, 21.5, 0.84, 6.3),
            (6, 26.3, 14.4, 0.81, 9.5),
        ]
    ):
        roll += 2.4
        for k in range(number):
            phase = roll + 2 * np.pi * k / number + rng.normal(0, 0.08)
            a = (
                phase
                + arc * (0.68 + 0.53 * np.sin(2.34 * t)) * u
                + 0.47 * t * (1 - 0.11 * layer)
            )
            h = high + rng.normal(0, 1.6)
            rim = (1 + 0.21 * np.cos(4 * u + phase)) * (0.55 + 0.45 * np.cos(1.85 * u))
            wave = (
                0.75 * np.sin(7 * u + phase)
                + 0.31 * np.sin(13 * u + phase)
                + 0.1 * np.cos(29 * u)
            )
            z = (
                -27
                + (h + 27) * t
                - (4 + layer) * u**4 * t**2
                - 1.55 * flare * rim * t**11
                + wave * t**5
            )
            z += rng.normal(0, 2.1) * u * t + 1.15 * np.sin(5 * u + k) * t**3
            r = 2.3 + (rad - 2.3) * np.sin(t * 1.94) ** 0.92 + flare * rim * t**7
            r += (
                (0.24 + rad * 0.115) * u + 0.55 * np.sin(3.6 * u + phase) + 0.24 * wave
            ) * t
            x = r * np.cos(a)
            y = r * np.sin(a)
            pts = np.stack((x, y, z), axis=-1) + origin
            yield Blade(
                f"petal{j}_{layer}_{k}", 9, pts, max(0, layer - (k % 4 == 2)), 3
            )
    for k in range(5):
        a = k * 2 * np.pi / 5 + 0.4 + j + 0.25 * t + 0.54 * u * (1 - t) ** 0.72
        r = 6 + 18 * t + 5 * t**4
        z = step - 17 + 28 * t - 13 * t**4 + 2 * u * u
        yield Blade(
            f"sepal{j}_{k}",
            9,
            np.stack([r * np.cos(a), r * np.sin(a), z], axis=-1),
            k % 4,
            3,
        )


def leaf(base, azimuth, length, pitch, roll):
    frame = g.rot("z", azimuth) @ g.rot("y", -pitch) @ g.rot("x", roll)

    def surface(t, u):
        x = length * t
        w = 0.256 * length * np.sin(t * np.pi) ** 0.86 * (1.12 - 0.31 * t)
        width = w * (0.95 + 0.05 * np.sin(27 * np.pi * t))
        z = (
            length * (0.078 * np.sin(np.pi * t) - 0.13 * t**3)
            + 0.24 * w * abs(u) ** 1.38
            + 0.32 * u * np.sin(15 * t)
        )
        return np.stack(np.broadcast_arrays(x, width * u, z), axis=-1) @ frame.T + base

    t, u = np.mgrid[0.001:0.999:49j, -1:1:15j]
    return surface(t, u)


def foliage(j, step):
    for slot, (index, angle, length, pitch, roll) in enumerate(
        [
            [(8, 3.27, 59, 0.30, 0.18), (8, 1.21, 69, 0.24, -0.23)],
            [
                (7, 3.14, 62, 0.22, 0.72),
                (8, 4.3, 44, 0.43, 0.34),
                (6, 2.12, 55, 0.30, -0.4),
            ],
            [
                (7, 0.58, 61, 0.36, -0.78),
                (8, 2.15, 58, 0.24, 0.32),
                (6, 1.42, 56, 0.29, -0.32),
            ],
        ][j]
    ):
        axis = np.array([np.cos(angle), np.sin(angle), 0])
        base = np.array([0, 0, 0.39 * step])
        positions = np.stack(
            [base, base + axis * 6 + [0, 0, 7], base + axis * 20 + [0, 0, 13]]
        )
        yield Blade(
            f"leaf{j}_{slot}_0",
            index,
            leaf(positions[-1], angle, length, pitch, roll),
            (index + j) % 4,
            4,
            positions,
        )
        if index == 7 or (index == 8 and angle > 3):
            yield Blade(
                f"leaf{j}_{slot}_1",
                index,
                leaf(positions[1], angle + 0.87, length * 0.62, 0.48, -0.36),
                (index + 2) % 4,
                4,
            )
