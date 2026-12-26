"""Finite ladle inventory and discharge from the measured lowest rim."""

from math import pi, sqrt

import numpy as np

from .station import BR, FILL, M


class Scoop:
    def __init__(self, radius, dt, egg=False):
        self.r = radius
        self.dt = dt
        self.volume = 0.0
        self.area = pi * (BR * M) ** 2
        self.initial = self.area * (FILL - 8) * M
        self.reservoir = self.initial
        self.capacity = (2 * pi / 3) * radius**3
        self.lost = 0.0
        self.max_fill = 0.0
        self.discharged = 0.0
        self.fill_level = FILL * M
        self.heights = np.linspace(0, radius, 513)
        self.volumes = pi * self.heights**2 * (radius - self.heights / 3)
        self.cd = 0.54 if egg else 0.40
        self.prev = None
        self.vel = np.zeros(3)

    def step(self, origin, up, centre, rotation):
        # Resolve the lowest point on the opening, using only its measured
        # normal. The free surface is horizontal in this quasi-static cup.
        r = self.r
        local = rotation.T @ (origin - centre)
        inside = local[0] ** 2 + local[1] ** 2 < (BR * M - r) ** 2
        down = up * up[2]
        down[2] -= 1.0
        slope = np.linalg.norm(down)
        low = down / max(slope, 1.0e-8)
        point = origin + low * r
        if self.prev is not None:
            self.vel += 0.12 * ((origin - self.prev) / self.dt - self.vel)
        self.prev = origin.copy()
        level = self.reservoir / self.area + 0.008
        # To first order a submerged bowl displaces its unfilled volume.
        if inside:
            depth = np.clip(level - local[2] + r, 0.0, r)
            level += (
                max(0.0, pi * depth * depth * (r - depth / 3.0) - self.volume)
                / self.area
            )
        self.fill_level = level
        immersed = inside and local[2] - r * slope < level
        if immersed:
            # Flow over the submerged arc of the rim.
            head = level - local[2] + r * slope
            fraction = min(1.0, head / max(2 * r * slope, 1.0e-6))
            dv = min(
                self.capacity - self.volume,
                self.reservoir,
                self.dt * self.cd * 2 * pi * r * fraction * sqrt(2 * 9.81) * head**1.5,
            )
            self.volume += dv
            self.reservoir -= dv
        self.max_fill = max(self.max_fill, self.volume)
        h = np.interp(self.volume, self.volumes, self.heights)
        head = max(
            0.0, h - r + r * slope - 0.00035
        )  # Small meniscus at the rolled rim.
        if up[2] < 0.0:
            head = max(head, h)
        # Integrate a broad-crested weir law over the effective pouring width.
        width = min(1.72 * r, 2.0 * sqrt(2.0 * r * head))
        flux = self.cd * width * sqrt(2.0 * 9.81) * head**1.5
        dv = 0.0 if immersed else min(flux * self.dt, self.volume)
        self.volume -= dv
        if inside and dv > 0:
            self.reservoir += dv
            dv = 0.0
        self.discharged += dv
        # Material starts at the lip with the local tangential velocity.
        speed = self.vel + low * (0.22 * sqrt(2 * 9.81 * head))
        return np.r_[point, speed, dv], np.array(
            [self.fill_level, self.volume, self.reservoir, self.discharged, h]
        )
