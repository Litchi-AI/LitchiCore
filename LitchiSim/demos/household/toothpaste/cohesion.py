"""A finite-range pair potential adds cohesion only between paste samples."""

import numpy as np
import warp as wp

from .paste import DENSITY


@wp.kernel(enable_backward=False)
def saturation(
    grid: wp.uint64,
    radius: float,
    weight: float,
    tick: wp.array(dtype=int),
    count: wp.array(dtype=int),
    pos: wp.array(dtype=wp.vec3),
    free: wp.array(dtype=float),
):
    i = wp.tid()
    active = count[tick[0] + 1]
    if i >= active:
        return
    x = pos[i]
    volume_fraction = wp.float32(0.0)
    for j in wp.hash_grid_query(grid, x, radius, 1):
        if j < active and j != i:
            r = pos[j] - x
            w = wp.max(0.0, 1.0 - wp.dot(r, r) / (radius * radius))
            volume_fraction += w * w * w * weight
    free[i] = wp.exp(-volume_fraction / 0.22)


@wp.kernel(enable_backward=False)
def interact(
    grid: wp.uint64,
    radius: float,
    scale: float,
    tick: wp.array(dtype=int),
    count: wp.array(dtype=int),
    pos: wp.array(dtype=wp.vec3),
    vel: wp.array(dtype=wp.vec3),
    free: wp.array(dtype=float),
):
    i = wp.tid()
    active = count[tick[0] + 1]
    if i >= active:
        return
    a = wp.vec3(0.0)
    x = pos[i]
    for j in wp.hash_grid_query(grid, x, radius, 1):
        if j < active and j != i:
            r = pos[j] - x
            w = wp.max(0.0, 1.0 - wp.dot(r, r) / (radius * radius))
            a += (0.5 * (free[i] + free[j]) * w * w) * r
    vel[i] += scale * a


class Cohesion:
    def __init__(self, volume, gamma, radius):
        self.radius = radius
        # Use the pair energy scale for cleaving a uniform half space.
        # Bond energy saturates with local packing. Its derivative is
        # exp(-phi/0.22), symmetrised at the two endpoints.
        self.weight = volume / (64 * np.pi / 315 * radius**3 - volume)
        self.free = None
        amplitude = 80.0 * gamma * volume**2 / (np.pi * radius**4)
        self.factor = 6 * amplitude / (DENSITY * volume * radius**2)
        self.grid = wp.HashGrid(32, 32, 32)

    def apply(self, tools, state, dt):
        pos = state.particle_q
        self.grid.build(pos, self.radius, tools.model.particle_flags)
        if self.free is None:
            self.free = wp.zeros(len(pos), dtype=float)
        wp.launch(
            saturation,
            len(pos),
            inputs=[
                self.grid.id,
                self.radius,
                self.weight,
                tools.tick,
                tools.count,
                pos,
                self.free,
            ],
        )
        wp.launch(
            interact,
            len(pos),
            inputs=[
                self.grid.id,
                self.radius,
                dt * self.factor,
                tools.tick,
                tools.count,
                pos,
                state.particle_qd,
                self.free,
            ],
        )
