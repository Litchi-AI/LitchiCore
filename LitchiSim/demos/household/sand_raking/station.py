"""Measured opposed grip and six-axis granular reaction at each solver tick."""

import numpy as np
import warp as wp
from litchisim.engine.robot.panda_pair import tick

from litchisim.engine.backend.custom.granular_bed import GranularBed
from litchisim.engine.robot.panda_precision import PrecisionDrive

from .model import (
    CLOSED,
    DT,
    FLOOR,
    OPEN,
    RADIUS,
    SEATED,
    STONES,
    TEETH,
    TOOL,
    TOP,
    build,
    plan,
)

DX = 0.0015
SIZE = 156


def tray():
    y, x = (np.indices((SIZE, SIZE)) - (SIZE - 1) * 0.5) * DX
    inside = x * x + y * y <= RADIUS**2
    for a, b, r in STONES:
        inside &= (x - a) ** 2 + (y - b) ** 2 >= r * r
    # A pre-combed concentric field, below the dry angle of repose.
    profile = 0.00043 * np.cos(2.0 * np.pi * np.hypot(x, y) / 0.009)
    return np.where(inside, TOP - FLOOR + profile, -1.0)


def classes(m):
    groups = np.full((m.ngeom, m.ngeom), -1, np.int32)
    a = m.geom("shaft").id
    for j, name in enumerate(
        ("thumb", "index_finger", "middle_finger", "ring_finger", "pinky")
    ):
        i = m.geom(f"skin_r_{name}_distal").id
        groups[i, a] = groups[a, i] = j
    return groups


@wp.kernel
def track(
    load: wp.array2d[float],
    wrench: wp.array2d[float],
    poses: wp.array2d[wp.vec3],
    first: int,
    travel: wp.array2d[float],
    peak: wp.array2d[float],
):
    e = wp.tid()
    p = poses[e, first + 2]
    pinch = wp.min(load[e, 0], load[e, 1] + load[e, 2] + load[e, 3] + load[e, 4])
    f = wrench[e, 2]
    wp.atomic_max(peak, e, 4, f)
    wp.atomic_max(peak, e, 5, pinch)
    if f > 0.004:
        if pinch > 0.3:
            dx = wp.clamp(p[0] - travel[e, 0], 0.0, 0.0006)
            travel[e, 1 + int(p[1] < 0.0)] += dx
            travel[e, 3] += f * DT
        else:
            peak[e, 6] += DT
    travel[e, 0] = p[0]
    travel[e, 4] = p[2] - 0.005


class Station(PrecisionDrive):
    def __init__(self, n, seconds, spread=False, seed=6, **params):
        self.m, self.art, speeds = build()
        m = self.m
        self.tool = m.body("rake").id
        ref = plan(m, seconds, **params)
        offsets = None
        if spread:
            offsets = np.zeros((n, 2))
            offsets[1:] = np.random.default_rng(seed).uniform(
                -0.00015, 0.00015, (n - 1, 2)
            )
        self.init_drive(
            n,
            ref,
            SEATED,
            OPEN,
            CLOSED,
            speeds,
            classes(m),
            5,
            7,
            contacts=28,
            rows=120,
            offsets=offsets,
        )
        self.com = wp.vec3(*m.body_ipos[self.tool])
        samples = np.column_stack((np.zeros(5), TEETH, np.zeros(5))) - TOOL
        self.sand = GranularBed(n, tray(), DX, FLOOR, samples, 0.0015)
        self.travel = wp.zeros((n, 5), dtype=float)
        self.first = m.geom("tine0").id
        self.reset()

    def reset(self):
        self.reset_drive()
        self.sand.reset()
        self.travel.zero_()

    def enqueue(self):
        self.sand.contact(self.arm.data, self.tool, 27, 27, self.com, DT)
        self.drive()
        wp.launch(
            track,
            self.n,
            [
                self.load,
                self.sand.wrench,
                self.arm.data.geom_xpos,
                self.first,
                self.travel,
                self.peak,
            ],
        )
        wp.launch(tick, 1, [self.i])
        self.arm.check_step()

    def step(self):
        self.arm.step(self.enqueue)
        if self.arm.steps % 10 == 0:
            self.sand.relax()
