"""CUDA torque servos and pressure-activated wet pigment transfer."""

import numpy as np
import warp as wp

from litchisim.engine.robot.panda_pair import tick
from litchisim.engine.robot.panda_precision import PrecisionDrive

from .model import CELL, COLS, CR, DT, LEAF, ROWS, SR, build, stencil
from .motion import CLOSED, OPEN, plan


@wp.kernel
def transfer(
    image: wp.array3d[float],
    samples: wp.array[wp.vec3],
    starts: wp.array[int],
    acquired: wp.array2d[float],
    load: wp.array2d[float],
    bodies: wp.array2d[wp.vec3],
    tool: int,
    axes: wp.array2d[wp.mat33],
    geom: wp.array2d[wp.vec3],
    first: int,
    ink: wp.array[float],
    reservoir: wp.array2d[float],
    dose: wp.array2d[float],
    center: wp.array2d[wp.vec3],
    impulse: wp.array2d[float],
    peak: wp.array2d[float],
):
    e, j = wp.tid()
    pad = load[e, j + 3]
    paper = load[e, j + 10]
    impulse[e, j] += DT * pad
    impulse[e, j + 7] += DT * paper
    wet = reservoir[e, j]
    pickup = (ink[e] - wet) * (1.0 - wp.exp(-DT * pad * 5.2))
    acquired[e, j] += pickup
    wet += pickup
    deposited = wet * (1.0 - wp.exp(-DT * paper * 4.2))
    reservoir[e, j] = wet - deposited
    if deposited > 0.0:
        total = dose[e, j] + deposited
        center[e, j] += (geom[e, first + j] - center[e, j]) * (deposited / total)
        dose[e, j] = total
        # Splat this tick's transferred pigment at the actual stamp pose.
        # A sliding impression leaves pigment behind at every contact.
        d = deposited / float(starts[j + 1] - starts[j])
        for l in range(starts[j], starts[j + 1]):
            p = geom[e, first + j] + axes[e, tool] * samples[l]
            dx = p[0] - wp.static(float(LEAF[0]))
            dy = p[1] - wp.static(float(LEAF[1]))
            x = (dx * wp.static(CR) + dy * wp.static(SR)) / CELL + wp.static(
                (COLS - 1) * 0.5
            )
            y = (-dx * wp.static(SR) + dy * wp.static(CR)) / CELL + wp.static(
                (ROWS - 1) * 0.5
            )
            u = int(wp.floor(x))
            v = int(wp.floor(y))
            for k in range(4):
                a = u + k % 2
                b = v + k // 2
                if a >= 0 and b >= 0 and a < COLS and b < ROWS:
                    weight = (1.0 - wp.abs(x - float(a))) * (1.0 - wp.abs(y - float(b)))
                    wp.atomic_add(image, e, b, a, d * weight)
    if j == 0:
        if wp.min(load[e, 0], load[e, 1] + load[e, 2]) > 0.15:
            peak[e, 4] = wp.max(peak[e, 4], bodies[e, tool][2])
        up = wp.mul(axes[e, tool], wp.vec3(0.0, 0.0, 1.0))
        peak[e, 5] = wp.max(peak[e, 5], 1.0 - up[2])
        f = 0.0
        g = 0.0
        for i in range(7):
            f += load[e, 3 + i]
            g += load[e, 10 + i]
        peak[e, 6] = wp.max(peak[e, 6], f)
        peak[e, 7] = wp.max(peak[e, 7], g)
        peak[e, 8] = wp.max(peak[e, 8], load[e, 0] + load[e, 1] + load[e, 2])


def classes(m):
    groups = np.full((m.ngeom, m.ngeom), -1, np.int32)

    def mark(a, b, n):
        i = m.geom(a).id
        j = m.geom(b).id
        groups[i, j] = groups[j, i] = n

    for i in range(7):
        k = f"relief_{i}"
        mark(k, "red_pad", 3 + i)
        mark(k, "paper", 10 + i)
        mark(k, "tray", 17)
        mark(k, "table", 18)
    for i, key in enumerate(("thumb", "index_finger", "middle_finger")):
        mark(f"skin_r_{key}_distal", "woodblock", i)
    return groups


class Station(PrecisionDrive):
    def __init__(self, n, seconds, ink=1.0, spread=False, seed=179, **params):
        self.m, self.art, speeds = build()
        m = self.m
        ref = plan(m, seconds, **params)
        self.tool = m.body("stamp").id
        self.first = m.geom("relief_0").id
        offsets = None
        if spread:
            offsets = np.zeros((n, 2))
            offsets[1:] = np.random.default_rng(seed).uniform(
                -0.00035, 0.00035, (n - 1, 2)
            )
        self.init_drive(
            n, ref, OPEN, OPEN, CLOSED, speeds, classes(m), 19, 9, offsets=offsets
        )
        self.ink = wp.full(n, float(ink), dtype=float)
        samples, starts = stencil()
        self.samples = wp.array(samples, dtype=wp.vec3)
        self.starts = wp.array(starts, dtype=int)
        self.image = wp.zeros((n, ROWS, COLS), dtype=float)
        self.acquired = wp.zeros((n, 7), dtype=float)
        self.reservoir = wp.zeros((n, 7), dtype=float)
        self.dose = wp.zeros_like(self.reservoir)
        self.center = wp.zeros((n, 7), dtype=wp.vec3)
        self.impulse = wp.zeros((n, 14), dtype=float)
        self.reset()

    def reset(self):
        self.reset_drive()
        for field in (
            self.image,
            self.acquired,
            self.reservoir,
            self.dose,
            self.center,
            self.impulse,
        ):
            field.zero_()

    def enqueue(self):
        a = self.arm
        d = a.data
        self.drive()
        wp.launch(
            transfer,
            (self.n, 7),
            [
                self.image,
                self.samples,
                self.starts,
                self.acquired,
                self.load,
                d.xpos,
                self.tool,
                d.xmat,
                d.geom_xpos,
                self.first,
                self.ink,
                self.reservoir,
                self.dose,
                self.center,
                self.impulse,
                self.peak,
            ],
        )
        wp.launch(tick, 1, [self.i])
        a.check_step()

    def step(self):
        self.arm.step(self.enqueue)
