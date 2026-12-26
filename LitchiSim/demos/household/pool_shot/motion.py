"""Joint-space control of a sliding open bridge and rear power grip."""

import numpy as np
from scipy.interpolate import CubicSpline

from demos.household.bead_sweeping.motion import Drive
from demos.industrial.drive_nail.motion import ADD, BACK, HOLD
from demos.industrial.insole_trimming import geometry as g

from .scene import PITCH, REAR, M, basis, nose

OPEN = np.r_[
    [-0.14, 0.25, -0.17, 0.23, 0.08],
    0.26,
    -0.06,
    0.39,
    0.21,
    0.28,
    0,
    0.42,
    0.24,
    0.33,
    0.09,
    0.43,
    0.23,
    0.08,
    0.32,
    0.18,
    0.48,
    0.24,
]


def poseL(angle=0, pitch=PITCH, offset=0, lx=-620, dy=0, dz=0):
    A = basis(angle, pitch)
    wrist = M * (nose(angle, pitch, offset) + A @ [lx, 96.52 + dy, -40.79 + dz])
    R = A @ g.rot("z", -0.32) @ g.rot("y", np.pi / 2 - 0.22) @ g.rot("z", -0.05)
    U = R @ g.rot("y", 0.9) @ np.diag([1, -1, -1]) @ g.rot("z", np.pi / 2)
    return wrist - g.palm(0, np.zeros(3), U)[0], U


def poseR(angle=0, pitch=PITCH, offset=0, dist=0, roll=0, du=0, dv=0):
    A = basis(angle, pitch)
    R = A @ g.rot("x", roll) @ g.rot("y", np.pi / 2)
    wrist = (
        nose(angle, pitch, offset)
        + A[:, 0] * (dist - REAR)
        + R @ [54.85 + du, -11.98 + dv, 0.0]
    )
    return wrist * M, R @ BACK @ HOLD


HANDS = np.array(
    [
        1.412528,
        -0.333929,
        1.075272,
        -0.234382,
        1.668762,
        0.974701,
        -0.000247,
        1.192365,
        1.213988,
        1.06061,
        -0.042588,
        0.913027,
        1.198252,
        0.860003,
        -0.002402,
        1.277364,
        1.117714,
        0.00593,
        0.417426,
        -0.00292,
        1.618992,
        0.590786,
    ]
)
END = 5.6


class Stroke(Drive):
    def __init__(
        self,
        m,
        t,
        angle=0,
        pitch=PITCH,
        offset=0,
        speed=0.72,
        close=0.72,
        hold=False,
        roll=0,
        lx=-620,
    ):
        from scipy.interpolate import PchipInterpolator

        k = 1.75
        times = np.arange(0, 2.86, 0.02)
        rows = np.array(
            [
                [0, 0],
                [0.2, 0],
                [0.56, 39],
                [0.94, -10],
                [1.26, 36],
                [1.67, -35],
                [k, -35],
                [k + 0.115 / speed, 6],
                [k + 0.181 / speed, 70],
                [k + 0.266 / speed, 114],
                [2.43, 114],
                [2.81, 66],
            ]
        )
        move = PchipInterpolator(rows[:, 0], rows[:, 1], extrapolate=False)
        L = g.IK(m, 0).solve(*poseL(angle, pitch, offset, lx))
        arm = g.IK(m, 1)
        q = None
        targets = []
        for s in times:
            distance = 0 if hold else float(move(min(2.81, s)))
            q = arm.solve(
                *poseR(angle, pitch, offset, distance, roll, -0.265094, 0.038115), q
            )
            targets.append(np.r_[L, OPEN, q, HANDS + ADD * close * min(1, s / 0.095)])
        keys = CubicSpline(times, targets, axis=0, bc_type="clamped")
        self.pos, self.vel, self.acc = [
            keys(np.minimum(t, times[-1]), j) for j in range(3)
        ]
        self.acc[t >= times[-1]] = 0.0
        self.kd = 1.5 * np.sqrt(self.gains * m.dof_armature[self.finger])
        self.forces = np.empty(m.nv)
        self.qdd = np.zeros(m.nv)
