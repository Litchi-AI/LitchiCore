"""Nominal stem poses for the hands. Only the robot joints receive effort."""

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator

from demos.household.bead_sweeping.motion import Drive
from demos.industrial.insole_trimming import geometry as g

from .scene import START, VASE, M

END = 7.8
OPEN = 0.10
HOLD = 2.257
LOWER = 60.0
UPPER = 223.0
Q = (
    [1.351, 0.653, -0.694, -2.582, -1.703, 1.97, 0.811],
    [-0.382, 0.472, 0.092, -2.019, 1.848, 1.825, 1.394],
)


def keys(s, case):
    x, y, h = START
    if not s:
        z = h + LOWER
        return [
            [0, x, y, z, 2.188, 0, 0],
            [0.025, x, y, z, HOLD, 0, 0],
            [1.11, x, y, z, HOLD, 0, 0],
            [1.43, x, y, z, OPEN, 0, 0],
            [1.53, x, y, z, OPEN, 0, 0],
            [2.18, x - 124, y - 9, z + 12, OPEN, 0, 0],
            [3, x - 148, y - 18, 83, 0.86, 0, 0],
            [END, x - 148, y - 18, 83, 0.86, 0, 0],
        ]
    z = h + UPPER
    closed = OPEN if case == "open" else HOLD
    grip = OPEN if case == "drop" else closed
    a, b, _ = VASE
    b -= 84 if case == "miss" else 0
    return [
        [0, x + 123, y - 50, z + 15, 0.64, 0, 0],
        [0.26, x + 62, y - 25, z, OPEN, 0, 0],
        [0.69, x, y, z, OPEN, 0, 0],
        [0.75, x, y, z, OPEN, 0, 0],
        [1.01, x, y, z, closed, 0, 0],
        [1.57, x, y, z, closed, 0, 0],
        [2.15, x + 16, y + 6, 393, closed, 0.01, 0],
        [2.53, x + 46, y + 28, 454, closed, 0.03, 0],
        [3.12, a - 24, b - 52, 471, grip, 0.05, 0],
        [3.71, a + 14, b - 14, 441, grip, 0.032, 0.019],
        [4.06, a + 16, b - 13, 414, grip, 0.042, 0.017],
        [4.62, a + 21, b - 13, 341, grip, 0.096, 0.044],
        [5.16, a + 22, b - 24, 265, grip, 0.153, 0.12],
        [5.62, a + 21, b - 33, 233.8, grip, 0.16, 0.21],
        [5.76, a + 21, b - 33, 233.8, grip, 0.16, 0.21],
        [5.96, a + 27, b - 41, 231, OPEN, 0.16, 0.21],
        [6.42, a + 112, b - 80, 221, OPEN, 0.17, 0.13],
        [7.09, VASE[0] + 195, VASE[1] - 115, 166, 0.88, 0.10, 0],
        [END, VASE[0] + 211, VASE[1] - 150, 144, 1.02, 0.02, 0],
    ]


def path(m, s, case):
    rows = np.array(keys(s, case))
    if case == "idle":
        # Finish closing the left fingers. Stay at the initial wrist poses.
        rows[1:, 1:] = rows[0 if s else 1, 1:]
    ts = np.arange(0, END + 0.001, 0.05)
    ik = g.IK(m, s)
    out = []
    q = Q[s]
    for x, y, z, k, tx, ty in PchipInterpolator(rows[:, 0], rows[:, 1:])(ts):
        lean = g.rot("x", ty) @ g.rot("y", tx)
        lean = lean @ g.rot("z", -0.38 if s else 0)
        orient = (
            lean
            @ g.rot("z", 0 if s else np.pi)
            @ g.rot("y", np.pi / 2)
            @ g.rot("z", np.pi / 2 if s else np.pi)
        )
        p = np.array([x, y, z]) - lean @ np.array([5.25, -0.29, 0]) * (1 if s else -1)
        q = ik.solve(p * M, orient, np.array(q))
        out.append(np.r_[q, g.GRIP + k * (g.SHUT - g.GRIP)])
    return CubicSpline(ts, out, axis=0)


class Effort(Drive):
    def __init__(self, m, t, case):
        a, b = [path(m, s, case) for s in [0, 1]]
        self.pos, self.vel, self.acc = [np.hstack([a(t, j), b(t, j)]) for j in range(3)]
        self.kd = 1.5 * np.sqrt(self.gains * m.dof_armature[self.finger])
        self.forces = np.zeros(m.nv)
        self.qdd = np.zeros(m.nv)
