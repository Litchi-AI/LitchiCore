"""Right-hand approach and wrist roll. The tool pose is never commanded."""

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator

from demos.household.bead_sweeping.motion import Drive
from demos.industrial.insole_trimming import geometry as g

from .scene import GRAB, NAIL, START, M, T

END = 6.32
HOLD = g.rot("z", -np.pi / 2) @ g.rot("x", -np.pi / 2)


class Hand(Drive):
    def __init__(self, m, t, *, mode="pull"):
        # Cartesian grasp references in mm. Only the joint controller consumes them.
        k = 1.42 if mode != "open" else -0.28
        y = 0.75 + (28.0 if mode == "miss" else 0.0)
        a = NAIL + 38.0
        z = 2.55
        tilt, pull, finish = -0.05, 0.45, -0.435
        reach = 11.0
        keys = [
            [0, START[0], 0, START[2] - T, 0, 0.858],
            [0.12, START[0], 0, START[2] - T, 0, k],
            [0.32, START[0], 0, START[2] - T, 0, k],
            [0.72, START[0], y, 6.0, -0.03, k],
            [1.12, NAIL + 69, y, 1.0, tilt, k],
            [1.38, NAIL + 62, y, z, tilt, k],
            [1.98, a, y, z, tilt, k],
            [2.32, a, y, -0.14, tilt + 0.02, k],
            [3.20, a, y, -0.60, pull + tilt, k],
            [3.40, a, y, -0.50, pull + tilt, k],
            [3.85, a + 18, y, 43, pull + tilt, k],
            [4.3, a + 98, y, 64.0, 0.04, k],
            [4.90, a + 127, y, 76.0, finish, k],
            [5.13, a + 127, y, 76.0, finish, k],
            [5.64, a + 129, y, 95.0, -0.21, k],
            [6.15, a + 135, y, 103.0, -0.02, k],
            [END, a + 135, y, 103.0, -0.02, k],
        ]
        grid = np.asarray(keys)
        times = np.linspace(0, END, 107)
        rows = PchipInterpolator(grid[:, 0], grid[:, 1:])(times)
        arm = g.IK(m, 1)
        left = g.IK(m, 0).solve([-0.393, 0.021, 0.145], np.eye(3))
        path = []
        q = None
        for i, (px, py, h, angle, c) in enumerate(rows):
            b = max(0, angle - tilt)
            R = g.rot("y", angle)
            p = np.array([px + reach * b, py, T + h + reach * (1.0 - np.cos(b))])
            p += R @ np.array([-3.0, 0.0, GRAB])
            try:
                q = arm.solve(p * M, R @ HOLD, q)
            except RuntimeError as e:
                raise RuntimeError(f"knot {i} at {p} {angle}") from e
            path.append(np.r_[left, g.GRIP, q, g.GRIP + c * (g.SHUT - g.GRIP)])
        spl = CubicSpline(times, path, axis=0, bc_type="clamped")
        freeze = 2.32 if mode == "stop" else END
        self.pos, self.vel, self.acc = [spl(np.minimum(t, freeze), j) for j in range(3)]
        self.vel[t > freeze] = self.acc[t > freeze] = 0.0
        self.kd = 1.5 * np.sqrt(self.gains * m.dof_armature[self.finger])
        self.forces = np.empty(m.nv)
        self.qdd = np.zeros(m.nv)
