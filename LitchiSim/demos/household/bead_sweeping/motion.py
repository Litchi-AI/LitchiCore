"""End-effector waypoints and torque-limited control for the FR3 pair."""

import mujoco as mj
import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator

from demos.industrial.insole_trimming import geometry as g

from .scene import GRASP, MM, PICK

END = 8.6


def path(model, side, control):
    a, b = -0.74, 0.46
    if not side:
        x = GRASP
        if control == "open-left":
            b = a
        points = [
            [0, x, 0, 80, a, 0],
            [0.5, x, 0, 15, a, 0],
            [0.58, x, 0, 15, a, 0],
            [0.89, x, 0, 15, b, 0],
            [1.23, x, 0, 15.44, b, 0.024],
            [6.14, x, 0, 15.44, b, 0.024],
            [6.48, x, 0, 22, b, -0.021],
            [7.34, x + 16, -8, 90, b, -0.118],
            [END, x + 16, -8, 90, b, -0.118],
        ]
    else:
        high = 15 if control == "high" else 0
        z = 39
        points = [
            [0, PICK, 0, 115, a, 0],
            [0.5, PICK, 0, z, a, 0],
            [0.57, PICK, 0, z, a, 0],
            [0.86, PICK, 0, z, b, 0],
            [0.94, PICK, 0, z, b, 0],
            [1.24, PICK, 23, z + 28, b, 0.05],
        ]
        for t, y in [(1.64, 1), (4.1, -1)]:
            for dt, x, h in [
                (0, 171, 0.55),
                (0.24, 145, 0.34),
                (0.85, 16, 0.78),
                (1.01, -11, 3.05),
                (1.20, -41, 3.9),
                (1.39, -62, 3.6),
                (1.47, -62, 4),
                (1.73, -40, 43),
            ]:
                # The far stroke gathers toward the centre without sending
                # the near edge of the scatter out of reach.
                angle = 0.098 if y == 1 else -0.147
                offset = (25 if y == 1 else -17) + angle * (x + 62)
                points.append([t + dt, x, offset, z + h + high, b, angle])
            if t == 1.64:
                points.extend(
                    [
                        [3.68, 54, -3, z + 59 + high, b, 0],
                        [3.96, 160, -48, z + 27 + high, b, -0.137],
                    ]
                )
        points.extend(
            [
                [6.17, 64, -32, z + 61, b, -0.067],
                [6.52, 172, -39, z + 34, b, 0],
                [6.82, PICK, -39, z, b, 0],
                [6.92, PICK, -39, z, b, 0],
                [7.2, PICK, -39, z, a, 0],
                [7.3, PICK, -39, z, a, 0],
                [END, PICK + 21, -49, 129, a, 0],
            ]
        )
    points = np.array(points)
    times = np.arange(0, END + 0.001, 0.05)
    samples = PchipInterpolator(points[:, 0], points[:, 1:])(times)
    ik = g.IK(model, side)
    q = None
    targets = []
    for x, y, z, k, angle in samples:
        q = ik.solve(np.array([x, y, z]) * MM, g.rot("z" if side else "y", angle), q)
        targets.append(np.r_[q, g.GRIP + k * (g.SHUT - g.GRIP)])
    return CubicSpline(times, targets, axis=0)


class Drive:
    arm = np.r_[0:7, 29:36]
    finger = np.r_[7:29, 36:58]
    arm_limit = np.tile([87] * 4 + [12] * 3, 2)
    gains = np.tile([42, 44, 28, 17, 16] + [20, 14, 10, 8] * 3 + [9, 20, 14, 10, 8], 2)

    def __init__(self, m, t, control):
        l, r = path(m, 0, control), path(m, 1, control)
        self.pos, self.vel, self.acc = [np.hstack([l(t, j), r(t, j)]) for j in range(3)]
        self.kd = 1.5 * np.sqrt(self.gains * m.dof_armature[self.finger])
        self.forces = np.empty(m.nv)
        self.qdd = np.zeros(m.nv)

    def apply(self, m, d, i):
        arm, finger = self.arm, self.finger
        err = self.pos[i] - d.qpos[:58]
        ed = self.vel[i] - d.qvel[:58]
        self.qdd[arm] = self.acc[i, arm] + 6400 * err[arm] + 145 * ed[arm]
        mj.mj_mulM(m, d, self.forces, self.qdd)
        d.qfrc_applied[arm] = np.clip(
            self.forces[arm] + d.qfrc_bias[arm] + d.qvel[arm],
            -self.arm_limit,
            self.arm_limit,
        )
        d.qfrc_applied[finger] = np.clip(
            self.gains * err[finger] + self.kd * ed[finger] + d.qfrc_bias[finger],
            -1.2,
            1.2,
        )
