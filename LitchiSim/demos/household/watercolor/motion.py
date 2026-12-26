"""Effort drive. Waypoints refer to the unbent brush tip in a nominal grasp."""

import mujoco as mj
import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator

from demos.household.bead_sweeping.motion import Drive
from demos.industrial.insole_trimming import geometry as g

from .scene import OFFSET, R0, ROSE, START, TIP, TRAY, WELLS, M

END = 7.20
CLOSE = 1.991
INITIAL = 1.884


def targets(control):
    x, y, z = TRAY + WELLS[ROSE if control != "violet" else 4]
    # Bending moves the wet footprint toward the point of the brush.
    x -= 2.5
    pick = z - 3.9 + (10.0 if control == "miss" else 0)
    press = -3.7 + (9 if control == "high" else 2 if control == "light" else 0)
    return [
        [0, *START],
        [0.26, *START],
        [0.82, x - 5.0, 70.0, 45.0],
        [1.06, x - 1, y, 21.0],
        [1.27, x - 1, y, pick],
        [1.42, x, y + 1.65, pick - 0.45],
        [1.60, x + 1.7, y, pick],
        [1.77, x, y - 1.7, pick],
        [1.92, x - 1, y, pick],
        [2.16, x, y, 30],
        [2.45, 77, 48, 39],
        [2.83, 64, -8, 13],
        [3.06, 62, -9, press + 1.9],
        [3.24, 63, -6.5, press + 0.25],
        [3.40, 66.5, -7, press + 0.25],
        [3.55, 67, -10, press + 0.45],
        [3.7, 64, -11.5, press + 0.95],
        [3.84, 62, -9.5, press + 2.45],
        [4.05, 60, -11, 10],
        [4.33, 35, -29, 13],
        [4.63, 30, -33, press + 2.6],
        [4.88, 33, -33, press + 0.5],
        [5.31, 45, -33.5, press],
        [5.68, 57, -38, press + 0.75],
        [6.01, 67, -42, press + 1.8],
        [6.2, 75, -42, press + 3.8],
        [6.36, 81, -41, press + 10],
        [6.91, 119, -26, 48],
        [END, 126, -22, 49],
    ]


def path(m, side, control, rows):
    end = rows[-1, 0]
    times = np.arange(0, end + 0.001, 0.05)
    if side:
        pose = PchipInterpolator(*split(rows))(times)
        orient = R0 @ g.rot("z", np.pi / 2)
        position = (pose + R0 @ (np.array([TIP, 0, 0]) - OFFSET)) * M
        q = np.array([-1.42, 1.02, 1.06, -2.09, -0.07, 2.25, -2.74])
        grip = np.interp(
            times,
            [0, 0.05, 0.28],
            [INITIAL, CLOSE, -0.3 if control == "open" else CLOSE],
        )
    else:
        orient = g.rot("z", -0.18) @ g.rot("x", -0.09)
        position = (
            PchipInterpolator(
                *split(
                    [
                        [0, -87, -79, 38],
                        [0.34, -86, -79, 14],
                        [0.56, -86, -79, 11.92],
                        [end - 0.71, -86, -79, 11.92],
                        [end - 0.14, -96, -88, 47],
                        [end, -96, -88, 47],
                    ]
                )
            )(times)
            * M
        )
        q = None
        grip = np.full(len(times), 0.08)
    ik = g.IK(m, side)
    out = []
    for p, k in zip(position, grip, strict=True):
        q = ik.solve(p, orient, q)
        out.append(np.r_[q, g.GRIP + k * (g.SHUT - g.GRIP)])
    return CubicSpline(times, out, axis=0)


def split(p):
    rows = np.asarray(p)
    return rows[:, 0], rows[:, 1:]


class Servo(Drive):
    def __init__(self, m, t, control, rows):
        left, right = path(m, 0, control, rows), path(m, 1, control, rows)
        self.pos, self.vel, self.acc = [
            np.hstack([left(t, j), right(t, j)]) for j in range(3)
        ]
        self.kd = 1.5 * np.sqrt(self.gains * m.dof_armature[self.finger])
        self.forces = np.empty(m.nv)
        self.qdd = np.zeros(m.nv)
        self.wrist = m.body("right_hand_C_MC").id
        self.brush = m.body("brush").id
        self.rest = None
        self.jac = np.zeros((6, m.nv))
        self.offset = np.zeros(7)

    def track_grip(self, m, d, i, step):
        """Compensate slow handle slip by adjusting right-arm torque targets only."""
        w, b = self.wrist, self.brush
        tip = d.xpos[b] - TIP * M * d.xmat[b, ::3]
        rotation = d.xmat[w].reshape(3, 3)
        local = rotation.T @ (tip - d.xpos[w])
        if self.rest is None:
            self.rest = local
        drift = rotation @ (self.rest - local)
        # This correction is valid while the brush remains between the fingers.
        correction = np.zeros(7)
        if drift @ drift < 0.004**2:
            mj.mj_jac(m, d, self.jac[:3], self.jac[3:], tip, w)
            j = self.jac[:, 29:36]
            correction = j.T @ np.linalg.solve(
                j @ j.T + 0.00004 * np.eye(6), np.r_[drift, np.zeros(3)]
            )
        previous = self.offset.copy()
        self.offset += 0.12 * (correction - self.offset)
        self.pos[i : i + step, 29:36] += np.linspace(
            previous, self.offset, step, endpoint=False
        )
        return drift
