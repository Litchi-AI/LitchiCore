"""Friction grip on a free spreader. Targets are nominal blade-edge poses."""

import mujoco as mj
import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator

from demos.household.bead_sweeping.motion import Drive
from demos.household.watercolor.motion import CLOSE, INITIAL
from demos.household.watercolor.scene import OFFSET
from demos.industrial.insole_trimming import geometry as g

from .scene import CENTER, EDGE, START, M, orient

END = 8.8


def strokes():
    return np.array(
        [
            [0, *START],
            [0.22, *START],
            [0.65, -43, 10, 6, -0.59],
            [0.9, -33, 6, 1.58, -0.63],
            [1.53, 26, -13, 1.74, -0.30],
            [1.98, 65, -3, 2.13, 0.18],
            [2.19, 74, -29, 9, 0.17],
            [2.46, 62, -36, 1.65, 0.10],
            [3.05, -4, -42, 1.59, -0.25],
            [3.63, -69, -9, 1.89, -0.72],
            [3.95, -76, 18, 6, -0.43],
            [4.2, -65, 42, 1.55, -0.22],
            [4.76, 5, 49, 1.68, 0.05],
            [5.36, 69, 26, 1.88, 0.38],
            [5.72, 86, 7, 7, 0.12],
            [6.02, 79, 2, 1.77, -0.24],
            [6.42, 8, 16, 1.8, -0.39],
            [6.85, -58, 44, 2.44, -0.45],
            [7.12, -65, 47, 27, -0.40],
            [7.67, 26, 68, 68, -0.22],
            [8.22, 136, 64, 63, -0.08],
            [8.53, 163, 50, 54, -0.06],
            [END, 163, 50, 54, -0.06],
        ]
    )


def path(m, s, control):
    ik = g.IK(m, s)
    times = np.linspace(0, END, round(END * 20) + 1)
    q = None
    targets = []
    if s:
        q = np.array([-1.42, 1.02, 1.06, -2.09, -0.07, 2.25, -2.74])
        points = strokes()
        pose = PchipInterpolator(points[:, 0], points[:, 1:])(times)
        if control == "high":
            pose[:, 2] += np.minimum(1, times / 0.6) * 20
    for i, t in enumerate(times):
        if s:
            r = orient(pose[i, 3])
            p = CENTER + pose[i, :3] - r @ (EDGE + OFFSET)
            k = np.interp(
                t,
                [0, 0.05, 0.28],
                [INITIAL, CLOSE, -0.35 if control == "open" else CLOSE],
            )
            mat = r @ g.rot("z", np.pi / 2)
        else:
            mat = g.rot("z", 0.43) @ g.rot("x", -0.09)
            p = np.array(
                [
                    -205.0,
                    -12.0,
                    57.64
                    + 40.36
                    * 0.5
                    * (
                        1.0
                        + np.cos(
                            np.pi
                            * np.clip(min((t - 0.06) / 0.76, (7.93 - t) / 0.78), 0, 1)
                        )
                    ),
                ]
            )
            k = 0.08
        q = ik.solve(p * M, mat, q)
        targets.append(np.r_[q, g.GRIP + k * (g.SHUT - g.GRIP)])
    return CubicSpline(times, targets, axis=0, bc_type="clamped")


class Servo(Drive):
    def __init__(self, m, t, control, paths=None):
        paths = paths or [path(m, s, control) for s in (0, 1)]
        self.pos, self.vel, self.acc = [
            np.hstack([p(t, j) for p in paths]) for j in range(3)
        ]
        self.kd = 1.5 * np.sqrt(self.gains * m.dof_armature[self.finger])
        self.forces = np.empty(m.nv)
        self.qdd = np.zeros(m.nv)

        self.wrist = m.body("right_hand_C_MC").id
        self.jac = np.zeros((6, m.nv))
        self.update = np.zeros(7)
        self.local = None
        self.avg = 0.0
        self.relief = control != "no-relief"

    def correct(self, m, d, i, step, point, axis, force):
        # Observe translation and roll relative to the grasp. Feedback only
        # changes the commands to the seven arm drives, at 100 Hz.
        w = self.wrist
        r = d.xmat[w].reshape(3, 3)
        if self.local is None:
            self.local = r.T @ (point - d.xpos[w]), r.T @ axis
        drift = d.xpos[w] + r @ self.local[0] - point
        roll = np.cross(axis, r @ self.local[1])
        self.avg += 0.22 * (np.linalg.norm(force[:2]) - self.avg)
        v = np.zeros(7)
        if np.linalg.norm(drift) < 0.008 and np.linalg.norm(roll) < 0.09:
            target = drift.copy()
            if self.relief:
                target[2] += min(0.0014, 0.012 * self.avg)
            mj.mj_jac(m, d, self.jac[:3], self.jac[3:], point, w)
            j = self.jac[:, 29:36]
            v = j.T @ np.linalg.solve(j @ j.T + 4e-5 * np.eye(6), np.r_[target, roll])
        prev = self.update.copy()
        self.update += 0.21 * (v - self.update)
        self.pos[i : i + step, 29:36] += np.linspace(
            prev, self.update, step, endpoint=False
        )
        return np.r_[drift, roll, self.avg]
