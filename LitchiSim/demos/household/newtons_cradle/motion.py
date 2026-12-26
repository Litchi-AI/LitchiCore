"""Right index enters below the selected ball, sweeps out and opens."""

import mujoco as mj
import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator

from litchisim.engine.backend import host_mjcf as mjcf
from demos.household.bead_sweeping.motion import Drive
from demos.industrial.drive_nail.motion import FOLD
from demos.industrial.insole_trimming import geometry as g

from .scene import L, X, Z

RELEASE = 1.60
END = 4.8
FINGERS = FOLD.copy()
FINGERS[5:9] = [0.08, 0, 0.04, 0.04]


def motion(count, miss):
    # Fingertip approach, sweep, brief hold, then wrist clearance.
    x = X[-count]
    path = [
        [0, x - 0.015, 0.112, Z - 0.061, 0],
        [0.18, x - 0.015, 0.084, Z - 0.052, 0],
        [0.48, x - 0.015, 0.0, Z - 0.039, 0],
        [0.62, x - 0.015, 0.0, Z - 0.032, 0],
    ]
    for f in np.linspace(0, 1, 20):
        a = (0.69 if count == 1 else 0.39) * (0.5 - 0.5 * np.cos(np.pi * f))
        path.append(
            [
                0.7 + f * 0.76,
                x + L * np.sin(a) - 0.014 - 0.016 * a,
                0,
                Z
                + L * (1 - np.cos(a))
                - 0.027
                + 0.012 * a * a
                + (0.007 * a if count == 2 else 0),
                0,
            ]
        )
    t = RELEASE
    _, x, y, z, _ = path[-1]
    path.extend(
        [
            [t, x, y, z, 0],
            [t + 0.085, x - 0.003, 0.006, z - 0.013, 1],
            [t + 0.24, x - 0.016, 0.041, Z - 0.036, 0.88],
            [t + 0.46, x - 0.014, 0.120, Z - 0.014, 0.56],
            [t + 0.56, x - 0.018, 0.156, Z, 0.28],
            [END, x - 0.018, 0.156, Z, 0.28],
        ]
    )
    keys = np.array(path)
    if miss:
        keys[:, 2] = np.maximum(0.07, keys[:, 2])
    return PchipInterpolator(keys[:, 0], keys[:, 1:])


class Arm(Drive):
    def __init__(self, m, t, count, miss=False, roll=0.90, pitch=0.30, yaw=0.32):
        left = g.IK(m, 0).solve([-0.393, 0.021, 0.145], np.eye(3))
        ik = g.IK(m, 1)
        d = mj.MjData(m)
        d.qpos[36:58] = FINGERS
        mjcf.kinematics(m, d)
        p = d.body("right_hand_C_MC")
        local = p.xmat.reshape(3, 3).T @ (d.geom("right_index_DP").xpos - p.xpos)
        A = (
            g.rot("z", yaw)
            @ g.rot("x", pitch)
            @ g.rot("y", -roll)
            @ g.rot("x", np.pi / 2)
        )
        basis = A @ g.rot("y", 0.9)
        offset = basis @ [-0.058, 0, 0.1415] - A @ local
        R = basis @ np.diag([1, -1, -1])
        q = None
        targets = []
        times = np.linspace(0, END, round(END * 25) + 1)
        for s, (x, y, z, k) in zip(times, motion(count, miss)(times), strict=True):
            q = ik.solve([x, y, z] + offset, R, q)
            fingers = FINGERS.copy()
            fingers[5] -= 0.232 * k
            f = np.clip((s - RELEASE - 0.54) / 0.78, 0, 1)
            raised = q + f * f * (3 - 2 * f) * np.array(
                [0.17, -0.71, 0.08, 0, 0, 0.07, 0]
            )
            targets.append(np.r_[left, g.GRIP, raised, fingers])
        path = CubicSpline(times, targets, bc_type="clamped")
        self.pos, self.vel, self.acc = [path(t, i) for i in range(3)]
        self.kd = 1.5 * np.sqrt(self.gains * m.dof_armature[self.finger])
        self.forces = np.empty(m.nv)
        self.qdd = np.zeros(m.nv)
