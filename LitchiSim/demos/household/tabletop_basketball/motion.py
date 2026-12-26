"""Finite-effort finger press and slip off the end of the paddle."""

import mujoco as mj
import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator

from litchisim.engine.backend import host_mjcf as mjcf
from demos.household.bead_sweeping.motion import Drive
from demos.industrial.drive_nail.motion import FOLD
from demos.industrial.insole_trimming import geometry as g

END = 3.5


def pad(m, angles, fingers):
    d = mj.MjData(m)
    d.qpos[36:58] = fingers
    mjcf.kinematics(m, d)
    p = d.body("right_hand_C_MC")
    local = p.xmat.reshape(3, 3).T @ (d.geom("right_index_DP").xpos - p.xpos)
    roll, pitch, yaw = angles
    A = g.rot("z", yaw) @ g.rot("x", pitch) @ g.rot("y", -roll) @ g.rot("x", np.pi / 2)
    basis = A @ g.rot("y", 0.9)
    return basis @ [-0.058, 0, 0.1415] - A @ local, basis @ np.diag([1, -1, -1])


class Arm(Drive):
    def __init__(self, m, t, depth=0.052, hover=False):
        left = np.array([0, -0.6, 0, -1.6, 0, 1.5, -0.785])
        ik = g.IK(m, 1)
        fingers = FOLD.copy()
        fingers[5:9] = [0.075, 0, 0.065, 0.05]
        off, R = pad(m, (-1.45, 0.83, -1.08), fingers)
        low = 0.130 - depth
        keys = np.asarray(
            [
                [0, 0.205, 0.041, 0.195],
                [0.046, 0.205, 0.041, 0.195],
                [0.23, 0.198, 0.024, 0.166],
                [0.46, 0.196, 0, 0.132],
                [0.57, 0.197, 0, 0.125],
                [0.97, 0.206, 0, low],
                [1.06, 0.209, 0, low],
                [1.23, 0.265, 0, low + 0.002],
                [1.50, 0.273, 0.007, 0.111],
                [1.93, 0.251, 0.033, 0.173],
                [2.37, 0.245, 0.058, 0.197],
                [END, 0.245, 0.058, 0.197],
            ]
        )
        if hover:
            keys[:, 3] = np.maximum(0.156, keys[:, 3])
        motion = PchipInterpolator(keys[:, 0], keys[:, 1:])
        q = None
        times = np.linspace(0, END, round(END * 30) + 1)
        targets = []
        for p in motion(times):
            q = ik.solve(p + off, R, q)
            targets.append(np.r_[left, g.GRIP, q, fingers])
        path = CubicSpline(times, targets, bc_type="clamped")
        self.pos, self.vel, self.acc = [path(t, i) for i in range(3)]
        self.kd = 1.5 * np.sqrt(self.gains * m.dof_armature[self.finger])
        self.forces = np.empty(m.nv)
        self.qdd = np.zeros(m.nv)
