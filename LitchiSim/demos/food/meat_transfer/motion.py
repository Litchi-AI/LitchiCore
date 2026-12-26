"""Reference commands in the edge frame. The blade is free in simulation."""

import mujoco as mj
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation

from litchisim.engine.backend import host_mjcf as mjcf
from litchisim.engine.robot import panda_grasp as hand
from litchisim.engine.robot.panda_pair import HOME

from .model import GRIP, ORIENT, TWIST, fingers

FPS = 50
HZ = 500
SECONDS = 13.8
GUIDE = Rotation.from_euler("ZY", [90.0, -3.8], degrees=True).as_matrix()


def blend(path, t):
    p = np.asarray(path)
    j = np.clip(np.searchsorted(p[:, 0], t), 1, len(p) - 1)
    left, r = p[j - 1], p[j]
    u = np.clip((t - left[0]) / (r[0] - left[0]), 0.0, 1.0)
    return left[1:] + (r[1:] - left[1:]) * u * u * (3.0 - 2.0 * u)


def command(
    t,
    depth=0.0001,
    shift=0.0,
    yaw=0.0,
    tilt=0.0,
    lift=0.0007,
    slope=-87.0,
    dump=-28.0,
    assist=True,
):
    path = [(0, -0.022, -0.016, 0.089, tilt)]
    for j, x in enumerate((-0.021, -0.0045, 0.0185)):
        u = 0.58 + 1.19 * j
        path.extend(
            [
                (u, x, -0.016, 0.059, tilt),
                (u + 0.485, x, 0.012, depth, tilt),
                (u + 0.59, x, 0.014, depth, tilt),
                (u + 0.86, x, 0.005, 0.043, tilt),
            ]
        )
    path.extend(
        [
            (4.13, 0.008, 0.0, 0.082, tilt),
            (4.6, -0.059, 0.0, 0.093, tilt),
            (6.35, -0.048, 0.026, 0.052, slope),
            (6.91, -0.048, 0.026, lift, slope),
            (7.95, 0.08, 0.021, lift, slope),
            (8.65, 0.08, 0.021, 0.086, -94.0),
            (
                9.99,
                -0.25101941218580753,
                0.018410035263671628,
                0.09055056296130144,
                -90.0,
            ),
            (
                10.98,
                -0.27601941218580756,
                0.022410035263671628,
                0.052550562961301436,
                dump,
            ),
            (
                11.8,
                -0.22901941218580757,
                0.041410035263671624,
                0.15355056296130143,
                dump,
            ),
            (13.19, -0.039, 0.004, 0.088, 0.0),
        ]
    )
    x, y, z, a = blend(path, t)
    w = 1.0 - np.clip((t - 4.13) / 0.47, 0.0, 1.0)
    rot = Rotation.from_euler("ZY", [w * yaw, a], degrees=True).as_matrix()
    edge = (
        np.array([x + w * (shift + np.tan(np.radians(tilt)) * (z - 0.011)), 0.0, z])
        + rot[:, 1] * y
    )
    back = blend(
        [
            (0, 0.150, 0.0, 0.266),
            (0.64, 0.129, 0.0, 0.214),
            (4.05, 0.124, 0.0, 0.216),
            (4.7, 0.148, 0.005, 0.245),
            (5.85, 0.139, 0.005, 0.2045),
            (6.55, 0.114, 0.005, 0.202),
            (6.97, 0.098, 0.005, 0.202),
            (7.58, 0.077, 0.005, 0.205),
            (8.00, 0.083, 0.005, 0.236),
            (8.55, 0.152, 0.0, 0.314),
            (11.8, 0.18, 0.0, 0.31),
        ],
        t,
    )
    back[1] -= 0.015
    if not assist:
        back += [0.069, 0.0, 0.062]
    return np.array([edge + rot @ GRIP, back]), [
        rot @ TWIST @ ORIENT[0],
        GUIDE @ ORIENT[1],
    ]


def initialize(m, d, x):
    d.qpos[hand.JOINTS] = x
    d.qpos[hand.DIGITS] = fingers(m)[1]
    # Relaxed angles at the initial load, before the fingers close further.
    d.qpos[7:27] = [
        0.04925,
        -1.1868,
        1.22656,
        1.54954,
        1.31689,
        -0.24504,
        1.25453,
        0.97377,
        1.43253,
        0.05418,
        1.06956,
        0.97431,
        1.21963,
        0.21164,
        1.26159,
        0.94087,
        0.94587,
        0.36032,
        1.43969,
        0.75509,
    ]
    mj.mj_kinematics(m, d)
    palm = d.body("palm0")
    rot = palm.xmat.reshape(3, 3) @ TWIST.T
    d.qpos[54:] = np.r_[
        palm.xpos - rot @ GRIP, Rotation.from_matrix(rot).as_quat()[[3, 0, 1, 2]]
    ]
    mjcf.kinematics(m, d)


def plan(m, seconds=SECONDS, **kw):
    d = mj.MjData(m)
    d.qpos[hand.JOINTS] = HOME * 2
    jac = np.zeros((6, m.nv))
    grid = []
    for t in np.arange(round(seconds * 25) + 1) / 25:
        target, orientations = command(t, **kw)
        for a in range(2):
            i = m.body(f"a{a}_panda_link8").id
            sl = slice(a * 27, a * 27 + 7)
            for _ in range(80):
                mj.mj_kinematics(m, d)
                mj.mj_comPos(m, d)
                r = d.xmat[i].reshape(3, 3)
                p = d.xpos[i] + r @ m.body(f"palm{a}").pos
                err = np.r_[
                    target[a] - p,
                    Rotation.from_matrix(orientations[a] @ r.T).as_rotvec(),
                ]
                if np.linalg.norm(err) < 1.0e-7:
                    break
                mj.mj_jac(m, d, jac[:3], jac[3:], p, i)
                j = jac[:, sl]
                delta = j.T @ np.linalg.solve(j @ j.T + 1.0e-5 * np.eye(6), err)
                d.qpos[sl] += delta * min(1.0, 0.22 / (abs(delta).max() + 1.0e-9))
                d.qpos[sl] = np.clip(d.qpos[sl], *(m.jnt_range[sl] + [0.006, -0.006]).T)
            else:
                raise ValueError(
                    f"IK {a} {t:.2f} {np.linalg.norm(err):.6f} {d.qpos[sl]}"
                )
        grid.append(d.qpos[hand.JOINTS].copy())
    ref = CubicSpline(np.arange(len(grid)) / 25.0, grid)
    t = np.arange(round(seconds * HZ)) / HZ
    return np.column_stack((ref(t), ref(t, 1)))
