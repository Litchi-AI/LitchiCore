"""Offline wrist inverse kinematics. All dynamic bodies remain passive."""

import itertools

import mujoco as mj
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation

from litchisim.engine.robot import panda_grasp as hand

from .model import AXIS, BOW, CROWN, GRIP, LIFT, PITCH, WOOD_Z

HZ = 1000
FRAMES = 25
SECONDS = 11.8
HOME = [0.0, -0.45, 0.0, -2.32, 0.0, 1.87, 0.7854]
SHORT = 0.017


def blend(t, a, b):
    u = np.clip((t - a) / (b - a), 0.0, 1.0)
    return u**3 * (10.0 + u * (-15.0 + 6.0 * u))


def sample(t, knots):
    for (t0, a), (t1, b) in itertools.pairwise(knots):
        if t <= t1:
            return np.array(a) + (np.array(b) - a) * blend(t, t0, t1)
    return np.asarray(knots[-1][1])


def command(
    t,
    turn=0.84,
    shift=PITCH,
    push=0.00175,
    seat=0.0006,
    release=1.0,
    pull=0.00565,
    hold=1.0,
):
    angle = turn * (blend(t, 1.83, 3.05) - blend(t, 3.39, 4.52))
    rotation = Rotation.from_euler("y", -angle).as_matrix()
    pinch = BOW + np.array([0.00235, 0.0, 0.0046])
    p = (
        AXIS
        + rotation @ pinch
        + [0.0, -SHORT + (SHORT + seat) * blend(t, 1.05, 1.74), 0.0]
    )
    u = 1.0 - blend(t, 4.81, 6.43)
    rotation = (
        rotation @ Rotation.from_euler("XZ", [0.195 * u, np.pi * 0.5 * u]).as_matrix()
    )
    touch = AXIS + pinch + [0.0, seat, 0.0]
    press = np.array([-0.035, -0.016, CROWN + 0.010])
    if t <= 4.88:
        left = p + [0.0, 0.0, 0.102 * (1.0 - blend(t, 0.12, 0.88))]
    else:
        left = sample(
            t,
            [
                (4.88, touch),
                (5.47, touch + [-0.021, -0.075, 0.092]),
                (6.48, press + [0.0, 0.0, LIFT + 0.060]),
                (7.06, press + [0.0, 0.0, LIFT + 0.004]),
                (8.24, press - [0.0, 0.0, push]),
                (8.51, press - [0.0, 0.0, push]),
                (9.38, press + [0.0, 0.0, 0.091]),
                (10.36, press + [-0.082, -0.022, 0.093]),
            ],
        )
    grip = blend(t, 0.70, 1.08) - blend(t, 4.52, 4.87) + 0.28 * blend(t, 5.2, 5.88)
    offset = pull * (blend(t, 8.93, 9.43) - blend(t, 9.64, 10.07))
    right = np.array([GRIP + offset - shift * blend(t, 4.99, 6.52), 0.0, WOOD_Z])
    rg = (1.0 - (1.0 - hold) * blend(t, 2.83, 3.60)) * (
        1.0 - release * blend(t, 10.15, 10.93)
    )
    right[2] += 0.116 * release * blend(t, 10.86, 11.71)
    return np.array([left, right]), [rotation, np.eye(3)], [grip, rg]


def plan(m, *, motion=command, seconds=SECONDS, **params):
    d = mj.MjData(m)
    d.qpos[hand.JOINTS] = HOME * 2
    jac = np.zeros((6, m.nv))
    points = []
    time = np.arange(round(seconds * 50) + 1) / 50.0
    for t in time:
        pos, rot, h = motion(t, **params)
        for _ in range(70):
            mj.mj_kinematics(m, d)
            mj.mj_comPos(m, d)
            err = 0.0
            for a in range(2):
                b = m.body(f"palm{a}").id
                p = d.xpos[b]
                r = d.xmat[b].reshape(3, 3)
                delta = np.r_[
                    pos[a] - p, Rotation.from_matrix(rot[a] @ r.T).as_rotvec()
                ]
                err = max(err, np.linalg.norm(delta))
                mj.mj_jac(m, d, jac[:3], jac[3:], p, b)
                sl = slice(27 * a, 27 * a + 7)
                J = jac[:, sl]
                dq = J.T @ np.linalg.solve(J @ J.T + 1.0e-6 * np.eye(6), delta)
                d.qpos[sl] += dq * min(1.0, 0.22 / (1.0e-8 + abs(dq).max()))
                d.qpos[sl] = np.clip(d.qpos[sl], *(m.jnt_range[sl] + [0.006, -0.006]).T)
            if err < 1.0e-7:
                break
        if err > 2.0e-5:
            raise ValueError(f"IK residual {err} at {t} s: {d.qpos[hand.JOINTS]}")
        points.append(np.r_[d.qpos[hand.JOINTS], h])
    spline = CubicSpline(time, points)
    t = np.arange(round(seconds * HZ)) / HZ
    x = spline(t)
    return np.c_[x[:, :14], spline(t, 1)[:, :14], x[:, 14:]]
