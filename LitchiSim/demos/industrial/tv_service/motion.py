"""Open-loop task references. All commands ultimately drive joint motors."""

import itertools

import mujoco as mj
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation

from litchisim.engine.robot import panda_grasp as hand

from .bench import BRACKETS, PADS, PROBE, TIP, layout

HOME = [0.0, -0.45, 0.0, -2.32, 0.0, 1.87, 0.7854]
DURATION = {False: 13.6, True: 15.6}
DRIVES = ((4.90, 6.26), (8.50, 9.86))


def mix(a, b, u):
    u = np.clip(u, 0.0, 1.0)
    return np.array(a) + (np.array(b) - a) * u * u * (3.0 - 2.0 * u)


def sample(t, knots):
    for (t0, a), (t1, b) in itertools.pairwise(knots):
        if t <= t1:
            return mix(a, b, (t - t0) / (t1 - t0))
    return np.array(knots[-1][1])


def rotate(xyz, angle):
    return Rotation.from_euler("x", angle).apply(xyz)


def poses(tv, t, offset=0.0, stroke=0.007, probe_bias=0.0, miss_eye=0.0):
    _, pivot, pin = layout(tv)
    if tv:
        a = sample(
            t,
            [
                (0, -np.pi / 2),
                (0.65, -np.pi / 2),
                (3.55, 0.0),
                (11.68, 0.0),
                (14.95, -np.pi / 2),
            ],
        )
        eye = pivot + rotate(pin, a) + [miss_eye, 0.0, 0.0]
        park = [0.224, 0.324, 0.220]
        points = [(0.0, park), (3.30, park)]
        for (start, finish), p in zip(DRIVES, BRACKETS[::-1], strict=True):
            at = pivot + p + [offset, 0.0, 0.001 - stroke]
            over = at + [0.0, 0.0, 0.060]
            points.extend(
                [
                    (start - 0.73, over),
                    (start - 0.08, at),
                    (finish + 0.04, at),
                    (finish + 0.67, over),
                ]
            )
        points.extend([(11.58, park), (DURATION[True], park)])
        return np.stack([eye, sample(t, points)]), a
    a = sample(t, [(0.0, 0.0), (4.2, 0.0), (8.45, -np.pi)])
    engaged = pivot + rotate(pin, a)

    def pair(angle, n):
        p = pivot + rotate(PADS[n : n + 2], angle)
        p[:, 2] += TIP - 0.0026
        p[0] -= PROBE
        p[1, 0] += probe_bias
        return p

    (l0, r0), (l1, r1) = pair(0.0, 0), pair(-np.pi, 2)
    dz = np.array([0.0, 0.0, 0.089])
    park = [0.208, -0.13, 0.295]
    right = sample(
        t,
        [
            (0.0, r0 + dz),
            (1.0, r0),
            (1.78, r0),
            (2.41, r0 + dz),
            (3.58, park),
            (9.1, park),
            (10.4, r1 + dz),
            (11.22, r1),
            (12.12, r1),
            (13.25, r1 + dz),
        ],
    )
    before = pivot + pin
    after = pivot + rotate(pin, -np.pi)
    reach = np.array([-0.074, 0.0, 0.0])
    if 4.2 <= t <= 8.45:
        left = engaged
    else:
        left = sample(
            t,
            [
                (0.0, l0 + dz),
                (1.0, l0),
                (1.78, l0),
                (2.36, l0 + dz),
                (3.27, before + reach + [0.0, 0.0, 0.082]),
                (3.75, before + reach),
                (4.2, before),
                (8.45, after),
                (8.93, after + reach),
                (9.45, after + reach + [0.0, 0.0, 0.116]),
                (10.52, l1 + dz),
                (11.22, l1),
                (12.12, l1),
                (13.25, l1 + dz),
            ],
        )
    if miss_eye:
        left[0] += miss_eye * np.clip(min(t - 2.0, 11.0 - t), 0.0, 1.0)
    return np.stack([left, right]), a


def plan(m, rotations, tv, hz, **params):
    d = mj.MjData(m)
    d.qpos[hand.JOINTS] = HOME * 2
    jac = np.zeros((6, m.nv))
    total = DURATION[tv]
    grid = np.linspace(0.0, total, round(total * 50) + 1)
    waypoints = []
    for t in grid:
        target, _ = poses(tv, t, **params)
        for _ in range(80):
            mj.mj_kinematics(m, d)
            mj.mj_comPos(m, d)
            err = 0.0
            for a in range(2):
                i = m.body(f"palm{a}").id
                r = d.xmat[i].reshape(3, 3)
                p = d.xpos[i]
                dx = np.r_[target[a] - p, Rotation.from_matrix(r.T).as_rotvec()]
                err = max(err, np.linalg.norm(dx))
                mj.mj_jac(m, d, jac[:3], jac[3:], p, i)
                sl = slice(27 * a, 27 * a + 7)
                J = jac[:, sl]
                delta = J.T @ np.linalg.solve(J @ J.T + 1.0e-6 * np.eye(6), dx)
                d.qpos[sl] += delta * min(1.0, 0.22 / (1.0e-8 + np.abs(delta).max()))
                d.qpos[sl] = np.clip(d.qpos[sl], *(m.jnt_range[sl] + [0.005, -0.005]).T)
            if err < 2.0e-7:
                break
        if err > 3.0e-5:
            raise ValueError(
                f"IK at {t:.3f} s, error {err:.5f}, joints {d.qpos[hand.JOINTS].round(4)}, target {target}"
            )
        waypoints.append(d.qpos[hand.JOINTS].copy())
    spline = CubicSpline(grid, waypoints)
    time = np.arange(round(total * hz)) / hz
    return np.c_[spline(time), spline(time, 1)]
