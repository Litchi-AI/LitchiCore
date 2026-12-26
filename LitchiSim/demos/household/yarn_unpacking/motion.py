"""Wuji postures fitted to the skein cross section. Only joint references are prescribed."""

import mujoco as mj
import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.spatial.transform import Rotation

from demos.food.dough_shaping.arms import HOME

from .model import DEST, SOURCE, N
from .wuji import BAR, flange, grip, rx

SECONDS = 12.0
SPREAD = np.array(
    [
        [
            0.56109,
            -0.92947,
            1.22737,
            0.68964,
            -0.00973,
            -0.01202,
            0.76982,
            0.43648,
            0.03385,
            -0.1122,
            0.80153,
            0.441,
            0.05088,
            -0.19252,
            0.61594,
            0.41217,
            0.13233,
            -0.27027,
            0.35757,
            0.31576,
        ],
        [
            0.58391,
            -0.94178,
            1.22254,
            0.70018,
            -0.00884,
            -0.01182,
            0.76918,
            0.43603,
            0.03467,
            -0.11187,
            0.80106,
            0.44066,
            0.05172,
            -0.19215,
            0.61541,
            0.41175,
            0.15302,
            -0.26717,
            0.35775,
            0.31496,
        ],
    ]
)
CURL = np.array(
    [
        [
            0.66407,
            -0.51156,
            1.04916,
            0.53523,
            0.03607,
            -0.07182,
            0.92626,
            0.89519,
            0.08296,
            -0.14946,
            1.12978,
            0.62965,
            0.08306,
            -0.1945,
            0.821,
            0.93672,
            0.12416,
            -0.26221,
            0.36927,
            0.99191,
        ],
        [
            0.69032,
            -0.50918,
            1.02956,
            0.55794,
            0.037,
            -0.07154,
            0.92539,
            0.89501,
            0.08385,
            -0.14902,
            1.12911,
            0.62936,
            0.08394,
            -0.19404,
            0.82026,
            0.93649,
            0.14471,
            -0.25864,
            0.3698,
            0.99051,
        ],
    ]
)


def paths(grasp=True, release=False, squeeze=1.0):
    tracks = []
    for a in range(2):
        keys = []

        def add(t, p, z, w, keys=keys):
            keys.append(np.r_[t, p[:2], z, w * squeeze if grasp else 0.0])

        add(0, SOURCE[a], 0.180, 0.0)
        add(0.22, SOURCE[a], 0.180, 0.0)
        for k in range(2):
            src = SOURCE[2 * k + a]
            dest = DEST[2 * k + a]
            t = (0.24, 6.71)[k] + (0.13 if a == 0 else 0.0)
            hold = 0.0 if release else 1.0
            add(t + 0.82, src, src[2], 0.0)
            add(t + 1.04, src, src[2], 0.64)
            add(t + 1.29, src, src[2], 1.0)
            add(t + 2.05, src, 0.187, 1.0)
            add(t + 2.29, src, 0.192, hold)
            add(t + 3.28, dest, 0.183, hold)
            add(t + 4.03, dest, dest[2], hold)
            add(t + 4.43, dest, dest[2], 0.0)
            add(t + 4.97, dest, 0.174, 0.0)
            if k == 0:
                add(6.65, SOURCE[2 + a], 0.182, 0.0)
        add(SECONDS, DEST[2 + a], 0.174, 0.0)
        v = np.stack(keys)
        tracks.append(PchipInterpolator(v[:, 0], v[:, 1:]))
    return tracks


def target(a, v):
    g = grip(a, 0.0, -BAR[a], SPREAD[a] + v[3] * (CURL[a] - SPREAD[a]))
    r = rx((1 - 2 * a) * 16.0)
    return (
        v[:3] + [-0.017, 0.0, 0.021] + r @ g[:3],
        r @ Rotation.from_rotvec(g[3:6]).as_matrix() @ flange(a),
        g[6:],
    )


def solve(m, d, jac, a, v):
    x, mat, f = target(a, v)
    l = m.body(f"a{a}_panda_link8").id
    s = slice(27 * a, 27 * a + 7)
    d.qpos[s.stop : s.stop + 20] = f
    for _ in range(70):
        mj.mj_kinematics(m, d)
        mj.mj_comPos(m, d)
        err = np.r_[
            x - d.xpos[l],
            Rotation.from_matrix(mat @ d.xmat[l].reshape(3, 3).T).as_rotvec(),
        ]
        if np.linalg.norm(err) < 1.0e-6:
            break
        mj.mj_jacBody(m, d, jac[:3], jac[3:], l)
        j = jac[:, s]
        delta = j.T @ np.linalg.solve(j @ j.T + 1.0e-5 * np.eye(6), err)
        d.qpos[s] = np.clip(
            d.qpos[s] + delta * min(1.0, 0.22 / (abs(delta).max() + 1.0e-9)),
            *(m.jnt_range[s] + [0.004, -0.004]).T,
        )
    return np.linalg.norm(err)


def plan(m, hz, **options):
    d = mj.MjData(m)
    d.qpos[:7] = d.qpos[27:34] = HOME
    jac = np.zeros((6, m.nv))
    tracks = paths(**options)
    times = np.arange(round(SECONDS * 50) + 1) / 50.0
    q = []
    for t in times:
        for a, path in enumerate(tracks):
            err = solve(m, d, jac, a, path(t))
            if err > 1.0e-4:
                raise ValueError(
                    f"IK {a} at {t}, {err:.6f}, {d.qpos[27 * a : 27 * a + 7]}"
                )
        q.append(d.qpos[:N].copy())
    ref = CubicSpline(times, q)
    u = np.arange(round(SECONDS * hz)) / hz
    return np.c_[ref(u), ref(u, 1)]
