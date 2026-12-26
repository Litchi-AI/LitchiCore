"""Calculate a curved playing hand from collision meshes in palm coordinates."""

import mujoco as mj
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from demos.industrial.insole_trimming.replay import surface

from .scene import PITCH, Z, g

DIGITS = ("thumb", "index", "middle", "ring", "pinky")
SLICES = (slice(0, 5), slice(5, 9), slice(9, 13), slice(13, 17), slice(18, 22))
INITIAL = np.r_[
    [1.12, 0.29, -0.09, 0.03, 0.19],
    [0.36, 0, 0.8, 0.42] * 3,
    0.037,
    0.44,
    0,
    0.68,
    0.44,
]
R0 = np.array([[0.0, -1, 0], [0, 0, 1], [-1, 0, 0]])


class Hand:
    def __init__(self, m, side, x, tilt=-0.115, angle=0.0, y=-0.133, h=0.092):
        self.m = m
        self.d = mj.MjData(m)
        self.k = side * 29
        self.a = slice(self.k, self.k + 7)
        self.f = slice(self.k + 7, self.k + 29)
        self.sign = 1 - 2 * side
        self.name = ("left", "right")[side]
        self.w = m.body(self.name + "_hand_C_MC").id
        self.R = g.rot("z", angle * self.sign) @ g.rot("x", tilt) @ R0
        self.p = np.array(
            [x, y + side * 0.0295 * np.cos(tilt), Z + h + side * 0.0295 * np.sin(tilt)]
        )
        self.vert = []
        for name in DIGITS:
            self.vert.append(
                np.vstack(
                    [
                        surface(m, m.geom(self.name + "_" + name + suffix).id)[0]
                        for suffix in ("_DP", "_elastomer")
                    ]
                )
            )

    def bottom(self, q, i):
        m, d, w = self.m, self.d, self.w
        d.qpos[self.f] = q
        mj.mj_kinematics(m, d)
        bid = m.body(self.name + "_" + DIGITS[i] + "_DP").id
        a = self.vert[i] @ d.xmat[bid].reshape(3, 3).T + d.xpos[bid] - d.xpos[w]
        return (a @ d.xmat[w].reshape(3, 3) @ self.R.T) * 1000

    def solve(self, i, z, base=INITIAL, dy=0):
        m = self.m
        ix = SLICES[i]
        q = base.copy()
        goal = np.array(
            [
                (2.5 - i) * self.sign * PITCH * 1000 + self.p[0] * 1000,
                [15, 31, 34, 31, 24][i] + dy,
                z + Z * 1000,
            ]
        )

        # The left thumb rolls toward the adjacent F when a bass chord closes.
        # Centre the pad's full footprint inside G, including during load.
        if self.sign == 1 and i == 0:
            goal[0] += 4.9

        def err(a):
            q[ix] = a
            v = self.bottom(q, i)
            low = v[:, 2].min()
            p = np.average(v, axis=0, weights=np.exp(-(v[:, 2] - low) / 0.42))
            p[2] = low
            diff = p + self.p * 1000 - goal
            return np.r_[diff * [1, 0.5, 2.0], (a - base[ix]) * 2.0]

        bounds = m.jnt_range[self.f][ix]
        sol = least_squares(
            err,
            base[ix],
            bounds=[bounds[:, 0] + 0.028, bounds[:, 1] - 0.036],
            max_nfev=46,
        )
        q[ix] = sol.x
        return q, sol.fun[:3]

    def arm(self, delta, seed=None):
        m, d, w = self.m, self.d, self.w
        if seed is None:
            seed = np.array([0.1, 0.45, 0.16, -2.04, 0.15, 2.49, -0.75])

        def residual(q):
            d.qpos[self.a] = q
            mj.mj_kinematics(m, d)
            error = Rotation.from_matrix(self.R @ d.xmat[w].reshape(3, 3).T).as_rotvec()
            return np.r_[10 * (d.xpos[w] - self.p - delta), error, 0.001 * (q - seed)]

        bounds = m.jnt_range[self.a].T
        res = least_squares(residual, seed, bounds=bounds, max_nfev=65)
        return res.x, np.linalg.norm(res.fun[:6])
