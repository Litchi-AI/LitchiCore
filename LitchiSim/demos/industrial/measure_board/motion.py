"""Effort-limited bimanual motion in millimetres."""

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator

from demos.household.bead_sweeping.motion import Drive
from demos.household.watercolor.motion import CLOSE, INITIAL
from demos.household.watercolor.scene import OFFSET
from demos.industrial.insole_trimming import geometry as g

from .scene import BOX, PARK, R0, TIP, M, T, Y

STOP = 8.8


def paths(m, t, grip=0.65, z=25.0, lift=3.5, mode="mark", press=1.45):
    x = BOX[0]
    o = -1.68
    if mode == "open":
        grip = o
    keys = np.array(
        [
            [0, x + 4, Y, 168, o],
            [0.60, x, Y, T + z + 4, o],
            [0.78, x, Y, T + z, o],
            [1.11, x, Y, T + z, grip],
            [1.29, x, Y, T + z, grip],
            [1.56, x - 6, Y, T + z + lift, grip],
            [2.5, 11, Y, T + z + lift, grip],
            [3.48, -116, Y, T + z + lift, grip],
            [3.81, -118, Y, T + z + lift, grip],
            [5.87, -118, Y, T + z + lift, grip],
            [6.48, -116, Y, T + z + 86, grip],
            [6.88, -103, Y, 136, grip],
            [7.4, -101, 125, 93, grip],
            [7.87, -101, 141, 29, grip],
            [8.00, -101, 141, 29, grip],
            [8.27, -101, 141, 29, o],
            [STOP, -101, 141, 132, o],
        ]
    )
    if mode == "idle":
        keys[:, 1:] = keys[0, 1:]
    ts = np.linspace(0, STOP, 177)
    ik = g.IK(m, 0)
    path = []
    q = None
    for x, y, h, k in PchipInterpolator(keys[:, 0], keys[:, 1:])(ts):
        q = ik.solve(M * np.array([x, y, h]), np.eye(3), q)
        path.append(np.r_[q, g.GRIP + k * (g.SHUT - g.GRIP)])
    a = 0.0
    p = T - press if mode == "mark" else T + 9.0
    rows = np.array(
        [
            [0, *PARK],
            [3.55, *PARK],
            [4.06, 73, 35, 111.0],
            [4.41, a, Y - 20, T + 18],
            [4.57, a, Y - 20, p + 2.5],
            [4.72, a, Y - 20, p],
            [5.20, a, Y - 40, p],
            [5.30, a, Y - 42, p + 0.7],
            [5.55, a + 1, Y - 51, T + 24],
            [6.25, *PARK],
            [STOP, *PARK],
        ]
    )
    if mode in ("idle", "open"):
        rows[:, 1:] = rows[0, 1:]
    right = PchipInterpolator(rows[:, 0], rows[:, 1:])(ts)
    palm = (right + R0 @ (np.array([TIP, 0, 0]) - OFFSET)) * M
    ik = g.IK(m, 1)
    q = np.array([-1.42, 1.02, 1.06, -2.09, -0.07, 2.25, -2.74])
    for i, (s, p) in enumerate(zip(ts, palm, strict=True)):
        q = ik.solve(p, R0 @ g.rot("z", np.pi / 2), q)
        k = np.interp(s, [0, 0.05], [INITIAL, CLOSE + 0.012])
        path[i] = np.r_[path[i], q, g.GRIP + k * (g.SHUT - g.GRIP)]
    spline = CubicSpline(ts, path, axis=0, bc_type="clamped")
    return [spline(t, i) for i in range(3)]


class Hand(Drive):
    def __init__(self, m, t, **kw):
        self.pos, self.vel, self.acc = paths(m, t, **kw)
        self.kd = 1.5 * np.sqrt(self.gains * m.dof_armature[self.finger])
        self.forces = np.empty(m.nv)
        self.qdd = np.zeros(m.nv)

        self.times = t
        self.sensed = None

    def sight(self, m, d, tick):
        # A single reading of the deployed graduation. Only joint torque references change.
        start = np.searchsorted(self.times, 3.42)
        if tick is None:
            self.pos[start:, 29:36] = self.pos[start, 29:36]
            self.vel[start:, 29:36] = 0.0
            self.acc[start:, 29:36] = 0.0
            return
        self.sensed = tick.copy()
        t = self.times
        times = np.linspace(3.4, 6.4, 61)
        nominal = self.pos[np.rint(times / t[1]).astype(int), 29:36]
        scale = PchipInterpolator(
            [3.4, 3.55, 4.32, 5.52, 6.25, 6.4], [0.0, 0.0, 1.0, 1.0, 0.0, 0.0]
        )(times)
        delta = tick - np.array([0.0, 0.008, tick[2]]) + np.array([0.00016, -0.0009, 0])
        import mujoco as mj

        test = mj.MjData(m)
        w = m.body("right_hand_C_MC").id
        J = np.zeros((6, m.nv))
        offset = []
        for q, s in zip(nominal, scale, strict=True):
            test.qpos[29:36] = q
            mj.mj_fwdPosition(m, test)
            mat = test.xmat[w].reshape(3, 3).copy()
            xyz = test.xpos[w].copy() + delta * s
            for _ in range(3):
                mj.mj_jacBody(m, test, J[:3], J[3:], w)
                j = J[:, 29:36]
                rot = np.cross(test.xmat[w].reshape(3, 3).T, mat.T).sum(axis=0) * 0.5
                test.qpos[29:36] += j.T @ np.linalg.solve(
                    j @ j.T + 1.0e-6 * np.eye(6), np.r_[xyz - test.xpos[w], rot]
                )
                mj.mj_fwdPosition(m, test)
            offset.append(test.qpos[29:36] - q)
        spline = CubicSpline(times, offset, bc_type="clamped")
        use = (t >= 3.42) & (t < 6.4)
        for i, quantity in enumerate((self.pos, self.vel, self.acc)):
            quantity[use, 29:36] += spline(t[use], i)
