"""Joint references for a power grip, seven blows, turnover and extraction."""

from math import pi

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator

from demos.household.bead_sweeping.motion import Drive
from demos.industrial.insole_trimming import geometry as g
from demos.industrial.pull_nail.motion import HOLD
from demos.industrial.pull_nail.scene import GRAB, NAIL, M, T

BLOWS = 7
TURN = 5.08
END = TURN + 7.52
BACK = g.rot("z", pi)
# Fitted around the 35.6 by 32.8 mm cross-section. A closing torque preload
# compresses the pads. No Cartesian constraint transmits load to the tool.
FOLD = np.array(
    [
        1.39883,
        -0.3491,
        1.09434,
        -0.2379,
        1.67073,
        0.94284,
        -0.00016,
        1.02212,
        1.17151,
        1.04398,
        -0.0336,
        0.93562,
        1.19473,
        0.75634,
        -0.00354,
        1.19781,
        1.08249,
        0.0,
        0.36194,
        -0.00264,
        1.60918,
        0.55813,
    ]
)
ADD = np.array(
    [0.004, 0, 0.043, 0, 0.016]
    + [0.038, 0, 0.043, 0.017] * 3
    + [0, 0.038, 0, 0.043, 0.017]
)


def grasp(xyz, a):
    R = g.rot("y", a)
    p = np.array(xyz) + R @ (BACK @ [-54.85, 11.98, 0.0] + [0, 0, GRAB])
    return p * M, R @ BACK @ HOLD


def trajectory(depth, mode):
    bottom = T + 33.7 - depth

    def tap(t, h, angle=0.0, close=0.45):
        R = g.rot("y", pi / 2 + angle)
        xyz = [NAIL, 0, bottom + h] - R @ np.array([48, 0, 29.5])
        return [t, *xyz, pi / 2 + angle, close]

    keys = [tap(0, 9.0, close=0.0), tap(0.12, 9.0), tap(0.25, 9.0)]
    # The hand aims progressively lower. The nail responds to contact alone.
    for i in range(BLOWS):
        t = 0.25 + 0.63 * i
        low = 14.0 if mode == "hover" else -(7.0 + 3.0 * i)
        keys.extend([tap(t + 0.63 - 0.204, 60.0 - 2.0 * i, 0.135), tap(t + 0.63, low)])
    t = keys[-1][0]
    keys.append(tap(t + 0.42, 44.0, 0.098))
    y = 27.0 if mode == "miss" else -0.2
    k = 0.45
    # Present the thin leading edges almost flat under the low cap.
    tilt = -0.212
    roll = 0.40
    # Seat the shank in the open portion of the tapered claw. Driving
    # all the way into the throat can wedge the shank during release.
    seat = -0.25
    release = -0.54
    keys.extend(
        [
            [t + 0.63, -64, 0, 161, 1.50, k],
            [t + 1.03, -41, 0, 159, 1.06, k],
            [t + 1.46, 0, 0, 128, 0.53, k],
            [t + 1.91, 30, 0, 66, 0.02, k],
            [t + 2.17, 32, y, 45, tilt, k],
        ]
    )
    for ts, ax, az, a in [
        [2.55, 18, 4.52, tilt],
        [3.12, seat, 3.62, tilt],
        [3.36, seat, 2.02, tilt + 0.02],
        [4.24, seat - 0.6, -0.2, roll],
        [4.4, seat - 0.6, -0.1, roll],
        [4.90, 13, 44, roll],
        [5.39, 88, 64, 0.04],
        [5.98, 117, 75, release],
        [6.21, 117, 75, release],
        [6.80, 119, 96, -0.21],
        [7.26, 125, 103, 0.0],
        [7.46, 125, 103, 0.0],
    ]:
        keys.append([t + ts, ax, y, T + az + 0.8, a, k])
    p = np.asarray(keys)
    # Slow the arm through the high part of the turn.
    p[:, 0] += 0.48 * np.clip((p[:, 0] - (t + 0.42)) / 1.50, 0.0, 1.0)
    return p


class Arm(Drive):
    def __init__(self, m, t, points):
        arm = g.IK(m, 1)
        left = g.IK(m, 0).solve([-0.393, 0.021, 0.145], np.eye(3))
        q = None
        path = []
        end = points[-1, 0]
        times = np.linspace(0, end, round(end * 24) + 1)
        rows = PchipInterpolator(points[:, 0], points[:, 1:])(times)
        for t0, (*xyz, a, c) in zip(times, rows, strict=True):
            p, R = grasp(xyz, a)
            try:
                q = arm.solve(p, R, q)
            except RuntimeError as e:
                raise RuntimeError(f"knot {t0} at {p} {a}") from e
            path.append(np.r_[left, g.GRIP, q, FOLD + c * ADD])
        spl = CubicSpline(times, path, axis=0, bc_type="clamped")
        self.pos, self.vel, self.acc = [spl(np.minimum(t, end), j) for j in range(3)]
        self.vel[t > end] = self.acc[t > end] = 0.0
        self.kd = 1.5 * np.sqrt(self.gains * m.dof_armature[self.finger])
        self.forces = np.empty(m.nv)
        self.qdd = np.zeros(m.nv)
