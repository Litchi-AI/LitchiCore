"""Only joint references. The platter coasts while the fingertips reset."""

import mujoco as mj
import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator

from litchisim.engine.robot.panda_pair import HOME
from litchisim.engine.robot.sharpa_wave import CLOSED, OPEN, REST, pitch, solve

from .model import BASE_Z, DECK, NOSE, PARK, RAD, N

SECONDS = 12.0


def squeeze(u):
    hand = CLOSED.copy()
    # Let the lower fingertips clear the compliant wall while the
    # index and thumb grasp the reinforced shoulder. Flex only once
    # the nozzle reaches the side, with the pinky supporting the tail.
    hand[9:17] += np.tile([0.080, 0.0, 0.025, 0.370], 2) * u
    hand[9:17] += np.tile([0.015, 0.0, -0.025, 0.046], 2)
    hand[18:] += np.array([0.014, 0.0, 0.046, 0.335]) * u
    hand[[12, 16, 21, 18]] -= np.array([0.17, 0.12, 0.15, 0.028]) * np.clip(
        -u, 0.0, 1.0
    )
    hand[18] = max(-0.1734, hand[18])
    return hand


def paths(turn=True, release=False, pressure=1.0, gap=0.00425, ungrasp=False):
    keys = []

    def key(t, p, angle=0.0, hand=CLOSED):
        if ungrasp or (release and t >= 5.5):
            hand = OPEN
        keys.append((t, np.r_[p, angle, hand]))

    def pipe(t, h, u, back=0.0):
        angle = 14.0
        tip = np.array([-RAD - gap - back, -0.014, BASE_Z + h])
        key(t, tip - pitch(angle) @ [NOSE, 0.0, 0.0], angle, squeeze(u))

    key(0, PARK + [0, 0, 0.084], hand=OPEN)
    key(0.15, PARK + [0, 0, 0.084], hand=OPEN)
    key(0.82, PARK, hand=OPEN)
    key(1.23, PARK, hand=squeeze(-1.22))
    key(1.48, PARK, hand=squeeze(-1.08))
    key(2.03, PARK + [0, 0, 0.084], hand=squeeze(-1.08))
    key(
        2.78,
        np.array([-0.112, 0.021, 0.194]) - pitch(14.0) @ [NOSE, 0.0, 0.0],
        14.0,
        squeeze(-1.08),
    )
    pipe(3.15, 0.043, -1.08, 0.011)
    pipe(3.26, 0.043, -1.055 if pressure > 0.0 else -1.08)
    start = -0.57 if pressure > 0.0 else -1.08
    pipe(3.55, 0.043, start)
    for t in (3.82, 4.7, 5.0, 5.5, 6.3, 7.6, 8.6, 9.08):
        f = (t - 3.55) / (9.08 - 3.55)
        pipe(t, 0.043 + f * 0.016, start + 1.165 * f * pressure)
    pipe(9.32, 0.060, start + 1.165 * pressure - 0.14)
    key(
        9.82,
        np.array([-0.116, 0.029, 0.212]) - pitch(14.0) @ [NOSE, 0.0, 0.0],
        14.0,
        squeeze(start + 1.165 * pressure - 0.14),
    )
    key(10.74, PARK + [0, 0, 0.08], hand=squeeze(start + 1.165 * pressure - 0.14))
    key(11.32, PARK + [0, 0, 0.002], hand=squeeze(start + 1.165 * pressure - 0.14))
    key(11.76, PARK, hand=OPEN)
    key(SECONDS, PARK + [0, 0, 0.017], hand=OPEN)
    right = []
    u = 1.0
    touch = REST.copy()
    touch[6] -= 0.08
    touch[13] -= 0.070

    def stroke(t, y, z):
        right.append(
            (
                t,
                np.r_[
                    0.143,
                    y * u + 0.020,
                    DECK + 0.0625 + z + (0 if turn else 0.024),
                    0.0,
                    touch,
                ],
            )
        )

    stroke(0, 0.07, 0.052)
    stroke(2.4, 0.07, 0.052)
    for j in range(5):
        t = 2.89 + 1.37 * j
        u = [1.02, 1.07, 1.18, 1.23, 1.19][j]
        stroke(t, 0.084, 0.010)
        stroke(t + 0.18, 0.055, 0.00020)
        stroke(t + 0.460, -0.047, 0.00020)
        stroke(t + 0.630, -0.087, 0.013)
        stroke(t + 0.96, -0.006, 0.040)
    u = 1.0
    stroke(10.25, 0.072, 0.058)
    stroke(SECONDS, 0.072, 0.058)
    return [
        PchipInterpolator([t for t, v in path], [v for t, v in path])
        for path in (keys, right)
    ]


def plan(m, hz, **kwargs):
    d = mj.MjData(m)
    d.qpos[:7] = d.qpos[29:36] = HOME
    jac = np.zeros((6, m.nv))
    paths_ab = paths(**kwargs)
    times = np.arange(round(SECONDS * 50) + 1) / 50.0
    q = []
    for t in times:
        for a, path in enumerate(paths_ab):
            err = solve(m, d, jac, a, path(t))
            if err > 1e-4:
                raise ValueError(
                    f"IK {a} at {t}, {err:.6f}, {d.qpos[29 * a : 29 * a + 7]}"
                )
        q.append(d.qpos[:N].copy())
    ref = CubicSpline(times, q)
    u = np.arange(round(SECONDS * hz)) / hz
    return np.c_[ref(u), ref(u, 1)]
