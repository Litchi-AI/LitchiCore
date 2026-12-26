"""Wrist and finger planning for sequential pickup, insertion and closure.

Waypoints store time in seconds, XYZ in millimetres, grip parameter,
pitch in radians and yaw in degrees. The fingers use joint torques.
"""

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator

from demos.household.marker_unbundling.scene import right
from demos.industrial.insole_trimming import geometry as g

from .terminal import M, Y

END = 13.1


def first(x, control):
    a = 1.22
    b = a if control == "no-pinch" else 1.99
    end = -0.63 + (1.0 if control == "short" else 0)
    out = end + 0.6
    y = Y / M
    return [
        [0, x, -82, 68, a, 0, 0],
        [0.54, x, -82, 8.9, a, 0, 0],
        [0.6, x, -82, 8.9, a, 0, 0],
        [0.88, x, -82, 8.9, b, 0, 0],
        [0.99, x, -82, 8.9, b, 0, 0],
        [1.47, x, -82, 68, b, 0, 0],
        [1.92, 48, -47, 69, b, -0.205, -1.80],
        [2.32, 4, y, 48, b, -0.205, -2.55],
        [2.56, 1.65, y, 24.2, b, -0.205, -2.55],
        [2.78, end, y, 23.2, b, -0.205, -2.55],
        [3.05, end, y, 18.2, b, 0.009, -2.55],
        [3.19, out, y, 18.2, b, 0.009, -2.55],
        [3.42, out, y, 18.2, a, 0, -2.55],
        [3.52, out, y, 18.2, a, 0, -2.55],
    ]


def second(pick):
    # Offset the pinch toward the high end so the middle finger clears
    # the first cell. The flat end of this cell points toward +X.
    off = -12.0
    pitch = 0.37
    yaw = -2.55
    tilt = g.rot("z", np.deg2rad(yaw)) @ g.rot("y", pitch)
    delta = tilt @ np.array([off, 0.0, 2.2])
    x = pick + off
    a = 1.22
    b = 1.99

    def angle(t, X, Z, k):
        return [t, X + delta[0], -Y / M + delta[1] - 0.46, Z + delta[2], k, pitch, yaw]

    return [
        [3.96, 30, -14, 75, a, 0, -2],
        [4.38, x, -19, 61, a, 0, 0],
        [4.79, x, -19, 8.9, a, 0, 0],
        [4.84, x, -19, 8.9, a, 0, 0],
        [5.09, x, -19, 8.9, b, 0, 0],
        [5.20, x, -19, 8.9, b, 0, 0],
        [5.61, x, -19, 69, b, 0, 0],
        [6.03, 48, -6, 73, b, pitch * 0.7, yaw * 0.6],
        angle(6.34, -2, 45, b),
        angle(6.58, -1.4, 25.95, b),
        angle(6.76, 0.4, 25.6, b),
        angle(6.81, 0.4, 25.6, b),
        angle(6.99, 0.4, 25.6, a),
        angle(7.06, 0.4, 25.6, a),
        angle(7.28, 0.4, 52, a),
    ]


def press(control):
    # Two changes of support. Slip the sleeve past the top edge of the
    # positive terminal, then push the button past it and into the bay.
    # Keep the pad moving toward the spring before driving the cell down.
    points = [
        (7.55, 0, 47),
        (7.69, 0, 39.35),
        (7.73, 0, 39.2),
        (7.85, 2.45, 38.8),
        (7.965, 2.45, 35.0),
        (8.0, 2.45, 34.8),
        (8.13, 6.5, 34.65),
        (8.19, 6.5, 34.15),
        (8.29, 6.5, 31.0),
        (8.33, 6.5, 31.0),
        (8.46, 5.45, 43),
        (8.54, 5.45, 61),
    ]
    return [
        [t, -16.1 + dx, 38.0, z + (16 if control == "no-press" else 0), 0.25, 0, 0]
        for t, dx, z in points
    ]


def close_lid(x, y, control):
    # Oppose the two skirts, lower the four tabs into the entry gaps, and
    # slide the cap back toward the handle to engage the retaining lips.
    a = -0.62
    grip = 0.11
    align = -0.55
    start = 7.2
    end = start if control == "no-slide" else 0.92
    return [
        [9.03, x, y, 65, a, 0, 0],
        [9.44, x, y, 9.65, a, 0, 0],
        [9.52, x, y, 9.65, a, 0, 0],
        [9.77, x, y, 9.65, grip, 0, 0],
        [9.84, x, y, 9.65, grip, 0, 0],
        [10.26, x, y, 69, grip, 0, 0],
        [10.75, 40, 20, 73, grip, 0, align * 0.7],
        [11.04, start, 0.09, 47, grip, 0, align],
        [11.29, start, 0.09, 22.35, grip, 0, align],
        [11.42, start, 0.09, 20.23, grip, 0, align],
        [11.53, start, 0.09, 20.23, grip, 0, align],
        [11.84, end, 0.09, 20.23, grip, 0, align],
        [11.90, end, 0.09, 20.23, grip, 0, align],
        [12.13, end, 0.09, 20.23, a, 0, align],
        [12.52, end, 0.09, 72, a, 0, 0],
        [12.90, 75, 42, 94, a, 0, 0],
        [END, 85, 48, 95, a, 0, 0],
    ]


def path(m, side, control):
    ik = g.IK(m, side)
    if side:
        pts = (
            first(m.qpos0[67] / M, control)
            + second(m.qpos0[81] / M)
            + press(control)
            + close_lid(*m.qpos0[74:76] / M, control)
        )
    else:
        pts = [
            [t, -130, 0, h, k, 0, 0]
            for t, h, k in [
                (0, 70, -0.8),
                (0.45, 11, -0.8),
                (0.69, 11, 0.33),
                (12.12, 11, 0.33),
                (12.46, 11, -0.8),
                (12.95, 75, -0.8),
                (END, 75, -0.8),
            ]
        ]
    pts = np.array(pts)
    t = np.arange(0, END + 0.001, 0.05)
    targets = PchipInterpolator(pts[:, 0], pts[:, 1:])(t)
    q = None
    qs = []
    for j, (x, y, z, k, angle, yaw) in zip(t, targets, strict=True):
        rot = g.rot("y", angle)
        pt = np.array([x, y, z]) * M
        if side:
            if j < 3.52:
                yaw = -2.55 * np.clip((j - 1.5) / 0.6, 0, 1)
            rot = g.rot("z", np.deg2rad(yaw)) @ rot
            pt += rot @ [-0.0069, 0.0, 0.0]
            rot = rot @ g.rot("z", np.pi / 2)
        q = ik.solve(pt, rot, q)
        fingers = right(k) if side else g.GRIP + k * (g.SHUT - g.GRIP)
        if side:
            fingers[13:17] = [0.12, 0.12, 1.53, 1.22]
            fingers[18:22] = [0.12, 0.135, 1.53, 1.22]
            # Fold the idle index back during the second approach to clear
            # the far end of the cell. The thumb and middle maintain the pinch.
            curl = np.clip(min((j - 5.36) / 0.55, (7.55 - j) / 0.42), 0, 1)
            curl = curl * curl * (3 - 2 * curl)
            fingers[5:9] += curl * (np.array([0.12, -0.12, 1.53, 1.22]) - fingers[5:9])
        qs.append(np.r_[q, fingers])
    return CubicSpline(t, qs, axis=0)
