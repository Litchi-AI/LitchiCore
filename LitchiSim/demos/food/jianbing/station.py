"""Free serving spoon, dipping vessel, and torque-controlled shot plans."""

from itertools import pairwise

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator

from demos.household.watercolor.motion import CLOSE, INITIAL
from demos.household.watercolor.scene import OFFSET

from .motion import strokes
from .scene import CENTER, EDGE, M, g, make, orient

PARK = np.array([199.0, 38.0, 82.0, -0.33])
BOWL = np.array([-311.0, -14.0, 0.0])
DEPTH = 117.0
BR = 87.0
FILL = 96.0
PITCH = 0.82
MOUNT = g.rot("y", -PITCH)
HANDLE = np.array([82.0, 0.0, 88.0])
SPOON = -MOUNT.T @ HANDLE
S0 = np.array([-317.0, -25.0, 186.0, 0.08, 0.0])
POUR = 6.37
DUR = 15.2


def pose(q):
    return g.rot("z", np.pi + q[3]) @ g.rot("x", q[4])


def shank(radius):
    a = np.array([-44.0, 0.0, 0.0])
    b = SPOON + MOUNT.T @ [radius - 0.3, 0.0, -1.5]
    direction = (a - b) / np.linalg.norm(a - b)
    return (a + b) * 0.5, np.linalg.norm(a - b), np.arctan2(direction[0], direction[2])


def setup(shot="base", hz=3000):
    radius = {"base": 36.0, "egg": 26.4, "green": 25.5, "seed": 30.0}[shot]

    def build(obj, part):
        b = obj("vessel", BOWL, np.eye(3))
        part(b, "footring", [0, 0, 4], [BR + 2.0, 4], 390, "cylinder", 0.72)
        for j in range(24):
            a = np.pi * j / 12
            part(
                b,
                "wall" + str(j),
                [(BR + 1.5) * np.cos(a), (BR + 1.5) * np.sin(a), 0.5 * (DEPTH + 8)],
                [1.5, (BR + 3) * np.tan(np.pi / 24), 0.5 * (DEPTH - 8)],
                11,
                euler=[0, 0, a],
            )
        u = pose(S0)
        b = obj("ladle", S0[:3] + u @ HANDLE, u @ MOUNT)
        part(b, "wood", [2, 0, 0], [47, 6.25, 5.9], 9, mu=1.14)
        part(b, "end", [63, 0, 0], [5.5, 14], 2.5, "cylinder", euler=[0, np.pi / 2, 0])
        p, length, angle = shank(radius)
        part(b, "steel", p, [3.9, length * 0.5], 4, "cylinder", euler=[0, angle, 0])
        # Open shell approximated by two rings of tangent plates.
        for k in range(2):
            u = (k + 0.5) * np.pi / 4
            for j in range(12):
                a = np.pi * j / 6
                axis = g.rot("z", a) @ g.rot("y", np.pi / 2 - u)
                centre = SPOON + MOUNT.T @ axis[:, 0] * (radius + 0.3) * np.cos(
                    np.pi / 8
                )
                from scipy.spatial.transform import Rotation

                part(
                    b,
                    f"bowl{k}_{j}",
                    centre,
                    [0.58, (radius + 1) * np.sin(u) * 0.272, (radius + 1) * 0.39],
                    0.78,
                    quat=Rotation.from_matrix(MOUNT.T @ axis).as_quat(
                        scalar_first=True
                    ),
                )

    return make(hz, start=PARK, station=build), radius * M


def ladle(shot, control):
    if shot == "green":
        targets = np.array(
            [
                [0, *S0],
                [0.24, *S0],
                [0.81, -281, -4, 216, 0.44, 0.0],
                [1.74, -152, 15, 187, 0.86, -0.04],
                [2.29, -122, 21, 166, 0.87, -0.72],
                [2.99, -90, 13, 159, 0.80, -1.22],
                [3.43, -43, 15, 157, 0.71, -1.36],
                [3.95, 10, 19, 164, 0.59, -1.57],
                [4.55, 53, 22, 184, 0.46, -1.78],
                [4.95, 60, 28, 192, 0.40, -1.91],
                [5.36, 39, 36, 187, 0.41, -1.82],
                [5.99, -102, -4, 214, 0.55, -0.51],
                [6.64, -272, -8, 224, 0.55, -0.03],
                [7.18, -311, -14, 179, 0.32, 0.0],
                [DUR, -311, -14, 179, 0.32, 0.0],
            ]
        )
        if control == "level":
            targets[:, 5] = 0.0
        return targets
    dip = 155.0 if control == "miss" else 81.0
    angle = 0.0 if control == "level" else 1.0
    return np.array(
        [
            [0, *S0],
            [0.2, *S0],
            [0.79, -318, -27, dip, 0.08, -0.12],
            [1.32, -305, 2, dip, 0.26, 0.0],
            [2.08, -296, 2, 203, 0.48, 0.0],
            [2.45, -252, 1, 209, 0.58, 0.0],
            [3.58, -60, 15, 177, 0.86, 0.0],
            [3.92, -46, 29, 147, 0.92, -0.05 * angle],
            [4.42, -44, 32, 139, 0.89, -0.36 * angle],
            [5.04, -40, 34, 145, 0.65, -1.17 * angle],
            [5.30, -33, 20, 158, 0.57, -1.36 * angle],
            [5.68, -132, 5, 195, 0.78, -0.83 * angle],
            [6.35, -267, -3, 211, 0.86, -0.09 * angle],
            [6.95, -311, -13, 201, 0.87, 0.0],
            [7.55, -311, -14, 164, 0.87, 0.0],
            [DUR, -311, -14, 164, 0.87, 0.0],
        ]
    )


def blade(shot, control):
    if shot == "green":
        return np.array([[0, *PARK], [DUR, *PARK]])
    curve = strokes()
    curve[:, 0] += POUR
    curve = np.vstack([[0, *PARK], [5.37, *PARK], [5.93, 38, 26, 76, -0.13], curve])
    if shot == "egg":
        # A shorter sweep keeps the egg away from the thin outer edge.
        curve[3:, 1:3] *= 0.87
        curve[3:, 3] += np.maximum(0.0, 1.0 - curve[3:, 3] / 16.0) * 1.33
    if control == "high":
        curve[3:, 3] += 20.0
    return curve


def plans(m, shot="base", control="default"):
    paths = []
    for side in (0, 1):
        keys = blade(shot, control) if side else ladle(shot, control)
        times = np.unique(
            np.round(
                np.concatenate(
                    [
                        np.arange(max(0, a - 0.15), b + 0.15, 0.05)
                        if np.any(x != y)
                        else np.array([a, b])
                        for (a, *x), (b, *y) in pairwise(keys)
                    ]
                ),
                4,
            )
        )
        times = times[(times >= 0) & (times <= DUR)]
        poses = PchipInterpolator(keys[:, 0], keys[:, 1:])(times)
        ik = g.IK(m, side)
        q = np.array([-1.42, 1.02, 1.06, -2.09, -0.07, 2.25, -2.74]) if side else None
        targets = []
        for t, state in zip(times, poses, strict=True):
            if side:
                r = orient(state[3])
                p = CENTER + state[:3] - r @ (EDGE + OFFSET)
                mat = r @ g.rot("z", np.pi / 2)
            else:
                u = pose(state)
                mat = u @ MOUNT
                p = state[:3] + u @ HANDLE - mat @ (OFFSET * [1, -1, 1])
            try:
                q = ik.solve(p * M, mat, q)
            except RuntimeError as exc:
                raise RuntimeError((t, state)) from exc
            targets.append(q)
        arm = CubicSpline(times, targets, bc_type="clamped")
        t = np.arange(round(DUR * 20) + 1) / 20
        close = CLOSE if side else 2.19
        k = np.interp(
            t,
            [0, 0.08, 0.22],
            [INITIAL, close, -0.35 if control == "release" and not side else close],
        )
        paths.append(
            CubicSpline(
                t,
                np.c_[arm(t), g.GRIP + k[:, None] * (g.SHUT - g.GRIP)],
                bc_type="clamped",
            )
        )
    return paths
