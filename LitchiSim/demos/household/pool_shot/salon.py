"""Cloth, cushion noses, polished rails and lined drop pockets."""

import itertools

import numpy as np

from demos.household.bead_sweeping.tools import rounded
from litchisim.render.ovrtx.workshop import tube

from .finish import BRASS, BROWN, DARK, FELT, PEARL, RAIL, WALNUT
from .scene import LEN, M


def box(sc, p, s, c, k=""):
    sc.box(np.asarray(p) * M, np.asarray(s) * M, c, k)


def piping(sc, p, q, r, color, finish=""):
    sc.mesh(*tube(M * np.array([p, q], float), M * r, n=20), color, finish, smooth=True)


def table(sc):
    L = LEN
    box(sc, [L * 0.5, 0, -22], [L, 2 * (L - 59), 44], FELT)
    # A thick slate bed with the shelf ending at the cushion nose.
    box(sc, [L * 0.5, 0, -136], [L - 50, 2 * L - 46, 182], BROWN)
    for s in (-1, 1):
        box(sc, [L * 0.5, s * (L - 29.5), -22], [L - 120, 59, 44], FELT)
        box(sc, [L * 0.5, s * (L + 24), 18], [L - 164, 46, 38], RAIL)
        piping(sc, [87, s * (L + 5), 36], [L - 87, s * (L + 5), 36], 5, RAIL)
        rounded(sc, [L * 0.5, s * (L + 87), 25], [L - 147, 84, 30], 8, WALNUT, "", 3)
        box(sc, [L * 0.5, s * (L + 88), -91], [L - 143, 79, 200], WALNUT)
        for x in (0, L):
            a = 1 if x else -1
            y = s * (L - 82 + 64) * 0.5
            length = L - 82 - 64
            rounded(sc, [x + 24 * a, y, 19], [46, length, 39], 4, RAIL, "", 2.5)
            piping(sc, [x + 5 * a, s * 69, 36], [x + 5 * a, s * (L - 87), 36], 5, RAIL)
            rounded(sc, [x + 85 * a, y, 24], [88, length, 31], 4.0, WALNUT, "", 2.6)
            box(sc, [x + 81 * a, y, -92], [87, length, 200], WALNUT)
            for h, sz, c, k in [
                (8, 3, BRASS, "metal"),
                (2, 7, DARK, ""),
                (-21, 2, BRASS, "metal"),
                (-172, 4, DARK, ""),
            ]:
                box(sc, [x + 124.9 * a, y, h], [2, length, sz], c, k)
            box(sc, [x + 48 * a, y, 39.44], [2.6, length, 1], BRASS, "metal")
            for i in range(1, 4):
                pos = np.array([x + 79 * a, s * i * L / 4, 39.55])
                sc.mesh(
                    M
                    * (
                        pos
                        + np.array([[-5.5, 0, 0], [0, -12, 0], [5.5, 0, 0], [0, 12, 0]])
                    ),
                    np.array([[0, 1, 2], [0, 2, 3]]),
                    PEARL,
                )
            # Cast corner trim and the mouth in the unplayed corners.
            rounded(
                sc, [x + 52 * a, s * (L + 51), -42], [153, 151, 158], 19, DARK, "", 4
            )
            sc.disk(M * np.array([x + 14 * a, s * (L + 13), 37]), 0.065, 0.008, DARK)
            sc.disk(
                M * np.array([x + 14 * a, s * (L + 13), 41]),
                0.055,
                0.002,
                (0.002, 0.001, 0.001),
            )
            for dz in [-138, -71, 8]:
                box(sc, [x + 120 * a, s * (L + 33), dz], [9, 181, 5], BRASS, "metal")
            # Rosewood legs on brass shoes.
            cx = x - a * 143
            cy = s * (L - 180)
            rounded(sc, [cx, cy, -450], [164, 164, 630], 24, BROWN, "", 5)
            sc.disk(M * np.array([cx, cy, -764]), 0.081, 0.04, BRASS, "metal")
    for x, a in ((0, -1), (L, 1)):
        box(sc, [x + 45 * a, 0, -132], [140, 150, 14], DARK)
        box(sc, [x + 112 * a, 0, -63], [34, 136, 210], DARK)
        for s in [-1, 1]:
            rounded(sc, [x + 47 * a, s * 63, -46], [94, 10, 164], 3, DARK, "", 3)
            rounded(sc, [x + 102 * a, s * 74, 27], [55, 21, 33], 5, BRASS, "metal", 3)
            box(sc, [x + 76 * a, s * 65, 38], [52, 7, 5], DARK)
            sc.disk(M * np.array([x + a * 104, s * 74, 43.5]), 0.004, 0.0018, DARK)
            sc.disk(
                M * np.array([x + a * 104, s * 74, 44.5]),
                0.0028,
                0.0012,
                BRASS,
                "metal",
            )
        curve = np.array(
            [
                [5, -63],
                [78, -63],
                [87, -61],
                [94, -56],
                [99, -48],
                [100, -39],
                [100, 39],
                [99, 48],
                [94, 56],
                [87, 61],
                [78, 63],
                [5, 63],
            ]
        )
        arc = np.c_[x + a * curve[:, 0], curve[:, 1], np.full(len(curve), 37.0)] * M
        sc.mesh(*tube(arc, 0.0056, n=18), DARK, smooth=True)
        # A row of small stitches follows the leather collar.
        for p, q in itertools.pairwise(arc):
            n = max(1, int(np.linalg.norm(p - q) / 0.006))
            for j in range(n):
                v = np.array([p + (q - p) * (j + t) / n for t in (0.15, 0.70)]) + [
                    0,
                    0,
                    0.0056,
                ]
                sc.mesh(*tube(v, 0.00036, n=6), (0.43, 0.29, 0.16))


def room(sc):
    floor = (0.173, 0.117, 0.089)
    wall = (0.035, 0.057, 0.053)
    steel = (0.33, 0.376, 0.396)
    box(sc, [0, 0, -810], [14000, 14000, 60], floor)
    for side in ("left", "right"):
        p = sc.m.body(side + "_fr3v2_link0").pos / M
        x, y = p[:2]
        rounded(sc, [x, y, -21], [232, 235, 42], 12, steel, "metal", 2)
        rounded(sc, [x, y, -392], [182, 182, 705], 12, steel, "", 2)
        for dy in [-1, 1]:
            box(sc, [x, y + dy * 91, -393], [102, 3, 605], (0.061, 0.073, 0.085))
        for dx in [-1, 1]:
            box(sc, [x + dx * 91, y, -393], [3, 105, 595], (0.061, 0.073, 0.085))
        rounded(sc, [x, y, -753], [289, 294, 54], 18, steel, "metal", 3)
        for sx in [-1, 1]:
            for sy in [-1, 1]:
                sc.disk(
                    M * np.array([x + sx * 94, y + sy * 94, 2]),
                    0.008,
                    0.004,
                    BRASS,
                    "metal",
                )
    for v in [-1, 1]:
        box(sc, [0, v * 2600, 870], [6800, 108, 3600], wall)
        box(sc, [v * 2970, 0, 870], [110, 6300, 3600], wall)
        for z, s, c in [(-160, 1120, BROWN), (427, 48, WALNUT), (460, 5, BRASS)]:
            box(sc, [0, v * 2516, z], [6600, 59, s], c)
            box(sc, [v * 2886, 0, z], [60, 6180, s], c)
        for i in np.arange(-2800, 2800, 384):
            box(sc, [i, v * 2470, -160], [28, 39, 1090], WALNUT)
            box(sc, [v * 2840, i, -160], [38, 28, 1090], WALNUT)
    # Upright spare cues in the wall rack.
    for i in range(6):
        y = 330 + i * 71
        piping(sc, [-2798, y, -196], [-2798, y, 399], 15, WALNUT)
        piping(sc, [-2798, y, 398], [-2798, y, 1254], 9, PEARL)
    for z in (-228, 810):
        box(sc, [-2800, 507, z], [135, 465, 32], BROWN)
