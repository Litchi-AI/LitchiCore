"""Cloth, cushion noses, polished rails and lined drop pockets."""

import itertools

import numpy as np

from demos.household.bead_sweeping.tools import rounded
from litchisim.render.ovrtx.workshop import tube

from .finish import (
    BRASS,
    BROWN,
    DARK,
    FELT,
    FLOOR,
    GLASS,
    HIDE,
    LEATHER,
    MAPLE,
    PEARL,
    RAIL,
    WALL,
    WALNUT,
    chalk_face,
    print_frame,
)
from .scene import LEN, M

# Metres. The light layer places its emitters in these fittings.
PENDANTS = [(0.635, y, 0.965) for y in (-0.76, 0.0, 0.76)]
SCONCES = [(-0.33, 2.425, 0.6), (1.18, 2.425, 0.6), (-2.79, 1.62, 0.6)]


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
            piping(sc, [x + 5 * a, s * 65, 36], [x + 5 * a, s * (L - 87), 36], 5, RAIL)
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
        box(sc, [x + 45 * a, 0, -132], [140, 150, 14], HIDE)
        rounded(sc, [x + 112 * a, 0, -63], [34, 136, 210], 7, HIDE, "", 5)
        box(sc, [x - 23 * a, 0, -85], [2, 130, 80], HIDE)
        for s in [-1, 1]:
            rounded(sc, [x + 47 * a, s * 63, -46], [94, 10, 164], 3, HIDE, "", 3)
            box(sc, [x - 11 * a, s * 64, -86], [28, 10, 84], HIDE)
            rounded(sc, [x + 102 * a, s * 74, 27], [55, 21, 33], 5, BRASS, "metal", 3)
            box(sc, [x + 76 * a, s * 65, 38], [52, 7, 5], HIDE)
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
                [-2, -63],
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
                [-2, 63],
            ]
        )
        arc = np.c_[x + a * curve[:, 0], curve[:, 1], np.full(len(curve), 37.0)] * M
        sc.mesh(*tube(arc, 0.0056, n=18), HIDE, smooth=True)
        # Small stitches follow the leather collar and the outer edge of its backing.
        hem = np.array([[x + a * 121, -59, 42.1], [x + a * 121, 59, 42.1]]) * M
        for p, q in itertools.pairwise(arc + [0, 0, 0.0056]):
            stitch(sc, p, q)
        stitch(sc, *hem)


def stitch(sc, p, q):
    n = max(1, int(np.linalg.norm(p - q) / 0.006))
    for j in range(n):
        v = np.array([p + (q - p) * (j + t) / n for t in (0.15, 0.70)])
        sc.mesh(*tube(v, 0.00036, n=6), (0.43, 0.29, 0.16))


def room(sc):
    steel = (0.33, 0.376, 0.396)
    box(sc, [0, 0, -826], [5900, 5300, 60], DARK)
    for i in range(41):
        ends = np.clip(np.arange(-4, 4) * 1050 + i * 737 % 1050, -2650, 2650)
        for p, q in itertools.pairwise(ends):
            if q > p:
                y, w = (p + q) / 2, q - p - 2
                box(sc, [-2860 + i * 143, y, -788], [141, w, 16], FLOOR)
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
        box(sc, [0, v * 2600, 870], [5830, 108, 3600], WALL)
        box(sc, [v * 2970, 0, 870], [110, 5308, 3600], WALL)
        wainscot(sc, v, 0, 2865, 2521)
        wainscot(sc, v, 1, 2546, 2890)
    box(sc, [0, 0, 2700], [5900, 5300, 60], (0.42, 0.39, 0.33))
    gallery(sc)
    fittings(sc)


def wainscot(sc, side, axis, half, depth):
    """Framed panels, one board per bay, along a wall parallel to the given axis."""

    def put(at, d, z, w, t, h, color, kind=""):
        turn = -1 if axis else 1
        box(sc, [*[at, side * d][::turn], z], [*[w, t][::turn], h], color, kind)

    posts = np.arange(-(half // 460), half // 460 + 1) * 460
    for a, b in itertools.pairwise([-half, *posts, half]):
        put((a + b) / 2, depth, -469, b - a, 50, 622, BROWN)
        put((a + b) / 2, depth, -120, b - a - 1, 50, 76, WALNUT)
        if b - a > 200:
            put((a + b) / 2, depth - 28, -469, b - a - 130, 9, 490, BROWN)
    for a in posts:
        put(a, depth - 42, -469, 32, 34, 622, WALNUT)
    put(0, depth, -79, 2 * half, 50, 5, BRASS, "metal")


def turned(sc, center, profile, color, kind="", axis="z"):
    t = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    rings = [np.c_[r * np.cos(t), r * np.sin(t), np.full(48, z)] for r, z in profile]
    v = np.vstack(rings)
    if axis == "y":
        v = v[:, [0, 2, 1]]
    if axis == "x":
        v = v[:, [2, 0, 1]]
    i = np.arange(48 * (len(profile) - 1))
    j = np.where(i % 48 == 47, i - 47, i + 1)
    f = np.vstack([np.c_[i, j, i + 48], np.c_[j, j + 48, i + 48]])
    sc.mesh((v + center) * M, f, color, kind, smooth=True)


def fittings(sc):
    enamel = (0.012, 0.062, 0.04)
    x = PENDANTS[0][0] / M
    piping(sc, [x, -1000, 1370], [x, 1000, 1370], 13, BRASS, "metal")
    for y in (-620, 620):
        piping(sc, [x, y, 1370], [x, y, 2672], 7, BRASS, "metal")
    for p in PENDANTS:
        c = np.array(p) / M
        piping(sc, c + [0, 0, 150], c + [0, 0, 405], 6, BRASS, "metal")
        turned(sc, c, [(182, -32), (176, -8), (120, 62), (52, 118), (34, 158)], enamel)
        turned(sc, c, [(178, -31), (172, -8), (116, 58), (48, 112), (0, 114)], PEARL)
    for x, y, z in SCONCES:
        c = np.array([x, y, z]) / M
        axis = "y" if y > 2 else "x"
        back = np.array([0, 121, 0]) if axis == "y" else np.array([-122, 0, 0])
        size = -9 if axis == "y" else 9
        plate = [(0, size), (38, size), (46, size / 2), (48, 0)]
        turned(sc, c + back + [0, 0, -95], plate, BRASS, "metal", axis)
        elbow = np.array([back + [0, 0, -95], back * 0.35 + [0, 0, -103], [0, 0, -88]])
        piping(sc, c + elbow[0], c + elbow[1], 6, BRASS, "metal")
        piping(sc, c + elbow[1], c + elbow[2], 6, BRASS, "metal")
        turned(sc, c, [(8, -90), (30, -74), (43, -46), (39, -40)], BRASS, "metal")
        a = np.linspace(-np.pi / 2, np.pi / 2, 17)
        globe = list(zip(48 * np.cos(a), 48 * np.sin(a), strict=True))
        turned(sc, c, globe, GLASS)
    # Panelled service door in the far corner, standing on the floor.
    for x, w in [(1905, 70), (2795, 70)]:
        box(sc, [x, 2508, 215], [w, 78, 1990], WALNUT)
    box(sc, [2350, 2508, 1245], [960, 78, 70], WALNUT)
    box(sc, [2350, 2520, 215], [820, 50, 1990], BROWN)
    for z, h in [(-390, 560), (520, 960)]:
        for dx in (-195, 195):
            rounded(sc, [2350 + dx, 2492, z], [300, 14, h], 5, WALNUT, "", 3)
    turned(
        sc,
        [2010, 2495, 150],
        [(0, -50), (22, -44), (27, -26), (10, -9), (31, 0)],
        BRASS,
        "metal",
        "y",
    )
    # Framed studies of cushion angles, hung slightly unevenly.
    for j, (x, z, w, h) in enumerate(
        [(120, 640, 430, 300), (640, 655, 300, 390), (-1960, 700, 640, 330)]
    ):
        for sx, sz, dx, dz in [(w + 44, 22, 0, h / 2 + 11), (22, h, w / 2 + 11, 0)]:
            for a in (-1, 1):
                box(sc, [x + a * dx, 2532, z + a * dz], [sx, 26, sz], WALNUT)
        print_frame(sc, [x, 2536, z], w, h, j)
    # A used cube of chalk on the wood, clear of the cushion.
    blue = (0.045, 0.19, 0.33)
    a = 0.3
    turn = np.array([[np.cos(a), np.sin(a), 0], [-np.sin(a), np.cos(a), 0], [0, 0, 1]])
    spot = np.array([1356, -208, 40.2])
    for size, z, color in [
        ([22, 22, 17], 8.5, (0.03, 0.1, 0.2)),
        ([22.2, 22.2, 1.5], 14.4, (0.3, 0.37, 0.4)),
        ([21.6, 21.6, 4.6], 19.3, blue),
    ]:
        cube = np.array(list(itertools.product([-0.5, 0.5], repeat=3))) * size
        f = np.array(
            [[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1]]
            + [[2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]]
        )
        sc.mesh(((cube + [0, 0, z]) @ turn + spot) * M, f, color, "rubber")
    face = np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]]) * 10.8
    chalk_face(sc, (face + [0, 0, 21.7]) @ turn + spot)


def gallery(sc):
    # Rear wall, looking past the open bridge. Plinth, seat and padded back.
    for x in (-2112, 335):
        box(sc, [x, 2245, -597], [1190, 380, 366], BROWN)
        rounded(sc, [x, 2198, -372], [1235, 478, 84], 29, LEATHER, "", 23)
        for i in range(-4, 5):
            rounded(sc, [x + i * 137, 2390, -82], [136, 94, 496], 18, LEATHER, "", 14)
        rounded(sc, [x, 2390, 178], [1240, 103, 24], 10, WALNUT)
    # Two shallow wall shelves. A cue's bumper rests on the lower shelf.
    for z in (-240, 790):
        box(sc, [-901, 2440, z], [730, 112, 32], WALNUT)
    for x in (-1204, -598):
        box(sc, [x, 2521, 380], [50, 50, 912], BROWN)
        box(sc, [x, 2468, 742], [50, 56, 64], BROWN)
    for i, x in enumerate([-1170, -1095, -1020, -870, -795, -720, -645]):
        handle = (BROWN, DARK, WALNUT)[i % 3]
        for a, b, r, color in [
            (-224, -182, 15, DARK), (-182, 238, 15, handle),
            (238, 253, 13, PEARL), (253, 774, 10, MAPLE),
            (806, 1216, 8, MAPLE), (1216, 1232, 7, PEARL),
        ]:
            piping(sc, [x, 2420, a], [x, 2420, b], r, color)
    # A rail-height drinks ledge with brackets fixed to the plaster.
    box(sc, [-2110, 2466, 339], [1290, 160, 30], WALNUT)
    for x in (-2530, -1610):
        box(sc, [x, 2486, 275], [31, 120, 98], BROWN)
