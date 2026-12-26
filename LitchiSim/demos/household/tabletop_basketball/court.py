"""Moulded cabinet and printed maple half-court. All labels are physical markings."""

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from demos.household.bead_sweeping.tools import rounded
from demos.industrial.measure_board.finishes import MAPS, printed
from litchisim.render.ovrtx.workshop import tube

from .scene import BOARD, FRONT, HOOP, PIVOT, RIM, W, circle, deck

TEAL = (0.014, 0.22, 0.18)
BLUE = (0.014, 0.047, 0.068)
MILK = (0.925, 0.864, 0.688)
RED = (0.86, 0.055, 0.019)
TANGERINE = (0.984, 0.238, 0.026)
GOLD = (0.86, 0.49, 0.106)
SILVER = (0.62, 0.64, 0.668)
BLACK = (0.018, 0.019, 0.024)
LINE = (0.88, 0.862, 0.777)
MAPLE = (0.795, 0.404, 0.106)


def artwork():
    # Piecewise grain offsets give each strip its own figuring.
    wood = ImageOps.grayscale(Image.open(MAPS / "oak_albedo.jpg")).resize((1440, 1188))
    grain = np.asarray(wood, dtype=float)
    grain = (grain - grain.mean()) / (grain.std() + 0.01)
    rng = np.random.default_rng(573)
    maple = np.zeros((*grain.shape, 3))
    for j in range(18):
        h = slice(66 * j, 66 * (j + 1))
        v = np.roll(grain[h], int(rng.integers(0, 1440)), axis=1)
        shade = 1 + 0.032 * v + rng.uniform(-0.07, 0.046)
        maple[h] = shade[:, :, None] * [229, 170, 94]
        maple[h.start] *= 0.67
        maple[h.stop - 1] *= 0.86
        maple[h, int(rng.integers(40, 1410))] *= 0.77
    im = Image.fromarray(np.uint8(maple.clip(0, 255)))
    pen = ImageDraw.Draw(im, "RGBA")
    white = (255, 243, 206, 248)
    ink = (10, 58, 61, 240)
    orange = (219, 65, 19, 227)
    pen.rectangle((0, 0, 1439, 1187), outline=ink, width=50)
    pen.rectangle((48, 48, 1392, 1140), outline=white, width=11)
    pen.rectangle((48, 319, 735, 869), fill=ink, outline=white, width=11)
    pen.ellipse((465, 324, 1005, 864), outline=white, width=10)
    pen.arc((-392, -21, 1300, 1209), -65, 65, fill=white, width=13)
    pen.arc((1280, 416, 1628, 772), 90, 270, fill=white, width=13)
    pen.arc((178, 404, 556, 784), -90, 90, fill=white, width=11)
    for x in range(201, 701, 123):
        for y, s in ((320, -1), (868, 1)):
            pen.line((x, y, x, y + 40 * s), fill=white, width=13)
    for y in (112, 1075):
        for i in range(3):
            x = 1168 + 64 * i
            pen.polygon(
                [(x, y - 32), (x + 38, y - 32), (x + 15, y + 32), (x - 23, y + 32)],
                fill=orange,
            )
    return im


def court(sc):
    sc.parent = sc.anchor(sc.m.body("court").id)
    for paint in [BLUE, TEAL, MILK, RED, TANGERINE]:
        sc.finishes[paint, ""] = (0.074, {"maps": "mould", "rough": 0.34, "coat": 0.25})
    sc.finishes[GOLD, "metal"] = (0.066, {"rough": 0.27, "metal": 0.86})
    for y in (-0.101, 0.101):
        for x in (-0.223, 0.134):
            sc.disk([x, y, 0.002], 0.012, 0.004, BLACK, "rubber")
    for x, w, h, c in [(-51, 420, 242, BLUE), (187, 134, 120, BLUE)]:
        rounded(sc, [x, 0, 12], [w, h, 16], 19, c, bevel=3)
        rounded(
            sc, [x, 0, 18 if x < 0 else 17.75], [w - 2, h - 2, 5], 18, TEAL, bevel=2
        )
    x0 = BOARD + 0.006
    x1 = FRONT
    poly = np.array(
        [[x0, -W, deck(x0)], [x1, -W, deck(x1)], [x1, W, deck(x1)], [x0, W, deck(x0)]]
    )
    f = np.array([[0, 1, 2], [2, 3, 0]])
    floor = sc.geo(poly, f, MAPLE, "", sc.parent)
    printed(
        sc,
        floor,
        MAPLE,
        np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float),
        artwork(),
        "parquet.png",
        0.435,
        coat=0.19,
    )
    for s in (-1, 1):
        y = s * (W + 0.004)
        # Short return walls and the orange rub rail.
        rounded(sc, [-110, y * 1000, 68], [288, 8, 103], 3.9, TEAL, bevel=1.5)
        rounded(sc, [-110, y * 1000, 119], [288, 9, 4.2], 3.9, MILK, bevel=1.6)
        yy = y + s * 0.0041
        sc.box([-0.111, yy, 0.031], [0.265, 0.0004, 0.005], MILK, "")
        sc.box([-0.111, yy, 0.04], [0.265, 0.0004, 0.006], TANGERINE, "")
        # Raised diagonal ribs moulded into the side panels.
        for a in range(5):
            x = -0.21 + 0.017 * a
            sc.mesh(
                *tube(np.array([[x, yy, 0.058], [x + 0.019, yy, 0.1]]), 0.0024),
                TEAL,
                "",
                smooth=True,
            )
        for x in (-0.23, 0.014):
            sc.disk([x, yy, 0.099], 0.0046, 0.0013, GOLD, axis="y")
    rounded(sc, [31, 0, 43], [6, 222, 44], 2.8, BLUE)
    rounded(sc, [31, 0, 64], [7, 222, 3.6], 3, MILK)
    backboard(sc)
    for s in (-1, 1):
        y = 0.021 * s
        rounded(sc, [42, 1000 * y, 42], [18, 8, 50], 3, BLUE)
        sc.disk([PIVOT[0], y, PIVOT[2]], 0.009, 0.008, BLUE, "", axis="y")
        sc.disk([PIVOT[0], y + 0.004 * s, PIVOT[2]], 0.0055, 0.003, GOLD, axis="y")
    sc.disk(PIVOT, 0.005, 0.044, SILVER, axis="y")
    sc.box([0.047, 0, 0.042], [0.014, 0.026, 0.044], BLUE, "")
    for s in [-1, 1]:
        sc.box([0.16, 0.05 * s, 0.02065], [0.154, 0.003, 0.00085], GOLD, "metal")
    # Recessed trim in the return housing.
    for i in [-1, 1]:
        for j in range(3):
            y = i * (0.076 + j * 0.012)
            sc.box(
                [0.091, y, 0.02064],
                [0.104, 0.0041, 0.0005],
                (TANGERINE, MILK, BLUE)[j],
                "",
            )
        for x in (0.057, 0.138):
            sc.disk([x, 0.106 * i, 0.0206], 0.0043, 0.0014, GOLD, axis="z")
            sc.box([x, 0.106 * i, 0.02132], [0.004, 0.0008, 0.00018], BLUE, "")
    for x in (0.227, 0.235, 0.243):
        rounded(sc, [x * 1000, 0, 20], [4, 54, 1.7], 1.6, BLACK)


def backboard(sc):
    x = BOARD + 0.006

    def plate(depth, width, bottom, top, r, c):
        # Radius is measured in the board plane.
        class Board:
            def mesh(self, v, f, *args, **kw):
                sc.mesh(v[:, [2, 0, 1]] + [BOARD, 0, 0], f, *args, **kw)

        rounded(
            Board(),
            [0, (top + bottom) / 2, depth],
            [width, top - bottom, 12 if not depth else 2],
            r,
            c,
            bevel=0.65,
        )

    rounded(sc, [BOARD * 1000, 0, 191], [12, 224, 251], 5, BLUE, bevel=1.6)
    for depth, width, bot, top, c in [
        (0, 225, 182, 349, BLUE),
        (5.6, 220, 186, 346, MILK),
        (6.1, 210, 191, 341, RED),
        (6.55, 201, 195, 337, BLUE),
    ]:
        plate(depth, width, bot, top, 13, c)
    for z in [0.227, 0.293]:
        sc.box([x + 0.002, 0, z], [0.001, 0.114, 0.005], MILK, "")
    for y in [-0.0545, 0.0545]:
        sc.box([x + 0.002, y, 0.26], [0.001, 0.005, 0.066], MILK, "")
    for s in [-1, 1]:
        for z in [0.208, 0.324]:
            sc.disk([x + 0.0022, 0.086 * s, z], 0.0032, 0.002, GOLD, axis="x")
        for j in range(3):
            y = (0.029 + j * 0.018) * s
            sc.box(
                [x + 0.002, y, 0.315],
                [0.001, 0.015, 0.0038],
                (GOLD, TANGERINE, RED)[j],
                "",
            )
    t = np.arange(10) * np.pi / 5 + np.pi / 2
    d = np.tile([0.013, 0.0058], 5)
    pts = np.c_[0 * t + x + 0.0025, d * np.cos(t), 0.315 + d * np.sin(t)]
    sc.mesh(
        np.vstack((pts, [x + 0.0025, 0, 0.315])),
        np.array([[10, i, (i + 1) % 10] for i in range(10)]),
        GOLD,
        "metal",
    )
    sc.box([x + 0.006, 0, 0.222], [0.008, 0.043, 0.023], RED, "")
    sc.box([x + 0.014, 0, 0.228], [0.022, 0.028, 0.0055], RED, "")
    for y in [-0.016, 0.016]:
        sc.disk([x + 0.0105, y, 0.219], 0.002, 0.002, SILVER, axis="x")
    ring = circle(HOOP, RIM, 128)
    sc.mesh(*tube(np.vstack([ring, ring[0]]), 0.003, 18), RED, "", smooth=True)
