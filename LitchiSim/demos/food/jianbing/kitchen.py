"""Kitchen surfaces and counter dressing outside the swept volume (mm)."""

from pathlib import Path

import numpy as np
from pxr import Vt
from scipy.ndimage import gaussian_filter as gaussian_filter
from scipy.spatial.transform import Rotation

from demos.household.bead_sweeping.tools import panels, rounded
from demos.household.toothpaste.objects import finish, profile
from demos.household.watercolor.appearance import encode, linear, texture

from .surfaces import noise, relief, steel, wiped_iron
from .scene import EDGE, LENGTH, RAD, THICK, TILT, M, g

BRUSHED = linear("9fa4a8")
BEECH = linear("c78a50")
GRIP = linear("292725")
COUNTER = linear("888886")
IRON = linear("302e2d")


def ring(sc, base, rows, c, material="", n=88, closed=False):
    v = profile([(z, r, r) for z, r in rows], n)
    sc.mesh(
        (np.roll(v, 2, axis=-1).reshape(-1, 3) + base) * M,
        panels(len(rows), n, loop=closed, caps=not closed),
        c,
        material,
        smooth=True,
    )


def tile(sc, file, data):
    folder = Path(sc.s.GetRootLayer().realPath).parent
    encode(folder / file, data)
    return "./" + file


def kitchen(sc, hot):
    # Replay supplies one planar, face-varying worktop. Span it once so there
    # is no repeat boundary in a moving reflection.
    bench = next(p for p in sc.s.Traverse() if p.HasAttribute("primvars:st"))
    uv = bench.GetAttribute("primvars:st")
    coords = np.asarray(uv.Get())
    coords = (coords - coords.min(0)) / np.ptp(coords, axis=0)
    uv.Set(Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(0.99 * coords + 0.005, "f")))
    tile(sc, "wood_diffuseColor.png", steel(sc, COUNTER))
    finish(sc, COUNTER, "rubber", 0.38).GetInput("metallic").Set(0.79)
    sc.parent = sc.anchor(sc.m.body("griddle").id)
    for i in range(4):
        sc.disk(sc.m.geom(f"foot{i}").pos, 0.012, 0.010, GRIP, "rubber")
    ring(
        sc,
        [0, 0, 0],
        [
            (-56, 148),
            (-56, 153),
            (-54, 157),
            (-52, 158),
            (-20, 158),
            (-16, 157),
            (-13, 155),
            (-12, 150),
        ],
        BRUSHED,
        "metal",
        144,
    )
    for z, h, r in [
        (-53, 3, 157.5),
        (-18, 3, 158.25),
        (-33, 0.65, 158.04),
        (-49, 0.65, 158.04),
    ]:
        sc.disk([0, 0, z * M], r * M, h * M, GRIP, "metal", n=192)
    for s in (-1, 1):
        for y in (-44, 44):
            rounded(sc, [169 * s, y, -30], [40, 16, 12], 3, BRUSHED, "metal")
            sc.disk([s * 0.195, y * M, -0.019], 0.003, 0.0006, BRUSHED)
        rounded(sc, [195 * s, 0, -28], [28, 108, 18], 7, GRIP, "rubber")
    sc.disk([0, -0.158, -0.035], 0.014, 0.006, BRUSHED, "metal", "y")
    sc.disk([0, -0.164, -0.035], 0.0125, 0.009, GRIP, "rubber", "y")
    sc.box([0, -0.1685, -0.027], [0.0013, 0.0007, 0.006], COUNTER, "")
    sc.disk([-0.034, -0.156, -0.035], 0.004, 0.006, GRIP, "", "y")
    sc.disk(
        [-0.034, -0.159, -0.035],
        0.003,
        0.001,
        linear("ff4618" if hot else "390903"),
        "",
        "y",
    )
    ring(
        sc,
        [0, 0, 0],
        [
            (-12, 157),
            (-12, 163),
            (-11, 165),
            (-10, RAD),
            (-1, RAD),
            (-0.2, 165.6),
            (0, 165),
            (-0.14, 163),
        ],
        IRON,
        "metal",
        240,
    )
    finish(sc, IRON, "plate", 0.41).GetInput("metallic").Set(0.56)
    finish(sc, IRON, "metal", 0.31)
    # Planar top UVs with seasoning and fine machining marks.
    a = np.linspace(0, 2 * np.pi, 240, endpoint=False)
    xy = np.vstack([np.zeros(2), np.c_[np.cos(a), np.sin(a)]])
    v = np.c_[xy * 0.1651, np.zeros(len(xy))]
    i = np.arange(1, len(xy))
    idx = np.c_[0 * i, i, 1 + i % len(a)]
    part = sc.geo(v, idx, IRON, "plate", sc.parent)
    iron = texture(sc, part, 0.5 + 0.5 * xy, "plate", IRON, 0.41)
    iron.Set(tile(sc, "cast_iron_diffuseColor.png", wiped_iron(sc, IRON)))


def spreader(sc):
    sc.parent = sc.anchor(sc.m.body("spreader").id)
    y, x = np.mgrid[0:1:768j, 0:1:2048j]
    rng = np.random.default_rng(380)
    fibre = y + 0.010 * np.sin(8 * x + 6 * y) + 0.004 * np.sin(41 * y - 4 * x)
    grain = (
        1
        + 0.095 * np.sin(252 * fibre)
        + 0.024 * np.sin(1584 * fibre)
        + 0.045 * rng.normal(size=x.shape)
    )
    fibres = noise(rng, y.shape, (632, 35))
    fleck = noise(rng, y.shape, (118, 21))
    grain += 0.1 * fibres + 0.058 * fleck
    grain *= 1 - 0.19 * np.exp(-((y - 0.38) / 0.038) ** 2)
    fname = tile(sc, "beech_diffuseColor.png", grain[:, :, None] * BEECH)

    class Beech:
        def __init__(self, blade):
            self.blade = blade

        def mesh(self, v, f, *_, **kw):
            if self.blade:
                uv = 0.5 + np.c_[v[:, 1], v[:, 2] + 0.24 * v[:, 0]] / [0.16, 0.079]
                r = g.rot("y", TILT)
                v = v @ r.T + (EDGE + 10 * r[:, 2]) * M
            else:
                uv = 0.5 + np.c_[v[:, 0], v[:, 2] + 0.64 * v[:, 1]] / [0.23, 0.036]
            part = sc.geo(v, f, BEECH, "rubber", sc.parent, smooth=True)
            texture(sc, part, uv, "rubber", BEECH, 0.48).Set(fname)

    rounded(Beech(True), [0, 0, 0], [THICK, LENGTH, 20], 1.2, BEECH, bevel=0.58)
    # Slightly squared grip, continuous with the two round ends.
    grip = profile(
        [
            (-99, 5, 5),
            (-98, 5.3, 5.3),
            (-51, 5.3, 5.3),
            (-46, 6.25, 5.9),
            (52, 6.25, 5.9),
            (56, 5.2, 5.2),
            (102, 5.2, 5.2),
            (103.7, 4.3, 4.3),
            (104, 2.5, 2.5),
        ],
        48,
    )
    grip[3:5] = profile([(-46, 6.25, 5.9), (52, 6.25, 5.9)], 48, 0.37)
    Beech(False).mesh(grip.reshape(-1, 3) * M, panels(*grip.shape[:2], caps=True))
    relief(sc, BEECH, "rubber", "beech", (0.445 + 0.045 * fibres + 0.023 * fleck),
           0.075 * fibres + 0.025 * fleck)
    # A flush wooden dowel through the mortise.
    r = g.rot("y", TILT)
    v = profile([(-2.82, 1.7, 1.7), (2.82, 1.7, 1.7)], 24)
    sc.mesh(
        (v.reshape(-1, 3) @ r.T + EDGE + r[:, 2] * 16) * M,
        panels(2, 24, caps=True),
        linear("aa6433"),
        "rubber",
    )


def counter(sc):
    sc.parent = "/World"
    rng = np.random.default_rng(910)
    from .stall import backbar

    backbar(sc, ring)
    # Ingredient cups are background set dressing, clear of both hands.
    def cup(base, r, h, c=BRUSHED):
        ring(
            sc,
            base,
            [
                (0, r * 0.69),
                (0, r * 0.72),
                (2, r * 0.75),
                (h - 4, r - 2),
                (h - 3, r),
                (h - 1, r),
                (h, r - 2),
                (h - 1, r - 4),
                (h - 4, r - 4),
                (3, r * 0.71),
                (2, r * 0.68),
            ],
            c,
            "metal" if c == BRUSHED else "",
        )

    for index, (x, y, r, h) in enumerate(
        [(260, -116, 45, 62), (231, 152, 56, 62), (112, 241, 61, 58)]
    ):
        cup(
            [x, y, 0],
            r,
            h,
            BRUSHED if index == 0 else linear(["000000", "244f69", "9e4534"][index]),
        )
        if index == 0:
            ring(
                sc, [x, y, 0], [(5, 25), (48, 39), (50, 38), (49, 36)], linear("791d0b")
            )
            continue
        colors = (
            ["315724", "47792f", "9bbd57", "427733", "69933b", "b6c869"]
            if index == 1
            else ["932615", "da4721", "8b2813", "c63710", "d45b25"]
        )
        ring(
            sc,
            [x, y, 0],
            [(4, r * 0.6), (h - 13, r - 8), (h - 10, r - 9)],
            linear(colors[0]),
            "rubber",
        )
        # Cut scallions and red pepper rings.
        for _ in range(520 if index == 1 else 200):
            a = rng.random() * np.pi * 2
            d = (r - 13) * np.sqrt(rng.random())
            radius = rng.uniform(2.3, 4.4) if index == 1 else rng.uniform(4, 7.5)
            rows = [(-2, 1), (-1.7, 1.1), (2, 1.0), (2, 0.63), (-2, 0.65)]
            v = profile([(z, k * radius, k * 0.86 * radius) for z, k in rows], 10)
            q = Rotation.from_rotvec(rng.normal(size=3) * 1.8)
            p = [
                x + np.sin(a) * d,
                y + np.cos(a) * d,
                h - 6 + 11 * (1 - d / (r - 13)) + rng.uniform(-3, 3),
            ]
            sc.mesh(
                (q.apply(v.reshape(-1, 3)) + p) * M,
                panels(len(rows), 10, loop=True),
                linear(rng.choice(colors)),
            )
    base = np.array([290, 275, 0])
    cup(base, 77, 49, linear("edeadd"))
    for i in range(6):
        a = 2 * np.pi * i / 6
        angle = np.linspace(0, np.pi, 24)
        v = profile(
            [
                (
                    -30 * np.cos(u),
                    21 * np.sin(u) * (1 + 0.12 * np.cos(u)),
                    21 * np.sin(u) * (1 + 0.12 * np.cos(u)),
                )
                for u in angle
            ],
            32,
        )
        q = Rotation.from_euler("zy", [a, -1.07])
        pos = [46 * np.cos(a), 46 * np.sin(a), 31]
        sc.mesh(
            (q.apply(v.reshape(-1, 3)) + base + pos) * M,
            panels(*v.shape[:2]),
            linear(rng.choice(["e4c299", "f1dfbd", "fff4d4"])),
            "rubber",
            smooth=True,
        )
