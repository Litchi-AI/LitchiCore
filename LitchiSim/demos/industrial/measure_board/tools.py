"""Case, hardware and lacquered carpenter pencil, in their body frames."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from demos.household.bead_sweeping.tools import panels, rounded

from .finishes import MAPS, _replace_map, coords, printed, setup
from .scene import M

BLACK = (0.016, 0.019, 0.022)
GRIP = (0.041, 0.047, 0.053)
GOLD = (0.967, 0.45, 0.008)
STEEL = (0.56, 0.58, 0.59)
RED = (0.793, 0.038, 0.017)
BADGE = (0.035, 0.044, 0.05)
RIB = (0.056, 0.064, 0.069)
BRASS = (0.776, 0.502, 0.131)


def badge(sc):
    # Flush capacity insert on the outside face of the case.
    img = Image.new("RGB", (640, 640), (34, 39, 45))
    draw = ImageDraw.Draw(img)
    white = (247, 243, 219)
    amber = (255, 190, 18)

    def face(size):
        try:
            return ImageFont.truetype("arialbd.ttf", size)
        except OSError:
            return ImageFont.load_default(size=size)

    draw.ellipse((11, 11, 629, 629), outline=(99, 101, 101), width=6)
    for a in range(214, 327, 4):
        h = 38 if a % 20 == 14 else 18
        n = np.array([np.cos(np.deg2rad(a)), np.sin(np.deg2rad(a))])
        draw.line(
            [tuple(320 + 268 * n), tuple(320 + (268 - h) * n)], fill=amber, width=6
        )
    draw.text((270, 288), "3", font=face(297), fill=white, anchor="mm")
    draw.text((430, 329), "m", font=face(142), fill=amber, anchor="mm")
    draw.rounded_rectangle((152, 438, 488, 511), 12, fill=amber)
    draw.text((320, 473), "M E T R I C", font=face(48), fill=(31, 36, 40), anchor="mm")
    i = np.arange(112)
    a = i * 2 * np.pi / len(i)
    ring = np.c_[np.cos(a), np.sin(a)]
    v = np.vstack(([0.0, 0.0], ring))
    f = np.c_[i * 0, i + 1, 1 + (i + 1) % len(i)]
    mesh = sc.geo(
        M * np.c_[v[:, 0] * 19.65, np.full(len(v), -24.42), v[:, 1] * 19.65],
        f,
        BADGE,
        "",
        sc.parent,
    )
    rng = np.random.default_rng(761)
    for _ in range(83):
        x, y = rng.integers(0, 640, size=2)
        draw.line((x, y, x + rng.normal(0, 12), y + rng.normal(0, 12)), (77, 77, 76))
    printed(sc, mesh, BADGE, v * 0.499 + 0.5, img, "label.png", 0.32, coat=0.19)


def housing(sc):
    sc.finishes.update(
        {
            (STEEL, "metal"): (0.058, {"maps": "metal", "metal": 0.75}),
            (RIB, "rubber"): (0.052, {"maps": "mould", "rough": 0.59}),
            (GRIP, "rubber"): (0.096, {"maps": "rubber"}),
            (BLACK, "rubber"): (0.081, {"maps": "mould", "rough": 0.48}),
            (GOLD, "rubber"): (0.064, {}),
            (RED, ""): (0.044, {"maps": "mould", "coat": 0.22, "rough": 0.26}),
        }
    )
    # Rubbed patches and oily ridges vary the gloss of the moulded shell.
    y, x = np.mgrid[:640, :640]
    r = np.hypot(x - 483, 0.67 * (y - 241))
    smudge = np.exp(-((r / 79) ** 4))
    ridges = np.cos(1.4 * r + 0.4 * np.sin(0.16 * x))
    rough = np.asarray(Image.open(MAPS / "mould_rough.jpg"), "f")
    rough = rough + 9 - smudge * (28 + 13 * ridges)
    mat = sc.coat(GOLD, "rubber")
    setup(sc, mat, maps="mould", coat=0.19)
    _replace_map(sc, mat, "roughness",
                 Image.fromarray(rough.clip(0, 255).astype("uint8")), "shell.png")
    sc.bound.add((GOLD, "rubber"))
    sc.parent = sc.anchor(sc.m.body("case").id)

    # Arc over the reel, flat foot below and a lobed rubber edge.
    def outline(inset):
        vals = []
        for x, z, r, k in [
            (26, -25, 10, 3),
            (3, 1, 33, 0),
            (-3, 1, 33, 1),
            (-26, -25, 10, 2),
        ]:
            t = (k + np.linspace(0, 1, 20)) * np.pi / 2
            vals.extend(np.c_[x + (r - inset) * np.cos(t), z + (r - inset) * np.sin(t)])
        return np.array(vals)

    def side(a, b, c, color, bevel):
        data = []
        for sign in [-1, 1]:
            for t in np.linspace(0, np.pi / 2, 7)[::sign]:
                profile = outline(c + bevel * (1.0 - np.cos(t)))
                y = (a + b) * 0.5 + sign * ((b - a) * 0.5 - bevel + bevel * np.sin(t))
                data.append(
                    np.c_[profile[:, 0], np.full(len(profile), y), profile[:, 1]]
                )
        sc.mesh(
            M * np.vstack(data),
            panels(len(data), len(data[0]), caps=True)[:, ::-1],
            color,
            "rubber",
            smooth=True,
        )

    side(-21.4, 21.4, 0.9, GOLD, 3.2)
    side(-21.8, -18.8, 0.15, BLACK, 1.2)
    side(18.8, 21.8, 0.15, BLACK, 1.2)
    side(-1.15, 1.15, 0.46, BLACK, 0.35)

    def disk(p, r, h, color, finish="rubber", axis="y"):
        sc.disk(np.array(p) * M, r * M, h * M, color, finish, axis, 72)

    for sign in (-1, 1):
        for radius, y, hue, h in [
            (31.5, 21.75, GRIP, 2.1),
            (28.1, 22.9, BLACK, 0.75),
            (25.8, 23.34, GOLD, 0.45),
            (23.55, 23.6, BLACK, 0.32),
            (21.8, 23.84, GRIP, 0.27),
            (20.4, 24.1, BLACK, 0.42),
        ]:
            disk([0, sign * y, 0], radius, h, hue)
        # Raised radial ribs around the perimeter of the moulded sidewall.
        for a in np.linspace(0.0, np.pi * 2, 64, endpoint=False):
            if np.sin(a) < -0.65:
                continue
            n = np.array([np.cos(a), 0, np.sin(a)])
            tangent = np.array([-n[2], 0, n[0]])
            c = 29.85 * n + np.array([0, sign * 22.8, 0])
            t = np.arange(16) * np.pi / 8
            p = c + 1.4 * np.cos(t)[:, None] * n + 0.47 * np.sin(t)[:, None] * tangent
            sc.mesh(
                M * np.vstack((p, p + [0, sign * 0.42, 0])),
                panels(2, len(p), caps=True),
                RIB,
                "rubber",
            )

        for x in (-29, 29):
            disk([x, sign * 21.8, -27], 2.45, 1.2, BLACK)
            disk([x, sign * 22.55, -27], 1.42, 0.44, STEEL, "metal")
            for xw, zw in [(1.91, 0.35), (0.35, 1.91)]:
                sc.box(
                    [x * M, sign * 0.022788, -0.027],
                    [xw * M, 0.000064, zw * M],
                    BLACK,
                    "rubber",
                )
    badge(sc)
    rounded(sc, [0, 0, -32.4], [66, 45, 3.3], 4.0, BLACK, "rubber")
    rounded(sc, [33, 0, -26.5], [9.1, 32, 13.8], 3, BLACK, "rubber")
    rounded(sc, [37.5, 0, -28.4], [0.38, 24, 4.1], 0.15, STEEL, "metal")
    # Mechanical brake slider in its released position.
    rounded(sc, [3.0, 0, 33.0], [23.0, 21.0, 2.3], 3.2, BLACK, "rubber")
    rounded(sc, [6.0, 0, 34.3], [13.6, 16.0, 2.8], 2.45, GRIP, "rubber")
    for x in (2, 4.7, 7.4, 10.1):
        rounded(sc, [x, 0, 35.8], [1.4, 14.3, 0.68], 0.5, BLACK, "rubber")
    sc.parent = sc.anchor(sc.m.body("blade").id)
    rounded(sc, [2.56, 0, -7], [1.12, 23.4, 16.2], 0.42, STEEL, "metal")
    rounded(sc, [-4.5, 0, 0.51], [14.2, 20.8, 1.08], 1.1, STEEL, "metal")
    for x in (-3.0, -8.4):
        for y in (-5, 5):
            disk([x, y, 1.29], 1.32, 0.57, (0.26, 0.298, 0.327), "metal", "z")
            disk([x, y, 1.585], 0.68, 0.08, (0.102, 0.12, 0.126), "metal", "z")
    sc.parent = "/World"


def pencil(sc):
    sc.parent = sc.anchor(sc.m.body("pencil").id)
    # The conical cut meets the flats at different heights. The ridge chips
    # and sharpening marks are tied to the barrel, including during slip.
    count = 96
    a = np.arange(count) * 2 * np.pi / count
    d = (a + np.pi / 8) % (np.pi / 4) - np.pi / 8
    radius = 6.25 * np.cos(np.pi / 8) / np.cos(d)
    radius = np.minimum(radius, 6.20)
    rng = np.random.default_rng(80)
    cut = (
        -87.0
        + (radius - 1.32) * 3.34
        + 0.27 * np.sin(3 * a + 0.4)
        + rng.normal(0, 0.10, count)
    )
    lead = -87.36 + 0.21 * np.cos(5 * a) + rng.normal(0, 0.091, count)
    unpainted = (0.71, 0.43, 0.18)
    core = (0.090, 0.090, 0.093)
    chip = (0.65, 0.34, 0.118)

    setup(sc, sc.coat(core, "wire"), rough=0.36, metal=0.27)

    def shell(profile, c, kind="", wood=False):
        points = []
        for x, r in profile:
            points.append(
                np.c_[
                    np.broadcast_to(x, a.shape),
                    r * 1.083 * np.cos(a),
                    r * 1.02 * np.sin(a),
                ]
            )
        v = np.vstack(points)
        f = panels(len(points), len(a), caps=False)
        if wood:
            mat = sc.coat(c, "")
            setup(sc, mat, maps="oak", rough=0.66)
            oak = Image.open(MAPS / "oak_albedo.jpg")
            fresh = Image.blend(oak, Image.new("RGB", oak.size, (252, 218, 157)), 0.43)
            _replace_map(sc, mat, "diffuseColor", fresh, "sharpened.png")
            mesh = sc.geo(v * M, f, c, "", sc.parent)
            u = (v[f, 0] + 87.7) * 0.007 + 0.383
            across = (f % count) / count
            across += (np.ptp(across, axis=1) > 0.5)[:, None] & (across < 0.5)
            coords(mesh, np.stack((u, 0.223 + across * 0.376), axis=-1))
        else:
            sc.mesh(v * M, f, c, kind)

    wear = (0.035 + 0.08 * rng.random(count)) * (1.0 + 0.9 * (abs(d) > 0.3))
    shell([(-91.0, 0.0), (-90.98, 0.36), (-90.38, 0.8), (lead, 1.32)], core, "wire")
    shell([(lead, 1.32), (-85.27, 1.87), (cut, radius - 0.058)], unpainted, wood=True)
    shell([(cut, radius - 0.058), (cut + wear, radius)], chip)
    shell([(cut + wear, radius), (-65.2, radius), (63.98, radius)], RED)
    shell([(63.98, radius), (66.0, radius)], BRASS, "metal")
    shell([(66.0, radius), (71.25, radius), (71.99, radius * 0.9), (72.0, 0.0)], BLACK)
    sc.parent = "/World"


def _block_plane(sc):
    # A low-angle block plane on the far side of the bench, in millimetres.
    iron = (0.044, 0.089, 0.082)
    wood = (0.218, 0.062, 0.019)
    sc.finishes[(iron, "metal")] = (0.09, {"maps": "mould", "rough": 0.38})
    rounded(sc, [-272, 290, 2], [157, 48, 4], 9, STEEL, "metal")
    rounded(sc, [-272, 290, 6], [156, 47, 4], 9, iron, "metal")
    for y in (269.5, 310.5):
        rounded(sc, [-280, y, 15], [106, 5, 14], 2, iron, "metal")
    # Bevel-up iron, cap and brass adjustment screw.
    for x, z, width, length, thick, color in (
        (-290, 20.2, 35, 76, 4, STEEL),
        (-285, 25.5, 32, 53, 9, iron),
    ):
        v = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
        ends = np.vstack([np.c_[v * [length / 2, width / 2], np.full(4, t)]
                          for t in (-thick / 2, thick / 2)])
        a = np.deg2rad(22)
        ends[:, [0, 2]] = ends[:, [0, 2]] @ [[np.cos(a), -np.sin(a)],
                                             [np.sin(a), np.cos(a)]]
        sc.mesh((ends + [x, 290, z]) * M, panels(2, 4, caps=True), color, "metal")
    sc.disk([-0.294, 0.29, 0.039], 0.005, 0.012, BRASS)
    sc.disk([-0.294, 0.29, 0.047], 0.011, 0.004, BRASS)
    profile = [(8, 11), (11, 11), (15, 8), (20, 8), (26, 12),
               (31, 14), (35, 13), (39, 9), (40, 4)]
    theta = np.arange(40) * np.pi / 20
    rings = [np.c_[r * np.cos(theta) - 220, r * np.sin(theta) + 290,
                   np.full(40, z)] for z, r in profile]
    sc.mesh(M * np.vstack(rings), panels(len(rings), 40, caps=True), wood, smooth=True)
    sc.disk([-0.22, 0.29, 0.0405], 0.0035, 0.001, BRASS)


def _supplies(sc):
    # A small closed wax tin with rolled steel seams and a paper band.
    center = (-0.367, 0.440)
    ink = (0.027, 0.082, 0.093)
    paper = (0.49, 0.344, 0.171)
    for z, r, h, c, finish in (
        (1.5, 44, 3, STEEL, "metal"),
        (10, 43, 14, ink, ""),
        (26, 43, 18, paper, "rubber"),
        (38, 43, 6, ink, ""),
        (42, 44, 2, STEEL, "metal"),
        (46, 44, 6, ink, ""),
        (50, 45, 2, STEEL, "metal"),
        (51.5, 39, 1, ink, ""),
        (52.3, 27, 0.6, paper, "rubber"),
    ):
        sc.disk([*center, z * M], r * M, h * M, c, finish, n=64)

    # Old curls lie by the plane, well beyond the working stock.
    for x, y, angle, radius in (
        (-326, 342, -0.4, 8), (-297, 339, 0.51, 6), (-260, 355, 1.0, 9),
        (-308, 372, 1.1, 10), (-177, 299, 0.05, 5), (-218, 338, -0.38, 7),
    ):
        u = np.linspace(0.0, 2.6 * np.pi, 48)
        r = radius * (1 - 0.078 * u)
        arc = r * np.sin(u)
        c, s = np.cos(angle), np.sin(angle)
        points = []
        for side in (-1, 1):
            edge = side * (6.5 + 0.4 * np.cos(5 * u))
            points.append(np.c_[x + c * arc - s * edge, y + s * arc + c * edge,
                                radius - r * np.cos(u)])
        j = np.arange(len(u) - 1)
        k = j + len(u)
        faces = np.r_[np.c_[j, j + 1, k], np.c_[j + 1, k + 1, k]]
        sc.mesh(np.vstack(points) * M, faces, (0.58, 0.346, 0.154), "rubber", smooth=True)


def _cutting_surface(sc, color):
    # Project one mat-sized patch using the same part-space UVs as the grid.
    image = Image.new("RGB", (1536, 1536), (37, 83, 74))
    draw = ImageDraw.Draw(image)
    rng = np.random.default_rng(884)
    for _ in range(230):
        x, y = rng.integers(0, 1536, size=2)
        dx, dy = rng.normal(size=2) * [216, 128]
        tint = (25, 64, 59) if rng.random() < 0.65 else (74, 108, 92)
        draw.line((x, y, x + dx, y + dy), tint)
    path = Path(sc.s.GetRootLayer().realPath).with_name("cutting.png")
    image.save(path)
    sc.finishes[(color, "rubber")] = (
        0.49, {"maps": "mould", "rough": 0.64, "albedo": path}
    )


def workshop(sc):
    _block_plane(sc)
    _supplies(sc)
    # Cutting mat and steel square at the far side of the bench.
    color = (0.027, 0.108, 0.091)
    _cutting_surface(sc, color)
    rounded(sc, [84, 414, 1.6], [428, 300, 3], 6.0, color, "rubber")
    for j in range(17):
        sc.box(
            [-0.115 + j * 0.025, 0.414, 0.00315],
            [0.00021, 0.275, 0.00014],
            (0.138, 0.26, 0.185),
            "rubber",
        )
    for j in range(12):
        sc.box(
            [0.084, 0.277 + j * 0.025, 0.00315],
            [0.398, 0.00023, 0.00014],
            (0.138, 0.26, 0.185),
            "rubber",
        )
    rounded(sc, [109, 331, 4.6], [240, 23, 3], 1.0, STEEL, "metal")
    rounded(sc, [-10, 382, 8.9], [20, 129, 11.5], 1.2, GRIP, "rubber")
    rounded(sc, [-10, 382, 15], [14, 120, 1.3], 1.0, (0.734, 0.333, 0.024))
    for i in range(46):
        sc.box(
            [0.005 + 0.005 * i, 0.3218, 0.00616],
            [0.00052, 0.004 if i % 2 else 0.008, 0.00012],
            BLACK,
        )
    # The unused bench dog holes are outside the stock footprint.
    for y in (-0.234, 0.228):
        for x in np.arange(-0.48, 0.51, 0.156):
            if abs(x + 0.10) < 0.06 and y > 0:
                continue
            sc.disk([x, y, 0.000024], 0.0105, 0.000045, (0.067, 0.029, 0.011), "rubber")
            sc.disk(
                [x, y + 0.00042, 0.000055],
                0.0094,
                0.00004,
                (0.011, 0.006, 0.004),
                "rubber",
            )

    _rack(sc)


def _rack(sc):
    # The lumber rack stands behind the bench, beyond both arm envelopes.
    enamel = (0.054, 0.116, 0.108)
    pine = (0.421, 0.224, 0.106)
    sc.box([0, 1.06, 0.60], [4, 0.055, 2.8], (0.39, 0.42, 0.393), "rubber")
    for x in (-1.16, -0.44, 0.28, 1.0):
        sc.box([x, 0.7375, 0.28], [0.048, 0.055, 2.16], enamel)
    for z in (-0.24, 0.054, 0.366, 0.73):
        for x in (-1.16, -0.44, 0.28, 1.0):
            sc.disk([x, 0.708, z], 0.008, 0.004, STEEL, "metal", "y", n=6)
        sc.box([-0.08, 0.89, z], [2.24, 0.25, 0.029], pine, "rubber")
    rng = np.random.default_rng(311)
    for x, base, count in [(-0.8, 0.054, 6), (-0.08, 0.054, 4), (0.64, 0.366, 7)]:
        z = base + 0.0145
        for _ in range(count):
            length = rng.uniform(0.51, 0.62)
            width = rng.uniform(0.14, 0.21)
            h = rng.choice([0.018, 0.024, 0.032])
            tint = tuple(np.array(pine) * rng.uniform(0.7, 1.45))
            if tint[0] > 0.53:
                sc.finishes[(tint, "rubber")] = (0.46, {"maps": "oak"})
            sc.box([x + rng.uniform(-0.02, 0.02), 0.89, z + h / 2],
                   [length, width, h], tint, "rubber")
            z += h
