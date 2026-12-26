"""USD playback of measured bag compression, strand and cylindrical coating."""

import json
from pathlib import Path
from types import SimpleNamespace

import mujoco as mj
import numpy as np
import trimesh as tm
from PIL import Image
from pxr import Gf, Sdf, Usd, UsdGeom
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter

from demos.food.dough_shaping.visual import arm_art, hand_art, matrix
from demos.food.ice_scooping.visual import bevel, block
from demos.food.lime_slicing.bar import STEEL, Counter
from demos.food.lime_slicing.citrus import material, normals, points, surface
from litchisim.render.ovrtx.ego_camera import ego_camera
from litchisim.render.ovrtx.stage import render_usd

from .cream import BORE, COLUMNS, DX, DZ, ROWS
from .model import (
    BASE,
    BOARD,
    BOARD_ROT,
    FPS,
    HEIGHT,
    NOSE,
    PARK,
    RAD,
    RIM,
    WALL,
    build,
)

FROST = (0.97, 0.927, 0.823)
CANVAS = (0.84, 0.765, 0.591)
INK = (0.016, 0.090, 0.086)
JADE = (0.033, 0.239, 0.213)
GOLD = (0.656, 0.367, 0.107)
IVORY = (0.753, 0.715, 0.628)


def strips(n, m, wrap=True):
    a = np.arange(n * m).reshape(n, m)
    k = a[:-1] if wrap else a[:-1, :-1]
    x = k.ravel()
    y = np.roll(k, -1, axis=1).ravel() if wrap else x + 1
    return np.vstack((np.c_[x, y, x + m], np.c_[y, y + m, x + m]))


def animate(bar, root, faces, states, col=FROST, finish="satin", smooth=True):
    mesh = None
    for k, v in enumerate(states):
        if mesh is None:
            mesh = bar.mesh(v, faces, col, finish, root, smooth)
            mesh.CreateDoubleSidedAttr(False)
        mesh.GetPointsAttr().Set(points(v), k)
        if smooth:
            mesh.GetNormalsAttr().Set(points(normals(v, faces)), k)


def station(bar):
    root = "/World/Bar"
    block(bar, root, [0, 0, -0.043], [1.80, 1.48, 0.05], 0.009, INK, "satin")
    bar.box([0, 0, -0.465], [1.79, 1.45, 0.796], (0.162, 0.099, 0.058), "vinyl")
    bar.box([0, 0, -0.88], [7, 7, 0.03], (0.151, 0.123, 0.104), "satin")
    bar.box([0, 0.777, 0.4], [6, 0.036, 2.75], (0.349, 0.334, 0.3), "vinyl")
    for i in range(-13, 14):
        for j in range(13):
            block(
                bar,
                root,
                [0.203 * (i + 0.5 * (j % 2)), 0.746, 0.102 * j + 0.044],
                [0.2, 0.019, 0.099],
                0.003,
                (0.615, 0.696, 0.64),
            )
    bar.box([0, -1.79, 0.45], [8, 0.05, 3.32], (0.35, 0.372, 0.347), "vinyl")
    for i in range(-12, 13):
        for j in range(6):
            bar.box(
                [i * 0.276 + 0.138 * (j % 2), -1.751, 0.155 * j + 0.058],
                [0.273, 0.009, 0.152],
                (0.525, 0.613, 0.567),
                "satin",
            )
    # Laminated pastry slab and rounded edging.
    block(
        bar,
        root,
        [0, 0, -0.009],
        [1.0, 0.710, 0.018],
        0.0055,
        (0.455, 0.428, 0.375),
        "satin",
    )
    block(bar, root, [0, -0.351, -0.011], [0.992, 0.008, 0.004], 0.0015, GOLD, "steel")
    for x in (-0.065, 0.065):
        at = PARK + [x, 0, 0]
        block(bar, root, [*at[:2], 0.061], [0.010, 0.036, 0.100], 0.004, STEEL, "steel")
        block(
            bar, root, [*at[:2], 0.113], [0.010, 0.036, 0.0059], 0.002, JADE, "rubber"
        )
    block(bar, root, [*PARK[:2], 0.006], [0.178, 0.075, 0.012], 0.005, INK)
    block(bar, root, [*PARK[:2], 0.012], [0.164, 0.061, 0.004], 0.0017, STEEL, "steel")
    bar.lathe(
        [0, 0, 0],
        [
            (0, 0),
            (0.078, 0),
            (0.083, 0.003),
            (0.083, 0.009),
            (0.08, 0.013),
            (0.057, 0.02),
            (0.043, 0.036),
            (0.039, 0.051),
            (0.042, 0.062),
            (0.057, 0.068),
            (0.072, 0.072),
            (0.073, 0.077),
            (0, 0.077),
        ],
        JADE,
        "porcelain",
    )
    for h, r in [(0.009, 0.083), (0.070, 0.066), (0.077, 0.072)]:
        bar.cylinder([0, 0, h], r, 0.002, GOLD, "steel", n=108)
    # Folded towel and angled palette knife behind the work area.
    block(
        bar,
        root,
        [0.073, 0.274, 0.006],
        [0.312, 0.129, 0.012],
        0.005,
        (0.53, 0.231, 0.133),
        "vinyl",
    )
    for j in range(4):
        block(
            bar,
            root,
            [-0.068 + 0.006 * j, 0.274, 0.012],
            [0.0027, 0.124, 0.0006],
            0.0002,
            IVORY,
            "vinyl",
        )
    block(bar, root, [0.142, 0.271, 0.019], [0.128, 0.026, 0.015], 0.007, INK, "satin")
    block(
        bar, root, [0.014, 0.271, 0.014], [0.137, 0.023, 0.0028], 0.0012, STEEL, "blade"
    )
    for x in (0.103, 0.174):
        bar.cylinder([x, 0.271, 0.026], 0.003, 0.0015, GOLD, "steel")
    for i, col in enumerate([INK, JADE, IVORY]):
        p = np.array([-0.329 + 0.122 * i, 0.275, 0])
        h = 0.148 - i * 0.023
        bar.lathe(
            p,
            [
                (0, 0),
                (0.048, 0),
                (0.052, 0.006),
                (0.052, h - 0.012),
                (0.05, h - 0.003),
                (0.045, h),
                (0, h),
            ],
            col,
            "satin",
        )
        bar.cylinder(p + [0, 0, h], 0.052, 0.012, (0.498, 0.251, 0.091), "satin", n=72)
        bar.cylinder(p + [0, 0, h - 0.007], 0.051, 0.003, GOLD, "steel", n=72)
        bar.cylinder(p + [0, 0, h + 0.009], 0.012, 0.008, GOLD, "steel")


def platter(bar, root):
    bar.cylinder([0, 0, -0.008], RIM, 0.016, (0.55, 0.594, 0.590), "steel", root, n=184)
    bar.cylinder([0, 0, -0.008], RIM + 0.00012, 0.006, INK, "satin", root, n=184)
    for h in [-0.0043, -0.0118]:
        bar.cylinder([0, 0, h], RIM + 0.00018, 0.0012, GOLD, "steel", root, n=184)
    for r in [0.128, 0.131, 0.163, 0.166]:
        v = tm.creation.annulus(r, r + 0.00055, height=0.00008, sections=184)
        bar.mesh(v.vertices, v.faces, (0.24, 0.283, 0.279), "steel", root)
    for i in range(24):
        a = np.pi * i / 12
        bar.cylinder(
            [0.157 * np.cos(a), 0.157 * np.sin(a), 0.00003],
            0.0019 if i % 6 == 0 else 0.00086,
            0.00006,
            GOLD if i % 6 == 0 else INK,
            "satin",
            root,
            n=16,
        )
    for z, side, thick, edge, color, material_name in [
        (0.44, 0.21924, 0.88, 0.0011, GOLD, "steel"),
        (0.91, 0.21884, 0.18, 0.00017, (0.807, 0.78, 0.707), "vinyl"),
    ]:
        verts, faces = bevel([0, 0, z * BOARD], [side, side, thick * BOARD], edge)
        bar.mesh(verts @ BOARD_ROT.T, faces, color, material_name, root, True)


def sponge_maps(folder):
    """Bake crumb, pores and browning at independent length scales."""
    rng = np.random.default_rng(771)
    for name, shape in [("Crust", (896, 896)), ("Crumb", (448, 1792))]:

        def noise(sigma, shape=shape):
            val = gaussian_filter(rng.standard_normal(shape), sigma, mode="wrap")
            return val / val.std()

        y, x = np.mgrid[-1 : 1 : complex(shape[0]), -1 : 1 : complex(shape[1])]
        speck = noise(0.55)
        grain = noise(1.65)
        clouds = noise(9.0)
        pores = np.clip(0.88 * grain + 0.3 * speck + 0.12 * clouds - 1.10, 0.0, 1.6)
        bubbles = np.clip(noise(3.6) + 0.34 * grain - 1.8, 0.0, 1.5)
        hole = pores + 0.72 * bubbles
        if name == "Crust":
            edge = np.clip((np.hypot(x, y) - 0.756) * 4, 0, 1)
            val = 0.125 * grain + 0.24 * clouds + 0.33 * noise(23.0)
            rgb = np.array([215.0, 144.0, 67.0]) + (
                1.35 * val - 0.68 * edge - 0.3 * hole
            )[..., None] * [17, 23, 15]
            rgb -= edge[..., None] * [23, 32, 16]
            rgb += speck[..., None] * 6.0
            relief = 0.18 * grain + 0.1 * speck - 0.45 * hole + 0.32 * clouds
        else:
            stripe = np.sin(y * 13.0 + 0.09 * clouds)
            val = 18 * speck + 10 * grain + 9 * clouds + 3 * stripe - 58 * hole
            rgb = np.array([224.0, 159.0, 80.0]) + val[..., None] * [0.81, 0.93, 0.73]
            relief = 0.22 * grain + 0.12 * speck - 1.25 * hole + 0.35 * clouds
        Image.fromarray(np.uint8(np.clip(rgb, 12, 255))).save(folder / (name + ".png"))
        dy, dx = np.gradient(relief)
        nm = np.stack([-dx, dy, np.ones_like(dx)], -1)
        nm /= np.linalg.norm(nm, axis=2, keepdims=True)
        Image.fromarray(np.uint8((nm + 1) * 127.5)).save(folder / (name + "_n.png"))


def crust_radius(t, z):
    return (
        RAD
        + 0.00021 * np.cos(6 * t + 59 * z)
        + 0.00012 * np.sin(17 * t - 93 * z)
        + 0.000045 * np.cos(44 * t - 231 * z)
    )


def sponge(bar, folder, root):
    sponge_maps(folder)
    mat = material(bar.s, folder, "Crumb", 0.88)
    top = material(bar.s, folder, "Crust", 0.71)
    t = np.linspace(0, np.pi * 2, 241)
    xy = np.c_[np.cos(t), np.sin(t)]
    layers = np.r_[
        0.0001, np.linspace(0.002, HEIGHT - 0.002, 35), HEIGHT - 0.001, HEIGHT - 0.00025
    ]
    rings = []
    for h in layers:
        r = crust_radius(t, h) - 0.00135 * max(0, 1.0 - (HEIGHT - h) / 0.00195) ** 2
        z = BOARD + h + 0.00037 * np.sin(t * 3 + 0.6 * h) + 0.00025 * np.cos(t * 7)
        rings.append(np.c_[r[:, None] * xy, z])
    uv = np.stack(np.meshgrid(t / (2 * np.pi), layers / HEIGHT), -1)
    surface(
        bar.s,
        root + "/Sponge",
        np.vstack(rings),
        strips(len(layers), len(t), False),
        mat,
        uv.reshape(-1, 2),
    )

    def dome(x, y):
        ang = np.arctan2(y, x)
        f = np.clip(np.hypot(x, y) / RAD, 0, 1)
        return (
            BOARD
            + HEIGHT
            + 0.0011 * (1.0 - f**4)
            + f * (0.00037 * np.sin(3 * ang + 0.6 * HEIGHT) + 0.00025 * np.cos(7 * ang))
            + 0.00017 * np.sin(x * 157.0) * np.cos(y * 148.0)
        )

    rings = []
    for f in np.linspace(0.00001, 1.0, 48):
        pt = (crust_radius(t, HEIGHT) - 0.00065)[:, None] * xy * f
        rings.append(np.c_[pt, dome(*pt.T) - max(0.0, f - 0.977) * 0.045])
    v = np.vstack(rings)
    surface(
        bar.s,
        root + "/Top",
        v,
        strips(len(rings), len(t), False)[:, ::-1],
        top,
        0.5 + v[:, :2] / (2.02 * RAD),
    )
    # Thin irregular remnant of the earlier pass visible on the top.
    rng = np.random.default_rng(51)
    x, y = np.meshgrid(np.linspace(-0.056, 0.056, 98), np.linspace(-0.05, 0.05, 90))
    grain = gaussian_filter(rng.standard_normal(x.shape), 0.8)
    smear = np.maximum.reduce(
        [
            1 - ((x - a) / w) ** 2 - ((y - b - 0.36 * (x - a)) / h) ** 2
            for a, b, w, h in [
                (0.014, 0.013, 0.036, 0.008),
                (0.011, 0.004, 0.031, 0.009),
                (0.006, -0.003, 0.033, 0.006),
                (-0.002, 0.012, 0.026, 0.010),
                (0.006, 0.022, 0.022, 0.004),
                (-0.025, -0.003, 0.011, 0.017),
                (-0.016, -0.010, 0.023, 0.009),
            ]
        ]
    )
    dz = np.clip(
        0.00062 * smear + 0.00035 * grain + 0.00009 * np.sin(y * 3590),
        -0.00063,
        0.00095,
    )
    bar.mesh(
        np.c_[x.ravel(), y.ravel(), (dome(x, y) + dz).ravel()],
        strips(*x.shape, False),
        FROST,
        "satin",
        root,
        True,
    )

    for a, b, n in [(0.0, 0.026, 4), (0.055, 0.060, 1)]:
        rings = []
        for u in np.linspace(0.0, 1.0, n * 10 + 1):
            rounded = np.sqrt(max(0.0, 1.0 - (2 * u - 1) ** 2))
            h = (
                a
                + (b - a) * u
                + 0.00053 * np.sin(5 * t + u * 3)
                + 0.00033 * np.cos(13 * t)
            )
            r = crust_radius(t, h) - 0.00135 + rounded * (0.0035 if n == 4 else 0.0028)
            r += rounded * (
                0.00035 * np.cos(n * 2 * np.pi * (u - 0.13))
                + 0.00012 * np.sin(29 * t + u * 5)
            )
            rings.append(np.c_[r[:, None] * xy, BOARD + h])
        bar.mesh(
            np.vstack(rings),
            strips(len(rings), len(t), False),
            (0.871, 0.811, 0.658),
            "satin",
            root,
            True,
        )
    # Small baked crumbs mark the material frame during free rotation.
    for _ in range(58):
        p = rng.uniform(-0.084, 0.084, 2)
        if np.linalg.norm(p) < RAD + 0.001:
            continue
        b = tm.creation.icosphere(subdivisions=1)
        bar.mesh(
            b.vertices * rng.uniform(0.00031, 0.0011, (1, 3))
            + np.r_[p, BOARD + 0.0001],
            b.faces,
            (0.487, 0.211, 0.074),
            "satin",
            root,
        )


def coating(bar, root, data, idx):
    grid = data["surface"].reshape(len(data["q"]), ROWS, COLUMNS)
    occupied = np.nonzero(grid.max((0, 2)) > 0.0)[0]
    if not len(occupied):
        return
    # Cylindrical cells contain volumes. Reconstruct their radial thickness
    # in the platter frame. Hide the dry part of the display mesh in the cake.
    lo = max(0, occupied.min() - 1)
    hi = min(ROWS, occupied.max() + 2)
    a = (np.arange(COLUMNS * 2) + 1.0) * (np.pi / COLUMNS)
    h = (lo + 0.5 + 0.5 * np.arange((hi - lo) * 2 - 1)) * DZ
    t, z = np.meshgrid(a, h)
    r = crust_radius(t, z)

    def frames():
        for k in idx:
            g = grid[k, lo:hi, :]
            padded = np.pad(g, ((0, 0), (2, 2)), mode="wrap")
            # Interleave interpolated cell centres to soften faceting.
            v = np.empty_like(t)
            v[::2, ::2] = g
            v[::2, 1::2] = 0.5625 * (g + padded[:, 3:-1]) - 0.0625 * (
                padded[:, 1:-3] + padded[:, 4:]
            )
            v[1::2, :] = (v[::2][:-1] + v[::2][1:]) * 0.5
            v = gaussian_filter(
                np.maximum(v, 0.0), (0.55, 0.32), mode=("nearest", "wrap")
            )
            depth = np.sqrt(RAD**2 + 2 * RAD * v / (DX * DZ)) - RAD
            radius = r + depth - 0.00019 * np.exp(-depth * 3100.0)
            yield np.stack(
                (radius * np.cos(t), radius * np.sin(t), BOARD + z), -1
            ).reshape(-1, 3)

    animate(bar, root, strips(*t.shape), frames(), FROST, "satin")


def sleeve(bar, root, data, idx):
    # A filled pouch with a folded contact panel below the knuckles and
    # a reinforced short taper that transmits the thumb load.
    x = np.linspace(-0.099, 0.114, 84)[:, None]
    t = np.arange(64)[None, :] * (2 * np.pi / 64.0)
    radii = np.array(
        [
            [-0.099, 0.005],
            [-0.091, 0.012],
            [-0.080, 0.015],
            [-0.051, 0.0145],
            [0.040, 0.0144],
            [0.069, 0.0141],
            [0.097, 0.011],
            [0.114, 0.0073],
        ]
    )
    width = PchipInterpolator(*radii.T)(x)
    crown = width * 0.857
    fold = np.clip(np.minimum((x + 0.063) / 0.011, (0.020 - x) / 0.010), 0.0, 1.0)
    fold = fold**2 * (3.0 - 2.0 * fold)
    pleat = (0.03 + 0.048 * np.exp(-(((x + 0.079) / 0.019) ** 2))) * np.sin(
        14.0 * t + x * 66.0
    ) + 0.014 * np.sin(t * 7 + x * 151.0)

    def bag():
        for k in idx:
            wall = np.clip(data["q"][k, WALL], 0.0, 0.012)
            low = crown + fold * (0.006 - wall)
            c, h = 0.5 * (crown - low), 0.5 * (crown + low)
            y = width * np.sign(np.cos(t)) * np.abs(np.cos(t)) ** 0.51
            z = h * np.sign(np.sin(t)) * np.abs(np.sin(t)) ** 0.58
            wrinkle = 1.0 + pleat + 0.021 * np.cos(3 * t + x * 77.0) * wall / 0.012
            yield np.stack(
                [np.broadcast_to(x, y.shape), y * wrinkle, c + z * wrinkle], -1
            ).reshape(-1, 3)

    animate(bar, root, strips(len(x), t.shape[1]), bag(), CANVAS, "porcelain")
    # Gathered film beyond the tie.
    d = np.linspace(0.0, 1.0, 46)[:, None]
    t = np.arange(96)[None, :] * np.pi / 48.0
    a = t - 1.49 * d
    radius = 0.004 + 0.019 * d**1.4
    r = radius * (
        1.0 + (0.12 + 0.16 * d) * np.sin(11 * t + 0.3 * d) + 0.094 * np.cos(17 * t)
    )
    xyz = np.stack(
        [
            -0.098 - 0.058 * d + 0.006 * d**3 * np.sin(t * 4 + 0.9),
            r * np.cos(a) - d**2 * 0.009,
            r * np.sin(a) * 0.8 + 0.022 * d**1.7,
        ],
        -1,
    )
    bar.mesh(
        xyz.reshape(-1, 3),
        strips(*r.shape)[:, ::-1],
        (0.862, 0.834, 0.758),
        "satin",
        root,
        True,
    )

    def ring(x, r, l, c, finish):
        bar.cylinder([x, 0, 0], r, l, c, finish, root, axis=0, n=72)

    ring(-0.099, 0.0068, 0.006, JADE, "rubber")
    ring(-0.102, 0.0069, 0.0012, GOLD, "steel")
    ring(0.104, 0.011, 0.014, IVORY, "porcelain")
    ring(0.107, 0.0113, 0.008, JADE, "satin")
    for j in range(16):
        a = j * np.pi / 8
        bar.cylinder(
            [0.107, 0.0112 * np.cos(a), 0.0112 * np.sin(a)],
            0.0005,
            0.0078,
            JADE,
            "satin",
            root,
            axis=0,
            n=8,
        )
    profile = np.array(
        [
            [0.0094, 0.109],
            [0.0094, 0.114],
            [0.0087, 0.116],
            [0.0085, 0.120],
            [0.0044, 0.143],
            [0.0043, 0.1488],
            [0.0042, NOSE],
            [BORE, NOSE],
            [BORE, 0.141],
            [0.006, 0.116],
            [0.006, 0.109],
            [0.0094, 0.109],
        ]
    )
    tube = tm.creation.revolve(profile, sections=88)
    bar.mesh(
        np.roll(tube.vertices, 1, axis=1),
        tube.faces,
        (0.53, 0.566, 0.579),
        "polish",
        root,
        True,
    )
    ring(0.113, 0.0096, 0.0014, GOLD, "steel")
    ring(0.14865, BORE, 0.00028, FROST, "satin")

    def thread():
        a = np.arange(36)[None, :] * (2 * np.pi / 36)
        u = np.linspace(0.0, 1.0, 18)[:, None]
        for k in idx:
            c = data["cream"][k]
            connected = c[18] > 0.5
            length = max(0.00005, c[19])
            size = np.sqrt(max(c[17], 0.0) / (np.pi * length))
            # Render the measured free volume, necking with the draw.
            width = np.clip(size, 0.00002, BORE)
            shape = (
                1.0 + 0.09 * np.cos(2 * np.pi * u)
                if connected
                else np.sqrt(np.maximum(1.0 - u**5, 0.0001))
            )
            width = width * shape / np.sqrt(np.mean(shape**2))
            x = NOSE - 0.00017 + u * (length + (0.00086 if connected else 0.00016))
            sag = np.minimum(0.0011, 0.15 * length)
            z = -sag * (np.sin(u * np.pi) if connected else u * u)
            yield np.stack(
                [
                    np.broadcast_to(x, (len(x), a.shape[1])),
                    width * np.cos(a),
                    width * np.sin(a) + z,
                ],
                -1,
            ).reshape(-1, 3)

    animate(bar, root, strips(18, 36), thread(), FROST, "satin")


def camera(stage, view, ratio, idx):
    if view == "ego":
        return ego_camera(stage, __file__, ratio, idx)
    cam = UsdGeom.Camera.Define(stage, "/World/ReleaseCamera")
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.001, 10.0))
    cam.CreateVerticalApertureAttr(24.0)
    cam.CreateHorizontalApertureAttr(24.0 * ratio)
    fixed = {
        "top": ([-0.077, -0.058, 0.936], [-0.077, -0.056, 0.120], 34.0),
        "wide": ([0.041, -1.505, 1.134], [-0.026, -0.027, 0.226], 44.0),
        "nozzle": ([-0.198, 0.174, 0.183], [-0.069, 0.009, 0.140], 25.5),
        "grip": ([-0.167, 0.163, 0.10], [-0.221, -0.015, 0.19], 35.0),
        "finish": ([-0.116, -0.397, 0.24], [0.0, 0.0, 0.14], 30.0),
    }
    if view == "detail":
        keys = np.array(
            [
                [0.0, -0.222, 0.691, 1.022, -0.04, -0.05, 0.166],
                [0.68, -0.18, 0.584, 0.679, -0.145, -0.089, 0.134],
                [1.5, -0.10, 0.247, 0.353, -0.207, -0.18, 0.133],
                [2.15, -0.115, 0.385, 0.413, -0.206, -0.114, 0.183],
                [2.99, -0.039, 0.622, 0.501, -0.054, -0.007, 0.146],
                [3.86, -0.062, 0.53, 0.394, -0.042, 0.004, 0.14],
                [4.98, -0.186, 0.426, 0.281, -0.049, 0.004, 0.14],
                [6.6, -0.181, 0.291, 0.197, -0.072, 0.005, 0.143],
                [7.97, -0.133, 0.299, 0.201, -0.053, 0.01, 0.147],
                [9.15, -0.059, 0.524, 0.361, -0.036, 0.0, 0.137],
                [9.98, -0.19, 0.596, 0.469, -0.06, -0.035, 0.149],
                [11.34, -0.124, 0.602, 0.488, -0.103, -0.083, 0.135],
                [12.0, -0.077, 0.436, 0.311, -0.009, -0.004, 0.132],
            ]
        )
        poses = PchipInterpolator(keys[:, 0], keys[:, 1:])((np.asarray(idx) + 1) / FPS)
        fov = 34.0
    else:
        eye, at, fov = fixed[view]
        poses = [np.r_[eye, at]]
    cam.CreateFocalLengthAttr(12.0 / np.tan(np.deg2rad(fov * 0.5)))
    op = cam.AddTransformOp()
    for k, p in enumerate(poses):
        op.Set(
            Gf.Matrix4d()
            .SetLookAt(Gf.Vec3d(*p[:3]), Gf.Vec3d(*p[3:]), Gf.Vec3d(0, 0, 1))
            .GetInverse(),
            k,
        )


def export(file, data, params, idx, view, aspect):
    stage = Usd.Stage.CreateNew(str(file))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.SetFramesPerSecond(FPS)
    stage.SetTimeCodesPerSecond(FPS)
    stage.SetStartTimeCode(0)
    stage.SetEndTimeCode(len(idx) - 1)
    stage.SetInterpolationType(Usd.InterpolationTypeHeld)
    UsdGeom.Xform.Define(stage, "/World")
    camera(stage, view, aspect, idx)
    folder = file.with_name(file.stem + "_textures")
    folder.mkdir(exist_ok=True)
    bar = Counter(SimpleNamespace(s=stage, folder=folder))
    station(bar)
    m, (model, art), _ = build(1.0 / params["hz"], params["drag"])
    links = {}
    hand_art(stage, m, links, bar, art)
    for i in range(2):
        arm_art(stage, m, links, bar, model, BASE, i)
    roots = ["/World/Pouch", "/World/Stand"]
    for name, root in zip(("bag", "turntable"), roots, strict=True):
        links[m.body(name).id] = UsdGeom.Xform.Define(stage, root).AddTransformOp()
    platter(bar, roots[1])
    sponge(bar, folder, roots[1])
    coating(bar, roots[1], data, idx)
    sleeve(bar, roots[0], data, idx)
    d = mj.MjData(m)
    for i, k in enumerate(idx):
        d.qpos[:] = data["q"][k]
        mj.mj_kinematics(m, d)
        for j, op in links.items():
            op.Set(matrix(d.xmat[j].reshape(3, 3), d.xpos[j]), i)
    stage.GetRootLayer().Save()


def shoot(
    record,
    output,
    *,
    python,
    view="detail",
    frames=None,
    spp=12,
    width=1152,
    height=720,
    device="cuda:0",
):
    folder = Path(record)
    params = json.loads((folder / "episode.json").read_text())["parameters"]
    with np.load(folder / "states.npz") as states:
        data = dict(states)
    q = data["q"]
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    idx = list(range(len(q))) if frames is None else list(frames)
    source = output / (view + ".usdc")
    export(source, data, params, idx, view, width / height)
    lights = output / (view + "_lights.usda")
    rig = Usd.Stage.CreateNew(str(lights))
    for name, power, tilt in [
        ("Window", 1450.0, (-47.0, -26.0, 12.0)),
        ("Fill", 1080.0, (42.0, 22.0, -9.0)),
    ]:
        key = rig.DefinePrim("/Lighting/" + name, "DistantLight")
        key.CreateAttribute("inputs:intensity", Sdf.ValueTypeNames.Float).Set(power)
        key.CreateAttribute("inputs:angle", Sdf.ValueTypeNames.Float).Set(16.0)
        key.CreateAttribute("inputs:color", Sdf.ValueTypeNames.Color3f).Set(
            Gf.Vec3f(1.0)
        )
        UsdGeom.Xformable(key).AddRotateXYZOp().Set(Gf.Vec3f(*tilt))
    fill = rig.DefinePrim("/Lighting/Dome", "DomeLight")
    fill.CreateAttribute("inputs:intensity", Sdf.ValueTypeNames.Float).Set(282.0)
    rig.GetRootLayer().Save()
    return render_usd(
        source,
        output / view,
        start=0,
        end=len(idx) - 1,
        fps=FPS,
        resolution=(width, height),
        samples=spp,
        denoise=True,
        max_bounces=7,
        environment=lights,
        studio_lights=False,
        python=Path(python) if python else None,
        device=device,
        write_png=False,
    )
