"""USD playback of measured bag compression, strand and cylindrical coating."""

import json
from pathlib import Path
from types import SimpleNamespace

import mujoco as mj
import numpy as np
import trimesh as tm
from PIL import Image
from pxr import Gf, Usd, UsdGeom
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter

from demos.food.dough_shaping.visual import arm_art, hand_art, matrix
from demos.food.ice_scooping.visual import bevel, block
from demos.food.lime_slicing.bar import STEEL, Counter
from demos.food.lime_slicing.citrus import bind, material, normals, points, surface
from litchisim.render.ovrtx.ego_camera import ego_camera
from litchisim.render.ovrtx.stage import render_usd

from ._bakery import OAK, backdrop, illumination, utensils
from ._finishes import bench, buttercream, field, housings, platter_metal, pouch, tip, wrapped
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
JADE = (0.033, 0.129, 0.112)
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
            if finish == "icing":
                bind(mesh, buttercream(bar), wrapped(v, faces, 2, HEIGHT))
            if finish == "film":
                st = wrapped(v, faces, 0, 0.214) + [0, 0.47]
                bind(mesh, pouch(bar), st)
        mesh.GetPointsAttr().Set(points(v), k)
        if smooth:
            mesh.GetNormalsAttr().Set(points(normals(v, faces)), k)


def station(bar):
    root = "/World/Bar"
    surround = block(bar, root, [0, 0, -0.043], [1.80, 1.48, 0.05], 0.009, OAK, "satin")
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
    backdrop(bar)
    utensils(bar)
    # Laminated pastry slab and rounded edging.
    slab = block(
        bar,
        root,
        [0, 0, -0.009],
        [1.0, 0.710, 0.018],
        0.0055,
        (0.292, 0.274, 0.242),
        "satin",
    )
    bench(bar, slab, surround)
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
        p = np.array([-0.401 + 0.12 * i, 0.275, 0])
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
    plate = bar.cylinder([0, 0, -0.008], RIM, 0.016, (0.55, 0.594, 0.590), "steel", root, n=184)
    platter_metal(bar, plate)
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
    for name, shape in [("Crust", (1536, 1536)), ("Crumb", (728, 4096))]:
        y, x = np.indices(shape, dtype=np.float32)
        speck = field(rng, shape)
        grain = field(rng, shape, 2.9)
        clouds = field(rng, shape, 27)
        pores = np.clip(grain + 0.34 * speck + 0.18 * clouds - 0.95, 0, 1.6)
        bubbles = np.clip(field(rng, shape, 6.9) + 0.21 * grain - 1.34, 0, 1.9)
        hole = pores + 0.98 * bubbles
        bake = field(rng, shape, 97) + 0.41 * clouds
        if name == "Crust":
            r = np.hypot(x - 768, y - 768) / 760
            edge = np.clip(6 * (r + 0.009 * clouds - 0.825), 0, 1)
            colour = 10 * speck + 9 * grain + 7 * bake - 24 * hole
            rgb = [198, 139, 71] + colour[..., None] * [0.86, 1.0, 0.67]
            rgb -= edge[..., None] * [48, 58, 33]
            relief = 0.29 * grain + 0.19 * speck - 0.95 * hole + 0.86 * clouds
        else:
            # Heat is strongest at the pan and the exposed edges of both layers.
            edge = np.minimum.reduce([y, 727 - y, abs(y - 241)])
            roast = np.exp(-np.maximum(0, edge + 4 * clouds + 2 * grain) / 28)
            light = np.clip(0.53 * grain - 0.46 * bake + 0.25 * speck - 0.28, 0, 1)
            colour = 15 * speck + 12 * grain + 10 * clouds + 12 * bake - 69 * hole
            rgb = [187, 118, 57] + colour[..., None] * [0.91, 0.94, 0.66]
            rgb += light[..., None] * [51, 65, 58] - roast[..., None] * [49, 52, 34]
            relief = 0.53 * grain + 0.22 * speck - 2.75 * hole + 0.92 * clouds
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
        (0.762, 0.682, 0.553),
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
            (0.765, 0.692, 0.556),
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

    # In-memory counters without a texture directory keep the plain finish.
    finish = "icing" if getattr(bar.look, "folder", None) is not None else "satin"
    animate(bar, root, strips(*t.shape), frames(), FROST, finish)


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

    animate(bar, root, strips(len(x), t.shape[1]), bag(), CANVAS, "film")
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
    v = np.roll(tube.vertices, 1, axis=1)
    nozzle = bar.mesh(
        v,
        tube.faces,
        (0.53, 0.566, 0.579),
        "polish",
        root,
        True,
    )
    tip(bar, nozzle, v, tube.faces)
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
        # Locked cameras, cut in recorded time. Focus on the grip, both
        # contacts, the bridge and the return to the supporting cradle.
        shots = [
            (0, [-0.037, 0.633, 0.516], [-0.074, -0.074, 0.148], 29, 8),
            (74, [-0.068, 0.539, 0.318], [-0.042, 0, 0.134], 29, 9),
            (143, [-0.19, 0.194, 0.17], [-0.079, -0.004, 0.148], 25, 15),
            (231, [-0.172, 0.607, 0.368], [-0.075, -0.052, 0.135], 31, 8),
        ]
        poses = []
        for k, frame in enumerate(idx):
            _, eye, at, fov, stop = next(row for row in reversed(shots) if row[0] <= frame)
            poses.append(np.r_[eye, at])
            cam.CreateFocusDistanceAttr().Set(float(np.linalg.norm(np.subtract(eye, at))), k)
            cam.CreateFStopAttr().Set(100.0 * stop, k)
            cam.CreateFocalLengthAttr().Set(12.0 / np.tan(np.deg2rad(fov * 0.5)), k)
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
    # Resolve Python indices once so the shot and the pose use the same time.
    timeline = range(len(data["q"]))
    idx = [timeline[i] for i in idx]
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
    housings(bar, links)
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
    illumination(lights)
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
        texture_streaming=False,
        path_tracing_caches=False,
    )
