"""Florist's workroom, in metres. Everything here is scenery beyond the reach of the arms."""

import numpy as np
import trimesh
from pxr import UsdGeom, UsdLux

from demos.household.watercolor.appearance import linear
from demos.industrial.insole_trimming import geometry as g
from litchisim.render.ovrtx.film import area_light, new_stage
from litchisim.render.ovrtx.workshop import tube

from .botany import leaf
from .materials import patch, project, stock

M = 0.001


def daylight(path, fps):
    env = new_stage(path, fps=fps)
    sky = UsdLux.DomeLight.Define(env, "/Sky")
    sky.CreateIntensityAttr(190.0)
    sky.CreateColorAttr((0.82, 0.90, 1.0))
    sun = UsdLux.DistantLight.Define(env, "/Window")
    sun.CreateIntensityAttr(980.0)
    sun.CreateAngleAttr(9.0)
    sun.CreateColorAttr((1.0, 0.90, 0.76))
    UsdGeom.Xformable(sun).AddRotateXYZOp().Set((-24.0, -43.0, 0.0))
    area_light(env, "/Softbox", (1.35, 1.75), (-1.15, -0.45, 1.16),
               (0, 0, 0.18), 1250, (1.0, 0.98, 0.95))
    area_light(env, "/Bounce", (1.0, 1.35), (1.2, -0.82, 0.65),
               (0, 0, 0.22), 640, (0.83, 0.91, 1.0))
    area_light(env, "/Transom", (2.5, 1.8), (0.24, -1.35, 1.30),
               (0, 0.8, 0.12), 640, (1.0, 0.94, 0.88))
    area_light(env, "/Counter", (1.9, 0.6), (-0.5, 0.92, 1.26),
               (0, 1.35, 0.10), 760, (1.0, 0.88, 0.72))
    env.GetRootLayer().Save()


def turned(sc, profile, position, coat, tile=0.3):
    """Revolve (radius, height) rows, with the finish wrapped around the wall."""
    r, z = np.array(profile, float).T[:, :, None]
    a = np.linspace(0, 2 * np.pi, 73)
    grid = np.stack(np.broadcast_arrays(r * np.cos(a), r * np.sin(a), z), -1)
    run = np.r_[0, np.cumsum(np.hypot(*np.diff(np.array(profile, float), axis=0).T))]
    st = np.stack(np.broadcast_arrays(a * r.max() / tile, run[:, None] / tile), -1)
    patch(sc, grid + position, st, *coat)


def vessel(sc, x, y, z, r, h, coat, soil=None):
    """Thrown pots and rolled steel buckets with a recessed interior."""
    outline = [(0.002, 0), (0.70, 0), (0.75, 0.012), (0.77, 0.04), (0.955, 0.90), (0.985, 0.925),
               (1.00, 0.95), (1.0, 0.985), (0.97, 1.0), (0.925, 0.994), (0.91, 0.962),
               (0.70, 0.08), (0.67, 0.065), (0.002, 0.065)]
    turned(sc, np.array(outline) * [r, h], (x, y, z), coat)
    if soil:
        turned(sc, [(0.002, h * 0.86), (r * 0.6, h * 0.855), (r * 0.9, h * 0.84)], (x, y, z), soil)


def greens(sc, rng, foot, count, height, shades, size):
    """Cut eucalyptus standing in a bucket. The leaves lie on both sides of each stem."""
    for _ in range(count):
        a = rng.uniform(0, 2 * np.pi)
        lean = np.array([0.13 * np.cos(a), 0.085 * np.sin(a) - 0.075])
        t = np.linspace(0, 1, 12)
        tall = height * rng.uniform(0.74, 1.05)
        path = np.c_[0.055 * np.cos(a) + lean[0] * t**1.7, 0.055 * np.sin(a) + lean[1] * t**1.7,
                     tall * t] + foot
        shade = linear(shades[rng.integers(len(shades))])
        sc.mesh(*tube(path, 0.0019, 6), linear("5d5a41"), "rubber", smooth=True)
        for u in np.arange(0.42, 0.99, 0.052):
            base = np.array([np.interp(u, t, path[:, i]) for i in range(3)])
            for side in (0, np.pi):
                w, v = np.meshgrid(np.linspace(-1, 1, 7), np.linspace(0, 1, 8))
                span = size * rng.uniform(0.75, 1.15) * (1.2 - 0.6 * u)
                blade = np.stack([v, 0.44 * w * np.sin(np.pi * v**0.75)**0.7,
                                  0.16 * w**2 - 0.2 * v**2], -1) * span
                turn = g.rot("z", rng.uniform(0, 2 * np.pi) + side) @ g.rot("y", rng.uniform(-0.9, 0.1))
                patch(sc, blade @ turn.T + base, np.stack([0.5 + w / 2, v], -1), shade, "sage")


def bench_tools(sc, stalk, steel, linen, band):
    """Used snips, trimmings and a folded cloth on the far edge of the bench, on the table plane."""
    rng = np.random.default_rng(23)
    turn, shift = g.rot("z", 0.48), np.array([0.62, 0.43, 0.0])
    for side in (-1, 1):
        a = np.linspace(0, 2 * np.pi, 41)
        bow = np.c_[-0.062 + 0.033 * np.cos(a), side * (0.021 + 0.015 * np.sin(a)), 0 * a + 0.0052]
        sc.mesh(*tube(bow @ turn.T + shift, 0.0046, 12), linear("27302f"), "rubber", smooth=True)
        blade = np.array([[-0.032, 0.011], [-0.027, 0.004], [0.004, -0.006], [0.064, -0.001], [0.030, 0.008],
                          [0.002, 0.009]]) * [1, side]
        flat = 0.0053 + 0.0011 * side + np.array([-0.001, 0.001])
        hull = trimesh.convex.convex_hull([[*p, z] for p in blade for z in flat])
        sc.mesh(hull.vertices @ turn.T + shift, hull.faces, linear("b9bcba"), "metal")
    sc.disk(shift + [0, 0, 0.0052], 0.0045, 0.0086, linear("7b7f7e"))
    for x, y, a, span in [(0.10, 0.44, 0.4, 0.071), (0.155, 0.405, 2.0, 0.044), (0.02, 0.50, 1.1, 0.052),
                          (0.21, 0.49, 2.7, 0.083), (0.27, 0.40, 0.9, 0.031)]:
        ends = np.array([[-0.5, 0], [0.5, 0]]) * span @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
        line = np.c_[np.linspace(*ends, 6) + [x, y], np.full(6, 0.0036)]
        sc.mesh(*tube(line, 0.0036, 14), linear("5c7038"), "", smooth=True)
        for e in (0, -1):
            sc.disk(line[e], 0.0033, 0.0002, linear("b9b98a"), "", axis="x" if abs(np.cos(a)) > 0.7 else "y")
    for x, y, a, span in [(0.06, 0.42, 0.7, 44), (0.18, 0.445, 3.6, 51), (-0.03, 0.455, 2.2, 38),
                          (0.30, 0.50, 5.1, 47)]:
        blade = leaf(np.zeros(3), a, span, 0.05, rng.uniform(-0.2, 0.2)) * M
        blade += [x, y, 0.0006 - blade[..., 2].min()]
        t, u = np.mgrid[0:1:blade.shape[0] * 1j, 0:1:blade.shape[1] * 1j]
        patch(sc, blade, np.stack([u, t], -1), stalk, "")
    # A used tea towel folded once, with two woven bands and a few long creases.
    v, u = np.mgrid[-1:1:120j, -1:1:200j]
    side = np.maximum(abs(u), abs(v))
    inset = side / np.maximum((abs(u)**9 + abs(v)**9)**(1 / 9), 1e-9)
    edge = np.sqrt(np.clip((1 - side) / 0.045, 0, 1))
    z = 0.0052 + 0.0034 / (1 + np.exp(-(v + 0.35 + 0.07 * np.sin(2 * u)) / 0.02))
    for _ in range(9):
        a, c, wide = rng.uniform([0, -0.8, 0.045], [np.pi, 0.8, 0.13])
        across = np.cos(a) * u + np.sin(a) * v - c + 0.04 * np.sin(3 * (np.cos(a) * v - np.sin(a) * u) + 9 * c)
        z = z + rng.uniform(0.0006, 0.0024) * np.exp(-(across / wide)**2) * (0.6 + 0.4 * np.sin(3 * v + 7 * c + 2 * u))
    x, y = 0.128 * u * inset, 0.080 * v * inset
    shape = np.stack([x + 0.002 * np.sin(3 * v + 1), y + 0.002 * np.sin(3.4 * u), edge * z], -1)
    shape = shape @ g.rot("z", -0.13).T + [-0.44, 0.49, 0.0003]
    st = np.stack([x, y], -1) / 0.11
    for start, stop, cloth in [(0, 22, linen), (22, 34, band), (34, 41, linen), (41, 46, band), (46, 199, linen)]:
        patch(sc, shape[:, start:stop + 1], st[:, start:stop + 1], *cloth)


def room(sc):
    rng = np.random.default_rng(51)
    plaster = stock(sc, "bdbcae", "plaster", (26, 40), tone=4, rough=0.82, relief=0.6)
    paint = stock(sc, "4c665d", "paint", (300, 16), tone=2.4, rough=0.46, relief=0.16)
    beech = stock(sc, "94704f", "beech", (120, 5), tone=10, rough=0.50, relief=0.22)
    zinc = stock(sc, "a9b0b0", "zinc", (24, 44), tone=5, rough=0.36, relief=0.10, metalness=0.94)
    clay = stock(sc, "b07a5c", "clay", (60, 9), tone=8, rough=0.80, relief=0.24)
    glaze = stock(sc, "cfcab8", "glaze", (8, 8), tone=4, rough=0.24, relief=0.05)
    slate = stock(sc, "5d6f70", "slate", (40, 9), tone=5, rough=0.42, relief=0.14)
    kraft = stock(sc, "b08e66", "kraft", (24, 260), tone=5, rough=0.74, relief=0.16)
    linen = stock(sc, "a8a08d", "linen", (300, 300), tone=11, rough=0.88, relief=0.7)
    band = stock(sc, "56707a", "linen", (300, 300), tone=11, rough=0.88, relief=0.7)
    stock(sc, "4a3a2e", "soil", (300, 300), tone=16, rough=0.95, relief=1.2)
    soil = linear("4a3a2e"), "soil"
    sage = "7d9583", "93a994", "68846f"
    for shade in sage:
        stock(sc, shade, "sage", (9, 60), tone=7, rough=0.52, relief=0.12, thin_walled=True,
              enable_diffuse_transmission=True, subsurface_weight=0.3)

    def board(p, size, coat, tile=1.2):
        body = trimesh.creation.box(extents=size)
        mesh = sc.geo(body.vertices + p, body.faces, *coat, "/World")
        project(mesh, tile, rng.random(2), int(np.argmax(size)))

    # Plaster, recessed kickboard, cabinet, ledge and wall-mounted rack.
    board([0, 1.65, 0.75], [10, 0.10, 3.1], plaster, 1.6)
    board([0, 0.6, -0.796], [6.4, 2.2, 0.008], stock(sc, "8b877d", "floor", (12, 90), rough=0.55), 1.6)
    board([0.242, 1.345, -0.745], [4.78, 0.51, 0.11], slate)
    board([0.242, 1.315, -0.334], [4.82, 0.57, 0.712], slate)
    board([0.242, 1.28, 0.042], [4.88, 0.64, 0.04], beech)
    for i in range(-4, 6):
        x = i * 0.484
        for z, h in [(-0.078, 0.188), (-0.433, 0.508)]:
            board([x, 1.02, z], [0.474, 0.020, h], paint, 0.8)
            for dx in [-0.056, 0.056]:
                sc.disk([x + dx, 0.996, z], 0.005, 0.028, linear("95774e"), axis="y")
            sc.disk([x, 0.982, z], 0.005, 0.13, linear("b08b5a"), axis="x")
    for height in [0.48, 0.89]:
        board([0, 1.47, height - 0.017], [3.38, 0.26, 0.034], beech)
        for x in [-1.45, -0.5, 0.5, 1.45]:
            sc.box([x, 1.59, height - 0.12], [0.032, 0.02, 0.172], linear("524737"))
            sc.box([x, 1.461, height - 0.04], [0.032, 0.238, 0.012], linear("524737"))

    counter = 0.062
    for x, y, r, h, coat, fill in [
        (-0.99, 1.23, 0.150, 0.32, zinc, 13), (-0.70, 1.16, 0.110, 0.25, zinc, 9),
        (-0.47, 1.33, 0.085, 0.17, glaze, 0), (0.63, 1.24, 0.135, 0.30, zinc, 12),
        (0.90, 1.14, 0.085, 0.17, clay, 0), (0.40, 1.33, 0.075, 0.21, slate, 0),
    ]:
        vessel(sc, x, y, counter, r, h, coat, None if fill or coat is glaze else soil)
        if fill:
            greens(sc, rng, np.array([x, y - 0.01, counter + 0.03]), fill, h + 0.27, sage, 0.060)
    for x, r, h, coat in [(-0.80, 0.083, 0.14, clay), (-0.60, 0.075, 0.15, clay), (-0.41, 0.083, 0.14, clay),
                          (-0.10, 0.060, 0.17, glaze), (0.05, 0.070, 0.11, slate), (0.72, 0.09, 0.15, clay)]:
        vessel(sc, x, 1.47, 0.48, r, h, coat, soil if coat is clay else None)

    # Kraft roll in its cutter, resting on the counter, with the loose end over the edge.
    for x in (-0.335, 0.165):
        sc.box([x, 1.17, counter + 0.050], [0.012, 0.15, 0.10], linear("3b3f3c"))
    sc.disk([-0.085, 1.17, counter + 0.071], 0.012, 0.54, linear("6d6f6b"), axis="x")
    a = np.linspace(0.3, 0.3 + 2 * np.pi, 49)
    end = np.r_[np.c_[0.059 * np.cos(a), 0.059 * np.sin(a) + 0.071],
                [[-0.03, 0.0125], [-0.07, 0.0020], [-0.10, 0.0010], [-0.12, 0.0016], [-0.137, 0.0048],
                 [-0.150, 0.0110], [-0.158, 0.0190]]]
    x, row = np.meshgrid(np.linspace(-0.315, 0.145, 9), np.arange(len(end)))
    grid = np.stack([x, 1.17 + end[row, 0], counter + end[row, 1]], -1)
    patch(sc, grid, np.stack([x, row * 0.008], -1) / 0.5, *kraft)
    # Twine and ribbon reels.
    for x, y, r, h, tone in [(0.235, 1.09, 0.028, 0.055, "b39a6c"), (0.30, 1.07, 0.030, 0.030, "41595f"),
                             (0.30, 1.07, 0.030, 0.086, "d3c9b4")]:
        z = counter + (0.030 if h > 0.08 else 0)
        size = h - (z - counter)
        for k in range(3):
            sc.disk([x, y, z + size / 2], r - 0.002 * k, size * (0.8 if k == 0 else 1), linear(tone), "rubber")
        sc.disk([x, y, z + size / 2], 0.009, size + 0.0006, linear("5b4a36"), "rubber")
    # Double socket with its flex along the wall.
    sc.box([0.27, 1.597, 0.27], [0.146, 0.010, 0.086], linear("d9d6ca"), "")
    for dx in (-0.034, 0.034):
        for k, z in [(0, 0.012), (-0.011, -0.012), (0.011, -0.012)]:
            sc.box([0.27 + dx + k, 1.5915, 0.27 + z], [0.006, 0.002, 0.009], linear("262826"), "rubber")
    bench_tools(sc, linear("3e673c"), zinc, linen, band)
