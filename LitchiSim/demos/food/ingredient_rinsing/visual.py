"""Three-dimensional cut faces, stainless sink and playback of the measured liquid surface."""

import json
from pathlib import Path
from types import SimpleNamespace

import mujoco as mj
import numpy as np
import trimesh as tm
from PIL import Image
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.spatial.transform import Rotation

from demos.food.dough_shaping.visual import arm_art, hand_art, matrix
from demos.food.ice_scooping.visual import block
from demos.food.lime_slicing.bar import BLACK, STEEL, rounded
from demos.food.lime_slicing.citrus import material, normals, points, surface
from litchisim.render.ovrtx.ego_camera import ego_camera
from litchisim.render.ovrtx.stage import render_usd
from litchisim.render.ovrtx.usd import set_mdl_surface

from .appearance import WashCounter, sink_beads
from .model import (
    BASE,
    DIVIDER,
    DRAIN,
    FLOOR,
    FPS,
    HALF,
    RAD,
    REACH,
    REST_Z,
    RX,
    RY,
    STEM,
    STRAINERS,
    TAP,
    TAP_AXIS,
    TRAY,
    N,
    build,
)
from .water import COLS, DX, RADIUS, ROWS

WATER = (0.456, 0.814, 0.865)
SHEET = (0.521, 0.815, 0.836)
CREAM = (0.78, 0.73, 0.627)
WHEAT = (0.695, 0.384, 0.169)
BRONZE = (0.417, 0.209, 0.069)
TEAL = (0.036, 0.06, 0.063)
SILVER = (0.50, 0.525, 0.544)


def strips(n, m, wrap=True):
    a = np.arange(n * m).reshape(n, m)
    k = a[:-1] if wrap else a[:-1, :-1]
    x = k.ravel()
    y = np.roll(k, -1, axis=1).ravel() if wrap else x + 1
    return np.vstack((np.c_[x, y, x + m], np.c_[y, y + m, x + m]))


def basin(bar, root, layers, col, finish):
    v = []
    for w, h, rad, z in layers:
        curve = rounded(w, h, rad, 14)
        v.append(np.c_[curve, np.full(len(curve), z)])
    return bar.mesh(np.vstack(v), strips(len(v), len(curve)), col, finish, root, True)


def station(bar):
    root = "/World/Bar"
    for y in (0.03, 0.35):
        for x in (-0.365, 0.35):
            bar.box(
                [x, y, 1.32], [0.49, 0.099, 0.022], (0.88, 0.916, 0.935), "porcelain"
            )
    # Narrow overhead strips provide reflections on the moving free surface.
    for y in (0.309, 0.378):
        bar.box(
            [0.063, y, 0.82], [0.44, 0.039, 0.014], (0.88, 0.916, 0.935), "porcelain"
        )
    mat = bar.coat((0.88, 0.916, 0.935), "porcelain")
    shader = UsdShade.Shader.Get(bar.s, mat.GetPath().AppendChild("surface"))
    shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(
        Gf.Vec3f(5.0, 5.2, 5.45)
    )
    bar.box([0, 0, -0.899], [4.0, 4.0, 0.04], (0.148, 0.153, 0.141), "satin")
    bar.box([0, 0, -0.517], [1.62, 0.994, 0.734], (0.12, 0.178, 0.17), "satin")
    bar.box([0, 0.556, 0.41], [3.8, 0.065, 2.4], (0.225, 0.251, 0.227), "satin")
    rng = np.random.default_rng(96)
    for row in range(9):
        for k in range(-8, 9):
            tint = tuple(np.array([0.648, 0.725, 0.661]) * rng.uniform(0.93, 1.045))
            block(
                bar,
                root,
                [0.187 * (k + (row % 2) * 0.5), 0.521, row * 0.095 + 0.045],
                [0.184, 0.012, 0.092],
                0.002,
                tint,
            )
    for s in (-1, 1):
        block(
            bar, root, [0.454 * s, 0, -0.07], [0.472, 1.3, 0.14], 0.004, STEEL, "steel"
        )
        block(
            bar,
            root,
            [0, 0.403 * s, -0.07],
            [0.436, 0.234, 0.14],
            0.004,
            STEEL,
            "steel",
        )
        block(
            bar,
            root,
            [TRAY[0] + s * 0.085, TRAY[1], -0.060 + 0.5 * REST_Z],
            [0.018, 0.098, 0.116 + REST_Z],
            0.005,
            STEEL,
            "polish",
        )
        block(
            bar,
            root,
            [TRAY[0] + s * 0.085, TRAY[1], REST_Z - 0.006],
            [0.018, 0.098, 0.012],
            0.003,
            SILVER,
            "steel",
        )
    # The low sink bottom and curved corners are seen through the coverage of the frame.
    bar.box([0, 0, DRAIN - 0.012], [0.438, 0.58, 0.024], (0.375, 0.405, 0.431), "steel")
    basin(
        bar,
        root,
        [
            (0.237, 0.305, 0.050, 0.001),
            (0.231, 0.299, 0.048, 0.004),
            (0.223, 0.291, 0.044, 0.004),
            (0.218, 0.286, 0.038, -0.003),
            (0.215, 0.283, 0.033, -0.099),
            (0.212, 0.28, 0.032, -0.109),
            (0.204, 0.272, 0.032, -0.116),
            (0.190, 0.258, 0.028, DRAIN),
        ],
        SILVER,
        "steel",
    )
    block(
        bar, root, [0.0, DIVIDER, -0.065], [0.436, 0.044, 0.106], 0.006, SILVER, "steel"
    )
    sink_beads(bar, WATER)
    for centre in STRAINERS:
        strainer(bar, centre)
    faucet(bar)


def strainer(bar, centre):
    for rad, z, col, finish in [
        (0.047, 0.0006, STEEL, "polish"),
        (0.042, 0.0012, BLACK, "rubber"),
        (0.039, 0.0019, SILVER, "steel"),
        (0.010, 0.0027, STEEL, "polish"),
    ]:
        bar.cylinder([0, centre, DRAIN + z], rad, 0.001, col, finish)
    for radius, count in ((0.017, 11), (0.026, 17), (0.034, 22)):
        for a in np.arange(count) * (2 * np.pi / count):
            bar.cylinder(
                [radius * np.sin(a), centre + radius * np.cos(a), DRAIN + 0.00255],
                0.0027,
                0.00035,
                BLACK,
                "satin",
                n=14,
            )


def faucet(bar):
    root = "/World/Bar"
    bar.lathe(
        [*STEM[:2], 0],
        [
            (0, 0),
            (0.033, 0),
            (0.033, 0.006),
            (0.029, 0.011),
            (0.025, 0.012),
            (0.025, 0.101),
            (0.018, 0.121),
            (0.015, 0.122),
            (0.015, 0.398),
            (0, 0.398),
        ],
        SILVER,
        "polish",
    )
    bar.cylinder(
        [STEM[0] + 0.037, STEM[1], 0.07], 0.019, 0.038, STEEL, "polish", axis=0
    )
    block(
        bar,
        root,
        [STEM[0] + 0.058, STEM[1], 0.106],
        [0.014, 0.014, 0.094],
        0.005,
        STEEL,
        "polish",
    )
    a = np.linspace(0, np.pi / 2, 24)
    axis = np.vstack(
        (
            np.c_[REACH - 0.038 + 0.038 * np.cos(a), 0.393 + 0.038 * np.sin(a)],
            np.c_[0.027 - 0.027 * np.sin(a), 0.404 + 0.027 * np.cos(a)],
        )
    )
    d = np.gradient(axis, axis=0)
    d = d / np.linalg.norm(d, axis=1, keepdims=True)
    u = np.arange(36) * (2 * np.pi / 36)
    tangent = np.array([TAP_AXIS[1], -TAP_AXIS[0], 0.0])
    v = np.vstack(
        [
            np.array([*TAP[:2], z])
            + y * TAP_AXIS
            + 0.011
            * (
                np.cos(u)[:, None] * tangent
                + np.sin(u)[:, None] * (dz * TAP_AXIS - np.array([0, 0, dy]))
            )
            for (y, z), (dy, dz) in zip(axis, d, strict=True)
        ]
    )
    bar.mesh(v, strips(len(axis), len(u)), SILVER, "polish", root, True)
    bar.cylinder(TAP + [0, 0, 0.007], 0.0123, 0.014, STEEL, "polish")
    bar.cylinder(TAP + [0, 0, 0.0142], 0.012, 0.0015, BLACK, "rubber")
    bar.cylinder(TAP, 0.009, 0.0014, BLACK, "rubber")
    for i in range(3):
        block(
            bar,
            root,
            [0.444, -0.363, 0.005 + 0.009 * i],
            [0.148, 0.188, 0.010],
            0.004,
            (0.085, 0.268, 0.335),
            "vinyl",
        )
    for i in range(3):
        bar.box(
            [0.444, -0.406 - i * 0.007, 0.0284],
            [0.146, 0.003, 0.001],
            (0.637, 0.755, 0.754),
            "vinyl",
        )


def dish(bar, root):
    block(
        bar,
        root,
        [0, 0, 0.003],
        [0.218, 0.110, 0.006],
        0.0029,
        (0.82, 0.565, 0.303),
        "porcelain",
    )
    # Moulded fibre finish and a rolled rim on the shallow dish.
    basin(
        bar,
        root,
        [
            (0.104, 0.050, 0.013, 0.002),
            (0.110, 0.056, 0.015, 0.0025),
            (0.112, 0.058, 0.016, 0.005),
            (0.112, 0.058, 0.016, 0.044),
            (0.1127, 0.0587, 0.016, 0.046),
            (0.111, 0.057, 0.016, 0.047),
            (0.108, 0.054, 0.014, 0.046),
            (0.108, 0.054, 0.014, 0.010),
            (0.107, 0.053, 0.014, 0.007),
            (0.103, 0.049, 0.012, 0.006),
        ],
        WHEAT,
        "porcelain",
    )
    basin(
        bar,
        root,
        [
            (0.112, 0.058, 0.016, 0.0435),
            (0.113, 0.059, 0.017, 0.044),
            (0.113, 0.059, 0.017, 0.046),
            (0.112, 0.058, 0.016, 0.0472),
            (0.108, 0.054, 0.014, 0.0468),
        ],
        CREAM,
        "porcelain",
    )


def cut_surface(folder, name, j):
    """Paint the seed locules, moist flesh and the mottled transition into the rind."""
    rng = np.random.default_rng(6441 + j)
    t = np.linspace(-1.025, 1.025, 640, dtype="f")
    x, y = np.meshgrid(t, t[::-1])

    def noise(sigma):
        a = gaussian_filter(rng.normal(size=x.shape).astype("f"), sigma)
        return a / np.std(a)

    fine = noise(0.75)
    soft = noise(5.0)
    angle = np.arctan2(y, x)
    r = np.hypot(x, y) + 0.003 * soft + 0.003 * fine
    green = np.clip((r - 0.66) / 0.30, 0, 1) ** 1.7
    rim = np.clip((r - 0.936) / 0.054, 0.0, 1.0)
    variation = 3.0 * fine + 4.0 * soft + 3.0 * np.sin(54 * angle + soft * 0.2) * green
    color = (
        np.array((214.0, 224.0, 126.0))
        + green[..., None] * [-64.0, -35.0, -71.0]
        + variation[..., None]
    )
    height = 0.065 * fine + 0.09 * soft

    def patch(v, colour):
        nonlocal color
        color += (np.array(colour) - color) * v[..., None]

    for k in range(3):
        a = k * np.pi * 2 / 3.0 + j * 0.33
        u = np.cos(a) * x + np.sin(a) * y
        v = np.cos(a) * y - np.sin(a) * x
        cavity = ((u - 0.345) / 0.308) ** 2 + ((v + 0.033 * np.sin(9 * u)) / 0.235) ** 2
        g = np.exp(-(cavity**2))
        patch(0.81 * g, (169, 187, 93))
        height -= 1.6 * g
        for m in range(5):
            for side in (-1, 1):
                ang = side * rng.uniform(0.31, 0.91)
                du = u - rng.uniform(0.162, 0.197) - 0.088 * m
                dv = v - side * rng.uniform(0.055, 0.138)
                seed = ((du * np.cos(ang) + dv * np.sin(ang)) / 0.081) ** 2 + (
                    (dv * np.cos(ang) - du * np.sin(ang)) / 0.029
                ) ** 2
                shade = np.exp(-seed * 0.93)
                patch(0.64 * shade, (134.0, 156.0, 80.0))
                patch(0.9 * np.exp(-(seed**2) * 2.1), (249.0, 241.0, 184.0))
                height += 2.3 * shade
    patch(rim, (83.0, 117.0, 39.0))
    color += (1.9 * fine + 1.2 * soft)[..., None]
    gy, gx = np.gradient(height)
    normals = np.stack((-gx, gy, np.ones_like(gy)), -1)
    normals /= np.linalg.norm(normals, axis=-1, keepdims=True)
    for key, data in [(name, color), (name + "_n", 127.5 * (1.0 + normals))]:
        Image.fromarray(np.clip(data, 0, 255).astype("uint8")).save(
            folder / (key + ".png")
        )
    # Seamless peel bands with fine lenticels, veins and darker lengthwise ridges.
    a = np.linspace(0, 2 * np.pi, 640)[None, :]
    stripe = (
        7 * np.sin(16 * a + soft * 0.12)
        + 5 * np.sin(7 * a)
        + 9 * np.sin(29 * a)
        + 3 * soft
        + 3 * fine
    )
    dots = np.clip((soft + 0.45 * fine - 1.6) * 1.45, 0.0, 1.0)
    peel = np.array([74, 121, 35]) + stripe[..., None] + dots[..., None] * [66, 62, 37]
    Image.fromarray(np.clip(peel, 0, 255).astype("uint8")).save(
        folder / (name + "Skin.png")
    )


def vegetable(bar, folder, root, j):
    name = f"Squash{j}"
    cut_surface(folder, name, j)
    mat = material(bar.s, folder, name, 0.255)
    rind = material(bar.s, folder, name + "Skin", 0.34, False)
    a = np.linspace(0, np.pi * 2, 97)
    xy = np.c_[np.cos(a), np.sin(a)]
    r = RAD * (
        1.0
        + 0.008 * np.sin(5 * a + j)
        + 0.006 * np.cos(8 * a)
        + 0.002 * np.cos(21 * a + j)
    )
    slope = 0.00027 * np.sin(a + j * 3)
    v = []
    for delta, z in [
        (-0.001, -HALF),
        (-0.0002, -HALF + 0.0004),
        (0.0, -HALF + 0.001),
        (0.0001, 0.0),
        (0.0, HALF - 0.00075),
        (-0.0002, HALF - 0.00024),
        (-0.00072, HALF),
    ]:
        v.append(np.c_[(r + delta)[:, None] * xy, z + slope])
    uv = np.stack(np.meshgrid(a / (2 * np.pi), np.linspace(0, 1, len(v))), -1)
    surface(
        bar.s,
        root + "/Peel",
        np.vstack(v),
        strips(len(v), len(a), False),
        rind,
        uv.reshape(-1, 2),
    )
    for side in [-1, 1]:
        rings = []
        for t in np.linspace(0.001, 1, 12):
            p = (r - 0.00072)[:, None] * xy * t
            rings.append(
                np.c_[
                    p,
                    side * HALF
                    + t * slope
                    + side * 0.00008 * np.sin(3 * a) * np.sin(t * np.pi),
                ]
            )
        verts = np.vstack(rings)
        surface(
            bar.s,
            root + ("/Cut" if side > 0 else "/Back"),
            verts,
            strips(len(rings), len(a), False)[:, ::-side],
            mat,
            0.5 + verts[:, :2] / (RAD * 2.05),
        )


def liquid_material(bar):
    mat = bar.coat(WATER, "polish")
    set_mdl_surface(
        mat,
        str(mat.GetPath()) + "/stream",
        "OmniGlass.mdl",
        "OmniGlass",
        {
            "glass_color": [0.97, 0.99, 1.0],
            "reflection_color": [1.0, 1.0, 1.0],
            "glass_ior": 1.333,
            "thin_walled": False,
            "depth": 0.0,
            "frosting_roughness": 0.115,
        },
    )
    mat = bar.coat(SHEET, "polish")
    set_mdl_surface(
        mat,
        str(mat.GetPath()) + "/water",
        "OmniGlass.mdl",
        "OmniGlass",
        {
            "glass_color": [0.944, 0.976, 0.993],
            "reflection_color": [0.95, 0.99, 1.0],
            "glass_ior": 1.333,
            "thin_walled": True,
            "depth": 0.0,
            "frosting_roughness": 0.03,
        },
    )


def animate(bar, root, faces, states, col=WATER, finish="polish", smooth=True):
    mesh = None
    for k, v in enumerate(states):
        if mesh is None:
            mesh = bar.mesh(v, faces, col, finish, root, smooth)
            mesh.CreateDoubleSidedAttr(False)
        mesh.GetPointsAttr().Set(points(v), k)
        if smooth:
            mesh.GetNormalsAttr().Set(points(normals(v, faces)), k)


def surface_mesh(bar, root, data, idx):
    # Continue the neighbouring free surface inside each opaque solid.
    # This avoids a visual cliff at the partially submerged food boundary.
    h = data["depth"].reshape(-1, ROWS, COLS)
    bed = data["bed"].reshape(-1, ROWS, COLS)
    x, y = np.meshgrid(
        np.linspace(-RX + 0.0001, RX - 0.0001, 79),
        np.linspace(-RY + 0.0001, RY - 0.0001, 47),
    )
    x = x.ravel()
    y = y.ravel()
    corner = np.hypot(
        np.maximum(0, abs(x) - RX + 0.014), np.maximum(0, abs(y) - RY + 0.014)
    )
    scale = np.minimum(1.0, 0.0139 / np.maximum(corner, 1.0e-6))
    x -= np.sign(x) * np.maximum(0, abs(x) - RX + 0.014) * (1.0 - scale)
    y -= np.sign(y) * np.maximum(0, abs(y) - RY + 0.014) * (1.0 - scale)
    uv = np.stack([(y + RY) / DX - 0.5, (x + RX) / DX - 0.5])
    face = strips(47, 79, False)

    xx, yy = np.meshgrid(
        (np.arange(COLS) + 0.5) * DX - RX, (np.arange(ROWS) + 0.5) * DX - RY
    )

    def states():
        for k in idx:
            # Interpolate relative to the hydrostatic slope. Averaging raw
            # depths across a tilted disk makes an artificial circular ridge.
            q = data["q"][k, N : N + 7]
            inv = Rotation.from_quat(q[[4, 5, 6, 3]]).inv()
            g = inv.apply([0.0, 0.0, -9.81] - data["acc"][k])
            plane = (xx * g[0] + yy * g[1]) / max(1.0, -g[2])
            valid = bed[k] < 0.0002
            level = h[k] + bed[k]
            weights = np.maximum(gaussian_filter(valid.astype(float), 1.4), 1.0e-6)
            estimate = plane + gaussian_filter((level - plane) * valid, 1.4) / weights
            wet = (
                gaussian_filter((valid & (h[k] > 1.0e-5)).astype(float), 1.4) / weights
            )
            field = np.where(valid, level, np.maximum(0.0, estimate) * wet)

            height = map_coordinates(field, uv, order=3, mode="nearest")
            z = FLOOR + np.maximum(0.00001, height)
            z[height < 0.00005] = FLOOR - 0.00025
            yield np.c_[x, y, z]

    animate(bar, root, face, states(), SHEET)


def stream(bar, data, idx, params):
    positions, volume, phase = (data[key][idx] for key in ("jet", "volume", "phase"))
    if volume.max() <= 0.0:
        return
    rate = params["flow_lpm"] / 60000
    speed = rate / (np.pi * RADIUS**2)
    # Escaped spray and missed primary sections both drain to the sink.
    # Distinguish them by their recorded section volume.
    active = (volume > 0.90 * rate / params["hz"]) & (phase != 3)
    last = []
    for p, mask in zip(positions, active, strict=True):
        heights = np.sort(p[mask, 2])[::-1]
        end = np.flatnonzero(np.diff(heights) < -4.0 / params["hz"])
        last.append(
            heights[end[0]] if len(end) else (heights[-1] if len(heights) else TAP[2])
        )
    last = np.array(last)
    last -= 0.0008
    root = "/World/Bar"
    # Radius follows the local fall speed and section flux. Small corrugations
    # and bubbles are optical detail on the recorded continuous portion.
    ang = np.arange(16)[None, :] * np.pi / 8

    def sections():
        for k, zmin in zip(idx, last, strict=True):
            z = np.linspace(TAP[2] + 0.0002, zmin, 138)[:, None]
            speed_z = np.sqrt(np.maximum(0.001, speed**2 + 19.62 * (TAP[2] - z)))
            radius = np.sqrt(rate / (np.pi * speed_z))
            t = (k + 1) / FPS - (speed_z - speed) / 9.81
            w = (
                1.0
                + 0.083 * np.sin(372 * t + ang * 3.0)
                + 0.043 * np.cos(556 * t + 2.0 * ang)
            )
            dx = radius * (w * np.cos(ang) + 0.1 * np.sin(113 * t))
            dy = radius * (w * np.sin(ang) + 0.1 * np.cos(141 * t))
            verts = np.c_[
                TAP[0] + dx.flatten(), TAP[1] + dy.flatten(), np.repeat(z.ravel(), 16)
            ]
            yield np.vstack((verts, [*TAP[:2], z[0, 0]], [*TAP[:2], z[-1, 0]]))

    x = np.arange(16)
    y = np.roll(x, -1)
    m = 16 * 138
    f = np.vstack(
        (
            strips(138, 16)[:, ::-1],
            np.c_[x, y, np.full(16, m)],
            np.c_[y + m - 16, x + m - 16, np.full(16, m + 1)],
        )
    )
    animate(bar, root, f, sections())
    unit = tm.creation.icosphere(subdivisions=1)

    def spheres(n, parts, color, finish):
        faces = np.vstack([unit.faces + i * len(unit.vertices) for i in range(n)])

        def seq():
            for centres, axes in parts:
                yield (
                    centres[:, None, :]
                    + np.asarray(unit.vertices)[None, :, :] * axes[:, None, :]
                ).reshape(-1, 3)

        animate(bar, root, faces, seq(), color, finish)

    spray = (volume > 0.0) & (~active)
    count = int(spray.sum(1).max())

    def drops():
        for pos, vol, mask in zip(positions, volume, spray, strict=True):
            m = mask.sum()
            xyz = np.tile(TAP + [0, 0, 0.005], (count, 1))
            xyz[:m] = pos[mask]
            scale = np.full((count, 3), 0.000001)
            scale[:m] = np.cbrt(vol[mask, None] * 0.75 / np.pi) * [0.94, 0.94, 1.13]
            yield xyz, scale

    if count:
        spheres(count, drops(), WATER, "polish")
    bubbles = 420

    def air():
        for pos, mask, k in zip(positions, active, idx, strict=True):
            rng = np.random.default_rng(673 + k)
            cloud = pos[mask]
            if len(cloud) == 0:
                cloud = np.array([TAP])
            p = cloud[rng.integers(0, len(cloud), bubbles)].copy()
            p[:, :2] += rng.uniform(-0.0019, 0.0019, (bubbles, 2))
            yield p, rng.uniform(0.00049, 0.00108, (bubbles, 1)) * [[1.0, 1.0, 2.4]]

    aerated = (0.81, 0.905, 0.939)
    spheres(bubbles, air(), aerated, "porcelain")
    mat = bar.coat(aerated, "porcelain")
    shader = UsdShade.Shader.Get(bar.s, mat.GetPath().AppendChild("surface"))
    shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(
        Gf.Vec3f(0.19, 0.195, 0.20)
    )
    # The aerator introduces sub-grid bubbles. Their visible patch is attached
    # to the actual end of the falling stream and stops when it leaves the pan.
    foam = (0.775, 0.86, 0.936)
    mat = bar.coat(foam, "porcelain")
    shader = UsdShade.Shader.Get(bar.s, mat.GetPath().AppendChild("surface"))
    shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(
        Gf.Vec3f(0.12, 0.14, 0.15)
    )

    def spray_foam():
        for k, z in zip(idx, last, strict=True):
            rng = np.random.default_rng(7011 + k)
            a = rng.uniform(0.0, 2.0 * np.pi, 118)
            r = 0.003 + rng.exponential(0.0038, len(a))
            dz = rng.exponential(0.00075, len(a))
            p = np.c_[TAP[0] + r * np.cos(a), TAP[1] + r * np.sin(a), z + dz + 0.0003]
            size = rng.uniform(0.00032, 0.00087, (len(a), 1))
            if (
                z < TAP[2] - 0.001
                and z > DRAIN + 0.01
                and z < data["q"][k, N + 2] + 0.05
            ):
                yield p, size * [[1.0, 1.0, 0.91]]
            else:
                yield (
                    np.tile(TAP + [0.0, 0.0, 0.004], (len(a), 1)),
                    np.full((len(a), 3), 0.000001),
                )

    spheres(118, spray_foam(), foam, "porcelain")


def glisten(bar, root, dose, idx):
    # Wet micro-highlights remain attached to the rinsed material.
    sphere = tm.creation.icosphere(subdivisions=1)
    rng = np.random.default_rng(17)
    n = 57
    a = rng.uniform(0, 2 * np.pi, n)
    bins = np.rint(4 * a / np.pi).astype(int) % 8
    r = np.sqrt(rng.random(n)) * (RAD - 0.0015)
    xyz = np.c_[r * np.cos(a), r * np.sin(a), HALF + 0.00014 * np.sin(a)]
    size = rng.uniform(0.00021, 0.0012, (n, 1))
    f = np.vstack([sphere.faces + i * len(sphere.vertices) for i in range(n)])

    def beads():
        for k in idx:
            wet = 1.0 - np.exp(-dose[k, bins, None] * 4.0e5)
            scale = (0.000002 + wet * size) * [1.0, 1.0, 0.53]
            yield (
                xyz[:, None, :]
                + np.asarray(sphere.vertices)[None, :, :] * scale[:, None, :]
            ).reshape(-1, 3)

    animate(bar, root, f, beads(), SHEET)


def camera(stage, view, ratio, idx, q):
    if view == "ego":
        return ego_camera(stage, __file__, ratio, idx)
    cam = UsdGeom.Camera.Define(stage, "/World/ReleaseCamera")
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.001, 10.0))
    cam.CreateVerticalApertureAttr(24.0)
    cam.CreateHorizontalApertureAttr(24.0 * ratio)
    if view == "water":
        # Keep the rim stable in frame so the free motion of the two slices
        # can be read relative to the waterline and to the dish.
        cam.CreateFocalLengthAttr(44.0)
        op = cam.AddTransformOp()
        for i, k in enumerate(idx):
            pose = q[k, N : N + 7]
            r = Rotation.from_quat(pose[[4, 5, 6, 3]]).as_matrix()
            eye = pose[:3] + r @ [0.204, -0.029, 0.282]
            look = pose[:3] + r @ [0.032, 0.0, 0.026]
            op.Set(
                Gf.Matrix4d()
                .SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*look), Gf.Vec3d(*r[:, 2]))
                .GetInverse(),
                i,
            )
        return
    fixed = {
        "top": ([0.004, -0.124, 0.794], [0.0, 0.0, 0.068], 38.0),
        "wide": ([0.15, -1.40, 1.10], [0.0, 0.0, 0.17], 45.0),
    }
    if view == "detail":
        keys = np.array(
            [
                [0.0, 0.35, -1.22, 1.11, -0.072, -0.003, 0.155],
                [0.30, 0.31, -1.07, 0.992, -0.065, -0.023, 0.14],
                [1.48, 0.245, -0.217, 0.606, -0.095, -0.103, 0.069],
                [2.20, 0.252, -0.214, 0.657, -0.092, -0.071, 0.125],
                [3.12, 0.233, -0.143, 0.578, -0.049, 0.080, 0.163],
                [3.96, 0.230, -0.112, 0.520, -0.015, 0.093, 0.142],
                [5.24, 0.245, -0.070, 0.468, -0.053, 0.089, 0.136],
                [6.37, 0.264, -0.018, 0.440, -0.052, 0.081, 0.122],
                [8.19, 0.274, 0.010, 0.464, -0.065, 0.074, 0.131],
                [9.98, 0.305, -0.046, 0.545, -0.071, 0.078, 0.148],
                [10.87, 0.255, -0.165, 0.636, -0.091, -0.081, 0.105],
                [11.51, 0.241, -0.205, 0.614, -0.095, -0.104, 0.060],
                [12.8, 0.298, -0.265, 0.728, -0.095, -0.095, 0.080],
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
    camera(stage, view, aspect, idx, data["q"])
    folder = file.with_name(file.stem + "_textures")
    folder.mkdir(exist_ok=True)
    bar = WashCounter(SimpleNamespace(s=stage, folder=folder))
    station(bar)
    m, (model, art), _ = build(1.0 / params["hz"])
    for path in {p for _, p, _, _ in art}:
        with path.open("rb") as mesh:
            if mesh.read(64).startswith(b"version https://git-lfs.github.com/"):
                raise ValueError(f"Fetch the Git LFS asset before rendering {path}")
    links = {}
    hand_art(stage, m, links, bar, art)
    for i in range(2):
        arm_art(stage, m, links, bar, model, BASE, i)
    names = ["dish", "round0", "round1"]
    roots = ["/World/" + n for n in names]
    for name, root in zip(names, roots, strict=True):
        links[m.body(name).id] = UsdGeom.Xform.Define(stage, root).AddTransformOp()
    dish(bar, roots[0])
    liquid_material(bar)
    for j, root in enumerate(roots[1:]):
        vegetable(bar, folder, root, j)
        if data["dose"][:, j].max() > 0.0:
            glisten(bar, root, data["dose"][:, j], idx)
    if data["depth"].max() > 0.0:
        surface_mesh(bar, roots[0], data, idx)
    stream(bar, data, idx, params)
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
    if data["depth"].shape != (len(q), COLS * ROWS):
        raise ValueError(
            "Different dish geometry. Use the LitchiSim revision that recorded this episode."
        )
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    idx = list(range(len(q))) if frames is None else list(frames)
    source = output / (view + ".usdc")
    export(source, data, params, idx, view, width / height)
    lights = output / (view + "_lights.usda")
    rig = Usd.Stage.CreateNew(str(lights))
    for name, power, tilt in [
        ("Window", 1200.0, (-47.0, -26.0, 12.0)),
        ("Fill", 460.0, (22.0, 29.0, -12.0)),
    ]:
        key = rig.DefinePrim("/Lighting/" + name, "DistantLight")
        key.CreateAttribute("inputs:intensity", Sdf.ValueTypeNames.Float).Set(power)
        key.CreateAttribute("inputs:angle", Sdf.ValueTypeNames.Float).Set(16.0)
        key.CreateAttribute("inputs:color", Sdf.ValueTypeNames.Color3f).Set(
            Gf.Vec3f(1.0)
        )
        UsdGeom.Xformable(key).AddRotateXYZOp().Set(Gf.Vec3f(*tilt))
    fill = rig.DefinePrim("/Lighting/Dome", "DomeLight")
    fill.CreateAttribute("inputs:intensity", Sdf.ValueTypeNames.Float).Set(180.0)
    # A narrow overhead diffuser makes changes of the water normal visible.
    for name, pos, light_width, light_height in (
        ("Strip", (-0.46, 0.08, 0.94), 0.055, 0.72),
        ("Ceiling", (0.21, 0.29, 0.94), 0.49, 0.036),
    ):
        source_light = rig.DefinePrim("/Lighting/" + name, "RectLight")
        for attribute, value in (
            ("intensity", 650.0),
            ("width", light_width),
            ("height", light_height),
        ):
            source_light.CreateAttribute(
                "inputs:" + attribute, Sdf.ValueTypeNames.Float
            ).Set(value)
        UsdGeom.Xformable(source_light).AddTranslateOp().Set(Gf.Vec3d(*pos))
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
