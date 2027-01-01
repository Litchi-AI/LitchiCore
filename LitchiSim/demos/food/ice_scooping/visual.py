"""OVRTX playback from recorded free-body and joint poses."""

import json
from pathlib import Path
from types import SimpleNamespace

import mujoco as mj
import numpy as np
import trimesh as tm
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt

from demos.food.dough_shaping.visual import arm_art, hand_art, matrix
from demos.food.dough_shaping.visual import textures as textures
from demos.food.lime_slicing.bar import BLACK, STEEL, Counter, rounded
from demos.food.lime_slicing.citrus import material as material
from litchisim.engine.robot.sharpa_wave import pitch
from litchisim.render.ovrtx.ego_camera import ego_camera
from litchisim.render.ovrtx.film import area_light, film_camera
from litchisim.render.ovrtx.stage import render_usd
from litchisim.render.ovrtx.usd import set_mdl_surface

from .finishes import label, shells, tools, walnut
from .melt import BIN, CELLS, CUP, GRIP, PAN
from .model import BASE, COUNT, FPS, SCOOP_GRIP, build

VIOLET = (0.225, 0.045, 0.465)
HANDLE = (0.015, 0.106, 0.097)
SUN = (0.96, 0.565, 0.018)
CLEAR = (0.819, 0.933, 0.965)
GRAY = (0.386, 0.445, 0.466)
PEARL = (0.664, 0.715, 0.705)
PINE = (0.023, 0.105, 0.089)


def bevel(p, size, radius, n=4):
    """Round a cuboid with six continuous face grids and outward normals."""
    h = np.array(size) * 0.5
    axis = [
        np.r_[np.linspace(-d, -d + radius, n), np.linspace(d - radius, d, n)] for d in h
    ]
    ids = {}
    v = []
    f = []
    for a in range(3):
        b, c = (a + 1) % 3, (a + 2) % 3
        for side in [-1, 1]:
            grid = {}
            for i, x in enumerate(axis[b]):
                for j, y in enumerate(axis[c]):
                    pt = np.zeros(3)
                    pt[a] = side * h[a]
                    pt[b] = x
                    pt[c] = y
                    key = tuple(pt)
                    if key not in ids:
                        ids[key] = len(v)
                        center = np.clip(pt, -h + radius, h - radius)
                        d = pt - center
                        v.append(center + d * (radius / np.linalg.norm(d)) + p)
                    grid[i, j] = ids[key]
                    if i and j:
                        a0, b0, c0, d0 = (
                            grid[i - 1, j - 1],
                            grid[i, j - 1],
                            grid[i, j],
                            grid[i - 1, j],
                        )
                        f.extend([[a0, b0, c0][::side], [a0, c0, d0][::side]])
    return np.asarray(v), np.asarray(f)


def block(bar, root, p, size, radius, col, kind="porcelain"):
    return bar.mesh(*bevel(p, size, radius), col, kind, root, True)


def _syrups(bar, root):
    # Service mat on the rear ledge. Pump collars sit on the bottle necks.
    block(bar, root, [-0.397, 0.523, -0.015], [0.34, 0.172, 0.006], 0.002, BLACK, "rubber")
    for i, (x, y, h, body, ink) in enumerate([
        (-0.501, 0.501, 0.243, (0.092, 0.024, 0.007), (136, 39, 17)),
        (-0.395, 0.536, 0.274, (0.199, 0.069, 0.012), (194, 95, 13)),
        (-0.298, 0.494, 0.23, (0.042, 0.065, 0.018), (53, 89, 42)),
    ]):
        bar.lathe(
            [x, y, -0.012],
            [
                (0, 0), (0.035, 0), (0.039, 0.004), (0.04, 0.01),
                (0.04, h - 0.075), (0.038, h - 0.064), (0.031, h - 0.056),
                (0.018, h - 0.047), (0.015, h - 0.04), (0.015, h), (0, h),
            ],
            body, "porcelain",
        )
        wrap = bar.lathe(
            [x, y, 0.04],
            [(0.0403, 0.0), (0.0403, 0.074)], PEARL, "vinyl",
        )
        label(bar, wrap, x, y, ink, i)
        bar.cylinder([x, y, h - 0.001], 0.017, 0.022, BLACK, "satin")
        bar.cylinder([x, y, h + 0.022], 0.005, 0.024, STEEL)
        block(bar, root, [x + 0.014, y, h + 0.04], [0.053, 0.014, 0.012], 0.004, BLACK)
        bar.cylinder([x + 0.034, y, h + 0.03], 0.004, 0.008, BLACK, "satin")


def _station(bar):
    # Open steel tins and a double measure, all on the same ledge.
    for x, y, h in [(0.343, 0.56, 0.146), (0.46, 0.575, 0.183)]:
        bar.lathe(
            [x, y, -0.018],
            [(0, 0), (0.029, 0), (0.032, 0.002), (0.032, 0.01),
             (0.031, 0.012), (0.045, h - 0.003), (0.0455, h - 0.001),
             (0.044, h), (0.043, h - 0.002), (0.03, 0.013), (0, 0.013)],
            STEEL, "polish",
        )
    bar.lathe(
        [0.401, 0.47, -0.018],
        [(0, 0.033), (0.022, 0), (0.0235, 0), (0.008, 0.039),
         (0.011, 0.04), (0.011, 0.043), (0.009, 0.044), (0.025, 0.103),
         (0.0235, 0.103), (0.007, 0.047), (0, 0.047)],
        (0.52, 0.262, 0.125), "polish",
    )
    # Side glazing provides bright, broken reflections on vertical glass and steel.
    pane = (0.806, 0.888, 0.971)
    bar.box([-1.28, -0.22, 0.30], [0.04, 1.99, 2.33], BLACK, "vinyl")
    for i in range(4):
        bar.box([-1.256, -0.97 + i * 0.494, 0.761], [0.008, 0.412, 1.39], pane, "satin")
    bar.box([1.24, -0.22, 0.30], [0.04, 1.99, 2.33], PINE, "vinyl")
    for i in range(2):
        bar.box([1.216, -0.59 + i * 0.153, 0.695], [0.008, 0.115, 1.29], pane, "satin")
    path = bar.coat(pane, "satin").GetPath().AppendChild("surface")
    window = UsdShade.Shader.Get(bar.s, path)
    window.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(
        Gf.Vec3f(2.1, 2.36, 2.62)
    )


def room(bar, folder):
    root = "/World/Bar"
    bar.box([0, 0, -0.4655], [1.88, 1.56, 0.799], PINE, "vinyl")
    bar.box([0, 0, -0.042], [1.88, 1.56, 0.048], (0.218, 0.247, 0.24), "steel")
    bar.box([0, 0, -0.88], [6, 6, 0.03], (0.201, 0.203, 0.19), "satin")
    bar.box([0, 0.818, 0.385], [4, 0.06, 2.50], (0.161, 0.184, 0.164), "vinyl")
    rng = np.random.default_rng(333)
    for j in range(12):
        for k in range(-9, 10):
            glaze = np.array([0.062, 0.143, 0.135]) * rng.uniform(0.79, 1.16)
            block(
                bar, root, [0.158 * (k + 0.5 * (j % 2)), 0.782, 0.041 + j * 0.079],
                [0.155, 0.012, 0.076], 0.002, glaze, "porcelain",
            )
    bar.box([0, 0.774, -0.008], [1.88, 0.012, 0.02], STEEL)
    bar.box([0, 0.708, 0.425], [1.76, 0.136, 0.032], (0.165, 0.071, 0.027), "satin")
    for x in (-0.692, 0.013, 0.692):
        bar.box([x, 0.766, 0.339], [0.031, 0.02, 0.14], BLACK, "steel")
        bar.box([x, 0.700, 0.402], [0.031, 0.112, 0.014], BLACK, "steel")
    for x in (-0.44, -0.332, -0.225, 0.29, 0.393, 0.513):
        bar.lathe(
            [x, 0.708, 0.441],
            [(0, 0), (0.028, 0), (0.035, 0.006), (0.045, 0.082),
             (0.044, 0.084), (0.041, 0.083), (0.031, 0.009), (0, 0.007)],
            PEARL, "porcelain",
        )
    _syrups(bar, root)
    _station(bar)
    v, f = bevel([0.0, 0.0, -0.009], [0.95, 0.68, 0.018], 0.006)
    tile = bar.mesh(v, f, (0.640, 0.41, 0.173), "satin", root, True)
    walnut(bar, tile, v)


def props(bar, roots):
    tray, cup, scoop = roots
    block(bar, scoop, SCOOP_GRIP, [0.134, 0.028, 0.024], 0.006, HANDLE, "rubber")
    # A single open shell with a rolled outside edge.
    loops = [
        (0.15, 0.099, 0.011, 0),
        (0.156, 0.105, 0.014, 0.004),
        (0.156, 0.105, 0.014, 0.049),
        (0.159, 0.108, 0.016, 0.050),
        (0.159, 0.108, 0.016, 0.053),
        (0.158, 0.107, 0.015, 0.054),
        (0.152, 0.101, 0.011, 0.054),
        (0.151, 0.10, 0.010, 0.053),
        (0.151, 0.10, 0.010, 0.010),
        (0.147, 0.096, 0.009, 0.006),
    ]
    rings = [rounded(w, h, r) for w, h, r, z in loops]
    n = len(rings[0])
    v = np.vstack([np.c_[r, np.full(n, row[-1])] for r, row in zip(rings, loops)])
    f = []
    for k in range(len(loops) - 1):
        for i in range(n):
            j = k * n + i
            l = k * n + (i + 1) % n
            f += [[j, l, l + n], [j, l + n, j + n]]
    begin = len(v) - n
    for i in range(1, n - 1):
        f += [[0, i + 1, i], [begin, begin + i, begin + i + 1]]
    bin_mesh = bar.mesh(v, np.array(f), GRAY, "satin", tray)
    tumbler = bar.lathe(
        [0, 0, 0],
        [
            (0, 0),
            (0.03978, 0),
            (0.04368, 0.0006),
            (0.04524, 0.005),
            (0.04563, 0.10),
            (0.04602, 0.105),
            (0.04563, 0.1075),
            (0.04446, 0.108),
            (0.0429, 0.108),
            (0.04212, 0.106),
            (0.04212, 0.018),
            (0.04056, 0.013),
            (0.03666, 0.012),
            (0, 0.012),
        ],
        CLEAR,
        "porcelain",
        cup,
    )
    tumbler.CreateDoubleSidedAttr(False)
    glass = bar.coat(CLEAR, "porcelain")
    set_mdl_surface(
        glass, str(glass.GetPath()) + "/soda_lime", "OmniGlass.mdl", "OmniGlass",
        {
            "glass_color": [0.946, 0.995, 0.986],
            "reflection_color": [1.0, 1.0, 1.0],
            "thin_walled": False,
            "glass_ior": 1.51,
            "depth": 0.05,
            "frosting_roughness": 0.023,
        },
    )
    blades = [
        block(bar, scoop, [0.0755, 0, 0.00125], [0.115, 0.084, 0.0025], 0.0011, STEEL, "steel"),
        block(bar, scoop, [0.1315, 0, 0.023], [0.003, 0.084, 0.042], 0.0013, STEEL, "steel"),
    ]
    for side in (-1, 1):
        profile = np.array(
            [
                [0.015, 0.002],
                [0.038, 0.020],
                [0.048, 0.024],
                [0.06, 0.026],
                [0.132, 0.026],
                [0.132, 0.002],
            ]
        )
        v = np.vstack(
            [
                np.c_[profile[:, 0], np.full(len(profile), side * y), profile[:, 1]]
                for y in (0.039, 0.042)
            ]
        )
        shell = tm.convex.convex_hull(v)
        blades.append(bar.mesh(shell.vertices, shell.faces, STEEL, "steel", scoop))
    blades.append(block(bar, scoop, [0.134, 0, 0.055], [0.011, 0.024, 0.064], 0.004, STEEL, "steel"))
    v, f = bevel([0, 0, 0], [0.018, 0.084, 0.00092], 0.00031)
    blades.append(bar.mesh(
        v @ pitch(-5.2).T + [0.009, 0, 0.00127], f, STEEL, "steel", scoop, True
    ))
    tools(bar, bin_mesh, blades)
    for i in range(3):
        block(
            bar,
            scoop,
            [0.239 + i * 0.008, 0, 0.0901],
            [0.0028, 0.014, 0.001],
            0.00045,
            (0.007, 0.029, 0.026),
            "rubber",
        )


def crystal(bar, root, i):
    rng = np.random.default_rng(500 + i)
    verts, faces = bevel([0, 0, 0], [0.020] * 3, 0.0033, n=5)
    verts += rng.uniform(-0.00011, 0.00011, verts.shape)
    shape = bar.mesh(verts, faces, (0.705, 0.868, 0.927), "porcelain", root, True)
    mat = bar.coat((0.705, 0.868, 0.927), "porcelain")
    if i == 0:
        set_mdl_surface(
            mat,
            str(mat.GetPath()) + "/ice",
            "OmniGlass.mdl",
            "OmniGlass",
            {
                "glass_color": [0.975, 0.994, 1.0],
                "reflection_color": [0.97, 0.998, 1.0],
                "thin_walled": False,
                "depth": 0.0,
                "glass_ior": 1.31,
                "frosting_roughness": 0.155,
            },
        )
    shape.CreateDoubleSidedAttr(False)
    # The last water to freeze traps fine air pockets that point outward.
    # They cloud the middle and leave clear refracting edges.
    ball = tm.creation.icosphere(subdivisions=1)
    n = 560
    centres = np.clip(rng.normal(0.0, 0.0025, (n, 3)), -0.0064, 0.0064)
    out = centres / np.linalg.norm(centres, axis=1, keepdims=True)
    radius = np.clip(rng.lognormal(np.log(0.00014), 0.45, n), 0.00006, 0.00042)
    pockets = ball.vertices * radius[:, None, None]
    along = np.einsum("nvk,nk->nv", pockets, out) * rng.uniform(0.0, 2.1, (n, 1))
    pockets = pockets + along[..., None] * out[:, None] + centres[:, None]
    faces = ball.faces + len(ball.vertices) * np.arange(n)[:, None, None]
    frost = (0.853, 0.905, 0.928)
    bar.mesh(
        pockets.reshape(-1, 3), faces.reshape(-1, 3), frost, "porcelain", root, True
    )
    if i == 0:
        # Subsurface scattering in the tiny opaque pockets is approximated
        # by a uniform skylight contribution on their internal facets.
        path = bar.coat(frost, "porcelain").GetPath().AppendChild("surface")
        sh = UsdShade.Shader.Get(bar.s, path)
        sh.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(
            Gf.Vec3f(0.152, 0.172, 0.181)
        )


def droplets(bar, roots, water):
    """Static contact lines with bead size driven by measured liquid volume.

    A few optical caps stand in for subgrid wetting. The film state is
    independent of this choice of contact angle, texture and tessellation.
    """
    color = (0.803, 0.937, 0.974)
    mat = bar.coat(color, "polish")
    set_mdl_surface(
        mat,
        str(mat.GetPath()) + "/water",
        "OmniGlass.mdl",
        "OmniGlass",
        {
            "glass_color": [0.954, 0.994, 1.0],
            "reflection_color": [1.0, 1.0, 1.0],
            "glass_ior": 1.333,
            "thin_walled": False,
            "depth": 0.0,
            "frosting_roughness": 0.033,
        },
    )
    sphere = tm.creation.icosphere(subdivisions=2)
    rng = np.random.default_rng(12)

    def add(k, root, centres, axes, flatten, share):
        if water[:, k].max() < 2.0e-9:
            return
        weights = rng.uniform(0.35, 1.4, len(centres)) ** 2
        weights = weights / weights.sum()
        shapes = []
        for axis, w in zip(axes, weights):
            bead = sphere.copy()
            bead.vertices *= np.cbrt(3 * w / (2 * np.pi * flatten))
            bead.vertices[:, axis] *= flatten
            shapes.append(bead)
        template = tm.util.concatenate(shapes)
        origin = np.repeat(centres, len(sphere.vertices), axis=0)
        size = np.maximum(np.cbrt(np.maximum(water[:, k], 0) * share / 1000), 1.0e-7)
        points = template.vertices
        mesh = bar.mesh(
            origin + points * size.max(), template.faces, color, "polish", root, True
        )
        mesh.CreateDoubleSidedAttr(False)
        op = mesh.GetPointsAttr()
        for j, s in enumerate(size):
            op.Set(Vt.Vec3fArray.FromNumpy(np.asarray(origin + points * s, "f")), j)

    # Show the upper face and four sides of each cube. Beads remain
    # attached to the same material points as the ice shrinks.
    for i, root in enumerate(roots[3:]):
        centres = []
        axes = []
        for a, side in ((2, 1), (0, 1), (0, -1), (1, 1), (1, -1)):
            for x, y in ((-4.0, -3.0), (3.0, -4.0), (-2.0, 3.0), (4.0, 3.0)):
                xy = (np.array([x, y]) + rng.uniform(-1.25, 1.25, 2)) * 0.001
                centres.append(np.insert(xy, a, 0.00998 * side))
                axes.append(a)
        add(i, root, centres, axes, 0.33, 0.56)
    for root, start, end, n, dx, dy, x0, y0, z in (
        (roots[0], BIN, CUP, 15, 0.020, 0.020, -0.15, -0.10, 0.006),
        (roots[1], CUP, PAN, 5, 0.016848, 0.016848, -0.04212, -0.04212, 0.012),
        (roots[2], PAN, CELLS, 7, 0.019, 0.026, 0.0, -0.039, 0.0025),
    ):
        for k in range(start, end):
            x = x0 + ((k - start) % n + 0.5) * dx
            y = y0 + ((k - start) // n + 0.5) * dy
            if start == CUP and np.hypot(x, y) > 0.036:
                continue
            floor = 0.0017 if start == PAN and x < 0.018 else z
            centres = np.array(
                [
                    [x, y, floor],
                    [x + 0.005, y - 0.004, floor],
                    [x - 0.005, y + 0.004, floor],
                ]
            )
            centres[:, :2] += rng.uniform(-0.001, 0.001, (3, 2))
            add(k, root, centres, [2] * 3, 0.095, 0.85)
    if water[:, GRIP + 2].max() > 0:
        centres = (
            SCOOP_GRIP
            + np.c_[
                np.repeat(np.linspace(-0.056, 0.043, 10), 2),
                np.tile([-0.004, 0.004], 10),
                np.full(20, 0.012),
            ]
        )
        centres[:, :2] += rng.uniform(-0.002, 0.002, (20, 2))
        add(GRIP + 2, roots[2], centres, [2] * 20, 0.27, 0.34)


# First recorded frame of each shot, eye, action centre, lens (mm) and aperture.
_SHOTS = [
    (0, (0.167, -0.922, 0.562), (0.026, 0.043, 0.116), 43, 3.4),
    (75, (-0.067, -0.378, 0.512), (0.024, 0.033, 0.104), 41.5, 7.1),
    (156, (0.12, -0.77, 0.49), (-0.071, 0.013, 0.134), 41, 7.1),
    (279, (0.17, -0.487, 0.625), (0.002, -0.022, 0.252), 38.5, 7.1),
    (349, (0.05, -0.93, 0.66), (0.02, 0.04, 0.147), 44, 6.3),
    (412, (-0.115, -0.354, 0.261), (-0.244, -0.047, 0.057), 46, 9.5),
]


def _detail(stage, ratio, indices):
    eyes, centres, lenses, stops = [], [], [], []
    for k in indices:
        start, eye, centre, lens, stop = next(row for row in reversed(_SHOTS) if k >= row[0])
        eyes.append(np.asarray(eye) + [0.0, (k - start) * 0.00028, 0.0])
        centres.append(centre)
        lenses.append(lens)
        stops.append(stop)
    cam = film_camera(stage, "/World/ReleaseCamera", eyes, centres, centres, lenses, stops)
    cam.CreateVerticalApertureAttr(36 / ratio)


def camera(s, view, ratio, indices):
    if view == "ego":
        return ego_camera(s, __file__, ratio, indices)
    if view == "detail":
        return _detail(s, ratio, indices)
    cam = UsdGeom.Camera.Define(s, "/World/ReleaseCamera")
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.001, 50.0))
    cam.CreateHorizontalApertureAttr(24.0 * ratio)
    cam.CreateVerticalApertureAttr(24.0)
    op = cam.AddTransformOp()
    setup = {
        "top": ([0.0, 0.07, 1.106], [0.0, -0.027, 0.038], 33.0),
        "macro": ([-0.046, -0.042, 0.093], [-0.078, 0.037, 0.016], 24.0),
        "wide": ([0.04, -1.53, 1.22], [0.0, 0.0, 0.251], 41.0),
        "rim": ([-0.154, -0.145, 0.546], [-0.071, 0.013, 0.213], 20.0),
    }
    if view == "grip":
        cam.CreateFocalLengthAttr(46.0)
        return op
    eye, focus, fov = setup[view]
    cam.CreateFocalLengthAttr(12.0 / np.tan(np.deg2rad(fov * 0.5)))
    up = Gf.Vec3d(0.0, 1.0, 0.0) if view == "top" else Gf.Vec3d(0.0, 0.0, 1.0)
    op.Set(
        Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*focus), up).GetInverse(), 0
    )


def export(file, q, params, idx, view, aspect, thermal=None, water=None):
    s = Usd.Stage.CreateNew(str(file))
    UsdGeom.SetStageUpAxis(s, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(s, 1.0)
    s.SetFramesPerSecond(FPS)
    s.SetTimeCodesPerSecond(FPS)
    s.SetStartTimeCode(0)
    s.SetEndTimeCode(len(idx) - 1)
    s.SetInterpolationType(Usd.InterpolationTypeHeld)
    UsdGeom.Xform.Define(s, "/World")
    follow = camera(
        s, view, aspect, np.maximum(0, np.asarray(idx) - params.get("rest_s", 0) * FPS)
    )
    folder = file.with_name(file.stem + "_textures")
    folder.mkdir(exist_ok=True)
    bar = Counter(SimpleNamespace(s=s, folder=folder))
    room(bar, folder)
    m, (model, art), _ = build(1.0 / params["hz"], params["friction"])
    links = {}
    hand_art(s, m, links, bar, art)
    for i in range(2):
        arm_art(s, m, links, bar, model, BASE, i)
    shells(bar, links)
    names = ["tray", "cup", "scoop"] + ["ice" + str(i) for i in range(COUNT)]
    roots = ["/World/" + name for name in names]
    for name, root in zip(names, roots):
        links[m.body(name).id] = UsdGeom.Xform.Define(s, root).AddTransformOp()
    props(bar, roots[:3])
    for i, root in enumerate(roots[3:]):
        crystal(bar, root, i)
    if water is not None:
        droplets(bar, roots, water[idx])
    ice = {m.body(name).id: i for i, name in enumerate(names[3:])}
    d = mj.MjData(m)
    for i, k in enumerate(idx):
        d.qpos[:] = q[k]
        mj.mj_kinematics(m, d)
        if follow is not None:
            # Track the nominal handle centre from the right flange.
            # Slip remains visible in this fixed wrist frame.
            wrist = m.body("a1_panda_link8").id
            r = d.xmat[wrist].reshape(3, 3)
            focus = d.xpos[wrist] + r @ [-0.004, 0.021, 0.136]
            eye = focus + r @ [-0.065, -0.175, 0.101]
            up = r @ [0.0, -0.733, -0.680]
            follow.Set(
                Gf.Matrix4d()
                .SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*focus), Gf.Vec3d(*up))
                .GetInverse(),
                i,
            )
        for j, op in links.items():
            scale = thermal[k, ice[j], 2] if thermal is not None and j in ice else 1.0
            op.Set(matrix(scale * d.xmat[j].reshape(3, 3), d.xpos[j]), i)
    s.GetRootLayer().Save()


def _prepare(record, output, view, frames, aspect):
    """Cache one pose layer and its matching light layer for a replay."""
    folder = Path(record)
    params = json.loads((folder / "episode.json").read_text())["parameters"]
    with np.load(folder / "states.npz") as states:
        q, thermal, water = states["q"], states.get("thermal"), states.get("water")
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    idx = list(range(len(q))) if frames is None else list(frames)
    source = output / (view + ".usdc")
    export(source, q, params, idx, view, aspect, thermal, water)
    lights = output / (view + "_lights.usda")
    rig = Usd.Stage.CreateNew(str(lights))
    target = (0.0, 0.0, 0.08)
    area_light(rig, "/Lighting/Window", (0.57, 0.76), (-0.83, 0.35, 0.73),
               target, 6800, (1.0, 0.915, 0.795))
    area_light(rig, "/Lighting/Counter", (1.06, 0.16), (0.33, 0.465, 0.65),
               target, 5790, (0.87, 0.955, 1.0))
    area_light(rig, "/Lighting/Return", (0.67, 0.85), (0.53, -0.64, 0.72),
               target, 900, (1.0, 0.93, 0.84))
    area_light(rig, "/Lighting/Side", (0.15, 0.85), (-0.66, -0.32, 0.31),
               target, 1840, (0.93, 0.98, 1.0))
    area_light(rig, "/Lighting/Edge", (0.075, 0.75), (0.59, 0.12, 0.303),
               target, 3180, (1.0, 0.89, 0.74))
    fill = rig.DefinePrim("/Lighting/Dome", "DomeLight")
    fill.CreateAttribute("inputs:intensity", Sdf.ValueTypeNames.Float).Set(152.0)
    rig.GetRootLayer().Save()
    return source, lights, len(idx)


def _render(source, lights, output, start, end, resolution, spp, python, device, write_png=False):
    return render_usd(
        source,
        output,
        start=start,
        end=end,
        fps=FPS,
        resolution=resolution,
        samples=spp,
        denoise=True,
        max_bounces=12,
        path_tracing_caches=False,
        texture_streaming=False,
        environment=lights,
        studio_lights=False,
        python=Path(python) if python else None,
        device=device,
        write_png=write_png,
    )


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
    source, lights, count = _prepare(record, output, view, frames, width / height)
    return _render(
        source, lights, source.parent / view, 0, count - 1, (width, height),
        spp, python, device,
    )
