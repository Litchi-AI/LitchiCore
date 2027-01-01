"""Replay measured rigid poses and electrical transitions in a benchtop test cell."""

import json
from pathlib import Path
from types import SimpleNamespace

import mujoco as mj
import numpy as np
import trimesh as tm
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade
from scipy.spatial.transform import Rotation

from litchisim.engine.backend import host_mjcf as mjcf
from demos.food.lime_slicing.bar import BLACK, LIGHT, STEEL, Counter
from litchisim.render.ovrtx.ego_camera import ego_camera
from litchisim.render.ovrtx.equidistant import EquidistantLens
from litchisim.render.ovrtx.film import area_light, film_camera
from litchisim.render.ovrtx.stage import render_usd

from .bench import Bench, scenery
from .model import (
    BASE,
    BEAD,
    BEAD_Y,
    CAM_DEPTH,
    FOLLOWER_Y,
    FPS,
    LEAD,
    LENGTH,
    LIP,
    PLANE,
    RADIUS,
    SHOULDER,
    SOCKET,
    SPAN,
    build,
)

HEAD_CAMERA = EquidistantLens(focal=284, overscan=200)
SEA = (0.017, 0.123, 0.153)
PAD = (0.026, 0.050, 0.061)
BRASS = (0.81, 0.443, 0.141)
AMBER = (0.89, 0.218, 0.021)
MILK = (0.75, 0.786, 0.79)
WARM = (1.0, 0.61, 0.137)


def matrix(r, p):
    a = np.eye(4)
    a[:3, :3], a[:3, 3] = r, p
    return Gf.Matrix4d(a.T.tolist())


def wave_art(s, m, links, bar, gloves, *, ego=False):
    for body, path, p, q in gloves:
        parent = "/World/" + body
        j = m.body(body).id
        if j not in links:
            links[j] = UsdGeom.Xform.Define(s, parent).AddTransformOp()
        shape = tm.load_mesh(path)
        mat = Rotation.from_quat(q[[1, 2, 3, 0]]).as_matrix()
        pad = "elastomer" in path.stem
        joint = (
            body.endswith(("_VL", "_MP"))
            or "wrist" in path.stem
            or "flange" in path.stem
        )
        color = PAD if pad else (SEA if joint else MILK)
        if ego:
            color = (0.78, 0.155, 0.015) if pad else (BLACK if joint else PAD)
        bar.mesh(
            shape.vertices @ mat.T + p,
            shape.faces,
            color,
            "rubber" if pad else "satin",
            parent,
            True,
        )


def robots(s, m, bar, art, *, bases=BASE, ego=False):
    links = {}
    model, gloves = art
    wave_art(s, m, links, bar, gloves, ego=ego)
    for i in range(2):
        for j in range(9):
            link = f"panda_link{j}"
            name = f"a{i}_" + link
            parent = "/World/" + name
            links[m.body(name).id] = UsdGeom.Xform.Define(s, parent).AddTransformOp()
            for _, body, v, f, c in model:
                if body != link:
                    continue
                masks = np.digitize(c[f].mean((1, 2)), [0.35, 0.64, 0.86])
                for k, color in enumerate((BLACK, (0.085, 0.094, 0.112), STEEL, LIGHT)):
                    sel = f[masks == k]
                    if not len(sel):
                        continue
                    ids, idx = np.unique(sel.ravel(), return_inverse=True)
                    bar.mesh(
                        v[ids],
                        idx.reshape(-1, 3),
                        color,
                        "steel" if k == 2 else "satin",
                        parent,
                        smooth=True,
                    )

        x, y, _ = bases[i]
        bar.cylinder([x, y, 0.006], 0.107, 0.013, PAD, "rubber")
        bar.cylinder([x, y, 0.013], 0.105, 0.003, STEEL)
    return links


def electronics_bench(bar):
    """Window, test leads and inspection tablet outside the insertion path."""
    from scipy.interpolate import CubicSpline

    from litchisim.render.ovrtx.workshop import tube

    # The shallow aluminium sill, roller blind and two exterior bays have
    # different depths. This keeps the window grid moving against the sockets.
    rail = (0.216, 0.24, 0.256)
    trim = (0.52, 0.556, 0.573)
    bar.box([0, 0.387, 0.016], [2.22, 0.15, 0.032], rail, "steel")
    bar.box([0, 0.381, 0.034], [2.22, 0.098, 0.004], trim, "satin")
    bar.box([0, 0.411, 0.044], [2.22, 0.016, 0.016], STEEL, "steel")
    bar.box([0, 0.37, 0.016], [2.22, 0.12, 0.006], PAD, "rubber")
    bar.box([0, 0.412, 0.557], [2.3, 0.052, 0.62], (0.54, 0.531, 0.484), "satin")
    bar.box([0, 0.385, 0.247], [2.26, 0.022, 0.027], LIGHT, "porcelain")
    bar.box([0, 0.402, 0.235], [2.26, 0.017, 0.006], STEEL, "steel")
    for x in (-0.87, -0.109, 0.75):
        bar.box([x, 0.431, 0.165], [0.017, 0.019, 0.258], LIGHT, "satin")
        bar.box([x + 0.011, 0.435, 0.165], [0.004, 0.009, 0.258], rail, "steel")
    for x, color, power in [
        (-0.665, (0.064, 0.087, 0.124), 0.58),
        (0.53, (0.77, 0.9, 0.96), 4.5),
    ]:
        bar.box([x, 0.541, 0.186], [1.22, 0.008, 0.56], color, "satin")
        sh = UsdShade.Shader.Get(
            bar.s, str(bar.coat(color, "satin").GetPath()) + "/surface"
        )
        sh.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(
            Gf.Vec3f(*color) * power
        )
    for x in np.arange(-1.04, 0.88, 0.137):
        bar.box([x, 0.456, 0.17], [0.0035, 0.004, 0.28], trim, "steel")
    for z in (0.051, 0.177, 0.268):
        bar.box([0, 0.458, z], [2.26, 0.006, 0.003], trim, "steel")
    for i in range(12):
        bar.box(
            [-0.49, 0.511, 0.061 + i * 0.018],
            [0.786, 0.007, 0.0032],
            (0.095, 0.125, 0.154),
            "steel",
        )
    for i in range(6):
        bar.box([0.12 + i * 0.24, 0.523, 0.132], [0.027, 0.009, 0.24], MILK, "satin")
    bar.box([-1.045, 0.038, 0.229], [0.04, 1.52, 1.44], MILK, "satin")
    # A second bank of unused receptacles abuts the live, modelled fixture.
    bar.box([-0.3275, 0.104, 0.0335], [0.205, 0.084, 0.067], LIGHT, "satin")
    bar.box([-0.3275, 0.104, 0.012], [0.205, 0.0844, 0.005], PAD, "rubber")
    for x in (-0.261, -0.317):
        for dx in (-0.008, 0.008):
            bar.box([x + dx, 0.1, 0.0671], [0.004, 0.012, 0.0003], BLACK, "rubber")
        bar.cylinder([x, 0.119, 0.0671], 0.003, 0.0003, BLACK, "rubber")
    bar.box([-0.38, 0.104, 0.102], [0.058, 0.051, 0.07], MILK, "porcelain")
    bar.cylinder([-0.38, 0.104, 0.145], 0.006, 0.016, PAD, "rubber")
    bar.box([-0.485, -0.11, 0.007], [0.179, 0.131, 0.014], BLACK, "rubber")
    bar.box(
        [-0.485, -0.11, 0.0142], [0.16, 0.115, 0.001], (0.29, 0.272, 0.445), "polish"
    )
    for x in (-0.526, -0.479, -0.432):
        bar.box([x, -0.083, 0.015], [0.024, 0.022, 0.0006], PAD, "satin")
        for i in range(4):
            bar.box(
                [x, -0.118 - 0.011 * i, 0.015], [0.033, 0.002, 0.0006], MILK, "satin"
            )

    def cable(points):
        t = np.arange(len(points))
        v = CubicSpline(t, points)(np.linspace(0.0, t[-1], 96))
        v[:, 2] = np.maximum(v[:, 2], 0.003)
        bar.mesh(*tube(v, 0.003), BLACK, "rubber", smooth=True)

    cable(
        [
            [-0.38, 0.104, 0.15],
            [-0.386, 0.14, 0.185],
            [-0.403, 0.127, 0.154],
            [-0.425, 0.052, 0.050],
            [-0.42, 0.015, 0.003],
            [-0.30, 0.033, 0.003],
            [-0.244, -0.021, 0.003],
            [-0.25, -0.178, 0.003],
            [-0.36, -0.211, 0.003],
            [-0.49, -0.216, 0.003],
            [-0.59, -0.133, 0.008],
            [-0.574, -0.11, 0.008],
        ]
    )
    cable(
        [
            [-0.43, 0.104, 0.025],
            [-0.451, 0.104, 0.011],
            [-0.469, 0.16, 0.004],
            [-0.45, 0.24, 0.003],
            [-0.31, 0.23, 0.003],
            [-0.282, 0.278, 0.003],
            [-0.46, 0.292, 0.003],
            [-0.65, 0.31, 0.003],
        ]
    )
    # Bundled USB leads at the left end of the strip and a red patch lead at right.
    for i in range(3):
        x = -0.427 - 0.014 * i
        cable(
            [
                [x, 0.32, 0.034],
                [x - 0.015, 0.275, 0.114],
                [x + 0.012, 0.20, 0.145 + 0.015 * i],
                [x + 0.016, 0.117, 0.049],
                [x + 0.006, 0.045, 0.012],
                [x + 0.022, 0.011, 0.003],
                [x + 0.085, -0.014, 0.003],
                [x + 0.103, -0.045, 0.003],
                [x + 0.059, -0.064, 0.003],
                [x, -0.126, 0.006],
            ]
        )
    t = np.linspace(-0.2, 4.6 * np.pi, 120)
    coil = np.c_[
        0.486 + 0.046 * np.cos(t), 0.137 + 0.058 * np.sin(t), 0.003 + t * 0.00045
    ]
    bar.mesh(*tube(coil, 0.0022), (0.41, 0.012, 0.027), "rubber", smooth=True)
    for k in (0, -1):
        bar.box(coil[k] + [0, 0, 0.003], [0.011, 0.018, 0.009], PAD, "rubber")
    cable(
        [
            [0.45, 0.029, 0.003],
            [0.397, 0.027, 0.019],
            [0.345, 0.043, 0.025],
            [0.318, 0.007, 0.022],
            [0.322, -0.032, 0.003],
            [0.296, -0.195, 0.003],
            [0.276, -0.318, 0.003],
            [0.289, -0.54, 0.003],
            [0.3, -0.618, 0.003],
        ]
    )
    for j in range(2):
        bar.box(
            [-0.344 + j * 0.053, 0.104, 0.0672], [0.004, 0.013, 0.0003], PAD, "rubber"
        )
    for i in range(2):
        for j in range(4):
            bar.box(
                [-0.449 + 0.024 * i, -0.236 + 0.004 * j, 0.0151],
                [0.019, 0.0011, 0.00027],
                PAD,
                "satin",
            )


def room(bar, m, section, *, ego=False):
    film = isinstance(bar, Bench) and not ego
    desk = (0.565, 0.572, 0.519) if ego else (0.60, 0.636, 0.64)
    bar.box(
        [0.0, 0.0, -0.025], [1.84, 1.24, 0.05],
        (0.08, 0.16, 0.184) if film else desk,
        "mat" if film else ("satin" if ego else "vinyl"),
    )
    if ego:
        electronics_bench(bar)
    elif film:
        scenery(bar)
    else:
        bar.box([0.0, 0.72, 0.21], [3.2, 0.08, 2.45], (0.36, 0.446, 0.521), "satin")
        bar.box([0.0, 0.661, 0.61], [1.68, 0.019, 0.81], (0.93, 0.965, 1.0), "satin")
        for z in [0.19, 0.61, 1.02]:
            bar.box([0, 0.633, z], [1.70, 0.038, 0.028], MILK, "satin")
        for x in [-0.84, -0.405, 0.03, 0.465, 0.84]:
            bar.box([x, 0.635, 0.607], [0.021, 0.041, 0.82], MILK, "satin")
        bar.box([0, 0.618, 0.173], [1.83, 0.14, 0.029], LIGHT, "porcelain")
        # A bench supply against the far edge, outside the work volume.
        bar.box([0.322, 0.526, 0.087], [0.325, 0.17, 0.17], MILK, "satin")
        bar.box([0.322, 0.439, 0.087], [0.315, 0.008, 0.16], PAD, "rubber")
        bar.box([0.273, 0.434, 0.1], [0.176, 0.002, 0.089], SEA, "polish")
        for x in [0.408, 0.449]:
            bar.cylinder([x, 0.428, 0.114], 0.016, 0.024, STEEL, "steel", axis=1)
            bar.cylinder(
                [x, 0.431, 0.046],
                0.010,
                0.018,
                AMBER if x < 0.43 else BLACK,
                "rubber",
                axis=1,
            )
    plastic = "abs" if film else "satin"
    # Geometry of the slots, terminals and support surfaces comes from the MJCF.
    for i in range(m.ngeom):
        n = m.geom(i).name
        if not n.startswith("outlet_"):
            continue
        if n.startswith("outlet_clip"):
            continue
        if section and n == "outlet_wall1":
            # Open just the front wall of the right channel in the inspection view.
            continue
        if n.startswith("outlet_edge"):
            # Leave room for the two spring pockets behind the plastic guide.
            x, y, z = m.geom_pos[i]
            sign = np.sign(y - SOCKET[1])
            for above in (-1, 1):
                low, high = (
                    (0.0, CAM_DEPTH - 0.0023)
                    if above > 0
                    else (CAM_DEPTH + 0.0023, 0.019)
                )
                bar.box(
                    [x, y, PLANE - (low + high) / 2],
                    [0.009, 0.0345, high - low],
                    LIGHT,
                    plastic,
                )
            bar.box(
                SOCKET + [x - SOCKET[0], sign * 0.0285, PLANE - CAM_DEPTH],
                [0.009, 0.027, 0.0046],
                LIGHT,
                plastic,
            )
            bar.box(
                SOCKET + [x - SOCKET[0], sign * 0.01485, PLANE - CAM_DEPTH],
                [0.006, 0.0003, 0.0043],
                SEA,
                "satin",
            )
            continue
        if n.startswith("outlet_terminal"):
            bar.box(
                [0.0, 0.0, 0.0],
                2 * m.geom_size[i],
                BRASS,
                "alloy" if film else "polish",
                "/World/contact" + n[-1],
            )
            continue
        bar.box(m.geom_pos[i], 2 * m.geom_size[i], LIGHT, plastic)
    bar.box(
        SOCKET + [0, 0, 0.012], [0.0924, 0.0844, 0.005], MILK if ego else PAD, "rubber"
    )
    bar.box(SOCKET + [0, 0, 0.045], [0.0924, 0.0844, 0.0014], STEEL, "steel")
    for x in [-0.036, 0.036]:
        for y in [-0.032, 0.032]:
            bar.cylinder(
                SOCKET + [x, y, PLANE + .00006], .0028, .00013,
                (.28, .285, .27) if film else STEEL, "satin" if film else "steel",
            )
            bar.box(
                SOCKET + [x, y, PLANE + 0.00015],
                [0.004, 0.00055, 0.00006],
                PAD,
                "satin",
            )
    bar.box(SOCKET + [-0.078, 0, 0.0335], [0.064, 0.084, 0.067], LIGHT, plastic)
    bar.box(SOCKET + [-0.078, 0, 0.012], [0.064, 0.0844, 0.005], PAD, "rubber")
    bar.box(SOCKET + [-0.078, 0, 0.045], [0.064, 0.0844, 0.0014], STEEL)
    bar.box(SOCKET + [-0.078, 0, 0.0675], [0.027, 0.043, 0.002], PAD, "rubber")
    bar.box(
        SOCKET + [-0.078, 0, 0.070],
        [0.021, 0.036, 0.004],
        (0.55, 0.027, 0.013) if film else (MILK if ego else AMBER),
        "rocker" if film else "porcelain",
    )
    bar.box(SOCKET + [-0.078, 0.009, 0.0721], [0.0018, 0.009, 0.0004], LIGHT, plastic)
    if not ego:
        bar.cylinder(SOCKET + [-0.127, 0, 0.025], 0.008, 0.035, LIGHT, "vinyl", axis=0)
        bar.cylinder(SOCKET + [-0.35, 0, 0.025], 0.004, 0.42, PAD, "rubber", axis=0)


def cylinders(bar, parent):
    """Nose and plunger in the moving slide frame."""
    side = 1.0 if parent.endswith("1") else -1.0
    ball = tm.creation.capsule(height=0.0054, radius=RADIUS, count=[18, 24])
    bar.mesh(np.roll(ball.vertices, 1, axis=1), ball.faces, SEA, "satin", parent, True)
    bar.cylinder([0.0, 0.0, 0.0], 0.00085, 0.00855, STEEL, "polish", parent, axis=0)
    bar.cylinder([0.0, 0.0, 0.0], 0.00059, 0.00861, AMBER, "satin", parent, axis=0)
    bar.box([0, side * 0.00145, 0], [0.0056, 0.00085, 0.00335], SEA, "satin", parent)
    bar.box([0, side * 0.00198, 0], [0.00565, 0.00025, 0.00341], STEEL, "steel", parent)


def coils(s, bar):
    # Only the spring length changes. Each endpoint follows the measured
    # slide position relative to its fixed pocket on the back of the guide.
    ops = []
    t, u = np.meshgrid(
        np.linspace(0.0, 13.0 * np.pi, 196),
        np.linspace(0.0, 2 * np.pi, 10, endpoint=False),
        indexing="ij",
    )
    r = 0.00130 + 0.000215 * np.cos(u)
    i = np.arange(t.size).reshape(t.shape)[:-1]
    j = np.roll(i, -1, axis=1)
    faces = np.vstack(
        [np.stack(f, -1).reshape(-1, 3) for f in [(i, i + 10, j), (j, i + 10, j + 10)]]
    )
    for a, x in enumerate([-SPAN, SPAN]):
        for b, sign in enumerate([-1, 1]):
            name = f"clip{a}{b}"
            cylinders(bar, "/World/" + name)
            path = "/World/spring" + name
            obj = UsdGeom.Xform.Define(s, path)
            anchor = SOCKET + [x, sign * 0.0147, PLANE - CAM_DEPTH]
            obj.AddTranslateOp().Set(Gf.Vec3d(*anchor))
            rest = 0.0147 - FOLLOWER_Y - 0.00210
            v = np.stack(
                [
                    r * np.cos(t),
                    -sign * (t * rest / (13 * np.pi) + 0.000215 * np.sin(u)),
                    r * np.sin(t),
                ],
                -1,
            ).reshape(-1, 3)
            bar.mesh(
                v, faces if sign > 0 else faces[:, ::-1], BRASS, "steel", path, True
            )
            ops.append((obj.AddScaleOp(), f"flex{a}{b}", rest))
    return ops


def assembly(s, bar, *, ego=False):
    film = isinstance(bar, Bench) and not ego
    metal = "alloy" if film else "polish"
    a, b = "/World/adapter", "/World/bulb"
    bead = tm.creation.icosphere(subdivisions=3, radius=RADIUS)
    for sign in [-1.0, 1.0]:
        for side in [-1.0, 1.0]:
            bar.mesh(
                bead.vertices + [sign * SPAN, side * BEAD_Y, -BEAD],
                bead.faces,
                BRASS,
                metal,
                a,
                True,
            )
        bar.box(
            [SPAN * sign, 0, -LENGTH / 2], [0.0024, 0.006, LENGTH], BRASS, metal, a
        )
    bar.lathe(
        [0, 0, 0],
        [
            (0, 0),
            (0.022, 0),
            (0.023, 0.001),
            (0.023, 0.099),
            (0.022, 0.100),
            (0.015, 0.100),
            (0.014, 0.099),
            (0.014, 0.079),
        ],
        LIGHT,
        "shell" if film else "porcelain",
        a,
    )
    for z in [0.009, 0.088]:
        bar.cylinder([0, 0, z], 0.02312, 0.005, SEA, "rubber", a, n=96)
        for dz in [-0.004, 0.004]:
            bar.cylinder([0, 0, z + dz], 0.02308, 0.00065, STEEL, "steel", a, n=96)
    bar.cylinder([0, 0, 0.0988], 0.0231, 0.0012, BRASS, metal, a, n=96)
    for j in range(6):
        bar.cylinder(
            [0.02305 * np.cos(j * np.pi / 3), 0.02305 * np.sin(j * np.pi / 3), 0.053],
            0.00034,
            0.050,
            MILK,
            "satin",
            a,
            n=10,
        )
    core = (0.16, 0.155, 0.125) if film else STEEL
    bar.cylinder([0, 0, -0.054], 0.012, 0.014, core, "polish", b, n=96)
    # One continuous right-hand helix, matching the passive lead.
    t, u = np.meshgrid(
        np.linspace(0.0, 6.4 * np.pi, 256),
        np.linspace(0.0, 2 * np.pi, 10, endpoint=False),
        indexing="ij",
    )
    r = 0.012 + 0.00096 * np.cos(u)
    v = np.stack(
        [
            r * np.cos(t),
            r * np.sin(t),
            -0.060 + t * LEAD / (2 * np.pi) + 0.00096 * np.sin(u),
        ],
        -1,
    ).reshape(-1, 3)
    i = np.arange(t.size).reshape(t.shape)[:-1]
    j = np.roll(i, -1, axis=1)
    bar.mesh(
        v,
        np.vstack(
            [
                np.stack(f, -1).reshape(-1, 3)
                for f in [(i, i + 10, j), (j, i + 10, j + 10)]
            ]
        ),
        BRASS,
        metal,
        b,
        True,
    )
    bar.lathe(
        [0, 0, 0],
        [
            (0, -SHOULDER),
            (0.0194, -SHOULDER),
            (0.020, -SHOULDER + 0.0004),
            (0.020, -SHOULDER + 0.0036),
            (0.0198, -SHOULDER + 0.004),
            (0.019, -0.042),
            (0.0195, -0.035),
            (0.022, -0.026),
            (0.026, -0.023),
            (0.027, -0.021),
            (0.027, 0.018),
            (0.0265, 0.020),
            (0, 0.020),
        ],
        STEEL if ego else MILK,
        "shell" if film else ("polish" if ego else "satin"),
        b,
    )
    for z, h, c in [
        (-0.021, 0.002, SEA),
        (-0.017, 0.001, AMBER),
        (0.014, 0.006, STEEL if ego else SEA),
        (0.018, 0.00075, STEEL),
    ]:
        bar.cylinder([0, 0, z], 0.02709, h, c, "satin", b, n=96)
    for j in range(30):
        t = j * np.pi / 15
        bar.cylinder(
            [0.0268 * np.sin(t), -0.0268 * np.cos(t), -0.005],
            0.00044,
            0.016,
            STEEL if j % 10 else SEA,
            "satin",
            b,
            n=12,
        )
    # Printed index marks sit on the grip band, clear of the loaded fingers.
    for j in range(3):
        t = j * 2 * np.pi / 3
        center = np.array([np.sin(t), -np.cos(t), 0]) * 0.02712
        edge = np.array([np.cos(t), np.sin(t), 0]) * 0.00145
        stripe = np.array(
            [center + k * edge + [0, 0, z] for z in (0.001, 0.015) for k in (-1, 1)]
        )
        bar.mesh(stripe, [[0, 1, 2], [2, 1, 3]], AMBER, "satin", b)
    cap = [(0, 0.019)] + [
        (0.0265 * np.cos(t), 0.019 + 0.0265 * np.sin(t))
        for t in np.linspace(0, np.pi / 2, 33)
    ]
    finishes = ("porcelain", "opal") if film else ("satin", "satin")
    lenses = [
        bar.lathe([0, 0, 0], cap, c, finish, b).CreateVisibilityAttr()
        for c, finish in zip((MILK, WARM), finishes)
    ]
    if not film:
        sh = UsdShade.Shader.Get(s, str(bar.coat(WARM, "satin").GetPath()) + "/surface")
        sh.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(
            Gf.Vec3f(23.0, 10.0, 1.85) if ego else Gf.Vec3f(5.0, 2.3, 0.4)
        )
    # The film uses the lighting layer because render_usd disables source lights.
    light = UsdLux.SphereLight.Define(bar.light_stage if film else s, b + "/Glow")
    if film:
        light.GetPrim().CreateAttribute(
            "visibleInPrimaryRay", Sdf.ValueTypeNames.Bool
        ).Set(False)
    light.CreateRadiusAttr(0.016)
    light.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 0.051))
    light.CreateColorAttr(Gf.Vec3f(1.0, 0.53, 0.16))
    return lenses, light.CreateIntensityAttr()


def detail(s, ratio, indices, q):
    """Frame the screw from the finger side and the two electrical tests from the front."""
    axes = Rotation.from_quat(q[:, [62, 63, 64, 61]]).as_matrix()[:, :, 2]
    lip = q[:, 58:61] + LIP * axes
    eyes, targets, focus, lenses, stops = [], [], [], [], []
    for k in indices:
        target = point = np.array([.086, -.085, .185])
        mm, stop = 52, 5.0
        if k < 90:
            offset = [.105, .36, .278]
        elif k < 224:
            offset, mm, stop = [.018, .175, .047], 59, 12
        elif k < 372:
            offset = [-.105, .177, .373]
        elif k < 508:
            offset = [.087, .390, .160]
        elif k < 615:
            offset, mm, stop = [.035, .205, .074], 50, 11
        elif k < 742:
            target = np.array([.039, -.036, .178])
            offset, point = [.054, .533, .342], lip[k]
        elif k < 808:
            # Pan on a fixed head as the blades cross the work surface.
            u = np.clip((k - 750) / 33, 0., 1.)
            target = np.array([-.078, .055, .091])
            target += np.array([-.050, .038, 0.]) * u*u*(3 - 2*u)
            offset = np.array([-.154, -.240, .296]) - target
            point, mm, stop = q[k, 58:61], 46, 10
        elif k < 875:
            target = SOCKET + [-.019, 0., .144]
            offset, point = [-.121, -.77, .365], lip[k]
        elif k < 1055:
            target = lip[k] * .62 + np.array([.008, -.020, .148]) * .38
            offset, point, mm = [.091, .502, .319], lip[k], 49
        else:
            target = SOCKET + [-.016, 0., .141]
            offset, point = [.218, -.739, .428], lip[k]
        eyes.append(target + offset)
        targets.append(target)
        focus.append(point)
        lenses.append(mm)
        stops.append(stop)
    cam = film_camera(s, "/World/ReleaseCamera", eyes, targets, focus, lenses, stops)
    cam.GetHorizontalApertureAttr().Set(20.25 * ratio)
    return cam


def camera(s, view, ratio, indices, q):
    if view == "ego":
        return ego_camera(s, __file__, ratio, indices)
    cam = UsdGeom.Camera.Define(s, "/World/ReleaseCamera")
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.001, 50.0))
    cam.CreateHorizontalApertureAttr(24.0 * ratio)
    cam.CreateVerticalApertureAttr(24.0)
    fov = {
        "wide": 34.0,
        "detail": 36.0,
        "socket": 31.0,
        "thread": 25.0,
        "section": 24.0,
    }[view]
    cam.CreateFocalLengthAttr(12.0 / np.tan(np.deg2rad(fov * 0.5)))
    op = cam.AddTransformOp()
    # Aim at the recorded socket lip during both carries. Keep the bench
    # and inspection views fixed relative to the hardware.
    axes = Rotation.from_quat(q[:, [62, 63, 64, 61]]).as_matrix()[:, :, 2]
    lip = q[:, 58:61] + LIP * axes
    for i, k in enumerate(indices):
        target = lip[k]
        eye = target + [0.05, -0.48, 0.215]
        if view == "socket":
            target = SOCKET + [0.0, 0.0, 0.126]
            eye = target + [0.177, -0.299, 0.023]
        if view == "thread":
            eye = target + [-0.06, 0.19, 0.063]
        if view == "section":
            target = SOCKET + [SPAN, 0.0, PLANE - 0.008]
            eye = target + [0.067, -0.001, 0.002]
        if view == "wide":
            eye, target = (0.12, -1.91, 1.19), (0.0, 0.0, 0.343)
        op.Set(
            Gf.Matrix4d()
            .SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*target), Gf.Vec3d(0.0, 0.0, 1.0))
            .GetInverse(),
            i,
        )


def export(file, r, params, indices, view, aspect, *, wide_capture=False):
    _export(file, r, params, indices, view, aspect, wide_capture=wide_capture, lights=None)


def _export(file, r, params, indices, view, aspect, *, wide_capture, lights):
    """Only the film renderer supplies a separate lighting stage and custom bench."""
    s = Usd.Stage.CreateNew(str(file))
    UsdGeom.SetStageUpAxis(s, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(s, 1.0)
    s.SetFramesPerSecond(FPS)
    s.SetTimeCodesPerSecond(FPS)
    s.SetStartTimeCode(0)
    s.SetEndTimeCode(len(indices) - 1)
    s.SetInterpolationType(Usd.InterpolationTypeHeld)
    UsdGeom.Xform.Define(s, "/World")
    if lights is not None and view == "detail":
        detail(s, aspect, indices, r["q"])
    else:
        camera(s, view, aspect, indices, r["q"])
    if wide_capture:
        HEAD_CAMERA.apply(s)
    if lights is None:
        bar = Counter(SimpleNamespace(s=s))
        power = 228000.0 if view == "ego" else 18000.0
    else:
        bar = Bench(s, Path(file).parent / "finishes")
        bar.light_stage = lights
        bar.film_colors = {
            SEA: (0.025, 0.057, 0.064),
            PAD: (0.021, 0.027, 0.032),
            MILK: (0.625, 0.622, 0.584),
        }
        power = 11000.0
    m, art, _ = build(
        1.0 / params["hz"], params["travel"], params["drag"], params["detent"]
    )
    d = mj.MjData(m)
    links = robots(s, m, bar, art, ego=view == "ego")
    for name in [
        "adapter",
        "bulb",
        "contact0",
        "contact1",
        "clip00",
        "clip01",
        "clip10",
        "clip11",
    ]:
        links[m.body(name).id] = UsdGeom.Xform.Define(
            s, "/World/" + name
        ).AddTransformOp()
    room(bar, m, view == "section", ego=view == "ego")
    springs = coils(s, bar) if params["detent"] else []
    lenses, glow = assembly(s, bar, ego=view == "ego")
    for i, k in enumerate(indices):
        # Contacts were evaluated before the final semi-implicit update.
        d.qpos[:] = r["q"][k]
        mj.mj_integratePos(m, d.qpos, r["v"][k].astype(float), -m.opt.timestep)
        mjcf.kinematics(m, d)
        for op, joint, rest in springs:
            op.Set(Gf.Vec3f(1.0, float(1.0 - d.joint(joint).qpos[0] / rest), 1.0), i)
        for j, op in links.items():
            op.Set(matrix(d.xmat[j].reshape(3, 3), d.xpos[j]), i)
        for j, attr in enumerate(lenses):
            attr.Set("inherited" if j == r["lit"][k] else "invisible", i)
        glow.Set(power if r["lit"][k] else 0.0, i)
    s.GetRootLayer().Save()


def _stage(source, light_path, r, params, idx, view, aspect, wide):
    ego = view == "ego"
    rig = Usd.Stage.CreateNew(str(light_path))
    rig.SetTimeCodesPerSecond(FPS)
    rig.SetFramesPerSecond(FPS)
    _export(
        source, r, params, idx, view, aspect, wide_capture=wide,
        lights=None if ego else rig,
    )
    if ego:
        area_light(
            rig,
            "/Lighting/Glazing",
            (0.45, 0.20),
            (0.121, 0.293, 0.218),
            (-0.04, 0.02, 0.02),
            15400,
            (0.93, 0.98, 1),
        )
        area_light(
            rig,
            "/Lighting/Spill",
            (0.42, 0.27),
            (-0.278, 0.307, 0.281),
            (-0.365, 0.1, 0.0),
            3650,
            (0.73, 0.825, 1),
        )
        for name, power, tilt in [
            ("Window", 1190.0, (-54.0, -19.0, 8.0)),
            ("Bounce", 546.0, (24.0, 21.0, 12.0)),
        ]:
            key = rig.DefinePrim("/Lighting/" + name, "DistantLight")
            key.CreateAttribute("inputs:intensity", Sdf.ValueTypeNames.Float).Set(
                power * 0.21
            )
            key.CreateAttribute("inputs:angle", Sdf.ValueTypeNames.Float).Set(17.0)
            key.CreateAttribute("inputs:color", Sdf.ValueTypeNames.Color3f).Set(
                Gf.Vec3f(1.0)
            )
            UsdGeom.Xformable(key).AddRotateXYZOp().Set(Gf.Vec3f(*tilt))
    else:
        area_light(
            rig, "/Lighting/Glazing", (.38, .70), (-.46, -.29, .59),
            (0, .01, .18), 11000, (1, .947, .875),
        )
        area_light(
            rig, "/Lighting/Strip", (.78, .085), (.27, .30, .53),
            (0, 0, .14), 12800, (.77, .875, 1),
        )
        area_light(
            rig, "/Lighting/Bench", (.155, .31), (.39, -.22, .42),
            (-.13, .105, .09), 5400, (1, .87, .72),
        )
        area_light(
            rig, "/Lighting/Reflection", (.048, .26), (-.06, .27, .245),
            (.08, -.085, .185), 6900, (1, .92, .77),
        )
    fill = rig.DefinePrim("/Lighting/Dome", "DomeLight")
    fill.CreateAttribute("inputs:intensity", Sdf.ValueTypeNames.Float).Set(
        69.0 if ego else 88.0
    )
    rig.GetRootLayer().Save()


def shoot(
    folder,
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
    return _shoot(
        folder, output, python=python, view=view, frames=frames, spp=spp,
        width=width, height=height, device=device,
    )


def _shoot(
    folder,
    output,
    *,
    python,
    view="detail",
    frames=None,
    spp=12,
    width=1152,
    height=720,
    device="cuda:0",
    write_png=False,
    span=None,
):
    """Replay selected poses, optionally rendering an inclusive range of a full take.

    Use a fresh output per recording, view and resolution. Spans in the same
    output share the full USD take, texture maps, camera and lighting layer.
    """
    if span is not None and frames is not None:
        raise ValueError("Use a full take for segmented rendering")
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    folder = Path(folder)
    r = dict(np.load(folder / "states.npz"))
    params = json.loads((folder / "episode.json").read_text())["parameters"]
    idx = list(range(len(r["q"]))) if frames is None else frames
    source = output / (view + ".usdc")
    ego = view == "ego"
    wide = ego and width * 3 == height * 4
    capture = HEAD_CAMERA.capture_width(width) if wide else width
    light_path = output / (view + "_lights.usda")
    start, end = (0, len(idx) - 1) if span is None else span
    if span is None or not light_path.exists():
        _stage(source, light_path, r, params, idx, view, width / height, wide)
    dest = output if span is None else output / f"{start:04d}-{end:04d}"
    movie = render_usd(
        source,
        dest / ("overscan" if wide else view),
        start=start,
        end=end,
        fps=FPS,
        resolution=(capture, capture * 3 // 4 if wide else height),
        samples=spp,
        denoise=True,
        max_bounces=5,
        environment=light_path,
        studio_lights=False,
        python=Path(python) if python else None,
        device=device,
        write_png=write_png,
        path_tracing_caches=False,
        texture_streaming=False,
    )
    if wide:
        return HEAD_CAMERA.develop(movie, dest / view / "demo.mp4", width, height)
    return movie
