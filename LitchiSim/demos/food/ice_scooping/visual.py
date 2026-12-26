"""OVRTX playback from recorded free-body and joint poses."""

import json
from pathlib import Path
from types import SimpleNamespace

import mujoco as mj
import numpy as np
import trimesh as tm
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt
from scipy.interpolate import PchipInterpolator

from demos.food.dough_shaping.visual import arm_art, hand_art, matrix, textures
from demos.food.lime_slicing.bar import BLACK, STEEL, Counter, rounded
from demos.food.lime_slicing.citrus import material
from litchisim.engine.robot.sharpa_wave import pitch
from litchisim.render.ovrtx.ego_camera import ego_camera
from litchisim.render.ovrtx.stage import render_usd
from litchisim.render.ovrtx.usd import set_mdl_surface

from .melt import BIN, CELLS, CUP, GRIP, PAN
from .model import BASE, COUNT, FPS, SCOOP_GRIP, build

VIOLET = (0.225, 0.045, 0.465)
SUN = (0.96, 0.565, 0.018)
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


def room(bar, folder):
    root = "/World/Bar"
    bar.box([0, 0, -0.46], [1.88, 1.56, 0.80], PINE, "vinyl")
    bar.box([0, 0, -0.042], [1.88, 1.56, 0.048], (0.106, 0.156, 0.15), "satin")
    bar.box([0.0, 0.0, -0.88], [6, 6, 0.03], (0.201, 0.203, 0.19), "satin")
    bar.box([0, 0.82, 0.28], [4, 0.06, 2.5], (0.266, 0.30, 0.28), "vinyl")
    for j in range(12):
        for k in range(-10, 11):
            bar.box(
                [0.21 * (k + 0.5 * (j % 2)), 0.782, 0.052 + j * 0.108],
                [0.206, 0.012, 0.104],
                (0.55, 0.66, 0.637),
                "porcelain",
            )
    bar.box([0, 0.671, 0.51], [2.15, 0.216, 0.036], (0.251, 0.122, 0.068), "satin")
    for x in (-0.47, -0.26, 0.25, 0.46):
        for j in range(3):
            bar.cylinder([x, 0.666, 0.565 + j * 0.071], 0.063, 0.07, PEARL, "porcelain")
            bar.cylinder([x, 0.666, 0.589 + j * 0.071], 0.0635, 0.006, PINE, "satin")
    for x, h, col in [
        (-0.32, 0.24, (0.363, 0.1, 0.027)),
        (-0.216, 0.275, (0.48, 0.235, 0.029)),
        (-0.112, 0.236, (0.106, 0.148, 0.044)),
    ]:
        bar.lathe(
            [x, 0.46, -0.018],
            [
                (0, 0),
                (0.036, 0),
                (0.04, 0.008),
                (0.04, h - 0.066),
                (0.036, h - 0.052),
                (0.017, h - 0.035),
                (0.015, h),
                (0, h),
            ],
            col,
            "porcelain",
        )
        bar.cylinder([x, 0.46, 0.093], 0.0403, 0.068, PEARL, "vinyl")
        bar.cylinder([x, 0.46, 0.104], 0.0406, 0.007, col, "satin")
        bar.cylinder([x, 0.46, h - 0.015], 0.016, 0.024, BLACK, "satin")
        bar.cylinder([x, 0.46, h + 0.008], 0.005, 0.037, STEEL)
        block(
            bar, root, [x + 0.014, 0.46, h + 0.029], [0.053, 0.014, 0.011], 0.004, BLACK
        )
    for i in range(5):
        bar.lathe(
            [0.17, 0.47, -0.017 + 0.013 * i],
            [
                (0, 0),
                (0.06, 0),
                (0.084, 0.009),
                (0.089, 0.017),
                (0.087, 0.019),
                (0.060, 0.008),
                (0, 0.007),
            ],
            PEARL,
            "porcelain",
        )
    bar.cylinder([0.345, 0.477, 0.058], 0.064, 0.151, STEEL, "steel")
    bar.cylinder([0.345, 0.477, 0.135], 0.065, 0.011, PINE, "satin")
    v, f = bevel([0.0, 0.0, -0.009], [0.95, 0.68, 0.018], 0.006)
    tile = bar.mesh(v, f, (0.640, 0.41, 0.173), "satin", root, True)
    uv = UsdGeom.PrimvarsAPI(tile.GetPrim()).CreatePrimvar(
        "st", Sdf.ValueTypeNames.TexCoord2fArray, "vertex"
    )
    uv.Set(
        Vt.Vec2fArray.FromNumpy(
            np.ascontiguousarray(v[:, :2] / [0.95, 0.68] + 0.5, "f")
        )
    )
    UsdShade.MaterialBindingAPI.Apply(tile.GetPrim()).Bind(
        material(bar.s, folder, "maple", 0.48)
    )


def props(bar, roots):
    tray, cup, scoop = roots
    block(bar, scoop, SCOOP_GRIP, [0.134, 0.028, 0.024], 0.006, VIOLET)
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
    bar.mesh(v, np.array(f), GRAY, "satin", tray)
    bar.lathe(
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
        SUN,
        "porcelain",
        cup,
    )
    block(bar, scoop, [0.0755, 0, 0.00125], [0.115, 0.084, 0.0025], 0.0011, VIOLET)
    block(bar, scoop, [0.1315, 0, 0.023], [0.003, 0.084, 0.042], 0.0013, VIOLET)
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
        bar.mesh(shell.vertices, shell.faces, VIOLET, "porcelain", scoop)
    block(bar, scoop, [0.134, 0, 0.055], [0.011, 0.024, 0.064], 0.004, VIOLET)
    v, f = bevel([0, 0, 0], [0.018, 0.084, 0.00092], 0.00031)
    bar.mesh(
        v @ pitch(-5.2).T + [0.009, 0, 0.00127], f, VIOLET, "porcelain", scoop, True
    )
    for i in range(3):
        block(
            bar,
            scoop,
            [0.239 + i * 0.008, 0, 0.0901],
            [0.0028, 0.014, 0.001],
            0.00045,
            (0.148, 0.034, 0.274),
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
                "frosting_roughness": 0.17,
            },
        )
    shape.CreateDoubleSidedAttr(False)
    flecks = []
    for j in range(54):
        bubble = tm.creation.icosphere(
            subdivisions=1, radius=rng.uniform(0.00020, 0.00108)
        )
        bubble.vertices *= np.array([1.0, 1.0, 1.55])
        bubble.vertices += np.clip(rng.normal(0.0, 0.0036, 3), -0.0069, 0.0069)
        flecks.append(bubble)
    merged = tm.util.concatenate(flecks)
    frost = (0.76, 0.892, 0.95)
    bar.mesh(merged.vertices, merged.faces, frost, "porcelain", root, True)
    if i == 0:
        # Subsurface scattering in the tiny opaque pockets is approximated
        # by a uniform skylight contribution on their internal facets.
        path = bar.coat(frost, "porcelain").GetPath().AppendChild("surface")
        sh = UsdShade.Shader.Get(bar.s, path)
        sh.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(
            Gf.Vec3f(0.128, 0.195, 0.224)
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


def camera(s, view, ratio, indices):
    if view == "ego":
        return ego_camera(s, __file__, ratio, indices)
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
    if view == "detail":
        path = np.array(
            [
                [0, 0, -0.75, 0.858, 0.0, -0.02, 0.066],
                [1.48, 0, -0.743, 0.846, 0.0, -0.02, 0.066],
                [3.28, -0.045, -0.434, 0.478, -0.006, 0.024, 0.065],
                [4.92, -0.055, -0.234, 0.421, -0.049, 0.036, 0.067],
                [5.75, -0.044, -0.247, 0.513, -0.042, 0.034, 0.104],
                [7.16, -0.031, -0.481, 0.903, -0.04, -0.03, 0.119],
                [9.32, -0.013, -0.446, 0.904, -0.044, -0.034, 0.132],
                [10.95, -0.136, -0.4, 0.544, -0.05, 0.012, 0.193],
                [12.30, -0.119, -0.279, 0.529, -0.064, 0.012, 0.215],
                [12.97, -0.119, -0.279, 0.529, -0.064, 0.012, 0.215],
                [15.58, 0, -0.753, 0.859, 0.0, -0.03, 0.076],
                [18, 0, -0.741, 0.865, 0.0, -0.03, 0.071],
            ]
        )
        at = PchipInterpolator(path[:, 0], path[:, 1:])
        fov = 33.0
    else:
        eye, focus, fov = setup[view]
    cam.CreateFocalLengthAttr(12.0 / np.tan(np.deg2rad(fov * 0.5)))
    for j, k in enumerate(indices):
        if view == "detail":
            p = at((int(k) + 1) / FPS)
            eye, focus = p[:3], p[3:]
        op.Set(
            Gf.Matrix4d()
            .SetLookAt(
                Gf.Vec3d(*eye),
                Gf.Vec3d(*focus),
                Gf.Vec3d(0.0, 1.0, 0.0) if view == "top" else Gf.Vec3d(0.0, 0.0, 1.0),
            )
            .GetInverse(),
            j,
        )
        if view != "detail":
            break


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
    textures(folder)
    bar = Counter(SimpleNamespace(s=s, folder=folder))
    room(bar, folder)
    m, (model, art), _ = build(1.0 / params["hz"], params["friction"])
    links = {}
    hand_art(s, m, links, bar, art)
    for i in range(2):
        arm_art(s, m, links, bar, model, BASE, i)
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
        q, thermal, water = states["q"], states.get("thermal"), states.get("water")
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    idx = list(range(len(q))) if frames is None else list(frames)
    source = output / (view + ".usdc")
    export(source, q, params, idx, view, width / height, thermal, water)
    lights = output / (view + "_lights.usda")
    rig = Usd.Stage.CreateNew(str(lights))
    for name, power, tilt in [
        ("Window", 1450.0, (-47.0, -26.0, 12.0)),
        ("Fill", 620.0, (22.0, 29.0, -12.0)),
    ]:
        key = rig.DefinePrim("/Lighting/" + name, "DistantLight")
        key.CreateAttribute("inputs:intensity", Sdf.ValueTypeNames.Float).Set(power)
        key.CreateAttribute("inputs:angle", Sdf.ValueTypeNames.Float).Set(16.0)
        key.CreateAttribute("inputs:color", Sdf.ValueTypeNames.Color3f).Set(
            Gf.Vec3f(1.0)
        )
        UsdGeom.Xformable(key).AddRotateXYZOp().Set(Gf.Vec3f(*tilt))
    fill = rig.DefinePrim("/Lighting/Dome", "DomeLight")
    fill.CreateAttribute("inputs:intensity", Sdf.ValueTypeNames.Float).Set(220.0)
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
