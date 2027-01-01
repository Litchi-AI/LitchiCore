"""Native USD/OVRTX playback of the recorded lattice, joints and pin rotation."""

from pathlib import Path
from types import SimpleNamespace

import mujoco as mj
import numpy as np
import trimesh as tm
from PIL import Image
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt
from scipy.ndimage import gaussian_filter

from litchisim.engine.backend import host_mjcf as mjcf
from demos.food.lime_slicing.bar import BLACK, LIGHT, STEEL, Counter, rounded
from demos.food.lime_slicing.citrus import material, normals, points, surface
from litchisim.render.ovrtx.ego_camera import ego_camera
from litchisim.render.ovrtx.stage import render_usd

from .arms import BASE, BLADE, BOARD, FPS, RADIUS, SPAN, build, stations
from .skin import Boundary

CRIMSON = (0.422, 0.028, 0.012)
BLUE = (0.029, 0.104, 0.136)
CERAMIC = (0.80, 0.82, 0.78)


def textures(folder):
    rng = np.random.default_rng(486)

    def tile(name, color, relief):
        y, x = np.gradient(relief)
        n = np.stack([-x, -y, np.ones_like(x)], -1)
        n /= np.linalg.norm(n, axis=2, keepdims=True)
        for suffix, rgb in [("", color), ("_n", 127.5 * (n + 1.0))]:
            Image.fromarray(np.clip(rgb, 0, 255).astype("uint8")).save(
                folder / (name + suffix + ".png")
            )

    def noise(sigma):
        a = gaussian_filter(rng.standard_normal(x.shape, dtype="f"), sigma, mode="wrap")
        return a / a.std()

    y, x = np.mgrid[0:1024, 0:1024].astype("f") / 1024.0
    speckle = noise(0.7)
    pores = np.maximum(-2.0 - noise(1.1), 0.0)
    cloud = noise(11.0)
    tile(
        "dough",
        np.array([231.0, 208.0, 165.0], dtype="f")
        + (3.3 * cloud + 5.2 * speckle - 25.0 * pores)[..., None],
        0.09 * speckle + 0.11 * noise(2.0) - 0.52 * pores,
    )
    for name, shape in [("maple", (640, 1280)), ("oak", (1536, 2048))]:
        y, x = np.mgrid[: shape[0], : shape[1]].astype("f")
        u = x / shape[1] - 0.5
        v = 0.5 - y / shape[0]
        phase = 0.64 * np.sin(11.0 * u + v * 7.0) + 0.21 * noise((9.0, 42.0))
        ring = y * 0.31 + phase + 2.3 * noise((37.0, 80.0))
        bands = np.sin(ring) + 0.27 * np.cos(ring * 2.0) + 0.56 * noise((2.0, 38.0))
        grain = noise((0.56, 7.0))
        base = [201, 147, 87] if name == "maple" else [176, 119, 74]
        raw = 7.0 * bands + 5.0 * grain + 3.0 * noise(0.4) + 3.0 * noise((5.0, 6.0))
        if name == "oak":
            size = shape[0] // 8
            raw += np.repeat(rng.normal(0.0, 6.0, 8), size)[:, None] - 29.0 * (
                y % size == 0
            )
        color = np.array(base, dtype="f") + raw[..., None]
        height = 0.046 * grain + 0.019 * noise(0.55)
        if name == "oak":
            dust = np.exp(-((u / 0.204) ** 2 + (v / 0.333) ** 2) * 1.5)
            flour = np.clip(
                dust
                * (0.54 + 0.19 * noise(44.0) + 0.15 * noise(5.0) + 0.18 * noise(0.7)),
                0.0,
                0.93,
            )
            flour += np.maximum(noise(0.86) - 2.1, 0.0) * dust * 0.65
            flour = np.minimum(flour, 1.0)
            color += (np.array([242, 230, 208]) - color) * flour[..., None]
            height += flour * 0.43
        tile(name, color, height)


def room(bar, roll_only=False):
    s = bar.s
    if roll_only:
        from . import rolling

        w, h, t = rolling.BOARD
    else:
        w, h, t = BOARD
    bar.box([0, 0, -0.043], [1.68, 1.58, 0.05], (0.054, 0.066, 0.068), "satin")
    bar.box([0, 0, -0.46], [1.62, 1.5, 0.78], (0.09, 0.136, 0.132), "vinyl")
    bar.box([0.0, 0.0, -0.875], [5.0, 5.0, 0.05], (0.11, 0.11, 0.103), "satin")
    bar.box([0.0, 0.835, 0.14], [4.0, 0.09, 2.2], (0.30, 0.31, 0.297), "satin")
    for i in range(-8, 8):
        for j in range(9):
            bar.box(
                [i * 0.226 + (0.113 if j % 2 else 0.0), 0.78, 0.06 + 0.112 * j],
                [0.222, 0.02, 0.108],
                (0.61, 0.65, 0.61),
                "porcelain",
            )
    bar.box([0.0, 0.67, 0.59], [2.55, 0.194, 0.036], (0.237, 0.12, 0.063), "satin")
    for i in range(-5, 6):
        for z, r, d, col in [
            (0.70, 0.069, 0.18, (0.63, 0.67, 0.62)),
            (0.801, 0.072, 0.022, BLUE),
        ]:
            bar.cylinder([0.203 * i, 0.671, z], r, d, col, "porcelain")
    ring = rounded(w, h, 0.019)
    v = np.vstack(
        [np.c_[ring, np.zeros(len(ring))], np.c_[ring, np.full(len(ring), -2 * t)]]
    )
    board = tm.convex.convex_hull(v)
    v = np.asarray(board.vertices)
    f = board.faces
    uv = v[:, :2] / [w * 2, h * 2] + 0.5
    uv += np.sign(v[:, :2]) * v[:, 2:] * 1.8
    if roll_only:
        v = v + [rolling.CX, rolling.CY, 0.0]
    surface(
        s, "/World/Board", v, f, material(s, bar.look.folder, "oak", 0.65), uv
    ).CreateNormalsAttr().Set(
        points(np.repeat(np.asarray(board.face_normals), 3, axis=0))
    )
    UsdGeom.Mesh(s.GetPrimAtPath("/World/Board")).SetNormalsInterpolation("faceVarying")
    if roll_only:
        return
    # Steamer, a ceramic flour bowl and ramekins behind the work envelope.
    bar.box([-0.39, 0.392, -0.002], [0.326, 0.325, 0.032], BLACK, "satin")
    for z, r, hh, mat, finish in [
        (0.023, 0.121, 0.018, BLACK, "rubber"),
        (0.083, 0.135, 0.109, STEEL, "polish"),
        (0.141, 0.138, 0.009, STEEL, "steel"),
        (0.180, 0.134, 0.069, STEEL, "steel"),
        (0.217, 0.141, 0.006, STEEL, "polish"),
        (0.266, 0.031, 0.027, BLACK, "rubber"),
    ]:
        bar.cylinder([-0.39, 0.392, z], r, hh, mat, finish)
    bar.lathe(
        [-0.39, 0.392, 0.217],
        [
            (0.0, 0.001),
            (0.14, 0.001),
            (0.122, 0.019),
            (0.084, 0.032),
            (0.062, 0.037),
            (0.0, 0.038),
        ],
        STEEL,
        "polish",
    )
    for sign in (-1.0, 1.0):
        bar.box(
            [-0.39 + 0.158 * sign, 0.392, 0.10], [0.065, 0.034, 0.021], BLACK, "rubber"
        )
    for i, (px, py, scale) in enumerate(
        [(0.295, 0.398, 1.0), (0.073, 0.364, 0.56), (-0.073, 0.347, 0.45)]
    ):
        p = np.array([px, py, -0.017])
        bar.lathe(
            p,
            np.array(
                [
                    (0.0, 0.0),
                    (0.058, 0.0),
                    (0.084, 0.024),
                    (0.104, 0.064),
                    (0.109, 0.104),
                    (0.104, 0.105),
                    (0.097, 0.074),
                    (0.064, 0.013),
                    (0.0, 0.01),
                ]
            )
            * scale,
            CERAMIC,
            "porcelain",
        )
        bar.lathe(
            p,
            np.array(
                [(0.1087, 0.097), (0.1094, 0.103), (0.106, 0.1055), (0.1035, 0.104)]
            )
            * scale,
            BLUE,
            "porcelain",
        )
        bar.lathe(
            p,
            np.array(
                [
                    (0.0, 0.057),
                    (0.099, 0.059),
                    (0.098, 0.074),
                    (0.043, 0.083),
                    (0.012, 0.096),
                    (0.0, 0.097),
                ]
            )
            * scale,
            [(0.84, 0.805, 0.724), (0.68, 0.42, 0.13), (0.95, 0.94, 0.90)][i],
            "satin",
        )
    bar.box([0.39, -0.195, -0.008], [0.132, 0.245, 0.018], (0.58, 0.57, 0.51), "vinyl")
    for i in range(9):
        bar.box([0.39, -0.30 + i * 0.025, 0.001], [0.134, 0.004, 0.001], BLUE, "satin")


def pin(s, bar, parent, radius=RADIUS, span=SPAN):
    name = parent + "/Maple"
    spin = UsdGeom.Xform.Define(s, name).AddRotateXOp()
    n = 120
    theta = np.linspace(0.0, np.pi * 2.0, n + 1)
    u = np.linspace(-span, span, 3)
    x, a = np.meshgrid(u, theta, indexing="ij")
    v = np.c_[x.ravel(), radius * np.cos(a.ravel()), radius * np.sin(a.ravel())]
    ids = (np.arange(2)[:, None] * (n + 1) + np.arange(n)[None, :]).ravel()
    quads = np.c_[ids, ids + 1, ids + n + 2, ids + n + 1]
    f = quads[:, [0, 1, 2, 2, 3, 0]].reshape(-1, 3)
    uv = np.c_[x.ravel() / (2.0 * span) + 0.5, a.ravel() / (2 * np.pi)]
    surface(s, name + "/Barrel", v, f, material(s, bar.look.folder, "maple", 0.42), uv)
    for side in [-1, 1]:
        bar.cylinder(
            [side * (span - 0.0006), 0.0, 0.0],
            radius,
            0.0013,
            (0.574, 0.31, 0.13),
            "satin",
            name,
            axis=0,
        )
        for d in [0.004, 0.007]:
            bar.cylinder(
                [side * (span - d), 0.0, 0.0],
                radius + 0.00009,
                0.0011,
                (0.205, 0.073, 0.028),
                "satin",
                name,
                axis=0,
                n=144,
            )
        bar.cylinder(
            [side * span, 0.0, 0.0], 0.008, 0.003, STEEL, "steel", name, axis=0
        )
    return spin


def attachments(s, bar, parent, a):
    spin = None
    for kind, p, h, _, name in stations(a):
        if name == "barrel":
            spin = pin(s, bar, parent)
        elif name == "knife":
            for z0, z1, w0, w1, color in [
                (0.0, 0.0075, 0.00006, 0.0018, (0.73, 0.77, 0.81)),
                (0.0075, 0.062, 0.0018, 0.0018, (0.38, 0.399, 0.414)),
            ]:
                v = [
                    [x, side * w, z]
                    for x in [-BLADE, BLADE]
                    for z, w in [(z0, w0), (z1, w1)]
                    for side in [-1.0, 1.0]
                ]
                hull = tm.convex.convex_hull(np.array(v))
                bar.mesh(hull.vertices, hull.faces, color, "blade", parent)
        elif kind == "capsule":
            link = tm.creation.cylinder(
                radius=h[0], segment=p.reshape(2, 3), sections=40
            )
            rubber = name.startswith("jaw")
            color = BLUE if rubber else STEEL
            finish = "rubber" if rubber else "steel"
            bar.mesh(link.vertices, link.faces, color, finish, parent)
            sphere = tm.creation.icosphere(subdivisions=3, radius=h[0])
            bar.mesh(sphere.vertices + p[3:], sphere.faces, color, finish, parent, True)
            if rubber:
                bar.mesh(
                    sphere.vertices + p[:3], sphere.faces, color, finish, parent, True
                )
        elif kind == "box":
            bar.box(
                p,
                np.array(h) * 2,
                CRIMSON if name == "grip" else BLACK,
                "rubber",
                parent,
            )
            if name == "grip":
                for dx in (-0.016, 0.016):
                    bar.cylinder(
                        [p[0] + dx, 0.0, p[2]],
                        0.003,
                        0.0243,
                        STEEL,
                        "steel",
                        parent,
                        axis=1,
                    )
        else:
            bar.cylinder(
                p, h[0], h[1] * 2, STEEL, "steel", parent, axis=int(kind != "axle") * 2
            )
            if name == "chuck":
                for z, d, color in [
                    (0.021, 0.034, BLACK),
                    (0.006, 0.005, CRIMSON),
                    (-0.026, 0.014, BLUE),
                ]:
                    bar.cylinder(
                        np.array(p) + [0, 0, z], 0.031, d, color, "rubber", parent
                    )
    return spin


def matrix(r, p):
    a = np.eye(4)
    a[:3, :3], a[:3, 3] = r, p
    return Gf.Matrix4d(a.T.tolist())


def hand_art(s, m, links, bar, art):
    if isinstance(art, list):
        from demos.household.bulb_installation.visual import wave_art

        wave_art(s, m, links, bar, art)
        return
    for body, path in art.items():
        parent = "/World/" + body
        links[m.body(body).id] = UsdGeom.Xform.Define(s, parent).AddTransformOp()
        shape = tm.load_mesh(path)
        pad = "sensor_frame" in body
        joint = body.endswith(("mount", "_abd", "proximal"))
        color = (
            BLUE if pad else ((0.056, 0.072, 0.084) if joint else (0.76, 0.78, 0.765))
        )
        bar.mesh(
            shape.vertices,
            shape.faces,
            color,
            "rubber" if pad else "satin",
            parent,
            True,
        )


def handheld(s, m, bar, parent, a, roll_only=False):
    name = ("pin", "blade")[a]
    spindle = None
    body = m.body(name).id
    # Shapes are recorded in the tool frame. Preserve handle, yoke and feet.
    basis = m.site_quat[a]
    matrix0 = np.empty(9)
    mj.mju_quat2Mat(matrix0, basis)
    for i in np.flatnonzero(m.geom_bodyid == body):
        part = m.geom(i).name[len(name) + 1 :]
        h = m.geom_size[i]
        p = matrix0.reshape(3, 3).T @ m.geom_pos[i]
        if part == "roller":
            spindle = pin(s, bar, parent, h[0], h[1])
        elif roll_only:
            if part == "steel":
                bar.box(p, 2 * h, STEEL, "steel", parent)
            else:
                bar.box(p, 2 * h, CRIMSON if a else BLUE, "rubber", parent)
        elif part == "steel":
            for low, high, d0, d1, col in [
                (0.0, 0.0075, 0.00006, 0.0018, (0.85, 0.88, 0.90)),
                (0.0075, 0.062, 0.0018, 0.0018, (0.42, 0.46, 0.48)),
            ]:
                v = [
                    [x, sign * d, z]
                    for x in [-BLADE, BLADE]
                    for z, d in [(low, d0), (high, d1)]
                    for sign in [-1.0, 1.0]
                ]
                hull = tm.convex.convex_hull(np.array(v))
                bar.mesh(hull.vertices, hull.faces, col, "blade", parent)
        elif part == "handle":
            radius = 0.003
            ring = rounded(h[1], h[2], radius)
            v = np.vstack([np.c_[np.full(len(ring), x), ring] for x in (-h[0], h[0])])
            hull = tm.convex.convex_hull(v)
            bar.mesh(
                hull.vertices + p, hull.faces, CRIMSON if a else BLUE, "rubber", parent
            )
            for sign in (-1, 1):
                for dd in (0.059, 0.064):
                    bar.box(
                        p + [dd * sign, 0.0, 0.0],
                        [0.001, 0.0282, 0.0242],
                        STEEL,
                        "steel",
                        parent,
                    )
                bar.cylinder(
                    p + [sign * 0.077, 0.0, 0.0],
                    0.006,
                    0.002,
                    BLACK,
                    "rubber",
                    parent,
                    axis=0,
                )
        else:
            bar.box(p, 2 * h, STEEL, "steel", parent)
    return spindle


def assembly(s, m, model, bar, hands=False, roll_only=False):
    links, tools = {}, []
    base = BASE
    if hands:
        if roll_only:
            from .rolling import BASE as base
        else:
            from .hands import BASE as base

        model, art = model
        hand_art(s, m, links, bar, art)
    for i in range(2):
        arm_art(s, m, links, bar, model, base, i)
        parent = ["/World/Roller", "/World/Cleaver"][i]
        tools.append(UsdGeom.Xform.Define(s, parent).AddTransformOp())
        result = (
            handheld(s, m, bar, parent, i, roll_only)
            if hands
            else attachments(s, bar, parent, i)
        )
        if i == 0:
            spindle = result
    return links, tools, spindle


def arm_art(s, m, links, bar, model, base, i):
    """Bind a Panda arm and mounting plate to the workcell."""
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
    x, y, _ = base[i]
    bar.cylinder([x, y, -0.017], 0.111, 0.002, STEEL)
    for a in np.arange(8) * np.pi / 4:
        bar.cylinder(
            [x + 0.099 * np.cos(a), y + 0.099 * np.sin(a), -0.014],
            0.004,
            0.004,
            BLACK,
            "steel",
            n=6,
        )


def camera(s, view, ratio, indices, hands=False):
    if view == "ego":
        return ego_camera(s, __file__, ratio, indices)
    cam = UsdGeom.Camera.Define(s, "/World/ReleaseCamera")
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.001, 50.0))
    cam.CreateHorizontalApertureAttr(24.0 * ratio)
    cam.CreateVerticalApertureAttr(24.0)
    eye, target, fov = {
        "wide": ((0.08, -1.66, 1.41), (0.0, 0.045, 0.226), 34.0),
        "board": ((0.01, -0.256, 0.714), (0.0, 0.0, 0.010), 35.0),
        "detail": ((0.046, -0.099, 0.351), (0.0, 0.0, 0.010), 40.0),
    }[view]
    if hands:
        eye, target, fov = {
            "wide": ((0.68, -1.55, 1.33), (0.0, 0.0, 0.276), 36.0),
            "board": ((0.50, -0.115, 0.665), (0.0, 0.0, 0.046), 38.0),
            "detail": ((0.388, 0.077, 0.23), (0.0, -0.032, 0.079), 36.0),
        }[view]
    cam.CreateFocalLengthAttr(12.0 / np.tan(np.deg2rad(fov * 0.5)))
    op = cam.AddTransformOp()
    for i, k in enumerate(indices):
        u = np.clip((k / FPS - 16.25) / 2.22, 0.0, 1.0) if view == "detail" else 0.0
        q = np.array(eye) + (np.array([0.097, -0.130, 0.119]) - eye) * (
            u * u * (3.0 - 2.0 * u)
        )
        if hands and view == "detail":

            def move(x, y, k=k):
                h = np.clip((k / FPS - x) / (y - x), 0.0, 1.0)
                return h * h * (3.0 - 2.0 * h)

            a, b, c = move(8.7, 12.2), move(18.7, 21.2), move(23.9, 25.4)
            q = (
                np.array([0.382, 0.146, 0.245]) * (1.0 - a)
                + np.array([0.367, -0.183, 0.228]) * (a - b)
                + np.array([0.235, -0.038, 0.098]) * (b - c)
                + np.array([0.152, -0.03, 0.183]) * c
            )
            target = (
                0.0,
                -0.177 * (1.0 - move(1.3, 2.5))
                - 0.162 * (move(8.7, 9.8) - move(9.8, 11.1))
                + 0.161 * (move(9.9, 11.3) - move(12.1, 13.1))
                + 0.165 * (move(16.9, 18.5) - move(19.1, 20.8)),
                0.082 - 0.062 * b - 0.013 * c,
            )
        op.Set(
            Gf.Matrix4d()
            .SetLookAt(Gf.Vec3d(*q), Gf.Vec3d(*target), Gf.Vec3d(0.0, 0.0, 1.0))
            .GetInverse(),
            i,
        )
        if view != "detail":
            break


def export(file, r, indices, view, aspect):
    if r.get("roll_only", False):
        from .look.film import author

        author(file, r, indices, view, aspect)
        return
    s = Usd.Stage.CreateNew(str(file))
    UsdGeom.SetStageUpAxis(s, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(s, 1.0)
    s.SetFramesPerSecond(FPS)
    s.SetTimeCodesPerSecond(FPS)
    s.SetStartTimeCode(0)
    s.SetEndTimeCode(len(indices) - 1)
    s.SetInterpolationType(Usd.InterpolationTypeHeld)
    UsdGeom.Xform.Define(s, "/World")
    hands = bool(r.get("hands", False))
    roll_only = bool(r.get("roll_only", False))
    if view == "ego" and not roll_only:
        raise ValueError("The ego camera follows the two-hand --roll-only sequence")
    camera(s, "ego" if roll_only and view == "detail" else view, aspect, indices, hands)
    folder = file.with_name(file.stem + "_surfaces")
    folder.mkdir(exist_ok=True)
    textures(folder)
    bar = Counter(SimpleNamespace(s=s, folder=folder))
    room(bar, roll_only)
    if hands:
        if roll_only:
            from .rolling import build as build_hand
        else:
            from .hands import build as build_hand

        m, model, _ = build_hand(float(r["dt"]), float(r["yaw"]))
    else:
        m, model, _ = build(float(r["dt"]))
    links, tools, spindle = assembly(s, m, model, bar, hands, roll_only)
    d = mj.MjData(m)
    mesh = UsdGeom.Mesh.Define(s, "/World/Dough")
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateDoubleSidedAttr(True)
    mesh.SetNormalsInterpolation("vertex")
    xyz, nml = mesh.CreatePointsAttr(), mesh.CreateNormalsAttr()
    tri, count = mesh.CreateFaceVertexIndicesAttr(), mesh.CreateFaceVertexCountsAttr()
    uv = UsdGeom.PrimvarsAPI(mesh.GetPrim()).CreatePrimvar(
        "st", Sdf.ValueTypeNames.TexCoord2fArray, "vertex"
    )
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(
        material(s, folder, "dough", 0.79)
    )
    live = None
    for i, k in enumerate(indices):
        d.qpos[:] = r["q"][k] - r["v"][k] * m.opt.timestep
        mjcf.kinematics(m, d)
        for j, op in links.items():
            op.Set(matrix(d.xmat[j].reshape(3, 3), d.xpos[j]), i)
        for j, op in enumerate(tools):
            op.Set(matrix(r["rot"][k, j], r["p"][k, j]), i)
        spindle.Set(float(np.rad2deg(r["spin"][k, 0])), i)
        intact = r["field"][k] > 0.0
        if live is None or not np.array_equal(intact, live):
            live = intact
            skin = Boundary(r["initial"], r["bonds"], intact)
            tri.Set(Vt.IntArray.FromNumpy(skin.faces.ravel()), i)
            count.Set(Vt.IntArray.FromNumpy(np.full(len(skin.faces), 3, "i")), i)
            uv.Set(Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(skin.uv, "f")), i)
        v = skin.points(r["x"][k])
        xyz.Set(points(v), i)
        nml.Set(points(normals(v, skin.faces)), i)
    s.GetRootLayer().Save()


def shoot(
    r,
    output,
    *,
    python,
    view="detail",
    frames=None,
    spp=12,
    width=1152,
    height=768,
    device="cuda:0",
):
    if r.get("roll_only", False):
        from .look import film

        return film.shoot(
            r,
            output,
            python=python,
            view=view,
            frames=frames,
            spp=spp,
            width=width,
            height=height,
            device=device,
        )
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    idx = list(range(len(r["x"]))) if frames is None else frames
    source = output / (view + ".usdc")
    export(source, r, idx, view, width / height)
    # Side light across the two raised folds, with a softer overhead fill.
    light_path = output / (view + "_lights.usda")
    rig = Usd.Stage.CreateNew(str(light_path))
    for name, power, tilt in [
        ("Window", 1350.0, (-54.0, -19.0, 8.0)),
        ("Bounce", 640.0, (24.0, 21.0, 12.0)),
    ]:
        key = rig.DefinePrim("/Lighting/" + name, "DistantLight")
        key.CreateAttribute("inputs:intensity", Sdf.ValueTypeNames.Float).Set(power)
        key.CreateAttribute("inputs:angle", Sdf.ValueTypeNames.Float).Set(17.0)
        key.CreateAttribute("inputs:color", Sdf.ValueTypeNames.Color3f).Set(
            Gf.Vec3f(1.0)
        )
        UsdGeom.Xformable(key).AddRotateXYZOp().Set(Gf.Vec3f(*tilt))
    fill = rig.DefinePrim("/Lighting/Dome", "DomeLight")
    fill.CreateAttribute("inputs:intensity", Sdf.ValueTypeNames.Float).Set(193.0)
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
        max_bounces=5,
        environment=light_path,
        studio_lights=False,
        python=Path(python) if python else None,
        device=device,
        write_png=frames is not None,
    )
