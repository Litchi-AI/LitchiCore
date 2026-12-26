"""OVRTX view of recorded joint, fold, winding and loose-end motion."""

import json
from pathlib import Path
from types import SimpleNamespace

import mujoco as mj
import numpy as np
import trimesh as tm
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation

from demos.food.dough_shaping.visual import arm_art, hand_art, matrix, textures
from demos.food.ice_scooping.visual import bevel, block
from demos.food.lime_slicing.bar import BLACK, STEEL, Counter
from demos.food.lime_slicing.citrus import material, points
from litchisim.render.ovrtx.stage import render_usd

from .model import BASE, FLOOR, FPS, LENGTH, LINKS, SEAM, SIDES, H, W, build

CANVAS = (0.77, 0.727, 0.625)
TRIM = (0.23, 0.38, 0.365)
AMBER = (0.882, 0.422, 0.068)
INK = (0.011, 0.018, 0.024)
WOOL = np.array(
    [
        [0.922, 0.765, 0.506],
        [0.74, 0.038, 0.036],
        [0.082, 0.44, 0.478],
        [0.898, 0.386, 0.182],
    ]
)


def unit(x):
    return x / np.maximum(1.0e-12, np.linalg.norm(x, axis=-1, keepdims=True))


def tube(path, radius, closed=True, n=8):
    # Parallel transported radial axes avoid sudden changes of twist at bends.
    t = (
        unit(np.roll(path, -1, 0) - np.roll(path, 1, 0))
        if closed
        else unit(np.gradient(path, axis=0))
    )
    if closed:
        u = unit(np.cross(path, t))
    else:
        u = np.empty_like(t)
        u[0] = unit(np.cross(t[0], np.eye(3)[np.argmin(abs(t[0]))]))
        for j in range(1, len(t)):
            u[j] = unit(u[j - 1] - t[j] * u[j - 1].dot(t[j]))
    v = np.cross(t, u)
    a = np.arange(n) * 2 * np.pi / n
    normals = (
        np.cos(a)[None, :, None] * u[:, None] + np.sin(a)[None, :, None] * v[:, None]
    ).reshape(-1, 3)
    verts = np.repeat(path, n, axis=0) + radius * normals
    ids = np.arange(len(path) * n).reshape(len(path), n)
    idx = ids if closed else ids[:-1]
    x = idx.ravel()
    y = np.roll(idx, -1, 1).ravel()
    faces = np.vstack(
        (
            np.c_[x, y, (x + n) % ids.size],
            np.c_[y, (y + n) % ids.size, (x + n) % ids.size],
        )
    )
    return verts, faces, normals


def skein(bar, root, i):
    # Wound layers on a round-ended spindle. Each band of courses has a
    # common winding direction, a small phase jitter and an independent tint.
    rng = np.random.default_rng(676 + i)
    color = WOOL[i]
    length = 0.029 * LENGTH[i] + 0.0215

    def project(p, extra):
        x = p[:, 0]
        a = np.sqrt(np.maximum(0.0, 1.0 - (np.maximum(abs(x) - 0.55, 0.0) / 0.45) ** 2))
        return np.c_[
            x * (length + extra),
            unit(p[:, 1:]) * a[:, None] * [0.027 + extra, 0.0218 + extra],
        ]

    base = tm.creation.icosphere(subdivisions=4)
    bar.mesh(
        project(base.vertices, -0.0015),
        base.faces,
        col=color * 0.76,
        finish="vinyl",
        parent=root,
        smooth=True,
    )
    groups = [[] for _ in range(4)]
    angles = np.arange(80) * np.pi / 40.0
    for j in range(7):
        tilt = [0.12, 0.54, 1.17, 1.37, 0.8, 1.02, 0.24][j] + rng.uniform(-0.1, 0.1)
        # Long wraps pass around the ends of the roll.
        rot = (
            Rotation.from_euler("x", 0.83 * j + i * 0.64).as_matrix()
            @ Rotation.from_euler("z", tilt).as_matrix()
        )
        span = (
            np.linspace(-0.99, 0.99, 33)
            if j == 0
            else np.linspace(-0.195, 0.195, 6) + rng.uniform(-0.42, 0.42)
        )
        for k, o in enumerate(span):
            a = angles + 0.017 * k
            x = o + (0.018 * np.cos(a * 3 + j) + 0.009 * np.sin(a * 6 + k * 0.35)) * (
                1 - o**2
            )
            r = np.sqrt(1 - x * x)
            p = np.c_[x, np.cos(a) * r, np.sin(a) * r] @ rot.T
            c = project(p, -0.0008 + 0.00031 * j)
            v, f, _ = tube(c, rng.uniform(0.00135, 0.00168))
            groups[rng.integers(4)].append(tm.Trimesh(v, f, process=False))
    for tint, group in zip([0.82, 0.93, 1.0, 1.08], groups):
        mesh = tm.util.concatenate(group)
        bar.mesh(mesh.vertices, mesh.faces, color * tint, "vinyl", root, True)


def studio(bar, folder):
    root = "/World/Bar"
    bar.box([0.0, 0.0, -0.042], [1.84, 1.26, 0.048], (0.12, 0.061, 0.034), "satin")
    bar.box([0.0, 0.0, -0.84], [6.0, 6.0, 0.05], (0.21, 0.218, 0.21), "satin")
    bar.box([0, 0.79, 0.60], [4.0, 0.07, 3.0], (0.31, 0.383, 0.36), "vinyl")
    v, f = bevel([0.0, 0.0, -0.009], [0.91, 1.144, 0.018], 0.005)
    tile = bar.mesh(v, f, (0.64, 0.41, 0.173), "satin", root, True)
    uv = UsdGeom.PrimvarsAPI(tile.GetPrim()).CreatePrimvar(
        "st", Sdf.ValueTypeNames.TexCoord2fArray, "vertex"
    )
    uv.Set(
        Vt.Vec2fArray.FromNumpy(
            np.ascontiguousarray(v[:, :2] / [0.91, 0.572] + 0.5, "f")
        )
    )
    UsdShade.MaterialBindingAPI.Apply(tile.GetPrim()).Bind(
        material(bar.s, folder, "maple", 0.48)
    )
    # Monitor, stand, bound colour samples and reels at the back of the desk.
    block(bar, root, [0, 0.492, 0.005], [0.196, 0.123, 0.010], 0.004, BLACK)
    block(bar, root, [0, 0.548, 0.059], [0.040, 0.024, 0.111], 0.006, STEEL, "steel")
    block(bar, root, [0, 0.564, 0.215], [0.520, 0.02, 0.288], 0.009, BLACK, "satin")
    block(bar, root, [0, 0.553, 0.217], [0.507, 0.002, 0.270], 0.0008, INK, "satin")
    block(bar, root, [0.235, 0.553, 0.076], [0.008, 0.002, 0.0015], 0.0004, TRIM)
    for s in (-1, 1):
        for k, col in enumerate([TRIM, CANVAS, AMBER, WOOL[1], WOOL[2]]):
            h = [0.15, 0.167, 0.116, 0.183, 0.172][k]
            x = s * (0.291 + k * 0.032)
            block(bar, root, [x, 0.512, h / 2], [0.031, 0.085, h], 0.002, col, "vinyl")
            for a in (0.017, 0.020):
                block(bar, root, [x, 0.469, a], [0.025, 0.001, 0.001], 0.0004, CANVAS)
    for x, y, h, col in [
        (-0.324, 0.359, 0.084, WOOL[1]),
        (-0.252, 0.388, 0.062, WOOL[3]),
        (0.282, 0.379, 0.081, WOOL[2]),
        (0.345, 0.345, 0.05, TRIM),
    ]:
        for dz in (0.003, h + 0.003):
            bar.cylinder([x, y, dz], 0.03, 0.006, (0.46, 0.231, 0.104), "satin")
        bar.cylinder([x, y, h + 0.007], 0.009, 0.006, CANVAS)
        for j in range(21):
            bar.cylinder(
                [x, y, 0.006 + j * (h - 0.006) / 20],
                0.026 + 0.0006 * np.cos(j * 2),
                h * 0.05,
                col,
                "vinyl",
            )
    for j in range(4):
        block(
            bar,
            root,
            [-0.257, 0.255, 0.001 + j * 0.002],
            [0.126, 0.139, 0.002],
            0.0008,
            (0.72, 0.644, 0.536),
        )
    for k, col in enumerate([WOOL[0], WOOL[1], WOOL[2], WOOL[3]]):
        block(
            bar,
            root,
            [-0.257, 0.297 - 0.028 * k, 0.009],
            [0.076, 0.017, 0.0018],
            0.0006,
            col,
            "vinyl",
        )
    for x in (-0.023, 0.023):
        block(bar, root, [x, 0.550, 0.046], [0.004, 0.015, 0.07], 0.001, BLACK)


def fabric(bar, root, k):
    front = k < 2
    s = 2 * (k % 2) - 1
    half = W if front else H

    def order(u, v, z):
        return np.array([u, v, z] if front else [v, u, z])

    # Canvas between mechanical folds. The small weave and surface ripples
    # are material detail. The recorded hinge poses drive the full panels.
    def stripe(r, low, high, tint, offset):
        n = 86
        v = []
        f = []
        for b, z in enumerate(np.linspace(low, high, 12)):
            h = z / SEAM
            for l, u in enumerate(np.linspace(-half + 0.001, half - 0.001, n)):
                phi = u * 132 + k
                ripple = 0.00121 * np.sin(phi + 0.55 * h) + 0.00045 * np.sin(
                    phi * 2.43 - 1.7 * h
                )
                ridge = 0.0009 * np.cos(74 * u + k) * (0.4 + 0.6 * h)
                v.append(order(u, s * (ripple * np.sin(h * np.pi) + offset), z + ridge))
                if b and l:
                    j = b * n + l
                    f.extend([[j - n - 1, j - n, j], [j - n - 1, j, j - 1]])
        bar.mesh(np.asarray(v), np.asarray(f), tint, "vinyl", r, True)

    for m in range(2):
        r = root + str(m)
        stripe(r, -0.0008, SEAM + 0.0008, CANVAS, 0.0014)
        stripe(r, -0.0008, SEAM + 0.0008, (0.72, 0.665, 0.57), -0.0014)
        if m == 1:
            block(
                bar,
                r,
                order(0, 0, SEAM - 0.002),
                order(2 * half, 0.0049, 0.0056),
                0.0019,
                TRIM,
                "vinyl",
            )
            for side in (-1, 1):
                block(
                    bar,
                    r,
                    order(0, side * 0.00245, SEAM - 0.002),
                    order(2 * half - 0.005, 0.0004, 0.0006),
                    0.0002,
                    CANVAS,
                    "vinyl",
                )
        for u in (-half + 0.004, half - 0.004):
            block(
                bar,
                r,
                order(u, s * 0.0017, SEAM / 2),
                order(0.009, 0.002, SEAM + 0.001),
                0.0008,
                (0.65, 0.59, 0.489),
                "vinyl",
            )
    if front:
        # One broad U-shaped strap. Its local centreline follows the
        # three contact pieces of the same passive loop.
        a = np.linspace(0.0, np.pi, 97)
        x = -0.058 * np.cos(a)
        z = -0.054 * np.sin(a) ** 0.74
        y = s * (0.001 + 0.002 * np.sin(2 * a) ** 2)
        spine = np.c_[x, y, z]
        tangent = unit(np.gradient(spine, axis=0))
        side = unit(np.cross(tangent, [0, 1, 0]))
        profile = np.array(
            [
                [-0.006, -0.001],
                [-0.005, 0.0016],
                [0.005, 0.0016],
                [0.006, -0.001],
                [0.005, -0.0016],
                [-0.005, -0.0016],
            ]
        )
        v = (
            spine[:, None, :]
            + profile[:, 0, None] * side[:, None, :]
            + profile[:, 1, None] * np.array([0, 1, 0])
        ).reshape(-1, 3)
        j = np.arange(len(spine) * 6).reshape(-1, 6)[:-1]
        l = np.roll(j, -1, 1).flatten()
        j = j.flatten()
        f = np.vstack((np.c_[j, l, j + 6], np.c_[l, l + 6, j + 6]))
        bar.mesh(v, f, TRIM, "vinyl", root + "_loop", True)
        for e in (-1, 1):
            x = e * 0.058
            block(
                bar,
                root + "1",
                [x, 0.003 * s, SEAM - 0.012],
                [0.016, 0.006, 0.018],
                0.002,
                TRIM,
                "vinyl",
            )
            v, f, _ = tube(
                spine + side * 0.0042 * e + [0, 0.0018 * s, 0], 0.00032, False, 6
            )
            bar.mesh(v, f, CANVAS, "vinyl", root + "_loop", True)
        block(
            bar,
            root + "1",
            [0.094, 0.0028 * s, 0.018],
            [0.037, 0.0016, 0.018],
            0.0007,
            (0.415, 0.176, 0.061),
            "vinyl",
        )
        for x in [0.08, 0.108]:
            block(
                bar,
                root + "1",
                [x, 0.0039 * s, 0.018],
                [0.002, 0.0009, 0.002],
                0.0004,
                AMBER,
                "steel",
            )


def seam(d, m, a, b):
    # Corner gusset bridging adjacent wall edges in world coordinates.
    rows = []
    for k in range(2):
        for t in [0.0, 0.5, 1.0] if not k else [0.5, 1.0]:
            x, y = m.body(SIDES[a] + str(k)).id, m.body(SIDES[b] + str(k)).id
            p = d.xpos[x] + d.xmat[x].reshape(3, 3) @ [
                (2 * b - 5) * (W - 0.001),
                0,
                t * SEAM,
            ]
            q = d.xpos[y] + d.xmat[y].reshape(3, 3) @ [
                0,
                (2 * a - 1) * (H - 0.001),
                t * SEAM,
            ]
            mid = 0.5 * (p + q) + np.array([2 * b - 5, 2 * a - 1, 0]) * 0.0023
            rows.extend([p, mid, q])
    return np.array(rows)


def framing(idx):
    # Rows store time, aim point and the vector to the lens.
    p = np.array(
        [
            [0.0, 0.0, 0.055, 0.175, 0.17, -1.16, 0.99],
            [0.23, 0.0, 0.055, 0.175, 0.17, -1.10, 0.98],
            [1.15, 0.0, -0.081, 0.073, 0.135, -0.093, 0.48],
            [1.74, 0.0, -0.079, 0.079, 0.137, -0.081, 0.453],
            [2.4, 0.0, -0.072, 0.162, 0.159, -0.074, 0.505],
            [2.72, 0.0, -0.058, 0.161, 0.163, -0.078, 0.521],
            [3.68, 0.0, 0.22, 0.165, 0.105, -0.078, 0.535],
            [4.39, 0.0, 0.234, 0.076, 0.087, -0.059, 0.485],
            [4.74, 0.0, 0.229, 0.074, 0.075, -0.065, 0.477],
            [5.9, 0.0, 0.012, 0.12, 0.106, -0.131, 0.936],
            [6.4, 0.0, -0.029, 0.11, 0.108, -0.158, 0.918],
            [7.65, 0.0, -0.18, 0.072, 0.158, -0.091, 0.493],
            [8.22, 0.0, -0.182, 0.075, 0.168, -0.082, 0.451],
            [8.95, 0.0, -0.178, 0.164, 0.163, -0.078, 0.496],
            [9.23, 0.0, -0.164, 0.161, 0.170, -0.074, 0.522],
            [10.19, -0.015, 0.109, 0.16, 0.162, -0.072, 0.527],
            [10.87, -0.016, 0.128, 0.07, 0.13, -0.067, 0.483],
            [11.24, -0.016, 0.139, 0.073, 0.128, -0.082, 0.507],
            [12.0, 0.0, 0.019, 0.047, 0.082, -0.122, 0.971],
        ]
    )
    path = PchipInterpolator(p[:, 0], p[:, 1:])((np.asarray(idx) + 1) / FPS)
    return path[:, :3] + path[:, 3:], path[:, :3]


def camera(stage, view, ratio, idx):
    cam = UsdGeom.Camera.Define(stage, "/World/ReleaseCamera")
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.001, 20.0))
    cam.CreateVerticalApertureAttr(24.0)
    cam.CreateHorizontalApertureAttr(24.0 * ratio)
    poses = {
        "wide": ([0, -1.48, 1.18], [0, 0, 0.22], 45.0),
        "top": ([0, 0.014, 0.982], [0, 0.014, 0.045], 40.0),
        "grip": ([0.161, -0.314, 0.316], [0.083, -0.067, 0.087], 33.0),
    }
    if view == "detail":
        eyes, aim = framing(idx)
        fov = 35.0
    else:
        eye, at, fov = poses[view]
    cam.CreateFocalLengthAttr(12.0 / np.tan(np.deg2rad(fov * 0.5)))
    op = cam.AddTransformOp()
    for j, k in enumerate(idx):
        if view == "detail":
            eye, at = eyes[j], aim[j]
        up = Gf.Vec3d(0, 1, 0) if view in ("top", "detail") else Gf.Vec3d(0, 0, 1)
        if view == "grip":
            lift = np.clip(((int(k) + 1) / FPS - 1.55) / 0.7, 0.0, 1.0)
            delta = np.array([0.0, 0.0, 0.151]) * lift**2 * (3.0 - 2.0 * lift)
            eye, at = poses["grip"][0] + delta, poses["grip"][1] + delta
        op.Set(
            Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*at), up).GetInverse(), j
        )
        if view not in ("detail", "grip"):
            break


def export(file, q, params, idx, view, aspect):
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
    textures(folder)
    bar = Counter(SimpleNamespace(s=stage, folder=folder))
    studio(bar, folder)
    m, (model, art), _ = build(1.0 / params["hz"], params["stiffness"])
    links = {}
    hand_art(stage, m, links, bar, art)
    for i in range(2):
        arm_art(stage, m, links, bar, model, BASE, i)
    roots = (
        ["tote", "front_loop", "back_loop"]
        + [s + str(k) for s in SIDES for k in range(2)]
        + [f"yarn{i}" for i in range(4)]
    )
    for n in roots:
        links[m.body(n).id] = UsdGeom.Xform.Define(
            stage, "/World/" + n
        ).AddTransformOp()
    block(
        bar,
        "/World/tote",
        [0, 0, FLOOR / 2],
        [W * 2, H * 2, FLOOR],
        0.002,
        CANVAS,
        "vinyl",
    )
    for k, s in enumerate(SIDES):
        fabric(bar, "/World/" + s, k)
    rolls = {}
    ends = {}
    for i in range(4):
        name = f"yarn{i}"
        skein(bar, "/World/" + name, i)
        rolls[m.body(name).id] = int(m.joint(name).qposadr[0]) + 7
        ends[i] = [m.body(f"end{i}_{j}").id for j in range(LINKS)]
    d = mj.MjData(m)
    tails = {}
    corners = {}
    faces = []
    for h in range(4):
        for w in range(2):
            j = h * 3 + w
            faces.extend([[j, j + 1, j + 3], [j + 1, j + 4, j + 3]])
    for frame, k in enumerate(idx):
        d.qpos[:] = q[k]
        mj.mj_kinematics(m, d)
        for j, op in links.items():
            r = d.xmat[j].reshape(3, 3)
            p = d.xpos[j]
            if j in rolls:
                adr = rolls[j]
                lo, hi = d.qpos[adr : adr + 2]
                p = p + r[:, 1] * (lo - hi) * 0.5
                r = r @ np.diag([1.0, 1.0 - (lo + hi) / 0.060, 1.0])
            op.Set(matrix(r, p), frame)
        for a, b in ((0, 2), (0, 3), (1, 2), (1, 3)):
            v = seam(d, m, a, b)
            if not frame:
                corners[a, b] = bar.mesh(v, np.array(faces), CANVAS, "vinyl")
            corners[a, b].GetPointsAttr().Set(points(v), frame)
        for i, ids in ends.items():
            geom = m.geom(f"end{i}_{LINKS - 1}")
            tip = d.xpos[ids[-1]] + d.xmat[ids[-1]].reshape(3, 3) @ (2.0 * geom.pos)
            path = np.vstack([d.xpos[ids], tip])
            v, f, n = tube(path, 0.0023, False, 10)
            if not frame:
                tails[i] = bar.mesh(v, f, WOOL[i], "vinyl", smooth=True)
            tails[i].GetPointsAttr().Set(points(v), frame)
            tails[i].GetNormalsAttr().Set(points(n), frame)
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
    q = np.load(folder / "states.npz")["q"]
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    idx = list(range(len(q))) if frames is None else list(frames)
    source = output / (view + ".usdc")
    export(source, q, params, idx, view, width / height)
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
