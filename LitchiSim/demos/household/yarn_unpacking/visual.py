"""OVRTX view of recorded joint, fold, winding and loose-end motion."""

import json
from pathlib import Path
from types import SimpleNamespace

import mujoco as mj
import numpy as np
import trimesh as tm
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation

from demos.food.dough_shaping.visual import arm_art, hand_art, matrix
from demos.food.ice_scooping.visual import bevel, block
from demos.food.lime_slicing.bar import Counter
from demos.food.lime_slicing.citrus import points
from litchisim.render.ovrtx.film import area_light
from litchisim.render.ovrtx.stage import render_usd

from ._surfaces import bind, box_uv, equipment, finishes
from ._table import workroom
from .model import BASE, FLOOR, FPS, LENGTH, LINKS, SEAM, SIDES, H, W, build

CANVAS = (0.32, 0.389, 0.391)
TRIM = (0.035, 0.105, 0.111)
AMBER = (0.882, 0.422, 0.068)
INK = (0.011, 0.018, 0.024)
WOOL = np.array(
    [
        [0.922, 0.765, 0.506],
        [0.585, 0.044, 0.065],
        [0.03, 0.32, 0.358],
        [0.883, 0.293, 0.091],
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


def _strand_uv(path, faces, sides, closed):
    """Develop a tube in the undeformed material frame, splitting both UV seams."""
    edge = np.linalg.norm(np.diff(path, axis=0), axis=1)
    along = np.r_[0.0, edge.cumsum()]
    if closed:
        total = along[-1] + np.linalg.norm(path[-1] - path[0])
        along = np.r_[along, total] * round(total / 0.038) / total
    else:
        along /= 0.038
    row, col = np.divmod(faces, sides)
    for grid, count in ((row, len(path)), (col, sides)):
        wrap = np.ptp(grid, axis=1) > 1
        grid[wrap[:, None] & (grid == 0)] = count
    return np.stack((along[row], col / sides), -1)


def skein(bar, root, i):
    # Wound layers on a round-ended spindle. Each band of courses has a
    # common winding direction, a small phase jitter and a local dye offset.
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
    coords = [[] for _ in groups]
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
            index = rng.integers(4)
            groups[index].append(tm.Trimesh(v, f, process=False))
            coords[index].append(_strand_uv(c, f, 8, True) + 0.173 * (k + 3 * j))
    for group, uv in zip(groups, coords, strict=True):
        mesh = tm.util.concatenate(group)
        surface = bar.mesh(mesh.vertices, mesh.faces, color, "vinyl", root, True)
        bind(bar, surface, f"ply{i}", np.concatenate(uv), corners=True)


def studio(bar, folder):
    root = "/World/Bar"
    desk = bar.box([0.0, 0.0, -0.042], [1.84, 1.26, 0.048], (0.12, 0.061, 0.034), "satin")
    bind(bar, desk, "walnut", box_uv(desk) / [1.12, 0.56], corners=True)
    bar.box([0.0, 0.0, -0.84], [6.0, 6.0, 0.05], (0.21, 0.218, 0.21), "satin")
    bar.box([0, 0.79, 0.60], [4.0, 0.07, 3.0], (0.31, 0.383, 0.36), "vinyl")
    v, f = bevel([0.0, 0.0, -0.009], [0.91, 1.144, 0.018], 0.005)
    tile = bar.mesh(v, f, (0.64, 0.41, 0.173), "satin", root, True)
    bind(bar, tile, "ash", box_uv(tile) / [0.93, 0.469] + 0.5, corners=True)
    workroom(bar)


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
        v = np.asarray(v)
        panel = bar.mesh(v, np.asarray(f), tint, "vinyl", r, True)
        uv = v[:, [0 if front else 1, 2]] / 0.117
        bind(bar, panel, "canvas" if offset > 0 else "lining", uv)

    for m in range(2):
        r = root + str(m)
        stripe(r, -0.0008, SEAM + 0.0008, CANVAS, 0.0014)
        stripe(r, -0.0008, SEAM + 0.0008, (0.38, 0.452, 0.445), -0.0014)
        axes = (0 if front else 1, 2)
        if m == 1:
            rim = block(
                bar,
                r,
                order(0, 0, SEAM - 0.002),
                order(2 * half, 0.0049, 0.0056),
                0.0019,
                TRIM,
                "vinyl",
            )
            bind(bar, rim, "binding", box_uv(rim, axes) / 0.076, corners=True)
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
            tab = block(
                bar,
                r,
                order(u, s * 0.0017, SEAM / 2),
                order(0.009, 0.002, SEAM + 0.001),
                0.0008,
                (0.65, 0.59, 0.489),
                "vinyl",
            )
            bind(bar, tab, "canvas", box_uv(tab, axes) / 0.096, corners=True)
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
        loop = bar.mesh(v, f, TRIM, "vinyl", root + "_loop", True)
        arc = np.r_[0, np.linalg.norm(np.diff(spine, axis=0), axis=1).cumsum()]
        bind(bar, loop, "binding", np.c_[np.repeat(arc, 6), v[:, 0] - np.repeat(x, 6)] / 0.080)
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
    # Track the two carries, with a separate wide shot during the return.
    keyframes = [
        [0, 0, -0.118, 0.063, 0.209, -0.125, 0.512],
        [34, 0, -0.095, 0.065, 0.133, -0.034, 0.379],
        [42, 0, -0.088, 0.074, 0.138, -0.038, 0.354],
        [60, 0, -0.077, 0.195, 0.163, -0.071, 0.313],
        [67, 0, -0.055, 0.198, 0.167, -0.070, 0.321],
        [88, 0, 0.229, 0.190, 0.174, -0.101, 0.369],
        [108, 0, 0.238, 0.068, 0.148, -0.068, 0.374],
        [119, 0, 0.238, 0.062, 0.148, -0.068, 0.382],
        [120, 0, 0.038, 0.158, 0.085, -1.255, 0.540],
        [182, 0, 0.029, 0.151, 0.037, -1.218, 0.525],
        [183, 0, -0.175, 0.066, 0.158, -0.117, 0.408],
        [202, 0, -0.182, 0.063, 0.151, -0.136, 0.380],
        [222, 0, -0.180, 0.185, 0.146, -0.230, 0.329],
        [229, 0, -0.161, 0.190, 0.143, -0.245, 0.336],
        [250, -0.019, 0.118, 0.187, 0.129, -0.251, 0.352],
        [270, -0.020, 0.129, 0.070, 0.115, -0.209, 0.403],
        [281, -0.017, 0.145, 0.064, 0.120, -0.223, 0.458],
        [299, 0, 0.020, 0.050, 0.200, -0.390, 0.699],
    ]
    p = np.array(keyframes)
    path = PchipInterpolator(p[:, 0], p[:, 1:])(idx)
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
        if view == "detail":
            up = Gf.Vec3d(*np.cross(eye - at, [1, 0, 0]))
            # USD uses tenths of a metre for the lens. Cover both grips at f/14.
            cam.CreateFStopAttr(1400.0)
            cam.CreateFocusDistanceAttr().Set(float(np.linalg.norm(eye - at)) - 0.012, j)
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
    finishes(folder)
    bar = Counter(SimpleNamespace(s=stage, folder=folder))
    studio(bar, folder)
    m, (model, art), _ = build(1.0 / params["hz"], params["stiffness"])
    links = {}
    hand_art(stage, m, links, bar, art)
    for i in range(2):
        arm_art(stage, m, links, bar, model, BASE, i)
    equipment(bar, links)
    roots = (
        ["tote", "front_loop", "back_loop"]
        + [s + str(k) for s in SIDES for k in range(2)]
        + [f"yarn{i}" for i in range(4)]
    )
    for n in roots:
        links[m.body(n).id] = UsdGeom.Xform.Define(
            stage, "/World/" + n
        ).AddTransformOp()
    bottom = block(
        bar,
        "/World/tote",
        [0, 0, FLOOR / 2],
        [W * 2, H * 2, FLOOR],
        0.002,
        CANVAS,
        "vinyl",
    )
    bind(bar, bottom, "floorcloth", box_uv(bottom) / [2 * W, 2 * H] + 0.5, corners=True)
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
                bind(bar, tails[i], f"ply{i}", _strand_uv(path, f, 10, False), corners=True)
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
    rig.SetTimeCodesPerSecond(FPS)
    rig.SetFramesPerSecond(FPS)

    key = UsdLux.DistantLight.Define(rig, "/Lighting/Window")
    key.CreateIntensityAttr(940.0)
    key.CreateAngleAttr(26.0)
    key.CreateColorAttr(Gf.Vec3f(1.0, 0.958, 0.918))
    key.AddRotateXYZOp().Set(Gf.Vec3f(32, 32, -8))
    area_light(
        rig, "/Lighting/Return", (1.28, 0.80), (-0.58, -0.75, 0.93),
        (0, 0, 0), 885.0, (0.90, 0.952, 1.0),
    )
    area_light(
        rig, "/Lighting/Strip", (0.85, 0.21), (0.51, 0.37, 0.89),
        (0, 0, 0.09), 850.0, (1.0, 0.875, 0.728),
    )
    UsdLux.DomeLight.Define(rig, "/Lighting/Sky").CreateIntensityAttr(172.0)
    rig.GetRootLayer().Save()
    movie = render_usd(
        source,
        output / view,
        start=0,
        end=len(idx) - 1,
        fps=FPS,
        resolution=(width, height),
        samples=spp,
        denoise=True,
        path_tracing_caches=False,
        texture_streaming=False,
        max_bounces=7,
        environment=lights,
        studio_lights=False,
        python=Path(python) if python else None,
        device=device,
        write_png=False,
    )
    # The shared renderer composes absolute paths during its isolated run.
    # Keep the replay layer relocatable with its sibling scene and light rig.
    layer = Sdf.Layer.FindOrOpen(str(movie.parent / "render.usda"))
    layer.subLayerPaths = ["../" + lights.name, "../" + source.name]
    layer.Save()
    return movie
