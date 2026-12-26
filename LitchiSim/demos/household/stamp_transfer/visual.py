"""OVRTX playback of the free wooden stamp, measured pressure print and right hand."""

from pathlib import Path

import mujoco as mj
import numpy as np
import trimesh as tm
from PIL import Image
from pxr import Gf, UsdGeom, Vt
from scipy.ndimage import gaussian_filter
from scipy.spatial.transform import Rotation

from demos.food.lime_slicing.citrus import material, surface
from litchisim.engine.robot.panda_grasp import coupled_pose
from litchisim.render.ovrtx.ego_camera import ego_camera
from litchisim.render.ovrtx.stage import render_usd
from litchisim.render.ovrtx.workshop import ROOT, Workshop, matrix

from .model import (
    ANGLE,
    BASE,
    COLS,
    HALF,
    LEAF,
    MOTIF,
    PAD,
    PADROT,
    RACK,
    ROWS,
    YAW,
    build,
)
from .motion import FPS

MID = (0.36, 0.163, 0.062)
EDGE = (0.153, 0.05, 0.023)
RED = (0.32, 0.009, 0.018)


def bake(s, folder, name, data, rough=0.55):
    Image.fromarray(np.uint8(np.clip(data, 0, 255))).save(folder / (name + ".png"))
    return material(s, folder, name, rough, normal=False)


def quad(s, name, p, w, h, mat, uv=None):
    v = np.array([[-w, -h, 0], [w, -h, 0], [w, h, 0], [-w, h, 0]]) * 0.5 + p
    f = np.array([[0, 1, 2], [2, 3, 0]])
    if uv is None:
        uv = np.array([[0, 0], [1, 0], [1, 1], [0, 1]])
    return surface(s, name, v, f, mat, uv)


def stock(s, folder, r, indices):
    # Group identical frames in one atlas. Only the recorded ink grid
    # affects the impression, including location and successive deposits.
    images = r["image"][indices]
    keys, first, inv = np.unique(
        images.sum((1, 2)), return_index=True, return_inverse=True
    )
    q = int(np.ceil(np.sqrt(len(keys))))
    scale = min(5, 8000 // (q * ROWS))
    w, h = COLS * scale, ROWS * scale
    rng = np.random.default_rng(91)
    fiber = rng.normal(0, 1.0, (h, w, 1)).astype("f")
    base = np.array([227, 183, 155], dtype="f") + 2.1 * fiber
    atlas = np.empty((h * q, w * q, 3), dtype="uint8")
    atlas.fill(240)
    for i, k in enumerate(first):
        density = np.asarray(
            Image.fromarray(images[k][::-1]).resize((w, h), Image.Resampling.BICUBIC)
        )
        pigment = np.maximum(0.0, gaussian_filter(density, 0.23 * scale))
        alpha = 1.0 - np.exp(
            -112.0 * pigment[:, :, None] * np.maximum(0.08, 1.0 + 0.31 * fiber)
        )
        y, x = divmod(i, q)
        atlas[y * h : (y + 1) * h, x * w : (x + 1) * w] = np.clip(
            base * (1.0 - alpha) + [138.0, 15.0, 32.0] * alpha, 0, 255
        )
    sheet = bake(s, folder, "vellum", atlas, 0.77)
    plane = veneer(
        s, "Sheet", LEAF + [0.0, 0.0, 0.000031], COLS / 1000, ROWS / 1000, YAW, sheet
    )
    st = UsdGeom.PrimvarsAPI(plane.GetPrim()).GetPrimvar("st")
    for i, k in enumerate(inv):
        y, x = divmod(k, q)
        uv = (
            np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]) + [x, q - 1 - y]
        ) / q
        st.Set(Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(uv, "f")), i)


def block(s, name, center, dims, mat, seed):
    # Slightly rounded edges and independent grain on the three face pairs.
    r = min(0.00145, min(dims) * 0.16)
    sphere = tm.creation.icosphere(subdivisions=2, radius=r)
    pts = np.vstack(
        [
            sphere.vertices + (np.array(a) * 2 - 1) * (np.array(dims) / 2.0 - r)
            for a in np.ndindex(2, 2, 2)
        ]
    )
    obj = tm.convex.convex_hull(pts)
    v = obj.vertices
    p = v[obj.faces]
    side = np.abs(obj.face_normals).argmax(1)
    uv = p[:, :, :2].copy()
    uv[side == 0] = p[side == 0][:, :, [1, 2]]
    uv[side == 1] = p[side == 1][:, :, [0, 2]]
    surface(s, name, v + center, obj.faces, mat, (uv / 0.084 + seed * 0.1747))


def motif(env, pos, rad, count, color):
    for angle in np.arange(count) * 2.0 * np.pi / count:
        shape = tm.creation.icosphere(subdivisions=2, radius=rad)
        p = shape.vertices * [0.40, 0.19, 0.012] + [0.63 * rad, 0.0, 0.0]
        env.mesh(
            p @ Rotation.from_euler("z", angle).as_matrix().T + pos,
            shape.faces,
            color,
            "",
        )
    env.disk(pos, rad * 0.20, 0.00021, color, "")


def spin(obj, cen, angle):
    mat = np.eye(4)
    mat[:3, :3] = Rotation.from_euler("z", angle).as_matrix()
    mat[:3, 3] = cen
    UsdGeom.Xformable(obj).AddTransformOp().Set(Gf.Matrix4d(mat.T.tolist()))


def cuboid(s, mat, k, ctr, size, yaw=0, seed=7):
    path = "/World/" + k
    block(s, path, np.zeros(3), size, mat, seed)
    spin(s.GetPrimAtPath(path), ctr, yaw)


def veneer(s, name, center, w, h, angle, mat):
    plane = quad(s, ROOT + "/" + name, np.zeros(3), w, h, mat)
    spin(plane.GetPrim(), center, angle)
    return plane


def grain_material(s, folder, name, rgb, amount=1.0, rough=0.71):
    rng = np.random.default_rng(len(name) * 18 + 711)
    a = rng.normal(0.0, 1.0, (384, 384))
    grain = a * 3.2 + gaussian_filter(a, (0.75, 12)) * 19
    return bake(s, folder, name, np.array(rgb) + grain[:, :, None] * amount, rough)


def stamps(env, m, wood, base, rubber):
    s = env.s
    cuboid(s, wood, "Tray", [0, 0, 0.0035], [0.17, 0.23, 0.007])
    for name in ["front", "back", "rail0", "rail1"]:
        g = m.geom(name)
        cuboid(s, base, name, g.pos, 2 * g.size)
    for i, (x, y, w, h, z, rot) in enumerate(RACK):
        angle = np.deg2rad(rot)
        ctr = np.array([x, y, 7 + z * 0.5]) / 1000
        cuboid(s, wood, "Block%d" % i, ctr, np.array([w, h, z]) / 1000, angle, i)
        cuboid(
            s,
            rubber,
            "Band%d" % i,
            ctr + [0, 0, (3.5 - 0.5 * z) / 1000],
            [(w + 0.22) / 1000, (h + 0.22) / 1000, 0.0031],
            angle,
        )
        # Small stamped designs printed into the grain of each spare's top face.
        pos = ctr + [0, 0, z / 2000 + 0.000066]
        side = min(w, h) * 0.00039
        color = [
            (0.425, 0.045, 0.054),
            (0.40, 0.13, 0.043),
            (0.105, 0.22, 0.11),
            (0.40, 0.075, 0.14),
            (0.23, 0.065, 0.03),
        ][i % 5]
        c, sn = np.cos(angle), np.sin(angle)

        def ellipse(x, y, a, b, t, ink, dz=0.0):
            shape = tm.creation.icosphere(subdivisions=2, radius=1)
            pts = shape.vertices * [a * side, b * side, 0.000052]
            pts = (
                pts @ Rotation.from_euler("z", angle + t).as_matrix().T
                + pos
                + [(x * c - y * sn) * side, (y * c + x * sn) * side, dz]
            )
            env.mesh(pts, shape.faces, ink, "")

        if i % 4 == 0:
            for k in (-0.27, 0.27):
                ellipse(k, -0.12, 0.33, 0.34, 0, color)
                ellipse(k - 0.07, 0.01, 0.078, 0.078, 0, (0.78, 0.49, 0.22), 0.00009)
                ellipse(k * 0.64, 0.35, 0.041, 0.38, k * 1.43, (0.168, 0.18, 0.062))
            ellipse(0.19, 0.69, 0.32, 0.109, -0.25, (0.057, 0.203, 0.08))
        elif i % 4 == 1:
            motif(env, pos, 0.79 * side, 4 + (i // 4) % 5, color)
            ellipse(0, -0.64, 0.075, 0.22, 0.38, (0.17, 0.22, 0.069))
        elif i % 4 == 2:
            ellipse(0.0, 0.0, 0.59, 0.53, 0, color)
            for k in (-1, 1):
                ellipse(k * 0.37, 0.48, 0.18, 0.30, -k * 0.46, color)
                ellipse(k * 0.236, 0.054, 0.201, 0.201, 0, (0.69, 0.49, 0.26), 0.00009)
                ellipse(
                    k * 0.236, 0.054, 0.075, 0.075, 0, (0.03, 0.016, 0.009), 0.00018
                )
            ellipse(0, -0.147, 0.116, 0.077, 0, (0.117, 0.031, 0.01), 0.00013)
        else:
            for k in (-1, 1):
                ellipse(k * 0.371, 0.217, 0.242, 0.52, -k * 0.63, color)
                ellipse(k * 0.331, -0.25, 0.231, 0.347, k * 0.61, color)
                ellipse(k * 0.438, 0.273, 0.12, 0.154, 0, (0.71, 0.36, 0.27), 0.00011)
            ellipse(0, 0, 0.079, 0.47, 0, (0.107, 0.024, 0.021))


def set_up(env, m, file, r, idx):
    s = env.s
    folder = file.with_name(file.stem + "_maps")
    folder.mkdir(exist_ok=True)
    rng = np.random.default_rng(179)
    y, x = np.mgrid[:512, :512]
    grains = gaussian_filter(rng.normal(size=x.shape), (1.0, 13.0)) * 35.0
    rings = np.sin(0.48 * y + 0.51 * grains + np.sin(0.04 * x))
    grain = 5.0 * grains + 3.0 * rings + rng.normal(size=x.shape) * 2.5
    beech = bake(s, folder, "beech", np.array([216, 164, 104]) + grain[:, :, None])
    env.parent = ROOT
    env.box([0.0, 0.0, -0.026], [2.42, 1.53, 0.052], MID, "")
    noise = rng.normal(0, 3.3, (768, 1024, 1))
    oak = bake(s, folder, "tabletop", np.array([205, 151, 82]) + noise, 0.74)
    quad(s, "/World/Desk", [0.0, 0.0, 0.000012], 2.42, 1.53, oak)
    env.box([0.0, 0.817, 0.56], [3.55, 0.056, 1.72], (0.50, 0.34, 0.19), "")
    env.box([-1.12, 0.12, 0.54], [0.056, 2.2, 1.6], (0.42, 0.29, 0.18), "")
    base = grain_material(s, folder, "card", [189, 145, 78])
    rubber = grain_material(s, folder, "rubber", [135, 30, 32])
    black = grain_material(s, folder, "bakelite", [45, 34, 31], 0.32, 0.5)
    pink = grain_material(s, folder, "edge", [226, 182, 155], 0.53)
    stamps(env, m, beech, base, rubber)
    # Loose block, with the relief protruding below the rubber cushion.
    env.group(m, "stamp")
    block(s, env.parent + "/Carved", [0.0, 0.0, 0.007 + HALF[2]], 2.0 * HALF, beech, 2)
    motif(env, [0.0, 0.0, 0.06307], 0.012, 6, RED)
    env.box([0.0, 0.0, 0.0057], [0.046, 0.026, 0.0026], (0.13, 0.04, 0.024), "rubber")
    env.box([0.0, 0.0, 0.0095], [0.0482, 0.0282, 0.0014], EDGE, "")
    for j, (u, v) in enumerate(MOTIF):
        if j == 6:
            g = tm.creation.icosphere(subdivisions=2, radius=0.0034)
            points = g.vertices + [0.0, 0.0, 0.0034]
        else:
            g = tm.creation.capsule(height=0.0054, radius=0.0025, count=[10, 12])
            basis = Rotation.from_euler("ZY", [ANGLE[j], np.pi / 2]).as_matrix()
            points = (g.vertices - g.bounds.mean(0)) @ basis.T + [u, v, 0.0025]
        env.mesh(points, g.faces, (0.35, 0.068, 0.044), "rubber", smooth=True)
    env.parent = ROOT
    cuboid(s, black, "Case", PAD - [0.0, 0.0, 0.008], [0.061, 0.060, 0.01], PADROT)
    cuboid(s, rubber, "Foam", PAD - [0, 0, 0.0017], [0.055, 0.054, 0.0034], PADROT)
    felt = grain_material(s, folder, "felt", [146, 16, 39], 2.0, 0.85)
    veneer(s, "Felt", PAD + [0, 0, 0.000022], 0.054, 0.053, PADROT, felt)
    for k in range(6):
        cuboid(
            s,
            base if k == 0 else pink,
            "Leaf%d" % k,
            LEAF - [0, 0, (5.5 - k) * 0.00083],
            [
                COLS * 0.001 + 0.00012 * (5 - k),
                ROWS * 0.001 + 0.00012 * (5 - k),
                0.00082,
            ],
            YAW + 0.0018 * k - 0.009,
        )
    stock(s, folder, r, idx)
    env.flush()


def camera(s, view, aspect, idx):
    if view == "ego":
        return ego_camera(s, __file__, aspect, idx)
    cam = UsdGeom.Camera.Define(s, "/World/ReleaseCamera")
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.003, 30.0))
    cam.CreateHorizontalApertureAttr(24.0 * aspect)
    cam.CreateVerticalApertureAttr(24.0)
    cam.CreateFocalLengthAttr(40.0)
    op = cam.AddTransformOp()
    for i, k in enumerate(idx):
        t = k / FPS
        eye, target = (0.038, -0.526, 0.737), (0.028, 0.002, 0.045)
        if view == "hands" and t < 0.84:
            eye, target = (0.481, -1.30, 1.054), (0.0, 0.195, 0.293)
        elif view == "close" or view == "hands":
            if t < 1.96:
                eye, target = (0.175, -0.31, 0.185), (0.0, -0.050, 0.051)
            elif 2.79 <= t < 4.52:
                eye, target = (-0.308, -0.251, 0.145), (-0.148, -0.052, 0.044)
            elif 5.9 <= t < 8.1:
                eye, target = (0.279, -0.25, 0.28), (0.194, -0.03, 0.033)
            elif 8.5 <= t < 9.62:
                eye, target = (-0.157, -0.318, 0.22), (0.0, -0.035, 0.058)
            elif t >= 9.62:
                eye, target = (0.232, -0.125, 0.171), (0.194, -0.03, 0.005)
        op.Set(
            Gf.Matrix4d()
            .SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*target), Gf.Vec3d(0.0, 0.0, 1.0))
            .GetInverse(),
            i,
        )


def export(file, r, indices, view, aspect):
    env = Workshop(file, len(indices))
    m, (model, art), _ = build()
    env.pair(m, model, art, [BASE])
    set_up(env, m, file, r, indices)
    camera(env.s, view, aspect, indices)
    d = mj.MjData(m)
    for i, k in enumerate(indices):
        coupled_pose(m, d, r["q"][k], r["v"][k])
        for j, op in env.links.items():
            op.Set(matrix(d.xmat[j], d.xpos[j]), i)
    env.s.GetRootLayer().Save()


def shoot(
    r,
    output,
    *,
    python,
    view="hands",
    frames=None,
    spp=12,
    width=1280,
    height=720,
    device="cuda:0",
):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    idx = list(range(len(r["q"]))) if frames is None else frames
    source = output / (view + ".usdc")
    export(source, r, idx, view, width / height)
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
        python=Path(python) if python else None,
        device=device,
        write_png=frames is not None,
    )
