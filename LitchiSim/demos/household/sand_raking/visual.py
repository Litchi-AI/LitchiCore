"""OVRTX replay of the measured sand surface and free rake."""

from pathlib import Path

import mujoco as mj
import numpy as np
import trimesh as tm
from litchisim.engine.robot.panda_grasp import coupled_pose
from litchisim.render.ovrtx.stage import render_usd
from litchisim.render.ovrtx.workshop import ROOT, Workshop, matrix, verts
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux
from scipy.ndimage import gaussian_filter
from scipy.spatial.transform import Rotation

from litchisim.engine.backend.custom.granular_bed import UNIT

from ...food.lime_slicing.citrus import surface
from .finishes import cut_uv, hardware, paint, quartz, round_uv, timber
from .model import BASE, FLOOR, FPS, RADIUS, SHANK, STONES, TEETH, TOOL, TOP, build
from .room import furnish
from .station import DX, SIZE

# First frame of the low shot, while the raised rake moves to the second pass.
CUT = 79


def sand(env, r, indices, folder, rng):
    # A continuous vertex grid follows the conservative integer volume field.
    y, x = (np.indices((SIZE, SIZE)) - (SIZE - 1) * 0.5) * DX
    ii = np.arange(SIZE * SIZE).reshape(SIZE, SIZE)[:-1, :-1].ravel()
    faces = np.vstack(
        [np.c_[ii, ii + 1, ii + SIZE], np.c_[ii + SIZE, ii + 1, ii + SIZE + 1]]
    )
    uv = np.column_stack((x.ravel(), y.ravel())) / (DX * SIZE) + 0.5
    faces = faces[
        (
            np.linalg.norm(uv[faces].mean(1) - 0.5, axis=1)
            < (RADIUS + 0.0017) / (SIZE * DX)
        )
    ]
    high = rng.normal(0.0, 1.0, (1024, 1024))
    mat = quartz(env.s, folder, high)
    grains = rng.normal(0.0, 0.000036, x.shape)
    mesh = None
    for i, k in enumerate(indices):
        field = r["height"][k]
        h = np.where(field < 0, TOP, FLOOR + field * UNIT)
        z = gaussian_filter(h, 0.36) + grains
        v = np.column_stack((x.ravel(), y.ravel(), z.ravel()))
        if mesh is None:
            mesh = surface(env.s, "/World/Bed", v, faces, mat, uv)
        gy, gx = np.gradient(z, DX)
        normals = np.stack((-gx, -gy, np.ones_like(z)), -1).reshape(-1, 3)
        normals /= np.linalg.norm(normals, axis=1)[:, None]
        mesh.GetPointsAttr().Set(verts(v), i)
        mesh.GetNormalsAttr().Set(verts(normals), i)


def ring(env, r, z, tint, section):
    hoop = tm.creation.torus(r, section, major_sections=128, minor_sections=10)
    finish = "metal" if section < 0.001 else ""
    env.mesh(hoop.vertices + [0.0, 0.0, z], hoop.faces, tint, finish, smooth=True)


def ornaments(env):
    a, b, r = STONES[0]
    slate = (0.098, 0.122, 0.132)
    # A stack of weathered basalt pebbles.
    sizes = [
        (0, 0, 1, 16, 14, 6),
        (1, -1, 9, 12, 11, 5),
        (-1, 0, 15, 8, 8, 4),
        (0, 0, 21, 5, 5, 3),
    ]
    for j, (p, q, z, l, w, h) in enumerate(sizes):
        pebble = tm.creation.icosphere(subdivisions=3, radius=1.0)
        v = pebble.vertices.copy()
        v *= 1.0 + 0.039 * np.sin(4 * v[:, 0] + 2 * v[:, 1] + 6 * v[:, 2])[:, None]
        v = v @ [[l, 1.0, 0.0], [0.0, w, 0.0], [1.0, 0.0, h]]
        env.mesh(
            v * 0.001 + [a + p * 0.001, b + q * 0.001, TOP + z * 0.001],
            pebble.faces,
            tuple(c + j * 0.02 for c in slate),
            "",
            smooth=True,
        )
    a, b, r = STONES[1]
    wood = (0.41, 0.147, 0.047)
    # Six cedar posts under a dark tiled roof.
    for height, rad, thick, color in (
        (0.002, 0.014, 0.008, slate),
        (0.007, 0.0124, 0.002, wood),
        (0.013, 0.0086, 0.011, (0.84, 0.51, 0.16)),
        (0.019, 0.013, 0.002, slate),
    ):
        env.disk([a, b, TOP + height], rad, thick, color, "", n=6)
    for theta in np.arange(6) * np.pi / 3:
        env.disk(
            [a + 0.010 * np.cos(theta), b + 0.010 * np.sin(theta), TOP + 0.013],
            0.00095,
            0.012,
            wood,
            "",
            n=8,
        )
    for i in range(5):
        env.disk(
            [a, b, TOP + 0.020 + 0.0018 * i], 0.016 - 0.0026 * i, 0.002, slate, "", n=6
        )
    env.disk([a, b, TOP + 0.029], 0.0014, 0.006, (0.41, 0.23, 0.065), "metal")


def workshop(env, m, folder, r, idx):
    rng = np.random.default_rng(6)
    env.parent = ROOT
    walnut = timber(env.s, folder, "walnut", (133, 101, 77), 36)
    desk = tm.creation.box(extents=[2.12, 1.45, 0.05])
    v = desk.vertices + [0, 0.08, -0.025]
    paint(env, desk, v, walnut, cut_uv(v, desk.faces, (0.64, 0.32)))
    furnish(env, walnut, folder)
    color = (0.047, 0.021, 0.012)
    env.disk([0.0, 0.0, 0.002], RADIUS + 0.003, 0.004, color, "", n=128)
    rim = tm.creation.annulus(
        r_min=RADIUS, r_max=RADIUS + 0.004, height=0.020, sections=128
    )
    lacquer = timber(env.s, folder, "lacquer", (92, 52, 34), 21)
    uv = round_uv(rim.vertices, rim.faces, RADIUS, (0.32, 0.12))
    paint(env, rim, rim.vertices + [0, 0, 0.012], lacquer, uv)
    ring(env, RADIUS + 0.002, 0.0215, (0.079, 0.041, 0.019), 0.002)
    ring(env, RADIUS + 0.004, 0.014, (0.45, 0.26, 0.096), 0.00055)
    ornaments(env)
    sand(env, r, idx, folder, rng)
    env.group(m, "rake")
    beech = timber(env.s, folder, "beech", (194, 130, 67), 84)
    scale = (0.138, 0.069)
    shaft = tm.creation.box(extents=[0.106, 0.015, 0.015])
    sphere = tm.creation.icosphere(subdivisions=2, radius=0.002)
    grip = tm.convex.convex_hull(
        np.vstack([sphere.vertices + p for p in shaft.vertices])
    )
    uv = cut_uv(grip.vertices, grip.faces, scale)
    paint(env, grip, grip.vertices @ SHANK.T, beech, uv)
    axis = SHANK @ Rotation.from_euler("y", np.pi / 2).as_matrix()
    for p, w, h, col, finish in (
        (-0.080, 0.004, 0.072, None, ""),
        (-0.058, 0.0043, 0.006, (0.17, 0.066, 0.023), ""),
        (-0.063, 0.0042, 0.0011, (0.53, 0.315, 0.108), "metal"),
    ):
        stem = tm.creation.cylinder(radius=w, height=h, sections=24)
        v = stem.vertices @ axis.T + SHANK @ [p, 0.0, 0.0]
        if col is None:
            uv = cut_uv(stem.vertices[:, [2, 0, 1]], stem.faces, scale)
            paint(env, stem, v, beech, uv)
        else:
            env.mesh(v, stem.faces, col, finish)
    head = tm.creation.box(extents=[0.0076, 0.044, 0.0074])
    uv = cut_uv(head.vertices[:, [1, 0, 2]], head.faces, scale, (0.3, 0.25))
    paint(env, head, head.vertices - TOOL + [0, 0, 0.012], beech, uv)
    for y in TEETH:
        comb = tm.creation.capsule(radius=0.0015, height=0.007, count=[10, 12])
        uv = cut_uv(comb.vertices[:, [2, 0, 1]], comb.faces, scale, (0.4 + y * 9, 0.7))
        paint(env, comb, comb.vertices - TOOL + [0, y, 0.005], beech, uv, True)
    env.flush()
    hardware(env, folder)


def camera(s, view, aspect, idx):
    cam = UsdGeom.Camera.Define(s, "/World/ReleaseCamera")
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.003, 30.0))
    cam.CreateHorizontalApertureAttr(24.0 * aspect)
    cam.CreateVerticalApertureAttr(24.0)
    cam.CreateFocalLengthAttr(40.0)
    op = cam.AddTransformOp()
    poses = {
        "hands": ((-0.046, -0.205, 0.445), (0.01, 0.002, 0.017)),
        "overview": ((0.43, -1.02, 0.95), (0.0, 0.18, 0.235)),
        "close": ((0.010, -0.192, 0.195), (0.047, 0.005, 0.023)),
        # Below the crosspiece and clear of the lantern through the second pass.
        "low": ((0.206, -0.210, 0.086), (0.060, -0.015, 0.030)),
    }
    for i, k in enumerate(idx):
        shot = view
        if view == "film":
            shot = "hands" if k < CUT else "low"
            # Lens units are tenths of a metre on this stage. Match the entrance
            # pupil of a 40 mm lens at f/14.5 and focus on the tines.
            cam.CreateFStopAttr(1450.0)
            focus = 0.47 if shot == "hands" else 0.25
            cam.CreateFocusDistanceAttr().Set(focus, i)
        eye, target = poses[shot]
        op.Set(
            Gf.Matrix4d()
            .SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*target), Gf.Vec3d(0.0, 0.0, 1.0))
            .GetInverse(),
            i,
        )


def lighting(path):
    """Light across the ridges, with a broad sky fill for the hand."""
    scene = Usd.Stage.CreateNew(str(path))
    light = UsdLux.DistantLight.Define(scene, "/Afternoon")
    light.CreateIntensityAttr(1770.0)
    light.CreateAngleAttr(12.5)
    light.CreateColorAttr(Gf.Vec3f(1.0, 0.922, 0.824))
    UsdGeom.Xformable(light).AddRotateXYZOp().Set(Gf.Vec3f(-69.0, -10.0, 36.0))
    fill = UsdLux.DomeLight.Define(scene, "/Sky")
    fill.CreateIntensityAttr(202.0)
    fill.CreateColorAttr(Gf.Vec3f(0.81, 0.894, 1.0))
    bounce = UsdLux.RectLight.Define(scene, "/PaperBounce")
    bounce.CreateWidthAttr(0.76)
    bounce.CreateHeightAttr(0.56)
    bounce.CreateIntensityAttr(820.0)
    bounce.CreateColorAttr(Gf.Vec3f(1.0, 0.956, 0.889))
    xf = UsdGeom.Xformable(bounce)
    xf.AddTransformOp().Set(
        Gf.Matrix4d().SetLookAt(
            Gf.Vec3d(0.42, -0.62, 0.38), Gf.Vec3d(0.0), Gf.Vec3d(0, 0, 1)
        ).GetInverse()
    )
    edge = UsdLux.RectLight.Define(scene, "/WindowReturn")
    edge.CreateWidthAttr(0.48)
    edge.CreateHeightAttr(0.86)
    edge.CreateIntensityAttr(440.0)
    edge.CreateColorAttr(Gf.Vec3f(0.84, 0.918, 1.0))
    UsdGeom.Xformable(edge).AddTransformOp().Set(
        Gf.Matrix4d().SetLookAt(
            Gf.Vec3d(0.77, 0.34, 0.55), Gf.Vec3d(0, 0.14, 0), Gf.Vec3d(0, 0, 1)
        ).GetInverse()
    )
    # Daylight on the courtyard only. The panel faces away from the room.
    yard = UsdLux.RectLight.Define(scene, "/Courtyard")
    yard.CreateWidthAttr(5.0)
    yard.CreateHeightAttr(1.4)
    yard.CreateIntensityAttr(2600.0)
    yard.CreateColorAttr(Gf.Vec3f(0.95, 0.97, 1.0))
    UsdGeom.Xformable(yard).AddTransformOp().Set(
        Gf.Matrix4d().SetLookAt(
            Gf.Vec3d(-1.6, 1.3, 2.2), Gf.Vec3d(-1.6, 2.9, 0), Gf.Vec3d(0, 0, 1)
        ).GetInverse()
    )
    scene.GetRootLayer().Save()


def export(file, r, indices, view, aspect):
    env = Workshop(file, len(indices))
    m, (model, art), _ = build()
    env.pair(m, model, art, [BASE])
    folder = file.with_name(file.stem + "_maps")
    folder.mkdir(exist_ok=True)
    workshop(env, m, folder, r, indices)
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
    layer = output / (view + "_light.usda")
    lighting(layer)
    video = render_usd(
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
        max_bounces=5,
        environment=layer,
        studio_lights=False,
        python=Path(python) if python else None,
        device=device,
        write_png=frames is not None,
    )
    # Keep the worker composition portable with its sibling light and map files.
    composition = Sdf.Layer.FindOrOpen(str(output / view / "render.usda"))
    composition.subLayerPaths = [f"../{layer.name}", f"../{source.name}"]
    composition.Save()
    return video
