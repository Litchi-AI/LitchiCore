"""Calibrated E222 work surfaces, stock and off-axis zoom for the packing shot."""

import shutil
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade
from scipy.spatial import Delaunay
from scipy.spatial.transform import Rotation

from .reconstruct import OUTLINES, PLANES, framing

# Pose and horizontal field of view use the simulated shirt and insert for
# scale. Source frames are 960 x 720 with +Y down, USD cameras look along -Z.
EYE = np.array([-0.1503884, -1.8395901, 2.9993694])
AIM = np.array([0.1036710, 0.0209725, 0.0])
ROLL = 0.0468535
FOCAL = 2726.54599


def basis():
    z = EYE - AIM
    z /= np.linalg.norm(z)
    x = np.cross([0, 0, 1], z)
    x /= np.linalg.norm(x)
    return (
        np.column_stack([x, np.cross(z, x), z])
        @ Rotation.from_euler("z", ROLL).as_matrix()
    )


def unproject(points, height):
    p = (np.asarray(points) - [480, 360]) * [1, -1] / FOCAL
    ray = np.c_[p, -np.ones(len(p))] @ basis().T
    return EYE + ray * ((height - EYE[2]) / ray[:, 2])[:, None]


def camera(stage, frames, aspect):
    lens = UsdGeom.Camera.Define(stage, "/World/ReleaseCamera")
    lens.CreateClippingRangeAttr(Gf.Vec2f(0.004, 50.0))
    lens.CreateHorizontalApertureAttr(24 * aspect)
    lens.CreateVerticalApertureAttr(24.0)
    mat = np.eye(4)
    mat[:3, :3] = basis()
    mat[:3, 3] = EYE
    lens.AddTransformOp().Set(Gf.Matrix4d(mat.T.tolist()))
    focal = lens.CreateFocalLengthAttr()
    horizontal = lens.CreateHorizontalApertureOffsetAttr()
    vertical = lens.CreateVerticalApertureOffsetAttr()
    for i, (scale, x, y) in enumerate(framing(frames)):
        focal.Set(float(FOCAL * scale / 30), i)
        horizontal.Set(float(-((scale - 1) * 480 + x) / 30), i)
        vertical.Set(float(((scale - 1) * 360 + y) / 30), i)


def rig(path):
    stage = Usd.Stage.CreateNew(str(path))
    dome = UsdLux.DomeLight.Define(stage, "/Light/Ambient")
    dome.CreateIntensityAttr(360.0)
    dome.CreateColorAttr(Gf.Vec3f(0.965, 1.0, 1.0))
    for label, power, angles in [
        ("Window", 385.0, (-19.0, 28.0, 12.0)),
        ("Bounce", 132.0, (22.0, -31.0, -25.0)),
    ]:
        lamp = UsdLux.DistantLight.Define(stage, "/Light/" + label)
        lamp.CreateIntensityAttr(power)
        lamp.CreateAngleAttr(36)
        lamp.AddRotateXYZOp().Set(Gf.Vec3f(*angles))
    stage.GetRootLayer().Save()


def surface(scene, source, name, xyz, f, uv, roughness=0.84):
    """Attach one local atlas to each object, independent of the render camera."""
    # Studio caches materials by (color, type). Use one cache entry per atlas.
    color = (0.39, 0.22, 0.03 * tuple(PLANES | OUTLINES).index(name))
    geom = scene.mesh(xyz, np.ascontiguousarray(f), color, "jersey", uv=uv, smooth=True)
    mat = scene.material(color, "jersey")
    target = scene.texture.with_name(name + ".png")
    if (source / target.name).resolve() != target.resolve():
        shutil.copyfile(source / target.name, target)
    tex = UsdShade.Shader.Get(scene.s, mat.GetPath().AppendChild("knit"))
    tex.GetInput("file").Set(Sdf.AssetPath("./" + target.name))
    shader = UsdShade.Shader.Get(scene.s, mat.GetPath().AppendChild("surface"))
    shader.GetInput("roughness").Set(roughness)
    return geom


def item(scene, source, name, top, relief, base, side):
    """Tessellate a traced boundary and close it with independent edge bands."""
    from PIL import Image, ImageDraw

    outline = np.array(OUTLINES[name])
    lo, hi = outline.min(axis=0), outline.max(axis=0)
    mask = Image.new("L", tuple(int(a) for a in hi - lo + 1))
    ImageDraw.Draw(mask).polygon([tuple(xy) for xy in outline - lo], fill=1)

    def inside(points):
        u, v = np.rint(points - lo).astype(int).T
        return np.asarray(mask)[v, u] > 0

    edges = []
    for a, b in zip(outline, np.roll(outline, -1, axis=0)):
        edges.append(
            np.linspace(a, b, int(np.linalg.norm(b - a) / 5) + 1, endpoint=False)
        )
    edges = np.concatenate(edges)
    grid = np.mgrid[lo[0] + 2 : hi[0] : 5, lo[1] + 2 : hi[1] : 5].reshape(2, -1).T
    grid = grid[inside(grid)]
    points = np.vstack([edges, grid])
    uv = (points - lo) / (hi - lo)
    u, v = uv.T
    faces = Delaunay(points).simplices
    faces = faces[inside(points[faces].mean(axis=1))]
    faces = faces[np.ptp(points[faces], axis=1).max(axis=1) < 30]
    ripples = np.sin(36 * u + 7 * v) * np.sin(13 * v + 10 * u) * 0.37 + 0.18 * np.cos(
        31 * v + u * 18
    )
    depth = top + relief * (ripples - 0.6)
    verts = unproject(points, depth)
    surface(
        scene,
        source,
        name,
        verts,
        faces[:, ::-1],
        uv * [1, -1] + [0, 1],
        0.49 if name == "sacks" else 0.84,
    )
    rim = verts[: len(edges)]
    foot = rim.copy()
    foot[:, 2] = base
    i = np.arange(len(edges))
    j = np.roll(i, -1)
    k = len(i)
    faces = np.vstack([np.c_[i, j, j + k], np.c_[i, j + k, i + k]])
    scene.mesh(np.vstack([rim, foot]), faces, side, "fabric")


def room(scene, source):
    source = Path(source)
    # The cloth contact plane is z=0. All stock within its swept area
    # terminates just below it. The frame, rear platform and bases stay fixed.
    from ..visual import BLACK, STEEL
    from .motion import BASE

    for name, (left, top, right, bottom) in PLANES.items():
        z = -0.005 if name == "stone" else -0.004
        u, v = np.meshgrid(np.linspace(0, 1, 41), np.linspace(0, 1, 25))
        x = left + u * (right - left)
        edge = 315 - 101 * u if name == "mint" else top
        y = edge + v * (bottom - edge)
        points = np.c_[x.ravel(), y.ravel()]
        uv = (points - [left, top]) / [right - left, bottom - top]
        idx = np.arange(x.size).reshape(x.shape)[:-1, :-1].ravel()
        r = idx + x.shape[1]
        faces = np.vstack([np.c_[idx, r + 1, idx + 1], np.c_[idx, r, r + 1]])
        surface(
            scene,
            source,
            name,
            unproject(points, z),
            faces,
            uv * [1, -1] + [0, 1],
            0.71,
        )
    for x, y, _ in BASE:
        scene.box((x, y, -0.0025), (0.194, 0.194, 0.005), STEEL, "metal")
        for a in (-0.081, 0.081):
            for b in (-0.081, 0.081):
                scene.cylinder(
                    (x + a, y + b, 0.002), 0.006, 0.004, BLACK, "metal", sections=6
                )
    for name, top, h, base, tint in [
        ("stock", -0.0012, 0.0024, -0.005, (0.16, 0.091, 0.084)),
        ("sacks", -0.0011, 0.0003, -0.004, (0.61, 0.58, 0.54)),
        ("carton", -0.0012, 0.0, -0.004, (0.25, 0.15, 0.10)),
        ("reel", -0.0015, 0.0, -0.004, (0.21, 0.16, 0.13)),
        ("flap", -0.0015, 0.0, -0.004, (0.20, 0.12, 0.09)),
        ("sample", 0.009, 0.006, -0.004, (0.22, 0.09, 0.14)),
        ("shirts", -0.00115, 0.00055, -0.004, (0.11, 0.026, 0.084)),
        ("arms", -0.00185, 0.0017, -0.004, (0.18, 0.058, 0.116)),
    ]:
        item(scene, source, name, top, h, base, tint)
    # Short exposed span of the packing tie between the carton and loose cuffs.
    tie = unproject([(383, 690), (412, 690), (412, 696), (383, 696)], -0.00105)
    scene.mesh(tie, [[0, 2, 1], [0, 3, 2]], (0.71, 0.67, 0.71), "fabric")
