"""Laundry counter, with the props beyond the robots' swept volume."""

import numpy as np
import trimesh

from demos.household.bead_sweeping.tools import rounded


def counter(sc):
    from pathlib import Path

    lighting(Path(sc.s.GetRootLayer().realPath).with_name("desk.usda"))
    from PIL import Image
    from pxr import Sdf, UsdShade
    from scipy.ndimage import gaussian_filter

    # Honed charcoal counter, speckles in surface coordinates.
    rng = np.random.default_rng(251)
    height = 1024
    speckle = rng.normal(size=(height, 2048))
    grain = np.zeros_like(speckle)
    for blur, amplitude in [
        (0.26, 0.037),
        (0.84, 0.031),
        (2.15, 0.016),
        (8.0, 0.012),
        (31.0, 0.009),
    ]:
        z = gaussian_filter(speckle, blur, mode="wrap")
        grain += z * amplitude / z.std()
    rgb = grain[:, :, None] * 0.59 + [0.224, 0.263, 0.275]
    rgb[speckle > 2.75] += 0.16
    file = Path(sc.s.GetRootLayer().realPath).with_name("slate.png")
    Image.fromarray(np.clip(255 * rgb, 0, 255).astype("uint8")).save(file)
    under = sc.coat((0.351, 0.207, 0.122), "rubber")
    shader = UsdShade.Shader.Get(sc.s, under.GetPath().AppendChild("diffuseColor"))
    shader.GetInput("file").Set(Sdf.AssetPath("./" + file.name))
    UsdShade.Shader.Get(sc.s, under.GetPath().AppendChild("surface")).GetInput(
        "roughness"
    ).Set(0.31)
    # A shallow tiled upstand on the three rear edges of the counter.
    grout = (0.18, 0.203, 0.215)
    for axis, sign, wall in [(1, 1, 0.655), (0, -1, 0.849), (0, 1, 0.849)]:
        centre = [0.0, 0.0, 0.17]
        centre[axis] = sign * wall
        size = [2.8, 2.8, 1.94]
        size[axis] = 0.014
        sc.box(centre, size, grout, "rubber")
        for k in range(10):
            for j in range(12):
                tile = centre.copy()
                tile[2] = 0.151 * (k - 1.5)
                tile[axis] -= sign * 0.009
                tile[1 - axis] = (j - 5.5) * 0.25
                dims = [0.2485, 0.2485, 0.1496]
                dims[axis] = 0.0039
                tint = (
                    (0.052, 0.089, 0.092) if (j + 2 * k) % 3 else (0.058, 0.093, 0.093)
                )
                if abs(tile[1 - axis]) < 0.93:
                    sc.box(tile, dims, tint, "")
    # Amber detergent pump bottle and a cream bar of soap on a glazed dish.
    cx, cy = -0.212, 0.357
    brass = (0.59, 0.415, 0.212)
    amber = (0.117, 0.046, 0.012)
    paper = (0.89, 0.819, 0.654)

    def turn(profile, color, finish=""):
        obj = trimesh.creation.revolve(np.array(profile) * 0.001, sections=80)
        sc.mesh(obj.vertices + [cx, cy, 0], obj.faces, color, finish, smooth=True)

    turn(
        [
            (0, 0),
            (34, 0),
            (37, 1),
            (39, 4),
            (39, 105),
            (38, 113),
            (35, 118),
            (30, 122),
            (20, 125),
            (15, 126),
            (15, 135),
            (0, 135),
        ],
        amber,
    )
    turn([(39.1, 20), (39.1, 90)], paper, "rubber")
    for z in (26, 28, 80):
        turn([(39.25, z), (39.25, z + 1.2)], (0.138, 0.237, 0.198))
    for dx, h, r, c in [
        (0, 135, 18.5, brass),
        (0, 149, 7.5, (0.022, 0.022, 0.021)),
        (0, 158, 11.0, brass),
    ]:
        sc.disk([cx + dx, cy, h * 0.001], r * 0.001, 0.016, c, "metal")
    rounded(sc, [cx * 1000 - 16, cy * 1000, 161], [68, 16, 9], 7, brass, "metal", 3)
    sc.disk([cx - 0.046, cy, 0.155], 0.0046, 0.009, brass, "metal")
    rounded(sc, [-205, 247, 7], [104, 141, 14], 24, (0.684, 0.744, 0.718), "", 6.5)
    rounded(sc, [-205, 247, 28], [72, 104, 28], 22, (0.81, 0.601, 0.384), "rubber", 12)


def lighting(path):
    from pxr import Gf, Usd, UsdGeom, UsdLux

    stage = Usd.Stage.CreateNew(str(path))
    dome = UsdLux.DomeLight.Define(stage, "/Ambient")
    dome.CreateIntensityAttr(155.0)
    key = UsdLux.DistantLight.Define(stage, "/Sky")
    key.CreateIntensityAttr(375.0)
    key.CreateAngleAttr(41.0)
    UsdGeom.Xformable(key).AddRotateXYZOp().Set((17.0, 27.0, 11.0))
    # Window reflections make the shallow waves visible from both sides.
    for i, (x, y, z, width, height, power) in enumerate(
        [
            (-0.506, 0.053, 0.37, 0.074, 0.206, 1540.0),
            (-0.506, 0.155, 0.37, 0.074, 0.206, 1540.0),
            (0.219, 0.216, 0.452, 0.053, 0.21, 1520.0),
            (0.213, 0.338, 0.465, 0.076, 0.208, 1290.0),
        ]
    ):
        area = UsdLux.RectLight.Define(stage, "/TallWindow" + str(i))
        area.CreateWidthAttr(width)
        area.CreateHeightAttr(height)
        area.CreateIntensityAttr(power)
        area.CreateColorAttr((0.91, 0.96, 1.0))
        xform = Gf.Matrix4d().SetLookAt(
            Gf.Vec3d(x, y, z),
            Gf.Vec3d(0.0, -0.10, 0.047),
            Gf.Vec3d(0.0, 0.0, 1.0),
        )
        UsdGeom.Xformable(area).AddTransformOp().Set(xform.GetInverse())
    stage.GetRootLayer().Save()
