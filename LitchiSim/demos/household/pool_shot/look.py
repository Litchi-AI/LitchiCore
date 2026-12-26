"""Native-time robot, rolling ball and pocket cameras in OVRTX."""

from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux

from demos.household.watercolor.lighting import render_study
from demos.industrial.measure_board.finishes import MAPS

from .finish import Room, cue, spheres
from .salon import room, table
from .scene import model


def lights(path):
    layer = Usd.Stage.CreateNew(str(path))
    dome = UsdLux.DomeLight.Define(layer, "/Bounce")
    dome.CreateTextureFileAttr(Sdf.AssetPath((MAPS / "shop.hdr").as_posix()))
    dome.CreateIntensityAttr(22.0)
    UsdGeom.Xformable(dome).AddRotateXYZOp().Set((90.0, 0.0, 60.0))
    for j, (p, at, w, h, intensity, color) in enumerate(
        [
            (
                (0.56, -0.23, 1.16),
                (0.56, -0.23, 0.0),
                0.58,
                1.85,
                1810,
                (1.0, 0.942, 0.794),
            ),
            ((1.19, 0.45, 0.91), (1.03, 0, 0), 0.13, 0.94, 2140, (0.82, 0.925, 1.0)),
            (
                (-0.65, -0.73, 0.98),
                (-0.43, -0.23, 0),
                0.69,
                0.53,
                1408,
                (1.0, 0.85, 0.68),
            ),
            ((-0.2, 1.25, 1.14), (-0.26, 0, 0.2), 0.42, 1.25, 1090, (0.79, 0.92, 1.0)),
            (
                (-0.965, -0.155, 0.74),
                (-0.53, -0.25, -0.32),
                0.79,
                1.10,
                494,
                (0.83, 0.93, 1.0),
            ),
            ((-0.85, -2.1, 1.2), (-2.4, 0.1, 0.22), 0.7, 0.83, 390, (1.0, 0.66, 0.4)),
        ]
    ):
        src = UsdLux.RectLight.Define(layer, f"/Lamp{j}")
        src.CreateIntensityAttr(intensity)
        src.CreateWidthAttr(w)
        src.CreateHeightAttr(h)
        src.CreateColorAttr(color)
        mat = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*p), Gf.Vec3d(*at), Gf.Vec3d(0, 1, 0))
        UsdGeom.Xformable(src).AddTransformOp().Set(mat.GetInverse())
    layer.GetRootLayer().Save()


def view(s, poses):
    if s < 0.96:
        return [0.71, -2.14 + 0.1 * s, 1.018], [-0.163, -0.125, 0.183], 1040
    if s < 2.16:
        return [0.588, -0.934, 0.290], [0.197, -0.156, 0.077], 985
    if s < 2.92:
        return [1.619, 0.048, 0.146], [1.055, -0.12, 0.07], 635
    if s < 3.70:
        return [1.53, -0.338, 0.475], [1.203, -0.112, 0.013], 1440
    return [1.069, -0.920, 0.257], [1.188, -0.373, 0.047], 620


def shoot(data, directory, python, *, frames=None, width=1920, spp=20, overhead=False):
    folder = Path(directory)
    folder.mkdir(parents=True, exist_ok=False)
    path = folder / "billiards.usdc"
    samples = data["half"] if overhead else data["poses"]
    indices = np.arange(len(samples)) if frames is None else np.asarray(frames)
    m = model(
        int(data["hz"]),
        float(data["angle"]),
        float(data["pitch"]),
        float(data["offset"]),
    )
    poses = samples[indices]
    sc = Room(path, m, poses)
    sc.robots()
    room(sc)
    table(sc)
    spheres(sc)
    cue(sc)
    eyes, targets, stops = zip(
        *(view(f / 25, p) for f, p in zip(indices, poses, strict=True)), strict=True
    )
    if overhead:
        eyes, targets, stops = zip(
            *[([0.916, -0.14, 1.265], [1.095, -0.14, 0.0], 3000)] * len(poses),
            strict=True,
        )
    sc.camera(eyes, targets, 30.0, aspect=16 / 9)
    cam = UsdGeom.Camera.Get(sc.s, "/World/ReleaseCamera")
    focus = cam.CreateFocusDistanceAttr()
    iris = cam.CreateFStopAttr()
    for i, distance in enumerate(np.linalg.norm(np.subtract(eyes, targets), axis=1)):
        focus.Set(float(distance), i)
        iris.Set(float(stops[i]), i)
    sc.save()
    lights(folder / "desk.usda")
    return render_study(
        path,
        folder / "screen",
        len(indices),
        python,
        size=(width, width * 9 // 16),
        samples=spp,
    )
