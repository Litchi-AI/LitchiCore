"""Native-time robot, rolling ball and pocket cameras in OVRTX."""

from pathlib import Path
import shutil

import imageio_ffmpeg

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux

from demos.household.watercolor.lighting import render_study
from demos.industrial.measure_board.finishes import MAPS

from litchisim.render.ovrtx.stage import render_usd

from .finish import Room, cue, spheres
from .salon import PENDANTS, SCONCES, room, table
from .scene import model


def lights(path):
    path = Path(path)
    layer = Usd.Stage.CreateNew(str(path))
    dome = UsdLux.DomeLight.Define(layer, "/Bounce")
    shutil.copyfile(MAPS / "shop.hdr", path.with_name("shop.hdr"))
    dome.CreateTextureFileAttr(Sdf.AssetPath("./shop.hdr"))
    dome.CreateIntensityAttr(38.0)
    UsdGeom.Xformable(dome).AddRotateXYZOp().Set((90.0, 0.0, 60.0))
    # The three pendants carry the playing field and draw the ball highlights.
    for j, (x, y, z) in enumerate(PENDANTS):
        bulb = UsdLux.DiskLight.Define(layer, f"/Pendant{j}")
        bulb.CreateRadiusAttr(0.105)
        bulb.CreateIntensityAttr(28500)
        bulb.CreateColorAttr((1, 0.93, 0.83))
        UsdGeom.Xformable(bulb).AddTranslateOp().Set((x, y, z))
    for j, p in enumerate(SCONCES):
        globe = UsdLux.SphereLight.Define(layer, f"/Sconce{j}")
        globe.CreateRadiusAttr(0.052)
        globe.CreateIntensityAttr(2300)
        globe.CreateColorAttr((1, 0.66, 0.37))
        UsdGeom.Xformable(globe).AddTranslateOp().Set(p)
    panels = [
        # Evening window beyond the near rail, wall wash and a low bounce for the arms.
        ((2.3, 0.75, 1.15), (0.6, -0.1, 0.1), 0.9, 1.3, 4300, (0.72, 0.86, 1)),
        ((0.2, 1.7, 2.1), (0.2, 2.6, 0.2), 5.2, 0.4, 4300, (1, 0.76, 0.54)),
        ((-1.5, 0.4, 2.1), (-3.0, 0.5, 0.1), 3.0, 0.4, 3600, (1, 0.74, 0.5)),
        ((0.2, -2.0, 1.3), (-0.4, 0.0, 0.2), 1.5, 0.8, 1500, (1, 0.88, 0.74)),
        ((2.1, 0.2, 2.2), (1.9, 0.2, -0.8), 0.5, 2.6, 1000, (1, 0.8, 0.6)),
    ]
    for j, (p, at, w, h, intensity, color) in enumerate(panels):
        src = UsdLux.RectLight.Define(layer, f"/Lamp{j}")
        src.CreateIntensityAttr(intensity)
        src.CreateWidthAttr(w)
        src.CreateHeightAttr(h)
        src.CreateColorAttr(color)
        mat = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*p), Gf.Vec3d(*at), Gf.Vec3d(0, 0, 1))
        UsdGeom.Xformable(src).AddTransformOp().Set(mat.GetInverse())
    layer.GetRootLayer().Save()


def view(s, poses):
    def ease(start, end):
        u = np.clip((s - start) / (end - start), 0, 1)
        return u * u * u * (10 - 15 * u + 6 * u * u)

    def path(keys, u):
        return ((1 - u) * keys[0] + u * keys[1]).tolist()

    if s < 2.34:
        # Settle on the tip, then follow the cue ball down the table.
        push = ease(-0.5, 2.0)
        pan = ease(1.84, 2.72)
        eye = np.array([[1.02, -1.36, 0.335], [0.66, -0.87, 0.172]])
        aim = np.array([[0.04, -0.13, 0.125], [0.345, -0.142, 0.066]])
        target = np.array(path(aim, push)) + [0.49 * pan, 0, -0.01 * pan]
        return path(eye, push), target.tolist(), 560
    # Look down on the collision and be over the mouth before the ten lands in the
    # cup at 3.54 s. The near collar hides the drop from any lower camera.
    rise = ease(2.1, 4.1)
    turn = ease(2.2, 4.2)
    eye = np.array([[1.47, -0.56, 0.54], [1.425, -0.265, 0.88]])
    aim = np.array([[1.08, -0.14, 0.03], [1.245, -0.18, -0.01]])
    return path(eye, rise), path(aim, turn), 800 + 500 * rise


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
    if overhead:
        return render_study(
            path,
            folder / "screen",
            len(indices),
            python,
            size=(width, width * 9 // 16),
            samples=spp,
        )
    return render_usd(
        path,
        folder / "screen",
        start=0,
        end=len(indices) - 1,
        fps=25,
        resolution=(width, width * 9 // 16),
        samples=spp,
        python=python,
        environment=folder / "desk.usda",
        studio_lights=False,
        texture_streaming=False,
        path_tracing_caches=False,
        denoise=True,
        ffmpeg=Path(imageio_ffmpeg.get_ffmpeg_exe()),
    )
