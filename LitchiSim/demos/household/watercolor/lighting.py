"""A broad studio window and reflected light from the warm side wall."""

from pathlib import Path

import imageio_ffmpeg
from pxr import Gf, Usd, UsdGeom, UsdLux

from litchisim.render.ovrtx.stage import render_usd

RATE = 30


def render_study(
    path, out, count, python, view="ReleaseCamera", size=(1152, 648), samples=7
):
    file = path.with_name("desk.usda")
    if not file.exists():
        layer = Usd.Stage.CreateNew(str(file))
        dome = UsdLux.DomeLight.Define(layer, "/DeskFill")
        dome.CreateIntensityAttr(162.0)
        key = UsdLux.DistantLight.Define(layer, "/Window")
        key.CreateIntensityAttr(540.0)
        key.CreateAngleAttr(32.0)
        UsdGeom.Xformable(key).AddRotateXYZOp().Set((17.0, 26.0, 14.0))
        layer.GetRootLayer().Save()
    return render_usd(
        path.resolve(),
        out.resolve(),
        start=0,
        end=count - 1,
        fps=25,
        resolution=size,
        samples=samples,
        camera_name=view,
        python=python,
        environment=file.resolve(),
        light_scale=0.49,
        texture_streaming=False,
        denoise=True,
        write_png=False,
        ffmpeg=Path(imageio_ffmpeg.get_ffmpeg_exe()),
    )


def _window(file):
    layer = Usd.Stage.CreateNew(str(file))
    UsdGeom.SetStageMetersPerUnit(layer, 1.0)
    UsdGeom.SetStageUpAxis(layer, UsdGeom.Tokens.z)
    sky = UsdLux.DomeLight.Define(layer, "/Sky")
    sky.CreateIntensityAttr(120)
    sky.CreateColorAttr((0.83, 0.90, 1.0))
    for name, pos, size, power, color in [
        ("North", (-0.62, 0.52, 0.82), (0.69, 0.98), 3400, (1.0, 0.984, 0.944)),
        ("Bounce", (0.48, -0.35, 0.64), (0.85, 0.58), 740, (0.93, 0.96, 1.0)),
        ("Strip", (0.38, 0.62, 0.75), (0.32, 0.67), 3220, (0.92, 0.965, 1.0)),
    ]:
        light = UsdLux.RectLight.Define(layer, "/" + name)
        light.CreateWidthAttr(size[0])
        light.CreateHeightAttr(size[1])
        light.CreateIntensityAttr(power)
        light.CreateColorAttr(color)
        light.CreateNormalizeAttr(False)
        aim = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*pos), Gf.Vec3d(0), Gf.Vec3d(0, 0, 1))
        UsdGeom.Xformable(light).AddTransformOp().Set(aim.GetInverse())
    layer.GetRootLayer().Save()


def _render_garden(
    path, out, count, python, view="ReleaseCamera", size=(1920, 1080), samples=32,
    *, start=0, write_png=False,
):
    file = path.with_name("garden_light.usda")
    if not file.exists():
        _window(file)
    return render_usd(
        path.resolve(),
        out.resolve(),
        start=start,
        end=start + count - 1,
        fps=RATE,
        resolution=size,
        samples=samples,
        camera_name=view,
        python=python,
        environment=file.resolve(),
        studio_lights=False,
        texture_streaming=False,
        path_tracing_caches=False,
        denoise=True,
        write_png=write_png,
        ffmpeg=Path(imageio_ffmpeg.get_ffmpeg_exe()),
    )
