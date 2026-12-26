"""Soft desk light for the film. This layer has no simulation geometry."""

from pathlib import Path

import imageio_ffmpeg
from pxr import Usd, UsdGeom, UsdLux

from litchisim.render.ovrtx.stage import render_usd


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
