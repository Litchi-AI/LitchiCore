"""Replay measured poses, moving steel and progressive pencil deposits at 25 Hz."""

from os.path import relpath
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from pxr import Sdf, UsdGeom

from demos.household.watercolor.lighting import render_study as render_study
from litchisim.render.ovrtx.stage import render_usd

from .finishes import Shop, lighting
from .scene import model
from .simulate import FPS
from .surfaces import BENCH, graphite, ribbon, stage
from .tools import housing, pencil, workshop


def camera(frames):
    t = frames / FPS
    u = np.clip((t - 1.58) / 1.72, 0.0, 1.0)
    u = (u * u * (3 - 2 * u))[:, None]
    target = np.array([0.144, 0.012, 0.068]) + u * [-0.095, 0.006, -0.002]
    eye = target + np.array([0.158, -0.322, 0.112]) + u * [0.025, -0.133, 0.192]
    near = (t >= 3.76) & (t < 5.92)
    v = np.clip((t[near] - 3.76) / 2.16, 0.0, 1.0)[:, None]
    target[near] = np.array([0.007, 0.000, 0.039]) + v * [-0.005, -0.006, 0]
    eye[near] = (
        target[near] + np.array([-0.073, -0.087, 0.099]) + v * [0.009, 0.011, -0.011]
    )
    tail = t >= 5.92
    v = np.clip((t[tail] - 6.25) / 1.55, 0, 1)
    v = (v * v * (3 - 2 * v))[:, None]
    # Rise with the return to see the set-down beyond the rear edge of the board.
    target[tail] = np.array([0.048, 0.029, 0.081]) + v * [0.004, -0.009, -0.026]
    eye[tail] = (
        target[tail] + np.array([0.151, -0.476, 0.292]) + v * [0.057, 0.076, 0.097]
    )
    return eye, target


def _localize_layers(screen):
    # The shared worker authors absolute sublayers in the camera product.
    layer = Sdf.Layer.FindOrOpen(str(screen / "render.usda"))
    layer.subLayerPaths = [Path(relpath(ref, screen)).as_posix() for ref in layer.subLayerPaths]
    layer.Save()


def shoot(d, folder, python, *, frames=None, width=1920, spp=18):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    path = folder / "measure.usdc"
    frames = np.arange(len(d["poses"])) if frames is None else np.asarray(frames)
    sc = Shop(path, model(), d["poses"][frames], FPS, worktop=BENCH)
    sc.robots()
    stage(sc)
    workshop(sc)
    housing(sc)
    pencil(sc)
    graphite(sc, d, frames)
    ribbon(sc, d, frames)
    eyes, targets = camera(frames)
    sc.camera(eyes, targets, 32.0, aspect=16 / 9)
    # Aperture and focal length are in tenths of a stage unit. The stage is in metres.
    cam = UsdGeom.Camera.Get(sc.s, "/World/ReleaseCamera")
    fstop = cam.CreateFStopAttr()
    focus = cam.CreateFocusDistanceAttr()
    for j, i in enumerate(frames):
        close = 94 <= i < 148
        z = np.linalg.norm(targets[j] - eyes[j])
        focus.Set(
            float(
                z
                + np.interp(
                    i,
                    [0, 28, 57, 93, 94, 147, 148, 200],
                    [-0.018, -0.018, 0.005, 0.005, -0.003, -0.003, 0.0, 0.005],
                )
            ),
            j,
        )
        fstop.Set((24.0 if close else 8.0) * 100.0, j)
    sc.save()
    lighting(folder / "desk.usda")
    print(path, flush=True)
    video = render_usd(
        path.resolve(),
        (folder / "screen").resolve(),
        start=0,
        end=len(frames) - 1,
        fps=FPS,
        resolution=(width, width * 9 // 16),
        samples=spp,
        python=python,
        environment=(folder / "desk.usda").resolve(),
        studio_lights=False,
        texture_streaming=False,
        path_tracing_caches=False,
        denoise=True,
        ffmpeg=Path(imageio_ffmpeg.get_ffmpeg_exe()),
    )
    _localize_layers(video.parent)
    return video
