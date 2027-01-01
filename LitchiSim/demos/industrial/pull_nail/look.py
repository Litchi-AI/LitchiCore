"""OVRTX replay from recorded joint and free-body poses, at physical speed."""

from pathlib import Path

import numpy as np
from PIL import Image
from pxr import UsdGeom

from demos.household.watercolor.lighting import render_study
from demos.industrial.measure_board.finishes import Shop, lighting
from demos.industrial.measure_board.surfaces import BENCH
from demos.industrial.measure_board.tools import workshop
from litchisim.render.finish import LUMA, encode_frames, encoded, linear
from litchisim.render.ovrtx.stage import render_usd

from .scene import M, model
from .shop import Bay, dress, lights
from .simulate import FPS
from .tools import hammer, nail, plank

WARM = 10  # frames rendered ahead of each segment while the path tracer settles
SEGMENT = 60
EXPOSURE = 1.0
SAMPLES = 48  # fewest paths per pixel that hold the wood grain and steel wear


def camera(frames):
    t = frames / FPS

    def ease(start, end):
        s = np.clip((t - start) / (end - start), 0, 1)[:, None]
        return s * s * (3 - 2 * s)

    targets = np.full((len(t), 3), [23.0, 0, 165.0]) + ease(0, 1.2) * [-16.0, 0, 0]
    distance = np.full_like(targets, [-363.0, -491.0, 240.0]) + ease(0, 1.2) * [
        20,
        19,
        5,
    ]
    detail = (t >= 1.20) & (t < 3.64)
    pan = ease(1.18, 2.15)
    lift = ease(2.45, 3.64)
    targets[detail] = ([-28.0, 0, 49.0] + pan * [-6.0, 0, 2.0] + lift * [9.0, 0, 15.0])[
        detail
    ]
    distance[detail] = ([-99.0, -164.0, 94.0] + lift * [49.0, -10.0, -46.0])[detail]
    lifted = (t >= 3.64) & (t < 4.68)
    turn = ease(3.64, 4.68)
    targets[lifted] = ([71.0, 0, 184.0] + turn * [0.0, 0, 30.0])[lifted]
    distance[lifted] = ([-260.0, -660.0, 228.0] + turn * [-43.0, 23.0, 8.0])[lifted]
    end = t >= 4.68
    carry = ease(3.60, 4.70)
    fall = ease(4.74, 5.62)
    targets[end] = (
        [3.0, 0, 69.0] + carry * [74.0, 0, 14.0] + fall * [-69.0, -10.0, -45.0]
    )[end]
    distance[end] = (
        [-74.0, -244.0, 82.0] + carry * [7.0, -6.0, 31.0] + fall * [-42.0, 60.0, 60.0]
    )[end]
    return (targets + distance) * M, targets * M


def grade(image, k):
    """Exposure, a soft shoulder, slight lens falloff and fine sensor grain."""
    x = linear(np.asarray(image, "f") / 255) * EXPOSURE
    h, w = x.shape[:2]
    v, u = np.mgrid[:h, :w]
    radius = np.hypot((u / w - 0.5) * 1.1, v / h - 0.5)
    x *= (1 - 0.30 * radius**2)[..., None]
    x = np.where(x > 0.6, 0.6 + 0.4 * (1 - np.exp((0.6 - x) / 0.4)), x)
    y = encoded(x)
    y = y + 0.055 * (y - 0.42) * (4 * y * (1 - y))
    light = (y @ LUMA)[..., None]
    y = light + 1.03 * (y - light)
    grain = np.random.default_rng(k).normal(0, 0.0055, (h, w, 1))
    return np.round(np.clip(y + grain, 0, 1) * 255).astype("uint8")


def aim(sc, frames, view):
    if view is None:
        eyes, targets = camera(frames)
        wide = (frames < 30) | ((frames >= 91) & (frames < 117))
        stops = np.where(wide, 480.0, 1500.0)
    else:
        eyes, targets, stops = view(frames)
    sc.camera(eyes, targets, 32.0, aspect=16 / 9)
    cam = UsdGeom.Camera.Get(sc.s, "/World/ReleaseCamera")
    fstop, focus = cam.CreateFStopAttr(), cam.CreateFocusDistanceAttr()
    for j in range(len(frames)):
        focus.Set(float(np.linalg.norm(targets[j] - eyes[j])), j)
        fstop.Set(float(stops[j]), j)


def shoot(d, folder, python, *, frames=None, width=1920, spp=24, rig=None, view=None):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    path = folder / "nail.usdc"
    frames = np.arange(len(d["poses"])) if frames is None else np.asarray(frames)
    if rig is not None and d["trace"][0, 0] == 0:
        return study(d, folder, python, path, frames, width, spp, rig, view)
    # The light settles only once something moves, so the opening warms up in reverse.
    frames = np.pad(frames, (WARM, 0), mode="reflect")
    sc = Bay(path, model() if rig is None else rig, d["poses"][frames], FPS)
    sc.robots()
    sc.offcut()
    hammer(sc)
    nail(sc)
    # A drive recording has the rear arm where the layout tools otherwise lie.
    dress(sc, 0.0 if rig is None else 0.345)
    aim(sc, frames, view)
    sc.save()
    lights(folder / "lights.usda")
    return develop(path, folder, frames, python, (width, width * 9 // 16), spp)


def develop(path, folder, frames, python, size, spp):
    """Render in segments, drop the warm-up of each, then grade and join them."""
    shots = []
    for start in range(WARM, len(frames), SEGMENT):
        out = folder / f"screen{start - WARM:04d}"
        render_usd(
            path,
            out,
            start=start - WARM,
            end=min(start + SEGMENT, len(frames)) - 1,
            fps=FPS,
            resolution=size,
            samples=max(spp, SAMPLES),
            denoise=True,
            max_bounces=6,
            texture_streaming=False,
            python=python,
            environment=folder / "lights.usda",
            studio_lights=False,
            background_color=None,
            write_png=True,
        )
        shots += sorted((out / "rgb").glob("*.png"))[WARM:]
    graded = (
        grade(Image.open(shot).convert("RGB"), int(k))
        for shot, k in zip(shots, frames[WARM:], strict=True)
    )
    return encode_frames(graded, folder / "film.mp4", FPS, crf=16)


def study(d, folder, python, path, frames, width, spp, rig, view):
    """The plain set of the drive-nail film, which shares this function."""
    sc = Shop(path, rig, d["poses"][frames], FPS, worktop=BENCH)
    sc.robots()
    plank(sc)
    # Keep the mat and try square clear of the rear robot base.
    sc.parent = "/World/BenchTools"
    UsdGeom.Xform.Define(sc.s, sc.parent).AddTranslateOp().Set((0.345, 0, 0))
    workshop(sc)
    sc.parent = "/World"
    # Beyond the bench, the timber studs frame the work bay.
    sc.box([0, 1.29, 0.28], [6, 0.11, 2.16], (0.197, 0.232, 0.226), "rubber")
    lumber = (0.468, 0.281, 0.121)
    sc.finishes[lumber, "rubber"] = (0.45, {"maps": "oak", "rough": 0.66})
    for x in np.arange(-1.65, 2.6, 0.42):
        sc.box([x, 1.184, 0.28], [0.046, 0.101, 2.16], lumber, "rubber")
    for z in [-0.412, 0.467]:
        sc.box([0.33, 1.115, z], [4.5, 0.037, 0.096], lumber, "rubber")
    hammer(sc)
    nail(sc)
    aim(sc, frames, view)
    sc.save()
    lighting(folder / "desk.usda")
    return render_study(
        path,
        folder / "screen",
        len(frames),
        python,
        size=(width, width * 9 // 16),
        samples=spp,
    )
