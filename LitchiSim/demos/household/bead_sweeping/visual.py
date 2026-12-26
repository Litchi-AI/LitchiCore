"""Reconstruct the solved free bodies, hand kinematics and brush shape in OpenUSD."""

from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator

from demos.industrial.insole_trimming.replay import Replay, paired

from .scene import MM, make
from .tools import beads, fibres, head, pan


def camera(sc, t):
    # Fixed landmarks at pickup, the leading edge during transfer and the pan
    # when it rises. Distances below are relative to the optical target.
    shots = np.array(
        [
            [0, -13, 0, 28, 53, -456, 529],
            [1.05, -13, 0, 28, 53, -456, 529],
            [1.72, 23, 4, 23, 2, -414, 461],
            [2.74, -28, 4, 15, -47, -262, 311],
            [3.19, -44, 4, 15, -53, -271, 302],
            [3.89, 17, 1, 25, -35, -386, 404],
            [4.75, 10, -8, 17, -61, -294, 309],
            [5.44, -43, -12, 14, -68, -254, 274],
            [6.2, -19, 0, 24, 37, -412, 459],
            [6.72, -12, -6, 44, 69, -417, 479],
            [7.55, -85, -9, 100, 105, -251, 355],
            [8.6, -85, -9, 100, 105, -251, 355],
        ]
    )
    pose = PchipInterpolator(shots[:, 0], shots[:, 1:] * MM, axis=0)(t)
    focus = pose[:, :3]
    eye = focus + pose[:, 3:]
    sc.camera(eye, focus, 30, name="Overhead")
    # A short lower shot on the second pass keeps the bristles and lip visible.
    mask = (t >= 4.1) & (t < 5.86)
    aim = np.array([-0.019, -0.015, 0.014])
    near = np.array([-0.109, -0.292, 0.148])
    dx = PchipInterpolator(
        [4.1, 4.48, 5.1, 5.43, 5.86], [0.119, 0.088, 0.008, -0.019, -0.019]
    )(t[mask])
    offset = np.column_stack((dx, dx * -0.17, np.zeros_like(dx)))
    eye[mask] = near + offset
    focus[mask] = aim + offset
    sc.camera(eye, focus, 30)
    sc.camera(near, aim, 30, name="Edge")
    sc.camera([1.17, -1.45, 1.31], [0.145, -0.115, 0.28], 32, name="Wide")


def stage(folder, indices=None):
    folder = Path(folder)
    with np.load(folder / "record.npz", allow_pickle=False) as a:
        young = float(a["young_pa"])
        model = make(1 / int(a["hz"]), int(a["seed"]), young)
        if indices is None:
            indices = np.arange(0, len(a["qpos"]), 2)
        poses = a["qpos"][indices]
    path = folder / "sweep.usdc"
    sc = Replay(path, model, poses, 50, worktop=(0.432, 0.247, 0.098))
    sc.robots()
    pan(sc)
    beads(sc)
    head(sc)
    fibres(sc, young)
    camera(sc, np.asarray(indices) * 0.01)
    sc.save()
    return path, len(poses)


def render(
    path,
    out,
    count,
    fps,
    *,
    view="ReleaseCamera",
    python=None,
    resolution=(1216, 760),
    samples=12,
):
    """Soft bounce light grazing the tips in the shadow of the wrist."""
    import imageio_ffmpeg
    from pxr import Usd, UsdGeom, UsdLux

    from litchisim.render.ovrtx.stage import render_usd

    lighting = path.with_name("bounce.usda")
    if not lighting.exists():
        layer = Usd.Stage.CreateNew(str(lighting))
        bounce = UsdLux.RectLight.Define(layer, "/Bounce")
        bounce.CreateWidthAttr(0.48)
        bounce.CreateHeightAttr(0.23)
        bounce.CreateIntensityAttr(565.0)
        pose = UsdGeom.Xformable(bounce)
        pose.AddTranslateOp().Set((-0.06, -0.37, 0.213))
        pose.AddRotateXYZOp().Set((62.0, -8.0, 0.0))
        layer.GetRootLayer().Save()
    return render_usd(
        path.resolve(),
        out.resolve(),
        start=0,
        end=count - 1,
        fps=fps,
        resolution=resolution,
        samples=samples,
        denoise=True,
        camera_name=view,
        python=python,
        write_png=False,
        ffmpeg=Path(imageio_ffmpeg.get_ffmpeg_exe()),
        light_scale=0.84,
        environment=lighting.resolve(),
    )


def movie(folder, view, python):
    path, count = stage(folder)
    if view == "paired":
        contact = render(path, folder / "contact", count, 50, python=python)
        wide = render(
            path, folder / "wide", count, 50, view="Wide", python=python, samples=7
        )
        return paired(wide, contact, folder / "film")
    name = {"contact": "ReleaseCamera", "edge": "Edge", "wide": "Wide"}[view]
    return render(path, folder / "film", count, 50, view=name, python=python)
