"""Reconstruct the solved free bodies, hand kinematics and brush shape in OpenUSD."""

from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator

from demos.industrial.insole_trimming.replay import Replay, paired

from .bench import WOOD, daylight, finish, room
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


def _feature(sc, t):
    """Follow the first pass, watch the flexing tips, then follow the lift."""
    from litchisim.render.ovrtx.film import film_camera

    # Time, aim and eye offset in millimetres. Cut only with the tools apart.
    moves = (
        [[0, -16, 12, 16, 115, -411, 629],
         [0.95, -16, 12, 16, 115, -411, 629],
         [1.75, 16, 11, 21, 4, -404, 473],
         [2.7, -24, -7, 14, -70, -286, 385],
         [3.48, -24, -7, 14, -70, -286, 385]],
        [[3.48, 39, -9, 23, -93, -404, 182],
         [4.15, 66, -21, 16, -100, -410, 164],
         [4.62, 29, -23, 15, -112, -330, 134],
         [5.19, -25, -31, 16, -103, -284, 139],
         [5.68, -40, -21, 19, -93, -279, 199],
         [5.98, -36, -19, 25, -90, -289, 202]],
        [[5.98, -2, -9, 28, 79, -433, 524],
         [7.23, -6, -19, 36, 81, -446, 532],
         [8.04, -79, -16, 98, 110, -301, 395],
         [8.60, -79, -16, 98, 110, -301, 395]],
    )
    poses = np.empty((len(t), 6))
    for move in moves:
        points = np.asarray(move)
        mask = (t >= points[0, 0]) & (t < points[-1, 0])
        poses[mask] = PchipInterpolator(points[:, 0], points[:, 1:] * MM, axis=0)(t[mask])
    aim = poses[:, :3]
    eye = aim + poses[:, 3:]
    film_camera(sc.s, "/World/Craft", eye, aim, aim, 42, 8)


def stage(folder, indices=None):
    return _stage(folder, indices, 50)


def _stage(folder, indices, fps):
    folder = Path(folder)
    with np.load(folder / "record.npz", allow_pickle=False) as a:
        young = float(a["young_pa"])
        model = make(1 / int(a["hz"]), int(a["seed"]), young)
        if indices is None:
            indices = np.arange(0, len(a["qpos"]), 2)
        poses = a["qpos"][indices]
    path = folder / "sweep.usdc"
    sc = Replay(path, model, poses, fps, worktop=WOOD)
    sc.robots()
    pan(sc)
    beads(sc)
    head(sc)
    fibres(sc, young)
    camera(sc, np.asarray(indices) * 0.01)
    _feature(sc, np.asarray(indices) * 0.01)
    room(sc)
    finish(sc)
    sc.save()
    daylight(folder / "bounce.usda")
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
    """Render the existing cameras and the full-frame craft table view."""
    return _frames(path, out, 0, count - 1, fps, view, python, resolution, samples)


def _frames(path, out, start, end, fps, view, python, resolution, samples, png=False):
    import os

    import imageio_ffmpeg
    from pxr import Sdf

    from litchisim.render.ovrtx.stage import render_usd

    lighting = path.with_name("bounce.usda")
    if not lighting.exists():
        daylight(lighting)
    result = render_usd(
        path.resolve(),
        out.resolve(),
        start=start,
        end=end,
        fps=fps,
        resolution=resolution,
        samples=samples,
        denoise=True,
        camera_name=view,
        python=python,
        write_png=png,
        ffmpeg=Path(imageio_ffmpeg.get_ffmpeg_exe()),
        studio_lights=False,
        texture_streaming=False,
        path_tracing_caches=False,
        environment=lighting.resolve(),
    )
    # Keep the worker's composition portable with its two neighbouring layers.
    layer = Sdf.Layer.FindOrOpen(str(out.resolve() / "render.usda"))
    layer.subLayerPaths = [
        Path(os.path.relpath(source, out.resolve())).as_posix()
        for source in layer.subLayerPaths
    ]
    layer.Save()
    return result


def _presentation(folder):
    with np.load(Path(folder) / "record.npz", allow_pickle=False) as data:
        count = round(len(data["qpos"]) * 30 / 100)
    indices = np.rint(np.arange(count) * 100 / 30).astype(int)
    return _stage(folder, indices, 30)


def movie(folder, view, python):
    if view == "contact":
        path, count = _presentation(folder)
        return render(
            path, folder / "film", count, 30, python=python,
            view="Craft", resolution=(1920, 1080), samples=32,
        )
    path, count = stage(folder)
    if view == "paired":
        contact = render(path, folder / "contact", count, 50, python=python)
        wide = render(
            path, folder / "wide", count, 50, view="Wide", python=python, samples=7
        )
        return paired(wide, contact, folder / "film")
    name = {"edge": "Edge", "wide": "Wide"}[view]
    return render(path, folder / "film", count, 50, view=name, python=python)
