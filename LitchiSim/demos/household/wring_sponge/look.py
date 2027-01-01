"""Wash station daylight on native state replays."""

import numpy as np
from pxr import UsdGeom

from demos.household.watercolor.lighting import render_study as render_study
from demos.industrial.insole_trimming.replay import Replay
from litchisim.render.ovrtx.stage import render_usd

from .details import pendant_drops
from .motion import ROLL, SOAK
from .room import counter
from .scene import BED, model
from .simulate import FLOW_HZ, FPS
from .skin import sponge
from .wash import basin, streams


def cameras(frames):
    t = frames / FPS
    u = np.clip(t / 3.4, 0.0, 1.0)
    u = u * u * (3 - 2 * u)
    v = np.clip((t - 6.65 - SOAK - ROLL) / 2.6, 0.0, 1.0)
    v = v * v * (3 - 2 * v)
    eye = np.array([-0.557, -0.169, 0.415]) + ((u - v)[:, None]) * [0.038, 0.013, -0.021]
    focus = np.array([0.0, -0.011, 0.104]) + ((u - v)[:, None]) * [0.0, -0.046, 0.034]
    # Look into the bowl for the dip, then show the runoff from the side.
    start, end = 2.71 + SOAK + ROLL, 6.62 + SOAK + ROLL
    washing = (t >= 3.04) & (t < start)
    q = np.clip((t[washing] - 3.26) / 0.80, 0, 1) - np.clip(
        (t[washing] - 5.62) / 1.04, 0, 1
    )
    q = (q * q * (3 - 2 * q))[:, None]
    eye[washing] = [-0.269, -0.315, 0.398] + q * [0.041, 0.025, -0.106]
    focus[washing] = [0.0, -0.105, 0.151] + q * [0.0, 0.0, -0.085]
    close = (t >= start) & (t < end)
    p = ((t[close] - start) / (end - start))[:, None]
    eye[close] = np.array([0.361, -0.405, 0.306]) + p * [-0.009, 0.006, -0.004]
    focus[close] = np.array([0.004, -0.104, 0.182]) + p * [0.0, 0.0, -0.008]
    return eye, focus


def shoot(d, folder, python, *, frames=None, eye=None, focus=None, width=1600, spp=12):
    folder.mkdir(parents=True, exist_ok=False)
    path = folder / "sponge.usdc"
    m = model()
    frames = np.arange(len(d["poses"])) if frames is None else np.asarray(frames)
    if eye is None:
        eye, focus = cameras(frames)
    sc = Replay(path, m, d["poses"][frames], FPS, worktop=(0.351, 0.207, 0.122))
    sc.robots()
    counter(sc)
    steps = frames * (FLOW_HZ // FPS)
    water = d["bath"][frames]
    heights = BED + water.max(axis=(1, 2)) + d["trace"][steps, 10]
    boundary = sponge(sc, d["xyz"][frames], d["load"][frames], heights)
    sc.parent = sc.anchor(m.body("basin").id)
    basin(sc, water, boundary, d["trace"][steps, 8:20])
    sc.parent = "/World"
    streams(sc, d["sections"][frames], steps)
    pendant_drops(sc, d["tips"][steps], d["drops"][steps])
    sc.camera(eye, focus, 34.0, aspect=16 / 9)
    camera = UsdGeom.Camera.Get(sc.s, "/World/ReleaseCamera")
    # Tenths of a metre in USD, compensate by 100 for a lens specified in mm.
    camera.CreateFStopAttr(520.0)
    distance = camera.CreateFocusDistanceAttr()
    direction = np.atleast_2d(focus) - np.atleast_2d(eye).astype(float)
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    for i, depth in enumerate(np.sum((d["xyz"][frames].mean(1) - eye) * direction, axis=1)):
        distance.Set(float(depth), i)
    sc.save()
    print(path, flush=True)
    return render_usd(
        path,
        folder / "screen",
        start=0,
        end=len(frames) - 1,
        fps=FPS,
        resolution=(width, width * 9 // 16),
        samples=spp,
        environment=path.with_name("desk.usda"),
        studio_lights=False,
        path_tracing_caches=False,
        texture_streaming=False,
        denoise=True,
        python=python,
        write_png=True,
    )
