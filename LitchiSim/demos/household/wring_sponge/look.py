"""Studio daylight on native state replays."""

import numpy as np

from demos.household.watercolor.lighting import render_study
from demos.industrial.insole_trimming.replay import Replay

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
    eye = np.array([-0.59, -0.369, 0.476]) + ((u - v)[:, None]) * [0.038, 0.013, -0.021]
    focus = np.array([0.0, -0.020, 0.128]) + ((u - v)[:, None]) * [0.0, -0.046, 0.034]
    # Look into the bowl for the dip, then show the runoff from the side.
    start, end = 2.71 + SOAK + ROLL, 6.62 + SOAK + ROLL
    washing = (t >= 3.04) & (t < start)
    q = np.clip((t[washing] - 3.26) / 0.80, 0, 1) - np.clip(
        (t[washing] - 5.62) / 1.04, 0, 1
    )
    q = (q * q * (3 - 2 * q))[:, None]
    eye[washing] = [-0.291, -0.285, 0.400] + q * [0.045, 0.016, -0.096]
    focus[washing] = [0.0, -0.105, 0.151] + q * [0.0, 0.0, -0.085]
    close = (t >= start) & (t < end)
    p = ((t[close] - start) / (end - start))[:, None]
    eye[close] = np.array([0.407, -0.236, 0.323]) + p * [-0.028, -0.008, -0.011]
    focus[close] = np.array([0.0, -0.102, 0.173]) + p * [0.0, 0.0, -0.012]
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
    sc.save()
    print(path, flush=True)
    return render_study(
        path,
        folder / "screen",
        len(frames),
        python,
        size=(width, width * 9 // 16),
        samples=spp,
    )
