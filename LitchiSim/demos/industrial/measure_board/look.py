"""Replay measured poses, moving steel and progressive pencil deposits at 25 Hz."""

from pathlib import Path

import numpy as np
from pxr import UsdGeom

from demos.household.watercolor.lighting import render_study

from .finishes import Shop, lighting
from .scene import model
from .simulate import FPS
from .surfaces import BENCH, graphite, ribbon, stage
from .tools import housing, pencil, workshop


def camera(frames):
    t = frames / FPS
    u = np.clip((t - 1.58) / 1.72, 0.0, 1.0)
    u = (u * u * (3 - 2 * u))[:, None]
    target = np.array([0.153, 0.011, 0.073]) + u * [-0.125, 0.0, -0.010]
    eye = target + np.array([0.182, -0.232, 0.171]) + u * [0.081, -0.129, 0.186]
    near = (t >= 3.76) & (t < 5.92)
    v = np.clip((t[near] - 3.76) / 2.16, 0.0, 1.0)[:, None]
    target[near] = np.array([0.006, -0.002, 0.039]) + v * [-0.004, -0.006, 0]
    eye[near] = (
        target[near] + np.array([-0.103, -0.112, 0.123]) + v * [0.013, 0.008, -0.008]
    )
    tail = t >= 5.92
    v = np.clip((t[tail] - 6.25) / 1.55, 0, 1)
    v = (v * v * (3 - 2 * v))[:, None]
    target[tail] = np.array([0.005, 0.026, 0.074]) + v * [-0.046, 0.025, 0.005]
    eye[tail] = (
        target[tail] + np.array([0.264, -0.392, 0.36]) + v * [0.031, 0.02, 0.005]
    )
    return eye, target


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
        fstop.Set((15.0 if close else 6.3) * 100.0, j)
    sc.save()
    lighting(folder / "desk.usda")
    print(path, flush=True)
    return render_study(
        path,
        folder / "screen",
        len(frames),
        python,
        size=(width, width * 9 // 16),
        samples=spp,
    )
