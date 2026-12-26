"""OVRTX replay from recorded joint and free-body poses, at physical speed."""

from pathlib import Path

import numpy as np
from pxr import UsdGeom

from demos.household.watercolor.lighting import render_study
from demos.industrial.measure_board.finishes import Shop, lighting
from demos.industrial.measure_board.surfaces import BENCH
from demos.industrial.measure_board.tools import workshop

from .scene import M, model
from .simulate import FPS
from .tools import hammer, nail, plank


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


def shoot(d, folder, python, *, frames=None, width=1920, spp=24, rig=None, view=None):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    path = folder / "nail.usdc"
    frames = np.arange(len(d["poses"])) if frames is None else np.asarray(frames)
    sc = Shop(
        path, model() if rig is None else rig, d["poses"][frames], FPS, worktop=BENCH
    )
    sc.robots()
    plank(sc)
    if rig is not None:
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
    if view is None:
        eyes, targets = camera(frames)
        stops = np.where(
            (frames < 30) | ((frames >= 91) & (frames < 117)), 715.0, 1830.0
        )
    else:
        eyes, targets, stops = view(frames)
    sc.camera(eyes, targets, 32.0, aspect=16 / 9)
    cam = UsdGeom.Camera.Get(sc.s, "/World/ReleaseCamera")
    fstop = cam.CreateFStopAttr()
    focus = cam.CreateFocusDistanceAttr()
    for j in range(len(frames)):
        focus.Set(float(np.linalg.norm(targets[j] - eyes[j])), j)
        fstop.Set(float(stops[j]), j)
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
