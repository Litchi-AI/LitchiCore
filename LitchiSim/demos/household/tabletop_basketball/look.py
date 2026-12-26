"""OVRTX presentation from saved physical states."""

import numpy as np
from pxr import UsdGeom
from scipy.interpolate import PchipInterpolator

from demos.household.watercolor.lighting import render_study
from demos.industrial.measure_board.finishes import Shop, lighting
from demos.industrial.measure_board.surfaces import BENCH

from .court import court
from .net import Mesh
from .objects import basketball, launch, stitches
from .scene import HZ, model


def view(t, mode):
    def smooth(x):
        a = np.clip(x, 0.0, 1.0)
        return a * a * (3.0 - 2 * a)

    def shift(a, b, u):
        return (1 - u[:, None]) * a + u[:, None] * b

    u = smooth((t - 0.15) / 2.3)
    if mode == 0:
        target = shift([0.026, 0, 0.151], [0.019, 0, 0.150], u)
        delta = shift([0.539, -0.69, 0.271], [0.451, -0.666, 0.259], u)
    elif mode == 1:
        near = smooth((t - 1.06) / 0.52)
        ret = smooth((t - 1.71) / 0.98)
        keys = np.array(
            [
                [0, 0.158, 0.13],
                [0.48, 0.156, 0.127],
                [0.98, 0.145, 0.111],
                [1.105, 0.139, 0.118],
                [1.175, 0.116, 0.164],
                [1.245, 0.061, 0.227],
                [1.355, -0.036, 0.257],
                [1.475, -0.125, 0.247],
                [1.555, -0.151, 0.224],
                [1.715, -0.157, 0.179],
                [1.895, -0.14, 0.118],
                [2.08, -0.088, 0.092],
                [2.39, -0.022, 0.083],
                [3.5, 0.001, 0.08],
            ]
        )
        h, z = PchipInterpolator(keys[:, 0], keys[:, 1:], axis=0)(t).T
        target = np.c_[h, h * 0, z]
        delta = shift([0.081, -0.306, 0.091], [0.216, -0.3, 0.126], near) + shift(
            [0, 0, 0], [0.075, -0.114, 0.142], ret
        )
    else:
        target = shift([0.017, 0, 0.157], [0.007, 0, 0.154], u)
        delta = shift([0.213, -0.691, 0.404], [0.33, -0.640, 0.40], u)
    return target + delta, target


def shoot(data, folder, python, times, mode=0, width=1920, spp=20):
    folder.mkdir(parents=True, exist_ok=False)
    path = folder / "game.usdc"
    ids = np.rint(np.array(times) * HZ).astype(int)
    poses = data["poses"][ids]
    net = Mesh()
    sc = Shop(path, model(net=net), poses, 25, worktop=BENCH)
    sc.robots()
    sc.parent = "/World"
    sc.box([0, 1.22, 0.28], [16, 0.11, 2.16], (0.094, 0.163, 0.189), "rubber")
    sc.box([-1.45, 0, 0.28], [0.11, 4, 2.16], (0.087, 0.146, 0.177), "rubber")
    court(sc)
    launch(sc, poses[:, int(data["hinge"])])
    stitches(sc, poses, net)
    basketball(sc)
    eye, focus = view(np.array(times), mode)
    sc.camera(eye, focus, 32.0, aspect=16 / 9)
    cam = UsdGeom.Camera.Get(sc.s, "/World/ReleaseCamera")
    cam.CreateFStopAttr().Set(1430.0)
    fd = cam.CreateFocusDistanceAttr()
    for j, dist in enumerate(np.linalg.norm(eye - focus, axis=1)):
        fd.Set(float(dist), j)
    sc.save()
    lighting(folder / "desk.usda")
    return render_study(
        path,
        folder / "screen",
        len(times),
        python,
        size=(width, width * 9 // 16),
        samples=spp,
    )
