"""The cobbler's bench and its own OVRTX lighting layer."""

from pathlib import Path

import numpy as np
from pxr import Gf, Usd, UsdGeom, UsdLux

IRON = (0.034, 0.066, 0.062)
OAK = (0.245, 0.104, 0.039)
BRASS = (0.55, 0.295, 0.099)


def lamps(path):
    stage = Usd.Stage.CreateNew(str(Path(path).with_name("lights.usda")))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    sky = UsdLux.DomeLight.Define(stage, "/BenchLights/Sky")
    sky.CreateIntensityAttr(208)
    sky.CreateColorAttr((0.72, 0.84, 1.0))
    sun = UsdLux.DistantLight.Define(stage, "/BenchLights/Sun")
    sun.CreateIntensityAttr(630)
    sun.CreateAngleAttr(10)
    sun.CreateColorAttr((1, 0.92, 0.81))
    sun.AddRotateXYZOp().Set(Gf.Vec3f(-18, -36, 8))
    # Window from the camera's left, a high task light, and a strip reflection.
    for name, pos, size, power, color in (
        ("Window", (-1.1, 0.48, 1.48), (1.18, 1.37), 3850, (1, 0.97, 0.92)),
        ("Task", (0.51, -0.44, 1.19), (0.73, 0.28), 7400, (1, 0.83, 0.64)),
        ("Strip", (0.18, 0.88, 0.92), (0.19, 0.74), 1980, (0.84, 0.91, 1)),
        ("Rim", (1.09, -0.57, 0.37), (0.72, 0.36), 2100, (0.75, 0.88, 1)),
    ):
        lamp = UsdLux.RectLight.Define(stage, "/BenchLights/" + name)
        lamp.CreateIntensityAttr(power)
        lamp.CreateWidthAttr(size[0])
        lamp.CreateHeightAttr(size[1])
        lamp.CreateColorAttr(color)
        view = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*pos), Gf.Vec3d(0, 0, 0.1), Gf.Vec3d(0, 0, 1))
        lamp.AddTransformOp().Set(view.GetInverse())
    stage.GetRootLayer().Save()


def spool(scene, x, y, radius, height, thread):
    for z in (0.002, height - 0.002):
        scene.disk([x, y, z], radius, 0.004, OAK, "rubber")
    scene.disk([x, y, height / 2], radius * 0.86, height - 0.008, thread, "rubber")
    scene.disk([x, y, height + 0.0001], 0.005, 0.0002, IRON)
    ring(scene, x, y, height + 0.0001, 0.006, 0.00065, BRASS)
    ring(scene, x, y, height + 0.0001, radius * 0.79, 0.00047, (0.135, 0.06, 0.023))
    for i, z in enumerate(np.linspace(0.006, height - 0.006, 36)):
        shade = (0.71, 0.91, 0.82, 0.84, 0.95)[i % 5]
        color = tuple(c * shade for c in thread)
        scene.disk([x, y, z], radius * 0.876, 0.00082, color, "rubber")


def room(scene):
    scene.parent = "/World/Shop"
    UsdGeom.Xform.Define(scene.s, scene.parent)
    plaster = (0.48, 0.418, 0.331)
    scene.box([0, -1.23, 0.7], [5.0, 0.05, 3], plaster, "rubber")
    for x in (-1.66, 1.66):
        scene.box([x, 0.295, 0.7], [0.05, 3, 3], plaster, "rubber")
        scene.box([x * 0.977, 0.295, -0.71], [0.026, 3, 0.18], OAK)
    scene.box([0, -1.19, -0.71], [3.20, 0.03, 0.18], OAK)
    rng = np.random.default_rng(7)
    for x in (-1.45, -0.45, 0.55, 1.55):
        scene.box([x, -1.166, 0.34], [0.032, 0.038, 2.12], IRON)
    for z in (-0.16, 0.20, 0.56, 0.92, 1.28):
        scene.box([0.05, -1.006, z - 0.015], [3.03, 0.28, 0.03], OAK, "rubber")
        scene.box([0.05, -0.86, z - 0.017], [3.03, 0.012, 0.028], IRON)
        for x in np.arange(-1.30, 1.55, 0.302):
            if rng.random() < 0.24:
                continue
            for i in range(rng.integers(1, 4)):
                y = rng.uniform(-1.026, -0.987)
                base = rng.choice([(0.32, 0.20, 0.10), (0.125, 0.048, 0.027), IRON])
                tint = tuple(base * rng.uniform(0.78, 1.18))
                h = z + 0.1 * i
                scene.box([x, y, h + 0.04], [0.269, 0.204, 0.08], tint, "rubber")
                scene.box([x, y, h + 0.09], [0.273, 0.208, 0.02], tint, "rubber")
                scene.disk([x - 0.072, y + 0.1025, h + 0.046], 0.013, 0.001, BRASS, axis="y")
                scene.disk(
                    [x - 0.072, y + 0.1032, h + 0.046],
                    0.011, 0.0004, (0.009, 0.007, 0.005), axis="y",
                )
                for j in range(4):
                    scene.box(
                        [x + 0.045, y + 0.10265, h + 0.033 + j * 0.007],
                        [rng.uniform(0.034, 0.058), 0.00045, 0.002],
                        IRON, "rubber",
                    )
                scene.box(
                    [x + 0.052, y + 0.1022, h + 0.044],
                    [0.083, 0.0004, 0.035], plaster, "rubber",
                )

    for args in (
        (0.32, 0.131, 0.031, 0.075, (0.32, 0.059, 0.021)),
        (0.284, 0.083, 0.023, 0.052, (0.68, 0.49, 0.25)),
        (0.35, 0.049, 0.025, 0.058, (0.053, 0.045, 0.037)),
    ):
        spool(scene, *args)
    t = np.linspace(0, 1, 55)
    tail = np.c_[
        0.284 - 0.0198 - 0.036 * t,
        0.083 + 0.054 * t + 0.005 * np.sin(2 * np.pi * t),
        0.00042 + 0.014 * np.maximum(1 - 4 * t, 0) ** 2,
    ]
    scene.wire(tail, 0.00041, (0.63, 0.45, 0.23))
    for x, y, n in ((-0.354, 0.25, 2), (-0.255, 0.286, 1)):
        for i in range(n):
            scene.disk([x, y, i * 0.026 + 0.01], 0.042, 0.020, IRON)
            scene.disk([x, y, i * 0.026 + 0.023], 0.043, 0.006, BRASS)
    # Low stacks of skived leather and wax tins against the back of the mat.
    hides = ((0.063, 0.031, 0.017), (0.29, 0.122, 0.048), (0.109, 0.038, 0.017))
    for i, col in enumerate(hides):
        scene.box(
            [-0.104 + 0.006 * i, -0.275 + i * 0.009, 0.0018 + i * 0.0036],
            [0.215, 0.137, 0.0036], col, "rubber",
        )
    for x, y, col in ((0.366, -0.294, (0.118, 0.034, 0.021)), (0.464, -0.306, IRON)):
        scene.disk([x, y, 0.011], 0.041, 0.022, col)
        scene.disk([x, y, 0.023], 0.042, 0.002, BRASS)
        scene.disk([x, y, 0.026], 0.041, 0.004, col)
        scene.disk([x, y, 0.0282], 0.026, 0.0004, (0.57, 0.412, 0.217), "rubber")
        for r in (0.019, 0.022, 0.035):
            ring(scene, x, y, 0.0284, r, 0.00054, col if r < 0.03 else BRASS)
    # Neighbouring holes and pale saddle stitches in a worn leather test strip.
    for i in range(39):
        x = -0.187 + i * 0.0049
        for y in (-0.193, -0.318):
            scene.disk([x, y, 0.01088], 0.00088, 0.00016, IRON, "rubber", n=8)
            if i < 29:
                stitch = [[x, y, 0.01089], [x + 0.00485, y + 0.0005, 0.01089]]
                scene.wire(stitch, 0.00039, (0.57, 0.377, 0.171))
    burnisher(scene)
    scene.parent = "/World"


def ring(scene, x, y, z, radius, thickness, color):
    a = np.linspace(0, 2 * np.pi, 64)
    path = np.c_[x + radius * np.cos(a), y + radius * np.sin(a), z + 0 * a]
    scene.wire(path, thickness, color)


def burnisher(scene):
    """Turned handle with four edge-slicking grooves on the leather scrap."""
    profile = [
        (-83, 1), (-81, 6), (-76, 9), (-69, 11), (-58, 12), (-40, 11),
        (-16, 8), (-9, 8), (-4, 10), (-3, 12), (0, 12), (1, 9), (3, 9),
        (4, 12), (6, 12), (7, 8), (11, 8), (12, 12), (14, 12), (15, 7),
        (20, 7), (21, 12), (23, 12), (24, 8), (31, 8), (32, 12), (35, 12),
        (38, 9), (70, 4), (79, 1),
    ]
    x, r = np.asarray(profile).T * 0.001
    a = np.arange(32) * (np.pi / 16)
    coords = np.broadcast_arrays(x[:, None], np.outer(r, np.cos(a)), np.outer(r, np.sin(a)))
    v = np.stack(coords, axis=-1).reshape(-1, 3)
    v[:, :2] = v[:, :2] @ np.array([[0.96, 0.28], [-0.28, 0.96]])
    i = np.arange(32 * (len(x) - 1))
    j = i + 1 - 32 * (i % 32 == 31)
    f = np.vstack((np.c_[i, j, j + 32], np.c_[i, j + 32, i + 32]))
    scene.mesh(v + [-0.096, -0.256, 0.0228], f, (0.335, 0.132, 0.048), "", smooth=True)
