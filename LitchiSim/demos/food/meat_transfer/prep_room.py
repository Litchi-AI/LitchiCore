"""Render-only back counter, glazed backsplash and kitchen lighting."""

import numpy as np
import trimesh as tm
from pxr import Gf, Usd, UsdGeom, UsdLux

from litchisim.render.ovrtx.workshop import BLACK, DARK, ROOT, STEEL

from .counter import revolve
from .model import FLOOR

WINDOW = np.array([-1.38, -0.5, 1.28])
FOCUS = np.array([-0.09, 0.0, 0.02])


def lighting(source):
    # OVRTX suppresses lights on the geometry layer.
    path = source.with_name(source.stem + "_lights.usda")
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    sky = UsdLux.DomeLight.Define(stage, "/Lights/Sky")
    sky.CreateIntensityAttr(70)
    sky.CreateColorAttr((0.83, 0.92, 1.0))

    def panel(name, p, size, power, rgb, target=tuple(FOCUS)):
        light = UsdLux.RectLight.Define(stage, "/Lights/" + name)
        light.CreateWidthAttr(size[0])
        light.CreateHeightAttr(size[1])
        light.CreateIntensityAttr(power)
        light.CreateColorAttr(rgb)
        transform = Gf.Matrix4d().SetLookAt(
            Gf.Vec3d(*p), Gf.Vec3d(*target), Gf.Vec3d(0, 0, 1)
        )
        light.AddTransformOp().Set(transform.GetInverse())

    panel("Window", tuple(WINDOW), (1.12, 1.55), 6100, (1, 0.965, 0.92))
    panel("Strip", (0.22, 0.68, 1.18), (1.1, 0.22), 6400, (1, 0.84, 0.67))
    panel("Bounce", (0.76, -1.28, 0.86), (1.23, 0.86), 1820, (0.88, 0.95, 1))
    panel("Pass", (0.86, 0.24, 0.49), (0.20, 0.92), 3700, (1, 0.94, 0.83))
    # The tube sits in the fixture below the shelf.
    panel("Task", (0.015, 1.07, 0.486), (0.80, 0.05), 9000, (1, 0.90, 0.76), (0.015, 1.12, 0))
    stage.GetRootLayer().Save()
    return path


def room(s):
    s.parent = ROOT + "/Prep"
    rng = np.random.default_rng(481)
    # The grouted wall face is at y=1.24. Brackets meet the tile faces.
    s.box([0, 1.26, 0.50], [4.8, 0.04, 2.81], (0.23, 0.25, 0.23), "")
    for row in range(15):
        z = -0.25 + 0.13 * row
        for col in range(-9, 9):
            x = 0.26 * col + 0.13 * (row % 2)
            c = np.array([0.39, 0.50, 0.455]) * rng.uniform(0.93, 1.05)
            s.box([x, 1.236, z], [0.257, 0.008, 0.127], tuple(c), "")
    s.box([1.56, -0.2, 0.50], [0.05, 2.86, 2.81], (0.31, 0.36, 0.347), "")
    s.box([0, 1.069, -0.49], [2.86, 0.326, 0.83], DARK)
    s.box([0, 1.064, -0.055], [2.88, 0.336, 0.04], STEEL)
    s.box([0, 1.116, 0.515], [2.7, 0.232, 0.026], STEEL)
    for x in (-1.22, -0.43, 0.46, 1.22):
        s.box([x, 1.222, 0.408], [0.038, 0.020, 0.188], DARK)
        s.box([x, 1.116, 0.494], [0.038, 0.192, 0.016], DARK)
        for z in (0.346, 0.471):
            s.disk([x, 1.21, z], 0.006, 0.004, STEEL, axis="y", n=6)

    # Window bars break up the key light in the glaze and on the blade.
    ahead = (FOCUS - WINDOW) / np.linalg.norm(FOCUS - WINDOW)
    across = np.cross(ahead, [0, 0, 1])
    across /= np.linalg.norm(across)
    axes = np.column_stack([across, np.cross(across, ahead), ahead])
    for u, v, w, h in (
        (0, 0, 0.045, 1.55), (0, -0.26, 1.12, 0.035), (0, 0.26, 1.12, 0.035),
        (-0.58, 0, 0.05, 1.62), (0.58, 0, 0.05, 1.62),
        (0, 0.80, 1.21, 0.05), (0, -0.80, 1.21, 0.05),
    ):
        bar = tm.creation.box(extents=[w, h, 0.03])
        points = (bar.vertices + [u, v, 0.03]) @ axes.T + WINDOW
        s.mesh(points, bar.faces, (0.36, 0.37, 0.35))

    # Light fixture, hanging rail and sockets are fixed to the wall and shelf.
    s.box([0.015, 1.07, 0.496], [0.84, 0.07, 0.012], (0.5, 0.51, 0.49))
    for x in (-0.36, 0.40, 0.99):
        s.box([x, 1.217, 0.288], [0.018, 0.030, 0.026], STEEL)
    s.box([0.315, 1.196, 0.288], [1.45, 0.012, 0.012], STEEL)
    for x, drop, r in ((0.60, 0.19, 0.036), (0.72, 0.215, 0.044), (0.84, 0.17, 0.03)):
        s.wire([[x, 1.197, 0.296], [x, 1.186, 0.299], [x, 1.180, 0.288],
                [x, 1.180, 0.288 - drop]], 0.0032, STEEL)
        revolve(s, [x, 1.180, 0.288 - drop - 0.6 * r],
                [(0, 0), (0.6 * r, 0.08 * r), (r, 0.6 * r), (0.95 * r, 0.6 * r),
                 (0.55 * r, 0.13 * r), (0, 0.06 * r)], STEEL)
    for x in (-0.62, 0.93):
        s.box([x, 1.2295, 0.12], [0.146, 0.007, 0.086], (0.66, 0.655, 0.62), "")
        for side in (-0.036, 0.036):
            s.box([x + side, 1.2255, 0.12], [0.052, 0.003, 0.058], (0.56, 0.555, 0.53), "")
            for hole in (-0.011, 0.011):
                s.box([x + side + hole, 1.2238, 0.12], [0.004, 0.002, 0.012], BLACK, "")

    # Working clutter on the main table, outside the measured arm sweep.
    revolve(s, [-0.575, 0.335, FLOOR],
            [(0, 0), (0.047, 0), (0.054, 0.006), (0.056, 0.055), (0.051, 0.078),
             (0.054, 0.084), (0.049, 0.084), (0.046, 0.076), (0, 0.062)],
            (0.50, 0.44, 0.35), "")
    revolve(s, [-0.575, 0.335, FLOOR],
            [(0, 0.0625), (0.03, 0.066), (0.0465, 0.0625)], (0.74, 0.73, 0.70), "")
    revolve(s, [-0.700, 0.300, FLOOR],
            [(0, 0), (0.03, 0), (0.031, 0.012), (0.022, 0.05), (0.026, 0.095),
             (0.023, 0.11), (0.027, 0.135), (0.02, 0.155), (0, 0.16)],
            (0.17, 0.075, 0.032), "")
    # A folded side towel: soft loops with two woven stripes near the hem.
    for layer in range(4):
        z = FLOOR + 0.004 + 0.0075 * layer
        t = np.linspace(-1, 1, 25)
        for lo, hi, col in ((-1, -0.80, (0.62, 0.60, 0.54)), (-0.80, -0.72, (0.10, 0.17, 0.25)),
                            (-0.72, -0.64, (0.62, 0.60, 0.54)), (-0.64, -0.56, (0.10, 0.17, 0.25)),
                            (-0.56, 1, (0.62, 0.60, 0.54))):
            edge = np.array([lo, hi]) * (0.092 - 0.002 * layer)
            wave = 0.0008 * np.sin(5 * t + layer)
            half = 0.0036 * np.sqrt(np.clip(1 - np.abs(t) ** 12, 0, 1))
            x = 0.066 * t + 0.0012 * layer
            loop = np.r_[np.c_[x, z + wave + half], np.c_[x, z + wave - half][::-1]]
            n = len(loop)
            v = np.vstack([np.c_[loop[:, 0], np.full(n, y), loop[:, 1]] for y in edge])
            i = np.arange(n)
            j = (i + 1) % n
            f = np.r_[np.c_[i, j, j + n], np.c_[i, j + n, i + n]]
            a = np.deg2rad(17)
            turn = np.array([[np.cos(a), np.sin(a), 0], [-np.sin(a), np.cos(a), 0], [0, 0, 1]])
            s.mesh(v @ turn + [-0.60, 0.075, 0], f, col, "rubber", smooth=True)

    # The lower counter and the shelf carry small stacks of enamel prep bowls.
    teal = (0.037, 0.17, 0.15)
    enamel = (0.76, 0.69, 0.52)
    copper = (0.54, 0.21, 0.075)
    for x, z, count, col in (
        (-1.12, 0.528, 4, teal),
        (-0.89, 0.528, 3, enamel),
        (0.64, 0.528, 5, enamel),
        (1.01, -0.035, 3, teal),
        (-0.46, -0.035, 6, enamel),
    ):
        for i in range(count):
            p = [x + rng.uniform(-0.001, 0.001), 1.109, z + i * 0.019]
            revolve(s, p, [(0, 0), (0.045, 0), (0.054, 0.008), (0.085, 0.067),
                           (0.085, 0.07), (0.082, 0.071), (0.077, 0.065),
                           (0.049, 0.012), (0.04, 0.007), (0, 0.007)], col, "")

    for x, z, r, h, col in (
        (-1.05, -0.035, 0.135, 0.202, STEEL),
        (-0.735, -0.035, 0.110, 0.124, STEEL),
        (0.55, -0.035, 0.14, 0.175, STEEL),
        (-0.18, 0.528, 0.094, 0.154, copper),
        (0.12, 0.528, 0.089, 0.115, copper),
        (1.00, 0.528, 0.105, 0.209, STEEL),
    ):
        y = 1.068 if z < 0 else 1.116
        revolve(s, [x, y, z], [(0, 0), (r - 0.012, 0), (r, 0.007), (r, h - 0.006),
                               (r + 0.004, h - 0.003), (r + 0.002, h),
                               (r - 0.003, h), (r - 0.003, 0.012), (0, 0.012)], col)
        revolve(s, [x, y, z + h], [(0, 0), (r, 0), (r, 0.003), (r - 0.017, 0.004),
                                   (r - 0.043, 0.013), (0, 0.014)], col)
        s.disk([x, y, z + h + 0.022], 0.015, 0.017, DARK, "rubber")
        for sign in (-1, 1):
            s.wire([[x + sign * (r + a), y + b, z + h - 0.035 + a * 0.3]
                    for a, b in [(-0.004, -0.027), (0.021, -0.027), (0.028, -0.02),
                                 (0.028, 0.02), (0.021, 0.027), (-0.004, 0.027)]],
                   0.004, STEEL)
    for i in range(6):
        x = 0.467 * (i - 2.5)
        s.box([x, 0.896, -0.505], [0.461, 0.02, 0.77], (0.22, 0.26, 0.269))
        s.box([x, 0.862, -0.177], [0.22, 0.014, 0.015], STEEL)
        for side in (-1, 1):
            s.box([x + side * 0.097, 0.8775, -0.177], [0.014, 0.017, 0.015], STEEL)
