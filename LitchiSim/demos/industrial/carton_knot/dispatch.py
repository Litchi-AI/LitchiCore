"""Render-only shipping bay beyond the back edge of the packing bench."""

import numpy as np
from pxr import Gf, UsdLux

from litchisim.render.ovrtx.film import area_light, new_stage
from litchisim.render.ovrtx.workshop import DARK, ROOT, STEEL

RACK = (0.035, 0.089, 0.124)
BEAM = (0.48, 0.118, 0.034)
WALL = (0.44, 0.47, 0.46)


def lighting(path):
    stage = new_stage(path, fps=25.0)
    # Cool high window to camera left and a warmer linear packing light.
    centre = (0, 0, 0.18)
    area_light(stage, "/Bay/Window", (1.55, 1.45), (-0.82, -1.25, 1.56),
               centre, 4840, (0.90, 0.95, 1.0))
    area_light(stage, "/Bay/Task", (1.35, 0.37), (0.32, 0.55, 1.66),
               centre, 5450, (1.0, 0.85, 0.69))
    area_light(stage, "/Bay/Bounce", (1.2, 0.95), (1.5, -0.50, 1.08),
               centre, 1080, (1.0, 0.95, 0.87))
    area_light(stage, "/Bay/Front", (1.6, 0.78), (0.2, -1.05, 0.65),
               centre, 740, (1.0, 0.92, 0.83))
    area_light(stage, "/Bay/Aisle", (1.18, 0.46), (0.25, 0.64, 1.97),
               (0.18, 1.18, 0.23), 2550, (0.84, 0.913, 1.0))
    area_light(stage, "/Bay/FarWindow", (1.47, 0.87), (-0.23, 0.9, 1.11),
               centre, 710, (0.95, 0.97, 1.0))
    sky = UsdLux.DomeLight.Define(stage, "/Bay/Ambient")
    sky.CreateIntensityAttr(126)
    sky.CreateColorAttr(Gf.Vec3f(0.88, 0.92, 1.0))
    stage.GetRootLayer().Save()
    return path


def dispatch_rack(s):
    s.parent = ROOT
    s.box([0, 1.86, 0.64], [6, 0.08, 3.0], WALL, "rubber")
    for j in range(-7, 8):
        s.box([j * 0.4, 1.818, 0.64], [0.006, 0.006, 2.96], DARK, "rubber")
    for x in (-1.62, -0.54, 0.54, 1.62):
        s.box([x, 1.01, 0.54], [0.054, 0.055, 2.73], RACK)
        s.box([x, 1.53, 0.54], [0.054, 0.055, 2.73], RACK)
        for z in np.arange(-0.67, 1.77, 0.065):
            s.box([x, 0.982, z], [0.013, 0.002, 0.029], (0.008, 0.015, 0.019), "rubber")
    browns = [(0.35, 0.202, 0.11), (0.48, 0.29, 0.141), (0.41, 0.25, 0.12)]
    for row, z in enumerate((-0.59, -0.105, 0.43, 1.025, 1.60)):
        s.box([0, 1.27, z - 0.022], [3.22, 0.45, 0.044], STEEL)
        s.box([0, 1.02, z - 0.028], [3.22, 0.048, 0.056], BEAM)
        for x in (-1.62, -0.54, 0.54, 1.62):
            s.box([x, 0.98, z - 0.028], [0.084, 0.01, 0.084], BEAM)
            for zz in (z - 0.046, z - 0.01):
                s.disk([x, 0.973, zz], 0.008, 0.006, STEEL, axis="y", n=6)
        for i in range(9):
            n = i + 4 * row
            if n % 7 == 2:
                continue
            x = (i - 4) * 0.36 + (n % 3 - 1) * 0.01
            y = 1.067 + 0.015 * (n % 4)
            if (row, i) in ((1, 3), (2, 6), (2, 3)):
                _parts_bin(s, x, y, z)
                continue
            if (row, i) in ((1, 6), (2, 2), (1, 4)):
                for k in range(13):
                    s.box([x, y + 0.16 + 0.01 * np.sin(k), z + 0.011 + k * 0.022],
                          [0.31, 0.338, 0.021], browns[k % 3], "rubber")
                continue
            h = 0.312 if (row, i) == (2, 4) else 0.222 + 0.041 * (n % 5)
            s.box([x, y + 0.19, z + h / 2], [0.29, 0.38, h], browns[n % 3], "rubber")
            s.box([x, y + 0.19, z + h], [0.05, 0.381, 0.0007], (0.31, 0.153, 0.051), "")
            s.box(
                [x, y - 0.0002, z + h - 0.039], [0.05, 0.0007, 0.078],
                (0.31, 0.153, 0.051), "",
            )
            if n % 4 != 3 and (row, i) not in ((2, 4), (2, 5)):
                s.box([x + (-1) ** n * 0.057, y - 0.001, z + h * 0.42],
                      [0.116, 0.001, 0.078], (0.73, 0.71, 0.66), "label")


def _parts_bin(s, x, y, z):
    blue = (0.043, 0.131, 0.146) if x > 0.2 else (0.025, 0.108, 0.149)
    for i in range(2):
        centre = z + 0.09 + i * 0.183
        s.box([x, y + 0.19, centre], [0.314, 0.38, 0.18], blue, "")
        for offset in (-0.072, 0.075, 0.085):
            s.box([x, y + 0.19, centre + offset], [0.329, 0.4, 0.008], blue, "")
        for offset in (-0.142, -0.097, 0.097, 0.142):
            s.box([x + offset, y, centre], [0.006, 0.013, 0.179], blue, "")
        s.box([x, y - 0.002, centre + 0.046], [0.113, 0.006, 0.029], DARK, "rubber")
        s.box([x, y - 0.006, centre - 0.019], [0.116, 0.002, 0.078], WALL, "label")
