"""Render-only craft room for the saved sweeping episode."""

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade
from scipy.interpolate import CubicSpline

from demos.industrial.insole_trimming.replay import CARBON, CERAMIC, RUBBER, STEEL
from litchisim.render.ovrtx.film import area_light
from litchisim.render.ovrtx.solids import lathe, rounded_box, tube

from .surfaces import textures
from .tools import BEADS, EDGE, GRIP, IVORY, SHELL


WOOD = (0.35, 0.21, 0.108)
MAT = (0.032, 0.13, 0.117)


def daylight(path):
    """Window to the left, desk lamp above the return and a cool room bounce."""
    layer = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(layer, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(layer, 1)
    area_light(layer, "/Window", (0.73, 0.65), (-0.34, 0.42, 0.79),
               (0, 0, 0), 3300, (1.0, 0.96, 0.90))
    area_light(layer, "/Task", (0.57, 0.15), (0.31, 0.45, 0.44),
               (0, 0, 0.01), 2580, (1.0, 0.85, 0.68))
    area_light(layer, "/Bounce", (0.94, 0.45), (-0.055, -0.59, 0.245),
               (0, 0, 0.04), 1250, (0.84, 0.92, 1.0))
    area_light(layer, "/Sidelight", (0.39, 0.55), (-0.46, -0.41, 0.43),
               (0, 0, 0.02), 1810, (1.0, 0.91, 0.81))
    area_light(layer, "/Clerestory", (1.4, 0.85), (0.62, -0.73, 1.48),
               (0.22, -0.18, 0.34), 890, (0.87, 0.93, 1.0))
    sky = UsdLux.DomeLight.Define(layer, "/Sky")
    sky.CreateIntensityAttr(91)
    sky.CreateColorAttr(Gf.Vec3f(0.80, 0.89, 1.0))
    layer.GetRootLayer().Save()


def _rule(sc):
    """A short brass rule with etched millimetre divisions."""
    angle = np.deg2rad(-9)
    c, s = np.cos(angle), np.sin(angle)
    rotation = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    body = rounded_box((0.21, 0.024, 0.0017), (0, 0, 0.00085), 0.0006)
    offset = [0.158, 0.213, 0]
    sc.mesh(body.v @ rotation.T + offset, body.f, (0.4, 0.28, 0.13), "metal", smooth=True)
    # Engraving follows the same transform as the long edge.
    for i in range(201):
        length = 9 if i % 10 == 0 else 6 if i % 5 == 0 else 3
        u = i - 100
        w = 0.23 if i % 5 == 0 else 0.12
        face = np.array([[u-w, -11, 1.72], [u+w, -11, 1.72],
                         [u+w, length-11, 1.72], [u-w, length-11, 1.72]])
        sc.mesh(face * 0.001 @ rotation.T + offset, [[0, 1, 2], [0, 2, 3]],
                (0.03, 0.024, 0.018), "")


def _shelves(sc):
    brass = (0.42, 0.25, 0.09)
    for k, height in enumerate((0.19, 0.60)):
        sc.box((0, 0.85, height), (1.88, 0.22, 0.033), (0.22, 0.12, 0.055), "")
        for x in (-0.78, 0.0, 0.78):
            sc.box((x, 0.87, height - 0.02), (0.031, 0.18, 0.007), brass)
            sc.box((x, 0.956, height - 0.096), (0.031, 0.008, 0.145), brass)
        for i in range(7):
            x = (i - 3) * 0.252
            h = 0.13 + 0.024 * ((3 * i + k) % 4)
            z = height + 0.0165
            y = 0.85 + 0.011 * np.sin(5 * i + k)
            paper = [(0.27, 0.31, 0.29), (0.46, 0.31, 0.19), (0.54, 0.49, 0.38)]
            if (k, i) in ((0, 2), (0, 5), (1, 0)):
                for j in range(6):
                    u = x - 0.09 + 0.036 * j
                    length = 0.21 + 0.032 * np.cos(i + j)
                    sc.box((u, y, z + length / 2), (0.034, 0.17, length),
                           paper[(2*i+j) % 3], "rubber")
                    sc.box((u, y - 0.086, z + 0.043), (0.034, 0.002, 0.005), brass)
                continue
            sc.box((x, y, z + h / 2), (0.225, 0.18, h), paper[(k+i) % 3], "rubber")
            sc.box((x, y, z + h + 0.009), (0.234, 0.19, 0.018), (0.14, 0.12, 0.08), "")
            sc.box((x, y - 0.092, z + h / 2), (0.091, 0.004, 0.039), brass)
            sc.box((x, y - 0.0945, z + h / 2), (0.079, 0.001, 0.028), IVORY, "rubber")


def room(sc):
    sc.parent = "/World"
    sc.box((0, 0.99, 0.7), (4, 0.06, 3), (0.48, 0.52, 0.46), "rubber")
    sc.box((-1.4, 0, 0.7), (0.06, 1.92, 3), (0.63, 0.59, 0.49), "rubber")
    _shelves(sc)
    _rule(sc)
    sc.box((-0.16, 0.332, 0.001), (0.37, 0.30, 0.002), MAT, "rubber")
    for x, y, c in [(-0.180, 0.234, (0.5, 0.11, 0.07)),
                    (-0.123, 0.250, (0.08, 0.21, 0.22)),
                    (-0.084, 0.216, (0.68, 0.48, 0.22))]:
        core = [(5, 0), (20, 0), (21, 0.9), (21, 3.6), (20.3, 4.0), (9, 4.0),
                (9, 58), (20.3, 58), (21, 58.5), (21, 61), (20, 62), (5, 62), (5, 0)]
        reel = lathe(np.asarray(core) * 0.001, 60)
        sc.mesh(reel.v + [x, y, 0.002], reel.f, (0.56, 0.46, 0.34), "", smooth=True)
        z = np.linspace(4, 58, 158)
        radius = 17.2 + 0.37 * np.sin(z * 2.7) + 0.6 * np.sin((z - 4) * np.pi / 54)
        wind = lathe(np.c_[radius, z] * 0.001, 56)
        sc.mesh(wind.v + [x, y, 0.002], wind.f, c, "rubber", smooth=True)

    # A loose end falls from the front reel and rests on the cutting mat.
    knots = np.array([[-67.4, 216, 18], [-61, 210, 9], [-50, 207, 2.9],
                      [-38, 217, 2.48], [-43, 235, 2.48], [-21, 247, 2.48],
                      [-4, 227, 2.48], [-11, 214, 2.48], [12, 206, 2.48]])
    t = np.linspace(0, len(knots) - 1, 95)
    tail = CubicSpline(np.arange(len(knots)), knots)(t)
    tail[:, 2] = np.interp(t, np.arange(len(knots)), knots[:, 2])
    part = tube(tail * 0.001, 0.00048)
    sc.mesh(part.v, part.f, (0.68, 0.48, 0.22), "rubber", smooth=True)


def finish(sc):
    sc.flush()
    coatings = {
        CERAMIC: ((0.64, 0.668, 0.692), 0.287, 0.02),
        CARBON: ((0.024, 0.036, 0.045), 0.356, 0.24),
        STEEL: ((0.48, 0.51, 0.54), 0.31, 0.85),
        RUBBER: ((0.044, 0.056, 0.063), 0.58, 0),
        IVORY: ((0.78, 0.755, 0.655), 0.32, 0),
        SHELL: ((0.53, 0.62, 0.59), 0.39, 0),
        GRIP: ((0.018, 0.144, 0.136), 0.54, 0),
        EDGE: ((0.035, 0.064, 0.075), 0.55, 0),
    }
    for (color, kind), mat in sc.palette.items():
        surface = UsdShade.Shader.Get(sc.s, mat.GetPath().AppendChild("surface"))
        if color in BEADS:
            # Polished resin has a narrow reflection and a broader worn coat.
            rough = 0.182 + 0.016 * (BEADS.index(color) % 3)
            coatings[color] = (np.array(color) * 0.78 + 0.018, rough, 0)
            for name, value in (("clearcoat", 0.34), ("clearcoatRoughness", 0.22)):
                surface.CreateInput(name, Sdf.ValueTypeNames.Float).Set(value)
        if color in coatings:
            diffuse, roughness, metallic = coatings[color]
            surface.GetInput("diffuseColor").Set(Gf.Vec3f(*map(float, diffuse)))
            surface.GetInput("roughness").Set(roughness)
            surface.GetInput("metallic").Set(metallic)
        elif kind == "rubber" and max(color) < 0.14:
            surface.GetInput("roughness").Set(0.42)
            surface.GetInput("diffuseColor").Set(Gf.Vec3f(*(2.45 * np.array(color)).tolist()))
    enamel = [sc.coat(c, "") for c in (CERAMIC, IVORY, SHELL)]
    pads = [sc.coat(c, "rubber") for c in (GRIP, RUBBER, EDGE)]
    textures(sc, sc.coat(WOOD, "rubber"), sc.coat(MAT, "rubber"), enamel, pads)
