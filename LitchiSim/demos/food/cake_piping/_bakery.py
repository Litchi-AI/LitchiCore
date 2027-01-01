"""Render-only bakery fittings and lights for the pastry station."""

import numpy as np
import trimesh as tm
from pxr import UsdLux

from demos.food.ice_scooping.visual import bevel, block
from litchisim.render.ovrtx.film import area_light, new_stage

from ._finishes import linen
from .model import FPS

OAK = (0.344, 0.159, 0.067)
PAINT = (0.045, 0.102, 0.096)
PEWTER = (0.36, 0.37, 0.36)
BONE = (0.69, 0.65, 0.56)
COPPER = (0.56, 0.225, 0.102)


def backdrop(bar):
    """The second work surface is across the aisle, behind the cradle."""
    root = "/World/Pantry"

    def trim(p, size, colour=OAK, r=0.004, finish="satin"):
        block(bar, root, p, size, r, colour, finish)

    bar.box([0, -1.79, 0.45], [8, 0.05, 3.32], (0.26, 0.218, 0.182), "vinyl", root)
    for j in range(7):
        for i in range(-12, 13):
            v = (3 * i + 7 * j) % 5 * 0.013
            trim([(i + 0.5 * (j % 2)) * 0.203, -1.758, 0.051 + 0.102 * j],
                 [0.2, 0.014, 0.099], (0.38 + v, 0.399 + v, 0.343 + v), 0.002, "porcelain")
    bar.box([0, -1.48, -0.46], [4.8, 0.56, 0.86], PAINT, "vinyl", root)
    trim([0, -1.46, -0.015], [4.8, 0.579, 0.03])
    trim([0, -1.64, 0.424], [4.5, 0.218, 0.032])
    for i in range(-4, 5):
        x = i * 0.51
        trim([x, -1.19, -0.146], [0.505, 0.02, 0.218], PAINT)
        trim([x, -1.159, -0.126], [0.176, 0.018, 0.013], COPPER, 0.004, "steel")
        for side in [-1, 1]:
            trim([x + side * 0.075, -1.17, -0.126], [0.011, 0.02, 0.011], COPPER, 0.002, "steel")
        trim([x, -1.737, 0.311], [0.021, 0.025, 0.194], PAINT)
        trim([x, -1.65, 0.398], [0.021, 0.192, 0.02], PAINT)

    def bowl(x, y, z, r, colour, finish):
        profile = [(0, 0), (0.47, 0), (0.51, 0.04), (0.52, 0.09),
                   (0.66, 0.16), (0.85, 0.36), (0.97, 0.63), (1.0, 0.65),
                   (0.988, 0.69), (0.95, 0.69), (0.91, 0.58), (0.80, 0.36),
                   (0.64, 0.2), (0.43, 0.117), (0, 0.117)]
        bar.lathe([x, y, z], np.array(profile) * r, colour, finish, root)

    for x, y, z, r, count in [
        (-0.55, -1.46, 0, 0.138, 3), (0.49, -1.478, 0, 0.12, 2),
        (0.105, -1.644, 0.44, 0.085, 4), (0.341, -1.64, 0.44, 0.088, 5),
        (-0.93, -1.64, 0.44, 0.092, 3),
    ]:
        for i in range(count):
            bowl(x, y, z + i * r * 0.21, r, BONE, "porcelain")
    for x, y, r in [(-1.07, -1.382, 0.171), (0.095, -1.4, 0.155), (0.95, -1.4, 0.18)]:
        bowl(x, y, 0, r, COPPER, "polish")
    for x, z, h in [(-0.298, 0, 0.192), (-0.144, 0, 0.14), (-0.48, 0.44, 0.16),
                    (-0.3, 0.44, 0.189), (0.738, 0, 0.202)]:
        p = np.array([x, -1.635 if z else -1.53, z])
        bar.lathe(p, [(0, 0), (0.052, 0), (0.061, 0.009), (0.061, h - 0.019),
                      (0.057, h - 0.009), (0.048, h - 0.006), (0.048, h),
                      (0, h)], BONE if x < -0.2 else PAINT, "porcelain", root)
        bar.cylinder(p + [0, 0, h + 0.008], 0.054, 0.016, OAK, "satin", root)
        bar.cylinder(p + [0, 0, h + 0.021], 0.012, 0.01, COPPER, "steel", root)


def illumination(path):
    stage = new_stage(path, fps=FPS)
    for name, size, position, power, tint in [
        ("Daylight", (0.73, 1.14), (-0.78, -0.157, 1.13), 6440, (1, 0.97, 0.926)),
        ("WorkStrip", (1.22, 0.23), (0.16, -0.92, 0.74), 5920, (1, 0.907, 0.785)),
        ("Rail", (0.84, 0.09), (-0.14, 0.68, 0.79), 3400, (0.95, 0.989, 1)),
        ("Bounce", (0.65, 0.9), (0.71, 0.46, 0.53), 1480, (0.85, 0.94, 1.0)),
    ]:
        area_light(stage, "/Lighting/" + name, size, position, (-0.074, 0, 0.14), power, tint)
    area_light(stage, "/Lighting/Shelf", (2.2, 0.12), (0.1, -1.2, 0.76),
               (0.01, -1.58, 0.22), 1450, (1, 0.825, 0.65))
    UsdLux.DomeLight.Define(stage, "/Lighting/Sky").CreateIntensityAttr(83)
    stage.GetRootLayer().Save()


def utensils(bar):
    """An open crock with a wire whisk and spatula on the back ledge."""
    root = "/World/Baking"
    p = np.array([0.382, -0.566, -0.018])
    bar.lathe(p, [(0, 0), (0.057, 0), (0.063, 0.007), (0.066, 0.136),
                  (0.068, 0.139), (0.068, 0.146), (0.064, 0.149),
                  (0.060, 0.147), (0.058, 0.014), (0, 0.014)], PAINT, "porcelain", root)
    for z in (0.019, 0.024, 0.128, 0.131):
        radius = 0.063 + (z - 0.007) * 0.003 / 0.129
        band = tm.creation.annulus(radius - 0.0001, radius + 0.0002, height=0.001, sections=96)
        bar.mesh(band.vertices + p + [0, 0, z], band.faces, BONE, "satin", root)
    for x, y, angle, height in [(0.017, 0.012, 0.162, 0.148), (-0.009, -0.010, -0.071, 0.108)]:
        stem = p + [x, y, 0.014 + 0.01 * abs(np.sin(angle))]
        c, s = np.cos(angle), np.sin(angle)
        rot = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
        handle = tm.creation.cylinder(radius=0.01, height=height, sections=32)
        bar.mesh((handle.vertices + [0, 0, height / 2]) @ rot.T + stem, handle.faces,
                 OAK if x > 0 else PEWTER, "satin" if x > 0 else "steel", root)
        if x > 0:
            v, faces = bevel([0, 0, 0.184], [0.046, 0.012, 0.082], 0.005)
            bar.mesh(v @ rot.T + stem, faces, (0.49, 0.124, 0.066), "rubber", root, True)
            continue
        for a in np.arange(7) * np.pi / 7:
            wire = tm.creation.torus(major_radius=0.033, minor_radius=0.00088,
                                     major_sections=48, minor_sections=7)
            u, v, w = wire.vertices.T
            u = u * (1 + 0.33 * v / 0.033)
            path = np.c_[u * np.cos(a) - w * np.sin(a), u * np.sin(a) + w * np.cos(a),
                         1.80 * v + 0.163]
            bar.mesh(path @ rot.T + stem, wire.faces, PEWTER, "polish", root, True)

    # A folded checked towel supports a stack of rolled-edge cake tins.
    for layer in range(2):
        v, f = bevel([-0.324 + 0.007 * layer, -0.577, -0.013 + 0.010 * layer],
                     [0.213, 0.156, 0.01], 0.004)
        v[:, 1] += 0.061 * v[:, 0]
        linen(bar, bar.mesh(v, f, BONE, "vinyl", root, True))
    for i in range(3):
        pos = [-0.333 - i * 0.0002, -0.596 + i * 0.0002, 0.002 + i * 0.016]
        bar.lathe(pos, [(0, 0), (0.058, 0), (0.06, 0.003), (0.066, 0.041),
                        (0.068, 0.041), (0.069, 0.043), (0.068, 0.045),
                        (0.0653, 0.045), (0.059, 0.005), (0, 0.005)],
                  PEWTER, "steel", root)
    for x in (0.663, 0.829):
        bar.lathe([x, -1.645, 0.44], [(0, 0), (0.06, 0), (0.069, 0.013),
                  (0.073, 0.13), (0.07, 0.136), (0.067, 0.13), (0.062, 0.018),
                  (0, 0.014)], BONE, "glass", root)
