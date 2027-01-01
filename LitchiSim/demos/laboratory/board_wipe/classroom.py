"""Render-only layers for the chalkboard. The wall is at y=0.03 m, the slate at y=0."""

import numpy as np
import trimesh
from pxr import Gf, Sdf, UsdGeom

from litchisim.render.ovrtx.task_sets import shot
from litchisim.render.ovrtx.workshop import STEEL, Workshop

from .surfaces import finishes

OAK = (0.34, 0.157, 0.066)
PAPER = (0.72, 0.66, 0.52)
INK = (0.038, 0.079, 0.101)


def _views(stage, manifest, stills):
    """Cut between bands on integer source frames."""
    camera = manifest["cameras"][0]["prim_name"]
    frames, fps = manifest["frames"], manifest["fps"]
    views = [
        (0, (0.06, -2.67, 2.49), (-1.245, 0, 1.808), 25.5),
        (7, (0.13, -0.97, 2.01), (-1.128, -0.016, 1.857), 12.0),
        (13.5, (-0.22, -1.58, 1.71), (-1.109, -0.018, 1.767), 15.6),
        (17.5, (0.073, -2.47, 2.20), (-1.229, 0, 1.79), 25.2),
    ]
    cuts = [(round(t * fps), eye, aim, fov) for t, eye, aim, fov in views if round(t * fps) < frames]
    starts = []
    for i, (start, eye, aim, fov) in enumerate(cuts):
        last = cuts[i + 1][0] - 1 if i + 1 < len(cuts) else frames - 1
        times = [j for j, k in enumerate(stills) if start <= k <= last] if stills else (start, last)
        if times:
            starts.append(times[0])
        for frame in times:
            shot(stage, camera, eye, aim, fov, 16 / 9, frame)
            lens = stage.OverridePrim("/World/" + camera)
            # USD expresses lens dimensions in tenths of a scene unit.
            distance = np.linalg.norm(np.subtract(eye, aim))
            lens.CreateAttribute("focusDistance", Sdf.ValueTypeNames.Float).Set(distance, frame)
            lens.CreateAttribute("fStop", Sdf.ValueTypeNames.Float).Set((320, 1400, 690, 310)[i], frame)
    return starts


def _lights(stage):
    def panel(name, eye, aim, size, power, color):
        lamp = stage.DefinePrim("/Classroom/" + name, "RectLight")
        mat = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*aim), Gf.Vec3d(0, 0, 1)).GetInverse()
        UsdGeom.Xformable(lamp).AddTransformOp().Set(mat)
        for attr, value in zip(("width", "height", "intensity"), (*size, power), strict=True):
            lamp.CreateAttribute("inputs:" + attr, Sdf.ValueTypeNames.Float).Set(value)
        lamp.CreateAttribute("inputs:color", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
        lamp.CreateAttribute("inputs:normalize", Sdf.ValueTypeNames.Bool).Set(False)

    sunlight = stage.DefinePrim("/Classroom/Sun", "DistantLight")
    sun = Gf.Matrix4d().SetLookAt(Gf.Vec3d(-3.64, -1.83, 2.68), Gf.Vec3d(-1.5, 0, 1.78), Gf.Vec3d(0, 0, 1))
    UsdGeom.Xformable(sunlight).AddTransformOp().Set(sun.GetInverse())
    sunlight.CreateAttribute("inputs:angle", Sdf.ValueTypeNames.Float).Set(5.35)
    sunlight.CreateAttribute("inputs:intensity", Sdf.ValueTypeNames.Float).Set(844)
    sunlight.CreateAttribute("inputs:color", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(1, 0.866, 0.68))
    panel("Windows", (0.89, -1.72, 2.71), (-1.05, 0, 1.82), (1.62, 1.34), 6230, (0.84, 0.92, 1))
    panel("BoardLamp", (-1.25, -0.36, 2.80), (-1.15, 0, 1.76), (1.87, 0.13), 4870, (1, 0.80, 0.55))
    panel("Bounce", (-3.73, -1.58, 2.48), (-1.1, 0, 1.75), (1.89, 1.51), 2550, (0.89, 0.95, 1))
    panel("Clerestory", (-1.32, -2.89, 2.79), (-1.07, 0, 1.68), (1.85, 0.41), 1980, (0.78, 0.90, 1.0))
    dome = stage.DefinePrim("/Classroom/Sky", "DomeLight")
    dome.CreateAttribute("inputs:intensity", Sdf.ValueTypeNames.Float).Set(156)


def _room(w):
    """Textbooks, chalk tin and a wall rail beyond the left end of the board."""
    b = w.box
    # Thin plies show through on the unbanded edge.
    b((-2.56, -0.087, 1.331), (1.019, 0.234, 0.031), OAK, "")
    for i, factor in enumerate((0.72, 1.21, 0.91, 0.81, 1.12, 0.69)):
        b((-2.56, -0.204, 1.318 + 0.0049 * i), (1.019, 0.0006, 0.0021),
          tuple(v * factor for v in OAK), "")
    for x in (-2.92, -2.16):
        b((x, 0.019, 1.216), (0.025, 0.018, 0.201), INK)
        b((x, -0.067, 1.308), (0.025, 0.188, 0.012), INK)
    for j, (h, c) in enumerate([(0.279, INK), (0.256, (0.48, 0.13, 0.052)),
                                (0.268, (0.09, 0.23, 0.21)), (0.248, OAK)]):
        x = -2.47 + 0.046 * j
        y = -0.09 + 0.009 * np.sin(j * 3.7)
        b((x, y, 1.347 + h / 2), (0.038, 0.16, h - 0.008), PAPER, "")
        for dx in (-0.020, 0.020):
            b((x + dx, y, 1.347 + h / 2), (0.003, 0.172, h), c, "")
        b((x, y - 0.084, 1.347 + h / 2), (0.043, 0.004, h), c, "")
        label = 1.35 + (0.72, 0.64, 0.72, 0.53)[j] * h
        for k in range(3 + j % 2):
            b((x, y - 0.088, label + 0.008 * k - 0.012), (0.021 - k * 0.002, 0.0008, 0.0017), INK, "")
        b((x, y - 0.087, label), (0.032, 0.002, 0.047 + 0.006 * (j % 2)), PAPER, "")
        b((x, y - 0.087, 1.371), (0.041, 0.002, 0.004), PAPER, "")
    w.disk((-2.175, -0.09, 1.407), 0.044, 0.12, STEEL)
    for z in (1.352, 1.463):
        w.disk((-2.175, -0.09, z), 0.046, 0.004, STEEL)
    w.disk((-2.175, -0.09, 1.467), 0.040, 0.001, INK, "")
    for j in range(5):
        x = -2.175 + 0.023 * np.cos(1.26 * j)
        y = -0.09 + 0.023 * np.sin(1.26 * j)
        tip = 1.521 + 0.025 * np.sin(j * 2.2 + 0.6)
        w.disk((x, y, (tip + 1.377) / 2), 0.004, tip - 1.377, OAK if j % 2 else INK, "", n=6)
        cone = trimesh.creation.cone(0.004, 0.012, sections=12)
        w.mesh(cone.vertices + (x, y, tip), cone.faces, PAPER)
        w.disk((x, y, tip + 0.011), 0.0009, 0.004, INK, "", n=8)
    # A beech classroom triangle hanging from a brass peg.
    brass = (0.55, 0.329, 0.09)
    beech = (0.55, 0.302, 0.103)
    x, z = -2.191, 1.691
    b((x, 0.010, z + 0.080), (0.204, 0.012, 0.024), beech, "")
    b((x - 0.09, 0.010, z - 0.011), (0.024, 0.012, 0.159), beech, "")
    v = np.array([[u, y, v] for y in (0.004, 0.016)
                  for u, v in [(-0.102, -0.091), (-0.068, -0.091), (0.102, 0.068), (0.067, 0.068)]])
    f = [(0, 1, 2), (0, 2, 3), (4, 6, 5), (4, 7, 6), (1, 5, 6), (1, 6, 2), (3, 7, 4), (3, 4, 0)]
    w.mesh(v + [x, 0, z], f, beech)
    for k in range(39):
        b((x - 0.095 + k * 0.005, 0.0038, z + 0.087), (0.0008, 0.0005, 0.009 if k % 2 else 0.005), INK, "")
    w.disk((x - 0.017, 0.010, z + 0.061), 0.007, 0.040, brass, axis="y")
    w.disk((x - 0.017, -0.010, z + 0.061), 0.010, 0.004, brass, axis="y")
    b((-2.95, 0.022, 1.198), (1.89, 0.016, 0.034), OAK, "")
    b((-1.998, -0.007, 1.85), (0.003, 0.002, 1.2), STEEL)
    for z in (1.288, 2.413):
        w.disk((-1.987, -0.0075, z), 0.004, 0.003, INK, axis="y", n=12)
    # Off-camera window rebates intercept the raking sun, not the camera.
    for z in (1.10, 2.22, 2.79):
        b((-3.51, -1.55, z), (0.09, 3.08, 0.076), PAPER, "")
    for y in (-0.58, -1.23, -1.99, -2.75):
        b((-3.51, y, 1.96), (0.09, 0.065, 1.75), PAPER, "")
    b((0, -1.5, 3.12), (7.8, 3.1, 0.04), (0.73, 0.715, 0.66), "")
    b((0, -1.5, -0.02), (7.8, 3.1, 0.04), OAK, "")


def _palette(stage, manifest):
    palette = {
        "board_field": (0.64, 0), "board_outer": (0.64, 0),
        "eraser_felt_face": (0.94, 0), "eraser_felt": (0.96, 0), "eraser_backing": (0.39, 0),
        "clock_rim": (0.27, 0.18), "clock": (0.23, 0.075), "tray": (0.28, 0.78), "frame": (0.39, 0.71),
        "wall": (0.95, 0), "dado": (0.37, 0),
    }
    for item in manifest["objects"]:
        name = item["name"]
        rough, metal = palette.get(name, (0.335, 0) if name.startswith("panda_") else (0.78, 0))
        surf = stage.OverridePrim("/World/" + item["prim_name"] + "/Looks/Material/Surface")
        surf.CreateAttribute("inputs:roughness", Sdf.ValueTypeNames.Float).Set(rough)
        surf.CreateAttribute("inputs:metallic", Sdf.ValueTypeNames.Float).Set(metal)
        if name == "clock" or name.startswith("panda_"):
            surf.CreateAttribute("inputs:clearcoat", Sdf.ValueTypeNames.Float).Set(0.53 if name == "clock" else 0.065)
            coat_roughness = 0.11 if name == "clock" else 0.24
            surf.CreateAttribute("inputs:clearcoatRoughness", Sdf.ValueTypeNames.Float).Set(coat_roughness)


def classroom(folder, manifest, bundle, source_view, stills):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "room.usdc"
    w = Workshop(path, manifest["frames"])
    w.s.SetTimeCodesPerSecond(manifest["fps"])
    w.s.SetFramesPerSecond(manifest["fps"])
    w.parent = "/Classroom/Furniture"
    _room(w)
    w.flush()
    _lights(w.s)
    _palette(w.s, manifest)
    finishes(w.s, folder, bundle, manifest)
    starts = [0] if source_view else _views(w.s, manifest, stills)
    w.s.GetRootLayer().Save()
    return path, starts
