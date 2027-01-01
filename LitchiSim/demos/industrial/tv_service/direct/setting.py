"""E617 repair station. The cabinet and all of its details use the recorded workpiece transform."""

from pathlib import Path

import numpy as np
import trimesh as tm
from PIL import Image as Image, ImageDraw as ImageDraw
from pxr import Gf, Sdf, UsdLux, UsdShade
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter as gaussian_filter

from demos.food.lime_slicing.citrus import material, surface
from litchisim.render.ovrtx.film import area_light, new_stage
from litchisim.render.ovrtx.hand_pair import shape
from litchisim.render.ovrtx.workshop import BLACK, DARK, STEEL, WHITE

from .finishes import maps as maps
from .fixtures import instruments, kit, rail, shop
from .model import P1, ZPAD

ABS = (0.026, 0.029, 0.034)
RIM = (0.025, 0.03, 0.036)
VENT = (0.003, 0.004, 0.005)
GOLD = (0.59, 0.392, 0.107)


def surfaces(b):
    stage = b.s
    folder = Path(stage.GetRootLayer().realPath).parent / "maps"
    maps(folder)
    faces = np.array([[0, 1, 2], [0, 2, 3]])
    uv = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], "f")

    def coated(name, roughness):
        mat = material(
            stage, folder, name, roughness, name not in ("display", "plate")
        )
        if name != "plate":
            ty = Sdf.ValueTypeNames
            reader = UsdShade.Shader.Get(stage, mat.GetPath().AppendChild("texcoord"))
            tex = UsdShade.Shader.Define(stage, mat.GetPath().AppendChild("rough"))
            tex.CreateIdAttr("UsdUVTexture")
            tex.CreateInput("file", ty.Asset).Set(Sdf.AssetPath(f"./maps/{name}_r.png"))
            tex.CreateInput("sourceColorSpace", ty.Token).Set("raw")
            tex.CreateInput("st", ty.Float2).ConnectToSource(reader.ConnectableAPI(), "result")
            tex.CreateOutput("r", ty.Float)
            shader = UsdShade.Shader.Get(stage, mat.GetPath().AppendChild("surface"))
            shader.GetInput("roughness").ConnectToSource(tex.ConnectableAPI(), "r")
        if name == "seat":
            shader.CreateInput("metallic", ty.Float).Set(0.58)
        return mat

    def finish(name, center, width, height, roughness):
        # A negative height puts the active side of the LCD on the front (-Z) face.
        corners = np.c_[(uv - 0.5) * [width, height], np.zeros(4)] + center
        parent = "/World/" if name in ("desk", "pad", "cloth") else "/World/work/"
        mat = coated(name, roughness)
        surface(stage, parent + name, corners, faces, mat, uv)
        return mat

    b.decals = {
        "seat": coated("seat", 0.45),
        "grip": coated("grip", 0.54),
        "batch": material(stage, folder, "batch", 0.61, False),
        "seal": material(stage, folder, "seal", 0.56, False),
        "bottle": material(stage, folder, "bottle", 0.43, False),
        "drive": material(stage, folder, "drive", 0.37, False),
        "stamp": material(stage, folder, "stamp", 0.59, False),
        "socket": material(stage, folder, "socket", 0.33, False),
    }
    finish("desk", [0, 0, 0.00004], 1.88, 1.488, 0.43)
    finish("cloth", [0, -0.14, 0.00024], 0.696, 0.51, 0.86)
    finish("pad", [0, P1[1], ZPAD + 0.00004], 0.414, 0.314, 0.91)
    finish("shell", [0, 0.044, 0.03204], 0.5, 0.21, 0.54)
    finish("plate", [0, 0.026, 0.04013], 0.062, 0.0288, 0.57)
    lcd = finish("display", [0, 0, -0.01242], 0.556, -0.319, 0.17)
    shader = UsdShade.Shader.Get(stage, lcd.GetPath().AppendChild("surface"))
    tex = UsdShade.Shader.Get(stage, lcd.GetPath().AppendChild("diffuseColor"))
    shader.GetInput("diffuseColor").DisconnectSource()
    shader.GetInput("diffuseColor").Set(Gf.Vec3f(0.006, 0.008, 0.014))
    tex.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(
        Gf.Vec4f(1.04, 1.04, 1.04, 1)
    )
    shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
        tex.ConnectableAPI(), "rgb"
    )


def cabinet(b, m):
    b.parent = "/World/work"
    for name, hue in (
        ("display", ABS),
        ("rear_step", ABS),
        ("rear", ABS),
        ("cover", RIM),
        ("bracket", RIM),
    ):
        shape(b.mesh, m, m.geom(name).id, b.parent, hue, "seat" if name == "bracket" else "rubber")
    b.box([0, 0.164, -0.0124], [0.039, 0.003, 0.0004], WHITE)
    b.box([0.254, 0.164, -0.0124], [0.006, 0.002, 0.0004], (0.93, 0.16, 0.04), "")
    for x in (-0.282, 0.282):
        b.box([x, 0, -0.0124], [0.005, 0.328, 0.00032], RIM)
    for x in np.linspace(-0.268, 0.268, 134):
        if abs(x) > 0.01 and abs(abs(x) - 0.108) > 0.017:
            b.box([x, -0.16908, 0.0015], [0.0024, 0.00016, 0.012], VENT, "rubber")
    for x, w in [(-0.205, 0.094), (0, 0.121), (0.205, 0.094)]:
        b.box([x, -0.124, 0.01252], [w, 0.046, 0.00104], RIM, "rubber")
        for xx in np.linspace(x - w * 0.463, x + w * 0.463, int(w / 0.0048)):
            for y in (-0.133, -0.116):
                b.box([xx, y, 0.01312], [0.00235, 0.0138, 0.0002], VENT, "rubber")
    for s in (-1, 1):
        x = s * 0.108
        if s < 0:
            b.box([x, -0.124, 0.015], [0.07, 0.044, 0.006], RIM, "seat")
        for side in (-1, 1):
            b.box([x + side * 0.0375, -0.124, 0.0142], [0.004, 0.049, 0.0043], RIM)
            b.box([x, -0.124 + side * 0.024, 0.0142], [0.071, 0.0038, 0.0043], RIM)
        for xx in np.linspace(0.099, 0.23, 33):
            for y in (0.098, 0.115, 0.132):
                b.box([s * xx, y, 0.03217], [0.0021, 0.013, 0.00023], VENT, "rubber")
        for y, h in [(0.076, 0.009), (-0.017, 0.021)]:
            x = s * 0.056
            b.disk([x, y, 0.041], 0.012, 0.002, RIM)
            b.disk([x, y, 0.04 + h / 2], 0.0094, h, BLACK, "rubber")
            b.disk([x, y, 0.0403 + h], 0.0088, 0.0006, GOLD if h < 0.01 else DARK)
            b.disk([x, y, 0.04065 + h], 0.0059, 0.00012, VENT, "rubber")
    for x in np.linspace(-0.225, 0.225, 83):
        for y in (-0.049, -0.042, -0.035):
            b.box([x, y, 0.03218], [0.0025, 0.0043, 0.00028], VENT, "rubber")
    for x in (-0.108, 0.108):
        for sign in (-1, 1):
            b.disk([x + 0.028 * sign, -0.14, 0.0182], 0.0028, 0.0004, STEEL, n=6)
        b.box([x - 0.022, -0.111, 0.01825], [0.012, 0.008, 0.0005], WHITE, "stamp")
    # A captive lead ends under the two moulded clips on the same rigid cover.
    cable = [
        [-0.069, 0.058],
        [-0.089, 0.054],
        [-0.115, 0.038],
        [-0.151, 0.029],
        [-0.19, 0.042],
        [-0.22, 0.046],
    ]
    xy = CubicSpline(np.arange(len(cable)), cable)(np.linspace(0, len(cable) - 1, 56))
    b.wire(np.c_[xy, np.full(len(xy), 0.0341)], 0.00194, BLACK)
    for x, y in (cable[1], cable[-1]):
        b.box([x, y, 0.0347], [0.009, 0.013, 0.0053], RIM)
    b.box([0.219, 0.064, 0.03242], [0.04, 0.024, 0.0008], (0.64, 0.62, 0.52), "seal")
    for x in (0.16, 0.18, 0.20):
        b.box([x, 0.031, 0.03363], [0.013, 0.005, 0.00026], VENT, "socket")


def station(b, m):
    b.parent = "/World"
    for name, hue in (("desk", RIM), ("mat", (0.025, 0.043, 0.049))):
        shape(b.mesh, m, m.geom(name).id, b.parent, hue, "rubber")
    # The mirror reflects the actual arms, table and moving cabinet in the scene.
    silver = (0.49, 0.53, 0.55)
    glass = tm.creation.box(extents=[1.06, 0.005, 0.636])
    glass.apply_transform(tm.transformations.rotation_matrix(-0.18, [1, 0, 0]))
    b.mesh(glass.vertices + [0, 0.608, 0.333], glass.faces, silver, "mirror")
    lamp = (0.54, 0.57, 0.60)
    for color, finish, key, value in [
        (silver, "mirror", "roughness", 0.081),
        (silver, "mirror", "metallic", 1.0),
        (lamp, "lamp", "emissiveColor", Gf.Vec3f(0.49, 0.54, 0.57)),
    ]:
        mat = b.coat(color, finish)
        sh = UsdShade.Shader.Get(b.s, mat.GetPath().AppendChild("surface"))
        ty = (
            Sdf.ValueTypeNames.Color3f
            if key == "emissiveColor"
            else Sdf.ValueTypeNames.Float
        )
        sh.CreateInput(key, ty).Set(value)
    for x in (-0.538, 0.538):
        b.box([x, 0.609, 0.335], [0.016, 0.128, 0.654], DARK)
    for z in (0.016, 0.652):
        b.box([0, 0.548 + 0.18 * z, z], [1.08, 0.019, 0.018], RIM)
    b.box([0, 0.579, 0.54], [1.055, 0.035, 0.018], RIM)
    for x in (-0.35, 0, 0.35):
        b.box([x, 0.559, 0.54], [0.338, 0.006, 0.016], lamp, "lamp")
    # Textured work surface and shop walls. The room extends beyond the arm bases.
    wall = (0.42, 0.451, 0.48)
    b.box([0, 0.85, 0.39], [2.46, 0.034, 2.6], wall, "rubber")
    b.box([1.17, 0, 0.38], [0.03, 1.68, 2.4], wall, "rubber")
    b.box([0, 0, -0.77], [3, 3, 0.035], (0.55, 0.55, 0.51), "")
    for x in (-0.82, 0.82):
        for y in (-0.57, 0.57):
            b.box([x, y, -0.4], [0.048, 0.048, 0.7], DARK)
    # Service remote, PCB, a ferrite cable and the wire rack sit outside the manipulation area.
    b.box([-0.526, -0.131, 0.006], [0.038, 0.142, 0.012], RIM, "rubber")
    for i in range(12):
        for j in range(4):
            hue = WHITE if i < 8 else (0.21, 0.23, 0.24)
            if i == 11 and j == 0:
                hue = (0.72, 0.066, 0.021)
            b.box(
                [-0.538 + 0.008 * j, -0.187 + 0.01 * i, 0.013],
                [0.005, 0.004, 0.002],
                hue,
                "rubber",
            )
    b.box([-0.472, -0.145, 0.007], [0.025, 0.128, 0.014], BLACK, "rubber")
    for x in (-0.627,):
        b.box([x, 0.411, 0.002], [0.168, 0.099, 0.004], (0.039, 0.193, 0.123), "")
        for i in range(6):
            cx = x - 0.06 + i * 0.024
            for y in (0.382, 0.411, 0.440):
                b.box([cx, y, 0.0056], [0.013, 0.02, 0.0032], RIM, "rubber")
                for dx in (-0.0084, 0.0084):
                    b.box([cx + dx, y, 0.005], [0.003, 0.019, 0.002], GOLD)
    b.wire(
        [
            [-0.587, 0.373, 0.01],
            [-0.515, 0.291, 0.003],
            [-0.469, 0.294, 0.003],
            [-0.435, 0.318, 0.003],
            [-0.376, 0.342, 0.003],
            [-0.309, 0.364, 0.003],
            [-0.167, 0.451, 0.003],
            [-0.122, 0.539, 0.004],
        ],
        0.002,
        BLACK,
    )
    # Looped test leads on two wall rails.
    rng = np.random.default_rng(617)
    for x in (0.568, 0.633, 0.707, 0.811, 0.891):
        b.disk([x, 0.575, 0.454], 0.006, 0.119, STEEL, axis="y")
        for i in range(7):
            u = np.linspace(-1.25, 4.49, 58)
            h = rng.uniform(0.105, 0.208)
            path = np.c_[
                x
                + rng.uniform(0.014, 0.043) * np.cos(u)
                + rng.uniform(-0.02, 0.02) * np.sin(u * 2),
                0.519 + 0.011 * i + 0.007 * np.cos(u),
                0.454 - h + h * np.sin(u),
            ]
            b.wire(path, 0.0023, (BLACK, DARK, RIM, (0.16, 0.037, 0.028))[i % 4])
            b.box(path[0], [0.012, 0.009, 0.021], STEEL if i % 3 == 0 else BLACK)


def lighting(path):
    stage = new_stage(path, fps=25)
    # A broad, warm work light across the grain and a cool strip over the mirror.
    for name, eye, aim, size, power, tint in [
        ("Task", (-0.534, -0.36, 0.78), (0.1, -0.13, 0.08),
         (0.62, 0.46), 10800, (1.0, 0.846, 0.705)),
        ("Strip", (-0.015, 0.513, 0.536), (-0.07, -0.12, 0.1),
         (0.97, 0.076), 8600, (0.78, 0.90, 1.0)),
        ("Window", (0.717, 0.115, 0.76), (0.16, -0.24, 0.1),
         (0.35, 0.66), 4950, (0.815, 0.903, 1.0)),
        ("BenchStrip", (-0.085, -0.49, 0.447), (0.108, -0.19, 0.116),
         (0.32, 0.037), 9100, (0.87, 0.928, 1.0)),
        ("Rake", (0.35, -0.63, 0.43), (0.13, -0.19, 0.1),
         (0.12, 0.46), 4200, (1.0, 0.934, 0.812)),
    ]:
        area_light(stage, "/World/" + name, size, eye, aim, power, tint)
    bounce = UsdLux.DomeLight.Define(stage, "/World/Bounce")
    bounce.CreateIntensityAttr(135)
    bounce.CreateColorAttr(Gf.Vec3f(0.84, 0.91, 1))
    stage.GetRootLayer().Save()


def dress(bench, model):
    station(bench, model)
    instruments(bench)
    rail(bench)
    kit(bench)
    shop(bench)
    cabinet(bench, model)
    surfaces(bench)
    lighting(Path(bench.s.GetRootLayer().realPath).with_name("lights.usda"))
