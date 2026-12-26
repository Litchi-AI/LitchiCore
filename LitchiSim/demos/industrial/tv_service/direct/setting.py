"""E617 repair station. The cabinet and all of its details use the recorded workpiece transform."""

from pathlib import Path

import numpy as np
import trimesh as tm
from PIL import Image, ImageDraw
from pxr import Gf, Sdf, UsdLux, UsdShade
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter

from demos.food.lime_slicing.citrus import material, surface
from litchisim.render.ovrtx.film import area_light, new_stage
from litchisim.render.ovrtx.hand_pair import shape
from litchisim.render.ovrtx.workshop import BLACK, DARK, STEEL, WHITE

from .fixtures import kit, shop
from .model import P1, ZPAD

ABS = (0.043, 0.057, 0.057)
RIM = (0.025, 0.03, 0.036)
VENT = (0.003, 0.004, 0.005)
GOLD = (0.59, 0.392, 0.107)


def maps(folder):
    """Generate the lacquer, foam and an abstract display without source imagery."""
    rng = np.random.default_rng(617)
    folder.mkdir(exist_ok=True)

    def noise(hw, sigma):
        n = gaussian_filter(rng.standard_normal(hw, dtype="f"), sigma, mode="wrap")
        return n / max(n.std(), 1e-6)

    def save(name, values):
        img = Image.fromarray(np.clip(values + 0.5, 0, 255).astype("uint8"))
        img.save(folder / (name + ".png"))

    hw = (576, 1024)
    y, x = np.indices(hw, dtype="f") / np.array(hw)[:, None, None]
    # Low-frequency blue light and violet folds measured on the powered LCD.
    # The artwork is generated here, independently of the programme in the clip.
    blue = np.exp(-((x - 0.57 - 0.14 * y) ** 2 / 0.019 + (y - 0.72) ** 2 / 0.31))
    haze = noise(hw, 17) * 0.07 + 0.025 * noise(hw, 4)
    image = [7, 13, 31] + (blue * (0.65 + haze))[..., None] * [12, 67, 143]
    for cx, cy, rx, ry, slope, color in [
        (0.26, 0.50, 0.16, 0.55, 0.22, [69, 70, 105]),
        (0.93, 0.54, 0.12, 0.40, -0.31, [55, 43, 72]),
        (0.71, 0.16, 0.14, 0.06, 0.88, [63, 49, 72]),
    ]:
        t = x - cx - (y - cy) * slope
        radius = (t / rx) ** 2 + ((y - cy) / ry) ** 2
        light = np.exp(-radius * (1 + haze)) * (1 + 0.20 * np.sin(21 * t + 2 * y))
        image += light[..., None] * color
    image += (blue * noise(hw, (2, 5)))[..., None] * [3, 5, 9]
    save("display", image)

    hw = (1024, 1024)
    for name, rgb, relief in [
        ("desk", [60, 64, 64], 0.083),
        ("pad", [45, 66, 79], 0.055),
        ("shell", [78, 88, 84], 0.026),
    ]:
        grain = noise(hw, 0.43) + 0.48 * noise(hw, (3, 11)) + 0.55 * noise(hw, 13)
        save(name, rgb + grain[..., None] * relief * 68)
        dy, dx = np.gradient(grain * relief)
        normal = np.stack([-dx, -dy, np.ones(hw)], -1)
        save(
            name + "_n",
            127.5 * (1 + normal / np.linalg.norm(normal, axis=-1, keepdims=True)),
        )
    # Scuffs and broken patches in the lacquer expose the lighter undercoat.
    desk = Image.open(folder / "desk.png").convert("RGB")
    marks = ImageDraw.Draw(desk)
    for start in rng.integers(3, 1020, (650, 2)):
        tone = rng.integers(63, 117)
        dx, dy = rng.normal(0, 5, 2)
        marks.line(
            [tuple(start), tuple(start + [dx, dy])], fill=(tone + 6, tone, tone - 6)
        )
    desk.save(folder / "desk.png")
    # Creased, stitched work cloth extends beyond the raised support under the TV.
    y, x = np.indices(hw, dtype="f") / hw[0]
    wear = noise(hw, 0.7) * 3 + noise(hw, 25) * 3.2
    edge = np.minimum.reduce([x, 1 - x, y, 1 - y])
    seam = (abs(edge - 0.014) < 0.002) | (abs(x - 0.5) < 0.0015)
    wear += 14 * seam - 16 * (edge < 0.01) - 9 * np.exp(-abs(x - 0.493) * 120)
    cloth = [44, 66, 80] + wear[..., None]
    for x0 in (0.062, 0.938):
        label = (abs(x - x0) < 0.024) & (abs(y - 0.085) < 0.012)
        cloth[label] = [166, 101, 76] + wear[label, None] * 2
    for n in range(21):
        a = n * 2.4
        cx, cy = 0.5 + np.cos(a) * n * 0.003, 0.834 + np.sin(a) * n * 0.004
        dot = np.hypot(x - cx, (y - cy) * 0.76) < rng.uniform(0.002, 0.008)
        cloth[dot] = [186, 150, 85] if n > 4 else [137, 69, 40]
    save("cloth", cloth)

    sticker = Image.new("RGB", (172, 80), (41, 46, 47))
    ink = ImageDraw.Draw(sticker)
    ink.multiline_text(
        (5, 3),
        "TV    LED   16 : 9\nINPUT   HDMI   USB   AV\n\nS/N   E617    24-19",
        fill="#cdcfc5",
    )
    for i in rng.integers(5, 165, 63):
        ink.line((i, 35, i, 44), fill="#cdcfc5")
    sticker.save(folder / "plate.png")


def surfaces(b):
    stage = b.s
    folder = Path(stage.GetRootLayer().realPath).parent / "maps"
    maps(folder)
    faces = np.array([[0, 1, 2], [0, 2, 3]])
    uv = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], "f")

    def finish(name, center, width, height, roughness, repeat=1.0):
        # A negative height puts the active side of the LCD on the front (-Z) face.
        corners = np.c_[(uv - 0.5) * [width, height], np.zeros(4)] + center
        parent = "/World/" if name in ("desk", "pad", "cloth") else "/World/work/"
        mat = material(
            stage, folder, name, roughness, name not in ("display", "plate", "cloth")
        )
        surface(stage, parent + name, corners, faces, mat, uv * repeat)
        return mat

    finish("desk", [0, 0, 0.00004], 1.88, 1.488, 0.245, 3)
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
        Gf.Vec4f(1.14, 1.14, 1.14, 1)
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
        shape(b.mesh, m, m.geom(name).id, b.parent, hue, "rubber")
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
            b.box([x, -0.124, 0.015], [0.07, 0.044, 0.006], RIM)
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
        b.box([x - 0.022, -0.111, 0.01825], [0.012, 0.008, 0.0005], WHITE, "")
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
    b.box([0.219, 0.064, 0.03242], [0.04, 0.024, 0.0008], (0.64, 0.62, 0.52), "")
    for x in (0.16, 0.18, 0.20):
        b.box([x, 0.031, 0.03363], [0.013, 0.005, 0.00026], VENT)


def station(b, m):
    b.parent = "/World"
    for name, hue in (("desk", RIM), ("mat", (0.029, 0.056, 0.089))):
        shape(b.mesh, m, m.geom(name).id, b.parent, hue, "rubber")
    # The mirror reflects the actual arms, table and moving cabinet in the scene.
    silver = (0.781, 0.80, 0.82)
    glass = tm.creation.box(extents=[1.06, 0.005, 0.636])
    glass.apply_transform(tm.transformations.rotation_matrix(-0.18, [1, 0, 0]))
    b.mesh(glass.vertices + [0, 0.608, 0.333], glass.faces, silver, "mirror")
    lamp = (0.92, 0.95, 1.0)
    for color, finish, key, value in [
        (silver, "mirror", "roughness", 0.036),
        (silver, "mirror", "metallic", 1.0),
        (lamp, "lamp", "emissiveColor", Gf.Vec3f(22, 26, 32)),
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
    for name, eye, aim, size, power, tint in [
        (
            "BenchLamp",
            (-0.47, 0.165, 0.406),
            (-0.495, -0.1, 0),
            (0.19, 0.12),
            6400,
            (1.0, 0.901, 0.753),
        ),
        (
            "ToolLamp",
            (0.719, -0.023, 0.61),
            (0.575, -0.118, 0),
            (0.19, 0.26),
            4800,
            (0.87, 0.931, 1.0),
        ),
        (
            "Lamp",
            (-0.523, 0.17, 0.74),
            (-0.075, -0.025, 0.104),
            (0.35, 0.74),
            4320,
            (1.0, 0.901, 0.767),
        ),
        (
            "Strip",
            (-0.121, 0.495, 0.535),
            (-0.12, 0.158, 0.17),
            (0.719, 0.087),
            7400,
            (0.972, 0.982, 1.0),
        ),
        (
            "Fill",
            (0.475, -0.315, 0.688),
            (0.02, 0.05, 0.116),
            (0.49, 0.63),
            1680,
            (1.0, 0.921, 0.821),
        ),
    ]:
        area_light(stage, "/World/" + name, size, eye, aim, power, tint)
    bounce = UsdLux.DomeLight.Define(stage, "/World/Bounce")
    bounce.CreateIntensityAttr(185)
    bounce.CreateColorAttr(Gf.Vec3f(0.86, 0.922, 1))
    for name, orientation, angle, power, tint in [
        ("Softbox", (20, -31, 12), 32, 740, (0.904, 0.974, 1)),
        ("Window", (-24, 38, -18), 53, 360, (1, 0.936, 0.851)),
    ]:
        light = UsdLux.DistantLight.Define(stage, "/World/" + name)
        light.CreateIntensityAttr(power)
        light.CreateColorAttr(Gf.Vec3f(*tint))
        light.CreateAngleAttr(angle)
        light.AddRotateXYZOp().Set(Gf.Vec3f(*orientation))
    stage.GetRootLayer().Save()


def dress(bench, model):
    station(bench, model)
    kit(bench)
    shop(bench)
    cabinet(bench, model)
    surfaces(bench)
    lighting(Path(bench.s.GetRootLayer().realPath).with_name("lights.usda"))
