"""Photographic set for the bare-glass service. All dimensions are in metres."""

from pathlib import Path

import numpy as np
import trimesh
from PIL import Image, ImageDraw
from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdShade, Vt

from litchisim.render.ovrtx import film


def camera(stage, times):
    """Frame both transfers and lift the eyeline for the higher return arc."""
    def ease(t, duration):
        u = np.clip(t / duration, 0.0, 1.0)
        return u * u * (3.0 - 2.0 * u)

    views = []
    for t in times:
        if 2.6 <= t < 12.7:
            second = ease(t - 5.42, 1.89) - ease(t - 11.03, 1.55)
            high = (1 - ease(t - 2.6, 0.85) + ease(t - 4.9, 1.15)
                    - ease(t - 7.22, 1.37) + ease(t - 10.22, 1.26))
            eye = (0.582 - 0.06 * second, -1.04, 0.335)
            aim = (0.258 - 0.078 * second, -0.209, 0.145 + 0.041 * high)
            focus = (0.313 - 0.191 * second, -0.219, 0.157)
            views.append((eye, aim, focus, 48 - 10 * high, 4.5))
        else:
            up = ease(t - 1.05, 1.04) - ease(t - 12.94, 1.12)
            forward = up if t < 2.6 else 0.0
            aim = (0.25, -0.135 - 0.066 * forward, 0.129 + 0.012 * up + 0.046 * forward)
            focus = (0.25, -0.109 - 0.086 * forward, 0.09 + 0.123 * up)
            views.append(((0.338, -0.829, 0.632), aim, focus, 43 if t < 2.6 else 40, 6.3))
    film.film_camera(stage, "/World/ReleaseCamera", *zip(*views))


def lighting(path, fps):
    stage = film.new_stage(path, fps=fps)
    center = (0.24, -0.16, 0.13)
    film.area_light(stage, "/Daylight", (0.49, 1.08), (-0.55, -0.04, 0.7),
                    center, 5660, (0.955, 0.978, 1.0))
    film.area_light(stage, "/WindowReturn", (0.23, 0.98), (0.80, 0.14, 0.38),
                    center, 3950, (1.0, 0.85, 0.65))
    film.area_light(stage, "/Bounce", (1.4, 0.84), (0.28, -1.18, 0.9),
                    center, 920, (1.0, 0.975, 0.92))
    film.area_light(stage, "/CounterLight", (0.76, 0.073), (-0.478, 0.54, 0.24),
                    (-0.478, 0.23, 0), 2650, (1.0, 0.71, 0.42))
    film.area_light(stage, "/Casement", (0.067, 0.94), (-0.44, -0.57, 0.38),
                    center, 3160, (0.83, 0.94, 1.0))
    dome = UsdLux.DomeLight.Define(stage, "/Sky")
    dome.CreateIntensityAttr(112.0)
    dome.CreateColorAttr(Gf.Vec3f(0.84, 0.92, 1.0))
    stage.GetRootLayer().Save()


def _texture(mat, port, image, strength=1.0):
    path = str(mat.GetPath())
    stage = mat.GetPrim().GetStage()
    surface = UsdShade.Shader.Get(stage, path + "/Surface")
    uv = UsdShade.Shader.Define(stage, path + "/UV")
    uv.CreateIdAttr("UsdPrimvarReader_float2")
    uv.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    node = UsdShade.Shader.Define(stage, path + "/" + port)
    node.CreateIdAttr("UsdUVTexture")
    node.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath("./" + image.name))
    node.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
        uv.CreateOutput("result", Sdf.ValueTypeNames.Float2)
    )
    for wrap in ("wrapS", "wrapT"):
        node.CreateInput(wrap, Sdf.ValueTypeNames.Token).Set("repeat")
    cs = "sRGB" if port == "diffuseColor" else "raw"
    node.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set(cs)
    if port == "normal":
        node.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(
            Gf.Vec4f(2 * strength, 2 * strength, 2, 1)
        )
        node.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set(
            Gf.Vec4f(-strength, -strength, -1, 0)
        )
        surface.CreateInput(port, Sdf.ValueTypeNames.Normal3f)
    scalar = port == "roughness"
    surface.GetInput(port).ConnectToSource(node.CreateOutput(
        "r" if scalar else "rgb",
        Sdf.ValueTypeNames.Float if scalar else Sdf.ValueTypeNames.Float3,
    ))


def _project(mesh, points, tile):
    st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
        "st", Sdf.ValueTypeNames.TexCoord2fArray, "vertex"
    )
    uv = np.asarray(points)[:, :2] / tile + 0.5
    st.Set(Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(uv, np.float32)))


def _noise(rng, n, rows, cols):
    values = rng.standard_normal((rows, cols), dtype=np.float32)
    return np.asarray(Image.fromarray(values).resize((n, n), Image.Resampling.BICUBIC))


def _maps(mat, color, roughness, height):
    folder = Path(mat.GetPrim().GetStage().GetRootLayer().realPath).parent
    dy, dx = np.gradient(height)
    normal = np.stack((-dx, dy, np.ones_like(dx)), axis=-1)
    normal /= np.linalg.norm(normal, axis=2, keepdims=True)
    for channel, values in (
        ("diffuseColor", color),
        ("roughness", roughness),
        ("normal", 127.5 * (normal + 1.0)),
    ):
        target = folder / f"{mat.GetPrim().GetName()}_{channel}.png"
        Image.fromarray(np.clip(values, 0, 255).astype("uint8")).save(target, compress_level=1)
        _texture(mat, channel, target)


def _oak(mat):
    rng = np.random.default_rng(431)
    n = 2048
    x = np.arange(n, dtype=np.float32)[None, :]
    y = x.T + 8.0 * _noise(rng, n, 6, 4) + 1.6 * _noise(rng, n, 32, 10)
    band = (y // 224).astype(int)
    rays = _noise(rng, n, n, 35)
    grain = np.sin(0.42 * y + 2.8 * _noise(rng, n, 42, 5))
    pore = np.maximum(0, 1.2 * rays - 1.35)
    tone = (10 * _noise(rng, n, 125, 9) + 6 * grain + 5 * rays - 23 * pore
            + 10 * np.sin(4.2 * band) - 24 * (y % 224 < 1.1))
    color = np.array([161, 125, 93], np.float32) + tone[..., None] * [1.0, 0.87, 0.68]
    _maps(mat, color, 112 + 7 * rays + 4 * grain, 0.074 * rays - 0.066 * pore)


def satin(stage, mesh):
    """The fixed, 391 × 298 mm appliance deck, in station-local coordinates."""
    from .cradle_stage import _material

    mat = _material(stage, "BrushedDeck", (0.59, 0.59, 0.56), 0.45, 0.73)
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
    points = np.asarray(mesh.GetPointsAttr().Get())
    normals = np.array(mesh.GetNormalsAttr().Get())
    normals[points[:, 2] == points[:, 2].max()] = [0, 0, 1]
    mesh.GetNormalsAttr().Set(film.vec3(normals))
    _project(mesh, points - (0.015, -0.027, 0),
             (0.395, 0.302))
    n = 4096
    rng = np.random.default_rng(741)
    brush = _noise(rng, n, n, 60)
    cloud = _noise(rng, n, 24, 23)
    rough = 119 + brush * 13 + cloud * 5 + 3 * _noise(rng, n, 400, 70)
    # Dry mineral tide marks and handling smudges vary the finish only.
    x = np.linspace(-0.1975, 0.1975, n, dtype=np.float32)[None, :]
    y = np.linspace(0.151, -0.151, n, dtype=np.float32)[:, None]
    for u, v in ((-0.071, 0.049), (0.123, 0.015)):
        r = np.hypot(x - u, y - v)
        rough += np.maximum(0, 1 - abs(r - 0.031) / 0.001) * (13 + cloud * 6)
    scratches = Image.new("L", (n, n))
    draw = ImageDraw.Draw(scratches)
    for x0, y0 in rng.integers(0, n, (950, 2)):
        dx, dy = rng.normal(0, [114, 45])
        draw.line((x0, y0, x0 + dx, y0 + dy), fill=int(rng.integers(6, 52)))
    rough += np.asarray(scratches)
    color = np.array([201, 199, 193], np.float32) + (brush * 4 + cloud * 2)[..., None]
    _maps(mat, color, rough, brush * 0.066)


def shell(stage, material, mesh, part):
    """Fine mould grain in local space, including on the moving finger shells."""
    if not material.GetPrim().GetChild("normal"):
        rng = np.random.default_rng(155)
        fine = rng.standard_normal((1024, 1024), dtype=np.float32)
        patina = _noise(rng, 1024, 27, 18)
        folder = Path(stage.GetRootLayer().realPath).parent
        for channel, values in (
            ("normal", np.dstack((127 + 6 * fine, 127 + 6 * fine.T, 254 + 0 * fine))),
            ("roughness", 91 + 9 * patina + 6 * fine),
        ):
            path = folder / f"Shell_{channel}.png"
            Image.fromarray(values.astype("uint8")).save(path, compress_level=1)
            _texture(material, channel, path)
    # Project each triangle along its dominant axis without splitting its vertices.
    uv = np.empty((len(part.faces), 3, 2), dtype=np.float32)
    axis = np.abs(part.face_normals).argmax(axis=1)
    for i in range(3):
        mask = axis == i
        uv[mask] = np.delete(part.triangles[mask], i, axis=2)
    st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
        "st", Sdf.ValueTypeNames.TexCoord2fArray, "faceVarying"
    )
    st.Set(Vt.Vec2fArray.FromNumpy(uv.reshape(-1, 2) / 0.13))


def _linen(station):
    """A folded cotton drying cloth on the far side of the appliance."""
    from .cradle_stage import _box, _material

    mat = _material(station.stage, "Linen", (0.62, 0.58, 0.47), 0.82)
    station.materials["Linen"] = mat
    rng = np.random.default_rng(410)
    n = 1024
    x = np.arange(n)[None, :]
    thread = (np.sin(x * 1.7) * np.sin(x.T * 1.73)).astype(np.float32)
    stripe = (abs(x - 792) < 14) | (abs(x - 821) < 4) | (abs(x - 844) < 4)
    tint = np.where(stripe[..., None], [60, 91, 90], [175, 169, 145])
    yarn = thread * 11 + _noise(rng, n, 19, 42) * 4 + _noise(rng, n, n, n) * 8
    _maps(mat, tint + yarn[..., None], 183 + yarn, 0.2 * thread)
    for i in range(3):
        cloth = _box((0.206, 0.143, 0.0047), 0.008)
        cloth.vertices[:, 0] += 0.0022 * np.sin(cloth.vertices[:, 1] * 62 + i)
        pos = (-0.229 - i * 0.003, 0.058 + 0.004 * i, -0.0585 + (i + 0.5) * 0.0047)
        mesh = station.put(cloth, np.subtract(pos, station.origin), "Linen",
                           (-0.18 + i * 0.018, [0, 0, 1]))
        _project(mesh, cloth.vertices - (np.asarray(pos) - station.origin), 0.26)


def kitchen(station):
    from .cradle_stage import _box, _lathe, _material, _ring

    mats = station.materials

    def finish(name, color, rough, metal=0.0):
        mats[name] = _material(station.stage, name, color, rough, metal)

    finish("Oak", (0.31, 0.18, 0.09), 0.46)
    _oak(mats["Oak"])
    _linen(station)
    water = UsdShade.Shader.Get(station.stage, "/World/Looks/Water/MDL")
    water.GetInput("glass_color").Set(Gf.Vec3f(0.845, 0.965, 0.992))

    def box(center, size, mat, radius=0.0):
        part = _box(size, radius)
        part.unmerge_vertices()
        mesh = station.put(part, np.subtract(center, station.origin), mat)
        if mat == "Oak":
            _project(mesh, mesh.GetPointsAttr().Get(), 1.77)

    # The worktop touches the existing appliance feet. Leave all fittings intact.
    box((0.25, -0.20, -0.084), (3.65, 1.73, 0.051), "Oak")
    finish("Grout", (0.22, 0.24, 0.21), 0.82)
    box((0.25, 0.709, 0.65), (3.65, 0.048, 1.60), "Grout")
    box((0.25, 0.675, -0.05), (3.65, 0.020, 0.085), "Steel")
    for i, gain in enumerate((0.88, 1.0, 1.04, 0.97, 0.93)):
        finish(f"Glaze{i}", np.array([0.103, 0.188, 0.17]) * gain, 0.31)
    rng = np.random.default_rng(52)
    for row in range(10):
        for col in range(-8, 9):
            box((0.21 * col + 0.105 * (row % 2), 0.68, 0.045 + row * 0.105),
                (0.208, 0.01, 0.103), f"Glaze{rng.integers(5)}", 0.003)
    box((-0.478, 0.575, 0.267), (0.84, 0.2, 0.030), "Oak", 0.005)
    for x in (-0.812, -0.128):
        box((x, 0.591, 0.243), (0.028, 0.168, 0.018), "Black", 0.002)
        box((x, 0.667, 0.177), (0.028, 0.016, 0.114), "Black", 0.002)

    finish("Ivory", (0.70, 0.64, 0.51), 0.25)
    finish("Celadon", (0.065, 0.156, 0.121), 0.27)
    finish("Biscuit", (0.225, 0.106, 0.05), 0.54)

    def jar(x, y, bottom, r, h, glaze):
        pos = np.array([x, y, bottom]) - station.origin
        station.put(_lathe([(0, 0), (r - 0.008, 0), (r - 0.007, 0.003),
                            (r - 0.002, 0.006), (r, 0.012), (r, h - 0.014),
                            (r - 0.001, h - 0.009), (r - 0.005, h - 0.004),
                            (r - 0.006, h), (0, h)]), pos, glaze)
        for z in (h - 0.024, h - 0.020):
            station.put(_ring(r + 0.0006, 0.0016, 0.0006), pos + (0, 0, z), "Trim")
        station.put(_lathe([(0, h), (r - 0.003, h), (r, h + 0.002),
                            (r - 0.001, h + 0.009), (r - 0.004, h + 0.011),
                            (0.012, h + 0.012), (0, h + 0.012)]), pos, "Biscuit")
        station.put(_lathe([(0, 0), (0.008, 0), (0.009, 0.005), (0.013, 0.01),
                            (0.012, 0.013), (0, 0.014)]), pos + (0, 0, h + 0.012), "Trim")

    def mug(x, y, z, glaze):
        pos = np.array([x, y, z]) - station.origin
        station.put(_lathe([(0, 0), (0.029, 0), (0.029, 0.004), (0.035, 0.007),
                            (0.039, 0.018), (0.043, 0.092), (0.042, 0.094),
                            (0.039, 0.094), (0.038, 0.092), (0.034, 0.019),
                            (0.029, 0.012), (0, 0.012)]), pos, glaze)
        loop = trimesh.creation.torus(0.025, 0.005).apply_scale([0.94, 1.04, 1])
        station.put(loop, pos + (-0.047, 0, 0.05), glaze, (np.pi / 2, [1, 0, 0]))

    box((-0.503, 0.35, -0.05), (0.341, 0.192, 0.017), "Biscuit", 0.021)
    jar(-0.597, 0.379, -0.0415, 0.057, 0.143, "Celadon")
    jar(-0.386, 0.372, -0.0415, 0.043, 0.093, "Celadon")
    mug(-0.466, 0.301, -0.0415, "Ivory")
    jar(0.759, 0.215, -0.0585, 0.053, 0.135, "Ivory")
    jar(-0.48, 0.585, 0.282, 0.060, 0.136, "Ivory")
    mug(-0.308, 0.573, 0.282, "Celadon")
    mug(-0.165, 0.56, 0.282, "Ivory")
