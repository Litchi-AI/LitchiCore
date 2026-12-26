"""Procedural film print and counter grain, no external image assets."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter


def carrier_print():
    # Front panel on the left. The remaining panels see plain film on the right.
    rng = np.random.default_rng(218)
    h, w = 1536, 2048
    rgba = np.empty((h, w, 4), np.uint8)
    rgba[:, :, :3] = (236, 247, 242)
    y, x = np.mgrid[:h, :w].astype(np.float32)
    fold = np.sin(0.19 * x + 0.002 * y + 1.2 * np.sin(0.043 * x + 0.006 * y))
    alpha = (
        53
        - 15 * np.clip((y - 1100) / 240, 0.0, 1.0)
        + 7 * fold
        + 5 * np.cos(0.66 * x - 0.023 * y)
        + rng.normal(0, 2, x.shape)
    )
    rgba[:, :, 3] = np.clip(alpha, 0, 255).astype(np.uint8)
    image = Image.fromarray(rgba)
    draw = ImageDraw.Draw(image)
    ink = (11, 97, 73, 237)
    # Two oranges on a twig. All ink lives in the material coordinates.
    draw.ellipse((423, 869, 526, 972), fill=ink)
    draw.ellipse((508, 885, 596, 973), fill=ink, outline=(237, 253, 247, 185), width=6)
    draw.polygon([(481, 881), (486, 842), (499, 845), (490, 884)], fill=ink)
    draw.polygon(
        [(489, 855), (514, 832), (552, 824), (582, 829), (561, 852), (528, 862), (502, 861)], fill=ink
    )
    draw.polygon([(481, 853), (466, 821), (441, 806), (416, 803), (423, 825), (448, 848)], fill=ink)
    draw.arc((443, 888, 502, 952), 180, 254, fill=(244, 255, 251, 202), width=6)

    def font(size):
        for path in ("DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"):
            try:
                return ImageFont.truetype(path, size)
            except OSError:
                pass
        return ImageFont.load_default(size=size)

    draw.text((512, 1019), "LITCHI", font=font(72), anchor="mm", fill=ink)
    draw.text((512, 1074), "M A R K E T", font=font(30), anchor="mm", fill=ink)
    for yy, width in ((1408, 9), (1427, 4)):
        draw.line((0, yy, w, yy), fill=(11, 97, 73, 166), width=width)
    return np.asarray(image)


def film_uv(chart):
    x, y, z = chart.T
    u = 0.015 + 0.47 * x + 0.5 * np.clip(y * 80, 0, 1)
    return np.column_stack((u, 0.03 + 0.58 * z))


def wood():
    rng = np.random.default_rng(172)
    shape = (1280, 2400)
    y, x = np.mgrid[: shape[0], : shape[1]].astype(np.float32)
    t = (
        y
        + 5 * np.sin(0.004 * x + 0.007 * y)
        + 2 * np.sin(0.013 * x - 0.052 * y)
        + 0.31 * np.sin(0.6 * y + 0.042 * x)
    )
    grain = 1.0 + 0.035 * np.sin(0.71 * t) + 0.032 * np.sin(0.16 * t + 0.86 * np.sin(0.029 * x))
    grain += 0.52 * gaussian_filter(rng.normal(size=shape), (0.65, 18))
    grain += rng.normal(0, 0.018, shape) + 0.036 * rng.normal(size=16)[(y // 80).astype(int)]
    grain[np.mod(y, 80) == 0] *= 0.90
    return Image.fromarray(np.clip(grain[:, :, None] * [190, 151, 108], 0, 255).astype(np.uint8))


def coords(mesh, uv):
    from pxr import Sdf, UsdGeom, Vt

    attr = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
        "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex
    )
    attr.Set(Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(uv, np.float32)))


def surface(stage, name, color, rough=0.45, metal=0.0, texture=None, opacity=False, coat=0.0):
    from demos.laboratory.trash_bag.export_replay import _material
    from pxr import Sdf, UsdShade

    material = _material(stage, name, color, rough)
    path = str(material.GetPath())
    surface = UsdShade.Shader.Get(stage, path + "/Surface")
    for key, value in (("metallic", metal), ("clearcoat", coat), ("clearcoatRoughness", 0.16)):
        surface.CreateInput(key, Sdf.ValueTypeNames.Float).Set(value)
    if texture:
        reader = UsdShade.Shader.Define(stage, path + "/Uv")
        reader.CreateIdAttr("UsdPrimvarReader_float2")
        reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
        tex = UsdShade.Shader.Define(stage, path + "/Print")
        tex.CreateIdAttr("UsdUVTexture")
        tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath("./" + Path(texture).name))
        tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
        tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), "result")
        surface.GetInput("diffuseColor").ConnectToSource(tex.ConnectableAPI(), "rgb")
        if opacity:
            surface.CreateInput("opacity", Sdf.ValueTypeNames.Float).ConnectToSource(
                tex.ConnectableAPI(), "a"
            )
    return material


def wrinkles(stage, material, output):
    """Sub-grid creases in film coordinates. Keep the collision and render vertices unchanged."""
    from pxr import Sdf, UsdShade

    y, x = np.mgrid[:768, :1024].astype(np.float32)
    a = 0.43 * x + 0.84 * np.sin(0.11 * x + 0.068 * y) + 0.18 * np.sin(0.33 * y)
    b = 0.26 * x + 0.047 * y + 0.6 * np.sin(0.065 * x - 0.079 * y)
    dx = 0.078 * np.sin(a) + 0.041 * np.sin(2.98 * a) + 0.056 * np.sin(2.0 * b)
    dy = 0.023 * np.sin(b) + 0.019 * np.cos(0.94 * y + 0.22 * x)
    n = np.stack([dx, dy, np.sqrt(1.0 - dx**2 - dy**2)], axis=2)
    Image.fromarray(np.uint8((n + 1) * 127.5)).save(output / "creases.png")
    path = str(material.GetPath())
    shader = UsdShade.Shader.Get(stage, path + "/Surface")
    tex = UsdShade.Shader.Define(stage, path + "/Creases")
    tex.CreateIdAttr("UsdUVTexture")
    tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath("./creases.png"))
    tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("raw")
    tex.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set((2.0, 2.0, 2.0, 1.0))
    tex.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set((-1.0, -1.0, -1.0, 0.0))
    reader = UsdShade.Shader.Get(stage, path + "/Uv")
    tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), "result")
    shader.CreateInput("normal", Sdf.ValueTypeNames.Normal3f).ConnectToSource(tex.ConnectableAPI(), "rgb")
