"""Local colour, roughness and micro-normal maps for the presentation layer."""

from pathlib import Path

import numpy as np
from PIL import Image
from pxr import Gf, Sdf, UsdShade

from litchisim.render.ovrtx.solids import smoothstep, unit


def _field(seed, width, height):
    rng = np.random.default_rng(seed)

    def noise(w, h):
        raw = rng.standard_normal((h, w), dtype=np.float32)
        return np.asarray(Image.fromarray(raw).resize((width, height), Image.Resampling.BICUBIC))

    y, x = np.mgrid[:height, :width].astype(np.float32)
    return x / width, y / height, noise


def crumb():
    """Rounded air cells with real depth. Their raised walls brown before the hollows."""
    width, height = 2048, 1728
    x, y, noise = _field(1782, width, height)
    rng = np.random.default_rng(905)
    cloud = noise(11, 9)
    fibres = noise(893, 652)
    # Cell radii in texels, about 20 per millimetre. Most are pinholes and a few reach 3 mm.
    depth = np.zeros((height, width), np.float32)
    sway = 1 + .24 * noise(150, 126) + .1 * noise(400, 340)
    for r in np.clip(rng.lognormal(1.62, .6, 13000), 2.5, 29):
        cx, cy, turn = rng.uniform((0, 0, 0), (width, height, np.pi))
        long, short = r * rng.uniform(1, 1.4), r * rng.uniform(.78, 1)
        reach = int(1.3 * long) + 2
        patch = np.s_[max(int(cy) - reach, 0):min(int(cy) + reach, height),
                      max(int(cx) - reach, 0):min(int(cx) + reach, width)]
        dy, dx = np.mgrid[patch] - np.array([cy, cx])[:, None, None]
        u, v = dx * np.cos(turn) + dy * np.sin(turn), dy * np.cos(turn) - dx * np.sin(turn)
        bowl = smoothstep(1 - ((u / long) ** 2 + (v / short) ** 2) * sway[patch])
        depth[patch] = np.maximum(depth[patch], .62 * r * bowl)
    hollow = 1 - np.exp(-depth / 6)
    edge = np.maximum(abs(x - .5), abs(y - .5))
    edge = np.maximum(edge, np.hypot(x - .5, np.minimum(y - .31, 0.)) - .045)
    edge = smoothstep((edge - .335 + .014 * cloud) * 6.5)
    baked = (.3 + .15 * cloud + .13 * noise(33, 26) + .1 * noise(105, 90)) * (1 - .55 * hollow) + 1.12 * edge
    rgb = [240, 209, 160] + 7 * fibres[..., None] - baked[..., None] * [36, 56, 66] - hollow[..., None] * [47, 62, 72]
    return rgb, .78 + .1 * hollow + .03 * fibres, .4 * fibres - depth


def crust():
    """Thin golden skin with fine blisters, darker towards the crown."""
    x, y, noise = _field(479, 1024, 864)
    blister = noise(250, 211) + .5 * noise(510, 430)
    crease = np.exp(-(noise(74, 40) / .16) ** 2)
    colour = 9 * noise(24, 20) + 5 * noise(83, 70) + 4 * blister - 9 * crease + 22 * (y - .5)
    return [181, 118, 61] + colour[..., None] * [1, 1.05, .85], .62 + .04 * blister, .42 * blister - .5 * crease


def oak():
    x, y, noise = _field(86, 3072, 2048)
    figure = noise(6, 17)
    grain = noise(30, 1215)
    pore = noise(370, 1940)
    joint = np.minimum((y * 13) % 1, 1 - (y * 13) % 1)
    seam = np.exp(-(joint / .009) ** 2)
    wave = np.sin(670 * y + 2 * figure + 1.4 * noise(5, 27))
    stain = np.exp(-((np.hypot((x - .386) * 1.35, (y - .53) * .9) - .034) / .0013) ** 2)
    tint = 6 * figure + 5 * wave + 7 * grain + 6 * pore - 42 * seam - 14 * stain
    tint += np.repeat(np.linspace(-6, 6, 13)[[4, 3, 7, 10, 1, 8, 2, 12, 4, 3, 7, 0, 5]], 158)[:2048, None]
    return [145, 96, 61] + tint[..., None], .42 + .035 * grain + .04 * figure, .07 * pore + .09 * grain - .35 * seam


def brushed():
    """Long draw marks, a soft handling trace and a narrow rolled edge highlight."""
    x, y, noise = _field(325, 2048, 1224)
    lines = noise(5, 1210) + .5 * noise(15, 1130) + .16 * noise(120, 1190)
    wipe = noise(6, 6)
    r = np.hypot((x - .92) * 1.45, (y - .26) * .92)
    trace = np.exp(-(r / .064) ** 2) * (.6 + .4 * np.cos(1530 * r + wipe))
    bevel = 4 * smoothstep(np.minimum(x, 1 - x) * 86) * smoothstep(np.minimum(y, 1 - y) * 52)
    # Rolled shoulder and two shallow stamped bands in the metal skin.
    bands = sum(np.exp(-((y - j) / .007) ** 2) for j in (.083, .881, .909))
    bevel += 4.8 * bands * smoothstep((np.minimum(x, 1 - x) - .029) * 27)
    rgb = [152, 177, 197] + (8 * lines + 3 * wipe - 8 * bands)[..., None]
    return rgb, .31 + .035 * lines + .014 * wipe + .13 * trace, bevel + .08 * lines


def linen():
    """Ecru cotton with narrow indigo stripes woven in both directions."""
    x, y, noise = _field(43, 1536, 1536)
    warp, weft = np.sin(x * (420 * np.pi)), np.sin(y * (420 * np.pi))
    col = np.abs(x % .5 - .25)
    row = np.abs(y % .5 - .25)
    ink = sum((r < .018) | (abs(r - .034) < .004) for r in (col, row))
    grain = noise(1002, 1002)
    weave = warp * weft + .46 * grain
    rgb = [202, 188, 162] - ink[..., None] * [75, 50, 29] + 12 * weave[..., None]
    return rgb, .84 + .03 * grain, .59 * weave


def earthenware():
    """Iron-rich specks and a dipped glaze leaving the foot exposed."""
    x, y, noise = _field(159, 1024, 1024)
    clay = noise(310, 291)
    spots = smoothstep((clay - 1.68) * 2.4)
    edge = y + .005 * np.sin(x * 17) + .001 * noise(38, 31)
    foot = smoothstep((edge - .787) * 290)
    line = np.exp(-((edge - .735) / .006) ** 2)
    rgb = [173, 74, 34] + (7 * clay - 91 * spots + 6 * noise(16, 9))[..., None]
    rgb += (foot + line)[..., None] * [30, 70, 64]
    return rgb, .21 + .44 * foot + .038 * clay, .052 * clay + .64 * spots - 1.2 * foot


def grip():
    x, y, noise = _field(245, 384, 512)
    mould = np.exp(-((np.abs((x * 10) % 1 - .5)) / .109) ** 2)
    mould *= smoothstep((np.minimum(y, 1 - y) - .12) * 15) * smoothstep((np.minimum(x, 1 - x) - .08) * 20)
    return [214, 210, 199] - 20 * mould[..., None], .37 + .025 * noise(222, 310), -1.7 * mould


def scale():
    """Printed graduations on the fixed end panel, centred on the existing dial."""
    x, y, noise = _field(33, 640, 1024)
    u, v = (x - .5) * 50, (1 - y) * 80 - 21
    radius, angle = np.hypot(u, v), np.arctan2(u, v)
    step = np.pi / 15
    line = (abs(angle / step - np.rint(angle / step)) < .088)
    major = np.rint(angle / step) % 3 == 0
    ink = line & (abs(angle) < 2.54) & (radius > 18) & (radius < np.where(major, 21.6, 19.6))
    rgb = np.where(ink[..., None], [242, 226, 185], [46, 110, 115])
    return rgb, .255 + .03 * noise(24, 32), .15 * ink


def surface(stage, name, colour, roughness=.4, metal=0., coat=0.):
    """Use sRGB for paint, raw red for roughness and signed tangent slopes for normals."""
    path = "/Breakfast/Finishes/" + name
    material = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path + "/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    types = Sdf.ValueTypeNames
    shader.CreateInput("metallic", types.Float).Set(metal)
    shader.CreateInput("clearcoat", types.Float).Set(coat)
    shader.CreateInput("clearcoatRoughness", types.Float).Set(.19)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    if not callable(colour):
        shader.CreateInput("diffuseColor", types.Color3f).Set(Gf.Vec3f(*colour))
        shader.CreateInput("roughness", types.Float).Set(roughness)
        return material

    directory = Path(stage.GetRootLayer().realPath).parent / "maps"
    directory.mkdir(exist_ok=True)
    reader = UsdShade.Shader.Define(stage, path + "/UV")
    reader.CreateIdAttr("UsdPrimvarReader_float2")
    reader.CreateInput("varname", types.Token).Set("st")
    rgb, rough, relief = colour()
    dy, dx = np.gradient(relief)
    normal = unit(np.stack((-dx, dy, np.ones_like(dx)), axis=-1))
    for channel, data, kind in (
        ("diffuseColor", rgb, types.Color3f),
        ("roughness", rough * 255, types.Float),
        ("normal", 127.5 * (1 + normal), types.Normal3f),
    ):
        file = directory / f"{name}_{channel}.png"
        Image.fromarray(np.uint8(np.clip(data, 0, 255))).save(file, compress_level=1)
        tex = UsdShade.Shader.Define(stage, path + "/" + channel)
        tex.CreateIdAttr("UsdUVTexture")
        tex.CreateInput("file", types.Asset).Set(Sdf.AssetPath("./maps/" + file.name))
        tex.CreateInput("sourceColorSpace", types.Token).Set("sRGB" if channel == "diffuseColor" else "raw")
        tex.CreateInput("st", types.Float2).ConnectToSource(reader.ConnectableAPI(), "result")
        for wrap in ("wrapS", "wrapT"):
            tex.CreateInput(wrap, types.Token).Set("repeat")
        if channel == "normal":
            tex.CreateInput("scale", types.Float4).Set(Gf.Vec4f(2))
            tex.CreateInput("bias", types.Float4).Set(Gf.Vec4f(-1))
        output = "r" if channel == "roughness" else "rgb"
        tex.CreateOutput(output, types.Float if output == "r" else types.Color3f)
        shader.CreateInput(channel, kind).ConnectToSource(tex.ConnectableAPI(), output)
    return material
