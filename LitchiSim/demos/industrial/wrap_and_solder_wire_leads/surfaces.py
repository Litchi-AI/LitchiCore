"""The materials of the render and their procedural surface maps.

Every map is drawn from seeded noise and strokes: the wear of a used repair bench (scuffs, scratches, flux burns,
fingermarks), the tool marks of machined metal, the printing on the device. Nothing here is simulated.
"""
from __future__ import annotations

from functools import cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from pxr import Gf, Sdf, UsdShade

from litchisim.render.finish import linear, normal_map, save_map
from litchisim.render.ovrtx.solids import smoothstep

PHOTOS = Path(__file__).resolve().parents[3] / "data/runtime/sets/home_rooms/textures"     # CC0, see its SOURCES.md
font = ImageFont.load_default


def noise(seed, shape, exponent=1.0, stretch=(1.0, 1.0), lo=0.0, hi=np.inf):
    """Periodic unit-variance noise with a power-law spectrum ``k^-exponent`` over ``lo..hi`` cycles per image."""
    h, w = shape
    ky, kx = np.meshgrid(np.fft.fftfreq(h) * h * stretch[0], np.fft.rfftfreq(w) * w * stretch[1], indexing="ij")
    k = np.hypot(kx, ky)
    gain = np.where((k > max(lo, 0.5)) & (k <= hi), np.maximum(k, 1.0) ** -exponent, 0.0)
    spectrum = np.fft.rfft2(np.random.default_rng(seed).standard_normal(shape).astype(np.float32))
    out = np.fft.irfft2(spectrum * gain, s=shape)
    return (out / out.std()).astype(np.float32)


def strokes(seed, shape, count, length, width, curl):
    """Coverage 0..1 of random bent scratches; ``length`` is a range in pixels."""
    h, w = shape
    rng = np.random.default_rng(seed)
    image = Image.new("L", (w, h))
    draw = ImageDraw.Draw(image)
    for _ in range(count):
        x, y = rng.uniform(0, w), rng.uniform(0, h)
        a = rng.uniform(-np.pi, np.pi)
        s = np.exp(rng.uniform(*np.log(length)))
        bend = rng.normal(0, curl) * np.linspace(0, 1, 9)
        px = x + s * np.cumsum(np.cos(a + bend)) / 9
        py = y + s * np.cumsum(np.sin(a + bend)) / 9
        draw.line(list(zip(px, py)), fill=int(rng.uniform(60, 255)), width=int(rng.integers(1, width + 1)))
    return np.asarray(image.filter(ImageFilter.GaussianBlur(0.6)), np.float32) / 255


def ramp(x, a, b):
    """0 below ``a``, 1 above ``b``, smooth between."""
    return smoothstep((x - a) / (b - a))


# ---------------------------------------------------------------- maps: colour (sRGB), roughness and height (pixels)
def esd_mat():
    """The whole bench mat: a teal rubber sheet, paler where hands work, with burns and cuts."""
    shape = (3072, 2048)
    h, w = shape
    rng = np.random.default_rng(4)
    base = np.array([0.25, 0.43, 0.46])
    tone = 1 + 0.035 * noise(1, shape, 1.6) + 0.02 * noise(2, shape, 0.0)
    color = base * tone[..., None]
    wear = ramp(noise(3, shape, 1.4, hi=40), 0.2, 2.2)
    color += 0.07 * wear[..., None] * np.array([1.0, 0.95, 0.9])
    rough = 0.60 + 0.04 * noise(5, shape, 1.0) - 0.10 * wear
    cuts = strokes(6, shape, 420, (20, 700), 2, 0.5)
    color += 0.16 * cuts[..., None]
    burns = np.zeros(shape, np.float32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    wobble = noise(7, shape, 1.2, lo=4)
    for _ in range(26):
        cx, cy, r = rng.uniform(0, w), rng.uniform(0, h), np.exp(rng.uniform(np.log(4), np.log(26)))
        y0, y1, x0, x1 = (int(max(0, v)) for v in (cy - 3 * r, cy + 3 * r, cx - 3 * r, cx + 3 * r))
        part = np.s_[y0:y1, x0:x1]
        d = np.hypot(xx[part] - cx, yy[part] - cy) / r + 0.12 * wobble[part]
        burns[part] = np.maximum(burns[part], 0.7 * np.exp(-((d - 1) / 0.28) ** 2) + 0.45 * (d < 1))
    brown = np.array([0.24, 0.16, 0.09])
    color = color * (1 - 0.75 * burns[..., None]) + 0.75 * burns[..., None] * brown
    rough -= 0.2 * burns
    return color, rough, 0.30 * noise(8, shape, 0.2, hi=700) - 1.2 * cuts


def aluminium():
    """Milled and clear-anodised tooling plate: fine lay along x, scratches, finger grease."""
    shape = (2048, 2048)
    lay = noise(11, shape, 0.4, stretch=(1.0, 40.0))
    grease = ramp(noise(12, shape, 1.5, hi=50), 0.3, 2.2)
    scratch = strokes(13, shape, 260, (30, 900), 2, 0.4)
    tone = 0.58 + 0.012 * lay + 0.015 * noise(14, shape, 1.5) - 0.025 * grease + 0.08 * scratch
    rough = 0.42 + 0.03 * lay + 0.03 * noise(15, shape, 1.2) + 0.05 * grease - 0.08 * scratch
    return tone[..., None] * np.array([0.985, 1.0, 1.015]), rough, 0.05 * lay - 0.5 * scratch


def shell():
    """Painted / moulded robot shells: orange peel, hairline scuffs, hand smudges."""
    shape = (2048, 2048)
    smudge = ramp(noise(21, shape, 1.4, hi=60), 0.4, 2.4)
    scuff = strokes(22, shape, 300, (12, 220), 1, 0.6)
    tone = 1 + 0.006 * noise(23, shape, 1.0) - 0.07 * smudge - 0.16 * scuff
    rough = 0.36 + 0.02 * noise(24, shape, 0.6) + 0.17 * smudge + 0.12 * scuff
    return (np.array([0.82, 0.82, 0.81]) * tone[..., None], rough,
            0.06 * noise(25, shape, 0.6, lo=40, hi=500) - 0.4 * scuff)


def pad():
    """Black finger elastomer: matte, with a trace of dust."""
    shape = (1024, 1024)
    dust = ramp(noise(31, shape, 0.8, hi=300), 1.2, 3.0)
    return (np.array([0.075, 0.075, 0.08]) + 0.10 * dust[..., None], 0.66 + 0.10 * dust,
            0.25 * noise(32, shape, 0.2, hi=300))


def terminal(shape=(2048, 2048), label=np.zeros(1)):
    """Light grey PBT: a spark-eroded mould texture, rubbed shiny and scuffed at places; ``label`` covers it in print."""
    rub = ramp(noise(41, shape, 1.3, hi=30), 0.3, 2.0)
    scuff = strokes(42, shape, 90, (20, 500), 2, 0.5)
    tone = 1 + 0.008 * noise(43, shape, 0.9) + 0.012 * noise(44, shape, 0.0)
    tone -= 0.022 * ramp(noise(48, shape, 1.2, hi=20), 0.2, 2.2)
    color = np.array([0.69, 0.70, 0.675]) * tone[..., None]
    ink = label * (1 - 0.8 * ramp(noise(47, shape, 0.7, lo=30), 0.9, 1.5))
    color = color * (1 - 0.8 * ink[..., None]) + 0.10 * scuff[..., None]
    flux = ramp(noise(49, shape, 0.9, lo=12, hi=150), 3.2, 3.8)              # dried flux specks
    color = color * (1 - flux[..., None] * np.array([0.30, 0.45, 0.68]))
    rub = np.maximum(rub, 2.5 * flux)
    return color, 0.42 - 0.06 * rub + 0.04 * noise(45, shape, 0.5), 0.16 * noise(46, shape, 0.35, lo=60) - 0.5 * scuff


def terminal_front(y, z, posts, names):
    """The block's printed front face: the position numbers under the posts; u runs towards -y, v up."""
    h, w = 1024, int(round(1024 * (y[1] - y[0]) / (z[1] - z[0])))
    s = h / (z[1] - z[0])
    image = Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(image)
    for yy, name in zip(posts, names):
        at = (y[1] - yy) * s
        d.text((at, 0.36 * h), name, font=font(300), fill=255, anchor="mm")
        d.line([(at, 0.02 * h), (at, 0.13 * h)], fill=255, width=22)
    d.text((0.5 * w, 0.80 * h), "300V  10A   22-14 AWG", font=font(130), fill=255, anchor="mm")
    return terminal((h, w), np.asarray(image, np.float32) / 255)


def stainless():
    """Satin stainless: a fine grain along v and light handling marks."""
    shape = (1024, 1024)
    lay = noise(51, shape, 0.3, stretch=(40.0, 1.0))
    scratch = strokes(52, shape, 60, (20, 400), 1, 0.3)
    tone = 0.66 + 0.02 * lay + 0.1 * scratch
    return tone[..., None] * np.array([1.0, 0.99, 0.97]), 0.30 + 0.03 * lay, 0.04 * lay - 0.3 * scratch


def iron(length, tinned):
    """The hot end over its turn (u) and ``length`` (v): a bright tinned end, the burnt flux line, satin iron plating,
    then a stainless barrel with its straw-to-blue heat tint."""
    shape = (2048, 1024)
    z = (1 - (np.arange(shape[0]) + 0.5) / shape[0])[:, None] * length * 1e3       # mm from the apex
    wander = noise(61, shape, 1.3, stretch=(1.0, 3.0), hi=60)
    fine = noise(62, shape, 0.6)
    t = tinned * 1e3
    zz = z + (0.16 + 0.14 * (z < 4)) * wander
    stops = [(0.0, (0.86, 0.86, 0.85)), (t, (0.84, 0.84, 0.82)), (t + 0.35, (0.46, 0.36, 0.25)),
             (2.6, (0.55, 0.43, 0.29)), (3.8, (0.48, 0.38, 0.38)), (5.2, (0.40, 0.42, 0.52)),
             (7.5, (0.55, 0.57, 0.60)), (12.0, (0.64, 0.62, 0.58)), (18.0, (0.62, 0.56, 0.48)),
             (25.0, (0.62, 0.61, 0.60)), (32.0, (0.67, 0.66, 0.64)), (60.0, (0.69, 0.68, 0.66))]
    color = np.stack([np.interp(zz, [s[0] for s in stops], [s[1][c] for s in stops]) for c in range(3)], -1)
    burnt = np.exp(-((zz - t - 0.45) / 0.34) ** 2) * ramp(wander + 0.5 * fine, -1.2, 0.4)
    burnt = np.maximum(burnt, 0.45 * ramp(wander + 0.3 * fine, 1.7, 2.8) * (z > t + 0.3))
    color = color * (1 + 0.03 * fine[..., None]) * (1 - 0.80 * burnt[..., None])
    rough = np.where(zz < t, 0.16, 0.36) + 0.04 * fine + 0.18 * burnt
    return color, rough, 0.10 * fine * (zz > t) + 0.8 * burnt


def device_front(y, z, holes, names):
    """The device's printed face, seen by the robot: u runs towards -y, v up."""
    h, w = 1536, int(round(1536 * (y[1] - y[0]) / (z[1] - z[0])))
    s = h / (z[1] - z[0])                                   # px per metre
    image = Image.new("RGB", (w, h), (207, 208, 203))
    d = ImageDraw.Draw(image)
    ink, at = (52, 58, 66), lambda yy, zz: ((y[1] - yy) * s, (z[1] - zz) * s)
    d.rounded_rectangle([at(y[1] - .008, z[1] - .008), at(y[0] + .008, z[1] - .0235)], 26, fill=(58, 74, 88))
    d.text(at(y[1] - .013, z[1] - .0155), "DC SUPPLY  24 V", font=font(108), fill=(228, 230, 226), anchor="lm")
    d.text(at(y[0] + .013, z[1] - .0155), "2 A", font=font(96), fill=(228, 230, 226), anchor="rm")
    for (_, yy, zz), name in zip(holes, names):
        x0, y0 = at(yy, zz)
        d.ellipse([x0 - .0062 * s, y0 - .0062 * s, x0 + .0062 * s, y0 + .0062 * s], outline=ink, width=7)
        d.text((x0, y0 + .0098 * s), name, font=font(84), fill=ink, anchor="mm")
    x0, y0 = at(y[1] - .012, z[0] + .012)
    d.polygon([(x0, y0), (x0 + 150, y0), (x0 + 75, y0 - 132)], fill=(232, 186, 44), outline=ink)
    d.text((x0 + 75, y0 - 46), "!", font=font(96), fill=ink, anchor="mm")
    d.text((x0 + 185, y0 - 92), "DISCONNECT MAINS", font=font(54), fill=ink, anchor="lm")
    d.text((x0 + 185, y0 - 30), "BEFORE SERVICING", font=font(54), fill=ink, anchor="lm")
    color = np.asarray(image, np.float32) / 255
    scuff = strokes(71, (h, w), 60, (20, 500), 2, 0.4)
    grime = ramp(noise(72, (h, w), 1.5, hi=40), 0.4, 2.4)
    color = color * (1 - 0.05 * grime[..., None]) - 0.12 * scuff[..., None]
    return color, 0.48 + 0.07 * grime, 0.16 * noise(73, (h, w), 0.5, lo=30, hi=420) - 0.4 * scuff


# ---------------------------------------------------------------- materials
PLAIN = dict(                       # colour (sRGB), roughness, metallic, clearcoat
    black=((0.075, 0.078, 0.085), 0.46, 0, 0), charcoal=((0.17, 0.18, 0.19), 0.5, 0, 0),
    rubber=((0.06, 0.06, 0.062), 0.72, 0, 0), drive=((0.07, 0.07, 0.075), 0.6, 0.3, 0),
    zinc=((0.74, 0.74, 0.73), 0.30, 1, 0), steel=((0.66, 0.66, 0.66), 0.28, 1, 0),
    brass=((0.80, 0.62, 0.30), 0.30, 1, 0), tinned=((0.80, 0.80, 0.79), 0.24, 1, 0),
    jacket_black=((0.085, 0.085, 0.09), 0.40, 0, 0.15), jacket_white=((0.90, 0.89, 0.86), 0.42, 0, 0.15),
    jacket_red=((0.74, 0.09, 0.07), 0.40, 0, 0.15), copper=((0.80, 0.80, 0.79), 0.22, 1, 0),
    solder_wire=((0.76, 0.76, 0.77), 0.32, 1, 0), grip=((0.10, 0.36, 0.44), 0.62, 0, 0),
    collar=((0.14, 0.14, 0.15), 0.42, 0.2, 0), link_grey=((0.60, 0.61, 0.62), 0.42, 0.1, 0),
    link_dark=((0.09, 0.095, 0.10), 0.45, 0, 0), led_blue=((0.10, 0.42, 0.80), 0.4, 0, 0),
    led_green=((0.20, 0.58, 0.14), 0.4, 0, 0), led_red=((0.74, 0.10, 0.12), 0.4, 0, 0),
    carrier=((0.23, 0.235, 0.245), 0.42, 0.4, 0), housing=((0.60, 0.61, 0.60), 0.5, 0, 0),
    teal=((0.28, 0.55, 0.58), 0.42, 0, 0.2), ivory=((0.82, 0.81, 0.76), 0.45, 0, 0),
    white=((0.90, 0.90, 0.88), 0.4, 0, 0), red=((0.70, 0.10, 0.08), 0.40, 0, 0.2),
    yellow=((0.90, 0.63, 0.10), 0.42, 0, 0.1), blue=((0.14, 0.29, 0.52), 0.44, 0, 0.1),
    orange=((0.86, 0.36, 0.10), 0.45, 0, 0), drawer=((0.63, 0.70, 0.74), 0.22, 0, 0.3),
    cabinet=((0.22, 0.30, 0.42), 0.5, 0, 0), paper=((0.91, 0.90, 0.86), 0.8, 0, 0),
    card=((0.66, 0.50, 0.34), 0.85, 0, 0), screen=((0.05, 0.09, 0.10), 0.12, 0, 0.5),
    lcd=((0.60, 0.68, 0.55), 0.2, 0, 0.5), tape=((0.74, 0.70, 0.62), 0.7, 0, 0), vinyl=((0.47, 0.48, 0.47), 0.38, 0, 0),
    shelf=((0.56, 0.57, 0.58), 0.45, 0.3, 0),
    enamel=((0.10, 0.17, 0.16), 0.30, 0, 0.4), bore=((0.17, 0.17, 0.175), 0.55, 0.4, 0),
    frame=((0.86, 0.86, 0.84), 0.5, 0, 0), door=((0.50, 0.56, 0.58), 0.5, 0, 0),
)
MAPS = dict(aluminium=(aluminium, 1.0), shell=(shell, 0.0), pad=(pad, 0.0), terminal=(terminal, 0.0),      # map, metallic
            stainless=(stainless, 1.0), esd_mat=(esd_mat, 0.0))


def preview_surface(stage, name, *, color=None, roughness=0.5, metallic=0.0, clearcoat=0.0, emission=None, maps=None):
    """A UsdPreviewSurface; ``maps`` holds its image per channel: albedo, roughness and normal."""
    material = UsdShade.Material.Define(stage, f"/World/Looks/{name}")
    path, types = material.GetPath(), Sdf.ValueTypeNames
    shader = UsdShade.Shader.Define(stage, path.AppendChild("Surface"))
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("metallic", types.Float).Set(metallic)
    shader.CreateInput("clearcoat", types.Float).Set(clearcoat)
    shader.CreateInput("clearcoatRoughness", types.Float).Set(0.3)
    shader.CreateInput("roughness", types.Float).Set(roughness)
    if color is not None:
        shader.CreateInput("diffuseColor", types.Color3f).Set(Gf.Vec3f(*linear(color).tolist()))
    if emission is not None:
        shader.CreateInput("emissiveColor", types.Color3f).Set(Gf.Vec3f(*map(float, emission)))
    if maps:
        reader = UsdShade.Shader.Define(stage, path.AppendChild("st"))
        reader.CreateIdAttr("UsdPrimvarReader_float2")
        reader.CreateInput("varname", types.Token).Set("st")
        reader.CreateOutput("result", types.Float2)
        for channel, target, kind, output in (("albedo", "diffuseColor", types.Color3f, "rgb"),
                                              ("roughness", "roughness", types.Float, "r"),
                                              ("normal", "normal", types.Normal3f, "rgb")):
            texture = UsdShade.Shader.Define(stage, path.AppendChild(channel))
            texture.CreateIdAttr("UsdUVTexture")
            texture.CreateInput("file", types.Asset).Set(Sdf.AssetPath(maps[channel].as_posix()))
            texture.CreateInput("sourceColorSpace", types.Token).Set("sRGB" if channel == "albedo" else "raw")
            texture.CreateInput("st", types.Float2).ConnectToSource(reader.ConnectableAPI(), "result")
            texture.CreateInput("wrapS", types.Token).Set("repeat")
            texture.CreateInput("wrapT", types.Token).Set("repeat")
            if channel == "normal":
                texture.CreateInput("scale", types.Float4).Set(Gf.Vec4f(2, 2, 2, 1))
                texture.CreateInput("bias", types.Float4).Set(Gf.Vec4f(-1, -1, -1, 0))
            texture.CreateOutput(output, types.Float if output == "r" else types.Float3)
            shader.CreateInput(target, kind).ConnectToSource(texture.ConnectableAPI(), output)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return material


class Palette:
    """Named materials of one stage, authored on first use; drawn maps are written to ``folder`` once."""

    def __init__(self, stage, folder: Path):
        self.stage, self.folder = stage, folder
        self.get, self.glow = cache(self._get), cache(self._glow)
        folder.mkdir(parents=True, exist_ok=True)

    def __getitem__(self, name):
        return self.get(name)

    def _get(self, name):
        if name in PLAIN:
            color, roughness, metallic, clearcoat = PLAIN[name]
            return preview_surface(self.stage, name, color=color, roughness=roughness, metallic=metallic, clearcoat=clearcoat)
        if name in MAPS:
            return self.mapped(name, *MAPS[name])
        files = dict(albedo="diff", roughness="rough", normal="nor_gl")
        return preview_surface(self.stage, name, maps={k: PHOTOS / name / f"{name}_{x}_2k.jpg" for k, x in files.items()})

    def _glow(self, color, strength):
        """An emitter: lamp glass and display segments."""
        name = "glow_" + "_".join(f"{100 * c:.0f}" for c in (*color, strength))
        return preview_surface(self.stage, name, color=(0.152, 0.152, 0.152), emission=strength * np.array(color))

    def mapped(self, name, draw, metallic=0.0):
        """A material with the colour, roughness and height that ``draw()`` returns."""
        files = {c: self.folder / f"{name}_{c}.png" for c in ("albedo", "roughness", "normal")}
        if not files["normal"].exists():
            color, roughness, height = draw()
            save_map(files["albedo"], color)
            save_map(files["roughness"], np.broadcast_to(roughness, height.shape))
            save_map(files["normal"], normal_map(height))
        return preview_surface(self.stage, name, metallic=metallic, maps=files)
