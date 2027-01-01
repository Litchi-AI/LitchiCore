"""Deterministic work marks and microfacets, in surface UV space."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from pxr import Sdf, UsdShade
from scipy.ndimage import gaussian_filter


def noise(rng, shape, frequency):
    size = (frequency, frequency) if isinstance(frequency, int) else frequency
    pixels = rng.standard_normal(size, dtype=np.float32)
    return np.asarray(Image.fromarray(pixels).resize(shape[::-1], Image.Resampling.BICUBIC))


def relief(sc, color, kind, name, rough, height, reader="reader"):
    """Raw scalar roughness and OpenGL tangent normals. No displacement."""
    root = sc.coat(color, kind).GetPath()
    surface = UsdShade.Shader.Get(sc.s, root.AppendChild("surface"))
    st = UsdShade.Shader.Get(sc.s, root.AppendChild(reader))
    directory = Path(sc.s.GetRootLayer().realPath).parent
    ty = Sdf.ValueTypeNames

    def channel(key, data, out, value_type):
        path = directory / f"{name}_{key}.png"
        Image.fromarray(np.uint8(255 * data[::-1].clip(0, 1))).save(path, compress_level=1)
        source = UsdShade.Shader.Define(sc.s, root.AppendChild(key))
        source.CreateIdAttr("UsdUVTexture")
        source.CreateInput("file", ty.Asset).Set("./" + path.name)
        source.CreateInput("sourceColorSpace", ty.Token).Set("raw")
        source.CreateInput("st", ty.Float2).ConnectToSource(st.ConnectableAPI(), "result")
        for axis in "ST":
            source.CreateInput("wrap" + axis, ty.Token).Set("repeat")
        surface.CreateInput(key, value_type).ConnectToSource(source.ConnectableAPI(), out)
        return source

    channel("roughness", rough, "r", ty.Float)
    dv, du = np.gradient(height)
    vec = np.stack((-du, -dv, np.ones_like(height)), -1)
    vec /= np.sqrt(1 + dv**2 + du**2)[..., None]
    normal = channel("normal", 0.5 + 0.5 * vec, "rgb", ty.Normal3f)
    normal.CreateInput("scale", ty.Float4).Set((2, 2, 2, 2))
    normal.CreateInput("bias", ty.Float4).Set((-1, -1, -1, -1))


def wiped_iron(sc, iron):
    # A 330 mm turned iron, with fine radial scoring and incomplete wipe arcs.
    rng = np.random.default_rng(402)
    n = 4096
    u = np.linspace(-1, 1, n, dtype="f")
    r = np.hypot(u[None], u[:, None])
    grain = rng.standard_normal(r.shape, dtype=np.float32)
    pits = noise(rng, r.shape, 930)
    oil = 0.66 * noise(rng, r.shape, 12) + 0.34 * noise(rng, r.shape, 59)
    scoring = np.sin(r * 2235 + 0.15 * pits)
    arcs = Image.new("L", (n, n))
    draw = ImageDraw.Draw(arcs)
    for _ in range(105):
        x, y = rng.uniform(0.38, 0.62, 2) * n
        a, b = rng.uniform(0, 360), rng.uniform(14, 112)
        radius = rng.uniform(0.12, 0.55) * n
        for _ in range(4):
            d = radius + rng.normal(0, 13)
            draw.arc((x-d, y-d, x+d, y+d), a, a+b, int(rng.integers(52, 217)), 2)
    wear = gaussian_filter(np.asarray(arcs, dtype="f") / 255, 0.85)
    patina = (1 + 0.2 * oil + 0.14 * grain + 0.13 * pits + 0.065 * scoring
              + 0.45 * r**7 + 0.9 * wear)
    relief(sc, iron, "plate", "cast",
           (0.425 + 0.054 * oil + 0.041 * pits - 0.18 * wear).clip(0.22, 0.66),
           0.053 * grain + 0.18 * pits + 0.03 * scoring - 0.19 * wear)
    return patina[..., None] * np.asarray(iron, "f")


def steel(sc, counter):
    rng = np.random.default_rng(924)
    shape = (2048, 2560)
    grain = noise(rng, shape, (2048, 164))
    patina = noise(rng, shape, (32, 41))
    dust = rng.standard_normal(shape, dtype=np.float32)
    marks = Image.new("L", shape[::-1])
    draw = ImageDraw.Draw(marks)
    for _ in range(460):
        x, y = rng.uniform([0, 0], shape[::-1])
        draw.line((x, y, x+rng.normal(0, 76), y+rng.normal(0, 36)), int(rng.integers(24, 169)))
    scratches = np.asarray(marks, dtype="f") / 255
    relief(sc, counter, "rubber", "bench",
           0.38 + 0.034 * patina + 0.06 * grain + 0.18 * scratches,
           0.035 * grain + 0.012 * dust - 0.08 * scratches, "UV")
    tone = 1 + 0.077 * grain + 0.03 * dust + 0.033 * patina + 0.32 * scratches
    return tone[..., None] * np.asarray(counter, "f")


def hardware(sc, stainless):
    """Vary the finish on the existing housings, rubber pads and pressed metal."""
    from pxr import UsdGeom, Vt

    from demos.industrial.insole_trimming.replay import CARBON, CERAMIC, RUBBER, STEEL
    from demos.household.toothpaste.objects import finish

    rng = np.random.default_rng(844)
    shape = (1024, 1024)
    brushed = noise(rng, shape, (1024, 23))
    grain = rng.standard_normal(shape, dtype=np.float32)
    touch = noise(rng, shape, 22) * 0.46 + noise(rng, shape, 61) * 0.22
    # A few partial whorls in the roughness, at a 145 mm repeat.
    y, x = np.mgrid[0:1:1024j, 0:1:1024j].astype("f")
    for a, b in rng.uniform(0.05, 0.95, (13, 2)):
        d = np.hypot(x - a + 0.26 * (y - b), (y - b) * 0.74)
        touch += np.exp(-620 * d**2) * (1.35 + 0.6 * np.sin(d * 1710))
    materials = set()
    for c, kind, label, alpha, spread, metal in [
        (stainless, "metal", "bucket", 0.258, 0.073, 0.91),
        (STEEL, "", "hinge", 0.34, 0.035, 0.69),
        (CERAMIC, "", "shell", 0.32, 0.036, 0.02),
        (CARBON, "", "joint", 0.38, 0.04, 0.08),
        (RUBBER, "rubber", "pad", 0.51, 0.048, 0.0),
    ]:
        if (c, kind) not in sc.palette:
            continue
        path = sc.coat(c, kind).GetPath()
        materials.add(path)
        reader = UsdShade.Shader.Define(sc.s, path.AppendChild("reader"))
        reader.CreateIdAttr("UsdPrimvarReader_float2")
        reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
        finish(sc, c, kind, alpha).GetInput("metallic").Set(metal)
        lines = brushed if metal > 0.5 else 0.27 * grain
        rough = alpha + spread * (touch + 0.55 * lines)
        relief(sc, c, kind, label, rough.clip(0.14, 0.73), 0.015 * lines)
    for prim in sc.s.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        binding = UsdShade.MaterialBindingAPI(prim).GetDirectBinding()
        if binding.GetMaterialPath() not in materials:
            continue
        v = np.asarray(prim.GetAttribute("points").Get())
        uv = (v[:, [0, 2]] + v[:, 1:2] * [0.51, 0.17]) / 0.145
        st = UsdGeom.PrimvarsAPI(prim).CreatePrimvar(
            "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex
        )
        st.Set(Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(uv, "f")))
