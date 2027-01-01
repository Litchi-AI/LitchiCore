"""Procedural kitchen finishes in local coordinates. Lengths in metres."""

from pathlib import Path

import numpy as np
from PIL import Image
from pxr import Sdf, UsdGeom, UsdShade, Vt
from scipy.ndimage import gaussian_filter

from demos.industrial.insole_trimming.replay import CARBON, CERAMIC, RUBBER, STEEL


def texture(sc, mat, channel, stem, values):
    """Bind a colour or raw map, using the red channel for scalar roughness."""
    path = Path(sc.s.GetRootLayer().realPath).with_name(stem + ".png")
    if not path.exists():
        Image.fromarray((255 * values.clip(0, 1)).astype("uint8")).save(
            path, compress_level=1
        )
    root = mat.GetPath()
    ty = Sdf.ValueTypeNames
    reader = UsdShade.Shader.Define(sc.s, root.AppendChild("UV"))
    reader.CreateIdAttr("UsdPrimvarReader_float2")
    reader.CreateInput("varname", ty.Token).Set("st")
    shader = UsdShade.Shader.Get(sc.s, root.AppendChild("surface"))
    tex = UsdShade.Shader.Define(sc.s, root.AppendChild(channel))
    tex.CreateIdAttr("UsdUVTexture")
    tex.CreateInput("file", ty.Asset).Set("./" + path.name)
    tex.CreateInput("sourceColorSpace", ty.Token).Set(
        "sRGB" if channel == "diffuseColor" else "raw"
    )
    for axis in "ST":
        tex.CreateInput("wrap" + axis, ty.Token).Set("repeat")
    tex.CreateInput("st", ty.Float2).ConnectToSource(reader.ConnectableAPI(), "result")
    if channel == "normal":
        tex.CreateInput("scale", ty.Float4).Set((2, 2, 2, 1))
        tex.CreateInput("bias", ty.Float4).Set((-1, -1, -1, 0))
        shader.CreateInput(channel, ty.Normal3f)
    output = "r" if channel == "roughness" else "rgb"
    shader.GetInput(channel).ConnectToSource(tex.ConnectableAPI(), output)


def _projection(mesh, scale):
    # Use the two longest projected axes of each triangle in link space.
    v = np.asarray(mesh.GetPointsAttr().Get())
    f = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
    a, b, c = v[f].transpose(1, 0, 2)
    axis = abs(np.cross(b - a, c - a)).argmax(axis=1)
    axes = (axis[:, None] + [1, 2]) % 3
    uv = v[f[:, :, None], axes[:, None, :]] / scale
    st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
        "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying
    )
    st.Set(Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(uv.reshape(-1, 2), "f")))


def _grain(rng, shape, widths):
    grain = rng.standard_normal(shape, dtype=np.float32)
    result = np.zeros_like(grain)
    for width, amount in widths:
        # Work at the wavelength of each octave instead of blurring huge tiles.
        if width > 3:
            low = rng.standard_normal(tuple(n // width for n in shape), dtype=np.float32)
            smooth = np.asarray(
                Image.fromarray(low).resize(shape[::-1], Image.Resampling.BICUBIC)
            )
        else:
            smooth = gaussian_filter(grain, width, mode="wrap")
        result += smooth * (amount / smooth.std())
    return result


def stone(sc, material):
    """Travertine fines, cloudy mineral streaks and old drying rings."""
    rng = np.random.default_rng(251)
    shape = (1536, 2048)
    y, x = np.mgrid[:shape[0], :shape[1]].astype("f")
    x, y = (x / shape[1] - 0.5) * 1674, (0.5 - y / shape[0]) * 1290
    cloud = _grain(rng, shape, [(145, 0.019), (35, 0.016), (9, 0.008)])
    grit = _grain(rng, shape, [(0.3, 0.022), (1.2, 0.015)])
    pits = np.clip((-grit - 0.055) * 6, 0, 0.25)
    marks = np.zeros_like(x)
    for a, b, radius in [(45, 97, 41), (123, -245, 51), (-185, -54, 62), (202, 71, 89)]:
        r = np.hypot(x - a, y - b) + 9 * grit
        marks += np.exp(-((r - radius) / 1.35) ** 2) * np.clip(0.33 + 12 * cloud, 0, 1)
    fault = 0.5 + 0.5 * np.sin(0.015 * x - 0.028 * y + 43 * cloud)
    value = cloud + grit - pits - 0.041 * marks - 0.037 * fault**7
    rgb = value[..., None] + [0.665, 0.644, 0.610]
    rough = 0.35 + 1.2 * cloud + 0.8 * grit + 0.14 * marks + pits
    dy, dx = np.gradient(grit - pits)
    normal = np.stack((0.5 - dx * 0.48, 0.5 + dy * 0.48, np.ones_like(dx)), axis=2)
    texture(sc, material, "diffuseColor", "limestone", rgb)
    texture(sc, material, "roughness", "honed", rough)
    texture(sc, material, "normal", "aggregate", normal)
    for prim in sc.s.Traverse():
        if prim.IsA(UsdGeom.Mesh) and _material(prim) == material.GetPath():
            mesh = UsdGeom.Mesh(prim)
            v = np.asarray(mesh.GetPointsAttr().Get())
            uv = v[np.asarray(mesh.GetFaceVertexIndicesAttr().Get()), :2] / [1.674, 1.29]
            st = UsdGeom.PrimvarsAPI(mesh).GetPrimvar("st")
            st.Set(Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(uv + 0.5, "f")))


def _material(prim):
    return UsdShade.MaterialBindingAPI(prim).GetDirectBinding().GetMaterialPath()


def hardware(sc, chrome):
    """Separate the shell, seals, elastomer, fasteners and brushed sink fittings."""
    sc.flush()
    rng = np.random.default_rng(314)
    shape = (1024, 1024)
    wear = _grain(rng, shape, [(58, 0.016), (11, 0.01), (0.5, 0.024)])
    brushing = gaussian_filter(rng.standard_normal(shape), (0.42, 21), mode="wrap")
    y, x = np.mgrid[:1024, :1024] - np.array([411, 336])[:, None, None]
    radius = np.hypot(0.78 * y, x + 30 * np.sin(0.019 * y))
    print_mark = np.exp(-(radius / 117) ** 4) * (0.5 + 0.5 * np.cos(radius * 1.65))
    paths = set()
    for color, finish, stem, metal, rough in [
        (CERAMIC, "", "shell", 0.0, 0.29 + wear + 0.072 * print_mark),
        (CARBON, "", "seals", 0.12, 0.385 + 1.5 * wear),
        (RUBBER, "rubber", "pads", 0.0, 0.595 + 2 * wear),
        (STEEL, "", "fasteners", 0.83, 0.27 + wear),
        (chrome, "metal", "brushed", 0.88, 0.215 + 0.68 * brushing + wear),
    ]:
        mat = sc.coat(color, finish)
        shader = UsdShade.Shader.Get(sc.s, mat.GetPath().AppendChild("surface"))
        shader.GetInput("metallic").Set(metal)
        texture(sc, mat, "roughness", stem, rough)
        paths.add(mat.GetPath())
    for prim in sc.s.Traverse():
        if prim.IsA(UsdGeom.Mesh) and _material(prim) in paths:
            _projection(UsdGeom.Mesh(prim), 0.065)
