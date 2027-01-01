"""Deterministic surface maps for the desk and the hand-held parts."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pxr import Sdf, UsdGeom, UsdShade, Vt

from .room import BOOKS, SLATE, WALNUT


def _field(rng, shape, grid):
    """Filtered random field, with independent longitudinal and cross-grain scales."""
    a = rng.standard_normal(grid, dtype=np.float32)
    return np.asarray(Image.fromarray(a).resize(shape[::-1], Image.Resampling.BICUBIC))


def _maps(folder, name, rgb, roughness, height):
    def write(channel, data):
        image = Image.fromarray(np.round(data.clip(0, 1) * 255).astype("uint8"))
        image.save(folder / f"{name}_{channel}.png", compress_level=2)

    if rgb is not None:
        write("diffuseColor", rgb)
    write("roughness", roughness)
    dy, dx = np.gradient(height)
    n = np.stack([-dx, dy, np.ones_like(dx)], axis=-1)
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    write("normal", 0.5 + 0.5 * n)


def _wood(folder):
    rng = np.random.default_rng(182)
    shape = (2048, 4096)
    y = np.arange(shape[0], dtype="f")[:, None]
    # Separate sawn leaves with staggered grain. Bending fields steer the
    # annual rings, smaller streaks break them up along the length.
    seam = np.minimum(y % 512, 511 - y % 512)
    leaf = (y // 512).astype(int)
    waves = _field(rng, shape, (9, 7))
    z = y + 19 * waves + 2 * _field(rng, shape, (27, 13)) + leaf * 131.0
    grain = _field(rng, shape, (470, 18))
    rings = z * 0.135 + 3.5 * _field(rng, shape, (23, 6))
    late = (0.5 + 0.5 * np.cos(rings)) ** 5
    fibres = _field(rng, shape, (1680, 155))
    pores = np.maximum(0, fibres - 0.86) ** 1.4
    sand = rng.standard_normal(shape, dtype=np.float32)
    joint = np.exp(-1.7 * seam**2)
    tone = (
        0.027 * waves + 0.024 * grain + 0.021 * fibres + 0.012 * sand
        - 0.051 * late - 0.080 * pores - joint * 0.23
        + np.array([0.006, -0.018, 0.008, 0.026], "f")[leaf]
    )
    color = np.array([0.555, 0.396, 0.266], "f") + tone[:, :, None]
    varnish = 0.39 + 0.023 * grain + 0.016 * fibres + 0.07 * pores + 0.04 * late
    relief = 0.012 * sand + 0.017 * grain - 0.045 * pores - 0.18 * joint
    _maps(folder, "wood", color, varnish, relief)


def _uv(mesh, coords):
    st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
        "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying
    )
    st.Set(Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(coords.reshape(-1, 2), "f")))


def _texture(sc, material, name, color):
    root = material.GetPath()
    shader = UsdShade.Shader.Get(sc.s, root.AppendChild("surface"))
    ty = Sdf.ValueTypeNames
    reader = UsdShade.Shader.Define(sc.s, root.AppendChild("UV"))
    reader.CreateIdAttr("UsdPrimvarReader_float2")
    reader.CreateInput("varname", ty.Token).Set("st")
    for channel in ("diffuseColor", "roughness", "normal"):
        if channel == "diffuseColor" and not color:
            continue
        tex = UsdShade.Shader.Define(sc.s, root.AppendChild(channel))
        tex.CreateIdAttr("UsdUVTexture")
        tex.CreateInput("file", ty.Asset).Set(f"./{name}_{channel}.png")
        space = "sRGB" if channel == "diffuseColor" else "raw"
        tex.CreateInput("sourceColorSpace", ty.Token).Set(space)
        for axis in "ST":
            tex.CreateInput("wrap" + axis, ty.Token).Set("repeat")
        tex.CreateInput("st", ty.Float2).ConnectToSource(reader.ConnectableAPI(), "result")
        if channel == "normal":
            tex.CreateInput("scale", ty.Float4).Set((2, 2, 2, 1))
            tex.CreateInput("bias", ty.Float4).Set((-1, -1, -1, 0))
            shader.CreateInput("normal", ty.Normal3f)
        output = "r" if channel == "roughness" else "rgb"
        shader.GetInput(channel).ConnectToSource(tex.ConnectableAPI(), output)


def _projection(points):
    """Face-corner coordinates along each physical cut plane."""
    normals = np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0])
    axis = np.argmax(abs(normals), axis=1)
    uv = points[:, :, :2].copy()
    uv[axis == 0] = points[axis == 0, :, 1:]
    uv[axis == 1] = points[axis == 1][:, :, [0, 2]]
    return uv


def _plastic(folder):
    rng = np.random.default_rng(553)
    shape = (1024, 1024)
    y, x = np.indices(shape, dtype="f") / 1024
    grain = _field(rng, shape, (490, 490))
    fine = rng.standard_normal(shape, dtype=np.float32)
    rough = 0.482 + 0.061 * grain + 0.028 * fine + 0.021 * _field(rng, shape, (8, 8))
    for a, b in [(0.32, 0.39), (0.7, 0.61)]:
        u = x - a + 0.37 * (y - b)
        v = 0.68 * (y - b)
        radius = np.hypot(u, v) + 0.002 * _field(rng, shape, (15, 15))
        ridges = 0.5 + 0.5 * np.cos(radius * 692)
        rough -= 0.082 * ridges * np.exp(-69 * radius**2)
    _maps(folder, "moulding", None, rough, 0.092 * grain + 0.042 * fine)


def finish(sc, mouldings):
    """Apply maps in body-local coordinates, after the shared mesh batches flush."""
    folder = Path(sc.s.GetRootLayer().realPath).parent
    _wood(folder)
    _plastic(folder)
    _sleeve(folder)
    _label(folder)
    _surface_maps(folder)
    books = {}
    for book, title, z, h, cover, x, y in BOOKS:
        _book(folder, book, title, cover)
        books[book] = (x, y, z + h / 2)
    sc.flush()
    materials = {}
    contacts = []
    for (color, finish), material in sc.palette.items():
        shader = UsdShade.Shader.Get(sc.s, material.GetPath().AppendChild("surface"))
        if color == WALNUT:
            _texture(sc, material, "wood", True)
            materials[material.GetPath()] = "upright" if finish == "upright" else "wood"
        elif color in mouldings:
            _texture(sc, material, "moulding", False)
            materials[material.GetPath()] = "moulding"
        elif finish in books:
            _texture(sc, material, finish, True)
            materials[material.GetPath()] = finish
        elif finish == "jacket":
            _texture(sc, material, "sleeve", True)
            materials[material.GetPath()] = "sleeve"
            shader.GetInput("metallic").Set(0.16)
        elif finish == "plate":
            _texture(sc, material, "plate", True)
            materials[material.GetPath()] = "plate"
        elif finish == "satin":
            _texture(sc, material, "brushed", False)
            materials[material.GetPath()] = "brushed"
            shader.GetInput("metallic").Set(0.40)
        elif color == SLATE:
            _texture(sc, material, "cloth", True)
            materials[material.GetPath()] = "cloth"
        elif finish == "glaze":
            shader.GetInput("roughness").Set(0.18)
        elif finish == "metal":
            shader.GetInput("metallic").Set(0.82)
            shader.GetInput("roughness").Set(0.235)
    for prim in sc.s.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        name = materials.get(UsdShade.MaterialBindingAPI(prim).GetDirectBinding().GetMaterialPath())
        if name == "brushed":
            contacts.append(prim.GetPath())
        if name is None:
            continue
        mesh = UsdGeom.Mesh(prim)
        vertices = np.asarray(mesh.GetPointsAttr().Get(0))
        triangles = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
        points = vertices[triangles]
        if name in ("wood", "upright"):
            uv = _projection(points)
            if name == "upright":
                uv = uv[:, :, ::-1]
            uv = uv / [1.78, 0.436] + (0.5, 0.43)
        elif name in books:
            # Spine and top cover occupy separate bands of the same atlas.
            p = points - books[name]
            uv = p[:, :, :2].copy()
            face = np.ptp(p[:, :, 1], axis=1) < 1e-6
            uv[:, :, 1] += 0.020
            uv[face, :, 1] = p[face, :, 2] - 0.075
            uv = uv / [0.226, 0.192] + 0.5
        elif name == "sleeve":
            x, y, z = points.transpose(2, 0, 1)
            v = np.unwrap(np.arctan2(y, z), axis=1) / (2 * np.pi)
            uv = np.stack([x / 0.0512, v], axis=-1) + 0.5
        elif name == "plate":
            uv = (points[:, :, :2] + [0.078, 0]) / [0.0512, 0.0256] + 0.5
        else:
            scale = {
                "moulding": (0.045, 0.045),
                "brushed": (0.017, 0.009),
                "cloth": (0.123, 0.123),
            }[name]
            uv = _projection(points) / scale + (0.364, 0.43)
        _uv(mesh, uv)
    return contacts


def _sleeve(folder):
    """Print around the circumference between the original raised polarity marks."""

    shape = (2048, 2048)
    rng = np.random.default_rng(58)
    print_mask = Image.new("L", shape)
    d = ImageDraw.Draw(print_mask)
    for x, y, text, size in [
        (-7, 7.65, "ALKALINE   /   LR6   1.5 V", 61),
        (2.5, -4.78, "1.5 V", 70),
        (-9, -8.0, "DO NOT RECHARGE", 43),
        (-9, -9.55, "OBSERVE POLARITY", 43),
        (-9, -14.2, "AA    LR6   1.5 V", 90),
        (-6, 14.0, "AA    LR6   1.5 V", 90),
    ]:
        pos = (1024 + x * 40, 1024 - y * 2048 / (2 * np.pi * 7.1))
        d.text(pos, text, fill=234, font=ImageFont.load_default(size=size), anchor="mm")
    printed = np.asarray(print_mask, dtype="f") / 255
    noise = rng.standard_normal(shape, dtype=np.float32)
    streak = _field(rng, shape, (1400, 22))
    fleck = _field(rng, shape, (620, 540))
    density = _field(rng, shape, (22, 23))
    scratches = np.maximum(-streak - 1.75, 0) * np.maximum(0.7 + fleck, 0)
    tone = 0.018 * noise + 0.01 * fleck + 0.008 * density + 0.039 * scratches
    base = np.array([0.119, 0.283, 0.415], "f")
    film = base + tone[:, :, None] + printed[:, :, None] * (0.907 - base)
    rough = 0.313 + 0.031 * fleck + 0.027 * density + 0.052 * printed + 0.09 * scratches
    height = 0.011 * noise + 0.008 * streak - 0.031 * scratches + 0.028 * printed
    _maps(folder, "sleeve", film, rough, height)


def _label(folder):

    # Body-space 51.2 by 25.6 mm, centred on the existing barcode plate.
    rng = np.random.default_rng(140)
    label = Image.new("L", (2048, 1024))
    d = ImageDraw.Draw(label)
    font = ImageFont.load_default(size=57)
    d.text((314, 768), "REMOTE CONTROL     /     3 V     2 x LR6", 201, font)
    d.text((1484, 253), "RC", 208, ImageFont.load_default(size=133))
    d.text((1484, 404), "0204", 208, font)
    d.rounded_rectangle((1478, 535, 1788, 673), radius=22, outline=173, width=7)
    d.line([(1506, 604), (1560, 604)], fill=205, width=9)
    d.line([(1706, 604), (1760, 604)], fill=205, width=9)
    d.line([(1733, 577), (1733, 631)], fill=205, width=9)
    mask = np.asarray(label, dtype="f") / 255
    stipple = rng.standard_normal(mask.shape, dtype=np.float32)
    color = np.array([0.208, 0.232, 0.249], "f") + (0.63 * mask + 0.026 * stipple)[:, :, None]
    _maps(folder, "plate", color, 0.51 + 0.038 * stipple, stipple * 0.02)


def _surface_maps(folder):
    shape = (1024, 1024)
    rng = np.random.default_rng(103)
    hairline = _field(rng, shape, (985, 23))
    fleck = rng.standard_normal(shape, dtype=np.float32)
    brush = hairline + 0.46 * fleck
    _maps(folder, "brushed", None, 0.33 + 0.048 * brush, 0.026 * brush)
    y, x = np.indices(shape, dtype="f")
    weave = np.sin(x * np.pi / 4) * np.cos(y * np.pi / 4)
    dye = 0.032 * fleck + 0.02 * hairline + 0.059 * weave + 0.022 * _field(rng, shape, (32, 32))
    yarn = np.array([0.309, 0.39, 0.419], "f") + dye[:, :, None]
    _maps(folder, "cloth", yarn, 0.78 + 0.045 * fleck, 0.21 * weave + 0.043 * fleck)


def _book(folder, name, title, color):
    rng = np.random.default_rng(716)
    base = tuple(int(255 * x**0.45) for x in color)
    cover = Image.new("RGB", (1808, 1536), base)
    d = ImageDraw.Draw(cover)
    ink = (218, 202, 156)
    d.text((900, 1368), title, ink, ImageFont.load_default(size=47), anchor="mm")
    d.text((900, 213), title, ink, ImageFont.load_default(size=82), anchor="mm")
    for i in range(17):
        r = 349 - 17 * i
        d.ellipse((904 - r, 714 - r, 904 + r, 714 + r), outline=ink, width=5)
    fibers = rng.standard_normal((1536, 1808), dtype=np.float32)
    rgb = np.asarray(cover, dtype="f") / 255 + 0.022 * fibers[:, :, None]
    _maps(folder, name, rgb, 0.59 + 0.031 * fibers, 0.041 * fibers)
