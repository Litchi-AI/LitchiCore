"""Object-space maps generated next to the exported USD, in SI units."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from pxr import Gf, Sdf, UsdGeom, UsdShade, Vt


def _field(rng, n, rows, cols):
    coarse = rng.standard_normal((rows, cols)).astype("f")
    return np.asarray(Image.fromarray(coarse).resize((n, n), Image.Resampling.BICUBIC))


def _maps(kind):
    rng = np.random.default_rng(274)
    n = 2048 if kind in ("oak", "mat") else 1024
    y, x = np.indices((n, n), dtype="f") / n
    noise = rng.standard_normal((n, n), dtype="f")
    grain = _field(rng, n, n // 4, n // 4)
    cloud = _field(rng, n, 19, 19)
    if kind == "knit":
        # Offset rows of loops, with pairs of finer, twisted yarns.
        u = x * 40 + 0.055 * cloud
        v = y * 54 + 0.019 * grain + 0.035 * cloud
        loops = np.cos(2 * np.pi * (u + 0.18 * np.sin(v * np.pi)))
        ribs = np.cos(2 * np.pi * (v + 0.19 * loops))
        yarn = np.cos(4 * np.pi * (u + 0.36 * v))
        height = 0.43 * loops + 0.31 * ribs + 0.18 * yarn + 0.16 * noise
        return (
            0.91 + 0.56 * height + 0.12 * grain + 0.051 * cloud,
            0.73 - 0.14 * height,
            height * 1.43,
        )
    if kind == "foam":
        # A 32 mm tile, mostly fine cells with a few larger exposed voids.
        pits = np.clip(-grain - 0.52, 0, 1)
        height = 0.12 * noise + 0.32 * grain - 0.81 * pits
        return 1.1 + height + 0.04 * cloud, 0.79 + 0.08 * pits, height
    if kind == "shell":
        height = 0.019 * noise + 0.011 * grain
        return 1 + height, 0.33 + height + 0.025 * cloud, height
    if kind == "steel":
        brush = _field(rng, n, 18, 930)
        height = brush * 0.12 + 0.039 * noise
        # Latent oil ridges near the pivot, in blade coordinates.
        r = np.hypot((x - 0.034) * 0.7, y - 0.83)
        ridges = np.clip(1 - r / 0.089, 0, 1) * np.cos(1200 * r + cloud)
        edge = (x < 0.008).astype("f")
        return (
            0.84 + height + 0.42 * edge,
            0.29 + height * 0.42 + 0.042 * cloud + 0.08 * ridges - 0.11 * edge,
            height,
        )
    if kind == "oak":
        drift = _field(rng, n, 27, 7)
        rings = y * 196 + 0.35 * drift + 0.03 * cloud + 0.08 * grain
        latewood = np.maximum(np.sin(rings * 2 * np.pi), 0) ** 3
        fibres = _field(rng, n, n, 33)
        joint = np.minimum((y * 6) % 1, 1 - (y * 6) % 1)
        seam = np.maximum(1 - joint * 155, 0)
        color = 0.94 + 0.115 * drift + 0.166 * fibres - 0.18 * latewood
        color += 0.045 * noise + 0.065 * cloud - 0.57 * seam
        return color, 0.40 + 0.08 * cloud - 0.08 * fibres, 0.23 * fibres - seam
    if kind == "mat":
        # The original 480 x 346 mm cutting mat, printed in centimetres.
        mm = np.stack((480 * x, 346 * y - 3))
        minor = np.min(np.abs((mm + 5) % 10 - 5), axis=0)
        major = np.min(np.abs((mm + 25) % 50 - 25), axis=0)
        ink = 0.44 * (minor < 0.15) + 0.66 * (major < 0.19)
        marks = Image.new("L", (n, n), 128)
        draw = ImageDraw.Draw(marks)
        for _ in range(850):
            p = rng.normal(0.5, 0.19, 2)
            q = p + rng.normal(0, 0.104, 2)
            draw.line(tuple(np.r_[p, q] * n), int(rng.integers(24, 228)), width=2)
        scores = (np.asarray(marks, dtype="f") - 128) / 180
        level = 1.0 + ink + 0.078 * noise + 0.044 * cloud + scores
        return level, 0.63 + 0.043 * cloud + scores * 0.24, 0.08 * noise + scores


def _write(folder, name, color):
    value, rough, relief = _maps(name)
    # Store colour in sRGB. The scalar and tangent normal maps are linear.
    rgb = value[..., None] * np.array(color, "f")
    rgb = np.where(rgb <= 0.0031308, rgb * 12.92, 1.055 * rgb.clip(0) ** (1 / 2.4) - 0.055)
    dy, dx = np.gradient(relief)
    normal = np.stack((-dx, dy, np.ones_like(dx)), axis=2)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    maps = {"diffuseColor": rgb, "roughness": rough, "normal": 0.5 + 0.5 * normal}
    for channel, data in maps.items():
        file = folder / f"{name}_{channel}.png"
        Image.fromarray((255 * data.clip(0, 1)).astype("uint8")).save(file, compress_level=2)


def coat_mesh(scene, mesh, color, kind, uv):
    st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
        "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying
    )
    st.Set(Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(uv.reshape(-1, 2), "f")))
    mat = scene.coat(color, kind)
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
    root = mat.GetPath()
    if scene.s.GetPrimAtPath(root.AppendChild("UV")):
        return
    _write(Path(scene.s.GetRootLayer().realPath).parent, kind, color)
    surface = UsdShade.Shader.Get(scene.s, root.AppendChild("surface"))
    surface.GetInput("metallic").Set(0.91 if kind == "steel" else 0.0)
    reader = UsdShade.Shader.Define(scene.s, root.AppendChild("UV"))
    reader.CreateIdAttr("UsdPrimvarReader_float2")
    ty = Sdf.ValueTypeNames
    reader.CreateInput("varname", ty.Token).Set("st")
    for channel in ("diffuseColor", "roughness", "normal"):
        source = UsdShade.Shader.Define(scene.s, root.AppendChild(channel))
        source.CreateIdAttr("UsdUVTexture")
        source.CreateInput("file", ty.Asset).Set(f"./{kind}_{channel}.png")
        encoding = "sRGB" if channel == "diffuseColor" else "raw"
        source.CreateInput("sourceColorSpace", ty.Token).Set(encoding)
        for axis in "ST":
            source.CreateInput("wrap" + axis, ty.Token).Set("repeat")
        source.CreateInput("st", ty.Float2).ConnectToSource(reader.ConnectableAPI(), "result")
        if channel == "normal":
            surface.CreateInput(channel, ty.Normal3f)
            source.CreateInput("scale", ty.Float4).Set(Gf.Vec4f(2, 2, 2, 1))
            source.CreateInput("bias", ty.Float4).Set(Gf.Vec4f(-1, -1, -1, 0))
        out = "r" if channel == "roughness" else "rgb"
        surface.GetInput(channel).ConnectToSource(source.ConnectableAPI(), out)


def local_uv(vertices, faces):
    """Project each face onto the broadest local plane, including new cut faces."""
    tri = vertices[faces]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    axis = np.argmax(np.abs(n), axis=1)
    uv = np.empty((*tri.shape[:2], 2))
    for i, plane in enumerate(((1, 2), (0, 2), (0, 1))):
        uv[axis == i] = tri[axis == i][..., plane]
    return uv
