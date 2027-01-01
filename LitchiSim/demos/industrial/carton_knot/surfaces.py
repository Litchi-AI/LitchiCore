"""Object-space finishes and cord fibre maps for the packing bench."""

import numpy as np
from PIL import Image
from pxr import Gf, Sdf, UsdGeom, UsdShade, Vt


def yarn_maps(folder, dye):
    # One atlas for the 25 mm circumference and the entire 1.72 m cord.
    # Both carrier systems have the same pitch; one yarn is dyed lighter.
    y, x = np.mgrid[0:8192, 0:160].astype("f")
    u, length = x / 160, (1 - y / 8192 - 0.005) / 0.99
    v = length * (127 * 6 / 21)
    p, q = 5 * u - 9 * v, 5 * u + 9 * v
    first = (np.rint(p) + np.rint(q)) % 2 == 0
    a, b = np.where(first, p, q), np.where(first, q, p)
    ridge = np.cos(2 * np.pi * a)
    crown = np.cos(2 * np.pi * b)
    filaments = np.sin(14 * np.pi * a + 0.55 * crown)
    fuzz = np.random.default_rng(77).standard_normal(a.shape, dtype="f")
    shade = 0.83 + 0.115 * ridge + 0.042 * crown + 0.044 * filaments + 0.035 * fuzz
    relief = 0.66 * ridge + 0.2 * crown + 0.027 * filaments + 0.019 * fuzz
    dy, dx = np.gradient(relief)
    normal = np.stack((-dx, dy, np.ones_like(dx)), axis=-1)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    Image.fromarray(((1 + normal) * 127.5).astype("uint8")).save(folder / "twist.png")
    ink = (first & (np.rint(p) % 5 == 0)).astype(int)
    ink[length > 1 - 12 / 762] = 1
    ink[length < 11 / 762] = 2
    palette = np.array(dye, "f") ** (1 / 2.2)
    rgb = palette[ink] * (shade[..., None] * 282)
    Image.fromarray(rgb.clip(0, 255).astype("uint8")).save(folder / "yarn.png")


def weave(mesh, faces):
    # Unwrap the side seam per face without duplicating any vertices.
    row, col = divmod(faces, 16)
    seam = np.ptp(col, axis=1) == 15
    col[seam] = np.where(col[seam] == 0, 16, col[seam])
    uv = np.stack([col / 16, 0.005 + 0.99 * row / 762], axis=-1)
    st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
        "st", Sdf.ValueTypeNames.TexCoord2fArray, "faceVarying"
    )
    mesh.SetNormalsInterpolation("vertex")

    def set_phase(phase, frame):
        uv[:, :, 0] = col / 16 - phase[row]
        coords = np.ascontiguousarray(uv.reshape(-1, 2), "f")
        st.Set(Vt.Vec2fArray.FromNumpy(coords), frame)

    return set_phase


def texture(shader, folder, maps):
    """Connect surface inputs to file-backed maps on the local st primvar."""
    stage = shader.GetPrim().GetStage()
    path = str(shader.GetPath().GetParentPath())
    ty = Sdf.ValueTypeNames
    uv = UsdShade.Shader.Define(stage, path + "/UV")
    uv.CreateIdAttr("UsdPrimvarReader_float2")
    uv.CreateInput("varname", ty.Token).Set("st")
    uv.CreateOutput("result", ty.Float2)
    kinds = {"diffuseColor": ty.Color3f, "roughness": ty.Float, "normal": ty.Normal3f}
    for param, filename in maps.items():
        tex = UsdShade.Shader.Define(stage, path + "/" + filename)
        tex.CreateIdAttr("UsdUVTexture")
        tex.CreateInput("file", ty.Asset).Set(
            Sdf.AssetPath(f"./{folder.name}/{filename}.png")
        )
        tex.CreateInput("st", ty.Float2).ConnectToSource(uv.ConnectableAPI(), "result")
        tex.CreateInput("sourceColorSpace", ty.Token).Set(
            "sRGB" if param == "diffuseColor" else "raw"
        )
        for wrap in ("wrapS", "wrapT"):
            tex.CreateInput(wrap, ty.Token).Set("repeat")
        if param == "normal":
            tex.CreateInput("scale", ty.Float4).Set(Gf.Vec4f(2, 2, 2, 1))
            tex.CreateInput("bias", ty.Float4).Set(Gf.Vec4f(-1, -1, -1, 0))
        channel = "r" if param == "roughness" else "rgb"
        tex.CreateOutput(channel, ty.Float if channel == "r" else ty.Float3)
        shader.CreateInput(param, kinds[param]).ConnectToSource(
            tex.ConnectableAPI(), channel
        )


def stock_maps(folder):
    """Bench rubs, brushed plate, moulded skins and torn facing stock."""
    from PIL import ImageDraw

    rng = np.random.default_rng(20144)

    def noise(w, h):
        field = rng.standard_normal((h, w), dtype="f")
        return np.asarray(
            Image.fromarray(field).resize((n, n), Image.Resampling.BICUBIC)
        )

    def save(name, values):
        Image.fromarray(values.clip(0, 255).astype("uint8")).save(
            folder / f"{name}.png", compress_level=2
        )

    def finish(name, gloss, height, rgb=None):
        dy, dx = np.gradient(height)
        normal = np.stack((-dx, dy, np.ones_like(dx)), axis=-1)
        normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
        save(name + "N", (1 + normal) * 127.5)
        save(name + "R", gloss)
        if rgb is not None:
            save(name, rgb)

    n = 2048
    fine = noise(n, n)
    scuff = Image.new("L", (n, n))
    draw = ImageDraw.Draw(scuff)
    for _ in range(570):
        x, y = rng.integers(0, n, 2)
        dx, dy = rng.normal(0, (98, 37))
        draw.line((x, y, x + dx, y + dy), int(rng.integers(20, 100)), 1)
    scrape = np.asarray(scuff, dtype="f")
    dirt = noise(18, 21) * 2.6 + noise(196, 192) * 1.8
    mottling = dirt + fine * 5.2 - scrape * 0.4
    finish("deck", 133 + dirt * 3 + fine * 9 + scrape,
           fine * 0.05 - scrape * 0.003, [144, 153, 152] + mottling[..., None])

    n = 1024
    fine = noise(n, n)
    brush = noise(28, n)
    smudge = np.zeros_like(brush)
    y, x = np.mgrid[-1:1:1024j, -1:1:1024j]
    for u, v in rng.uniform(-0.94, 0.94, (14, 2)):
        r = np.hypot(x - u + 0.48 * (y - v), (y - v) * 0.65)
        smudge += np.exp(-(r / 0.068) ** 2) * (0.66 + 0.34 * np.sin(590 * r))
    patches = noise(9, 14) + noise(100, 130) * 0.41
    finish("steel", 83 + brush * 17 + patches * 7 + smudge * 50,
           0.042 * brush + fine * 0.012)
    finish("shell", 86 + patches * 7 + smudge * 49, 0.024 * fine)
    finish("grip", 155 + patches * 9 + smudge * 27, 0.075 * fine)
    pulp = noise(235, 865)
    fibre = pulp * 7 + patches * 4 + fine * 10
    finish("liner", 188 + fibre, 0.11 * pulp + 0.10 * fine,
           [167, 123, 81] + fibre[..., None])

    # Thermal stock with a large barcode and smaller address blocks.
    label = Image.new("RGB", (512, 344), (211, 208, 192))
    draw = ImageDraw.Draw(label)
    draw.rectangle((15, 14, 497, 328), outline=(119, 117, 108), width=3)
    draw.rectangle((26, 25, 112, 101), fill=(60, 66, 69))
    for i in range(6):
        draw.rectangle((135, 25 + 14 * i, rng.integers(305, 461), 30 + 14 * i),
                       fill=(89, 85, 76))
    x = 34
    while x < 475:
        w = int(rng.integers(2, 10))
        draw.rectangle((x, 224, x + w, 305), fill=(41, 43, 43))
        x += w + int(rng.integers(3, 11))
    for i in range(4):
        draw.line((36, 135 + 18 * i, rng.integers(221, 405), 135 + 18 * i),
                  fill=(79, 75, 72), width=6)
    label.save(folder / "label.png")


# Tile widths in metres. All projections use the untransformed mesh.
TILES = {"steel": 0.25, "deck": 0.91, "shell": 0.18, "grip": 0.092, "liner": 0.21}


def project(mesh, v, f, finish):
    tri = v[f]
    a, b, c = tri.transpose(1, 0, 2)
    axis = np.argmax(np.abs(np.cross(b - a, c - a)), axis=1)
    uv = np.empty((len(f), 3, 2), "f")
    for dim, axes in enumerate(((1, 2), (0, 2), (0, 1))):
        uv[axis == dim] = tri[axis == dim][:, :, axes]
    if finish == "label":
        # Each merged label comprises the twelve triangles of a box.
        labels = uv.reshape(-1, 36, 2)
        labels -= labels.min(axis=1, keepdims=True)
        uv /= [0.116, 0.078]
    else:
        uv /= TILES[finish]
    st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
        "st", Sdf.ValueTypeNames.TexCoord2fArray, "faceVarying"
    )
    st.Set(Vt.Vec2fArray.FromNumpy(uv.reshape(-1, 2)))
