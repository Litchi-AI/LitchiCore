"""Object-space finishes for the knitting table, wound yarn and tote."""

import numpy as np
from PIL import Image
from pxr import Sdf, UsdGeom, UsdShade, Vt

from demos.food.lime_slicing.citrus import material


def _noise(rng, shape, dy=1, dx=1):
    h, w = shape
    sample = rng.standard_normal((h // dy, w // dx), dtype="f")
    if dy == dx == 1:
        return sample
    return np.asarray(Image.fromarray(sample).resize((w, h), Image.Resampling.BICUBIC))


def _maps(folder, name, color, height, roughness):
    def save(data, suffix):
        Image.fromarray(np.clip(data, 0, 255).astype("uint8")).save(
            folder / (name + suffix + ".png"), compress_level=2
        )

    save(color, "")
    y, x = np.gradient(height)
    # Image rows increase downwards. USD's second texture coordinate increases up.
    n = np.stack((-x, y, np.ones_like(x)), -1)
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    save(127.5 * (n + 1), "_n")
    save(255 * roughness, "_r")


def bind(bar, mesh, name, uv, *, corners=False):
    prim = mesh.GetPrim()
    st = UsdGeom.PrimvarsAPI(prim).CreatePrimvar(
        "st", Sdf.ValueTypeNames.TexCoord2fArray, "faceVarying" if corners else "vertex"
    )
    st.Set(Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(uv.reshape(-1, 2), "f")))
    folder = bar.look.folder
    path = "/World/LimeMaterials/" + name
    mat = UsdShade.Material.Get(bar.s, path)
    if not mat:
        mat = material(bar.s, folder, name, 0.65)
        tex = UsdShade.Shader.Define(bar.s, path + "/finish")
        tex.CreateIdAttr("UsdUVTexture")
        ty = Sdf.ValueTypeNames
        tex.CreateInput("file", ty.Asset).Set(
            Sdf.AssetPath("./" + folder.name + "/" + name + "_r.png")
        )
        tex.CreateInput("sourceColorSpace", ty.Token).Set("raw")
        reader = UsdShade.Shader.Get(bar.s, path + "/texcoord")
        tex.CreateInput("st", ty.Float2).ConnectToSource(reader.ConnectableAPI(), "result")
        for axis in ("wrapS", "wrapT"):
            tex.CreateInput(axis, ty.Token).Set("repeat")
        tex.CreateOutput("r", ty.Float)
        shader = UsdShade.Shader.Get(bar.s, path + "/surface")
        shader.GetInput("roughness").ConnectToSource(tex.ConnectableAPI(), "r")
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat)


def box_uv(mesh, axes=(0, 1)):
    """Unfold bevels per triangle, using the dominant face on end and edge cuts."""
    v = np.asarray(mesh.GetPointsAttr().Get())
    f = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
    tri = v[f]
    a, b, c = tri.transpose(1, 0, 2)
    face = np.argmax(np.abs(np.cross(b - a, c - a)), axis=1)
    u, w = axes
    side = 3 - u - w
    uv = tri[:, :, [u, w]].copy()
    for k, axis in enumerate(axes):
        mask = face == axis
        uv[mask, :, k] = tri[mask, :, side]
    return uv


def _timber(folder, rng):
    shape = (2048, 4096)
    y = np.indices(shape, dtype="f", sparse=True)[0]
    plank = y.astype("i") // 256
    phase = y + 3.9 * _noise(rng, shape, 100, 590) + 0.7 * _noise(rng, shape, 32, 160)
    rings = 0.44 * phase + 0.8 * np.sin(0.073 * phase)
    bands = np.sin(rings) + 0.33 * np.sin(2 * rings)
    grain = _noise(rng, shape, 2, 73)
    pores = np.maximum(0, _noise(rng, shape, 1, 11) - 0.85)
    dust = _noise(rng, shape)
    join = np.minimum(y % 256, 256 - y % 256)
    joint = np.exp(-1.45 * join**2)
    tone = (
        rng.normal(0, 7, 8).astype("f")[plank]
        + 6.0 * bands + 6.5 * grain - 17 * pores + 3.1 * dust
        + 6.4 * _noise(rng, shape, 46, 240) - 42 * joint
    )
    rgb = np.array([147, 108, 81], "f") + tone[..., None]
    _maps(
        folder, "ash", rgb,
        0.028 * bands + 0.042 * grain - 0.14 * pores - 0.38 * joint + 0.018 * dust,
        0.42 + 0.044 * grain + 0.082 * pores + 0.023 * dust,
    )


    _maps(
        folder, "walnut", (rgb * np.array([0.69, 0.65, 0.61], "f"))[::2, ::2],
        (0.06 * grain - 0.1 * pores)[::2, ::2], (0.48 + 0.035 * grain)[::2, ::2],
    )


def _cloth(folder, rng):
    shape = (1024, 1024)
    y, x = np.indices(shape, dtype="f")
    u = np.pi * (x / 8 + 0.04 * _noise(rng, shape, 64, 12))
    v = np.pi * (y / 8 + 0.04 * _noise(rng, shape, 12, 64))
    warp, weft = np.cos(u), np.cos(v)
    yarn = (warp**2 + weft**2) * 0.5 + 0.23 * warp * weft
    slub = _noise(rng, shape, 3, 80) + _noise(rng, shape, 64, 3)
    lint = _noise(rng, shape)
    tone = 43 * (yarn - 0.5) + 4 * slub + 5.3 * lint + 4 * _noise(rng, shape, 72, 74)
    for name, base in [
        ("lining", [142, 158, 159]),
        ("canvas", [65, 97, 107]),
        ("binding", [33, 67, 73]),
    ]:
        rgb = np.array(base, "f") + tone[..., None]
        _maps(folder, name, rgb, 0.93 * yarn + 0.067 * lint, 0.85 - 0.13 * yarn)


    # The seam follows the perimeter of the lining, not the individual weave tile.
    h, w = 2448, 3072
    y, x = np.indices((h, w), dtype="f", sparse=True)
    across = np.minimum(x, w - x)
    down = np.minimum(y, h - y)
    edge = np.minimum(across, down)
    row = np.where(across < down, y, x)
    stitch = np.exp(-((edge - 59.0) / 3.2) ** 2) * (row % 33 < 23)
    fold = np.exp(-((edge - 49.0) / 9.0) ** 2)

    def repeat(a):
        return np.tile(a, (3, 3))[:h, :w]

    value = repeat(tone) - 25 * fold + 53 * stitch
    rgb = np.array([136, 153, 156], "f") + value[..., None]
    height = repeat(0.93 * yarn + 0.067 * lint) + 1.55 * stitch - 1.33 * fold
    _maps(folder, "floorcloth", rgb, height, repeat(0.85 - 0.13 * yarn))


def _wool(folder, rng):
    shape = (512, 2048)
    y, x = np.indices(shape, dtype="f")
    # Five full twists in a 38 mm repeat. Each ply carries finer combed fibres.
    twist = 2 * np.pi * (3 * y / shape[0] + 5 * x / shape[1])
    twist += 0.27 * _noise(rng, shape, 86, 119)
    crest = np.sqrt(0.504 + 0.495 * np.cos(twist))
    fleck = _noise(rng, shape, 6, 13)
    fuzz = _noise(rng, shape)
    fibre = np.cos(20 * twist + 2.4 * _noise(rng, shape, 14, 30))
    shadow = 0.66 + 0.38 * crest + 0.06 * _noise(rng, shape, 54, 95)
    tone = 8 * fibre + 12 * fleck + 9 * fuzz + 23 * np.maximum(0, fleck - 1.1)
    for i, base in enumerate(([240, 206, 155], [190, 50, 76], [39, 140, 148], [225, 120, 61])):
        dye = np.array(base, "f") * shadow[..., None] + tone[..., None]
        if i == 1:
            dye *= (0.91 + 0.14 * crest)[..., None]
        height = 8.1 * crest + 0.53 * fibre + 0.16 * fuzz + 0.24 * fleck
        _maps(folder, f"ply{i}", dye, height, 0.92 - 0.16 * crest + 0.03 * fleck)


def _samples(folder, rng):
    # Stockinette columns, on a 48 mm square. Pairs of sloping legs nest in Vs.
    shape = (512, 512)
    y, x = np.indices(shape, dtype="f")
    u = (x + 0.92 * _noise(rng, shape, 23, 41)) / 32
    v = (y + 0.87 * _noise(rng, shape, 16, 42)) / 32
    pitch = v + 1.25 * np.abs(u % 1 - 0.5)
    leg = 1 - (2 * (pitch % 1) - 1) ** 2
    face = np.sqrt(leg) * (0.34 + 0.66 * np.abs(np.sin(u * (2 * np.pi))))
    slub = _noise(rng, shape, 3, 3)
    fine = _noise(rng, shape)
    tint = np.cos(31.4 * pitch) + 0.8 * slub
    for i, base in enumerate([
        (216, 191, 152), (161, 45, 53), (38, 120, 124), (202, 110, 54), (125, 117, 120)
    ]):
        value = (0.6 + 0.56 * face)[..., None] * np.array(base, "f")
        rgb = value + (7.5 * tint + 6 * fine)[..., None]
        if i == 4:
            rgb[(y > 300) & (y < 328) | (y > 358) & (y < 378)] *= [1.57, 1.51, 1.27]
        _maps(folder, f"knit{i}", rgb, 3.8 * face + 0.16 * tint, 0.87 - 0.11 * face)


def _pattern(folder, rng):
    # A two-colour stitch chart on the existing monitor, under satin glass.
    from PIL import ImageDraw

    screen = Image.new("RGB", (1536, 816), "#203034")
    pen = ImageDraw.Draw(screen)
    pen.rectangle((0, 0, 1536, 50), fill="#384548")
    pen.rectangle((1238, 50, 1536, 816), fill="#2f3b40")
    for row in range(23):
        for col in range(39):
            i, j = abs(col % 10 - 5), abs((row + 4) % 10 - 5)
            active = i + j in (1, 4) or i == j == 2
            x, y = 74 + col * 28, 112 + row * 28
            pen.rectangle((x, y, x + 25, y + 25), "#888879" if active else "#355557")
    for i, ink in enumerate(("#aba895", "#813845", "#396566", "#9b653d")):
        y = 122 + 86 * i
        pen.rectangle((1280, y, 1333, y + 53), ink)
        pen.line((1354, y + 15, 1461, y + 15), "#74797a", 6)
        pen.line((1354, y + 36, 1414, y + 36), "#556164", 4)
    film = _noise(rng, (816, 1536), 49, 78)
    _maps(folder, "chart", np.asarray(screen), 0.0 * film, 0.20 + 0.035 * film)


def _equipment(folder, rng):
    shape = (1024, 1024)
    y, x = np.indices(shape, dtype="f") / 1024
    film = _noise(rng, shape, 49, 37)
    micro = _noise(rng, shape)
    # Sparse handling marks in gloss only. The printed surface stays clean.
    mark = np.hypot((x - 0.32) * 1.32, y - 0.54)
    ridge = np.sin(1610 * mark) * np.exp(-85 * mark**2)
    for name, base, gloss, bump in [
        ("shell", [207, 210, 207], 0.32, 0.013),
        ("graphite", [64, 72, 78], 0.40, 0.027),
        ("pad", [34, 68, 76], 0.68, 0.052),
    ]:
        rough = gloss + 0.017 * film + 0.037 * micro + 0.076 * ridge
        rgb = np.array(base, "f") + (1.3 * film + 2.3 * micro)[..., None]
        _maps(folder, name, rgb, bump * micro, rough)


def equipment(bar, links):
    # Keep imported robot vertex positions, material boundaries and topology intact.
    palette = {mat.GetPath(): spec for spec, mat in bar.palette.items()}
    for link in links.values():
        for prim in link.GetAttr().GetPrim().GetChildren():
            mesh = UsdGeom.Mesh(prim)
            bound = UsdShade.MaterialBindingAPI(prim).GetDirectBinding().GetMaterial()
            color, finish = palette[bound.GetPath()]
            if finish == "steel" or max(color) < 0.04:
                continue
            if finish == "rubber":
                name = "pad"
            else:
                name = "shell" if max(color) > 0.5 else "graphite"
            bind(bar, mesh, name, box_uv(mesh) / 0.123, corners=True)


def finishes(folder):
    rng = np.random.default_rng(2143)
    _timber(folder, rng)
    _cloth(folder, rng)
    _wool(folder, rng)
    _pattern(folder, rng)
    _samples(folder, rng)
    _equipment(folder, rng)
