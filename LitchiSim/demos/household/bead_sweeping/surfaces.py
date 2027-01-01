"""Local, metre-scaled finish maps. No image or UV depends on replay time."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from pxr import Gf, Sdf, UsdGeom, UsdShade, Vt


def _noise(rng, shape, spacing):
    samples = np.maximum(2, np.ceil(np.array(shape) / spacing).astype(int))
    data = rng.standard_normal(samples, dtype=np.float32)
    return np.asarray(Image.fromarray(data).resize(shape[::-1], Image.Resampling.BICUBIC))


def _save(folder, name, pixels):
    Image.fromarray(np.clip(pixels, 0, 255).astype("uint8")).save(
        folder / name, compress_level=2
    )


def _relief(folder, name, height):
    dy, dx = np.gradient(height)
    slopes = np.stack((-dx, dy, np.ones_like(dx)), axis=-1)
    slopes /= np.linalg.norm(slopes, axis=-1, keepdims=True)
    _save(folder, name, (slopes + 1) * 127.5)


def _map(mat, channel, file):
    """Connect a layer-relative file, using red for scalar data."""
    stage, path = mat.GetPrim().GetStage(), mat.GetPath()
    ty = Sdf.ValueTypeNames
    sh = UsdShade.Shader.Get(stage, path.AppendChild("surface"))
    uv = UsdShade.Shader.Define(stage, path.AppendChild("UV"))
    uv.CreateIdAttr("UsdPrimvarReader_float2")
    uv.CreateInput("varname", ty.Token).Set("st")
    tex = UsdShade.Shader.Define(stage, path.AppendChild(channel))
    tex.CreateIdAttr("UsdUVTexture")
    tex.CreateInput("file", ty.Asset).Set("./" + file)
    tex.CreateInput("sourceColorSpace", ty.Token).Set(
        "sRGB" if channel == "diffuseColor" else "raw"
    )
    for axis in "ST":
        tex.CreateInput("wrap" + axis, ty.Token).Set("repeat")
    tex.CreateInput("st", ty.Float2).ConnectToSource(uv.ConnectableAPI(), "result")
    if channel == "normal":
        tex.CreateInput("scale", ty.Float4).Set(Gf.Vec4f(2, 2, 2, 1))
        tex.CreateInput("bias", ty.Float4).Set(Gf.Vec4f(-1, -1, -1, 0))
        sh.CreateInput(channel, ty.Normal3f)
    component = "r" if channel == "roughness" else "rgb"
    sh.GetInput(channel).ConnectToSource(tex.ConnectableAPI(), component)


def _uv(mesh, tile, origin=(0, 0, 0), *, slab=False):
    """Project each local face, including the vertical edges of the slab."""
    points = np.array(mesh.GetPointsAttr().Get()) - origin
    faces = np.array(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
    p = points[faces]
    n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    axes = np.array([[1, 2], [0, 2], [0, 1]])[np.argmax(abs(n), axis=1)]
    st = np.take_along_axis(p, axes[:, None], axis=2) / tile + 0.5
    if slab:
        ends = np.argmax(abs(n), axis=1) == 0
        st[ends, :, 1] = 0.998 + p[ends, :, 2] / 1.8
    _coordinates(mesh, st)


def _coordinates(mesh, st):
    pv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
        "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying
    )
    pv.Set(Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(st.reshape(-1, 2), "f")))


def filament_finish(sc, mesh, shade, faces, steps, sides):
    """Keep filament streaks registered to the bending core of each tuft."""
    # Unroll each strip over its angular seam. Only the positions are animated.
    u = (faces % sides) / sides
    u += (np.ptp(u, axis=1, keepdims=True) > 0.5) & (u < 0.5)
    u += (faces // (steps * sides)) * 0.387
    v = 0.98 - 0.96 * (faces // sides % steps) / (steps - 1)
    _coordinates(mesh, np.stack((u, v), axis=-1))

    # About 70 visible filaments around a 20 mm circumference.
    rng = np.random.default_rng(604)
    y, x = np.mgrid[:512, :1024]
    phase = x / 1024 + 0.0032 * _noise(rng, x.shape, (301, 160))
    index = np.floor(70 * phase).astype(int) % 70
    glint = np.sin(2 * np.pi * 70 * phase)
    value = 55 + rng.normal(0, 18, 70)[index] + 13 * glint + 11 * y / 512
    folder = Path(sc.s.GetRootLayer().realPath).parent
    _save(folder, "tuft.png", value[:, :, None] * [0.90, 0.96, 1.0])
    _map(sc.coat(shade, "rubber"), "diffuseColor", "tuft.png")


def _maple(folder):
    """Glued maple strips. Bend independent bands of earlywood and open pores."""
    rng = np.random.default_rng(768)
    size = 4096
    colour = np.empty((size, size, 3), dtype="uint8")
    relief = np.empty((size, size), dtype="f")
    roughness = np.empty_like(relief)
    start = 0
    while start < size:
        h = min(rng.integers(204, 356), size - start)
        shape = (h, size)

        def field(y, x):
            return _noise(rng, shape, (y, x))

        # The same warp carries the wide grain, pores and finish.
        warp = 7 * field(280, 680) + 2.75 * field(99, 308) + 0.32 * field(9, 62)
        y = np.arange(h, dtype="f")[:, None] + warp
        x = np.arange(size)[None, :]

        def fibres(pitch, length):
            f = field(pitch, length)
            return f[np.rint(y).astype(int) % h, x]

        rings = np.sin(y * rng.uniform(0.22, 0.40) + field(105, 580))
        pores = np.maximum(0, -fibres(1.1, 15) - 0.94)
        grain = (5.8 * fibres(23, 500) + 3.7 * fibres(4, 213) +
                 4.2 * fibres(1, 60) - 16 * pores - 5 * np.maximum(0, rings) ** 4)
        grain += 2.6 * field(1, 1) + 2.7 * field(150, 370) + rng.normal(0, 4)
        grain[0] -= 41
        if h > 1:
            grain[1] -= 10
        rows = slice(start, start + h)
        colour[rows] = np.clip([179, 143, 109] + grain[:, :, None] * [0.88, 1, 1.07], 0, 255)
        roughness[rows] = 154 + 8 * field(70, 114) - 0.6 * grain + 12 * pores
        relief[rows] = 0.005 * grain - 0.052 * pores
        start += h
    # Reserve the thin unused margin of the atlas for exposed end grain.
    y, x = np.mgrid[:152, :size]
    radius = np.hypot((x % 213) - 93, y + 60) + 1.5 * _noise(rng, x.shape, 11)
    rings = np.sin(radius * 0.64)
    colour[:152] = np.clip(colour[:152] * 0.92 + 8 * rings[..., None], 0, 255)
    relief[:152] = rings * 0.045
    _save(folder, "wood_diffuseColor.png", colour)
    _save(folder, "maple_roughness.png", roughness)
    _relief(folder, "maple_normal.png", relief)


def _grid(folder):
    board = Image.new("RGB", (1850, 1500), (50, 96, 88))
    draw = ImageDraw.Draw(board)
    for i in range(36):
        shade = (143, 171, 146) if i % 5 == 0 else (101, 141, 125)
        coord = 50 + i * 50
        draw.line((coord, 50, coord, 1450), shade, 2)
        if i <= 28:
            draw.line((50, coord, 1800, coord), shade, 2)
    for i in range(350):
        x = 50 + 5 * i
        draw.line((x, 1450, x, 1450 + (21 if i % 5 == 0 else 10)), (164, 188, 161), 2)
    board.save(folder / "cutting.png")


def _wear(folder):
    """Fine mould texture, faint wipe marks and partial fingertip swirls."""
    rng = np.random.default_rng(61)
    shape = (1536, 1536)
    grit = _noise(rng, shape, 1.0)
    wear = _noise(rng, shape, 48) * 6
    marks = Image.new("L", shape)
    draw = ImageDraw.Draw(marks)
    for _ in range(235):
        a = rng.uniform(-np.pi, np.pi)
        start = rng.integers(0, shape)
        end = start + rng.exponential(67) * np.array([np.cos(a), np.sin(a)])
        draw.line([tuple(start), tuple(end)], int(rng.integers(20, 78)))
    for cy, cx in rng.integers(94, 1440, size=(20, 2)):
        y, x = np.mgrid[-86:86, -72:72]
        r = np.hypot(x + 0.003 * y**2, 0.8 * y)
        halo = np.exp(-r**2 / 1950)
        wear[cy-86:cy+86, cx-72:cx+72] += halo * (13 + 19 * np.sin(1.58 * r))
    _save(folder, "mould_roughness.png", 77 + wear + 5 * grit + np.asarray(marks))
    _relief(folder, "mould_normal.png", 0.019 * grit - 0.001 * np.asarray(marks))
    _relief(folder, "pad_normal.png", 0.092 * _noise(rng, shape, 1.65))


def textures(sc, top, mat, enamel, pads):
    folder = Path(sc.s.GetRootLayer().realPath).parent
    _maple(folder)
    _grid(folder)
    _wear(folder)
    for coating in enamel:
        _map(coating, "roughness", "mould_roughness.png")
        _map(coating, "normal", "mould_normal.png")
    for pad in pads:
        _map(pad, "normal", "pad_normal.png")
    lacquer = {m.GetPath() for m in enamel + pads}
    _map(top, "roughness", "maple_roughness.png")
    _map(top, "normal", "maple_normal.png")
    _map(mat, "diffuseColor", "cutting.png")
    for prim in sc.s.Traverse():
        if prim.IsA(UsdGeom.Mesh):
            material = UsdShade.MaterialBindingAPI(prim).GetDirectBinding().GetMaterialPath()
            if material in lacquer:
                _uv(UsdGeom.Mesh(prim), 0.18)
            if material == top.GetPath():
                _uv(UsdGeom.Mesh(prim), 1.8, slab=True)
            if material == mat.GetPath():
                _uv(UsdGeom.Mesh(prim), [0.37, 0.30], (-0.16, 0.332, 0))
