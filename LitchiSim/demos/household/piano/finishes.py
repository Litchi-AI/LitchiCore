"""Object-local finishes for the existing key caps, case, arms and bench."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from pxr import Sdf, UsdGeom, UsdShade, Vt

from demos.household.watercolor.appearance import linear
from demos.industrial.insole_trimming.replay import CERAMIC, CARBON, RUBBER, STEEL

from .scene import xof

BENCH = linear("957559")


def _noise(rng, size, nx, ny):
    sample = rng.standard_normal((ny, nx), dtype="f")
    return np.asarray(Image.fromarray(sample).resize(size, Image.Resampling.BICUBIC))


def _wood(rng, base, strength, boards):
    """Long pores across the grain's slower undulations."""
    w, h = size = 2048, 1024
    x = np.arange(w, dtype="f")[None, :]
    y = np.arange(h, dtype="f")[:, None]
    rings = y + 3.7 * _noise(rng, size, 5, 13) + 1.9 * np.sin(x / 208 + y / 67)
    grain = (
        0.041 * _noise(rng, size, 13, 103)
        + 0.057 * _noise(rng, size, 56, 766)
        + 0.048 * _noise(rng, size, 246, 1024)
        + 0.036 * np.sin(rings * 0.69)
        + 0.014 * np.sin(rings * 1.72)
        + 0.022 * _noise(rng, size, w, h)
    )
    if boards:
        for k in range(0, h, 128):
            grain[k:k + 128] += rng.uniform(-0.053, 0.053)
            grain[k] -= 0.17
    return (1 + strength * grain[..., None]) * np.array(base, dtype="f")


def _played(rng):
    # One 410 by 180 mm swatch. The variations are in gloss, not displacement.
    w, h = size = 4096, 1800
    finish = (
        0.008 * _noise(rng, size, 160, 24)
        + 0.012 * _noise(rng, size, 70, 45)
        + 0.008 * _noise(rng, size, w, h)
    )
    x, y = np.meshgrid(np.arange(-74, 74), np.arange(-112, 112))
    for _ in range(37):
        i = rng.integers(74, w - 74)
        j = rng.integers(1080, h - 112)
        r = np.hypot((x + y * rng.uniform(-0.32, 0.32)) / 56, y / 89)
        ridges = np.sin(108 * r + 0.026 * y)
        finish[j - 112:j + 112, i - 74:i + 74] += (
            np.clip((1 - r) * 3, 0, 1) * (0.034 + 0.019 * ridges)
        )
    marks = Image.new("L", size)
    pen = ImageDraw.Draw(marks)
    for _ in range(620):
        u, v = rng.integers(w), rng.integers(h)
        pen.line((u, v, u + rng.integers(-12, 12), v + rng.integers(9, 108)), 21)
    return finish + np.asarray(marks) / np.float32(255)


def _map(stage, mat, channel, name, values):
    """Use sRGB only on colour. Specify red for single-channel data."""
    root = mat.GetPath()
    path = Path(stage.GetRootLayer().realPath).with_name(f"{name}_{channel}.png")
    rgb = channel == "diffuseColor"
    arr = np.rint(np.clip(values if rgb else 255 * values, 0, 255)).astype("uint8")
    Image.fromarray(arr).save(path, compress_level=1)
    shader = UsdShade.Shader.Get(stage, root.AppendChild("surface"))
    reader = UsdShade.Shader.Define(stage, root.AppendChild("UV"))
    reader.CreateIdAttr("UsdPrimvarReader_float2")
    types = Sdf.ValueTypeNames
    reader.CreateInput("varname", types.Token).Set("st")
    src = UsdShade.Shader.Define(stage, root.AppendChild(channel))
    src.CreateIdAttr("UsdUVTexture")
    src.CreateInput("file", types.Asset).Set("./" + path.name)
    src.CreateInput("sourceColorSpace", types.Token).Set("sRGB" if rgb else "raw")
    for axis in "ST":
        src.CreateInput("wrap" + axis, types.Token).Set("repeat")
    src.CreateInput("st", types.Float2).ConnectToSource(
        reader.ConnectableAPI(), "result"
    )
    if channel == "normal":
        src.CreateInput("scale", types.Float4).Set((2, 2, 2, 1))
        src.CreateInput("bias", types.Float4).Set((-1, -1, -1, 0))
        shader.CreateInput(channel, types.Normal3f)
    output = "r" if channel == "roughness" else "rgb"
    shader.GetInput(channel).ConnectToSource(src.ConnectableAPI(), output)


def _uv(mesh, uv):
    st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
        "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex
    )
    st.Set(Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(uv, dtype="f")))


def finish(sc, case):
    """Assign gloss maps only after Replay has batched the original meshes."""
    rng = np.random.default_rng(222)
    kinds = {}
    gloss = _played(rng)
    # A slightly directional satin tooth, ~0.6 degree RMS tangent slope.
    dy, dx = np.gradient(_noise(rng, (2048, 900), 1792, 496))
    normal = np.stack((0.5 - dx * 0.007, 0.5 - dy * 0.007, np.ones_like(dx)), -1)
    for (color, kind), mat in sc.palette.items():
        sh = UsdShade.Shader.Get(sc.s, mat.GetPath().AppendChild("surface"))
        if color == BENCH:
            # Reuse the existing table shader and its face-corner UVs.
            oak = _wood(rng, (132, 107, 85), 1.13, True)
            _map(sc.s, mat, "diffuseColor", "wood", oak)
            sh.GetInput("roughness").Set(0.48)
            kinds[mat.GetPath()] = "bench"
        elif color == case and kind == "casework":
            veneer = _wood(rng, (64, 35, 29), 1.9, False)
            _map(sc.s, mat, "diffuseColor", "rose", veneer)
            varnish = 0.284 + _noise(rng, (1024, 512), 82, 391) * 0.023
            _map(sc.s, mat, "roughness", "rose", varnish)
            kinds[mat.GetPath()] = kind
        elif kind in ("ivory", "ebony"):
            rough = 0.235 if kind == "ivory" else 0.265
            _map(sc.s, mat, "roughness", kind, gloss + rough)
            _map(sc.s, mat, "normal", kind, normal)
            kinds[mat.GetPath()] = kind
        elif color in (CERAMIC, CARBON, RUBBER, STEEL):
            rough = {CERAMIC: 0.327, CARBON: 0.265, RUBBER: 0.61, STEEL: 0.29}[color]
            sh.GetInput("roughness").Set(rough)
            if color == CERAMIC:
                sh.GetInput("diffuseColor").Set((0.485, 0.528, 0.585))
                satin = 0.33 + 0.018 * _noise(rng, (1024, 1024), 608, 608)
                _map(sc.s, mat, "roughness", "shell", satin)
                kinds[mat.GetPath()] = "shell"
            elif color == STEEL:
                sh.GetInput("metallic").Set(0.79)
        elif kind == "metal":
            sh.GetInput("metallic").Set(0.84)
            sh.GetInput("roughness").Set(0.24)
    notes = {f"Link{sc.m.body(f'key{i}').id}": i for i in range(21, 109)}
    for prim in sc.s.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        mat, = prim.GetRelationship("material:binding").GetTargets()
        if mat not in kinds:
            continue
        mesh = UsdGeom.Mesh(prim)
        x, y, z = np.asarray(mesh.GetPointsAttr().Get()).T
        if kinds[mat] == "bench":
            st = UsdGeom.PrimvarsAPI(mesh).GetPrimvar("st")
            uv = np.asarray(st.Get()) * (0.69 / 1.72, 0.33 / 1.16) + 0.5
            st.Set(Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(uv, dtype="f")))
            continue
        if kinds[mat] == "shell":
            uv = np.c_[x + 0.41 * z, y - 0.67 * z] / 0.12
        elif kinds[mat] == "casework":
            uv = np.c_[x / 1.4 + 0.5, (y + z) / 0.7]
        else:
            pitch = xof(notes[prim.GetParent().GetName()])
            uv = np.c_[(x + pitch) / 0.41, (y + 0.23 + z * 0.17) / 0.18]
        _uv(mesh, uv)
