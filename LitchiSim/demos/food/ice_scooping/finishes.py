"""Local-scale surface finishes for the ice station."""

import numpy as np
from PIL import Image, ImageDraw
from pxr import Sdf, UsdGeom, UsdShade

from demos.food.lime_slicing.citrus import bind, material


def _noise(rng, shape, spacing):
    """Bicubic random field with separate row and column scales."""
    h, w = shape
    dy, dx = np.broadcast_to(spacing, 2)
    grid = rng.standard_normal((round(h / dy), round(w / dx)), dtype="f")
    return np.asarray(Image.fromarray(grid).resize((w, h), Image.Resampling.BICUBIC))


def _finish(bar, name, color, height, roughness, metal=0.0):
    """Write sRGB and raw maps alongside this view's USD layer."""
    folder = bar.look.folder
    gy, gx = np.gradient(height)
    norm = np.stack((-gx, gy, np.ones_like(gx)), axis=-1)
    norm /= np.linalg.norm(norm, axis=-1, keepdims=True)
    for suffix, values in [
        ("", color),
        ("_n", 127.5 * (norm + 1)),
        ("_r", roughness * 255),
    ]:
        data = np.clip(values, 0, 255).astype("uint8")
        Image.fromarray(data).save(folder / (name + suffix + ".png"), compress_level=1)
    mat = material(bar.s, folder, name, float(roughness.mean()))
    path = str(mat.GetPath())
    ty = Sdf.ValueTypeNames
    sh = UsdShade.Shader.Get(bar.s, path + "/surface")
    sh.CreateInput("metallic", ty.Float).Set(metal)
    uv = UsdShade.Shader.Get(bar.s, path + "/texcoord")
    tex = UsdShade.Shader.Define(bar.s, path + "/roughness")
    tex.CreateIdAttr("UsdUVTexture")
    file = "./" + folder.name + "/" + name + "_r.png"
    tex.CreateInput("file", ty.Asset).Set(Sdf.AssetPath(file))
    tex.CreateInput("sourceColorSpace", ty.Token).Set("raw")
    tex.CreateInput("wrapS", ty.Token).Set("repeat")
    tex.CreateInput("wrapT", ty.Token).Set("repeat")
    tex.CreateInput("st", ty.Float2).ConnectToSource(uv.ConnectableAPI(), "result")
    tex.CreateOutput("r", ty.Float)
    sh.GetInput("roughness").ConnectToSource(tex.ConnectableAPI(), "r")
    return mat


def walnut(bar, mesh, v):
    """Oiled full-length staves with open pores and old tumbler rings."""
    rng = np.random.default_rng(2694)
    shape = (2944, 4096)
    h, w = shape

    def noise(spacing):
        return _noise(rng, shape, spacing)

    y = np.arange(h, dtype="f")[:, None]
    x = np.arange(w, dtype="f")[None, :]
    # Slowly wandering growth lines and intermittent streaks along the grain.
    row = y + 12 * noise((180, 640)) + 1.4 * noise((22, 235))
    growth = np.sin(row * 0.21 + 1.8 * np.sin(row * 0.051))
    pores = np.maximum(0, noise((1, 13)) - 0.95)
    grain = noise((2, 72))
    dust = noise(1)
    joints = np.array([0, 319, 663, 1094, 1440, 1902, 2290, 2638, h])
    stain = np.repeat([2, -7, 5, -2, -5, 6, 0, -5], np.diff(joints)).astype("f")
    seams = np.zeros((h, 1), dtype="f")
    seams[joints[1:-1]] = 1
    rings = np.zeros(shape, "f")
    for a, b, r in [(0.204, 0.666, 188), (0.83, 0.71, 153), (0.184, 0.65, 187)]:
        d = np.hypot(x - a * w, y - b * h)
        rings += np.exp(-(((d - r) / 6) ** 2))
    rings *= np.clip(0.6 + 0.6 * noise(36) + dust * 0.18, 0, 1)
    tone = (
        stain[:, None] + 6.5 * noise((44, 400)) + 5.5 * growth + 5 * grain
        + 4 * dust - 20 * pores - 27 * seams - 18 * rings
    )
    base = np.array([141, 99, 72], dtype="f") + tone[..., None]
    height = 0.026 * dust + 0.04 * grain - 0.24 * seams - 0.12 * pores
    roughness = 0.39 + 0.044 * noise(50) + 0.022 * dust + 0.13 * rings
    finish = _finish(bar, "Walnut", base, height, roughness)
    # Fold the same grain around the long edges and expose cross grain at the ends.
    xy = v[:, :2].copy()
    side = np.argmax(np.abs(v[:, :2]) / [0.475, 0.34], axis=1)
    i = np.arange(len(v))
    xy[i, side] += np.sign(xy[i, side]) * v[:, 2]
    bind(mesh, finish, xy / [0.95, 0.68] + 0.5)


def _project(mesh, mat, scale, origin=(0.0, 0.0, 0.0)):
    """Box projections in rest metres, with the brushed axis along local X."""
    v = np.asarray(mesh.GetPointsAttr().Get())
    f = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
    v = v - np.asarray(origin, dtype="f")
    a, b, c = v[f].transpose(1, 0, 2)
    side = np.abs(np.cross(b - a, c - a)).argmax(axis=1)
    uv = np.where(
        (side == 2)[:, None, None],
        v[f][:, :, :2],
        np.stack((np.where((side == 0)[:, None], v[f, 1], v[f, 0]), v[f, 2]), -1),
    )
    bind(mesh, mat, uv / scale + 0.5)


def tools(bar, bin_mesh, blades):
    """Brushed steel with cross scratches and a mottled injection-moulded bin."""
    rng = np.random.default_rng(331)
    shape = (1536, 1536)
    brush = _noise(rng, shape, (1, 94))
    scuffs = Image.new("L", shape)
    draw = ImageDraw.Draw(scuffs)
    for _ in range(630):
        x, y = rng.uniform(0, shape[0], 2)
        dx, dy = rng.normal(0, (113, 27))
        draw.line((x, y, x + dx, y + dy), int(rng.uniform(75, 235)))
    score = np.asarray(scuffs, "f") / 255
    marks = _noise(rng, shape, 74)
    tone = 6 * brush + 4 * marks - 31 * score
    mat = _finish(
        bar, "Brushed", np.array([198, 201, 204], "f") + tone[..., None],
        0.022 * brush - 0.061 * score, 0.335 + 0.016 * brush + 0.028 * marks + 0.18 * score,
        metal=0.84,
    )
    for mesh in blades:
        _project(mesh, mat, 0.177, (0.07, 0.0, 0.035))
    grit = _noise(rng, shape, 1.2)
    tone = 5 * grit + 1.6 * marks + 10 * score
    mat = _finish(
        bar, "Basin", np.array([73, 94, 99], "f") + tone[..., None],
        0.053 * grit - 0.09 * score, 0.345 + 0.047 * marks + 0.025 * grit,
    )
    _project(bin_mesh, mat, 0.342)


def label(bar, mesh, x, y, color, index):
    """A small printed citrus cross section on the front of each syrup bottle."""
    name = "Syrup" + str(index)
    paper = Image.new("RGB", (1024, 300), (231, 217, 183))
    draw = ImageDraw.Draw(paper)
    for i in (10, 15, 285, 290):
        draw.line((0, i, 1024, i), color, width=2)
    for cx in (170, 512, 854):
        draw.ellipse((cx - 84, 52, cx + 84, 220), outline=color, width=6)
        for a in range(0, 360, 45):
            draw.pieslice((cx - 72, 64, cx + 72, 208), a + 3, a + 42, fill=color)
        draw.rounded_rectangle((cx - 59, 244, cx + 59, 251), radius=3, fill=color)
    paper.save(bar.look.folder / (name + ".png"))
    mat = material(bar.s, bar.look.folder, name, 0.63, normal=False)
    v = np.asarray(mesh.GetPointsAttr().Get())
    f = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
    u = np.arctan2(v[:, 0] - x, y - v[:, 1]) / (2 * np.pi) + 0.5
    uv = np.column_stack((u, (v[:, 2] - v[:, 2].min()) / np.ptp(v[:, 2])))[f]
    seam = np.ptp(uv[..., 0], axis=1) > 0.5
    uv[..., 0] += seam[:, None] & (uv[..., 0] < 0.5)
    bind(mesh, mat, uv)


def shells(bar, links):
    """Keep the workcell's mesh splits. Only coat the pale moulded shells."""
    enamel = {
        mat.GetPath()
        for (color, kind), mat in bar.palette.items()
        if kind == "satin" and min(color) > 0.58
    }
    rng = np.random.default_rng(7362)
    shape = (1024, 1024)
    freckles = _noise(rng, shape, 1)
    wipe = _noise(rng, shape, (71, 32))
    tone = 2.0 * freckles + 1.6 * wipe
    coat = _finish(
        bar, "Enamel", np.array([214, 213, 208], "f") + tone[..., None],
        0.023 * freckles, 0.32 + 0.028 * wipe + 0.018 * freckles,
    )
    for op in links.values():
        for prim in op.GetAttr().GetPrim().GetChildren():
            mesh = UsdGeom.Mesh(prim)
            if not mesh:
                continue
            targets = prim.GetRelationship("material:binding").GetTargets()
            if targets and targets[0] in enamel:
                _project(mesh, coat, 0.134)
