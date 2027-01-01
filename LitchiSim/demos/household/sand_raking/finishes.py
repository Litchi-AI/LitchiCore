"""Object-space materials for the sand garden. Distances are in metres."""

import numpy as np
from PIL import Image
from pxr import Sdf, UsdShade
from scipy.ndimage import gaussian_filter

from ...food.lime_slicing.citrus import bind, material


def _save(folder, name, values):
    Image.fromarray(np.uint8(values.clip(0, 255))).save(
        folder / (name + ".png"), compress_level=1
    )


def _finish(stage, folder, name, color, bump, roughness):
    """Encode height in texels, with the V axis pointing up the image."""
    _save(folder, name, color)
    dy, dx = np.gradient(bump)
    n = np.stack((-dx, dy, np.ones_like(dx)), axis=-1)
    n /= np.sqrt(1 + dx**2 + dy**2)[..., None]
    _save(folder, name + "_n", 127.5 + 127.5 * n)
    _save(folder, name + "_r", 255 * roughness)
    mat = material(stage, folder, name, 0.5)
    path = mat.GetPath()
    tex = UsdShade.Shader.Define(stage, path.AppendChild("roughness"))
    tex.CreateIdAttr("UsdUVTexture")
    ty = Sdf.ValueTypeNames
    tex.CreateInput("file", ty.Asset).Set(
        Sdf.AssetPath(f"./{folder.name}/{name}_r.png")
    )
    tex.CreateInput("sourceColorSpace", ty.Token).Set("raw")
    uv = UsdShade.Shader.Get(stage, path.AppendChild("texcoord"))
    tex.CreateInput("st", ty.Float2).ConnectToSource(uv.ConnectableAPI(), "result")
    for axis in "ST":
        tex.CreateInput("wrap" + axis, ty.Token).Set("repeat")
    tex.CreateOutput("r", ty.Float)
    shader = UsdShade.Shader.Get(stage, path.AppendChild("surface"))
    shader.GetInput("roughness").ConnectToSource(tex.ConnectableAPI(), "r")
    return mat


def quartz(stage, folder, high):
    # The bed is 234 mm across. Most grains span 3-7 texels at this density.
    fine = np.random.default_rng(187).standard_normal((4096, 4096), dtype="f")
    grit = gaussian_filter(fine, 1.45) * 5
    mineral = np.asarray(Image.fromarray(high.astype("f")).resize((4096, 4096)))
    tone = 24 * grit + 8 * fine - 56 * np.maximum(mineral - 1.0, 0)
    color = np.array([218, 210, 194], dtype="f") + tone[..., None]
    return _finish(
        stage, folder, "quartz", color, 0.48 * grit + 0.12 * fine, 0.78 - 0.07 * grit
    )


def timber(stage, folder, name, base, seed):
    """Long fibres, broken pores and wavy growth rings along local U."""
    rng = np.random.default_rng(seed)
    w, h = 2048, 1024

    def noise(x, y):
        field = rng.standard_normal((y, x), dtype="f")
        return np.array(Image.fromarray(field).resize((w, h)))

    y = np.arange(h, dtype="f")[:, None]
    grain = noise(7, 130)
    pores = np.maximum(noise(125, 820) - 0.74, 0)
    phase = y * 0.29 + 1.4 * noise(4, 7) + noise(2, 29) + 0.13 * grain
    rings = np.cos(phase) + 0.45 * np.sin(phase * 2)
    fine = noise(w, h)
    tone = 6 * rings + 6 * grain - 17 * pores + 2 * fine + 5 * noise(4, 12)
    if name == "walnut":
        # Each course spans two boards. A fine bevel runs with the fibres.
        seam = np.exp(-((np.mod(y + 256, 512) - 256) / 1.7) ** 2)
        tone -= 38 * seam
        x = np.arange(w, dtype="f")[None, :]
        stain = np.hypot(x - 537, y - 432)
        tone -= np.exp(-((stain - 61) / 5) ** 2) * (8 + 4 * grain)
    # Cross-fade both ends so no butt joint crosses the table or the rim.
    for band in (tone, grain, pores, fine, rings):
        blend = np.linspace(0.5, 0, 64, dtype="f") * (band[:, :64] - band[:, :-65:-1])
        band[:, :64] -= blend
        band[:, :-65:-1] += blend
    color = np.array(base, dtype="f") + tone[..., None]
    gloss = 0.36 if name == "lacquer" else 0.53
    return _finish(
        stage, folder, name, color, 0.06 * rings - 0.15 * pores + 0.03 * fine,
        gloss - 0.035 * grain + 0.07 * pores
    )


def cut_uv(v, faces, size, offset=(0.5, 0.5)):
    """Project sawn faces along local X. On the ends, follow curved rings."""
    tri = v[faces]
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    axis = np.abs(normal).argmax(axis=1)
    x, y, z = tri.transpose(2, 0, 1)
    u = np.where(axis[:, None] == 0, y, x)
    cross = np.hypot(y + 0.012, z + 0.019)
    t = np.where(axis[:, None] == 0, cross, np.where(axis[:, None] == 2, y, z))
    return np.stack((u, t), -1) / size + offset


def round_uv(v, faces, radius, size):
    """Wrap U around the vertical axis and close the seam within each face."""
    angle = np.arctan2(v[:, 1], v[:, 0]) / (2 * np.pi) + 0.5
    u = angle[faces]
    u += (np.ptp(u, axis=1) > 0.5)[:, None] & (u < 0.5)
    turns = max(1, round(2 * np.pi * radius / size[0]))
    across = v[:, 2] + np.linalg.norm(v[:, :2], axis=1)
    return np.stack((u * turns, across[faces] / size[1]), axis=-1)


def paint(env, part, points, mat, uv, smooth=False):
    mesh = env.geo(points, part.faces, (0.2, 0.17, 0.14), "", env.parent, smooth)
    bind(mesh, mat, uv)


def basalt(stage, folder):
    rng = np.random.default_rng(52)
    dust = rng.standard_normal((1024, 1024), dtype="f")
    speckle = gaussian_filter(dust, 1.6) * 5
    mottling = gaussian_filter(dust, 13) * 46
    y, x = np.indices(dust.shape, dtype="f")
    vein = np.sin(0.018 * y + 0.004 * x + 0.29 * np.sin(x * 0.03) + 0.1 * mottling)
    tone = 7 * speckle + 7 * mottling + 31 * np.exp(-150 * vein**2)
    return _finish(
        stage, folder, "basalt", [73, 80, 81] + tone[..., None],
        0.085 * speckle + 0.08 * dust, 0.54 + 0.05 * mottling
    )


def hardware(env, folder):
    """Retain the original link geometry and material boundaries."""
    from litchisim.render.ovrtx.hand_pair import GRAPHITE, IVORY, TITANIUM
    from pxr import UsdGeom

    rng = np.random.default_rng(15)
    stipple = rng.standard_normal((1024, 1024), dtype="f")
    wear = gaussian_filter(stipple, 22) * 78
    y, x = np.indices(stipple.shape, dtype="f")
    ellipse = np.hypot(x - 509, 0.73 * (y - 534))
    print_wear = np.exp(-((ellipse - 82) / 51) ** 2) * (1 + np.cos(ellipse * 1.20))
    shell = _finish(
        env.s, folder, "shell", [214, 216, 214] + (stipple + 2 * wear)[..., None],
        stipple * 0.026, 0.32 + 0.027 * wear - 0.043 * print_wear
    )
    alloy = env.coat(TITANIUM, "satin")
    shader = UsdShade.Shader.Get(env.s, alloy.GetPath().AppendChild("surface"))
    shader.GetInput("metallic").Set(0.86)
    shader.GetInput("roughness").Set(0.27)
    rubber = env.coat(GRAPHITE, "rubber")
    shader = UsdShade.Shader.Get(env.s, rubber.GetPath().AppendChild("surface"))
    shader.GetInput("roughness").Set(0.76)
    ceramic = env.coat(IVORY, "satin").GetPath()
    stone = basalt(env.s, folder)
    slate = (0.098, 0.122, 0.132)
    rock_paths = {
        env.coat(tuple(c + j * 0.02 for c in slate), "").GetPath() for j in range(4)
    }
    for prim in env.s.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        bound = prim.GetRelationship("material:binding").GetTargets()
        if not bound:
            continue
        if bound[0] == ceramic:
            mat, pitch = shell, 0.086
        elif bound[0] in rock_paths:
            mat, pitch = stone, 0.064
        else:
            continue
        mesh = UsdGeom.Mesh(prim)
        v = np.asarray(mesh.GetPointsAttr().Get())
        f = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
        bind(mesh, mat, cut_uv(v, f, pitch))


def celadon(stage, folder):
    """A pale rim with speckled iron glaze and throwing rings below it."""
    rng = np.random.default_rng(51)
    fine = rng.standard_normal((512, 2048), dtype="f")
    cloudy = gaussian_filter(fine, 16, mode="wrap") * 51
    dots = gaussian_filter(fine, 1.45, mode="wrap") * 5
    y = np.arange(512, dtype="f")[:, None]
    slip = np.sin(y * 0.35 + 0.22 * cloudy)
    rim = np.exp(-((y - 23 + 4 * cloudy) / 14) ** 2)
    tone = 12 * cloudy + 3 * slip + 4 * dots - 60 * np.maximum(dots - 1.75, 0)
    rgb = [54, 106, 110] + tone[..., None] + rim[..., None] * [126, 64, 42]
    return _finish(
        stage, folder, "celadon", rgb, 0.14 * slip + 0.05 * dots,
        0.23 + 0.021 * cloudy
    )
