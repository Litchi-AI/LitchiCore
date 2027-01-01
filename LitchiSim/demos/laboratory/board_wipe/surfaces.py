"""Procedural, object-locked finishes. Never author an opinion on a live texture file."""

import numpy as np
from PIL import Image
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade
from scipy.ndimage import gaussian_filter

from litchisim.render.ovrtx.workshop import verts

T = Sdf.ValueTypeNames


def _noise(rng, shape, rows, cols):
    low = rng.standard_normal((rows, cols), dtype=np.float32)
    return np.asarray(Image.fromarray(low).resize(shape[::-1], Image.Resampling.BICUBIC))


def _map(stage, folder, part, channel, pixels):
    """Use the same local texture coordinates as the captured albedo."""
    file = folder / f"{part}_{channel}.png"
    Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8)).save(file, compress_level=1)
    base = f"/World/{part}/Looks/Material/"
    if channel == "albedo":
        stage.OverridePrim(base + "Albedo").CreateAttribute("inputs:file", T.Asset).Set(Sdf.AssetPath(file.name))
        return
    tex = UsdShade.Shader.Define(stage, base + channel)
    tex.CreateIdAttr("UsdUVTexture")
    tex.CreateInput("file", T.Asset).Set(Sdf.AssetPath(file.name))
    tex.CreateInput("sourceColorSpace", T.Token).Set("raw")
    tex.CreateInput("st", T.Float2).GetAttr().SetConnections([Sdf.Path(base + "Texcoord.outputs:result")])
    surf = stage.OverridePrim(base + "Surface")
    if channel == "normal":
        tex.CreateInput("scale", T.Float4).Set(Gf.Vec4f(2, 2, 2, 1))
        tex.CreateInput("bias", T.Float4).Set(Gf.Vec4f(-1, -1, -1, 0))
        src = tex.CreateOutput("rgb", T.Float3)
        dst = surf.CreateAttribute("inputs:normal", T.Normal3f)
    else:
        src = tex.CreateOutput("r", T.Float)
        dst = surf.CreateAttribute("inputs:roughness", T.Float)
    dst.SetConnections([src.GetAttr().GetPath()])


def _normal(height):
    y, x = np.gradient(height)
    scale = 127.5 / np.sqrt(1 + x*x + y*y)
    return np.stack((128 - x*scale, 128 + y*scale, 128 + scale), axis=-1)


def _slate(stage, folder, bundle, rng):
    # Continue the initial edge tone onto the surrounding panel. Sample only the
    # outside few millimetres of the field, so letters cannot leak into the border.
    outer = Image.open(bundle / "assets/board_outer_albedo.png").resize((3950, 1150))
    field = Image.open(bundle / "assets/board_field_albedo.png").resize((1200, 900))
    y, x = np.ogrid[-175:975, -225:3725]
    u, v = x.clip(0, 1199), y.clip(0, 899)
    dist = np.hypot(x - u, y - v)
    border = gaussian_filter(np.asarray(field, np.float32), (1.5, 1.5, 0))[v, u]
    panel = np.asarray(outer, np.float32)
    grain = rng.standard_normal(dist.shape, dtype=np.float32)
    panel = panel + (border - panel) * np.exp(-dist / 24)[..., None] + grain[..., None] * 2.3
    _map(stage, folder, "board_outer", "albedo", panel)
    for part, shape in (("board_field", (3072, 4096)), ("board_outer", (1150, 3950))):
        tooth = rng.standard_normal(shape, dtype=np.float32)
        wear = _noise(rng, shape, 156, 21)
        _map(stage, folder, part, "normal", _normal(0.067 * tooth + 0.025 * wear))
        _map(stage, folder, part, "roughness", 167 + 7 * wear + 13 * tooth)


def _tool(stage, folder, rng):
    # The 160 mm backing map runs along the grain on the handle and across its ends.
    shape = (1024, 1024)
    y, x = np.ogrid[:1024, :1024]
    x, y = x.astype(np.float32), y.astype(np.float32)
    pore = _noise(rng, shape, 96, 900)
    undulation = _noise(rng, shape, 6, 9)
    grain = np.sin(0.16 * x + 3 * undulation + 0.55 * _noise(rng, shape, 4, 99))
    value = 0.98 + 0.046 * grain + 0.073 * pore + 0.068 * _noise(rng, shape, 4, 77)
    # Polished arrises, chalk lodged around the grip and in the pores.
    edge = np.minimum(np.abs(np.abs(x - 512) - 176), abs(abs(y - 512) - 480))
    edge = np.exp(-edge / 8.5)
    grip = np.exp(-np.square((abs(x - 512) - 243) / 34) - np.square((y - 512) / 125))
    pore_dust = np.clip(0.18 - 0.42 * pore, 0, 1)
    dust = (0.25 * edge + 0.41 * grip) * (0.48 + pore_dust)
    chalk = np.clip(0.085 * (_noise(rng, shape, 14, 12) - 1.0) + dust, 0, 0.45)
    wood = value[..., None] * np.array([169, 108, 61], np.float32)
    _map(stage, folder, "eraser_backing", "albedo", wood + (224 - wood) * chalk[..., None])
    _map(stage, folder, "eraser_backing", "roughness", 133 + 11 * grain + 107 * chalk)
    _map(stage, folder, "eraser_backing", "normal", _normal(0.072 * grain + 0.036 * pore))

    shape = (180, 1600)
    fuzz = rng.standard_normal(shape, dtype=np.float32)
    nap = _noise(rng, shape, 39, 665)
    flecks = _noise(rng, shape, 16, 77)
    mm = (179 - np.arange(180, dtype=np.float32)[:, None]) * 0.1
    rim = 3.55 + 0.94 * _noise(rng, shape, 2, 31) + 0.19 * nap
    dust = np.clip(0.93 - (mm - rim) / 3 + 0.08 * flecks + 0.09 * fuzz, 0, 1)
    dust += 0.24 * np.clip(_noise(rng, shape, 22, 66) - 0.34, 0, 1) * (1 - dust)
    wool = (76 + 19 * flecks + 27 * nap + 22 * fuzz)[..., None] * np.array([0.87, 0.96, 1.08])
    _map(stage, folder, "eraser_felt", "albedo", wool + (202 - wool) * (dust * 0.94)[..., None])
    _map(stage, folder, "eraser_felt", "normal", _normal(0.42 * nap + 0.31 * fuzz))


def finishes(stage, folder, bundle, manifest):
    rng = np.random.default_rng(642)
    _slate(stage, folder, bundle, rng)
    _tool(stage, folder, rng)
    _wood_uv(stage, bundle)
    _plaster(stage, folder, rng)
    dial = np.asarray(Image.open(bundle / "assets/clock_albedo.png"), np.float32)
    _map(stage, folder, "clock", "albedo", 0.96 * dial - 9)
    for part in ("board_field", "board_outer"):
        for channel in ("Albedo", "normal", "roughness"):
            tex = stage.OverridePrim(f"/World/{part}/Looks/Material/{channel}")
            for axis in "ST":
                tex.CreateAttribute("inputs:wrap" + axis, T.Token).Set("clamp")
    # Preserve the Panda's own panel boundaries, with neutral graphite inserts.
    for item in manifest["objects"]:
        if not item["name"].startswith("panda_"):
            continue
        asset = Usd.Stage.Open(str(bundle / item["asset"]))
        src = UsdGeom.PrimvarsAPI(asset.GetPrimAtPath("/Asset/Geometry"))
        values = np.asarray(src.GetPrimvar("displayColor").Get())
        tint = values.mean(axis=1, keepdims=True)
        colors = np.where(tint > 0.35, [0.73, 0.724, 0.69], tint * np.array([0.122, 0.148, 0.174]))
        if item["name"] == "panda_link6":
            # Give the small printed badge the same finish as the surrounding cap.
            x, y, z = np.asarray(UsdGeom.Mesh(src.GetPrim()).GetPointsAttr().Get()).T
            colors[(z > 0.05) & (x*x + y*y < 0.016**2)] = (0.028, 0.033, 0.039)
        geom = stage.OverridePrim("/World/" + item["prim_name"] + "/Geometry")
        geom.CreateAttribute("primvars:displayColor", T.Color3fArray).Set(verts(colors))


def _plaster(stage, folder, rng):
    # Painted 400 x 200 mm blockwork, just enough of a joint left after repainting.
    shape = (950, 3900)
    y, x = np.ogrid[:shape[0], :shape[1]]
    joints = np.minimum(abs(y % 100 - 50), abs((x + (y + 50) // 100 * 100) % 200 - 100))
    mortar = np.exp(-(joints / 1.45) ** 2).astype(np.float32)
    roller = rng.standard_normal(shape, dtype=np.float32)
    tone = (1 + 0.021 * _noise(rng, shape, 16, 62) + 0.017 * roller - 0.096 * mortar
            - 0.08 * np.exp(-abs(x - 950) / 20))
    _map(stage, folder, "wall", "albedo", tone[..., None] * np.array([206, 195, 169], np.float32))
    _map(stage, folder, "wall", "normal", _normal(0.061 * roller - 0.29 * mortar))


def _wood_uv(stage, bundle):
    # Turn the grain around the long edges without changing a single corner.
    asset = Usd.Stage.Open(str(bundle / "assets/eraser_backing.usda"))
    mesh = UsdGeom.Mesh(asset.GetPrimAtPath("/Asset/Geometry"))
    points = np.asarray(mesh.GetPointsAttr().Get())
    side = np.abs(np.asarray(mesh.GetNormalsAttr().Get())[:, 0]) > 0.5
    uv = np.array(UsdGeom.PrimvarsAPI(mesh).GetPrimvar("st").Get())
    x, y, z = points[side].T
    uv[side, 0] = 0.5 + np.sign(x) * (0.0675 - z) / 0.16
    uv[side, 1] = 0.5 + y / 0.16
    geom = stage.OverridePrim("/World/eraser_backing/Geometry")
    geom.CreateAttribute("primvars:st", T.TexCoord2fArray).Set(uv.tolist())
