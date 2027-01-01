"""Local, deterministic surface maps for the instrument and practice bench."""

import numpy as np
from PIL import Image, ImageDraw
from pxr import Gf, Sdf, UsdGeom, UsdShade, Vt
from litchisim.render.ovrtx import solids
from litchisim.render.ovrtx.film import vec3


def _noise(rng, size, grid):
    sample = rng.standard_normal(grid[::-1], dtype=np.float32)
    return np.asarray(Image.fromarray(sample).resize(size, Image.Resampling.BICUBIC))


def _save(path, values):
    Image.fromarray(np.clip(values, 0, 255).astype("uint8")).save(path, compress_level=1)
    return path


def _normal(path, height):
    dy, dx = np.gradient(height)
    return _save(path, np.stack([128 - dx * 127, 128 + dy * 127, np.full_like(dx, 255)], -1))


def _timber(folder, name, tone, size, planks=False):
    rng = np.random.default_rng(131 if planks else 36)
    w, h = size
    x = np.linspace(0, 1, w, dtype=np.float32)
    y = np.linspace(0, 1, h, dtype=np.float32)[:, None]
    curl = 0.012 * _noise(rng, size, (4, 7)) + 0.0015 * _noise(rng, size, (9, 27))
    rings = np.sin(290 * (y + curl + 0.022 * np.sin(x * 7 + y * 16)))
    pores = _noise(rng, size, (w // 38, h))
    grain = 4 * _noise(rng, size, (10, h // 8)) + 4 * rings - 8 * np.maximum(rings, 0) ** 9
    grain += 6 * pores + 4 * _noise(rng, size, size) + 3 * _noise(rng, size, (w // 4, h // 3))
    if planks:
        for cut, tint in ((.16, 7), (.36, -12), (.57, 5), (.78, -6), (.92, 9)):
            grain += (y > cut) * tint - np.exp(-((y - cut) * h / 1.25) ** 2) * 40
        # Old cup ring and fine marks in the finish, in tabletop UVs.
        radius = np.hypot((x - .685) * 1.10, (y - .212) * .55)
        ring = np.exp(-((radius - .037 + .00028 * curl) / .00086) ** 2)
        grain += ring * (6 + 4 * _noise(rng, size, (107, 94)))
        cuts = Image.new("L", size)
        pen = ImageDraw.Draw(cuts)
        for _ in range(480):
            a, b = rng.uniform([0, 0], size)
            pen.line((a, b, a + rng.uniform(-110, 140), b + rng.uniform(-42, 42)), int(rng.integers(5, 34)))
        grain += np.asarray(cuts)
    color = _save(folder / f"{name}.png", grain[..., None] + np.float32(tone))
    finish = 62 if name == "lacquer" else 106
    rough = _save(folder / f"{name}_r.png", finish + 6 * _noise(rng, size, (31, 59)) - 0.9 * grain)
    normal = _normal(folder / f"{name}_n.png", .0018 * grain + .011 * pores)
    return color, rough, normal


def _steel(folder):
    """One UV strip per bar, with brushing parallel to the long edges."""
    rng = np.random.default_rng(454)
    w, h = size = (2048, 1280)
    brush = _noise(rng, size, (w, 12))
    mottling = _noise(rng, size, (48, 42))
    grit = _noise(rng, size, size)
    grain = 5.0 * brush + 3.5 * grit + 2 * mottling
    # UV margins are 2% of each strip. Shape reflected light at the edges
    # without displacing any of the measured vertices.
    x = (np.arange(w, dtype=np.float32) + .5) % 256
    y = np.arange(h, dtype=np.float32)[:, None] + .5
    distance = np.minimum(np.minimum(x, 256 - x) - 5.12, np.minimum(y, h - y) - 25.6)
    lip = np.exp(-np.maximum(0, distance) / 2.4)
    wear = np.zeros((h, w), np.float32)
    for i in range(8):
        u = (x[:256] - rng.uniform(45, 220)) / 65
        v = (y - rng.uniform(235, 980)) / 119
        arc = np.hypot(u + .22 * v, v)
        wear[:, i * 256:(i + 1) * 256] = np.exp(-arc**2) * (18 + 9 * np.sin(77 * arc))

    ink = Image.new("L", size)
    draw = ImageDraw.Draw(ink)
    for i, note in enumerate("CDEFGABC"):
        draw.text((128 + 256 * i, h - 117), note, font_size=76, anchor="mm", fill=235)
    stamp = np.asarray(ink, np.float32) / 255
    metal = (grain[..., None] + np.float32([224, 214, 190])) * (1 - .8 * stamp[..., None])
    color = _save(folder / "brass.png", metal)
    roughness = 55 + brush * 8 + mottling * 7 + grit * 4 + stamp * 85 + wear
    rough = _save(folder / "brush.png", roughness)
    normal = _normal(folder / "polish.png", .038 * brush + .009 * grit - .28 * stamp - 1.6 * lip)
    return color, rough, normal


def _paint(stage, name, base, rough, metal=0., normal=None):
    root = f"/World/Finishes/{name}"
    material = UsdShade.Material.Define(stage, root)
    shader = UsdShade.Shader.Define(stage, root + "/Finish")
    shader.CreateIdAttr("UsdPreviewSurface")
    types = Sdf.ValueTypeNames
    shader.CreateInput("metallic", types.Float).Set(float(metal))
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    if isinstance(base, tuple):
        shader.CreateInput("diffuseColor", types.Color3f).Set(Gf.Vec3f(*base))
        shader.CreateInput("roughness", types.Float).Set(rough)
        return material
    uv = UsdShade.Shader.Define(stage, root + "/UV")
    uv.CreateIdAttr("UsdPrimvarReader_float2")
    uv.CreateInput("varname", types.Token).Set("st")
    uv.CreateOutput("result", types.Float2)
    for slot, file, kind in (("diffuseColor", base, types.Color3f), ("roughness", rough, types.Float),
                             ("normal", normal, types.Normal3f)):
        tex = UsdShade.Shader.Define(stage, root + "/" + slot)
        tex.CreateIdAttr("UsdUVTexture")
        tex.CreateInput("file", types.Asset).Set(Sdf.AssetPath(file.as_posix()))
        tex.CreateInput("st", types.Float2).ConnectToSource(uv.ConnectableAPI(), "result")
        tex.CreateInput("sourceColorSpace", types.Token).Set("sRGB" if slot == "diffuseColor" else "raw")
        for axis in ("wrapS", "wrapT"):
            tex.CreateInput(axis, types.Token).Set("repeat")
        if slot == "normal":
            tex.CreateInput("scale", types.Float4).Set(Gf.Vec4f(2, 2, 2, 1))
            tex.CreateInput("bias", types.Float4).Set(Gf.Vec4f(-1, -1, -1, 0))
        channel = "r" if slot == "roughness" else "rgb"
        tex.CreateOutput(channel, types.Float if channel == "r" else types.Float3)
        shader.CreateInput(slot, kind).ConnectToSource(tex.ConnectableAPI(), channel)
    return material


def palette(stage, folder):
    folder.mkdir()
    paints = {
        "shell": ((.66, .675, .64), .32), "graphite": ((.035, .045, .055), .31, .32),
        "alloy": ((.24, .265, .28), .24, .85), "teal": ((.025, .19, .21), .29, .52),
        "felt": ((.24, .023, .021), .86), "rubber": ((.017, .022, .028), .67),
        "wall": ((.18, .29, .27), .76),
        "paper": ((.69, .62, .49), .61), "ink": ((.053, .065, .077), .69),
        "ochre": ((.63, .30, .045), .42), "linen": ((.56, .48, .34), .58),
        "wine": ((.28, .039, .02), .42), "green": ((.018, .096, .085), .44),
    }
    materials = {name: _paint(stage, name, *p) for name, p in paints.items()}
    maps = {
        "table": _timber(folder, "oak", [150, 117, 89], (4096, 2048), True),
        "maple": _timber(folder, "maple", [196, 142, 86], (1536, 768)),
        "head": _timber(folder, "lacquer", [161, 46, 32], (1024, 512)),
        "walnut": _timber(folder, "walnut", [120, 69, 41], (1024, 512)),
        "bars": _steel(folder),
    }
    for name, (base, rough, normal) in maps.items():
        materials[name] = _paint(stage, name, base, rough, .96 if name == "bars" else 0, normal)
    return materials


def _finish(name):
    if name.startswith("key_"):
        return "bars"
    if name.startswith("grommet_"):
        return "alloy"
    if name.startswith("felt_"):
        return "felt"
    if name in ("wall", "table"):
        return name
    if name.startswith("rest_") or name == "feet":
        return "rubber"
    if name.endswith("_end"):
        return "walnut"
    if name == "mallet_head":
        return "head"
    if name.startswith("r_"):
        if name.startswith(("r_panda_link0", "r_panda_link7")) or name.endswith("_abd_skin"):
            return "graphite"
        if name == "r_coupler":
            return "teal"
        if name.endswith("_tip_sensor_frame_skin"):
            return "rubber"
        return "shell"
    return "maple"


def apply_finishes(stage, original, objects, materials):
    """Only author bindings, local UVs and shading normals over the measured meshes."""
    for item in objects:
        name = item["name"]
        path = f"/World/{item['prim_name']}/Geometry"
        mesh = UsdGeom.Mesh.Get(original, path)
        surface = UsdGeom.Mesh.Define(stage, path)
        finish = _finish(name)
        UsdShade.MaterialBindingAPI.Apply(surface.GetPrim()).Bind(materials[finish])
        points = np.asarray(mesh.GetPointsAttr().Get())
        faces = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
        normals = solids.crease_normals(points, faces, angle=42)
        surface.CreateNormalsAttr(vec3(normals.reshape(-1, 3)))
        surface.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
        if finish not in ("bars", "table", "maple", "head", "walnut"):
            continue
        corners = points[faces].reshape(-1, 3)
        uv = solids.box_uv(corners, normals.reshape(-1, 3))
        if finish == "bars":
            sides = np.abs(normals.reshape(-1, 3)[:, 2]) < .5
            uv = uv / np.ptp(points, axis=0)[:2] * .96 + .5
            uv[sides] = uv[sides] * [.12, .68] + [.44, .16]
            uv[:, 0] = (int(name[-1]) + uv[:, 0]) / 8
        elif finish == "head":
            uv = corners[:, [1, 2]] / [.073, .055] + .5
        elif finish == "table":
            uv = uv / [1.10, .55] + .50
        else:
            if name == "shaft" or name.endswith("_support"):
                uv = corners[:, [2, 0]]
            elif finish == "walnut":
                uv = corners[:, [1, 2]]
            uv = uv / [.36, .18] + item["index"] * .213
        st = UsdGeom.PrimvarsAPI(surface).CreatePrimvar(
            "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying)
        st.Set(Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(uv, np.float32)))
