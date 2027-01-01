"""Offline daylight and material layer for the supported tomato cluster."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt

from litchisim.render.ovrtx import film, solids

_ROOT = "/World/envs/env_0/"
_TYPES = Sdf.ValueTypeNames
_OAK = (Path(__file__).resolve().parents[3] / "data/runtime/sets/home_rooms/textures/oak_veneer_01"
        / "oak_veneer_01_diff_2k.jpg")
_BENCH_TILE = 0.72


def _surface(stage, name, color, roughness, metal=0.0, coat=0.0, normal=None, glow=None):
    path = "/World/Finishes/" + name
    mat = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path + "/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    shader.CreateInput("metallic", _TYPES.Float).Set(metal)
    shader.CreateInput("clearcoat", _TYPES.Float).Set(coat)
    shader.CreateInput("clearcoatRoughness", _TYPES.Float).Set(0.18)
    reader = UsdShade.Shader.Define(stage, path + "/UV")
    reader.CreateIdAttr("UsdPrimvarReader_float2")
    reader.CreateInput("varname", _TYPES.Token).Set("st")
    reader.CreateOutput("result", _TYPES.Float2)
    for channel, kind, value in (("diffuseColor", _TYPES.Color3f, color),
                                  ("roughness", _TYPES.Float, roughness),
                                  ("emissiveColor", _TYPES.Color3f, glow),
                                  ("normal", _TYPES.Normal3f, normal)):
        if value is None:
            continue
        slot = shader.CreateInput(channel, kind)
        if not isinstance(value, Path):
            slot.Set(value)
            continue
        tex = UsdShade.Shader.Define(stage, path + "/" + channel)
        tex.CreateIdAttr("UsdUVTexture")
        tex.CreateInput("file", _TYPES.Asset).Set(Sdf.AssetPath(value.as_posix()))
        tex.CreateInput("sourceColorSpace", _TYPES.Token).Set("sRGB" if channel.endswith("Color") else "raw")
        tex.CreateInput("st", _TYPES.Float2).ConnectToSource(reader.ConnectableAPI(), "result")
        for axis in "ST":
            tex.CreateInput("wrap" + axis, _TYPES.Token).Set("repeat")
        if channel == "normal":
            tex.CreateInput("scale", _TYPES.Float4).Set(Gf.Vec4f(2, 2, 2, 1))
            tex.CreateInput("bias", _TYPES.Float4).Set(Gf.Vec4f(-1, -1, -1, 0))
        out = "r" if channel == "roughness" else "rgb"
        tex.CreateOutput(out, _TYPES.Float if out == "r" else _TYPES.Float3)
        slot.ConnectToSource(tex.ConnectableAPI(), out)
    return mat


def _wood(rng, size):
    """Oiled oak slats with staggered butt joints, cut from the repository's veneer scan."""
    from scipy.ndimage import map_coordinates

    row, col = np.mgrid[:size, :size].astype(np.float32) / size

    def field(width, length):
        patch = rng.standard_normal((length, width), dtype=np.float32)
        return map_coordinates(patch, (length * row, width * col), order=1, mode="grid-wrap")

    # Twelve glued 60 mm staves per tile. The scan spans about a metre, and each
    # stave starts elsewhere in it. The grain runs along the rows of the map.
    slat = col * 12
    board = np.minimum(slat.astype(int), 11)
    start = rng.random((12, 2))
    along = (row - start[board, 0]) % 1.0
    scan = np.asarray(Image.open(_OAK).convert("RGB"), np.float32)
    drift = 0.0011 * field(23, 7)
    at = ((along * _BENCH_TILE + start[board, 1]) * len(scan),
          ((slat - board) * _BENCH_TILE / 12 + drift + start[::-1][board, 1]) * len(scan))
    color = np.stack([map_coordinates(scan[..., k], at, order=1, mode="grid-wrap") for k in range(3)], -1)
    grain = color.mean(-1) - scan.mean()
    joint = np.maximum(np.exp(-np.square((slat - np.round(slat)) / 0.0075)),
                       np.exp(-np.square(np.minimum(along, 1 - along) / 0.0008)))
    pores = np.maximum(field(2100, 260) - 1.05, 0)
    ring = np.hypot(row - 0.42, col - 0.64) + 0.0007 * field(140, 140)
    ring = np.exp(-((ring - 0.055) / 0.0019)**2) * np.clip(field(15, 15) + 0.4, 0, 1)
    scuffs = np.maximum(field(1700, 14) - 1.9, 0)
    tone = grain * 0.25 + np.take([-9, 5, -2, 11, -5, 3, 13, -12, 1, 8, -7, 4], board) + 4 * field(9, 5)
    tone += 13 * scuffs - 15 * pores - 17 * ring + rng.normal(0, 1.5, row.shape)
    color = color * [0.70, 0.645, 0.585] + tone[..., None] * [1.0, 0.86, 0.72]
    color *= 1 - 0.50 * joint[..., None]
    height = grain * 0.16 - pores * 8 - joint * 30
    rough = 104 - grain * 0.5 + 24 * pores + 30 * ring + 26 * scuffs + 13 * field(31, 19) + 40 * joint
    return color, height, rough


def _is_fruit(name):
    return name in ("tomato", "support_tomato") or name.startswith("cluster_tomato_")


def _fruit_texels(source, objects, size):
    """Object-space position and owner of every atlas texel, so that a finish can cross the UV seams."""
    place = np.zeros((size, size, 3), np.float32)
    owner = np.full((size, size), -1, np.int8)
    for index, item in enumerate(objects):
        mesh = UsdGeom.Mesh.Get(source, _ROOT + item["prim_name"] + "/Geometry")
        faces = np.array(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
        points = np.array(mesh.GetPointsAttr().Get())[faces]
        st = np.array(UsdGeom.PrimvarsAPI(mesh).GetPrimvar("st").Get(), float)
        corners = np.stack((st[:, 0], 1 - st[:, 1]), -1)[faces] * size - 0.5
        for tri, xyz in zip(corners, points):
            basis = np.column_stack((tri[1] - tri[0], tri[2] - tri[0]))
            area = abs(np.linalg.det(basis))
            if area < 1e-4:
                continue
            low = np.maximum(np.floor(tri.min(0)).astype(int) - 3, 0)
            high = np.minimum(np.ceil(tri.max(0)).astype(int) + 4, size)
            x, y = np.meshgrid(np.arange(low[0], high[0]), np.arange(low[1], high[1]))
            b, c = np.linalg.solve(basis, np.stack((x.ravel(), y.ravel())) - tri[0][:, None])
            weights = np.stack((1 - b - c, b, c), -1)
            outside = -weights.min(-1)
            # Pad each island by about three texels without taking a neighbour's.
            pad = 3 * np.linalg.norm(basis, axis=0).max() / area
            keep = (outside <= 1e-6) | ((outside < pad) & (owner[y, x].ravel() < 0))
            place[y.ravel()[keep], x.ravel()[keep]] = weights[keep] @ xyz
            owner[y.ravel()[keep], x.ravel()[keep]] = index
    return place, owner


def _fruit_skin(rng, source, manifest, scan, size):
    """Ripeness, cuticle and relief evaluated on the fruit itself and stored in its original atlas."""
    from scipy.ndimage import map_coordinates

    objects = [o for o in manifest["objects"] if _is_fruit(o["name"])]
    stems = {o["name"]: o for o in manifest["objects"] if o["name"].startswith("flexible_")}
    place, owner = _fruit_texels(source, objects, size)
    mask = owner >= 0
    own, xyz = owner[mask], place[mask]
    del place
    phase = rng.uniform(0, 64, (len(objects), 3))

    def solid(cell):
        lattice = rng.standard_normal((64, 64, 64), dtype=np.float32)
        q = xyz / cell + phase[own]
        whole = np.floor(q)
        q = whole + solids.smoothstep(q - whole)
        return map_coordinates(lattice, q.T, order=1, mode="grid-wrap")

    def points(item):
        path = _ROOT + item["prim_name"]
        mesh = UsdGeom.Mesh.Get(source, path + "/Geometry")
        world = UsdGeom.XformCache(0).GetLocalToWorldTransform(mesh.GetPrim())
        return np.array(mesh.GetPointsAttr().Get(0)) + np.array(world.ExtractTranslation())

    blossom, sunny = [], solids.unit(rng.normal(size=(len(objects), 3)) + [0, 0, 0.6])
    for item in objects:
        name = {"tomato": "flexible_target_stem", "support_tomato": "flexible_stem_tomato_07"}.get(
            item["name"], "flexible_stem_" + item["name"].removeprefix("cluster_"))
        centre = points(item).mean(0)
        stem = points(stems[name]) - centre
        near = np.argsort(np.linalg.norm(stem, axis=1))[:len(stem) // 12]
        blossom.append(-solids.unit(stem[near].mean(0)))
    radial = solids.unit(xyz)
    polar = np.einsum("ij,ij->i", radial, np.asarray(blossom)[own])
    side = np.einsum("ij,ij->i", radial, sunny[own])

    # The selected fruit is fully red. Its neighbours run from breaker orange to deep crimson.
    ripe = rng.permutation(np.linspace(0.20, 1.02, len(objects)))
    ripe[[o["name"] for o in objects].index("tomato")] = 0.66
    cloud = solid(0.0085)
    stage = np.clip(ripe[own] + 0.12 * side + 0.14 * polar + 0.05 * cloud + 0.018 * solid(0.0019), 0, 1)
    ramp = [(232, 158, 52), (229, 98, 30), (208, 34, 20), (170, 14, 17), (116, 8, 17)]
    color = np.stack([np.interp(stage, np.linspace(0.15, 1.05, len(ramp)), c) for c in np.transpose(ramp)], -1)
    print_ = np.asarray(scan.resize((size, size)), np.float32)[mask]
    color *= 0.78 + 0.22 * np.minimum(print_ / 200, 1.15)[:, None]
    fleck = np.clip(solid(0.0009) - 1.45, 0, 1) * np.clip(0.6 + 0.5 * solid(0.007), 0, 1)
    color += fleck[:, None] * [58, 74, 34]
    shoulder = solids.smoothstep((-polar - 0.80) / 0.19)
    color += shoulder[:, None] * 0.42 * ([190, 128, 42] - color)
    scar = np.exp(-np.square(np.arccos(np.clip(polar, -1, 1)) * 0.0165 / (0.00062 * (1 + 0.2 * solid(0.0004)))))
    color += scar[:, None] * 0.75 * ([134, 92, 52] - color)
    smear = np.clip(solid(0.0052) - 0.35, 0, 1)
    rough = 47 + 7 * cloud + 7 * solid(0.0006) + 26 * smear + 60 * fleck + 90 * scar
    height = 9 * solid(0.00044) + 15 * solid(0.0021) - 26 * fleck - 70 * scar

    def image(values, fill):
        out = np.full((size, size) + values.shape[1:], fill, np.float32)
        out[mask] = values
        return out

    return image(color, (180, 26, 18)), image(rough, 50), image(height, 0)


def _finishes(stage, folder, source, manifest, assets):
    rng = np.random.default_rng(875)

    def save(name, values):
        path = Path("maps") / (name + ".png")
        Image.fromarray(np.clip(values, 0, 255).astype(np.uint8)).save(folder / path, compress_level=2)
        return path

    def noise(x, y=None):
        field = rng.standard_normal((y or x, x), dtype=np.float32)
        return np.asarray(Image.fromarray(field).resize((size, size), Image.Resampling.BICUBIC))

    def bump(name, height):
        dy, dx = np.gradient(height)
        return save(name, np.stack((127.5 - dx, 127.5 + dy, np.full_like(dx, 255)), -1))

    # One selected fruit covers 3.6% of the split atlas, about 75 microns per
    # texel at 4K. Its st coordinates and islands stay as recorded.
    color, gloss, height = _fruit_skin(rng, source, manifest, Image.open(assets["tomato"]).getchannel("R"), 4096)
    peel = save("peel_color", color)
    fruit = film.omni_surface(
        stage, "/World/Finishes/Fruit", diffuse_reflection_weight=1.0, diffuse_reflection_color_image=peel,
        specular_reflection_weight=0.7, specular_reflection_ior=1.42,
        specular_reflection_roughness_image=save("cuticle", gloss),
        geometry_normal_image=bump("pores_normal", height), geometry_normal_strength=1.0,
        coat_weight=0.45, coat_roughness=0.07, coat_ior=1.4,
        enable_diffuse_transmission=True, subsurface_weight=0.22,
        subsurface_transmission_color_image=peel,
        subsurface_scattering_color=(1.0, 0.30, 0.12), subsurface_scale=0.0016)
    del color, gloss, height

    size = 2048
    stem_atlas = np.asarray(Image.open(assets["branch"]).convert("RGB"), np.float32)
    stem = save("calyx", stem_atlas * (1.31, 1.52, 0.74) + noise(779)[..., None] * 7)
    ribs = bump("fibres", 0.34 * stem_atlas[..., 1] + noise(854) * 5)

    # Grain and wear are projected in the rigid link's local frame.
    size = 1024
    stipple = noise(size)
    wipe = noise(17, 5) + noise(70, 12) * 0.35
    enamel = save("eggshell", 87 + 7 * wipe + 15 * stipple)
    shell = bump("plating", 2.8 * stipple + 2 * noise(440))
    x, y = np.mgrid[-1:1:1024j, -1:1:1024j].astype(np.float32)
    ridges = np.sin(211 * np.hypot(x * 1.16, y + 0.13 * x))
    rubber = save("rubber", 137 + 8 * wipe + 14 * ridges + 12 * stipple)
    pad = bump("pad", 11 * ridges + 6 * stipple)

    # Pale midrib, side veins and a fine net, paler than the lamina in both
    # reflected and transmitted light.
    mid = np.exp(-(x / (0.034 * (1.25 - 0.5 * y)))**2)
    side = y * 2.9 - 0.81 * abs(x) - 0.3 * x**2 + 0.05 * noise(6)
    veins = np.exp(-((side - np.round(side)) / 0.062)**2) * (1 - 0.8 * abs(x))
    net = np.exp(-np.square(noise(34) / 0.16)) * 0.5
    lamina = 1 + 0.10 * noise(9) + 0.05 * noise(113) - 0.10 * noise(30)
    ridge = np.clip(mid + 0.85 * veins + 0.28 * net, 0, 1)[..., None]
    face = save("blades_color", lamina[..., None] * [84, 131, 47] * (1 - ridge) + ridge * [186, 206, 126])
    through = save("blades_glow_color", lamina[..., None] * [158, 204, 48] * (1 - ridge) + ridge * [226, 240, 138])
    plant = film.omni_surface(
        stage, "/World/Finishes/Seedling", diffuse_reflection_weight=1.0, diffuse_reflection_color_image=face,
        specular_reflection_weight=0.55, specular_reflection_roughness=0.43,
        geometry_normal_image=bump("ribs_normal", 50 * mid + 26 * veins + 9 * net + 4 * noise(103)),
        thin_walled=True, enable_diffuse_transmission=True, subsurface_weight=0.52,
        subsurface_transmission_color_image=through, subsurface_scattering_color_image=through)

    # Twin-wall polycarbonate: flutes, condensation runs and the garden beyond, one metre per tile.
    from scipy.ndimage import gaussian_filter

    def soft(sigma):
        field = gaussian_filter(rng.standard_normal((size, size), dtype=np.float32), sigma, mode="wrap")
        return field / field.std()

    flute = 0.5 + 0.5 * np.cos(2 * np.pi * 90 * (y + 1) / 2)
    garden = np.clip(0.50 + 0.36 * soft((58, 40)) + 0.18 * soft(17) - 0.36 * np.cos(np.pi * (x + 1.5)), 0, 1)[..., None]
    runs = np.clip(soft((90, 1.6)) - 0.8, 0, 1)[..., None]
    view = (1 - garden) * [204, 222, 224] + garden * [62, 104, 62] + runs * 20
    view *= (0.90 + 0.10 * flute)[..., None]
    pane = _surface(stage, "Frosted", (0.20, 0.24, 0.23), 0.34, coat=0.18, glow=save("glazing", view))
    UsdShade.Shader.Get(stage, pane.GetPath().AppendChild("emissiveColor")).CreateInput(
        "scale", _TYPES.Float4).Set(Gf.Vec4f(0.41, 0.41, 0.41, 1))

    color_board, height, rough = _wood(rng, 4096)
    board = save("oak", color_board)
    polish = save("oil", rough)
    return {
        "fruit": fruit,
        "green": _surface(stage, "Calyx", stem, 0.47, normal=ribs),
        "bench": _surface(stage, "Oak", board, polish, normal=bump("brushing", height)),
        "ceramic": _surface(stage, "Ceramic", (0.47, 0.475, 0.465), enamel, coat=0.08, normal=shell),
        "pad": _surface(stage, "Grip", (0.067, 0.134, 0.151), rubber, normal=pad),
        "rubber": _surface(stage, "Graphite", (0.028, 0.038, 0.042), 0.48),
        "metal": _surface(stage, "Alloy", (0.47, 0.52, 0.54), 0.28, 0.88),
        "glass": _surface(stage, "Glass", (0.012, 0.028, 0.04), 0.105, 0.42, 0.7),
        "paint": _surface(stage, "Enamel", (0.064, 0.149, 0.131), 0.37, 0.25),
        "plant": plant,
        "pane": pane,
        "earth": _surface(stage, "Compost", (0.052, 0.031, 0.012), 0.88),
        "shoot": _surface(stage, "Shoots", (0.15, 0.285, 0.032), 0.59),
        "tag": _surface(stage, "Labels", (0.75, 0.72, 0.59), 0.6),
        "pot": _surface(stage, "Clay", (0.36, 0.125, 0.062), 0.74),
    }


def _apply(stage, source, item, materials):
    name = item["name"]
    path = _ROOT + item["prim_name"] + "/Geometry"
    prim = stage.OverridePrim(path)
    if name == "environment/worktop":
        kind = "bench"
    elif name.startswith("indoor/"):
        part = name.split("/")[1]
        if part.startswith(("saddle_post", "bolt_", "cabinet_handle", "side_cabinet_handle")):
            kind = "metal"
        elif part.startswith(("saddle", "fixture")):
            kind = "paint" if "pad" in name else "rubber"
        elif "cabinet" in part or part.startswith("side_counter"):
            kind = "paint"
        else:
            return
    elif name == "branch" or name.startswith("flexible_"):
        kind = "green"
    elif _is_fruit(name):
        kind = "fruit"
    elif "_wuji2/" in name:
        index = int(name.rsplit("_", 1)[1])
        if index in (12, 22, 32, 42, 52):
            kind = "pad"
        elif index in (4, 14, 24, 34, 44):
            kind = "rubber"
        else:
            kind = "ceramic"
    elif name.startswith("sensors/"):
        if "/lens" in name:
            kind = "glass"
        elif name.endswith(("front_panel", "housing")):
            kind = "rubber"
        else:
            kind = "metal"
    elif name.startswith("robot/"):
        color = source.GetPrimAtPath(path).GetAttribute("primvars:displayColor").Get()
        if color is None:
            return
        # The thin FR3 markings share the paint of the surrounding shell.
        if name.endswith(("/link5/material_00", "/link6/material_05")):
            kind = "ceramic"
        elif name.endswith("/link0/material_06"):
            kind = "rubber"
        else:
            tone = np.mean(color)
            kind = "ceramic" if tone > 0.81 else "metal" if tone > 0.48 else "rubber"
    else:
        return
    if kind in ("ceramic", "pad", "bench"):
        mesh = UsdGeom.Mesh.Get(source, path)
        v = np.array(mesh.GetPointsAttr().Get())
        f = np.array(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
        a, b, c = v[f].transpose(1, 0, 2)
        n = np.cross(b - a, c - a)
        n = np.repeat(n, 3, axis=0)
        uv = solids.box_uv(v[f].reshape(-1, 3), n)
        if kind == "bench":  # the front and back edges continue the grain of the top
            edge = np.abs(n).argmax(1) == 0
            uv[edge] = uv[edge, ::-1]
        tile = {"ceramic": 0.17, "pad": 0.043, "bench": _BENCH_TILE}[kind]
        st = UsdGeom.PrimvarsAPI(prim).CreatePrimvar("st", _TYPES.TexCoord2fArray, "faceVarying")
        st.Set(Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(uv / tile, np.float32)))
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(materials[kind])


def _leaf(origin, angle, span, rise, detail=1):
    """A cupped tomato leaflet with pointed teeth and a raised midrib."""
    t, w = np.mgrid[0:1:(30 * detail + 1) * 1j, -1:1:(6 * detail + 1) * 1j]
    blade = np.sin(np.pi * np.maximum(t, 1e-3) ** 0.78) ** 0.85 + 0.012
    tooth = (5.4 * t + 0.35 * np.sign(w) * t) % 1.0
    u, v = span * t, 0.33 * span * w * blade * (1 - 0.34 * tooth * np.abs(w))
    u = u + 0.05 * span * tooth * w**2
    z = rise * t + span * (0.24 * np.sin(t * 3.5) + blade * (0.09 * w**2 + 0.08 * w * np.cos(5 * t + angle)))
    z += 0.018 * span * np.cos(18 * t - 5 * np.abs(w)) * np.abs(w)
    c, s = np.cos(angle), np.sin(angle)
    p = origin + np.stack((c * u - s * v, s * u + c * v, z), axis=-1)
    n = solids.unit(np.cross(*np.gradient(p, axis=(0, 1))))
    uv = np.stack((0.02 + 0.96 * t, 0.5 + 0.48 * w), axis=-1)
    return solids.Part(p.reshape(-1, 3), solids.grid_faces(*t.shape)[:, ::-1],
                       n.reshape(-1, 3), uv.reshape(-1, 2))


def _pinnate(root, angle, length, lift):
    """Rachis and leaflets of one compound leaf: two uneven side pairs and a larger tip."""
    ahead = np.array([np.cos(angle), np.sin(angle), 0.0])
    t = np.linspace(0, 1, 7)[:, None]
    path = root + length * t * ahead + [0, 0, 1] * (lift * (t - 0.62 * t**2))
    rachis = solids.tube(path, np.linspace(0.0013, 0.0006, 7), 6)
    blades = [_leaf(path[-1], angle, 0.74 * length, -0.28 * lift)]
    for at, size in ((3, 0.40), (5, 0.52)):
        for sign in (-1, 1):
            blades.append(_leaf(path[at], angle + sign * (1.12 - 0.05 * at), (size + 0.05 * sign) * length, -0.10 * lift))
    return rachis, blades


def _nursery(stage, materials):
    """A free-standing propagation rack, plus two trays on the back of the bench."""
    parts = {name: [] for name in materials}
    rng = np.random.default_rng(124)

    def box(kind, size, xyz, radius=0.002):
        parts[kind].append(solids.rounded_box(size, xyz, radius))

    # The back of the bench is at -0.60 m, the side counter starts at -1.125 m.
    # Posts bear on the original tiled floor and meet both long shelf rails.
    for y in (-1.18, -0.42, 0.42, 1.18):
        for x in (-1.05, -0.72):
            box("metal", (0.03, 0.03, 2.04), (x, y, 0.30))
            for z in (0.044, 0.53, 1.016):
                parts["rubber"].append(solids.tube([(x + 0.015, y, z - 0.015),
                                                    (x + 0.018, y, z - 0.015)], 0.0045, 6))
    for y in (-1.20, -0.60, 0.0, 0.60, 1.20):
        box("paint", (0.022, 0.032, 2.00), (-1.076, y, 0.28))
    for y in (-0.90, -0.30, 0.30, 0.90):
        box("pane", (0.008, 0.568, 1.70), (-1.080, y, 0.43))
    for z in (-0.44, 0.38, 1.27):
        box("metal", (0.026, 2.39, 0.04), (-1.10, 0, z))

    # Water supply clipped to the front uprights on the non-working side.
    for level in (0.296, 0.784):
        parts["rubber"].append(solids.tube([(-0.697, -1.19, level), (-0.697, 1.19, level)], 0.008))
        for y in (-1.18, -0.42, 0.42, 1.18):
            for side in (-1, 1):
                box("metal", (0.016, 0.012, 0.002), (-0.697, y, level + side * 0.009))
            box("metal", (0.002, 0.012, 0.020), (-0.688, y, level))

    def seedling(x, y, bottom, scale, pot):
        shape = [(0, 0), (0.036, 0), (0.037, 0.005), (0.048, 0.078),
                 (0.052, 0.078), (0.052, 0.088), (0.046, 0.088), (0.044, 0.063)]
        parts[pot].append(solids.lathe(np.array(shape) * scale, sections=32).moved((x, y, bottom)))
        soil = bottom + 0.078 * scale
        parts["earth"].append(solids.tube([(x, y, soil - 0.01), (x, y, soil)], 0.045 * scale, 28))
        root = np.array([x, y, soil])
        h = scale * rng.uniform(0.086, 0.183)
        lean = rng.uniform(-0.021, 0.021, 2)
        tip = root + np.r_[lean, h]
        parts["shoot"].append(solids.tube([root, tip], [0.0023, 0.0011], 7))
        phase = rng.uniform(0, 6)
        for j in range(5):
            angle = phase + j * 2.40
            joint = root + (tip - root) * (0.28 + j * 0.18)
            length = scale * (0.066 - 0.006 * j) * rng.uniform(0.86, 1.12)
            rachis, blades = _pinnate(joint, angle, length, length * rng.uniform(0.35, 0.95))
            parts["shoot"].append(rachis)
            parts["plant"].extend(blades)

    for z in (0.044, 0.53, 1.016):
        box("paint", (0.30, 2.40, 0.028), (-0.885, 0, z - 0.014))
        for x in (-1.024, -0.746):
            box("metal", (0.022, 2.4, 0.010), (x, 0, z + 0.005))
        for j, y in enumerate(np.linspace(-1.08, 1.08, 13)):
            seedling(-0.88, y, z, rng.uniform(0.83, 1.18), "rubber" if j % 5 < 3 else "pot")
    for sign in (-1, 1):
        y = sign * 0.498
        box("paint", (0.227, 0.437, 0.012), (-0.421, y, 0.006))
        for d in (-1, 1):
            box("paint", (0.005, 0.437, 0.031), (-0.421 + d * 0.111, y, 0.0275))
            box("paint", (0.217, 0.005, 0.031), (-0.421, y + d * 0.216, 0.0275))
        for j in range(3):
            yy = y + (j - 1) * 0.136 + rng.uniform(-0.007, 0.007)
            seedling(-0.41, yy, 0.012, rng.uniform(0.91, 1.08), "pot" if sign > 0 else "rubber")
            if j != 1:
                box("tag", (0.0014, 0.022, 0.073), (-0.382, yy + 0.008, 0.115))

    # A pruned leaf lies between the pedestal and the fixture, where no recorded
    # part passes. Its far leaflets curl up, so daylight comes through their veins.
    stalk = np.array([[0.196, -0.135, 0.0030], [0.203, -0.098, 0.0048], [0.213, -0.058, 0.0052], [0.221, -0.020, 0.0034]])
    parts["shoot"].append(solids.tube(stalk, [0.0023, 0.0019, 0.0015, 0.0011], 14))
    for at, angle, span, rise in ((3, 1.62, 0.052, 0.020), (2, 0.42, 0.034, -0.002), (2, 2.55, 0.040, 0.030),
                                  (1, 0.30, 0.028, -0.002), (1, 2.75, 0.036, 0.029)):
        blade = _leaf(stalk[at], angle, span, rise, detail=3)
        parts["plant"].append(blade.moved((0, 0, max(0.0012 - blade.v[:, 2].min(), 0))))
    for name, group in parts.items():
        if group:
            film.write_mesh(stage, "/World/Nursery/" + name, *solids.merge(group), material=materials[name])


def build_environment(source_path, output, cfg):
    """Build once beside the view outputs. Leave all captured layers read-only."""
    manifest = json.loads(source_path.with_name("manifest.json").read_text())
    source = Usd.Stage.Open(str(source_path))
    folder = output / "greenhouse"
    (folder / "maps").mkdir(parents=True, exist_ok=True)
    path = folder / "bench.usdc"
    stage = film.new_stage(path, fps=source.GetTimeCodesPerSecond(), frames=int(source.GetEndTimeCode()) + 1)
    assets = {o["name"]: source_path.parent / o["texture"] for o in manifest["objects"] if o["texture"]}
    materials = _finishes(stage, folder, source, manifest, assets)
    for item in manifest["objects"]:
        _apply(stage, source, item, materials)
    _nursery(stage, materials)
    focus = (0.397, 0.0, 0.086)
    scale = float(cfg["render"]["ovrtx"]["light_scale"])
    film.area_light(stage, "/World/East", (0.36, 0.89), (0.47, -1.36, 1.21), focus,
                    2750 * scale, (1, 0.90, 0.77))
    film.area_light(stage, "/World/SunBreak", 0.162, (-0.43, -0.84, 1.59), focus,
                    5750 * scale, (1, 0.83, 0.63))
    film.area_light(stage, "/World/Skylight", (1.7, 1.24), (1.62, 0.68, 1.69), focus,
                    170 * scale, (0.78, 0.89, 1))
    film.area_light(stage, "/World/Roof", (1.1, 0.51), (-0.52, 0.36, 1.39), focus,
                    410 * scale, (1, 0.98, 0.89))
    film.area_light(stage, "/World/Transom", (0.87, 0.135), (0.24, 0.96, 0.97), focus,
                    2890 * scale, (0.92, 0.98, 1))
    film.area_light(stage, "/World/Bounce", (0.6, 0.6), (1.15, 1.05, 0.34), focus,
                    300 * scale, (0.87, 0.93, 1))
    # Daylight enters through the glazing behind the rack and passes the leaves.
    film.area_light(stage, "/World/Glazing", (2.3, 0.86), (-1.06, 0, 0.62), (0.4, 0, 0.42),
                    165 * scale, (0.93, 0.98, 1))
    # A low work light behind the pedestal shines through the curled leaflets
    # and separates the shaded side of the bunch from the bench.
    film.area_light(stage, "/World/Work", (0.28, 0.17), (-0.30, -0.37, 0.25), (0.22, -0.05, 0.05),
                    1600 * scale, (1, 0.92, 0.78))
    # The wide shot eases 19 cm closer while both hands arrive, then holds.
    ease = solids.smoothstep(np.clip(np.arange(int(source.GetEndTimeCode()) + 1) / 124, 0, 1))[:, None]
    film.film_camera(stage, _ROOT + "camera_overview", (1.50, -0.362, 0.462) + ease * (-0.175, 0.050, -0.057),
                     (0.39, 0, 0.135), focus, 50, 4.6)
    film.film_camera(stage, _ROOT + "camera_closeup", (0.633, 0.074, 0.391),
                     (0.3765, 0.080, 0.111), (0.386, 0.089, 0.102), 54.5, 14)
    stage.GetRootLayer().Save()
    return path
