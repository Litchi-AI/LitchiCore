"""Object-space finishes; captured animated albedo and geometry remain intact."""

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt

from litchisim.render.ovrtx import film


def _finish(stage, name, roughness, metal=0.0, color=None):
    surface = stage.OverridePrim(f"/World/{name}/Looks/Material/Surface")
    surface.CreateAttribute("inputs:roughness", Sdf.ValueTypeNames.Float).Set(roughness)
    surface.CreateAttribute("inputs:metallic", Sdf.ValueTypeNames.Float).Set(metal)
    if color is not None:
        surface.CreateAttribute("inputs:diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))


def texture(stage, material, channel, path):
    """USD preview texture, fixed to the mesh's local st."""
    node = str(material.GetPath())
    reader = UsdShade.Shader.Define(stage, node + "/UV")
    reader.CreateIdAttr("UsdPrimvarReader_float2")
    reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    tex = UsdShade.Shader.Define(stage, node + "/" + channel + "Map")
    tex.CreateIdAttr("UsdUVTexture")
    tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath("./" + path.name))
    tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB" if channel == "diffuseColor" else "raw")
    for axis in "ST":
        tex.CreateInput("wrap" + axis, Sdf.ValueTypeNames.Token).Set("clamp")
    tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), "result")
    shader = UsdShade.Shader.Define(stage, node + "/Surface")
    if channel == "normal":
        tex.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(2, 2, 2, 1))
        tex.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(-1, -1, -1, 0))
        shader.CreateInput(channel, Sdf.ValueTypeNames.Normal3f).ConnectToSource(tex.ConnectableAPI(), "rgb")
    elif channel == "roughness":
        shader.CreateInput(channel, Sdf.ValueTypeNames.Float).ConnectToSource(tex.ConnectableAPI(), "r")
    else:
        shader.CreateInput(channel, Sdf.ValueTypeNames.Color3f).ConnectToSource(tex.ConnectableAPI(), "rgb")


def _noise(rng, w, h, size):
    cloud = Image.fromarray(rng.standard_normal((h, w)).astype("f"))
    return np.asarray(cloud.resize(size, Image.Resampling.BICUBIC))


def _save(directory, name, values):
    path = directory / (name + ".png")
    Image.fromarray(np.clip(values, 0, 255).astype("uint8")).save(path, compress_level=2)
    return path


def _normal(height):
    y, x = np.gradient(height)
    n = np.stack([-x, y, np.ones_like(x)], axis=-1)
    return 127.5 + n * (127.5 / np.linalg.norm(n, axis=-1, keepdims=True))


def wood(stage, oak, directory):
    """Quarter-sawn oak veneer, one metre to a tile."""
    rng = np.random.default_rng(7)
    size = (1024, 1024)
    fibres = _noise(rng, 740, 46, size)
    grain = 12 * _noise(rng, 55, 6, size) + 7 * fibres + 3 * _noise(rng, 984, 152, size)
    rgb = np.array([157, 107, 69]) + grain[..., None] * [1, 0.86, 0.7]
    texture(stage, oak, "diffuseColor", _save(directory, "veneer", rgb))
    texture(stage, oak, "roughness", _save(directory, "pores", 116 + fibres * 13))


def _enamel(stage, directory):
    """Soft, old polish variations on the enamel, independent of the live ink."""
    rng = np.random.default_rng(48)
    size = (3400, 1800)
    polish = _noise(rng, 22, 14, size)
    streaks = _noise(rng, 30, 630, size)
    speckle = _noise(rng, 3300, 1750, size)
    surface = UsdShade.Material.Define(stage, "/World/board_field/Looks/Material")
    rough = _save(directory, "polish", 46 + polish * 5.1 + streaks * 2.8 + speckle * 1.9)
    texture(stage, surface, "roughness", rough)
    skin = _normal(0.011 * speckle + 0.07 * _noise(rng, 230, 120, size))
    texture(stage, surface, "normal", _save(directory, "enamel", skin))


def _eraser(stage, directory, name, mesh):
    # Local long side along u. Map each molded face independently of its pose.
    v = np.asarray(mesh.GetPointsAttr().Get())
    n = np.abs(np.asarray(mesh.GetNormalsAttr().Get()))
    felt = name == "eraser_felt"
    x, y, z = v.T
    u = np.where(n[:, 1] > 0.5, x, y) / 0.15 + 0.5
    t = z / 0.015 if felt else np.where(n[:, 2] > 0.5, x / 0.055 + 0.5, (z - 0.015) / 0.025)
    prim = stage.OverridePrim(f"/World/{name}/Geometry")
    st = UsdGeom.PrimvarsAPI(prim).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, "vertex")
    st.Set(Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(np.column_stack((u, t)), dtype="f")))

    rng = np.random.default_rng(95)
    mat = UsdShade.Material.Define(stage, f"/World/{name}/Looks/Material")
    if felt:
        size = (1024, 104)
        nap = _noise(rng, 360, 44, size)
        lint = Image.new("L", size, 0)
        lines = ImageDraw.Draw(lint)
        for _ in range(3200):
            a, b = rng.integers(size)
            lines.line((a, b, a + rng.integers(-6, 7), b + rng.integers(1, 8)), fill=int(rng.integers(14, 72)))
        fluff = np.asarray(lint.filter(ImageFilter.GaussianBlur(0.55)))
        level = 37 + 13 * nap + fluff + 4 * _noise(rng, 19, 80, size)
        rgb = level[..., None] * [0.87, 0.94, 1.0]
        height = 0.34 * nap + 0.016 * fluff
    else:
        size = (1024, 184)
        grain = _noise(rng, 1024, 184, size)
        marks = _noise(rng, 9, 13, size)
        # A thumb-polished patch, with the print in roughness only.
        v, u = np.mgrid[:size[1], :size[0]]
        r = np.hypot((u - 287) * 0.76, v - 76 + 5 * marks)
        print_wear = np.exp(-(r / 51) ** 2) * (18 + 10 * np.sin(1.54 * r))
        height = grain * 0.045
        rgb = np.array([231, 231, 227]) + (marks * 0.85 + grain * 2)[..., None]
        texture(stage, mat, "roughness", _save(directory, "grip", 88 + 6 * marks + 9 * grain - print_wear))
    texture(stage, mat, "diffuseColor", _save(directory, name, rgb))
    texture(stage, mat, "normal", _save(directory, name + "_normal", _normal(height)))


def _shell(stage, name, mesh):
    """Retain the Panda's original shell and insert boundaries."""
    color = np.array(UsdGeom.PrimvarsAPI(mesh).GetPrimvar("displayColor").Get())
    trim = color.mean(axis=1) < 0.35
    color[trim] *= [0.26, 0.28, 0.34]
    if name == "panda_link5":
        # The raised lettering on the dark insert uses isolated triangle corners.
        x, y, z = np.asarray(mesh.GetPointsAttr().Get()).T
        corners = np.bincount(mesh.GetFaceVertexIndicesAttr().Get(), minlength=len(x))
        inset = (np.abs(x) < 0.021) & (y > 0.085) & (z > -0.16) & (z < -0.087)
        color[inset & (corners == 1)] = [0.035, 0.039, 0.05]
    if name.endswith("finger"):
        color[~trim] = [0.093, 0.102, 0.111]
    elif name == "panda_link7":
        color[~trim] = [0.23, 0.24, 0.26]
    geom = stage.OverridePrim(f"/World/{name}/Geometry")
    geom.CreateAttribute("primvars:displayColor", Sdf.ValueTypeNames.Color3fArray).Set(film.vec3(color))
    _finish(stage, name, 0.29, 0.45 if name.endswith("finger") or name == "panda_link7" else 0.0)


def _aluminium(stage, directory, root, objects):
    """Lengthwise brushing across each face of the existing extrusions."""
    rng = np.random.default_rng(17)
    size = (2048, 48)
    scratch = _noise(rng, 19, 48, size)
    satin = _noise(rng, 8, 9, size)
    polish = 99 + scratch * 9 + satin * 6
    polish[[0, 1, -2, -1]] *= 0.63
    roughness = _save(directory, "satin", polish)
    height = scratch * 0.038
    height[[0, 1, -2, -1]] -= np.array([0.75, 0.14, 0.14, 0.75])[:, None]
    grooves = _save(directory, "brushing", _normal(height))
    for obj in objects:
        name = obj["prim_name"]
        if name not in ("frame", "tray", "cork_frame"):
            continue
        source = Usd.Stage.Open(str(root / obj["asset"]))
        mesh = UsdGeom.Mesh.Get(source, "/Asset/Geometry")
        faces = np.asarray(mesh.GetPointsAttr().Get()).reshape(-1, 4, 3)
        # The board builder gives each planar quad its own four vertices.
        coords = []
        for quad in faces:
            axes = np.argsort(np.ptp(quad, axis=0))[-2:][::-1]
            uv = quad[:, axes]
            coords.extend((uv - uv.min(axis=0)) / np.ptp(uv, axis=0))
        geom = stage.OverridePrim(f"/World/{name}/Geometry")
        st = UsdGeom.PrimvarsAPI(geom).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, "vertex")
        st.Set(Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(coords, dtype="f")))
        mat = UsdShade.Material.Define(stage, f"/World/{name}/Looks/Material")
        texture(stage, mat, "roughness", roughness)
        texture(stage, mat, "normal", grooves)


def materials(stage, directory, root, objects):
    _enamel(stage, directory)
    _aluminium(stage, directory, root, objects)
    _finish(stage, "board_outer", 0.18)
    for name in ("frame", "tray", "cork_frame", "post1"):
        _finish(stage, name, 0.35, 0.52, (0.58, 0.59, 0.61))
    for item in objects:
        name = item["prim_name"]
        if name.startswith(("marker_", "magnet")):
            _finish(stage, name, 0.27)
        if name.startswith("panda") or name in ("eraser_felt", "eraser_backing"):
            asset = Usd.Stage.Open(str(root / item["asset"]))
            mesh = UsdGeom.Mesh.Get(asset, "/Asset/Geometry")
            if name.startswith("panda"):
                _shell(stage, name, mesh)
            else:
                _finish(stage, name, 0.87 if name == "eraser_felt" else 0.32)
                _eraser(stage, directory, name, mesh)
