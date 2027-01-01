"""Render-only joinery shop, optics and surface bindings on the captured USD."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from pxr import Sdf, Usd, UsdGeom, UsdLux, UsdShade, Vt

from litchisim.render.ovrtx.film import area_light, film_camera, new_stage

from .finishes import bench, end_grain, forging, patina, pine
from .joinery import dress
from .visuals import _resolve


def _finish(stage, name, color, roughness, metal=0., normal=None):
    """Use linear constants, sRGB pigment and raw scalar and tangent-space data."""
    path = "/World/Joinery/Looks/" + name
    mat = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path + "/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    types = Sdf.ValueTypeNames
    shader.CreateInput("metallic", types.Float).Set(metal)
    for channel, kind, value in (("diffuseColor", types.Color3f, color),
                                 ("roughness", types.Float, roughness),
                                 ("normal", types.Normal3f, normal)):
        if value is None:
            continue
        param = shader.CreateInput(channel, kind)
        if not isinstance(value, Path):
            param.Set(value)
            continue
        uv = UsdShade.Shader.Define(stage, path + "/UV")
        uv.CreateIdAttr("UsdPrimvarReader_float2")
        uv.CreateInput("varname", types.Token).Set("st")
        tex = UsdShade.Shader.Define(stage, path + "/" + channel)
        tex.CreateIdAttr("UsdUVTexture")
        tex.CreateInput("st", types.Float2).ConnectToSource(uv.ConnectableAPI(), "result")
        tex.CreateInput("file", types.Asset).Set(str(value))
        tex.CreateInput("sourceColorSpace", types.Token).Set("sRGB" if channel == "diffuseColor" else "raw")
        for wrap in ("wrapS", "wrapT"):
            tex.CreateInput(wrap, types.Token).Set("repeat")
        if channel == "normal":
            tex.CreateInput("scale", types.Float4).Set((2., 2., 2., 1.))
            tex.CreateInput("bias", types.Float4).Set((-1., -1., -1., 0.))
        param.ConnectToSource(tex.ConnectableAPI(), "r" if channel == "roughness" else "rgb")
    return mat


def _bind(primitive, mat):
    UsdShade.MaterialBindingAPI.Apply(primitive).Bind(mat)


def _subset(mesh, label, faces, mat):
    if not faces.any():
        return
    group = UsdGeom.Subset.CreateGeomSubset(
        mesh, label, UsdGeom.Tokens.face, Vt.IntArray.FromNumpy(np.flatnonzero(faces).astype(np.int32)),
        "materialBind")
    UsdGeom.Subset.SetFamilyType(mesh, "materialBind", UsdGeom.Tokens.nonOverlapping)
    _bind(group.GetPrim(), mat)


def _box_uv(triangles):
    """Planar UVs per face, aligned to the longest fibre on each cut."""
    a, b, c = triangles.transpose(1, 0, 2)
    axes = np.abs(np.cross(b - a, c - a)).argmax(axis=1)
    x, y, z = triangles.transpose(2, 0, 1)
    return np.stack((np.where((axes == 0)[:, None], y, x),
                     np.where((axes == 2)[:, None], y, z)), axis=-1)


def _map(mesh, uv):
    api = UsdGeom.PrimvarsAPI(mesh)
    st = api.CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying)
    st.Set(Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(uv.reshape(-1, 2), np.float32)))


def _surfaces(stage, timber, shop):
    root = stage.GetPrimAtPath("/World/envs/env_0")
    plywood = shop / "textures/plywood"
    varnish = shop / "textures/coated_pine/coated_pine_diff_2k.jpg"
    graphite = _finish(stage, "Socket", (.077, .089, .095), .41, .43)
    joints = _finish(stage, "Graphite", (.047, .053, .059), .36, .32)
    ink = _finish(stage, "GraphiteMark", (.022, .024, .026), .56, .34)
    steel = _finish(stage, "Forged", (.24, .255, .27), .33, .92)
    bright = _finish(stage, "Ground", (.48, .51, .58), .27, .91)
    wire = _finish(stage, "Drawn", (.13, .165, .21), .23, .87)
    haft = _finish(stage, "Hickory", plywood / "plywood_diff_2k.jpg", .4)
    folder = Path(stage.GetRootLayer().realPath).parent
    color, rough, normal = forging(folder)
    cheek = _finish(stage, "Tempered", color, rough, .92, normal)
    color, rough, normal = bench(folder, varnish)
    slab = _finish(stage, "Oak", color, rough, normal=normal)
    color, rough, normal = pine(folder, timber)
    stock = _finish(stage, "Stock", color, rough, normal=normal)
    color, rough, normal = end_grain(folder)
    end = _finish(stage, "End", color, rough, normal=normal)
    color, rough, normal = patina(folder)
    shell = _finish(stage, "CeramicWhite", (.50, .485, .46), rough)
    enamel = _finish(stage, "BlueOxide", color, rough, .32, normal)
    insert = _finish(stage, "Pads", (.035, .037, .039), rough, .44, normal)
    dress(stage, {
        "Maple": _finish(stage, "Birch", plywood / "plywood_diff_2k.jpg", .58),
        "Walnut": _finish(stage, "DarkOak", varnish, .52),
        "Ply": _finish(stage, "Fibreboard", (.083, .11, .105), .71),
        "Iron": steel, "Charcoal": joints, "Ink": ink, "Ruler": stock,
        "Ochre": _finish(stage, "Ochre", (.535, .214, .017), .33),
        "Plaster": _finish(stage, "Lime", (.28, .31, .30), .8),
        "Cream": _finish(stage, "Paper", (.56, .49, .33), .72),
        "Red": _finish(stage, "Oxide", (.228, .057, .028), .39, .22),
        "Brass": _finish(stage, "Brass", (.56, .335, .116), .33, .78),
        "Paint": _finish(stage, "Cabinet", (.05, .105, .115), .37, .21),
    }, _box_uv)
    for obj in root.GetChildren():
        geo = obj.GetChild("Geometry")
        if not geo:
            continue
        mesh = UsdGeom.Mesh(geo)
        name = obj.GetName()
        vertices = np.asarray(mesh.GetPointsAttr().Get())
        faces = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
        tri = vertices[faces]
        if name == "tools_hammer":
            uv = _box_uv(tri[..., [2, 0, 1]]) / .44 + (.08, .45)
            idx = np.asarray(geo.GetChild("MetalHead").GetAttribute("indices").Get())
            x, y, z = tri[idx].transpose(2, 0, 1)
            a, b, c = tri[idx].transpose(1, 0, 2)
            n = np.abs(np.cross(b-a, c-a))
            face = (x.mean(axis=1) < -.065) & (n.argmax(axis=1) == 0)
            u = np.where(face[:, None], .18+y, x+.078)
            v = np.where((n[:, 2] > n[:, 1])[:, None], y, z-.311)
            uv[idx] = np.stack((u/.2, v/.1+.5), axis=-1)
            _map(mesh, uv)
            _bind(geo, haft)
            _bind(geo.GetChild("MetalHead"), cheek)
        elif name == "tools_nail":
            _bind(geo, wire)
            z = tri[:, :, 2].mean(axis=1)
            _subset(mesh, "CapLip", (z > .052) & (z < .05499), ink)
            _subset(mesh, "Crown", z >= .05499, bright)
        elif name == "table_support":
            _map(mesh, _box_uv(tri) / (1.22, 1.08) + .5)
            _bind(geo, slab)
        elif name == "pine":
            ends = np.ptp(tri[..., 1], axis=1) < 1.e-7
            uv = _box_uv(tri[..., [1, 0, 2]]) / (.36, .24) + (.5, .5)
            uv[ends] = tri[ends][..., [0, 2]] / (.24, .058) + (.5, .5)
            _map(mesh, uv)
            _bind(geo, stock)
            _subset(mesh, "Crosscut", ends, end)
        elif name.startswith("panda_"):
            value = np.asarray(geo.GetAttribute("primvars:displayColor").Get())[faces, 0].mean(axis=1)
            if value.max() < .8:
                _bind(geo, graphite)
                # Shade the stock collar's radial facets together, preserving shoulders.
                import trimesh
                part = trimesh.Trimesh(vertices, faces, process=False)
                n = part.face_normals
                _, idx = np.unique(vertices, axis=0, return_inverse=True)
                groups = idx.ravel()[faces]
                smooth = np.zeros_like(vertices)
                np.add.at(smooth, groups, n[:, None, :])
                smooth /= np.maximum(np.linalg.norm(smooth, axis=1, keepdims=True), 1.e-8)
                corner = smooth[groups]
                normals = np.where((corner*n[:, None, :]).sum(2, keepdims=True) > .86, corner, n[:, None, :])
                mesh.CreateNormalsAttr().Set(Vt.Vec3fArray.FromNumpy(normals.reshape(-1, 3).astype(np.float32)))
                mesh.SetNormalsInterpolation("faceVarying")
            else:
                _map(mesh, _box_uv(tri) / .38 + (.38, .48))
                _bind(geo, shell)
                # Link five bakes lettering into the inset. Give both shells one unmarked finish.
                if not name.startswith("panda_link5_"):
                    trim = graphite if name.startswith("panda_link6_") else joints
                    _subset(mesh, "Trim", value < .8, trim)
        else:
            _map(mesh, _box_uv(tri / np.ptp(vertices, axis=0)) * .999 + .5)
            _bind(geo, enamel if name.endswith("_rest") else insert)


def _camera(stage, count, fps):
    # Each lens has a fixed focus plane. The rack and far wall fall out of focus.
    angles = [
        ((1.04, 1.02, .66), (.377, -.066, .218), (.49, -.16, .15), 43, 4.8),
        ((.921, .642, .493), (.531, 0, .188), (.57818, 0, .094), 52, 6.3),
        ((.99, .65, .151), (.517, 0, .173), (.57818, 0, .066), 48, 5.8),
    ]
    index = np.searchsorted([2.5, 6.25], np.arange(count) / fps, side="right")
    film_camera(stage, "/World/camera_film", *(np.asarray(column)[index] for column in zip(*angles)))


def _lights(stage, shop, scale):
    target = (.52, 0., .128)
    sky = UsdLux.DomeLight.Define(stage, "/World/ShopSky")
    sky.CreateTextureFileAttr(str(shop / "hdri/carpentry_shop_01_2k.hdr"))
    sky.CreateTextureFormatAttr("latlong")
    sky.CreateIntensityAttr(175. * scale)
    area_light(stage, "/World/Window", (.61, .97), (1.40, -.16, 1.10), target,
               6500 * scale, (.90, .955, 1.))
    area_light(stage, "/World/TaskLamp", (.82, .135), (.08, -.50, .91), target,
               4400 * scale, (1., .79, .59))
    area_light(stage, "/World/Skylight", (1.45, .75), (-.47, .93, 1.16), target,
               680 * scale, (.76, .875, 1.))


def workshop(source, output, cfg, config_path, fps):
    """Compose a stronger presentation layer. Leave both capture cameras and all poses intact."""
    original = Usd.Stage.Open(str(source))
    if original.GetTimeCodesPerSecond() != fps:
        raise ValueError("the replay FPS must match the captured episode")
    count = int(original.GetEndTimeCode()) + 1
    path = output / "workshop.usdc"
    lighting = output / "lights.usda"
    stage = new_stage(path, frames=count, fps=fps)
    stage.GetRootLayer().subLayerPaths = [str(source)]
    lights = new_stage(lighting, fps=fps)
    timber = _resolve(cfg["assets"]["timber_texture"], config_path)
    shop = _resolve("data/runtime/glue_two_boards", config_path)
    _lights(lights, shop, float(cfg["render"]["ovrtx"]["light_scale"]))
    _camera(stage, count, fps)
    _surfaces(stage, timber, shop)
    stage.GetRootLayer().Save()
    lights.GetRootLayer().Save()
    return path, lighting, count
