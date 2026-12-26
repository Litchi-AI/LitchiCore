"""USD helpers for time-sampled OVRTX stages, shared by several demos: materials, meshes, points and poses."""

from pathlib import Path

import numpy as np


def _linear(c):
    c = np.asarray(c, float)
    return np.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92)


def _material(stage, name, color=None, roughness=0.5, textures=None, metallic=0.0, clearcoat=0.0, st_scale=None):
    from pxr import Gf, Sdf, UsdShade

    path = f"/World/Looks/{name}"
    material = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, f"{path}/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metallic)
    if clearcoat:
        shader.CreateInput("clearcoat", Sdf.ValueTypeNames.Float).Set(clearcoat)
        shader.CreateInput("clearcoatRoughness", Sdf.ValueTypeNames.Float).Set(0.3)
    textures = dict(textures or {})
    if color is not None and "albedo" not in textures:
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*map(float, _linear(color))))
    if "roughness" not in textures:
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
    if textures:
        reader = UsdShade.Shader.Define(stage, f"{path}/st")
        reader.CreateIdAttr("UsdPrimvarReader_float2")
        reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
        st = reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)
        if st_scale is not None:
            xf = UsdShade.Shader.Define(stage, f"{path}/st_transform")
            xf.CreateIdAttr("UsdTransform2d")
            xf.CreateInput("in", Sdf.ValueTypeNames.Float2).ConnectToSource(st)
            xf.CreateInput("scale", Sdf.ValueTypeNames.Float2).Set(Gf.Vec2f(*st_scale[:2]))
            xf.CreateInput("rotation", Sdf.ValueTypeNames.Float).Set(float(st_scale[2]))
            st = xf.CreateOutput("result", Sdf.ValueTypeNames.Float2)
        for channel, (file, scale, bias) in textures.items():
            tex = UsdShade.Shader.Define(stage, f"{path}/{channel}")
            tex.CreateIdAttr("UsdUVTexture")
            tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(Path(file).resolve())))
            tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB" if channel == "albedo" else "raw")
            tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(st)
            tex.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
            tex.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
            if scale is not None:
                tex.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(*scale))
                tex.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(*bias))
            if channel == "albedo":
                shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
                    tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3))
            elif channel == "roughness":
                shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).ConnectToSource(
                    tex.CreateOutput("r", Sdf.ValueTypeNames.Float))
            elif channel == "normal":
                shader.CreateInput("normal", Sdf.ValueTypeNames.Normal3f).ConnectToSource(
                    tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3))
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return material


def _mesh(stage, path, triangles, material, points=None, st=None, normals=None):
    from pxr import Sdf, UsdGeom, UsdShade, Vt

    mesh = UsdGeom.Mesh.Define(stage, path)
    tri = np.ascontiguousarray(triangles, np.int32)
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(tri), 3, np.int32)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(tri.ravel()))
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreateDoubleSidedAttr(True)
    if points is not None:
        _points(mesh, points, normals)
    if st is not None:
        pv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
        pv.Set(Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(st, np.float32)))
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    return mesh


def _points(mesh, points, normals=None, time=None):
    from pxr import Usd, UsdGeom, Vt

    t = Usd.TimeCode.Default() if time is None else time
    p = np.ascontiguousarray(points, np.float32)
    mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(p), t)
    mesh.CreateExtentAttr().Set(Vt.Vec3fArray.FromNumpy(np.stack([p.min(0), p.max(0)])), t)
    if normals is not None:
        mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
        mesh.CreateNormalsAttr().Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(normals, np.float32)), t)


def _vertex_normals(P, tri):
    fn = np.cross(P[tri[:, 1]] - P[tri[:, 0]], P[tri[:, 2]] - P[tri[:, 0]])
    n = np.zeros_like(P)
    for k in range(3):
        np.add.at(n, tri[:, k], fn)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def _xform_samples(stage, path, matrices, frames):
    from pxr import Gf, UsdGeom

    xf = UsdGeom.Xform.Define(stage, path)
    op = xf.AddTransformOp()
    for f, M in zip(frames, matrices):
        op.Set(Gf.Matrix4d(np.asarray(M, float).T.tolist()), f)  # USD row vectors
    return xf
