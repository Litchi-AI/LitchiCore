"""Shade the cut mesh without moving any of its measured vertices."""

import numpy as np
from scipy.sparse import csr_matrix


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1.0e-16)


def _diffuse(faces, values, steps):
    """Average on connected material only. No blending across a cut."""
    a, b, c = faces.T
    u = np.concatenate((a, b, c))
    v = np.concatenate((b, c, a))
    n = len(values)
    edges = csr_matrix((np.ones(len(u), dtype=np.float32), (u, v)), shape=(n, n))
    edges = edges + edges.T
    edges.data.fill(1.0)
    row = np.asarray(edges.sum(axis=1)).ravel()
    edges.data *= 0.8 / np.maximum(1, np.repeat(row, np.diff(edges.indptr)))
    edges.setdiag(np.where(row > 0, 0.2, 1.0).astype("f"))
    for _ in range(steps):
        values = edges @ values
    return values


def surface_shading(vertices, faces, colors, flesh, steps=45):
    """Filter area vectors separately on the peel and cut surfaces.

    Filtering the gradient rather than the positions avoids the staircase
    highlights of the voxel grid, without shrinking the rendered fruit.
    """
    cut = np.all(np.isclose(colors, flesh, atol=1.0e-5), axis=1)
    inside = cut[faces].sum(axis=1) >= 2
    tri = vertices[faces]
    area = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    result = np.empty_like(tri)
    for select, passes in ((~inside, steps), (inside, 5)):
        if not select.any():
            continue
        idx = faces[select]
        weighted = np.zeros_like(vertices)
        for col in idx.T:
            np.add.at(weighted, col, area[select])
        smooth = _unit(_diffuse(idx, weighted, passes))[idx]
        raw = _unit(area[select])[:, None, :]
        result[select] = np.where(np.linalg.norm(smooth, axis=2, keepdims=True) > 0.5, smooth, raw)
    return result.reshape((-1, 3))


def platter(layer, source, flesh):
    """Rest four whole specimens from the uncut scan on the side dish."""
    from pxr import Sdf, Usd, UsdGeom, UsdShade, Vt
    from scipy.spatial.transform import Rotation

    base = Usd.Stage.Open(str(source))
    mesh = UsdGeom.Mesh.Get(base, "/World/wax_apple_dynamic/Geometry")
    xyz = np.asarray(mesh.GetPointsAttr().Get(0)).copy()
    xyz -= (xyz.min(0) + xyz.max(0)) * 0.5
    faces = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(0)).reshape((-1, 3))
    colors = np.asarray(UsdGeom.PrimvarsAPI(mesh).GetPrimvar("displayColor").Get(0))
    normals = surface_shading(xyz, faces, colors, flesh)
    layer = Usd.Stage.Open(str(layer))
    mat = UsdShade.Material.Define(layer, "/World/Tray/Peel")
    shader = UsdShade.Shader.Define(layer, "/World/Tray/Peel/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    reader = UsdShade.Shader.Define(layer, "/World/Tray/Peel/Color")
    reader.CreateIdAttr("UsdPrimvarReader_float3")
    reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("displayColor")
    reader.CreateOutput("result", Sdf.ValueTypeNames.Float3)
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
        reader.ConnectableAPI(), "result"
    )
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.29)
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")

    # The broad calyx is down in the recorded frame. Rest each fruit against
    # the revolved inner profile of the ceramic dish in the presentation set.
    for i, (x, y, rot, scale, tint) in enumerate(
        [
            (0.043, 0.022, (1, 97, 65), 1.0, (1.07, 0.95, 0.87)),
            (-0.023, 0.043, (6, -7, 156), 0.98, (0.95, 0.76, 0.86)),
            (-0.043, -0.025, (-3, 6, 240), 1.055, (1.16, 1.08, 0.9)),
            (0.025, -0.044, (3, 93, 22), 0.96, (1.0, 0.9, 1.0)),
        ]
    ):
        rotation = Rotation.from_euler("xyz", rot, degrees=True)
        v = rotation.apply(xyz) * scale + [x, y, 0.0]
        r = np.linalg.norm(v[:, :2], axis=1) / 0.108
        height = 0.043 * np.interp(
            r, [0, 0.45, 0.72, 0.88, 0.94, 1], [0.17, 0.17, 0.32, 0.61, 1.0, 1.0]
        )
        v[:, 2] += np.max(height - v[:, 2])
        v += [0.29, 0.422, 0.001]
        copy = UsdGeom.Mesh.Define(layer, "/World/Tray/Fruit" + str(i))
        copy.CreateSubdivisionSchemeAttr("none")
        copy.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(v.astype("f")))
        copy.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(faces), 3, "i")))
        copy.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(faces.ravel().copy()))
        copy.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
        copy.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(rotation.apply(normals).astype("f")))
        copy.CreateDisplayColorPrimvar(UsdGeom.Tokens.vertex).Set(
            Vt.Vec3fArray.FromNumpy(np.clip(colors * tint, 0.0, 1.0).astype("f"))
        )
        UsdShade.MaterialBindingAPI.Apply(copy.GetPrim()).Bind(mat)
    layer.GetRootLayer().Save()
