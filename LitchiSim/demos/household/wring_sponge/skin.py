"""Round the boundary of the actual deformed lattice in material coordinates."""

import numpy as np
from PIL import Image
from pxr import Sdf, UsdGeom, UsdShade, Vt
from scipy.ndimage import gaussian_filter, map_coordinates

from litchisim.render.ovrtx.workshop import verts

from .foam import REST_CAPACITY
from .scene import SPACING, N, R


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def faces(rows, cols):
    i = np.arange((rows - 1) * cols)
    i = i[(i + 1) % cols != 0]
    return np.vstack((np.c_[i, i + 1, i + 1 + cols], np.c_[i, i + cols + 1, i + cols]))


def normals(x, f):
    a, b, c = x[f].transpose(1, 0, 2)
    nf = np.cross(b - a, c - a)
    return unit(
        np.stack(
            [np.bincount(f.ravel(), np.repeat(v, 3), minlength=len(x)) for v in nf.T],
            axis=1,
        )
    )


def dynamic(sc, frames, f, color, finish="", parent="/World", smooth=True):
    mesh = sc.geo(None, f, color, finish, parent)
    if smooth:
        mesh.SetNormalsInterpolation("vertex")
    for i, x in enumerate(frames):
        mesh.GetPointsAttr().Set(verts(x), i)
        if smooth:
            mesh.GetNormalsAttr().Set(verts(normals(x, f)), i)
    return mesh


def pores(size=1024):
    """Two scales of bubbly open cells plus fine granularity, in a 100 mm tile."""
    from scipy.spatial import cKDTree

    rng = np.random.default_rng(3784)
    p = np.indices((size, size)).transpose(1, 2, 0) / size
    p += gaussian_filter(rng.normal(size=p.shape), [4, 4, 0], mode="wrap") * 0.022

    def cells(n):
        pos = rng.random((n, 2))
        d, k = cKDTree(pos, boxsize=1.0).query(p % 1, k=2)
        a = np.sqrt(n)
        width = rng.uniform(0.27, 0.66, n)
        core = np.clip(1.0 - (a * d[:, :, 0] / width[k[:, :, 0]]) ** 2, 0.0, 1.0)
        return np.minimum(1.0, (d[:, :, 1] - d[:, :, 0]) * a * 4.0) * core**0.53

    large = cells(635)
    small = cells(7800)
    noise = rng.normal(0, 1, large.shape)
    depth = 0.76 * large + 0.43 * small + 0.065 * noise
    v = np.maximum(0.074, 1.0 - 0.59 * depth)
    rgb = v[:, :, None] ** np.array([1.0, 1.28, 1.37]) * [0.993, 0.779, 0.361] + 0.028
    rgb += noise[:, :, None] * 0.043
    a, b = np.gradient(gaussian_filter(depth, 1.1, mode="wrap"))
    normal = unit(np.stack((4.7 * b, -4.7 * a, np.ones_like(a)), axis=-1))
    return rgb, 0.5 + 0.5 * normal, large


def dye(sc, mesh, mat, uv, rgb, normal, grade):
    tex = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
        "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex
    )
    tex.Set(Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(uv, "f")))
    surface = UsdShade.Shader.Get(sc.s, mat.GetPath().AppendChild("surface"))
    st = UsdShade.Shader.Define(sc.s, mat.GetPath().AppendChild("UV"))
    st.CreateIdAttr("UsdPrimvarReader_float2")
    st.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    from pathlib import Path

    for name, v in (("diffuseColor", rgb), ("normal", normal)):
        suffix = str(grade) if name == "diffuseColor" else ""
        out = Path(sc.s.GetRootLayer().realPath).with_name(
            "cells_" + name + suffix + ".png"
        )
        if not out.exists():
            Image.fromarray((255 * v.clip(0, 1)).astype("uint8")).save(
                out, compress_level=1
            )
        tex = UsdShade.Shader.Define(sc.s, mat.GetPath().AppendChild(name))
        tex.CreateIdAttr("UsdUVTexture")
        ty = Sdf.ValueTypeNames
        tex.CreateInput("file", ty.Asset).Set("./" + out.name)
        tex.CreateInput("sourceColorSpace", ty.Token).Set(
            "sRGB" if name == "diffuseColor" else "raw"
        )
        for axis in "ST":
            tex.CreateInput("wrap" + axis, ty.Token).Set("repeat")
        tex.CreateInput("st", ty.Float2).ConnectToSource(st.ConnectableAPI(), "result")
        if name == "normal":
            tex.CreateInput("scale", ty.Float4).Set((2, 2, 2, 1))
            tex.CreateInput("bias", ty.Float4).Set((-1, -1, -1, 0))
            surface.CreateInput(name, ty.Normal3f)
        surface.GetInput(name).ConnectToSource(tex.ConnectableAPI(), "rgb")


def sponge(sc, xyz, load, waterline):
    rgb, normal, rough = pores()
    half = (np.array(N) - 1) * SPACING * 0.5
    w = half + R
    ver = []
    uv = []
    tri = []
    for axis in range(3):
        i, j = (axis + 1) % 3, (axis + 2) % 3
        for sign in (-1, 1):
            u, v = np.meshgrid(
                *[np.linspace(-w[a], w[a], round(w[a] / 0.00064) + 1) for a in (i, j)]
            )
            p = np.empty((u.size, 3))
            p[:, i], p[:, j], p[:, axis] = u.ravel(), v.ravel(), w[axis] * sign
            f = faces(*u.shape) + len(ver)
            tri.extend(f[:, ::sign])
            ver.extend(p)
            uv.extend(np.c_[u.ravel() * sign, v.ravel()] * 10.0 + 0.45)
    p = np.array(ver)
    uv = np.array(uv)
    coord = p.clip(-half, half)
    delta = unit(p - coord)
    h = map_coordinates(
        rough, np.vstack([1.0 - uv[:, 1], uv[:, 0]]) * len(rough), order=1, mode="wrap"
    )
    fade = np.clip(
        np.min((w - np.abs(p))[:, [0, 1, 2]] + np.abs(delta) * 0.020, axis=1) / 0.004,
        0.0,
        1.0,
    )
    delta *= (R - 0.00168 * h * fade)[:, None]
    # Quadratic interpolation of material positions. Rotate the foam skin
    # around its nearest point on the lattice using local polar rotations.
    q = ((coord + half) / SPACING).T
    basis = np.eye(int(np.prod(N))).reshape(-1, *N)
    weights = np.array(
        [map_coordinates(b, q, mode="nearest", order=2) for b in basis]
    ).T

    def surface(x):
        grad = np.stack(
            np.gradient(x.reshape(*N, 3), *SPACING, axis=(0, 1, 2)), axis=-1
        ).reshape(-1, 3, 3)
        a, _, b = np.linalg.svd(grad)
        rotation = (weights @ (a @ b).reshape(-1, 9)).reshape(-1, 3, 3)
        centers = weights @ x
        return centers + np.einsum("ijk,ik->ij", rotation, delta)

    # Share normals and pore coordinates across a small palette of finishes.
    # Each triangle has one owner, chosen from the local retained water.
    tri = np.asarray(tri, dtype="i")
    grades = 11
    grain = np.random.default_rng(3891).uniform(-0.46, 0.46, len(tri))
    dry = 0.89 * rgb + [0.151, 0.194, 0.143]
    soaked = rgb * [0.964, 0.905, 0.71]
    layers = {}
    boundaries = []
    for i, (x, volume) in enumerate(zip(xyz, load, strict=True)):
        positions = surface(x)
        # Keep a narrow band of the deformed skin for the meniscus.
        boundaries.append(positions[np.abs(positions[:, 2] - waterline[i]) < 0.006])
        points = verts(positions)
        smooth = verts(normals(positions, tri))
        saturation = weights @ volume.ravel() * (volume.size / REST_CAPACITY)
        level = np.clip(saturation[tri].mean(1), 0, 1)
        grade = np.rint(grades * level + grain).astype(int)
        for j in np.unique(grade):
            faces_now = tri[grade == j]
            if j not in layers:
                w = float(j) / grades
                c = (0.99 - 0.14 * w, 0.693 - 0.24 * w, 0.084 - 0.05 * w)
                mesh = sc.geo(None, faces_now, c, "rubber", "/World")
                mesh.SetNormalsInterpolation("vertex")
                mesh.CreateVisibilityAttr().Set("invisible", -1)
                mat = sc.coat(c, "rubber")
                shader = UsdShade.Shader.Get(sc.s, mat.GetPath().AppendChild("surface"))
                shader.GetInput("roughness").Set(0.76 - 0.592 * w)
                dye(sc, mesh, mat, uv, dry + w * (soaked - dry), normal, j)
                layers[j] = mesh
            mesh = layers[j]
            mesh.GetVisibilityAttr().Set("inherited", i)
            mesh.GetVisibilityAttr().Set("invisible", i + 1)
            mesh.GetPointsAttr().Set(points, i)
            mesh.GetNormalsAttr().Set(smooth, i)
            mesh.GetFaceVertexIndicesAttr().Set(
                Vt.IntArray.FromNumpy(faces_now.ravel()), i
            )
            mesh.GetFaceVertexCountsAttr().Set(
                Vt.IntArray.FromNumpy(np.full(len(faces_now), 3, "i")), i
            )
    return boundaries
