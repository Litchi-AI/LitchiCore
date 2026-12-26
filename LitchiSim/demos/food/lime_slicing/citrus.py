"""Procedural citrus textures and section geometry for USD photography.

The skin's vesicles and mesocarp are optical detail only. The surface coordinates
are computed once in material space and stay attached to the simulated points.
"""

from pathlib import Path

import numpy as np
from PIL import Image
from pxr import Gf, Sdf, UsdGeom, UsdShade, Vt
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree


def _maps(folder, seed):
    rng = np.random.default_rng(seed)
    size = 1024
    t = np.linspace(-1.04, 1.04, size, dtype="f")
    x, y = np.meshgrid(t, -t)

    def noise(sigma):
        field = gaussian_filter(
            rng.standard_normal(x.shape, dtype="f"), sigma, mode="wrap"
        )
        return field / field.std()

    def save(name, albedo, height):
        dy, dx = np.gradient(height)
        n = np.stack([-dx, dy, np.ones_like(dx)], -1)
        n /= np.linalg.norm(n, axis=-1, keepdims=True)
        for filename, values in [(name, albedo), (name + "_n", 127.5 * (1 + n))]:
            Image.fromarray(np.clip(values, 0, 255).astype("uint8")).save(
                folder / f"{filename}.png"
            )

    def mix(a, b, w):
        c = np.asarray(a, dtype="f") + np.zeros((*x.shape, 3), dtype="f")
        return c + (np.asarray(b, dtype="f") - c) * np.clip(w[..., None], 0.0, 1.0)

    # Flavedo. Random oil glands are darker in the centre, with lighter rims.
    cloud = 0.8 * noise(44) + 0.26 * noise(10) + 0.15 * noise(2.6)
    dist = (
        cKDTree(rng.random((9500, 2)), boxsize=1.0)
        .query(np.c_[np.arange(size**2) % size, np.arange(size**2) // size] / size)[0]
        .reshape(x.shape)
        * size
    )
    pit = np.exp(-0.22 * dist**2)
    lip = np.exp(-1.3 * (dist - 2.45) ** 2)
    rind = mix([33, 91, 18], [148, 179, 34], 0.41 + 0.19 * cloud + 0.04 * noise(1.3))
    rind += (-28 * pit + 8 * lip + noise(0.62) * 3)[..., None]
    save("zest", rind, noise(1.6) * 0.13 + noise(0.64) * 0.04 - 0.69 * pit + 0.16 * lip)

    # Nine slightly asymmetric segments. Juice sacs point outwards. In polar
    # space a stretched Voronoi partition gives radial sacs with finite walls.
    grain = noise(0.82)
    drift = noise(8)
    chroma = noise(22)
    a = np.arctan2(y + 0.008 * chroma, x + 0.002 * drift)
    r = np.hypot(x, y) + 0.0022 * drift + 0.0008 * grain
    spokes = (
        9
        * (
            a
            + 0.045 * np.sin(3 * a + 0.9)
            + 0.015 * np.cos(5 * a - 2 * r)
            + 0.018 * r * r
        )
        / (2 * np.pi)
    )
    partition = np.minimum(spokes % 1.0, 1.0 - spokes % 1.0) * np.maximum(0.17, r)
    membrane = np.clip((0.016 - partition) * 85, 0.0, 1.0)
    r0 = r + 0.004 * drift + 0.005 * chroma
    samples = np.c_[rng.random(7200), rng.random(7200)]
    dist, idx = cKDTree(samples, boxsize=1.0).query(
        np.c_[np.mod((a.ravel() + np.pi) / (2 * np.pi), 1), np.mod(r0.ravel() / 9, 1)],
        k=2,
    )
    dark = rng.standard_normal(len(samples))[idx[:, 0]].reshape(x.shape)
    cell = np.clip((dist[:, 1] - dist[:, 0]).reshape(x.shape) * 390, 0, 1)
    flesh = mix(
        [174, 195, 85],
        [242, 239, 167],
        0.40 + 0.13 * dark + 0.15 * chroma + 0.22 * (1 - cell) + 0.06 * grain,
    )
    segment = np.clip((r - 0.77 - 0.007 * chroma) * 60, 0.0, 1.0) + np.clip(
        (0.115 - r + 0.006 * chroma) * 64, 0.0, 1.0
    )
    white = np.maximum(segment, membrane)
    pith = mix([217, 223, 156], [255, 252, 225], 0.65 + 0.13 * grain + 0.12 * drift)
    flesh = mix(flesh, pith, white)
    peel = np.clip((r - 0.93) * 140, 0, 1)
    flesh = mix(
        flesh,
        mix([69, 124, 13], [167, 189, 36], 0.27 + 0.12 * chroma + 0.18 * grain),
        peel,
    )
    relief = (
        (cell * 0.52 + grain * 0.09) * np.clip(1 - white, 0, 1)
        + 0.20 * white
        + grain * 0.04
    )
    for s, rad in [
        (1.13, 0.47),
        (-0.53, 0.4),
        (2.55, 0.28),
        (-2.36, 0.50),
        (0.57, 0.66),
    ]:
        u = (x * np.cos(s) + y * np.sin(s) - rad) / 0.049
        v = (-x * np.sin(s) + y * np.cos(s)) / 0.023
        d = u * u + (v * (1 - 0.21 * u)) ** 2
        flesh = mix(flesh, [138, 141, 58], np.clip((1.42 - d) * 4, 0, 1))
        flesh = mix(flesh, [249, 241, 191], np.clip((0.99 - d) * 4, 0, 1))
        relief += 0.75 * np.maximum(0.0, 1 - d)
    save("pulp", flesh, relief)


def material(stage, folder, name, roughness, normal=True):
    path = "/World/LimeMaterials/" + name
    mat = UsdShade.Material.Define(stage, path)
    sh = UsdShade.Shader.Define(stage, path + "/surface")
    sh.CreateIdAttr("UsdPreviewSurface")
    ty = Sdf.ValueTypeNames
    sh.CreateInput("roughness", ty.Float).Set(roughness)
    sh.CreateInput("ior", ty.Float).Set(1.425)
    if name in ("pulp", "zest"):
        sh.CreateInput("clearcoat", ty.Float).Set(0.23)
        sh.CreateInput("clearcoatRoughness", ty.Float).Set(0.14)
    uv = UsdShade.Shader.Define(stage, path + "/texcoord")
    uv.CreateIdAttr("UsdPrimvarReader_float2")
    uv.CreateInput("varname", ty.Token).Set("st")
    uv.CreateOutput("result", ty.Float2)
    for param, kind, suffix in [
        ("diffuseColor", ty.Color3f, ""),
        ("normal", ty.Normal3f, "_n"),
    ]:
        if suffix and not normal:
            continue
        tex = UsdShade.Shader.Define(stage, path + "/" + param)
        tex.CreateIdAttr("UsdUVTexture")
        tex.CreateInput("file", ty.Asset).Set(
            Sdf.AssetPath("./" + folder.name + "/" + name + suffix + ".png")
        )
        tex.CreateInput("sourceColorSpace", ty.Token).Set("raw" if suffix else "sRGB")
        tex.CreateInput("st", ty.Float2).ConnectToSource(uv.ConnectableAPI(), "result")
        tex.CreateInput("wrapS", ty.Token).Set("repeat")
        tex.CreateInput("wrapT", ty.Token).Set("repeat")
        if suffix:
            tex.CreateInput("scale", ty.Float4).Set(Gf.Vec4f(2.0, 2.0, 2.0, 1.0))
            tex.CreateInput("bias", ty.Float4).Set(Gf.Vec4f(-1.0, -1.0, -1.0, 0.0))
        tex.CreateOutput("rgb", ty.Float3)
        sh.CreateInput(param, kind).ConnectToSource(tex.ConnectableAPI(), "rgb")
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    return mat


def points(values):
    return Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(values, "f"))


def normals(v, f):
    a, b, c = v[f].transpose(1, 0, 2)
    n = np.cross(b - a, c - a)
    out = np.zeros_like(v)
    for j in range(3):
        np.add.at(out, f[:, j], n)
    return out / np.maximum(1.0e-12, np.linalg.norm(out, axis=1, keepdims=True))


def bind(mesh, mat, uv):
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
    tag = "faceVarying" if uv.ndim == 3 else "vertex"
    prim = UsdGeom.PrimvarsAPI(mesh.GetPrim()).CreatePrimvar(
        "st", Sdf.ValueTypeNames.TexCoord2fArray, tag
    )
    prim.Set(Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(uv.reshape(-1, 2), "f")))


def surface(stage, path, v, f, mat, uv):
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreateDoubleSidedAttr(True)
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(f), 3, "i")))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.asarray(f, "i").ravel()))
    mesh.CreatePointsAttr(points(v))
    mesh.SetNormalsInterpolation("vertex")
    mesh.CreateNormalsAttr(points(normals(v, f)))
    bind(mesh, mat, uv)
    return mesh


def coordinates(rest, faces, section):
    """rest columns normalized along the fruit's major axis and two radial axes.

    For a sliced face, radial coordinates are normalized by the local cut radius.
    Separate meshes for the peel and cross section allow a sharp sliced rim.
    """
    x, y, z = np.array(rest).T
    if section:
        return np.column_stack((y, z)) / 2.08 + 0.5
    theta = np.arctan2(z, y) / (2 * np.pi) + 0.5
    uv = np.stack([theta, 0.5 + 0.49 * x], -1)[faces]
    cross = np.ptp(uv[:, :, 0], axis=1) > 0.5
    uv[:, :, 0] += cross[:, None] & (uv[:, :, 0] < 0.5)
    return uv


def ellipsoid(radii, a=-0.999, b=0.999, *, rings=20, steps=64):
    r = np.broadcast_to(radii, (3,))
    angle = np.arange(steps) * (np.pi * 2 / steps)
    x = np.sin(np.linspace(np.arcsin(a), np.arcsin(b), rings + 1))[:, None]
    q = np.sqrt(1.0 - x * x)
    y = q * np.cos(angle)[None, :]
    z = q * np.sin(angle)[None, :]
    rest = np.stack([x + np.zeros_like(y), y, z], axis=-1).reshape(-1, 3)
    ids = np.arange(rings * steps)
    nxt = ids // steps * steps + (ids + 1) % steps
    faces = np.vstack(
        [np.c_[ids, nxt, nxt + steps], np.c_[ids, nxt + steps, ids + steps]]
    )
    yield rest * r, faces, False, rest
    for node, side in [(0, -1), (-steps, 1)]:
        boundary = rest[np.arange(steps) + node]
        cap = np.vstack([boundary, [boundary[0, 0], 0.0, 0.0]])
        wing = np.arange(steps)
        f = np.c_[np.full(steps, steps), wing, (wing + 1) % steps]
        if side < 0:
            f = f[:, ::-1]
        local = cap.copy()
        local[:, 1:] /= np.sqrt(1.0 - cap[0, 0] ** 2)
        yield cap * r, f, (abs(cap[0, 0]) < 0.995), local


class Citrus:
    def __init__(self, stage, file, seed=934):
        self.s = stage
        self.folder = Path(file).with_suffix("").with_name(Path(file).stem + "_maps")
        self.folder.mkdir(exist_ok=True)
        _maps(self.folder, seed)
        self.rind = material(stage, self.folder, "zest", 0.36)
        self.pulp = material(stage, self.folder, "pulp", 0.29)

    def mesh(self, path, v, f, rest, section=False):
        uv = coordinates(rest, f, section)
        return surface(self.s, path, v, f, self.pulp if section else self.rind, uv)

    def fruit(
        self,
        path,
        pos,
        radii,
        a=-0.999,
        b=0.999,
        rotation=None,
        steps=64,
        rings=20,
    ):
        if rotation is None:
            rotation = np.eye(3)
        for i, (v, f, section, rest) in enumerate(
            ellipsoid(radii, a, b, steps=steps, rings=rings)
        ):
            self.mesh(path + f"/surface{i}", v @ rotation.T + pos, f, rest, section)
