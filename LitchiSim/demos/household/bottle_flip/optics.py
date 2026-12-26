"""Render measured particles inside a thin clear shell using OVRTX MDL."""

import numpy as np
from pxr import UsdGeom, UsdShade, Vt
from scipy import ndimage
from skimage.measure import marching_cubes

from litchisim.render.ovrtx.solids import lathe, merge, rounded_box
from litchisim.render.ovrtx.usd import set_mdl_surface

from .water import R_MM, Z_MM


def glass(stage, name, water=False, thin=True):
    path = "/World/Looks/" + name
    mat = UsdShade.Material.Define(stage, path)
    color = (0.91, 0.972, 0.985) if water else (0.991, 0.997, 1.0)
    params = {
        "glass_color": color,
        "reflection_color": (1.0, 1.0, 1.0),
        "glass_ior": 1.333 if water else 1.51,
        "thin_walled": False if water else thin,
        "depth": 0.084 if water else 0.008,
        "frosting_roughness": 0.003 if water else 0.022,
        "enable_opacity": False,
        "cutout_opacity": 1.0,
    }
    set_mdl_surface(mat, path + "/Optics", "OmniGlass.mdl", "OmniGlass", params)
    return mat


def geometry(item, v, f, n, t):
    v = Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(v, "f"))
    item.GetPointsAttr().Set(v, t)
    item.GetFaceVertexIndicesAttr().Set(
        Vt.IntArray.FromNumpy(np.ascontiguousarray(f, "i").reshape(-1)), t
    )
    item.GetFaceVertexCountsAttr().Set(Vt.IntArray.FromNumpy(np.full(len(f), 3, dtype="i")), t)
    item.GetNormalsAttr().Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(n, "f")), t)
    item.GetExtentAttr().Set(UsdGeom.PointBased.ComputeExtent(v), t)


def refractive(stage, name, mat):
    item = UsdGeom.Mesh.Define(stage, "/World/Bottle/" + name)
    item.CreateSubdivisionSchemeAttr("none")
    item.CreateDoubleSidedAttr(True)
    item.SetNormalsInterpolation("vertex")
    UsdShade.MaterialBindingAPI.Apply(item.GetPrim()).Bind(mat)
    return item


def bottle(stage, mesh, thick=False):
    orange = (0.96, 0.125, 0.009)
    navy = (0.013, 0.042, 0.14)
    ivory = (0.89, 0.95, 0.98)
    prof = [
        (0, 2.6),
        (14, 2.6),
        (21, 1.7),
        (24, 0.5),
        (26, 0),
        (29, 0),
        (31.6, 0.8),
        (33, 2.3),
        (33.8, 4.3),
        (34, 7),
    ]
    for z in [10, 15, 20, 129, 136, 143]:
        prof += [
            (33.96, z - 1.7),
            (33.81, z - 1.0),
            (33.18, z - 0.3),
            (33.13, z + 0.2),
            (33.76, z + 1.05),
            (33.94, z + 1.7),
        ]
    prof += [
        (33.9, 148),
        (33.35, 151),
        (32, 155),
        (30, 158.5),
        (27.9, 161),
        (19, 171),
        (15.6, 175),
        (14.0, 178),
        (13.55, 182),
        (13.55, 192),
    ]
    if thick:
        prof += [
            (12.0, 192),
            (12.0, 178),
            (17.5, 171),
            (26.7, 161),
            (30.6, 155),
            (32.4, 148),
            (32.4, 6),
            (31.6, 4.5),
            (28.0, 3.6),
            (0, 3.6),
        ]
    else:
        prof += [(0, 192)]
    shape = lathe(np.array(prof) * 0.001, sections=112, crease=46.0)
    shell = refractive(stage, "PET", glass(stage, "ClearPolymer", thin=not thick))
    from pxr import Usd

    geometry(shell, shape.v, shape.f, shape.n, Usd.TimeCode.Default())

    def ring(name, rad, a, b, col):
        profile = np.array([(rad - 0.55, a), (rad, a), (rad, b), (rad - 0.55, b)]) * 0.001
        mesh("Bottle/" + name, lathe(profile), col, 0.31)

    ring("Seal", 15.6, 183, 185.8, navy)
    ring("Lock", 16.7, 180.8, 182.3, ivory)
    ring("Stripe", 34.11, 126.0, 128.0, navy)
    ring("Pinline", 34.13, 124.35, 125.55, ivory)
    mesh(
        "Bottle/Stopper",
        lathe(
            0.001
            * np.array(
                [(0, 186), (14, 186), (15, 187), (15.1, 203.5), (14.6, 205.4), (13.3, 206), (0, 206)]
            )
        ),
        orange,
        0.33,
    )
    ribs = []
    for a in np.arange(52) * np.pi / 26:
        ribs.append(
            rounded_box(
                (0.00072, 0.00072, 0.0145),
                (0.0152 * np.sin(a), 0.0152 * np.cos(a), 0.1955),
                0.00024,
                1,
            )
        )
    mesh("Bottle/CapGrip", merge(ribs), (0.96, 0.115, 0.008), 0.38)
    ring("CapLine", 15.13, 187.6, 189.4, (1.0, 0.31, 0.012))


def surface(points, volume, step=1.55):
    """Trilinear deposition and a volume-preserving level set clipped to the cavity."""
    x = 1000 * points
    lower = np.array([-39.0, -39.0, -4.0], dtype="f")
    upper = np.array([39.0, 39.0, min(x[:, 2].max() + 14.0, 198.0)])
    shape = np.ceil((upper - lower) / step).astype(int) + 1
    grid = (x - lower) / step
    field = np.zeros(shape, "f")
    base = np.floor(grid).astype("i")
    frac = grid - base
    for offset in np.ndindex((2, 2, 2)):
        ids = (base + offset).T
        val = np.prod(np.where(offset, frac, 1.0 - frac), axis=1)
        np.add.at(field, tuple(ids), val)
    field = ndimage.gaussian_filter(field, 3.86 / step, mode="constant")
    # Extrapolate the particle density to the wall, then cap the surface at the liner.
    xs, ys, zs = [np.arange(n, dtype="f") * step + b for b, n in zip(lower, shape)]
    rho = np.hypot(xs[:, None, None], ys[None, :, None])
    dist = np.minimum(np.interp(zs, Z_MM, R_MM) - rho, np.minimum(zs - 3.6, 190.0 - zs)) - 0.10
    field /= np.maximum(
        0.12, ndimage.gaussian_filter((dist > 0).astype("f"), 3.86 / step, mode="constant")
    )
    # Retain connected sheets and resolve their normals continuously at the wall.
    available = field[dist > 0]
    count = round(volume * 1e9 / step**3)
    index = max(0, len(available) - count)
    level = max(0.035 * float(field.max()), float(np.partition(available, index)[index]))
    # Correct the level for rounding of cut cells, without displacing particles.
    # The zero of the cavity field bounds the support at every iteration.
    target = volume * 1e9
    prev = None
    blend = ndimage.gaussian_filter(dist.astype("f"), 0.5)
    lo, hi = 0.0, float("inf")
    for attempt in range(22):
        s = np.minimum((field / level - 1.0) * 3.3, blend)
        s = ndimage.gaussian_filter(s, 0.68)
        vertices, faces, normals, _ = marching_cubes(
            s, 0.0, gradient_direction="ascent", method="lorensen"
        )
        v = vertices * step + lower
        tri = v[faces].astype("d")
        signed = (
            np.einsum("ij,ij->", tri[:, 0], np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]))
            / 6.0
        )
        dv = abs(signed) - target
        if abs(dv) < target * 0.004:
            break
        if dv > 0.0:
            lo = level
        else:
            hi = level
        if attempt >= 3 and np.isfinite(hi) and lo > 0.0:
            # In thin liquid sheets, safeguard the secant step by bisection.
            level = 0.5 * (lo + hi)
            continue
        if prev is None:
            next_level = level * (1.0 + 3.5 * dv / target)
        else:
            prev_level, prev_dv = prev
            next_level = level - dv * (level - prev_level) / (dv - prev_dv + 1e-8)
        prev = level, dv
        level = np.clip(next_level, 0.69 * level, 1.34 * level)
    if abs(dv) >= target * 0.004:
        raise RuntimeError(f"Reconstructed liquid volume did not converge ({dv * 0.001:.3f} mL)")
    if signed < 0.0:
        faces = faces[:, ::-1]
    # Smooth the optical normals on the sampled interface only. Keep all
    # measured points, contact times, mesh vertices and volume unchanged.
    grad = np.stack(np.gradient(ndimage.gaussian_filter(s, 1.12)), axis=0)
    smooth = -np.column_stack([ndimage.map_coordinates(c, vertices.T, order=1) for c in grad])
    normals = smooth / np.maximum(1.0e-9, np.linalg.norm(smooth, axis=1, keepdims=True))
    return v * 0.001, faces, normals, abs(float(signed)) * 0.001


def add_water(stage, points, volume, step=1.55):
    w = refractive(stage, "Water", glass(stage, "WaterMDL", True))
    sizes = []
    for j, x in enumerate(points):
        v, f, n, vol = surface(x, volume, step)
        sizes.append(vol)
        geometry(w, v, f, n, j)
    print("mesh volume ml", np.round(np.percentile(sizes, [0, 10, 50, 90, 100]), 2), flush=True)
    return sizes
