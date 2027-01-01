"""Baked physical water surfaces and glazed metalwork."""

import numpy as np
import trimesh
from pxr import UsdShade
from scipy.ndimage import distance_transform_edt, map_coordinates
from scipy.spatial import cKDTree

from demos.household.bead_sweeping.tools import panels
from litchisim.render.ovrtx.usd import set_mdl_surface

from .liquid import DX, SIZE
from .scene import BED, RIM
from .skin import dynamic, unit

WATER = (0.931, 0.986, 0.996)
NAVY = (0.018, 0.116, 0.171)
IVORY = (0.806, 0.838, 0.792)


def lathe(sc, profile, color, finish=""):
    mesh = trimesh.creation.revolve(np.array(profile) * 0.001, sections=144)
    v, f = mesh.vertices, mesh.faces
    sc.mesh(v, f, color, finish, smooth=True)


def basin(sc, h, boundary, poses):
    # Profile is given as radius and height in mm, from the rubber foot up.
    sc.disk([0, 0, 0.003], 0.117, 0.006, (0.033, 0.04, 0.042), "rubber", n=128)
    lathe(
        sc,
        [
            (0, 2),
            (114, 2),
            (119, 3),
            (123, 5),
            (125, 9),
            (125.4, 14),
            (125.4, 69),
            (125.7, 73),
            (121, 73),
            (121, 8),
            (0, 8),
        ],
        NAVY,
    )
    lathe(
        sc,
        [
            (0, 8.1),
            (112, 8.1),
            (116, 8.9),
            (119, 11),
            (120, 15),
            (120, 72),
            (120.5, 74),
            (122, 75),
            (124, 75),
            (125, 73),
        ],
        IVORY,
    )
    for z, r, width, c in [
        (74.1, 123.7, 3.3, NAVY),
        (67, 125.1, 0.85, IVORY),
        (64.6, 125.1, 0.68, IVORY),
    ]:
        t = np.linspace(0, 2 * np.pi, 19)
        lathe(sc, np.c_[r + width * np.cos(t), z + width * np.sin(t)], c)
    # The smooth surface samples the actual circular wet region of the bed.
    p = np.arange(257) * 2 * np.pi / 256
    xy = (
        np.c_[np.cos(p), np.sin(p)][None]
        * np.linspace(0.00001, 0.1207, 94)[:, None, None]
    )
    i = np.arange((len(xy) - 1) * len(p))
    i = i[(i + 1) % len(p) != 0]
    tri = np.vstack(
        [np.c_[i, i + len(p), i + 1], np.c_[i + 1, i + len(p), i + 1 + len(p)]]
    )
    xy = xy.reshape(-1, 2)
    grid = xy[:, ::-1].T / DX + SIZE // 2
    mask = (np.linalg.norm(np.indices((SIZE, SIZE)) - SIZE // 2, axis=0) * DX) >= RIM
    near = tuple(
        distance_transform_edt(mask, return_indices=True, return_distances=False)
    )

    def sample(i):
        water = h[i]
        z = map_coordinates(water[near], grid, order=2, mode="nearest")
        if len(boundary[i]):
            # A capillary lip at the actual intersection of the sponge and
            # free surface. As at the enamel rim this is optical detail.
            local = (boundary[i] - poses[i, :3]) @ poses[i, 3:].reshape(3, 3)
            coords = local[:, 1::-1].T / DX + SIZE // 2
            level = map_coordinates(water, coords, order=1)
            cut = local[(level > 0) & (abs(local[:, 2] - BED - level) < 0.0008), :2]
            if len(cut):
                dist = cKDTree(cut).query(xy, distance_upper_bound=0.012)[0]
                z += 0.0017 * np.exp(-dist / 0.0025)
        z += 0.00155 * np.exp((np.linalg.norm(xy, axis=1) - 0.1207) / 0.0018)
        return np.c_[xy, z + BED]

    # The opaque enamel bounds the water below this refractive interface.
    water_material(sc)
    if np.any(h):
        top = dynamic(sc, map(sample, range(len(h))), tri, WATER, "screen", sc.parent)
        top.CreateDoubleSidedAttr(False)
    for c, kind, gloss, metal in [
        (NAVY, "", 0.139, 0.22),
        (IVORY, "", 0.196, 0.025),
    ]:
        mat = UsdShade.Shader.Get(
            sc.s, sc.coat(c, kind).GetPath().AppendChild("surface")
        )
        mat.GetInput("roughness").Set(gloss)
        mat.GetInput("metallic").Set(metal)


def water_material(sc):
    mat = sc.coat(WATER, "screen")
    set_mdl_surface(
        mat,
        str(mat.GetPath()) + "/Water",
        "OmniGlass.mdl",
        "OmniGlass",
        {
            "glass_color": WATER,
            "reflection_color": (1.0, 1.0, 1.0),
            "glass_ior": 1.333,
            "thin_walled": False,
            "depth": 0.0,
            "frosting_roughness": 0.014,
        },
    )


def groups(frame, step):
    parts = []
    for channel, row in enumerate(frame):
        active = np.flatnonzero(row[:, 3] > 0)
        if not len(active):
            continue
        x = row[active, :3]
        gap = np.linalg.norm(np.diff(x, axis=0), axis=1)
        connected = (np.diff(active) == 1) & (gap < 0.0054)
        for ids in np.split(active, np.flatnonzero(~connected) + 1):
            parts.append(
                np.column_stack([row[ids], step - ids, np.full(len(ids), channel)])
            )
    return sorted(parts, key=len, reverse=True)


def profile(part, n):
    x = part[:, :3]
    dv = part[:, 3]
    if len(x) == 1:
        u = np.linspace(-np.pi / 2, np.pi / 2, n)
        r = (0.75 * dv[0] / np.pi) ** (1 / 3)
        return x - np.sin(u[:, None]) * [0.0, 0.0, 1.14 * r], r / np.sqrt(
            1.14
        ) * np.cos(u)
    dl = np.linalg.norm(np.diff(x, axis=0), axis=1)
    s = np.r_[0.0, np.cumsum(dl)]
    spans = np.gradient(s).clip(0.00017, None)
    r = np.sqrt(dv / (np.pi * spans)).clip(0.00003, 0.005)
    # Reconstruct small surface ripples in material coordinates. Fine
    # variations travel with the sections. Preserve total volume below.
    tick = part[:, 4] + 37 * part[:, 5]
    amplitude = np.clip(0.00026 / r, 0.04, 0.23)
    r *= 1 + amplitude * (
        0.64 * np.sin(0.53 * tick) + 0.36 * np.sin(0.753 * tick + 0.71)
    )
    d = unit(np.stack([x[0] - x[1], x[-1] - x[-2]]))
    ends = x[[0, -1]] + d * r[[0, -1], None] * 0.67
    x = np.vstack([ends[0], x, ends[1]])
    s = np.r_[-r[0] * 0.67, s, s[-1] + r[-1] * 0.67]
    r = np.r_[0.0, r, 0.0]
    u = np.linspace(s[0], s[-1], n)
    pts = np.array([np.interp(u, s, a) for a in x.T]).T
    radius = np.interp(u, s, r)
    length = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    volume = (
        np.pi
        / 3
        * np.dot(length, radius[:-1] ** 2 + radius[1:] ** 2 + radius[:-1] * radius[1:])
    )
    radius *= np.sqrt(dv.sum() / max(1.0e-14, volume))
    return pts, radius


def streams(sc, sections, steps):
    parts = [groups(row, step) for row, step in zip(sections, steps, strict=True)]
    count = max(map(len, parts))
    if not count:
        return
    rings = [
        max(9, max(len(row[j]) + 3 for row in parts if j < len(row)))
        for j in range(count)
    ]
    # Each connected piece gets its own closed strip with fixed triangle
    # indices for the entire recording. Never bridge separate droplets.
    sides = 20
    off = np.r_[0, np.cumsum(rings)] * sides
    tri = np.vstack([panels(n, sides, caps=True) + off[j] for j, n in enumerate(rings)])
    t = np.arange(sides) * 2 * np.pi / sides

    def water(row):
        xyz = np.zeros((off[-1], 3))
        for j, part in enumerate(row):
            pts, r = profile(part, rings[j])
            tangent = unit(np.gradient(pts, axis=0))
            e1 = unit(np.cross(tangent, [0.0, 1.0, 0.0]))
            e2 = np.cross(tangent, e1)
            radial = (
                e1[:, None] * np.cos(t)[None, :, None]
                + e2[:, None] * np.sin(t)[None, :, None]
            )
            xyz[off[j] : off[j + 1]] = (
                pts[:, None] + radial * r[:, None, None]
            ).reshape(-1, 3)
        return xyz

    body = dynamic(sc, map(water, parts), tri, WATER, "screen")
    body.CreateDoubleSidedAttr(False)
