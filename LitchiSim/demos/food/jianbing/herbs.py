"""Sweep cut edges and leaf skins through the recorded nodal positions."""

import numpy as np
from scipy.spatial.transform import Rotation

from demos.household.bead_sweeping.tools import panels
from demos.household.courier_bag.export_replay import _points, _vertex_normals
from demos.household.watercolor.appearance import linear, texture

from .cuttings import CURL, HERB, ONION, SESAME, SHAPES, Cuttings
from .kitchen import tile

COLORS = [
    ("095322", "287825", "69a931", "badd68", "e1f6a7"),
    ("151216", "20191a", "2d2222", "433434", "463734"),
    ("8e140b", "b9250e", "d6380c", "ee5b1d", "fb9834"),
    ("075423", "156421", "318436", "54962c", "90bd49"),
    ("0d541d", "176224", "4a9726", "82b637", "d4ef92"),
]


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1.0e-10)


def tube(q, rad, opened):
    # Refine the two boundaries around the circumference.
    a = np.roll(q, 1, axis=-2)
    b = np.roll(q, -1, axis=-2)
    c = np.roll(q, -2, axis=-2)
    if opened:
        a[..., 0, :] = 2 * q[..., 0, :] - q[..., 1, :]
        c[..., -2, :] = 2 * q[..., -1, :] - q[..., -2, :]
    mid = (9.0 * (q + b) - a - c) / 16.0
    q = np.stack([q, mid], axis=-2).reshape(len(q), -1, 2, 2 * q.shape[-2], 3)
    if opened:
        q = q[:, :, :, :-1]
    p, t = q[:, :, 0], q[:, :, 1]
    axis = unit(t - p)
    ring = (t + p) * 0.5
    tangent = np.roll(ring, -1, axis=-2) - np.roll(ring, 1, axis=-2)
    if opened:
        tangent[..., 0, :] = ring[..., 1, :] - ring[..., 0, :]
        tangent[..., -1, :] = ring[..., -1, :] - ring[..., -2, :]
    n = unit(np.cross(tangent, axis))
    # The cut flesh and interior are paler than the outer skin.
    cross = [
        (0, 0.68, -0.77, 0.62),
        (0, 0.99, -0.47, 0.25),
        (1, 1, 0.48, 0.22),
        (1, 0.69, 0.81, 0.65),
        (1, -0.65, 0.83, 0.95),
        (1, -0.94, 0.52, 0.61),
        (0, -0.92, -0.57, 0.66),
        (0, -0.62, -0.8, 0.94),
    ]
    wall = np.stack(
        [(t if upper else p) + rad * (w * n + h * axis) for upper, w, h, _ in cross],
        axis=2,
    )
    shade = np.repeat([u[-1] for u in cross], p.shape[-2])
    f = panels(len(cross), p.shape[-2], loop=True)
    if opened:
        nx = p.shape[-2]
        f = f[np.ptp(f % nx, axis=1) < 2]
        cap = np.arange(1, len(cross) - 1) * nx
        end = np.c_[cap * 0, cap, cap + nx]
        f = np.vstack([f, end, end[:, ::-1] + (nx - 1)])
    return wall, f, shade


def seeds(q, rad):
    # Taper both ends. A deformed centerline and measured width set each section.
    a, b = q[:, :, 0], q[:, :, 1]
    axis = (a + b) * 0.5
    x = unit(np.gradient(axis, axis=-2))
    y = unit(b - a)
    z = unit(np.cross(x, y))
    cols = 10
    theta = np.arange(cols) * 2 * np.pi / cols
    rows = []
    for i, h, w in [
        (0, -1, 0.025),
        (0, 0, 0.78),
        (1, 0, 1.03),
        (2, 0, 0.92),
        (3, 0, 0.56),
        (3, 1, 0.025),
    ]:
        c = axis[:, :, i, None] + rad * h * x[:, :, i, None]
        rows.append(
            c
            + w
            * (
                np.cos(theta[:, None])
                * (0.5 * (b[:, :, i, None] - a[:, :, i, None]) + rad * y[:, :, i, None])
                + np.sin(theta[:, None]) * rad * z[:, :, i, None]
            )
        )
    return (
        np.stack(rows, axis=2),
        panels(len(rows), cols, caps=True),
        np.tile(0.4 + 0.14 * np.cos(theta), len(rows)),
    )


def refine(v, axis):
    # Interpolate the mid-surface through the recorded samples.
    p = np.moveaxis(v, axis, 0)
    t = np.gradient(p, axis=0)
    out = np.empty((2 * len(p) - 1, *p.shape[1:]), dtype=v.dtype)
    out[::2] = p
    out[1::2] = 0.5 * (p[1:] + p[:-1]) + 0.125 * (t[:-1] - t[1:])
    return np.moveaxis(out, 0, axis)


def sheets(q, rad, k):
    q = refine(refine(q, 2), 3)
    ny, nx = q.shape[2:4]
    dv, du = np.gradient(q, axis=(2, 3))
    n = unit(np.cross(du, dv))
    y, x = np.mgrid[-1 : 1 : complex(ny), -1 : 1 : complex(nx)]
    # Extend the sampled margins by the free half-cell.
    v = q + 0.00043 * (x[..., None] ** 5 * unit(du) + y[..., None] ** 5 * unit(dv))
    if k == HERB:
        v += (
            0.00023
            * (np.sin(8 * x) + 0.34 * np.sin(18 * x + 1.1) + 0.45 * x)[..., None]
            * y[..., None] ** 3
            * unit(dv)
        )
        v += (
            0.00013
            * (np.cos(4 * x + 3 * y) + 0.48 * np.sin(6 * x - 3 * y))[..., None]
            * n
        )
    else:
        v -= 0.00039 * (x * y * y)[..., None] * unit(du)
        v += 0.00015 * np.sin(4 * x - 2 * y)[..., None] * n
    m = ny * nx
    ids = np.arange(m).reshape(ny, nx)
    i = ids[:-1, :-1].ravel()
    f = np.vstack([np.c_[i, i + 1, i + nx + 1], np.c_[i, i + nx + 1, i + nx]])
    edge = np.r_[ids[0, :-1], ids[:-1, -1], ids[-1, :0:-1], ids[:0:-1, 0]]
    nxt = np.roll(edge, -1)
    tri = np.vstack(
        [f, f[:, ::-1] + m, np.c_[edge, edge + m, nxt], np.c_[nxt, edge + m, nxt + m]]
    )
    u = (
        0.35
        + 0.10 * np.cos(8 * x + 3 * y)
        + (0.36 if k == HERB else 0.10) * (abs(y) < 0.1)
    )
    return (
        np.concatenate([v + rad[:, :, None] * n, v - rad[:, :, None] * n], axis=2),
        tri,
        np.r_[u.ravel(), u.ravel() + 0.10],
    )


def salad(sc, cut, xyz, static=False):
    rng = np.random.default_rng(643)
    for k, colors in enumerate(COLORS):
        pieces = np.flatnonzero(cut.kind == k)
        ny, nx = SHAPES[k]
        indices = cut.start[pieces, None] + np.arange(ny * nx)
        pos = xyz[:, indices].reshape(len(xyz), len(pieces), ny, nx, 3)
        rad = cut.skin[cut.start[pieces]][None, :, None, None]
        if k in (ONION, CURL):
            pts, faceset, shade = tube(pos, rad, k == CURL)
        elif k == SESAME:
            pts, faceset, shade = seeds(pos, rad)
        else:
            pts, faceset, shade = sheets(pos, rad, k)
        count = len(shade)
        # Vary the exposed cut, the skin and the individual leaf colors.
        delta = rng.uniform(-0.21, 0.20, (len(pieces), 1))
        tone = shade[None] + delta + rng.normal(0, 0.045, (len(pieces), count))
        uv = np.c_[np.clip(tone.ravel(), 0.01, 0.99), np.full(tone.size, 0.5)]
        tr = (faceset[None] + np.arange(len(pieces))[:, None, None] * count).reshape(
            -1, 3
        )
        kind = ("stock" if static else "fresh") + str(k)
        c = linear(colors[0])
        mesh = sc.geo(None, tr, c, kind, sc.parent)
        pal = np.array([linear(code) for code in colors])
        x = np.linspace(0, 1, 128)
        band = np.stack(
            [np.interp(x, np.linspace(0, 1, len(line)), line) for line in pal.T], axis=1
        )
        colors = np.tile(band, (16, 1, 1))
        if k == HERB:
            y, x = np.mgrid[-1:1:128j, -1:1:128j]
            mid = y - 0.044 * np.sin(5 * x)
            branches = np.sin(2.65 * np.pi * (x - 0.38 * np.abs(mid)))
            leaf = 0.35 + 0.055 * np.sin(6 * x + 3 * y) + 0.07 * np.cos(8 * y - 2 * x)
            leaf += rng.normal(0, 0.025, x.shape)
            leaf += 0.40 * np.exp(-1100 * mid**2) + 0.175 * np.exp(
                -53 * branches**2
            ) * (1 - np.abs(y))
            values = leaf[None] + np.linspace(-0.17, 0.18, 6)[:, None, None]
            colors = band[np.clip((values * 127).astype(int), 0, 127)].reshape(
                -1, 128, 3
            )
            v, u = np.mgrid[
                0.02 : 0.98 : complex(pts.shape[2] // 2),
                0.02 : 0.98 : complex(pts.shape[3]),
            ]
            row = (
                np.tile(v.ravel(), 2)[None] + np.arange(len(pieces))[:, None] % 6
            ) / 6.0
            uv = np.c_[np.tile(u.ravel(), len(pieces) * 2), row.ravel()]
        texture(sc, mesh, uv, kind, c, [0.27, 0.32, 0.34, 0.37, 0.29][k]).Set(
            tile(sc, kind + "_diffuseColor.png", colors)
        )
        for j, p in enumerate(pts):
            v = p.reshape(-1, 3)
            _points(mesh, v, _vertex_normals(v, tr), None if static else j)


def ingredients(sc, xyz):
    cut = Cuttings()
    sc.parent = "/World"
    salad(sc, cut, xyz)
    # Only the loose food in the spoon is within reach in this take.
    # The remaining stock is recessed in the stationary serving vessel.
    sc.parent = sc.anchor(sc.m.body("vessel").id)
    sc.disk([0, 0, 0.044], 0.085, 0.07, linear("42661d"), "rubber")
    rng = np.random.default_rng(302)
    clouds = []
    for _ in range(6):
        a = rng.random(len(cut.kind)) * np.pi * 2
        d = 0.080 * np.sqrt(rng.random(len(a)))
        xyz = np.stack(
            [
                d * np.cos(a),
                d * np.sin(a),
                0.080 + 0.009 * (1 - d / 0.080) + rng.uniform(-0.002, 0.002, len(a)),
            ],
            axis=1,
        )
        q = Rotation.random(len(a), random_state=rng).as_matrix()
        clouds.append(np.einsum("nij,nj->ni", q[cut.owner], cut.rest) + xyz[cut.owner])
    # Repeat the material topology for the static stock.
    cut.kind = np.tile(cut.kind, len(clouds))
    cut.start = np.r_[0, np.cumsum(np.tile(cut.sizes, len(clouds)))]
    cut.skin = np.tile(cut.skin, len(clouds))
    salad(sc, cut, np.vstack(clouds)[None], static=True)
    sc.parent = "/World"
