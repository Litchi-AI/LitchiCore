"""Geometry helpers for ``build_set.py``: noise, solids, snow clods and plants.

A mesh is a tuple (points, faces, normals) in metres; a list of them is one object of one material.
"""
from __future__ import annotations

from functools import cache
import itertools

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
import trimesh

from demos.household.shovel_snow.snow_surface import grid_triangles, vertex_normals
from litchisim.render.ovrtx.solids import smoothstep, unit


# ---------------------------------------------------------------- noise
def _hash(ix, iy, iz, seed):
    h = (ix.astype(np.int64) * 374761393 + iy.astype(np.int64) * 668265263 + iz.astype(np.int64) * 2147483647
         + seed * 1274126177) & 0xFFFFFFFF
    h = ((h ^ (h >> 13)) * 1274126177) & 0xFFFFFFFF
    return ((h ^ (h >> 16)) & 0xFFFFFF) / float(0xFFFFFF)


def noise(x, y, z=0.0, seed=0):
    """Value noise in [-1, 1]."""
    p = np.stack(np.broadcast_arrays(x, y, z)).astype(float)
    cell = np.floor(p)
    f = p - cell
    f = f * f * f * (f * (f * 6 - 15) + 10)
    out = 0.0
    for corner in itertools.product((0, 1), repeat=3):
        a, b, c = (f[k] if corner[k] else 1 - f[k] for k in range(3))
        out = out + a * b * c * _hash(*(cell[k] + corner[k] for k in range(3)), seed)
    return 2.0 * out - 1.0


def fbm(x, y, z=0.0, seed=0, octaves=4, gain=0.5):
    total, amp, norm = 0.0, 1.0, 0.0
    for o in range(octaves):
        s = 2.03 ** o
        total = total + amp * noise(np.asarray(x) * s + 3.1 * o, np.asarray(y) * s + 1.7 * o, np.asarray(z) * s, seed + o)
        norm += amp
        amp *= gain
    return total / norm


def fbm3(p, scale, offset=0.0, seed=0, octaves=4, gain=0.5):
    """``fbm`` at the points ``p`` (n, 3)."""
    return fbm(*(p * scale + offset).T, seed, octaves, gain)


def smooth(a, b, x):
    """0 at ``a``, 1 at ``b``, flat beyond both."""
    return smoothstep((np.asarray(x, float) - a) / (b - a))


# ---------------------------------------------------------------- solids
def merged(meshes):
    start = np.cumsum([0] + [len(p) for p, _, _ in meshes[:-1]])
    points, faces, normals = zip(*meshes)
    return np.concatenate(points), np.concatenate([f + k for f, k in zip(faces, start)]), np.concatenate(normals)


def flat(points, faces):
    """Unshared vertices with face normals."""
    p = np.asarray(points, float)[np.ravel(faces)]
    n = unit(np.cross(p[1::3] - p[0::3], p[2::3] - p[0::3]))
    return p, np.arange(len(p)).reshape(-1, 3), np.repeat(n, 3, axis=0)


def hull(points):
    """Convex solid with flat faces."""
    points = np.asarray(points, float)
    f = ConvexHull(points).simplices.copy()
    p = points[f]
    n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    inwards = np.einsum("ij,ij->i", n, p.mean(1) - points.mean(0)) < 0
    f[inwards] = f[inwards][:, ::-1]
    return flat(points, f)


def box(lo, hi, bevel=0.004, shear=0.0):
    """Box with chamfered edges. ``shear`` offsets x of the top face (a lapped board)."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    bevel = min(bevel, 0.45 * float(np.min(hi - lo)))
    points = []
    for corner in itertools.product((False, True), repeat=3):
        for axis in range(3):
            inset = np.where(corner, -bevel, bevel)
            inset[axis] = 0.0
            points.append(np.where(corner, hi, lo) + inset)
    points = np.array(points)
    points[:, 0] += shear * (points[:, 2] - lo[2]) / (hi[2] - lo[2])
    return hull(points)


def tube(path, radii, sides=8):
    """Smooth capped tube along ``path`` with one radius or one per point."""
    path = np.asarray(path, float)
    radii = np.broadcast_to(np.asarray(radii, float), len(path))
    t = unit(np.gradient(path, axis=0))
    e1 = unit(np.cross(t, (0.0, 0.0, 1.0) if abs(t[0][2]) < 0.9 else (1.0, 0.0, 0.0)))
    e2 = np.cross(t, e1)
    a = np.linspace(0, 2 * np.pi, sides, endpoint=False)
    ring = np.cos(a)[None, :, None] * e1[:, None] + np.sin(a)[None, :, None] * e2[:, None]
    p = path[:, None] + radii[:, None, None] * ring
    k = np.arange(sides)
    i = np.arange(len(path) - 1)[:, None] * sides
    a, b = i + k, i + (k + 1) % sides
    quads = np.stack((a, a + sides, b + sides, b), -1).reshape(-1, 4)
    meshes = [(p.reshape(-1, 3), np.concatenate((quads[:, [0, 1, 2]], quads[:, [0, 2, 3]])), ring.reshape(-1, 3))]
    fan = np.stack((k, (k + 1) % sides, np.full(sides, sides)), -1)
    for end, normal, faces in ((0, -t[0], fan[:, ::-1]), (-1, t[-1], fan)):
        meshes.append((np.vstack((p[end], path[end])), faces, np.tile(normal, (sides + 1, 1))))
    return merged(meshes)


def grid(U, V, Z, keep=None):
    """Height field on a (u, v) grid, only the cells with any point in ``keep``."""
    p = np.stack((U, V, Z), -1)
    n = unit(np.cross(np.gradient(p, axis=0), np.gradient(p, axis=1)))
    used, f = grid_triangles(np.ones(U.shape, bool) if keep is None else keep)
    return p.reshape(-1, 3)[used], f, n.reshape(-1, 3)[used]


@cache
def sphere(level):
    """Unit icosphere: (directions, faces)."""
    m = trimesh.creation.icosphere(subdivisions=level)
    return np.asarray(m.vertices, float), np.asarray(m.faces, int)


def clod(rng, level):
    """One unit-size lump of broken snow: blocky, with worn corners and a crumbly skin."""
    d, f = sphere(level)
    planes = unit(rng.normal(size=(9, 3)))
    reach = np.maximum(d @ planes.T, 1e-3) / rng.uniform(0.62, 1.0, 9)
    r = np.minimum(1.0 / np.sum(reach ** 16, axis=1) ** (1 / 16), 1.25)
    r = r * (1.0 + 0.30 * fbm3(d, 2.6, rng.uniform(0, 50, 3), 3, 4, 0.6))
    p = d * r[:, None] * np.array([1.0, rng.uniform(0.65, 1.0), rng.uniform(0.5, 0.8)])
    return p, f, vertex_normals(p, f)


def tumble(rng):
    """Rotation matrix with any yaw and a limited tilt."""
    yaw, roll, pitch = rng.uniform(0, 2 * np.pi), *rng.normal(0, 0.5, 2)
    return Rotation.from_euler("ZXY", (yaw, roll, pitch)).as_matrix()


# ---------------------------------------------------------------- plants
def branches(rng, base, direction, length, radius, depth, segments=5):
    """Recursive bare branching; returns a list of (path, radii)."""
    d = np.asarray(direction, float)
    path = [np.asarray(base, float)]
    for _ in range(segments):
        d = unit(d + rng.normal(0, 0.11, 3) + np.array([0, 0, 0.045]))
        path.append(path[-1] + d * length / segments)
    radii = np.linspace(radius, radius * 0.55, len(path))
    limbs = [(np.array(path), radii)]
    if depth == 0:
        return limbs
    for k in range(rng.integers(3, 6)):
        i = min(int((rng.uniform(0.35, 1.0) if k else 1.0) * segments), segments)
        axis = rng.normal(size=3)
        axis = unit(axis - axis @ d * d)
        turn = 0.6 * rng.uniform(0.6, 1.3) * (1.0 if k else 0.4)
        limbs += branches(rng, path[i], np.cos(turn) * d + np.sin(turn) * axis, length * rng.uniform(0.55, 0.8),
                          radii[i] * rng.uniform(0.5, 0.72), depth - 1, max(segments - 1, 3))
    return limbs


def bare_tree(limbs, min_radius=0.003):
    """Bark tubes and the snow lying along the upper side of the limbs that are not too steep."""
    bark, snow = [], []
    for path, radii in limbs:
        r = np.maximum(radii, min_radius)
        bark.append(tube(path, r, 10 if radii[0] > 0.04 else 6 if radii[0] > 0.012 else 4))
        t = path[-1] - path[0]
        if np.hypot(t[0], t[1]) / np.linalg.norm(t) > 0.55 and radii[0] < 0.06:
            thick = np.minimum(0.45 * r + 0.004, 0.022)
            thick[[0, -1]] *= 0.4
            snow.append(tube(path + np.outer(r * 0.75 + thick * 0.35, (0, 0, 1)), np.maximum(r * 0.75, thick), 5))
    return bark, snow


def shrub(rng, centre, radii, leaves=7000):
    """Clipped evergreen: leaf quads over a lumpy ellipsoid, and the snow caught on its crown."""
    centre, radii = np.asarray(centre, float), np.asarray(radii, float)
    o = rng.uniform(0, 100, 3)

    def shell(d):
        return 1.0 + 0.16 * fbm3(d, 2.6, o, 9, 3)

    d = unit(rng.normal(size=(leaves, 3)))
    d[:, 2] = np.abs(d[:, 2]) * np.where(rng.random(leaves) < 0.75, 1, -0.6)
    depth = 1.0 - 0.22 * rng.random(leaves) ** 1.6
    p = centre + d * (shell(d) * depth)[:, None] * radii
    n = unit(d + 0.8 * rng.normal(size=d.shape))
    a = unit(np.cross(n, rng.normal(size=n.shape)))
    b = np.cross(n, a)
    s = (0.02 * rng.uniform(0.6, 1.25, leaves))[:, None]
    quad = np.stack((p - a * s, p + b * s * 0.42, p + a * s, p - b * s * 0.42), 1).reshape(-1, 3)
    k = np.arange(leaves)[:, None] * 4
    foliage = quad, np.concatenate((k + [0, 1, 2], k + [0, 2, 3])), np.repeat(n, 4, axis=0)

    # crown snow: a lumpy cap that has slid and broken into clumps, with leaves showing between them
    d, faces = sphere(6)
    top = d[:, 2]
    thick = 0.085 * smooth(0.42, 0.85, top + 0.35 * fbm3(d, 4, (o[1], o[2], 0), 21, 3))
    thick = thick * (1.0 + 0.45 * fbm(d[:, 0] * 7, d[:, 1] * 7, o[0], 5, 3))
    thick = thick * smooth(-0.26, 0.10, fbm3(d, 8, (o[2], o[0], 0), 23, 3) + 0.35 * (top - 0.75))
    q = centre + d * shell(d)[:, None] * radii * 0.985
    q[:, 2] += thick
    used, f = np.unique(faces[(thick > 0.006)[faces].all(1)], return_inverse=True)
    q, f = q[used], f.reshape(-1, 3)
    q = q + vertex_normals(q, f) * (0.012 * fbm3(q, 22, seed=6, octaves=3) + 0.004 * fbm3(q, 80, seed=7, octaves=2))[:, None]
    return foliage, (q, f, vertex_normals(q, f))


def conifer(rng, height, radius, tiers=26):
    """Spruce: whorls of drooping needle fans with snow on top."""
    green, snow = [], []
    for t in (np.arange(tiers) + 0.5) / tiers:
        z = height * (0.06 + 0.92 * t)
        r = radius * (1.0 - t) ** 0.85 + 0.03
        for a in np.linspace(0, 2 * np.pi, max(5, int(13 * (1 - 0.6 * t))), endpoint=False) + rng.uniform(0, 6):
            a = a + rng.normal(0, 0.12)
            reach = r * rng.uniform(0.75, 1.12)
            s = np.linspace(0, 1, 7)
            spine = np.stack((np.cos(a) * reach * s, np.sin(a) * reach * s, z + reach * (0.12 * s - 0.55 * s ** 2)), -1)
            width = reach * 0.34 * (1.05 - s) * np.sqrt(np.minimum(s * 6, 1.0))
            needles = rng.integers(26, 34)
            at = rng.uniform(0.05, 1.0, needles)
            side = rng.choice((-1.0, 1.0), needles)[:, None] * (-np.sin(a), np.cos(a), 0.0)
            root = np.stack([np.interp(at, s, spine[:, k]) for k in range(3)], -1)
            long = (np.interp(at, s, width) + 0.03)[:, None]
            tip = root + (side + 0.75 * np.array([np.cos(a), np.sin(a), -0.25])) * long + rng.normal(0, 0.012, (needles, 3))
            half = unit(np.cross(tip - root, (0, 0, 1.0))) * (0.011 + 0.05 * long)
            green.append(flat(np.stack((root - half, root + half, tip), 1).reshape(-1, 3), np.arange(3 * needles)))
            if rng.random() < 0.8:
                snow.append(tube(spine[1:-1] + (0, 0, 0.012), width[1:-1] * 0.42 * rng.uniform(0.5, 1.0), 6))
    return green, snow
