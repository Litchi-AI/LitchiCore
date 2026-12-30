"""Tetrahedral fruit with a cohesive rind. Lengths in metres, crown towards +z.

The free mesh duplicates the corners of every surface triangle. Each triangular prism is
a connected elastic solid. Its three walls can debond independently from adjacent prisms.
The legacy suture mesh only duplicates the nodes on a single wandering line.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import ConvexHull, cKDTree


@dataclass(frozen=True)
class FruitMesh:
    """Nodes and tetrahedra of the rind and the flesh."""
    rind: np.ndarray            # (2P, 3): the outer nodes, then the inner ones
    rind_tets: np.ndarray       # (T, 4)
    rind_faces: np.ndarray      # (F, 3) column indices (outer node f, inner node f + P), outward
    rind_side: np.ndarray       # (P,) -1 left, +1 right
    parent: np.ndarray          # (P,) the column's index before the interfaces were split
    joins: np.ndarray           # (J, 2) copies of the same column across an interface
    suture_angle: np.ndarray | None  # legacy suture only, from crown to stem
    join_width: np.ndarray      # (J,) interface length carried by each endpoint
    flesh: np.ndarray           # (N, 3)
    flesh_tets: np.ndarray
    flesh_faces: np.ndarray     # outward
    bonds: np.ndarray           # (B, 2) flesh surface node, the rind column whose inner node it faces
    bond_area: np.ndarray       # (B,)


# The outer radius (mm) of the CC0 scan "Food Lychee 01" by Oliver Harries (polyhaven.com/a/food_lychee_01) without its
# bumps, on a fruit 34 mm wide: coefficients of x^a y^b z^c over the direction (x, y, z), fitted to 0.06 mm rms. The scan
# lies on its side here: its own stem axis, a tenth longer than the others, is y, while this fruit's crown is at z.
SHAPE = ((0, 0, 4, 16.364), (0, 1, 3, 0.536), (0, 2, 2, 35.390), (0, 3, 1, -0.159), (0, 4, 0, 17.881), (1, 0, 3, 0.013),
         (1, 1, 2, 0.074), (1, 2, 1, 0.191), (1, 3, 0, 0.066), (2, 0, 2, 32.185), (2, 1, 1, 0.267), (2, 2, 0, 34.319),
         (3, 0, 1, -0.354), (3, 1, 0, -0.081), (4, 0, 0, 16.230), (0, 0, 3, -0.037), (0, 1, 2, 2.002), (0, 2, 1, 0.155),
         (0, 3, 0, -0.877), (1, 0, 2, -0.032), (1, 1, 1, -0.584), (1, 2, 0, -0.330), (2, 0, 1, -0.151), (2, 1, 0, 0.885),
         (3, 0, 0, 0.142))


def fruit_radius(width_m: float):
    """The fruit's smooth outer radius by direction; its bumps are left to the render."""
    def radius(directions):
        x, y, z = np.asarray(directions, float).T
        return width_m / 34.0 * sum(k * x ** a * y ** b * z ** c for a, b, c, k in SHAPE)

    return radius


def _direction(angle, offset):
    """Unit vectors at ``angle`` round the suture's plane from the crown and ``offset`` (rad) to its right."""
    return np.c_[np.sin(offset), np.cos(offset) * np.sin(angle), np.cos(offset) * np.cos(angle)]


def wander(angle, amplitude, seed):
    """The suture's smooth sideways wander (rad), periodic in the angle."""
    rng = np.random.default_rng(seed)
    k = np.arange(4, 40)
    a, p = k ** -0.7 * rng.normal(size=len(k)), rng.uniform(0, 2 * np.pi, len(k))
    w = (a[:, None] * np.cos(k[:, None] * angle + p[:, None])).sum(axis=0)
    return amplitude * w / np.sqrt(0.5 * (a ** 2).sum())


def _thin(points, spacing, rng, fixed):
    """A blue-noise subset of ``points`` at least ``spacing`` apart and that far from the ``fixed`` points."""
    points = points[cKDTree(fixed).query(points)[0] > 0.85 * spacing]
    points = points[rng.permutation(len(points))]
    near = cKDTree(points).query_ball_point(points, spacing)
    alive = np.ones(len(points), bool)
    for i, others in enumerate(near):
        if alive[i]:
            alive[others] = False
            alive[i] = True
    return points[alive]


def _hull(points):
    """Outward triangles of a convex point set."""
    hull = ConvexHull(points)
    tris = hull.simplices.copy()
    n = np.cross(points[tris[:, 1]] - points[tris[:, 0]], points[tris[:, 2]] - points[tris[:, 0]])
    flip = np.einsum("ij,ij->i", n, hull.equations[:, :3]) < 0.0
    tris[flip] = tris[flip][:, ::-1]
    return tris


def sphere_mesh(radius_m, fine_m, coarse_m, wander_m, seed):
    """Directions and triangles whose edges include the suture: ``fine_m`` apart beside it, ``coarse_m`` elsewhere."""
    rng = np.random.default_rng(seed)
    fine, coarse, amplitude = fine_m / radius_m, coarse_m / radius_m, wander_m / radius_m
    n = int(round(2.0 * np.pi / fine))
    angle = np.arange(n) * 2.0 * np.pi / n
    rows = [_direction(angle, wander(angle, amplitude, seed))]
    offset = 0.0
    for row in range(1, 4):
        offset += fine * (0.85 + 0.12 * row)
        a = angle + 0.5 * (row % 2) * 2.0 * np.pi / n
        for side in (-1.0, 1.0):
            rows.append(_direction(a, side * offset + wander(a, amplitude, seed) * (1.0 - 0.2 * row)))
    fixed = np.concatenate(rows)
    far = rng.normal(size=(60000, 3))
    far /= np.linalg.norm(far, axis=1, keepdims=True)
    band = np.arctan2(far[:, 1], far[:, 2])
    far = far[np.abs(np.arcsin(far[:, 0]) - wander(band, amplitude, seed)) > offset + 0.5 * coarse]
    d = np.concatenate([fixed, _thin(far, coarse, rng, fixed)])
    d, tris = _relax(d, len(fixed))
    have = {tuple(sorted(e)) for t in tris for e in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0]))}
    missing = [i for i in range(n) if tuple(sorted((i, (i + 1) % n))) not in have]
    if missing:
        raise RuntimeError(f"the suture is not made of mesh edges at {len(missing)} places")
    return d, tris, n, angle


def _relax(d, fixed=0):
    for _ in range(12):  # even the free points out
        tris = _hull(d)
        total, count = np.zeros_like(d), np.zeros(len(d))
        for a, b in ((0, 1), (1, 2), (2, 0)):
            np.add.at(total, tris[:, a], d[tris[:, b]])
            np.add.at(count, tris[:, a], 1.0)
        moved = 0.5 * d + 0.5 * total / count[:, None]
        d[fixed:] = (moved / np.linalg.norm(moved, axis=1, keepdims=True))[fixed:]
    return d, _hull(d)


def _free_surface(radius, spacing_m, seed):
    """A uniform random cloud, without a prescribed line of edges or weak region."""
    rng = np.random.default_rng(seed)
    cloud = rng.normal(size=(24000, 3))
    cloud /= np.linalg.norm(cloud, axis=1, keepdims=True)
    return _relax(_thin(cloud, spacing_m / radius, rng, np.empty((0, 3))))


def _interfaces(tris):
    """Pair corners across each edge in the outward face winding of the first prism."""
    corner = np.arange(tris.size).reshape(tris.shape)
    edges = np.stack((corner, np.roll(corner, -1, axis=1)), axis=-1).reshape(-1, 2)
    keys = np.sort(tris.ravel()[edges], axis=1)
    order = np.lexsort(keys.T)
    first, second = edges[order[::2]], edges[order[1::2], ::-1]
    if not np.array_equal(tris.ravel()[first], tris.ravel()[second]):
        raise ValueError("expected an oriented, closed rind")
    return np.stack((first, second), axis=-1).reshape(-1, 2)


def _prisms(faces, offset):
    """Three tetrahedra per prism between the outer nodes ``f`` and the inner nodes ``f + offset``; the diagonals
    follow the node numbers, so neighbouring prisms share them."""
    f = faces.copy()
    for _ in range(2):  # the smallest index first, keeping the orientation
        turn = f[:, 0] != f.min(axis=1)
        f[turn] = np.roll(f[turn], -1, axis=1)
    a, b, c = f.T
    A, B, C = a + offset, b + offset, c + offset
    low = (b < c)[:, None]
    first = np.where(low, np.c_[a, b, c, C], np.c_[a, b, c, B])
    second = np.where(low, np.c_[a, b, C, B], np.c_[a, B, c, C])
    return np.concatenate([first, second, np.c_[a, B, C, A]])


def _positive(nodes, tets):
    x = nodes[tets]
    volume = np.einsum("ij,ij->i", np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]), x[:, 3] - x[:, 0]) / 6.0
    flip = volume < 0.0
    tets = tets.copy()
    tets[flip] = tets[flip][:, [1, 0, 2, 3]]
    return tets, np.abs(volume)


def _area(points, tris):
    """Each node's share of the triangles' area."""
    size = 0.5 * np.linalg.norm(np.cross(points[tris[:, 1]] - points[tris[:, 0]],
                                         points[tris[:, 2]] - points[tris[:, 0]]), axis=1)
    out = np.zeros(len(points))
    np.add.at(out, tris.ravel(), np.repeat(size / 3.0, 3))
    return out


def fruit_mesh(radius, *, thickness_m, gap_m, flesh_m, seed, spacing_m=None, fine_m=None, coarse_m=None,
               wander_m=None) -> FruitMesh:
    """Use spacing_m for a fully breakable surface, or the three original suture settings."""
    import tetgen

    mean = float(radius(_direction(np.linspace(0, 2 * np.pi, 60), np.zeros(60))).mean())
    if spacing_m is not None:
        if not 0 < spacing_m < mean or any(x is not None for x in (fine_m, coarse_m, wander_m)):
            raise ValueError("set spacing_m between zero and the radius, without fine_m, coarse_m or wander_m")
        d, tris = _free_surface(mean, spacing_m, seed)
        parent = tris.ravel()
        faces = np.arange(tris.size).reshape(tris.shape)
        joins = _interfaces(tris)
        angle = None
        side = np.sign(d[parent, 0])
        n = 0
    else:
        if None in (fine_m, coarse_m, wander_m):
            raise ValueError("specify spacing_m or the complete suture mesh")
        d, tris, n, angle = sphere_mesh(mean, fine_m, coarse_m, wander_m, seed)
        # the halves: a triangle is on the left when its centre is left of the wandering line
        centre = d[tris].mean(axis=1)
        right = centre[:, 0] > np.sin(wander(np.arctan2(centre[:, 1], centre[:, 2]), wander_m / mean, seed))
        # the suture's nodes stay with the left half and are copied for the right one
        copy = np.arange(len(d))
        copy[:n] = len(d) + np.arange(n)
        faces = np.where(right[:, None], copy[tris], tris)
        parent = np.r_[np.arange(len(d)), np.arange(n)]
        side = np.ones(len(parent))
        side[np.unique(faces[~right])] = -1.0
        joins = np.c_[np.arange(n), len(d) + np.arange(n)]
        angle = (angle + np.pi) % (2.0 * np.pi) - np.pi
    r, P = radius(d), len(parent)
    outer = d[parent] * r[parent, None]
    inner = d[parent] * (r[parent] - thickness_m)[:, None]
    nodes = np.concatenate([outer, inner])
    rind_tets, _ = _positive(nodes, _prisms(faces, P))
    if angle is None:
        edge = outer[joins[::2, 0]] - outer[joins[1::2, 0]]
        width = np.repeat(0.5 * np.linalg.norm(edge, axis=1), 2)
    else:
        ring = outer[:n]
        half = 0.5 * np.linalg.norm(np.roll(ring, -1, axis=0) - ring, axis=1)
        width = half + np.roll(half, 1)
    # the flesh: its surface nodes lie under a thinned set of rind columns
    rng = np.random.default_rng(seed + 1)
    pick = np.arange(n, len(d))
    kept = _thin(d[pick], flesh_m / mean, rng, np.array([[9.0, 9.0, 9.0]]))
    column = pick[cKDTree(d[pick]).query(kept)[1]]
    surface = d[column] * (r[column] - thickness_m - gap_m)[:, None]
    skin = _hull(d[column])
    grid = tetgen.TetGen(surface, skin)
    grid.tetrahedralize(order=1, nobisect=True, minratio=1.4, mindihedral=12.0, maxvolume=0.18 * flesh_m ** 3)
    flesh, flesh_tets = np.asarray(grid.node, float), np.asarray(grid.elem, np.int64)
    if np.abs(flesh[:len(surface)] - surface).max() > 1e-9:
        raise RuntimeError("the flesh mesh moved its surface nodes")
    flesh_tets, _ = _positive(flesh, flesh_tets)
    # Split adhesion at a flesh vertex between all incident prisms, conserving total area.
    if angle is None:
        surface_id = np.full(len(d), -1, int)
        surface_id[column] = np.arange(len(column))
        ids = np.flatnonzero(surface_id[parent] >= 0)
        bonds = np.c_[surface_id[parent[ids]], ids]
    else:
        bonds = np.c_[np.arange(len(column)), column]
    area = _area(surface, skin) / np.bincount(bonds[:, 0])
    return FruitMesh(rind=nodes, rind_tets=rind_tets, rind_faces=faces, rind_side=side, parent=parent,
                     joins=joins, suture_angle=angle, join_width=width, flesh=flesh, flesh_tets=flesh_tets,
                     flesh_faces=skin, bonds=bonds, bond_area=area[bonds[:, 0]])
