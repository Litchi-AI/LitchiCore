"""A connected ceramic midsurface, mass properties and collision hulls in millimetres."""

import itertools
from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import ConvexHull

AXES = np.array([61.0, 74.0, 56.0])
WALL = 2.3
MID = AXES - WALL / 2
DENSITY = 2150.0
MM = 1e-3


def unit(x):
    return x / np.maximum(1.0e-14, np.linalg.norm(x, axis=-1, keepdims=True))


def ornaments():
    for x, y in itertools.product((-28, 28), (-33, 33)):
        yield "foot", [x, y, -58], [13.0, 13.0, 14.0], 7.2
    yield "snout", [0, -74, -3], [21.0, 11.0, 14.0], 8.2
    for side in (-1, 1):
        yield "ear", [side * 29, -36, 42], [10.0, 9.0, 16.0], 4.2


FEATURES = tuple(ornaments())


def incidence(faces):
    """A shared segment is internal. Single-use segments are exposed walls."""
    edges = {}
    links = []
    for i, f in enumerate(faces):
        keys = [tuple(x) for x in np.rint(1.0e6 * f).astype(np.int64)]
        for k, b in enumerate(keys):
            a = keys[k - 1]
            if (b, a) in edges:
                j, *_ = edges.pop((b, a))
                links.append((j, i))
            else:
                edges[a, b] = (i, f[k - 1], f[k])
    return links, edges.values()


def components(faces):
    links, _ = incidence(faces)
    if not links:
        return [[f] for f in faces]
    a, b = np.array(links).T
    graph = coo_matrix((np.ones(len(a)), (a, b)), shape=(len(faces), len(faces)))
    n, tags = connected_components(graph, directed=False)
    return [[faces[k] for k in np.flatnonzero(tags == i)] for i in range(n)]


@dataclass
class Piece:
    """Faces are quadrature and contact geometry, with no inter-face bonds."""

    faces: list
    trim: tuple = ()

    def __post_init__(self):
        tris = np.array(
            [[f[0], f[k - 1], f[k]] for f in self.faces for k in range(2, len(f))]
        )
        a, b, c = tris.transpose(1, 0, 2)
        area = np.linalg.norm(np.cross(b - a, c - a), axis=1) * 0.5
        self.area = float(area.sum())
        # Integrate first and second moments of each triangular lamina.
        dm = area * (DENSITY * WALL * MM**3)
        total = dm.sum()
        sums = tris.sum(1)
        moment = dm @ sums / 3
        second = (
            np.einsum("i,inj,ink->jk", dm, tris, tris) + (sums.T * dm) @ sums
        ) / 12
        for j in self.trim:
            _, p, r, grams = FEATURES[j]
            mass = grams * MM
            total += mass
            moment += mass * np.array(p)
            second += mass * (np.outer(p, p) + np.diag(np.square(r) / 5))
        self.mass = float(total)
        self.com = moment / total
        centre = second - total * np.outer(self.com, self.com)
        self.inertia = (np.eye(3) * np.trace(centre) - centre) * MM**2
        self.vertices = np.unique(np.vstack(self.faces).round(9), axis=0)

    def record(self):
        return {"faces": [p.tolist() for p in self.faces], "trim": list(self.trim)}

    def hulls(self):
        for f in self.faces:
            # The two parallel skins are cut at the same interpolated coordinates.
            # Sub-resolution slivers still contribute to mass and visible geometry.
            if len(f) < 3:
                continue
            v = f - f.mean(0)
            if np.linalg.norm(np.cross(v, np.roll(v, 1, axis=0)).sum(0)) < 0.16:
                continue
            mid = f - 0.042 * unit(v)
            yield np.vstack([mid * AXES / MID, mid * (AXES - WALL) / MID])


def intact():
    """One free hollow vessel with an open coin slot, independent of seed."""
    k = np.arange(148)
    z = 1.0 - 2 * (k + 0.5) / len(k)
    phi = np.pi * (3.0 - np.sqrt(5.0)) * k
    r = np.sqrt(1 - z * z)
    ray = np.c_[r * np.cos(phi), r * np.sin(phi), z]
    ray = ray[(z < 0.9) | (abs(ray[:, 1]) > 0.22)]
    slot = (
        np.array([[x, y, 0.0] for x in [-12.0, 0.0, 12.0] for y in [-2.35, 2.35]]) / MID
    )
    slot[:, 2] = np.sqrt(1.0 - np.sum(slot**2, axis=1))
    v = np.vstack([slot, ray]) * MID
    hull = ConvexHull(v)
    faces = []
    for ids, eq in zip(hull.simplices, hull.equations, strict=True):
        if max(ids) < len(slot):
            continue
        p = v[ids]
        if np.cross(p[1] - p[0], p[2] - p[0]) @ eq[:3] < 0:
            p = p[::-1]
        faces.append(p)
    return Piece(faces, tuple(range(len(FEATURES))))


def relief(p, r):
    """Only the part of a moulding proud of the outer tangent can collide."""
    a = np.arange(16) * np.pi / 8
    phi = np.linspace(0, np.pi, 11)
    v = (
        np.vstack(
            [
                np.c_[
                    np.sin(t) * np.cos(a),
                    np.sin(t) * np.sin(a),
                    np.full_like(a, np.cos(t)),
                ]
                for t in phi
            ]
        )
        * r
        + p
    )
    direction = unit(p / AXES)
    return v[(v / AXES) @ direction > 1.002]
