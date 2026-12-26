"""Render-only solids. A ``Part`` holds points, triangles, normals and texture coordinates in metres.

Points repeat along creases and texture seams, so each point carries one normal and one coordinate.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np
from scipy.sparse import csr_matrix


class Part(NamedTuple):
    v: np.ndarray
    f: np.ndarray
    n: np.ndarray
    uv: np.ndarray

    def moved(self, offset=(0.0, 0.0, 0.0), rotation=None) -> Part:
        """Turn by a 3x3 ``rotation``, then shift."""
        r = np.eye(3) if rotation is None else np.asarray(rotation, float)
        return self._replace(v=self.v @ r.T + np.asarray(offset, float), n=self.n @ r.T)


def merge(parts) -> Part:
    parts = list(parts)
    start = np.cumsum([0] + [len(p[0]) for p in parts[:-1]])
    return Part(np.concatenate([p[0] for p in parts]), np.concatenate([p[1] + k for p, k in zip(parts, start)]),
                np.concatenate([p[2] for p in parts]), np.concatenate([p[3] for p in parts]))


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def grid_faces(rows: int, cols: int) -> np.ndarray:
    """Triangles of a (rows, cols) point grid, counter-clockwise for (column, row) = (x, y)."""
    a = (np.arange(rows - 1)[:, None] * cols + np.arange(cols - 1)).ravel()
    return np.concatenate([np.c_[a, a + 1, a + cols + 1], np.c_[a, a + cols + 1, a + cols]])


def height_field(x, y, z) -> Part:
    """The surface z(y, x) over a rectangular grid, facing +z."""
    xx, yy = np.meshgrid(x, y)
    dy, dx = np.gradient(z, y, x)
    return Part(np.dstack([xx, yy, z]).reshape(-1, 3), grid_faces(len(y), len(x)),
                unit(np.dstack([-dx, -dy, np.ones_like(z)])).reshape(-1, 3), np.c_[xx.ravel(), yy.ravel()])


def rounded_box(size, centre=(0.0, 0.0, 0.0), radius=0.002, steps=2) -> Part:
    """A box with rolled edges, so every edge catches a highlight."""
    half = np.asarray(size, float) / 2
    r = min(radius, 0.999 * half.min())
    turn = np.tan(np.linspace(np.pi / 4, 0, steps + 1))
    side, slope = np.r_[-np.ones(steps + 1), np.ones(steps + 1)], np.r_[-turn, turn[::-1]]
    parts = []
    for axis in range(3):
        a, b = (axis + 1) % 3, (axis + 2) % 3
        for sign in (-1, 1):
            n, core = np.zeros((2, len(side), len(side), 3))
            n[..., axis], n[..., a], n[..., b] = sign, slope[:, None], slope[None]
            core[..., axis], core[..., a], core[..., b] = sign * half[axis], side[:, None] * half[a], side[None] * half[b]
            n = unit(n)
            p = (core - np.sign(core) * r + r * n).reshape(-1, 3)
            uv = p[:, [a, b]] if half[a] >= half[b] else p[:, [b, a]]   # the long side runs along the first texture axis
            f = grid_faces(len(side), len(side))
            # Offsets keep neighbouring faces from showing the same patch of a texture.
            parts.append(Part(p, f if sign < 0 else f[:, ::-1], n.reshape(-1, 3), uv + [axis * 0.37, sign * 0.21]))
    return merge(parts).moved(centre)


def lathe(profile, sections=96, crease=40.0) -> Part:
    """Revolve an (r, z) outline about z; the surface faces right of the direction of travel.

    Corners sharper than ``crease`` degrees stay sharp.
    """
    profile = np.asarray(profile, float)
    profile = profile[np.r_[True, np.linalg.norm(np.diff(profile, axis=0), axis=1) > 1e-9]]
    step = np.diff(profile, axis=0)
    flat = unit(np.c_[step[:, 1], -step[:, 0]])
    length = np.r_[0.0, np.cumsum(np.linalg.norm(step, axis=1))]
    angle = np.linspace(0, 2 * np.pi, sections + 1)

    def revolve(rz):
        return np.dstack([np.outer(rz[:, 0], np.cos(angle)), np.outer(rz[:, 0], np.sin(angle)),
                          np.repeat(rz[:, 1:], sections + 1, 1)]).reshape(-1, 3)

    sharp = (flat[1:] * flat[:-1]).sum(1) <= np.cos(np.radians(crease))
    parts = []
    for run in np.split(np.arange(len(step)), np.flatnonzero(sharp) + 1):
        rows, m = np.r_[run, run[-1] + 1], flat[run]
        n = unit(np.vstack([m[:1], m[:-1] + m[1:], m[-1:]]))
        uv = np.dstack(np.broadcast_arrays(angle[None] * profile[:, 0].max(), length[rows, None]))
        parts.append(Part(revolve(profile[rows]), grid_faces(len(rows), sections + 1), revolve(n), uv.reshape(-1, 2)))
    return merge(parts)


def tube(path, radius, sections=12, closed=False) -> Part:
    """A round cable along a polyline with one radius or one per point, and flat ends unless ``closed``."""
    path = np.asarray(path, float)
    if closed:
        path = np.vstack([path, path[:1]])
    radius = np.broadcast_to(radius, len(path))
    t = np.gradient(path, axis=0)
    if closed:
        t[0] = t[-1] = path[1] - path[-2]
    t = unit(t)
    x = [unit(np.cross(t[0], np.eye(3)[np.argmin(abs(t[0]))]))]
    for d in t[1:]:
        x.append(unit(x[-1] - d * (d @ x[-1])))
    x = np.asarray(x)
    angle = np.linspace(0, 2 * np.pi, sections + 1)
    n = x[:, None] * np.cos(angle)[:, None] + np.cross(t, x)[:, None] * np.sin(angle)[:, None]
    v = path[:, None] + radius[:, None, None] * n
    length = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    uv = np.dstack(np.broadcast_arrays(length[:, None], angle[None] * radius.mean()))
    parts = [Part(v.reshape(-1, 3), grid_faces(len(path), sections + 1), n.reshape(-1, 3), uv.reshape(-1, 2))]
    if not closed:
        fan = np.c_[np.zeros(sections, int), np.arange(sections) + 1, np.arange(sections) + 2]
        for i, d, f in ((0, -t[0], fan[:, ::-1]), (-1, t[-1], fan)):
            parts.append(Part(np.vstack([path[i], v[i]]), f, np.tile(d, (sections + 2, 1)), np.zeros((sections + 2, 2))))
    return merge(parts)


def crease_normals(v, f, angle=35.0, weld=1e-6) -> np.ndarray:
    """Area-weighted normals (triangles, 3, 3) of every corner, smooth across edges that turn by less than ``angle``."""
    v, f = np.asarray(v, float), np.asarray(f)
    _, point = np.unique(np.round(v / weld).astype(np.int64), axis=0, return_inverse=True)
    area = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    flat = unit(area)
    corner = np.arange(f.size)
    member = csr_matrix((np.ones(f.size), (corner, point.ravel()[f].ravel())), shape=(f.size, len(v)))
    pairs = (member @ member.T).tocoo()                         # corners that share a welded point
    here, other = pairs.row, pairs.col // 3
    near = (flat[here // 3] * flat[other]).sum(1) > np.cos(np.radians(angle))
    total = np.stack([np.bincount(here[near], area[other[near], k], f.size) for k in range(3)], 1)
    normals = np.where(np.linalg.norm(total, axis=1, keepdims=True) > 0, unit(total * 1e6), flat[corner // 3])
    return normals.reshape(-1, 3, 3)


def box_uv(v, n) -> np.ndarray:
    """Project each point along the dominant axis of its normal, in metres."""
    return np.take_along_axis(v, np.array([[1, 2], [0, 2], [0, 1]])[np.abs(n).argmax(1)], 1)


def creased(v, f, angle=35.0, weld=1e-6) -> Part:
    """Any triangle mesh with split corners, crease normals and box-projected coordinates."""
    v, f = np.asarray(v, float), np.asarray(f)
    f = f[np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1) > 1e-14]  # CAD slivers
    n, p = crease_normals(v, f, angle, weld).reshape(-1, 3), v[f].reshape(-1, 3)
    return Part(p, np.arange(len(p)).reshape(-1, 3), n, box_uv(p, n))
