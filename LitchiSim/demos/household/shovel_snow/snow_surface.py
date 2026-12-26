"""Render geometry of the recorded snow particles.

A Wendland density splat and marching cubes give the surface of every frame; particles scattered on their own
are drawn as crumbs and powder. Each vertex also gets its material point (a weighted mean of the neighbouring
particles' frame-0 positions) and how far the snow there has been broken up; both drive the presentation-only
relief and the grain of the snow material.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation
import warp as wp
from warp.geometry import IsoSurfaceMarchingCubes

from litchisim.render.ovrtx.solids import smoothstep, unit

from .contact import ToolSurface
from .relief import chips, noise_np, relief, slab

REACH = 0.034             # radius (m) within which a surface vertex looks for edges
POWDER = 9                # grains of powder around each loose particle


@wp.kernel
def _splat(points: wp.array(dtype=wp.vec3), lo: wp.vec3, inv_voxel: float, h: float, reach: int,
           field: wp.array3d(dtype=float)):
    i = wp.tid()
    p = points[i]
    c = (p - lo) * inv_voxel
    ci, cj, ck = int(c[0]), int(c[1]), int(c[2])
    voxel = 1.0 / inv_voxel
    for a in range(-reach, reach + 1):
        for b in range(-reach, reach + 1):
            for k in range(-reach, reach + 1):
                ii, jj, kk = ci + a, cj + b, ck + k
                if ii < 0 or jj < 0 or kk < 0 or ii >= field.shape[0] or jj >= field.shape[1] or kk >= field.shape[2]:
                    continue
                x = lo + wp.vec3(float(ii), float(jj), float(kk)) * voxel
                q = wp.length_sq(x - p) / (h * h)
                if q < 1.0:
                    w = 1.0 - q
                    wp.atomic_add(field, ii, jj, kk, w * w * w)


@wp.struct
class Surface:
    """What drives the relief at a surface vertex (see ``relief``)."""
    rest: wp.array(dtype=wp.vec3)     # material point: where this snow lay at frame 0
    rough: wp.array(dtype=float)      # 0 skin, 1 broken snow, 2 thrown heap
    cut: wp.array(dtype=float)        # 1 on faces that open the inside of the cover
    edge: wp.array(dtype=float)       # 1 on convex edges
    lift: wp.array(dtype=float)       # 1 once the shovel has carried the snow along
    bulk: wp.array(dtype=float)       # 1 on compact snow, 0 on loose aggregates


@wp.kernel
def _material_point(verts: wp.array(dtype=wp.vec3), normals: wp.array(dtype=wp.vec3), points: wp.array(dtype=wp.vec3),
                    rest: wp.array(dtype=wp.vec3), top: wp.array(dtype=float), grid: wp.uint64, h: float, reach: float,
                    full: float, out: Surface):
    """``top`` is each particle's depth below the undisturbed snow surface at frame 0. Snow exposed from below the
    skin, or whose neighbours no longer lie where they were relative to it, is rough; so is a skin that was lifted."""
    i = wp.tid()
    v = verts[i]
    s = wp.vec3(0.0)
    d = wp.vec3(0.0)
    d2 = float(0.0)
    depth = float(0.0)
    total = float(0.0)
    centre = wp.vec3(0.0)
    count = float(0.0)
    for j in wp.hash_grid_query(grid, v, reach):
        r = points[j] - v
        l2 = wp.length_sq(r)
        if l2 < reach * reach:
            centre += r
            count += 1.0
        q = l2 / (h * h)
        if q < 1.0:
            w = (1.0 - q) * (1.0 - q) * (1.0 - q) + 1.0e-6
            u = rest[j] - points[j]
            s += w * (u + v)
            d += w * u
            d2 += w * wp.dot(u, u)
            depth += w * top[j]
            total += w
    if total <= 0.0:
        out.rest[i] = v
        out.rough[i] = 1.0
        return
    d = d / total
    depth = depth / total
    spread = wp.sqrt(wp.max(d2 / total - wp.dot(d, d), 0.0))
    lift = wp.smoothstep(0.02, 0.12, wp.length(d))
    broken = wp.max(wp.smoothstep(0.005, 0.014, depth), wp.smoothstep(0.003, 0.008, spread))
    out.rest[i] = s / total
    out.rough[i] = wp.max(broken, 0.9 * lift) + wp.max(wp.smoothstep(0.08, 0.15, depth), 0.3 * lift)
    out.cut[i] = wp.smoothstep(0.006, 0.016, depth) * (1.0 - wp.smoothstep(0.07, 0.09, depth))
    out.lift[i] = lift
    # A flat face sees half a ball of snow, centred at 3/8 of its radius; a convex edge less snow, deeper behind it.
    out.bulk[i] = wp.smoothstep(0.10, 0.30, count / full)
    out.edge[i] = out.bulk[i] * wp.smoothstep(0.42, 0.53, -wp.dot(centre, normals[i]) / (wp.max(count, 1.0) * reach))


@wp.kernel
def _density(points: wp.array(dtype=wp.vec3), grid: wp.uint64, h: float, out: wp.array(dtype=float)):
    i = wp.tid()
    total = float(0.0)
    for j in wp.hash_grid_query(grid, points[i], h):
        q = wp.length_sq(points[j] - points[i]) / (h * h)
        if q < 1.0:
            total += (1.0 - q) * (1.0 - q) * (1.0 - q)
    out[i] = total


@wp.func
def _thickness(p: wp.vec3, n: wp.vec3, field: wp.array3d(dtype=float), lo: wp.vec3, voxel: float, level: float) -> float:
    """How thick (m, up to 36 voxels) the snow behind the surface point ``p`` is: the shortest of five rays into it."""
    a = wp.normalize(wp.cross(n, wp.vec3(n[2], n[0], n[1]) + wp.vec3(0.1, 0.2, 0.3)))
    b = wp.cross(n, a)
    least = int(36)
    for ray in range(5):
        side = wp.vec3(0.0)
        if ray > 0:
            side = 0.7 * wp.where(ray < 3, a, b) * wp.where(ray % 2 == 0, 1.0, -1.0)
        step = wp.normalize(side - n)
        for k in range(2, 36):
            x = (p - lo) / voxel + float(k) * step
            ii, jj, kk = int(x[0] + 0.5), int(x[1] + 0.5), int(x[2] + 0.5)
            if ii < 0 or jj < 0 or kk < 0 or ii >= field.shape[0] or jj >= field.shape[1] or kk >= field.shape[2]:
                break
            if field[ii, jj, kk] < level:
                least = wp.min(least, k)
                break
    return float(least) * voxel


@wp.kernel
def _displace(verts: wp.array(dtype=wp.vec3), normals: wp.array(dtype=wp.vec3), at: Surface, depth: wp.array(dtype=float),
              swell: float, clearance: wp.array(dtype=float), field: wp.array3d(dtype=float), lo: wp.vec3, voxel: float,
              level: float, out: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    # The low iso value that fuses loose snow swells compact snow by a known amount. The particle layers also step
    # across the gently sloping skin; put it back where the snow's top was.
    top = depth[i] + swell * at.bulk[i]
    offset = top * (1.0 - wp.smoothstep(0.004, 0.009, wp.abs(top))) - swell * at.bulk[i]
    # Relief larger than the piece that carries it would turn a thin edge inside out and blow a crumb up into a spike.
    thick = _thickness(verts[i], normals[i], field, lo, voxel, level)
    offset += wp.clamp(relief(at.rest[i], at.rough[i], at.cut[i]) + slab(at.rest[i], at.lift[i] * at.bulk[i])
                       - chips(at.rest[i], at.edge[i], at.lift[i]), -0.35 * thick, 0.35 * thick)
    # Relief may never push snow into the blade: it fades out within the clearance to the tool.
    p = verts[i] + wp.min(offset, wp.max(0.5 * (clearance[i] - 0.001), 0.0)) * normals[i]
    out[i] = wp.vec3(p[0], p[1], wp.max(p[2], -0.004))


class SnowSurface:
    """Iso-surface of the particle density on one fixed grid shared by every frame."""

    def __init__(self, rest: np.ndarray, lo, hi, *, spacing: float, voxel: float, h_factor: float, iso: float, depth,
                 device="cuda:0"):
        """``rest``: particle positions at frame 0; ``depth(points)``: how far such a point lies below the snow's top."""
        self.lo, self.voxel, self.spacing = np.asarray(lo, np.float32), voxel, spacing
        self.h = h_factor * spacing
        self.dims = tuple(int(v) for v in np.ceil((np.asarray(hi) - self.lo) / voxel).astype(int) + 1)
        # Interior value of the splat for a lattice of ``spacing``: (1/s^3) * 4 pi h^3 * 16/315.
        self.full = (4.0 * np.pi * self.h ** 3 * 16.0 / 315.0) / spacing ** 3
        self.level = iso * self.full
        # Beyond a flat face the splat falls off as the tail of (1 - x^2)^4: how far out it reaches ``iso``.
        x = np.linspace(0.0, 1.0, 1001)
        tail = np.cumsum(((1.0 - x ** 2) ** 4)[::-1])[::-1]
        self.swell = float(self.h * np.interp(-2.0 * iso, -tail / tail[0], x))
        self.depth, self.device = depth, device
        self.rest = wp.array(rest, dtype=wp.vec3, device=device)
        self.top = wp.array(depth(rest), dtype=float, device=device)
        self.field = wp.zeros(self.dims, dtype=float, device=device)
        self.grid = wp.HashGrid(256, 256, 128, device=device)
        self.mc = IsoSurfaceMarchingCubes(
            *self.dims, lower=wp.vec3(*self.lo),
            upper=wp.vec3(*(self.lo + (np.asarray(self.dims) - 1) * voxel)),
        )

    def __call__(self, points: np.ndarray, tool: ToolSurface, pose):
        """Mesh of ``points`` with the shovel at ``pose``: vertices, faces, normals, material points, roughness."""
        with wp.ScopedDevice(self.device):
            lo, pts = wp.vec3(*self.lo), wp.array(points, dtype=wp.vec3)
            self.field.zero_()
            reach = int(np.ceil(self.h / self.voxel))
            wp.launch(_splat, len(points), inputs=[pts, lo, 1.0 / self.voxel, self.h, reach, self.field])
            # Density inside the shovel, or bleeding through one of its walls, is removed.
            tool.mask(self.field, self.lo, self.voxel, pts, pose, self.h)
            self.mc.surface(self.field, self.level)
            v, f = _weld(self.mc.verts.numpy(), self.mc.indices.numpy().reshape(-1, 3))
            if (v[f[:, 0]] * np.cross(v[f[:, 1]], v[f[:, 2]])).sum() < 0:
                f = f[:, ::-1]
            n = len(v)
            verts, normals = wp.array(v, dtype=wp.vec3), wp.array(vertex_normals(v, f), dtype=wp.vec3)
            at = Surface()
            at.rest = wp.zeros(n, dtype=wp.vec3)
            at.rough, at.cut, at.edge, at.lift, at.bulk = (wp.zeros(n, dtype=float) for _ in range(5))
            self.grid.build(pts, self.h)
            full = 4.0 / 3.0 * np.pi * (REACH / self.spacing) ** 3
            wp.launch(_material_point, n, inputs=[verts, normals, pts, self.rest, self.top, self.grid.id, self.h, REACH,
                                                  full, at])
            rest = at.rest.numpy()
            depth = wp.array(self.depth(rest), dtype=float)
            clearance = wp.array(tool.distances(verts, pose), dtype=float)
            out = wp.empty(n, dtype=wp.vec3)
            wp.launch(_displace, n, inputs=[verts, normals, at, depth, self.swell, clearance, self.field, lo, self.voxel,
                                            self.level, out])
            v = out.numpy()
            return v, f.astype(np.int32), vertex_normals(v, f), rest, at.rough.numpy()

    def looseness(self, points: np.ndarray) -> np.ndarray:
        """1 for particles scattered on their own, 0 for those well inside a coherent surface."""
        with wp.ScopedDevice(self.device):
            pts, out = wp.array(points, dtype=wp.vec3), wp.empty(len(points), dtype=float)
            self.grid.build(pts, self.h)
            wp.launch(_density, len(points), inputs=[pts, self.grid.id, self.h, out])
            return 1.0 - smoothstep((out.numpy() / self.full - 0.22) / 0.22)


CUBE = (np.array([(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) / np.sqrt(3.0),
        np.array([(0, 1, 3), (4, 6, 7), (0, 4, 5), (2, 3, 7), (0, 2, 6), (1, 5, 7),
                  (0, 3, 2), (4, 7, 5), (0, 5, 1), (2, 7, 6), (0, 6, 4), (1, 7, 3)]))
OCTAHEDRON = (np.concatenate((np.eye(3), -np.eye(3))),
              np.array([(0, 1, 2), (1, 3, 2), (3, 4, 2), (4, 0, 2), (1, 0, 5), (3, 1, 5), (4, 3, 5), (0, 4, 5)]))
TETRAHEDRON = (np.array([(1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)]) / np.sqrt(3.0),
               np.array([(0, 1, 2), (0, 3, 1), (0, 2, 3), (1, 3, 2)]))


def crumb_shapes(rest: np.ndarray, ids: np.ndarray, spacing: float, variants: int = 128):
    """Loose particles as broken snow: vertex offsets per particle, merged faces and normals.

    Each particle becomes one angular crumb, a chip and a dusting of powder around it. Most crumbs are fine, a few
    are lumps of many particles' volume, so the mean volume stays close to that of the particles.
    """
    rng = np.random.default_rng(5)
    kind = (ids * 2654435761 % 4294967296) % variants

    def broken(solid, stretch):
        """``variants`` distorted and turned copies of a polyhedron: corners, faces and normals."""
        v, f = solid
        v = v * rng.uniform(0.60, 1.35, (variants, len(v), 1)) * rng.uniform(*stretch, (variants, 1, 3))
        v = np.einsum("nij,nkj->nki", Rotation.random(variants, random_state=rng.integers(1 << 30)).as_matrix(), v)
        return v, f, np.array([vertex_normals(a, f) for a in v])

    pick = np.random.default_rng(7).random((len(rest), 2))[ids]
    clumping = 2.4 * noise_np(rest[ids], 0.0125, 81) + 1.6 * noise_np(rest[ids], 0.037, 82)
    size = np.clip(0.0011 * np.exp(1.1 * (pick[:, 0] - 0.5) + clumping), 0.0004, 0.0034)
    size = np.where(pick[:, 1] > 0.985, 0.0026 + 0.19 * (pick[:, 1] - 0.985), size) * spacing / 0.005
    v, f, n = broken(CUBE, (0.55, 1.25))
    shapes, faces, normals = [v[kind] * size[:, None, None]], [f], [n[kind]]
    for k in range(1 + POWDER):
        solid, radii = (OCTAHEDRON, (0.0006, 0.0014)) if k == 0 else (TETRAHEDRON, (0.0003, 0.0008))
        offset = rng.normal(size=(variants, 1, 3)) * rng.uniform(0.35, 1.15) * spacing
        radius = rng.uniform(*radii, variants).mean()
        v, f, n = broken(solid, (0.6, 1.4))
        faces.append(f + sum(s.shape[1] for s in shapes))
        shapes.append((offset + radius * v)[kind])
        normals.append(n[kind])
    shapes = np.concatenate(shapes, 1)
    faces = np.concatenate(faces) + shapes.shape[1] * np.arange(len(ids))[:, None, None]
    return shapes.astype(np.float32), faces.reshape(-1, 3), np.concatenate(normals, 1).reshape(-1, 3)


def _weld(v, f):
    """Merge the duplicate vertices of a triangle soup."""
    _, first, inverse = np.unique(np.round(v * 2.0e5).astype(np.int64), axis=0, return_index=True, return_inverse=True)
    f = inverse.reshape(-1)[f]
    return v[first], f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]


def grid_triangles(keep):
    """Triangles over the cells of a point grid with any point in ``keep``, and the points they use."""
    k = np.arange(keep.size).reshape(keep.shape)
    quads = np.stack((k[:-1, :-1], k[1:, :-1], k[1:, 1:], k[:-1, 1:]), -1)
    quads = quads[keep[:-1, :-1] | keep[1:, :-1] | keep[1:, 1:] | keep[:-1, 1:]]
    used, f = np.unique(np.concatenate((quads[:, [0, 1, 2]], quads[:, [0, 2, 3]])), return_inverse=True)
    return used, f.reshape(-1, 3)


def vertex_normals(v, f):
    """Area-weighted normals of a mesh whose faces share vertices."""
    area = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    return unit(np.stack([np.bincount(f.ravel(), np.repeat(area[:, c], 3), len(v)) for c in range(3)], 1))
