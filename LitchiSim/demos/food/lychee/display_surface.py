"""Presentation geometry of the solved fruit: a detailed rind cut where the solver's rind came apart, and the flesh.

The solver carries the rind's outer and inner surface and the flesh's surface as coarse triangles. Every display point
follows a smooth blend of the motions of the triangles near it, on its own side of the crack, so the two lips meet at
rest and open by the solved amount. Nothing here moves the fruit on its own.
"""
from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix, identity
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
import trimesh

from litchisim.render.ovrtx.solids import smoothstep, unit

from .skin import RADIUS, cube_uv, sample, wave_noise

WALL_ROWS = 5               # rows of faces through the torn thickness
LEVEL = 6                   # subdivisions of the display sphere: edges of about 0.3 mm
FURROW = .00038             # how far the furrows lie below the solved outer surface; the tubercles stand up to 0.9 mm above it
OPEN = .00006               # copies of a node further apart than this belong to a crack


def vertex_normals(points, faces):
    tri = points[faces]
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    total = np.stack([np.bincount(faces.ravel(), np.repeat(normal[:, k], 3), len(points)) for k in range(3)], 1)
    return total / np.maximum(np.linalg.norm(total, axis=1, keepdims=True), 1e-20)


def line_graph(pairs, count):
    """Symmetric 0/1 adjacency of ``count`` vertices joined by ``pairs``."""
    i, j = pairs.T
    graph = coo_matrix((np.ones(2 * len(i)), (np.r_[i, j], np.r_[j, i])), shape=(count, count)).tocsr()
    graph.data[:] = 1.
    return graph


def relax_line(vertices, chain, normals, rounds=5):
    """Straighten the zigzag of the cut mostly within the surface; crack ends and junctions stay."""
    graph = line_graph(chain, len(vertices))
    inside = np.asarray(graph.sum(1)).ravel() == 2
    n, vertices = normals[inside], vertices.copy()
    for _ in range(rounds):
        step = .5 * ((graph @ vertices)[inside] / 2 - vertices[inside])
        vertices[inside] += step - .8 * (step * n).sum(1, keepdims=True) * n
    return vertices


def interior_edges(faces):
    """Corner numbers (3 * face + k, the edge from corner k to k + 1) of the two sides of every interior edge."""
    edges = np.sort(faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
    order = np.lexsort(edges.T[::-1])
    same = (edges[order][1:] == edges[order][:-1]).all(1)
    return order[:-1][same], order[1:][same]


def next_corner(corner):
    return corner - corner % 3 + (corner % 3 + 1) % 3


def joined_corners(faces, first, second):
    """Label per corner; corners of one vertex share it when surviving edges ``first``/``second`` connect them."""
    vertex = faces.ravel()
    a, b = np.r_[first, next_corner(first)], np.r_[second, next_corner(second)]
    swap = np.tile(vertex[first] != vertex[second], 2)          # neighbours normally run along their edge in opposite directions
    b = np.where(swap, np.r_[next_corner(second), second], b)
    graph = coo_matrix((np.ones(len(a)), (a, b)), shape=(faces.size, faces.size))
    return connected_components(graph, directed=False)[1].reshape(-1, 3)


def face_of(directions, corners):
    """The solver triangle, seen as a cone about the fruit's centre, that holds each direction."""
    inverse = np.linalg.inv(corners.transpose(0, 2, 1))
    near = cKDTree(unit(corners.mean(1))).query(directions, k=12, workers=-1)[1]
    weight = np.einsum('pkij,pj->pki', inverse[near], directions)
    best = (weight / np.abs(weight).sum(-1, keepdims=True)).min(-1).argmax(1)
    return near[np.arange(len(near)), best]


class Carrier:
    """Moves display points with the solver triangles listed for them, weighted by distance."""

    def __init__(self, rest, faces, points, vertex, face, spread=1.):
        corners = rest[faces]
        width = np.linalg.norm(corners[:, 1] - corners[:, 0], axis=1).mean()
        distance = np.linalg.norm(points[vertex] - corners.mean(1)[face], axis=1)
        weight = np.exp(-(distance / (spread * width)) ** 2) + 1e-12
        weight /= np.bincount(vertex, weight)[vertex]
        self._faces, self._blend = faces, csr_matrix((weight, (vertex, face)), shape=(len(points), len(faces)))
        frame, self._centre = self._frames(corners)
        self._inverse = np.linalg.inv(frame)

    @staticmethod
    def _frames(corners):
        """Two edges and the normal (columns), and the centre, of every triangle."""
        a, b = corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]
        return np.stack([a, b, .001 * unit(np.cross(a, b))], axis=2), corners.mean(1)

    def move(self, nodes, rest):
        """The display points ``rest`` carried to the solved ``nodes``, and the linear part of each point's motion."""
        frame, centre = self._frames(np.asarray(nodes, float)[self._faces])
        turn = frame @ self._inverse
        shift = centre - np.einsum('fij,fj->fi', turn, self._centre)
        turn = (self._blend @ turn.reshape(-1, 9)).reshape(-1, 3, 3)
        return np.einsum('vij,vj->vi', turn, rest) + self._blend @ shift, turn


def smooth_radius(rest, width=.16):
    """Radius of a star-shaped solver surface as a smooth function of direction."""
    radius = np.linalg.norm(rest, axis=1)
    knot = rest / radius[:, None]

    def at(directions):
        result = np.empty(len(directions))
        for start in range(0, len(directions), 4096):
            weight = np.exp((directions[start:start + 4096] @ knot.T - 1) * 2 / width ** 2)
            result[start:start + 4096] = weight @ radius / weight.sum(1)
        return result
    return at


def opened_edges(faces, parent, frames):
    """Pairs of triangles that were neighbours before the rupture and whose copies of a shared node part in ``frames``."""
    first, second = interior_edges(parent[faces])
    other = next_corner(second)
    swap = parent[faces].ravel()[first] != parent[faces].ravel()[second]
    ends = (first, np.where(swap, other, second)), (next_corner(first), np.where(swap, second, other))
    node, apart = faces.ravel(), np.zeros(len(first))
    for x in frames:
        for a, b in ends:
            split = node[a] != node[b]
            apart[split] = np.maximum(apart[split], np.linalg.norm(x[node[a[split]]] - x[node[b[split]]], axis=1))
    return np.stack([first // 3, second // 3], 1)[apart > OPEN]


class CutRind:
    """The detailed rind, split along the solver's crack.

    ``rest``: the outer nodes at rest, the inner ones lie ``thickness`` below them; ``frames``: the outer nodes in some
    solved states, the last one included.
    """

    def __init__(self, rest, thickness, faces, parent, frames, relief, breaks=None):
        welded = parent[faces]
        sphere = trimesh.creation.icosphere(subdivisions=LEVEL)
        d, tri = np.asarray(sphere.vertices), np.asarray(sphere.faces)
        # The crack line wanders inside the solver triangles beside it, so their mesh does not show.
        middle = unit(d[tri].mean(1))
        wander = .00024 * wave_noise(middle, .0023 / RADIUS, 3, 3) + .00013 * wave_noise(middle, .0009 / RADIUS, 4, 3)
        owner = face_of(unit(middle + wander / RADIUS), rest[faces])
        first, second = interior_edges(tri)
        # Recover openings from separated nodes only for older single-suture recordings.
        broken = opened_edges(faces, parent, frames) if breaks is None else breaks[0]
        severed, reach = self._sever(welded, owner[first // 3], owner[second // 3], broken)
        label = joined_corners(tri, first[~severed], second[~severed])
        lips = np.r_[first[severed], second[severed]]
        if len(lips):
            d = unit(relax_line(d, np.stack([tri.ravel()[lips], tri.ravel()[next_corner(lips)]], 1), d))
        _, start = np.unique(label, return_index=True)
        self.faces, self.uv = label, cube_uv(d[tri])
        self.weld = tri.ravel()[start]                          # vertex before the cut
        d = d[self.weld]
        base = smooth_radius(rest)(d)
        self.rest_outer = d * (base - FURROW + sample(relief, d))[:, None]
        self.rest_inner = d * (base - thickness)[:, None]
        side = np.empty(len(start), int)
        side[label.ravel()] = np.repeat(owner, 3)               # the solver triangle of one face around each vertex
        near = reach[side].nonzero()
        self._outer = Carrier(rest, faces, d * base[:, None], *near)
        self._inner = Carrier(rest * (1 - thickness / np.linalg.norm(rest, axis=1, keepdims=True)), faces, self.rest_inner, *near)
        self._build_lips(lips)
        self._release = None
        if breaks is not None and len(lips):
            # The detailed mesh has fixed topology for USD. Keep a torn lip welded until
            # its solver interface actually fails, including at branches and at crack tips.
            keys = np.sort(broken, axis=1) @ [len(faces), 1]
            times = dict(zip(keys, breaks[1]))
            cut = np.sort(np.stack((owner[first[severed] // 3], owner[second[severed] // 3]), 1), axis=1)
            release = np.array([times.get(key, np.inf) for key in cut @ [len(faces), 1]])
            # A fine edge can cross a vertex between non-neighbours. Associate those
            # few edges with the nearest failed wall, in undeformed material coordinates.
            missing = ~np.isfinite(release)
            if missing.any():
                centres = rest[faces].mean(axis=1)
                near = cKDTree(centres[broken].mean(axis=1)).query(centres[cut[missing]].mean(axis=1))[1]
                release[missing] = breaks[1][near]
            at = np.full(len(d), np.inf)
            np.minimum.at(at, self.faces.ravel()[lips], np.tile(release, 2))
            np.minimum.at(at, self.faces.ravel()[next_corner(lips)], np.tile(release, 2))
            self._release = at[self._line]

    @staticmethod
    def _sever(welded, a, b, broken):
        """Whether the crack parts the triangles ``a`` and ``b``, and all triangles within three steps on one side of it."""
        count = len(welded)
        first, second = interior_edges(welded)
        pairs, broken = np.sort(np.stack([first // 3, second // 3], 1), axis=1), np.sort(broken, axis=1)
        intact = ~np.isin(pairs @ [count, 1], broken @ [count, 1])
        corner = joined_corners(welded, first[intact], second[intact])
        step = line_graph(pairs[intact], count) + identity(count, format='csr')
        joined = (corner[a][:, :, None] == corner[b][:, None]).any((1, 2))
        cut = np.isin(np.sort(np.stack([a, b], 1), axis=1) @ [count, 1], broken @ [count, 1])
        return (a != b) & (cut | ~joined), step @ step @ step

    def _build_lips(self, lips):
        """Faces through the thickness behind every lip; texture runs along the lip and through the rind."""
        ends = self.faces.ravel()[np.stack([lips, next_corner(lips)])].astype(int)
        line, index = np.unique(ends, return_inverse=True)
        a, b = index.reshape(2, -1)
        n, self._line = len(line), line
        rows = [np.concatenate([np.stack([b, a, a + n], 1), np.stack([b, a + n, b + n], 1)]) + r * n for r in range(WALL_ROWS)]
        self.wall_faces = np.concatenate(rows) if n else np.zeros((0, 3), int)
        at = self.rest_outer[line]
        # Away from the rind, in its surface: where the torn membrane sticks out beyond the skin.
        out = np.cross(at[b] - at[a], unit(at[a]))
        self._away = unit(np.stack([np.bincount(np.r_[a, b], np.r_[out[:, k], out[:, k]], n) for k in range(3)], 1))
        wide, fine, rare = (wave_noise(at, w, 8 + k)[:, 0] for k, w in enumerate((.0016, .0005, .0034)))
        shred = np.clip(.00012 + .00010 * wide + .00008 * fine, 0, None)
        self._fringe = shred + .0009 * np.clip(rare - .75, 0, 1) * np.clip(.7 + .5 * fine, 0, 1.2)      # with a few long tatters
        depth = np.linspace(0, 1, WALL_ROWS + 1)
        self.wall_uv = np.stack([np.tile((at[:, 1] - at[:, 2]) / .016, WALL_ROWS + 1), np.repeat(1 - depth, n)], 1)
        self._depth = np.repeat(depth, n)[:, None]
        ragged = wave_noise(np.concatenate([at * (1 - .02 * r) for r in range(WALL_ROWS + 1)]), .0006, 10)
        self._relief = .00006 * ragged * np.sin(np.pi * self._depth)
        self.wall_source = np.tile(line, WALL_ROWS + 1)
        self._beside, self._lip, self._follow = np.zeros(0, int), np.zeros(0, int), np.zeros((0, 1))
        if not n:
            return
        # The skin beside the line, with the nearest lip vertex of its own side: it follows when the lips are pressed shut.
        far, lip = cKDTree(at).query(self.rest_outer, k=8, distance_upper_bound=.0012)
        lip[lip == n] = 0
        own = np.einsum('vkj,vkj->vk', self.rest_outer[:, None] - at[lip], self._away[lip]) < 0
        pick = np.where(own, far, np.inf).argmin(1)
        every = np.arange(len(pick))
        follow, lip = np.where(own, np.exp(-(far / .0005) ** 2), 0)[every, pick], lip[every, pick]
        follow[line], lip[line] = 1, np.arange(n)
        self._beside = np.flatnonzero(follow > .01)
        self._lip, self._follow = lip[self._beside], follow[self._beside, None]

    def _apart(self, points, away):
        """Offset of every lip vertex from the mean of its copies, and how far that opens the tear; negative if they overlap."""
        weld = self.weld[self._line]
        count = np.maximum(np.bincount(weld, minlength=self.weld.max() + 1), 1)
        mean = np.stack([np.bincount(weld, points[:, k], len(count)) for k in range(3)], 1) / count[:, None]
        offset = points - mean[weld]
        return offset, -(offset * away).sum(1)

    def evaluate(self, outside, inside, time=None):
        """(name, points, faces, texture coordinates, normals) of skin, membrane and torn edge for the solved nodes."""
        inner, _ = self._inner.move(inside, self.rest_inner)
        outer, turn = self._outer.move(outside, self.rest_outer)
        line = self._line
        away = np.einsum('vij,vj->vi', turn[line], self._away)
        # Squeezed lips overlap by a few tenths of a millimetre before they part. They are drawn as one skin, with nothing
        # showing between them.
        offset, opening = self._apart(outer[line], away)
        gap = np.linalg.norm(offset, axis=1)
        shut = 1 - smoothstep(np.maximum(opening / (2 * OPEN), gap / .0004 - 1))[:, None]
        if self._release is not None:
            shut[time < self._release] = 1
        outer[self._beside] -= (shut * offset)[self._lip] * self._follow
        gap *= 1 - shut[:, 0]
        inner[line] += away * np.minimum(self._fringe, .4 * gap)[:, None]
        normals = vertex_normals(outer, self.faces)
        # While the lips still touch, the skin is one surface.
        weight = np.exp(-(gap / OPEN) ** 2)[:, None] * normals[line]
        weld = self.weld[line]
        total = np.stack([np.bincount(weld, weight[:, k], self.weld.max() + 1) for k in range(3)], 1)
        normals[line] = unit(normals[line] + total[weld] - weight)
        flipped = self.faces[:, ::-1]
        depth = self._depth.reshape(WALL_ROWS + 1, -1, 1)
        depth = depth + (1 - depth) * shut
        wall = (outer[line] * (1 - depth) + inner[line] * depth).reshape(-1, 3)
        if len(wall):
            rough = self._relief * np.minimum(1, np.tile(gap, WALL_ROWS + 1) / .0003)[:, None]
            wall = wall + rough * vertex_normals(wall, self.wall_faces)
        return (('Skin', outer, self.faces, self.uv, normals),
                ('Membrane', inner, flipped, self.uv[:, ::-1], vertex_normals(inner, flipped)),
                ('Tear', wall, self.wall_faces, self.wall_uv, vertex_normals(wall, self.wall_faces)))


class Flesh:
    """The flesh, smooth between the solver's nodes, with a relief that only goes below the solved surface."""

    def __init__(self, rest, faces, relief):
        sphere = trimesh.creation.icosphere(subdivisions=LEVEL)
        d = np.asarray(sphere.vertices)
        self.faces, self.uv = np.asarray(sphere.faces), cube_uv(d[np.asarray(sphere.faces)])
        self.rest = d * (smooth_radius(rest, .2)(d) + sample(relief, d))[:, None]
        near = cKDTree(rest[faces].mean(1)).query(self.rest, k=48, workers=-1)[1]
        self._carrier = Carrier(rest, faces, self.rest, np.repeat(np.arange(len(d)), near.shape[1]), near.ravel(), 1.8)

    def evaluate(self, nodes):
        points, _ = self._carrier.move(nodes, self.rest)
        return 'Aril', points, self.faces, self.uv, vertex_normals(points, self.faces)
