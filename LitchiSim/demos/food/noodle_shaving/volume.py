"""Online cuts on a volumetric lattice with persistent material interfaces."""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


HEX = np.array([(i & 1, (i >> 1) & 1, (i >> 2) & 1) for i in range(8)])
TETS = np.array([[0, 1, 3, 7], [0, 3, 2, 7], [0, 2, 6, 7],
                 [0, 6, 4, 7], [0, 4, 5, 7], [0, 5, 1, 7]])
QUADS = np.array([[[0, 2, 6, 4], [1, 3, 7, 5]], [[0, 1, 5, 4], [2, 3, 7, 6]],
                  [[0, 1, 3, 2], [4, 5, 7, 6]]])


@dataclass(frozen=True)
class Topology:
    corners: np.ndarray
    source_corners: np.ndarray


def determinants(q):
    return np.linalg.det(q[:, 1:] - q[:, :1])


class CutGrid:
    def __init__(self, points, shape):
        self.points = np.asarray(points, dtype=np.float32).reshape(-1, 3)
        self.shape = tuple(shape)
        grid = np.arange(np.prod(np.array(shape)+1)).reshape(np.array(shape)+1)
        cell = np.indices(shape).reshape(3, -1).T
        corner_indices = cell[:, None, :] + HEX[None, :, :]
        self.material_corners = grid[tuple(corner_indices.transpose(2, 0, 1))]
        rest = self.points[self.material_corners].reshape(-1, 3)
        self.rest_corners = rest
        corners = np.arange(self.material_corners.size).reshape(-1, 8)
        self.tet_corners = corners[:, TETS].reshape(-1, 4)
        sign = determinants(rest[self.tet_corners]) < 0
        self.tet_corners[sign, 1:3] = self.tet_corners[sign, 2:0:-1]
        self.rest_det = determinants(rest[self.tet_corners])
        if np.min(self.rest_det) <= 0:
            raise ValueError('dough lattice contains a degenerate tetrahedron')
        self.cell_volume = self.rest_det.reshape(-1, 6).sum(axis=1)/6

        exterior, adjacency, pairs = [], [], []
        for axis in range(3):
            low, high = QUADS[axis]
            exterior.extend((corners[cell[:, axis] == 0][:, low],
                             corners[cell[:, axis] == shape[axis]-1][:, high]))
            left = np.flatnonzero(cell[:, axis] < shape[axis]-1)
            right = left + int(np.prod(shape[axis+1:]))
            adjacency.append(np.column_stack((left, right)))
            paired = np.stack((corners[left][:, high], corners[right][:, low]), axis=2)
            pairs.append(paired)
        self.adjacency = np.vstack(adjacency)
        self.paired_corners = np.vstack(pairs)
        self.interior = np.stack((self.paired_corners[:, :, 0], self.paired_corners[:, :, 1]), axis=1)
        self.exterior = self.triangles(np.vstack(exterior))
        self.broken = np.zeros(len(self.adjacency), dtype=bool)

    def triangles(self, quads):
        quads = quads.reshape(-1, 4)
        xyz = self.rest_corners[quads]
        owner = self.rest_corners.reshape(-1, 8, 3)[quads[:, 0]//8].mean(axis=1)
        normal = np.cross(xyz[:, 1]-xyz[:, 0], xyz[:, 2]-xyz[:, 0])
        reverse = (normal*(xyz.mean(axis=1)-owner)).sum(axis=1) < 0
        quads = quads.copy()
        quads[reverse] = quads[reverse, ::-1][:, [3, 0, 1, 2]]
        return quads[:, [[0, 1, 2], [0, 2, 3]]].reshape(-1, 3)

    def topology(self):
        a, b = self.paired_corners[~self.broken].reshape(-1, 2).T
        count = len(self.rest_corners)
        graph = coo_matrix((np.ones(len(a), dtype=np.int8), (a, b)), shape=(count, count))
        nodes, labels = connected_components(graph, directed=False)
        source = np.full(nodes, count, dtype=np.int32)
        np.minimum.at(source, labels, np.arange(count, dtype=np.int32))
        return Topology(labels, source)

    def components(self):
        a, b = self.adjacency[~self.broken].T
        count = len(self.material_corners)
        graph = coo_matrix((np.ones(len(a), dtype=np.int8), (a, b)), shape=(count, count))
        return connected_components(graph, directed=False)[1]

    def contact_quads(self, topology):
        quads = self.interior[self.broken]
        nodes = topology.corners[quads]
        split = (nodes[:, 0] != nodes[:, 1]).any(axis=1)
        quads, nodes = quads[split], nodes[split]
        a = self.rest_corners[quads[:, 0]]
        normals = np.cross(a[:, 1]-a[:, 0], a[:, 2]-a[:, 0])
        target = self.rest_corners.reshape(-1, 8, 3)[quads[:, 1, 0]//8].mean(axis=1)
        signs = np.sign((normals*(target-a.mean(axis=1))).sum(axis=1))
        return nodes, signs, normals*signs[:, None]

    def crossed_faces(self, corner_positions, previous_edge, current_edge):
        centres = corner_positions.reshape(-1, 8, 3).mean(axis=1)
        pairs = self.adjacency[~self.broken]
        a, b = centres[pairs].transpose(1, 0, 2)
        triangle = np.stack((previous_edge[:-1], previous_edge[1:], current_edge[1:],
                            previous_edge[:-1], current_edge[1:], current_edge[:-1]), axis=1).reshape(-1, 3, 3)
        lower, upper = triangle.min(axis=(0, 1))-1e-6, triangle.max(axis=(0, 1))+1e-6
        candidates = ((np.maximum(a, b) >= lower) & (np.minimum(a, b) <= upper)).all(axis=1)
        a, b = a[candidates], b[candidates]
        return np.flatnonzero(~self.broken)[candidates][segment_hits(a, b, triangle)]


def segment_hits(a, b, triangles):
    """Intersect finite dual segments with finite triangles of the edge sweep."""
    p, q, r = triangles.transpose(1, 0, 2)
    e1, e2 = q-p, r-p
    direction = (b-a)[:, None, :]
    h = np.cross(direction, e2)
    det = (e1*h).sum(axis=2)
    valid = abs(det) > 1e-12
    inverse = np.divide(1, det, out=np.zeros_like(det), where=valid)
    s = a[:, None, :]-p
    u = (s*h).sum(axis=2)*inverse
    cross = np.cross(s, e1)
    v = (direction*cross).sum(axis=2)*inverse
    t = (e2*cross).sum(axis=2)*inverse
    eps = 1e-6
    return np.any(valid & (u >= -eps) & (v >= -eps) & (u+v <= 1+eps) & (t >= -eps) & (t <= 1+eps), axis=1)


def stock_grid(dough, cells, depth):
    nx, ny = cells
    depth = np.asarray(depth)
    x, side, h = np.meshgrid(np.linspace(-dough.length/2, dough.length/2, nx+1),
                             np.linspace(-1, 1, ny+1), depth, indexing='ij')
    y = .985*side*dough.width_at(x)
    bottom = dough.height*.10*side**8
    top = dough.top(x, y)
    z = top*(1-h)+bottom*h
    return CutGrid(dough.world(np.stack((x, y, z), axis=-1)), (nx, ny, len(depth)-1))
