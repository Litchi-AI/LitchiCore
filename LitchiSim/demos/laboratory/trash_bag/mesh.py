"""Triangle-mesh helpers (numpy): edges and boundary, Loop subdivision, area-weighted vertex normals."""

import numpy as np


def edges(tri, slots=False):
    """Unique edges (E, 2) with i < j; ``slots`` also returns each triangle's edge ids (T, 3) for its edges
    (0, 1), (1, 2), (2, 0)."""
    tri = np.asarray(tri, np.int64)
    e = np.sort(tri[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
    unique, inverse = np.unique(e, axis=0, return_inverse=True)
    return (unique, inverse.reshape(-1, 3)) if slots else unique


def boundary_vertices(tri):
    """Vertices on an edge of only one triangle."""
    unique, slots = edges(tri, slots=True)
    return np.unique(unique[np.bincount(slots.ravel(), minlength=len(unique)) == 1])


def interior_edges(tri):
    """Interior edges with their two opposite vertices: (E, 4) = a, b, c (in one triangle), d (in the other)."""
    tri = np.asarray(tri, np.int64)
    e = np.concatenate([tri[:, [0, 1, 2]], tri[:, [1, 2, 0]], tri[:, [2, 0, 1]]])  # (a, b, opposite)
    key = np.sort(e[:, :2], axis=1)
    order = np.lexsort((key[:, 1], key[:, 0]))
    key, e = key[order], e[order]
    i = np.flatnonzero(np.all(key[1:] == key[:-1], axis=1))
    return np.stack([e[i, 0], e[i, 1], e[i, 2], e[i + 1, 2]], axis=1)


def loop_subdivision(n, tri):
    """One level of Loop subdivision with boundaries: (sparse map old -> new vertices, new triangles).

    Interior edges take 3/8 of their ends and 1/8 of the two opposite vertices, boundary edges their midpoint;
    interior vertices keep 1 - k beta of themselves (Warren's beta), boundary vertices 3/4 of themselves and
    1/8 of each boundary neighbour. Orientation is kept."""
    from scipy import sparse

    tri = np.asarray(tri, np.int64)
    edge, tedge = edges(tri, slots=True)
    ne = len(edge)
    opposite = tri[:, [2, 0, 1]]  # slot 0 is edge (0, 1) -> vertex 2, ...
    boundary_edge = np.bincount(tedge.ravel(), minlength=ne) == 1
    rows, cols, vals = [], [], []
    eid = n + np.arange(ne)
    for k in (0, 1):  # edge points
        rows.append(eid)
        cols.append(edge[:, k])
        vals.append(np.where(boundary_edge, 0.5, 0.375))
    interior_slots = ~boundary_edge[tedge.ravel()]
    rows.append(n + tedge.ravel()[interior_slots])
    cols.append(opposite.ravel()[interior_slots])
    vals.append(np.full(interior_slots.sum(), 0.125))
    boundary_vertex = np.zeros(n, bool)  # vertex points
    boundary_vertex[edge[boundary_edge].ravel()] = True
    valence = np.bincount(edge.ravel(), minlength=n)
    k = np.maximum(valence, 1).astype(float)
    beta = np.where(k > 3, 3.0 / (8.0 * k), 3.0 / 16.0)
    interior = ~boundary_vertex
    rows.append(np.arange(n))
    cols.append(np.arange(n))
    vals.append(np.where(boundary_vertex, 0.75, np.where(valence > 0, 1.0 - k * beta, 1.0)))
    for a, b in ((0, 1), (1, 0)):
        v, w = edge[:, a], edge[:, b]
        inner = interior[v]
        rows.append(v[inner])
        cols.append(w[inner])
        vals.append(beta[v[inner]])
        on = boundary_edge & boundary_vertex[v]
        rows.append(v[on])
        cols.append(w[on])
        vals.append(np.full(on.sum(), 0.125))
    S = sparse.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n + ne, n))
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    ab, bc, ca = eid[tedge[:, 0]], eid[tedge[:, 1]], eid[tedge[:, 2]]
    new = np.concatenate([np.stack([a, ab, ca], 1), np.stack([ab, b, bc], 1), np.stack([ca, bc, c], 1),
                          np.stack([ab, bc, ca], 1)])
    return S, new


def subdivided(n, tri, levels):
    """(sparse map film particles -> render points, render triangles) after ``levels`` Loop steps."""
    from scipy import sparse

    S, tri = sparse.identity(n, format="csr"), np.asarray(tri, np.int64)
    for _ in range(levels):
        step, tri = loop_subdivision(S.shape[0], tri)
        S = step @ S
    return S.tocsr(), tri


def incidence(count, tri):
    """Sparse (vertices x triangles) ones."""
    from scipy import sparse

    rows = np.asarray(tri, np.int64).ravel()
    cols = np.repeat(np.arange(len(tri)), 3)
    return sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(count, len(tri)))


def vertex_normals(points, incidence, tri):
    """Area-weighted unit vertex normals; incidence: incidence(len(points), tri)."""
    face = np.cross(points[tri[:, 1]] - points[tri[:, 0]], points[tri[:, 2]] - points[tri[:, 0]])
    n = incidence @ face
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
