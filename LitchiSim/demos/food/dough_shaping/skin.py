"""Offline surface of the deforming lattice. No contact or failure logic."""

import itertools

import numpy as np
from scipy import sparse

from .physics import DX, SKIN


def average(rows, columns, shape):
    a = sparse.csr_matrix((np.ones(len(rows)), (rows, columns)), shape=shape)
    return sparse.diags(1.0 / np.maximum(np.asarray(a.sum(1)).ravel(), 1.0)) @ a


def refine(n, faces):
    """Catmull-Clark averaging as a sparse map from the recorded outer surface."""
    edges, inv = np.unique(
        np.sort(
            np.stack([faces, np.roll(faces, -1, axis=1)], axis=2).reshape(-1, 2), axis=1
        ),
        axis=0,
        return_inverse=True,
    )
    inv = inv.reshape(-1, 4)
    nv, ne, nf = n, len(edges), len(faces)
    eye = sparse.eye(nv, format="csr")
    mid = average(np.arange(ne).repeat(2), edges.ravel(), (ne, nv))
    centers = average(np.arange(nf).repeat(4), faces.ravel(), (nf, nv))
    dual = average(inv.ravel(), np.arange(nf).repeat(4), (ne, nf))
    on_edge = 0.5 * (mid + dual @ centers)
    around = average(edges.ravel(), np.arange(ne).repeat(2), (nv, ne))
    at = average(faces.ravel(), np.arange(nf).repeat(4), (nv, nf))
    val = sparse.diags(1.0 / np.maximum(np.bincount(edges.ravel(), minlength=nv), 3))
    smooth = eye + val @ (at @ centers + 2.0 * around @ mid - 3.0 * eye)
    quads = np.stack(
        [
            faces,
            nv + inv,
            np.broadcast_to((nv + ne + np.arange(nf))[:, None], inv.shape),
            nv + np.roll(inv, 1, axis=1),
        ],
        axis=2,
    )
    return sparse.vstack([smooth, on_edge, centers], format="csr"), quads.reshape(-1, 4)


class Boundary:
    """Expose the two sides of every opened axial interface, including partial cuts.

    Duplicate a corner wherever cuts disconnect its local eight-cell stencil.
    The corner follows the mean displacement of its supporting particles.
    """

    def __init__(self, initial, bonds, intact):
        ijk = np.rint((initial - initial.min(0)) / DX).astype(int)
        ids = {tuple(v): i for i, v in enumerate(ijk)}
        live = {tuple(edge) for edge in bonds[intact]}
        axes = np.eye(3, dtype=int)
        adjacency = [set() for _ in ijk]
        for i, j in live:
            if np.abs(ijk[i] - ijk[j]).sum() == 1:
                adjacency[i].add(j)
                adjacency[j].add(i)
        offsets = np.array(list(itertools.product([-1, 0], repeat=3)))
        lookup, rows, cols, locations, faces = {}, [], [], [], []
        rims = []
        cut_vertices = set()

        def vertex(q, i):
            key = tuple(q)
            if (key, i) not in lookup:
                candidates = {ids.get(tuple(v), -1) for v in q + offsets}
                reached = {i}
                todo = [i]
                while todo:
                    new = (adjacency[todo.pop()] & candidates) - reached
                    reached.update(new)
                    todo.extend(new)
                index = len(locations)
                locations.append((q - 0.5) * DX + initial.min(0))
                for j in reached:
                    lookup[key, j] = index
                    rows.append(index)
                    cols.append(j)
            return lookup[key, i]

        for i, cell in enumerate(ijk):
            for axis in range(3):
                u, v = axes[(axis + 1) % 3], axes[(axis + 2) % 3]
                for sign in (-1, 1):
                    n = axes[axis]
                    if ids.get(tuple(cell + sign * n)) in adjacency[i]:
                        continue
                    start = cell + (n if sign > 0 else 0)
                    f = [vertex(start + delta, i) for delta in (0, u, u + v, v)]
                    faces.append(f if sign > 0 else f[::-1])
                    if tuple(cell + sign * n) in ids:
                        cut_vertices.update(f)
                    elif axis != 2:
                        for j in range(4):
                            k = (j + 1) % 4
                            if locations[f[j]][2] == locations[f[k]][2]:
                                rims.append([f[j], f[k]])
        weights = average(rows, cols, (len(locations), len(ijk)))
        offset = (np.array(locations) - weights @ initial) * (2.0 * SKIN / DX)
        # Smooth grid stair-steps along the initial free perimeter. The
        # correction is constant in material space and never crosses a cut.
        rim = np.asarray(rims)
        neighbors = average(
            rim.ravel(), rim[:, ::-1].ravel(), (len(locations), len(locations))
        )
        root = weights @ initial + offset
        fair = root.copy()
        for _ in range(6):
            fair[rim.ravel()] = (0.5 * fair + 0.5 * (neighbors @ fair))[rim.ravel()]
        offset += fair - root
        # A freshly exposed edge can have two or three outward normals.
        # Keep its combined offset inside the particle's contact radius.
        if cut_vertices:
            cut = np.array(sorted(cut_vertices))
            # Preserve the new corner instead of rounding through the incision.
            offset[cut] -= 0.5 * (fair - root)[cut]
            radius = np.linalg.norm(offset[cut], axis=1)
            offset[cut] *= (SKIN / np.maximum(radius, SKIN))[:, None]
        faces = np.asarray(faces)
        for _ in range(2):
            op, faces = refine(weights.shape[0], faces)
            weights = op @ weights
            offset = op @ offset
        # Interpolate displacement rather than averaging it twice on the
        # refined skin. Use a linear hat on complete lattice neighborhoods.
        # Keep the local subdivision stencil at truncated corners of cuts.
        carrier = weights @ initial
        coo = weights.tocoo()
        delta = np.abs(initial[coo.col] - carrier[coo.row]) / DX
        linear = sparse.csr_matrix(
            (np.maximum(1.0 - delta, 0.0).prod(1), (coo.row, coo.col)),
            shape=weights.shape,
        )
        # Taper interpolation over the two subdivision rings at incomplete
        # neighborhoods. An abrupt stencil change can invert a triangle where
        # a diagonal incision is pinched into a tight fold.
        tri = faces[:, [0, 1, 2, 2, 3, 0]].astype("i").reshape(-1, 3)
        count = weights.shape[0]
        near = average(tri.ravel(), np.roll(tri, 1, axis=1).ravel(), (count, count))
        blend = (np.abs(np.asarray(linear.sum(1)).ravel() - 1.0) < 1.0e-6).astype(float)
        for _ in range(2):
            blend = np.minimum(blend, near @ blend)
        weights = weights + sparse.diags(blend * 0.5) @ (linear - weights)
        offset += carrier - weights @ initial
        # A partially cut cell can hang from only one edge. Average the
        # displacement with its remaining axial neighbors, never across
        # the slit. Preserve the undeformed surface exactly.
        thin = [(i, j) for i, row in enumerate(adjacency) if len(row) <= 2 for j in row]
        if thin:
            adjacent = average(*np.asarray(thin).T, (len(ijk), len(ijk)))
            degree = sparse.diags(np.asarray(adjacent.sum(1)).ravel())
            correction = 0.5 * (weights @ (adjacent - degree))
            offset -= correction @ initial
            weights += correction
        self.mat = weights.astype("f")
        self.offset = offset.astype("f")
        self.faces = tri
        ref = self.points(initial)
        self.uv = (ref[:, :2] + ref[:, 2:] * 0.39) / 0.3 + 0.5

    def points(self, x):
        return self.mat @ x + self.offset
