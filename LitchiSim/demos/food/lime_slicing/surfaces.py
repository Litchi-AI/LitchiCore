"""Reconstruct measured material surfaces for offline verification and filming."""

import numpy as np
from scipy.spatial.transform import Rotation
from skimage.measure import marching_cubes

from .geometry import BOTTOM, RADIUS


def local_geometry(phi, owner, origin, pitch, *, radii=RADIUS, bottom=BOTTOM):
    """One surface per surviving component, in undeformed material coordinates."""
    result = []
    for label in np.unique(owner):
        if label < 0:
            continue
        indices = np.argwhere(owner == label)
        lo, hi = indices.min(0) - 1, indices.max(0) + 2
        region = tuple(slice(a, b) for a, b in zip(lo, hi, strict=True))
        field = phi[region].copy()
        field[(field > 0) & (owner[region] != label)] = -pitch
        v, f, _, _ = marching_cubes(
            field, level=0.0, gradient_direction="ascent", allow_degenerate=False
        )
        v = origin + pitch * (lo + v)
        centroid = v[f].mean(1)
        depth = (1.0 - np.linalg.norm(centroid / radii, axis=1)) * radii.min()
        cap = depth > 0.00009
        if bottom is not None:
            cap &= centroid[:, 2] > -bottom + 0.00004
        result.append((int(label), v, f, cap))
    return result


def surfaces(r, indices, **shape):
    cache = [None, None]
    previous = None
    for k in indices:
        pieces = []
        for a in range(2):
            phi, owner = r["phi"][k, a], r["owner"][k, a]
            if (
                previous is None
                or not np.array_equal(phi, r["phi"][previous, a])
                or not np.array_equal(owner, r["owner"][previous, a])
            ):
                cache[a] = local_geometry(
                    phi, owner, r["origin"], float(r["pitch"]), **shape
                )
            for label, v, f, cap in cache[a]:
                j = label % r["mass"].shape[-1]
                if r["mass"][k, a, j] <= 0:
                    raise ValueError("Missing component state")
                rot = Rotation.from_quat(r["rot"][k, a, j]).as_matrix()
                x = (v - r["center"][k, a, j]) * (1.0 + r["strain"][k, a, j])
                x = x @ rot.T + r["pos"][k, a, j]
                pieces.append((label, x, v, f, cap))
        previous = k
        yield k, pieces


def section_coordinates(v, section):
    rest = v / RADIUS
    if section:
        rest[:, 1:] /= np.sqrt(np.maximum(0.005, 1.0 - rest[:, 0:1] ** 2))
    return rest


def material_mesh(pieces, section, project=section_coordinates):
    vertices = []
    texture = []
    faces = []
    count = 0
    for _, x, v, tri, cap in pieces:
        use = tri[cap == section]
        if len(use) == 0:
            continue
        ids, idx = np.unique(use.ravel(), return_inverse=True)
        faces.append(idx.reshape(-1, 3) + count)
        count += len(ids)
        vertices.append(x[ids])
        rest = project(v[ids], section)
        texture.append(rest)
    return np.vstack(vertices), np.vstack(faces), np.vstack(texture)
