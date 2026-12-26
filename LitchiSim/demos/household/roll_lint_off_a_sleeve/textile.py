"""Knitted sleeve relief, paper edges and individual curled lint fibers."""

import numpy as np
import trimesh
from litchisim.assets.curves import tube_mesh
from .garment import RADIUS, WIDTH, surface


def stitch(u, v):
    row = v * 70
    phase = 2 * np.pi * row
    col = u * 58

    def yarn(center):
        offset = (col - center + 0.5) % 1.0 - 0.5
        return np.exp(-0.5 * (offset / 0.112) ** 2)

    curl = 0.210 + 0.157 * np.cos(phase) + 0.048 * np.sin(phase)
    left = yarn(curl)
    right = yarn(-curl)
    return np.maximum(left * (0.76 + 0.24 * np.sin(phase)), right * (0.78 - 0.22 * np.sin(phase)))


def knitted_surface():
    # Unwrap the tapered sleeve by circumference and length. The cuff has a 2x2 rib.
    u, v = np.meshgrid(np.linspace(0, 1, 201), np.linspace(0, 1, 245))

    def points(s, t):
        ang = 2 * np.pi * s
        axial = -0.004 + 0.248 * t
        base = np.moveaxis(surface(axial, ang), 0, -1)
        cuff = np.clip((0.13 - t) / 0.018, 0, 1)
        rib = np.cos(2 * np.pi * s * 32)
        folds = 0.00038 * np.cos(4 * ang + 4 * t) * np.sin(np.pi * t) ** 2
        relief = (
            folds + (0.00022 * (stitch(s, t) - 0.45)) * (1 - cuff) + cuff * (0.00054 + 0.00054 * rib)
        )
        return base + relief[..., None] * np.stack(
            (np.sin(ang), np.zeros_like(s), np.cos(ang)), axis=-1
        )

    xyz = points(u, v)
    eps = 0.00018
    normals = np.cross(points(u + eps, v) - points(u - eps, v), points(u, v + eps) - points(u, v - eps))
    normals /= np.linalg.norm(normals, axis=-1, keepdims=True)
    k = np.arange(u.size).reshape(u.shape)[:-1, :-1].ravel()
    n = u.shape[1]
    faces = np.concatenate((np.stack((k, k + 1, k + n + 1), 1), np.stack((k, k + n + 1, k + n), 1)))
    ty, tx = np.mgrid[:896, :768]
    s = tx / 767
    t = 1.0 - ty / 895
    cuff = np.clip((0.13 - t) / 0.019, 0, 1)
    h = stitch(s, t) * (1 - cuff) + (0.50 + 0.43 * np.cos(2 * np.pi * s * 32)) * cuff
    marl = 1.8 * np.sin(2 * np.pi * (t * 91 + s * 6)) + np.random.default_rng(342).normal(
        0, 2.6, s.shape
    )
    color = np.clip(np.array([45.0, 56.0, 66.0]) + (28 * (h - 0.43) + marl)[..., None], 0, 255).astype(
        np.uint8
    )
    return xyz.reshape(-1, 3), faces, normals.reshape(-1, 3), np.c_[u.ravel(), v.ravel()], color


def lint_mesh(i):
    rng = np.random.default_rng(590 + i)
    style = i % 3
    paths = []
    faces = []
    colors = []
    offset = 0
    orientation = rng.uniform(-np.pi, np.pi)
    base = np.array([(0.27, 0.20, 0.14), (0.40, 0.37, 0.31), (0.27, 0.29, 0.28), (0.43, 0.35, 0.25)])[
        i % 4
    ]
    count = (6, 3, 8)[style]
    t = np.linspace(0, 1, 28)
    for strand in range(count):
        phi = rng.uniform(0, 2 * np.pi)
        length = rng.uniform(0.0077, 0.0140) if strand < 2 else rng.uniform(0.0055, 0.009)
        if (style == 2 and strand > 0) or (strand > 1 and style == 0):
            loop = phi + t * rng.uniform(1.1, 2.0) * 2 * np.pi
            x = (t - 0.5) * length * 0.44 + rng.uniform(0.0010, 0.0023) * np.cos(loop)
            y = rng.uniform(0.00065, 0.0015) * np.sin(loop) + 0.00042 * np.sin(2 * loop)
        else:
            x = (t - 0.5) * length
            y = 0.00130 * np.sin(phi + 2 * np.pi * t * rng.uniform(0.63, 1.3)) + 0.00048 * np.sin(
                phi + 4 * np.pi * t
            )
            y += (t - 0.5) ** 2 * rng.uniform(-0.003, 0.003)
        a = orientation + rng.uniform(-0.62, 0.62)
        ca, sa = np.cos(a), np.sin(a)
        z = 0.00010 + 0.00021 * (1 + np.cos(2 * np.pi * t + phi)) + 0.00014 * np.sin(np.pi * t)
        pos = np.c_[ca * x - sa * y, sa * x + ca * y, z]
        pos[:, :2] += rng.normal(0, 0.00060, 2)
        radius = rng.uniform(0.000115, 0.000188) * (0.20 + 0.80 * np.sin(np.pi * t) ** 0.48)
        vertices, triangles = tube_mesh(pos, radius, 6)
        paths.append(vertices)
        faces.append(triangles + offset)
        offset += len(vertices)
        dye = np.clip(base * rng.uniform(0.72, 1.24), 0, 1)
        colors.append(np.tile(dye, (len(vertices), 1)))
    return np.concatenate(paths), np.concatenate(faces), np.concatenate(colors)


def paper_edges():
    pieces = []
    for radius in (0.0205, 0.0238):
        a = np.linspace(0, 2 * np.pi, 96)
        pts = np.c_[np.full_like(a, -WIDTH / 2 - 0.00011), radius * np.cos(a), radius * np.sin(a)]
        v, f = tube_mesh(pts, 0.00011, 5)
        pieces.append(trimesh.Trimesh(v, f, process=False))
    a = np.linspace(-1.0, 2.9, 90)
    pts = np.c_[
        np.linspace(-WIDTH / 2 + 0.0006, WIDTH / 2 - 0.0006, len(a)),
        (RADIUS + 0.00006) * np.cos(a),
        (RADIUS + 0.00006) * np.sin(a),
    ]
    v, f = tube_mesh(pts, 0.00014, 5)
    pieces.append(trimesh.Trimesh(v, f, process=False))
    return trimesh.util.concatenate(pieces)
