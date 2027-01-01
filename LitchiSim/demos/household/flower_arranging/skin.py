"""Skin the rest grids to the actual passive hinge frames, including leaf veins."""

import mujoco as mj
import numpy as np

from demos.household.bead_sweeping.tools import panels
from demos.household.courier_bag.export_replay import _points

from .scene import M


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1.0e-14)


def frames(m, poses):
    d = mj.MjData(m)
    x = np.empty((len(poses), m.nbody, 3))
    r = np.empty((len(poses), m.nbody, 3, 3))
    for i, q in enumerate(poses):
        d.qpos[:] = q
        mj.mj_kinematics(m, d)
        x[i] = d.xpos
        r[i] = d.xmat.reshape(-1, 3, 3)
    return x, r


def skin(m, transforms, base, b):
    x, r = transforms
    points = b.grid * M
    rows = len(points)
    span = (rows - 1) / b.count
    row = np.arange(rows) / span
    # Blend near a seam, keeping each root and the free edge on its own section.
    output = np.zeros((len(x), *points.shape))
    for j, pivot in enumerate(b.centres[:-1]):
        child = m.body(f"{b.name}_{j}").id
        offset = x[:, child] - x[:, base]
        rel = np.einsum("nji,njk->nik", r[:, base], r[:, child])
        pos = np.einsum("nji,nj->ni", r[:, base], offset)
        weight = np.clip(0.5 + np.minimum(row - j, j + 1 - row) / 0.62, 0, 1)
        if j == 0:
            weight[row < 0.5] = 1
        if j == b.count - 1:
            weight[row > b.count - 0.5] = 1
        weight = weight**2 * (3 - 2 * weight)
        use = np.flatnonzero(weight)
        v = points[use] - pivot * M
        transformed = np.einsum("nij,hwj->nhwi", rel, v) + pos[:, None, None]
        output[:, use] += transformed * weight[None, use, None, None]
    return output


def deform(sc, parent, grid, color):
    _, rows, cols, _ = grid.shape
    i = (np.arange(rows - 1)[:, None] * cols + np.arange(cols - 1)).ravel()
    tri = np.vstack([np.c_[i, i + 1, i + cols], np.c_[i + 1, i + cols + 1, i + cols]])
    mesh = sc.geo(None, tri, color, "", parent)
    along, across = np.gradient(grid, axis=(1, 2))
    normals = unit(np.cross(across, along))
    for k, (p, n) in enumerate(zip(grid, normals, strict=True)):
        _points(mesh, p.reshape(-1, 3), n.reshape(-1, 3), k)
    return mesh


def veins(sc, parent, grid, color):
    # Follow the material coordinates of the midrib and secondary veins.
    centre = grid.shape[2] // 2
    curves = [(grid[:, ::2, centre], 0.00020)]
    for side in [-1, 1]:
        for start in (0.13, 0.25, 0.37, 0.49, 0.61, 0.72):
            idx = np.arange(7)
            rows = np.rint((start + 0.21 * idx / 6) * (grid.shape[1] - 1)).astype(int)
            curves.append((grid[:, rows, centre + side * idx], 0.000074))
    faces = []
    vertices = []
    normals = []
    count = 0
    angle = np.arange(6) * np.pi / 3
    for line, radius in curves:
        axis = unit(np.gradient(line, axis=1))
        lateral = unit(np.cross(axis, [0.0, 0.0, 1.0]))
        up = np.cross(axis, lateral)
        n = (
            lateral[:, :, None] * np.cos(angle)[:, None]
            + up[:, :, None] * np.sin(angle)[:, None]
        )
        vertices.append((line[:, :, None] + radius * n).reshape(len(grid), -1, 3))
        normals.append(n.reshape(len(grid), -1, 3))
        faces.append(panels(line.shape[1], 6) + count)
        count += line.shape[1] * 6
    mesh = sc.geo(None, np.vstack(faces), color, "", parent)
    for k, (p, n) in enumerate(
        zip(
            np.concatenate(vertices, axis=1),
            np.concatenate(normals, axis=1),
            strict=True,
        )
    ):
        _points(mesh, p, n, k)
