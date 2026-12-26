"""Geometry for curved cords, wire and textile fibers."""

import numpy as np


def tube_mesh(points, radius, sides=12):
    """Sweep circular rings along a centerline, with uniform or per-node radii."""
    points = np.asarray(points, dtype=np.float64)
    radius = np.asarray(radius, dtype=float).reshape(-1, 1, 1)
    tangent = np.gradient(points, axis=0)
    tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-12)
    reference = np.array([0.0, 1.0, 0.0])
    if np.max(abs(tangent @ reference)) > 0.95:
        reference = np.array([0.0, 0.0, 1.0])
    side = np.cross(tangent, reference)
    side /= np.maximum(np.linalg.norm(side, axis=1, keepdims=True), 1e-12)
    normal = np.cross(tangent, side)
    angle = np.arange(sides) * (2 * np.pi / sides)
    vertices = points[:, None, :] + radius * (
        np.cos(angle)[None, :, None] * side[:, None, :]
        + np.sin(angle)[None, :, None] * normal[:, None, :]
    )
    faces = []
    for i in range(len(points) - 1):
        for j in range(sides):
            a, b = i * sides + j, i * sides + (j + 1) % sides
            faces.extend(((a, b, b + sides), (a, b + sides, a + sides)))
    for j in range(1, sides - 1):
        faces.extend(
            (
                (0, j + 1, j),
                (
                    (len(points) - 1) * sides,
                    (len(points) - 1) * sides + j,
                    (len(points) - 1) * sides + j + 1,
                ),
            )
        )
    return vertices.reshape(-1, 3).astype(np.float32), np.asarray(faces, np.int32)
