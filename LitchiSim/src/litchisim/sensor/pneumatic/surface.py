"""Geometry coupling helpers for pressure-loaded closed triangle surfaces."""

from __future__ import annotations

import math

import numpy as np


def _surface_arrays(
    vertices: np.ndarray, faces: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    points = np.asarray(vertices, dtype=np.float64)
    triangles = np.asarray(faces, dtype=np.int64)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("pneumatic surface vertices must have shape (N, 3)")
    if triangles.ndim != 2 or triangles.shape[1] != 3:
        raise ValueError("pneumatic surface faces must have shape (M, 3)")
    if len(points) < 4 or len(triangles) < 4:
        raise ValueError("pneumatic surface must contain a closed triangle mesh")
    if not np.all(np.isfinite(points)):
        raise ValueError("pneumatic surface vertices must be finite")
    if triangles.min() < 0 or triangles.max() >= len(points):
        raise ValueError("pneumatic surface contains an invalid vertex index")
    edges = np.sort(
        np.concatenate(
            (
                triangles[:, (0, 1)],
                triangles[:, (1, 2)],
                triangles[:, (2, 0)],
            ),
            axis=0,
        ),
        axis=1,
    )
    _, counts = np.unique(edges, axis=0, return_counts=True)
    if np.any(counts != 2):
        raise ValueError("pneumatic surface must be a closed two-manifold mesh")
    return points, triangles


def signed_surface_volume_m3(vertices: np.ndarray, faces: np.ndarray) -> float:
    """Return winding-sensitive enclosed volume of a closed triangle mesh."""

    points, triangles = _surface_arrays(vertices, faces)
    origin = np.mean(points, axis=0)
    p0 = points[triangles[:, 0]] - origin
    p1 = points[triangles[:, 1]] - origin
    p2 = points[triangles[:, 2]] - origin
    return float(np.einsum("ij,ij->i", p0, np.cross(p1, p2)).sum() / 6.0)


def surface_volume_m3(vertices: np.ndarray, faces: np.ndarray) -> float:
    """Return positive enclosed volume of a closed triangle mesh."""

    volume = abs(signed_surface_volume_m3(vertices, faces))
    if not math.isfinite(volume) or volume <= 0.0:
        raise ValueError("pneumatic surface must enclose positive finite volume")
    return volume


def pressure_vertex_forces(
    vertices: np.ndarray,
    faces: np.ndarray,
    gauge_pressure_pa: float,
) -> np.ndarray:
    """Distribute a uniform inner-minus-outer pressure over mesh vertices."""

    points, triangles = _surface_arrays(vertices, faces)
    pressure = float(gauge_pressure_pa)
    if not math.isfinite(pressure):
        raise ValueError("gauge pressure must be finite")
    p0 = points[triangles[:, 0]]
    p1 = points[triangles[:, 1]]
    p2 = points[triangles[:, 2]]
    area_vectors = 0.5 * np.cross(p1 - p0, p2 - p0)
    if signed_surface_volume_m3(points, triangles) < 0.0:
        area_vectors *= -1.0
    face_forces = pressure * area_vectors / 3.0
    forces = np.zeros_like(points)
    for corner in range(3):
        np.add.at(forces, triangles[:, corner], face_forces)
    return np.asarray(forces, dtype=np.float32)


__all__ = [
    "pressure_vertex_forces",
    "signed_surface_volume_m3",
    "surface_volume_m3",
]
