"""Geometry shared by interactive frontends and USD playback, in metres."""

import numpy as np
import trimesh

COLORS = {
    "Alloy": (0.53, 0.57, 0.60),
    "Steel": (0.29, 0.32, 0.34),
    "Rubber": (0.014, 0.021, 0.024),
    "Housing": (0.042, 0.073, 0.085),
    "Band": (0.10, 0.49, 0.31),
    "Counter": (0.63, 0.43, 0.25),
}
ORANGES = ((1.0, 0.207, 0.008), (0.98, 0.322, 0.012), (0.95, 0.135, 0.006))


def block(size, center, radius=0.0):
    if not radius:
        return trimesh.creation.box(extents=size).apply_translation(center)
    corners = trimesh.creation.box(extents=np.array(size) - 2 * radius).vertices
    sphere = trimesh.creation.icosphere(subdivisions=1, radius=radius).vertices
    points = corners[:, None, :] + sphere[None, :, :]
    return trimesh.convex.convex_hull(points.reshape(-1, 3)).apply_translation(center)


def cylinder(radius, height, center, axis=2):
    mesh = trimesh.creation.cylinder(radius=radius, height=height, sections=32)
    if axis != 2:
        mesh.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, np.eye(3)[1 - axis]))
    return mesh.apply_translation(center)


def counter():
    return block((2.4, 1.28, 0.05), (0, 0.1, -0.025), 0.005)


def jaw():
    """The pinch line is the local X axis. Rubber pads straddle the welded crown."""
    parts = {key: [] for key in COLORS if key != "Counter"}
    for sign in (-1, 1):
        parts["Rubber"].append(block((0.036, 0.003, 0.009), (0, sign * 0.0017, 0.0015), 0.0007))
        parts["Alloy"].append(block((0.037, 0.005, 0.014), (0, sign * 0.0057, 0.003), 0.0013))
        parts["Steel"].append(block((0.024, 0.007, 0.018), (0, sign * 0.007, 0.016), 0.001))
        for x in (-0.011, 0.011):
            parts["Rubber"].append(cylinder(0.00165, 0.001, (x, sign * 0.0083, 0.004), 1))
            parts["Steel"].append(cylinder(0.0012, 0.0011, (x, sign * 0.0085, 0.004), 1))
    parts["Housing"].append(block((0.043, 0.032, 0.034), (0, 0, 0.038), 0.004))
    parts["Band"].append(block((0.0435, 0.0325, 0.003), (0, 0, 0.047), 0.001))
    parts["Alloy"].append(block((0.042, 0.031, 0.007), (0, 0, 0.057), 0.002))
    for x in (-0.014, 0.014):
        parts["Alloy"].append(cylinder(0.002, 0.001, (x, -0.016, 0.033), 1))
    parts["Steel"].append(cylinder(0.013, 0.012, (0, 0, 0.066)))
    parts["Rubber"].append(cylinder(0.012, 0.003, (0, 0, 0.072)))
    parts["Alloy"].append(cylinder(0.0085, 0.52, (0, 0, 0.333)))
    return {name: trimesh.util.concatenate(group) for name, group in parts.items()}
