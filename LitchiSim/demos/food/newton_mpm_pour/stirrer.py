"""Kinematic bent-paddle stirrer for the post-pour thermal mixing stroke."""

from __future__ import annotations

import math

import numpy as np
import trimesh


def paddle():
    """Closed mesh, including the wet part of the drive shaft."""
    # A pitched pair of paddles pumps downwards on both sides of the axle.
    # Join the narrow square shaft to the root of the blade without hidden faces.
    xs = (-0.017, -0.004, 0.004, 0.017)
    vertices = []
    for x in xs:
        for y, z in [
            (-0.004, -0.009),
            (0.004, -0.009),
            (0.004, 0.009),
            (-0.004, 0.009),
        ]:
            shear = np.clip((abs(x) - 0.004) / 0.013, 0.0, 1.0) * np.sign(x)
            vertices.append((x, y + shear * z * 0.72, z))
    faces = []
    for row in range(3):
        for j in range(4):
            if row == 1 and j == 2:
                continue
            a = 4 * row + j
            b = 4 * row + (j + 1) % 4
            faces.extend([(a, b, b + 4), (a, b + 4, a + 4)])
    faces.extend([(0, 2, 1), (0, 3, 2), (12, 13, 14), (12, 14, 15)])
    base = [6, 7, 11, 10]
    for a in base:
        vertices.append((*vertices[a][:2], 0.145))
    for j, a in enumerate(base):
        k = (j + 1) % 4
        b = base[k]
        faces.extend([(a, b, 16 + k), (a, 16 + k, 16 + j)])
    faces.extend([(16, 17, 18), (16, 18, 19)])
    mesh = trimesh.Trimesh(vertices, faces, process=False)
    if not mesh.is_volume:
        raise ValueError("paddle must be a closed volume")
    return mesh


def motion(t, center, *, rpm, start_s, stop_s, amplitude_m=0.008):
    if (
        not all(math.isfinite(x) for x in (rpm, start_s, stop_s))
        or rpm <= 0
        or start_s < 0
        or stop_s < start_s + 1.65
        or not 0.0 <= amplitude_m <= 0.022
    ):
        raise ValueError("invalid spindle speed or engagement interval")

    def smooth(x):
        u = min(max(x, 0.0), 1.0)
        return u * u * (3.0 - 2.0 * u)

    def ramp(x):
        return (0.5 * x * x / 0.35 if x < 0.35 else x - 0.175) if x > 0.0 else 0.0

    slide = smooth((t - start_s) / 0.52)
    plunge = smooth((t - start_s - 0.52) / 0.78)
    engage = start_s + 1.3
    clock = ramp(t - engage) - ramp(t - stop_s)
    w = math.tau * rpm / 60.0
    # Gentle vertical oscillation while rotating breaks axial symmetry.
    z = 0.165 - (0.130 - amplitude_m) * plunge + amplitude_m * math.sin(5.0 * clock)
    return [
        center[0] + 0.069 * (1.0 - slide) + 0.002,
        center[1],
        z,
        0.0,
        0.0,
        math.sin(w * clock / 2.0),
        math.cos(w * clock / 2.0),
    ]
