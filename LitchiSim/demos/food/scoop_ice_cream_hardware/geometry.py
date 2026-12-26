"""SI geometry for the stainless steel pan."""

import numpy as np
import trimesh
from scipy.interpolate import PchipInterpolator

from demos.food.scoop_ice_cream.geometry import spoon_handle_mesh


def rounded_outline(hx, hy, radius, n=14):
    corners = [
        (hx - radius, hy - radius, 0),
        (-hx + radius, hy - radius, 90),
        (-hx + radius, -hy + radius, 180),
        (hx - radius, -hy + radius, 270),
    ]
    return np.vstack(
        [
            np.array([x, y]) + radius * np.column_stack((np.cos(a), np.sin(a)))
            for x, y, k in corners
            for a in [np.deg2rad(np.linspace(k, k + 90, n))]
        ]
    )


def ring_solid(rings):
    """Close a stack of convex cross sections, including the two end faces."""
    n = len(rings[0])
    faces = []
    for k in range(len(rings) - 1):
        for i in range(n):
            a, b = k * n + i, k * n + (i + 1) % n
            faces.extend(((a, b, b + n), (a, b + n, a + n)))
    last = n * (len(rings) - 1)
    for i in range(1, n - 1):
        faces.extend(((0, i + 1, i), (last, last + i, last + i + 1)))
    mesh = trimesh.Trimesh(np.vstack(rings), faces, process=True)
    mesh.fix_normals()
    if not mesh.is_watertight:
        raise ValueError("open workcell solid")
    return mesh


def handle_mesh(spoon):
    """Loft the round handle through the measured bore and neck sections."""
    if "handle_sections_mm" not in spoon:
        return spoon_handle_mesh(spoon)
    sections = np.asarray(spoon["handle_sections_mm"])
    x = np.unique(np.r_[np.linspace(sections[0, 0], sections[-1, 0], 46), sections[:, 0]])
    z, r, h = PchipInterpolator(sections[:, 0], sections[:, 1:])(x).T
    theta = np.linspace(0, 2 * np.pi, 80, endpoint=False)
    rings = np.stack(
        [
            np.broadcast_to(-x[:, None], (len(x), len(theta))),
            r[:, None] * np.cos(theta),
            z[:, None] + h[:, None] * np.sin(theta),
        ],
        axis=-1,
    )
    return ring_solid(rings * 0.001)


def pan_mesh(spec):
    a, b = np.array(spec["rim_half_extents"])
    h, t, taper, r, flange = (spec[k] for k in ("height", "wall", "taper", "corner", "flange"))
    # Outer base, outer wall, rolled flange, inner wall and inner floor.
    profile = [
        (-taper, 0.0),
        (0.0, h - 0.0025),
        (flange - 0.002, h - 0.0025),
        (flange, h - 0.001),
        (flange - 0.001, h + 0.0005),
        (-t, h + 0.0005),
        (-t - 0.001, h - 0.002),
        (-taper - t, t),
    ]
    return ring_solid(
        [
            np.c_[q, np.full(len(q), z)]
            for offset, z in profile
            for q in [rounded_outline(a + offset, b + offset, r + offset * 0.25)]
        ]
    )
