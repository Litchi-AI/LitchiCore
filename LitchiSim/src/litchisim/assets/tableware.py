"""Procedural ceramic geometry shared by the food and household scenes."""

import numpy as np
import trimesh


def plate_rim_sectors(center, radii, floor, wall, rim_height):
    """Return the 48 convex pieces of a sloping plate rim, in metres."""
    rim = []
    # Individually convex sloping rim sectors preserve the empty dish interior.
    for i in range(48):
        angle = np.arange(i, i + 2) * 2 * np.pi / 48
        vertices = []
        for radius, z in (
            (0.86, floor - wall),
            (0.86, floor),
            (1.0, floor + rim_height),
            (1.0, floor + rim_height - wall),
        ):
            vertices.extend(
                np.c_[center + radius * radii * np.c_[np.cos(angle), np.sin(angle)], [z, z]]
            )
        rim.append(trimesh.convex.convex_hull(np.asarray(vertices)))
    return rim
