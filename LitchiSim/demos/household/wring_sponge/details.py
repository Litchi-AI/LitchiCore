"""Surface water at the drainage sites of the moving sponge."""

import numpy as np
import trimesh
from scipy.ndimage import minimum_filter

from .scene import N
from .skin import dynamic
from .wash import WATER


def pendant_drops(sc, tips, film):
    """Show a cap of retained water at low points and active outlets."""
    positions = tips[:, :, :3].copy()
    z = positions[:, :, 2].reshape(-1, *N[:2])
    lowest = minimum_filter(z, size=(1, 3, 3), mode="nearest")
    # Away from a low point the liquid spreads along the underside.
    # The runoff model reserves the first 0.05 mL per patch as a film.
    head = (z - lowest).reshape(film.shape)
    pooling = np.clip(1.0 - head / 0.002, 0.0, 1.0)
    volume = np.clip(film - 0.05e-6, 0.0, 0.045e-6)
    volume *= np.where(tips[:, :, 6] > 0, 1.0, pooling**2)
    active = np.any(volume > 0, axis=0)
    if not active.any():
        return
    scale = 1.12
    radius = np.cbrt(volume[:, active] * (0.75 / (np.pi * scale)))
    centres = positions[:, active]
    centres[:, :, 2] -= radius * 0.15
    shell = trimesh.creation.icosphere(subdivisions=2, radius=1.0)
    facets = np.vstack(
        [k * len(shell.vertices) + shell.faces for k in range(centres.shape[1])]
    )
    shape = shell.vertices * np.array([1.0, 1.0, scale])

    def expand(i):
        return (centres[i, :, None] + radius[i, :, None, None] * shape).reshape(-1, 3)

    mesh = dynamic(sc, map(expand, range(len(centres))), facets, WATER, "screen")
    mesh.CreateDoubleSidedAttr(False)
