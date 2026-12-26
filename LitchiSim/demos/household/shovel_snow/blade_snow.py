"""Snow from earlier strokes frozen onto the shovel: small lumps along the rims and ribs and under the top edge.

Presentation only: a thin crust on the blade's inner face, carried rigidly by the blade. The lip and the
open faces stay scraped clean, and the physics sees the bare shovel.
"""
from __future__ import annotations

import numpy as np

from .relief import noise_np, relief_np
from .shovel import ShovelSpec
from .snow_surface import grid_triangles, vertex_normals

RIBS = (-0.12, 0.0, 0.12)       # shovel._ribs
STEP = 0.0012
LUMPS = 900


def blade_snow(spec: ShovelSpec):
    """Vertices, faces and normals of the crust in the shovel frame."""
    prof = spec.profile(240)
    arc = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(prof, axis=0), axis=1))))
    s = np.arange(0.0, arc[-1], STEP)
    x, z = (np.interp(s, arc, prof[:, k]) for k in (0, 1))
    tx, tz = np.gradient(x, s), np.gradient(z, s)
    nx, nz = tz / np.hypot(tx, tz), -tx / np.hypot(tx, tz)                  # towards the load
    x, z = x + 0.5 * spec.thickness * nx, z + 0.5 * spec.thickness * (nz + 1.0)
    inner = 0.5 * spec.blade_width - spec.thickness
    y = np.arange(-inner, inner, STEP)
    S, Y = np.meshgrid(s, y, indexing="ij")
    base = np.stack(np.broadcast_arrays(x[:, None], Y, z[:, None]), -1)
    normal = np.stack(np.broadcast_arrays(nx[:, None], 0.0 * Y, nz[:, None]), -1)
    patch, uneven = (noise_np(base, length, seed).reshape(Y.shape) for length, seed in ((0.055, 90), (0.016, 91)))

    # where snow holds: along the rims, in the corners under the top edge and against the ribs
    rim, rib, top = inner - np.abs(Y), np.min([np.abs(Y - r) for r in RIBS], axis=0), arc[-1] - S
    hold = np.maximum.reduce((np.exp(-(rim / 0.010) ** 2), 0.8 * np.exp(-(np.maximum(rib - 0.004, 0.0) / 0.006) ** 2),
                              0.9 * np.exp(-(top / 0.009) ** 2), 1.2 * np.exp(-(rim ** 2 + top ** 2) / 0.030 ** 2)))
    hold = hold * np.clip(0.45 + 2.2 * patch, 0.0, 1.0) * np.clip((S - 0.05) / 0.10, 0.0, 1.0)
    thick = 0.0030 * np.maximum(hold - 0.25 + 0.6 * uneven, 0.0)

    rng = np.random.default_rng(4)
    for c in rng.choice(Y.size, LUMPS, p=hold.ravel() ** 1.5 / (hold ** 1.5).sum()):
        a, b = np.unravel_index(c, Y.shape)
        r = 0.0016 + 0.0078 * rng.random() ** 3.5
        m = int(r / STEP) + 2
        box = np.s_[max(a - m, 0):a + m + 1, max(b - m, 0):b + m + 1]
        turn = rng.uniform(0.0, np.pi)
        da, db = S[box] - s[a], Y[box] - y[b]
        da, db = np.cos(turn) * da + np.sin(turn) * db, np.cos(turn) * db - np.sin(turn) * da
        d = (0.5 * np.hypot(da, db) + 0.6 * np.maximum(np.abs(da), np.abs(db))) / r
        thick[box] = np.maximum(thick[box], 0.95 * r * np.sqrt(np.clip(1.0 - d ** 2, 0.0, None)))
    on = thick > 0.0007
    thick = np.maximum(thick + 0.25 * relief_np(base + 3.0, 1.0, 0.0).reshape(Y.shape), 0.0005)
    points = base + np.where(on, thick, -0.0008)[..., None] * normal        # bare: just inside the plastic
    used, f = grid_triangles(on)
    v = points.reshape(-1, 3)[used]
    n = vertex_normals(v, f)
    inwards = (n * normal.reshape(-1, 3)[used]).sum() < 0
    return (v, f[:, ::-1], -n) if inwards else (v, f, n)
