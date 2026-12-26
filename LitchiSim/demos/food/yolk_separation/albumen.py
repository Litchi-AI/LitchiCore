"""Radial shallow layer, frictional gravity waves, finite-volume annular mass balance.
Depth-averaged liquid in the source bowl. Yolk displacement is one way.
"""

import json

import numpy as np


def depthbase(r):
    return np.interp(r, [0, 27, 33, 38, 44, 49, 54], [0, 0, 0.15, 1.3, 4.8, 10, 19])


def advance(name, folder):
    path = folder / name
    d = dict(np.load(str(path) + ".npz"))
    N = 56
    edges = np.linspace(0, 49.0, N + 1)
    r = 0.5 * (edges[:-1] + edges[1:])
    dx = edges[1]
    A = np.pi * np.diff(edges**2)
    z = depthbase(r)
    B = edges[1:-1] * (2 * np.pi)
    # Approximate submerged bulb by its actual volume inside the first 8 mm.
    displacement = []
    for p, x in zip(d["profile"], d["yolkx"]):
        ss = p[:, 1]
        u = np.linspace(0.0, 8.0, 101)
        rr = (
            np.interp(u, ss, p[:, 0], left=0.0, right=0.0)
            if x[0] < 0
            else np.zeros_like(u)
        )
        displacement.append(
            np.trapezoid((r[None, :] < rr[:, None]).astype(float), u, axis=0)
        )
    from scipy.ndimage import gaussian_filter1d

    obj = gaussian_filter1d(displacement, 1.5, axis=1)
    z0 = 7.96
    h = np.maximum(z0 - z - obj[0], 0.0)
    v = np.zeros(N - 1)
    V0 = A @ h
    surfaces = []
    vol = []
    dt = 0.0005
    prev = obj[0]
    for stat in obj:
        for sub in range(80):
            bed = z + prev + (stat - prev) * ((sub + 1) / 80)
            # Dissipative shallow-water momentum with dry edge limiting.
            v = (v - dt * 9810 * np.diff(h + bed) / dx) / (1 + dt * 27)
            flux = B * v * np.where(v > 0, h[:-1], h[1:]) * dt
            flux = np.minimum(
                0.45 * A[:-1] * h[:-1], np.maximum(-0.45 * A[1:] * h[1:], flux)
            )
            h[:-1] -= flux / A[:-1]
            h[1:] += flux / A[1:]
        prev = stat
        surfaces.append(np.where(h > 0.00001, h + bed, 0.0))
        vol.append(A @ h / 1000)
    d.update(white=np.array(surfaces), whiteR=r, whiteML=vol)
    np.savez_compressed(str(path), **d)
    metrics = json.loads(path.with_suffix(".json").read_text())
    metrics.update(
        white_ml=V0 / 1000,
        white_drift_ml=float(np.ptp(vol)),
        level_before_mm=surfaces[0][32],
        level_after_mm=surfaces[-1][32],
    )
    path.with_suffix(".json").write_text(json.dumps(metrics, indent=2))
