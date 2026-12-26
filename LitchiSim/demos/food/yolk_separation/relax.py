import numpy as np
from scipy.interpolate import PchipInterpolator

from .plug import V


def relax(pat, depth, spacing):
    # Surface tension relaxes a wet slug to a round profile as the shoulder widens.
    # The first longitudinal mode responds as a damped mass-spring system.
    m = 0.0
    u = 0.0
    out = []
    for p, x in zip(pat, depth):
        target = np.clip((x - 4.5) / 25.0, 0.0, 1.0)
        for _ in range(10):
            u += 0.004 * (610.0 * (target - m) - 25.0 * u)
            m += 0.004 * u
        if x < 0.01:
            out.append(p)
            continue
        w = min(1.0, max(0.0, m))
        T = np.linspace(0.0, 1.0, 99)
        src = np.unique(p[:, 1], return_index=True)[1]
        z0 = p[src[0], 1]
        L = p[src[-1], 1] - z0
        area = PchipInterpolator((p[src, 1] - z0) / L, p[src, 0] ** 2)(T)
        height = L * (1 - w) + (30.5 + 0.5 * u) * w
        area = area * (1 - w) + w * 4 * T * (1.0 - T) * 15.2**2
        z = z0 + T * height
        area *= V / (np.pi * np.trapezoid(area, z))
        out.append(np.column_stack([np.sqrt(np.maximum(0.0, area)), z]))
    return np.asarray(out)


def store_profile(name, folder):
    path = folder / (name + ".npz")
    d = dict(np.load(path))
    d["profile"] = relax(d["profile"], d["inside"], 0.04)
    np.savez_compressed(path, **d)
