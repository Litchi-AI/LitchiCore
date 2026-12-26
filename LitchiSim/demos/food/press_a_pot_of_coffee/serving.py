"""Surfaces for the held press, the in-flight parcels and the receiving cup."""

import numpy as np

from .drain import CUP_X, CUP_Z, RADIUS, ZBASE, ZLID


def sides(rows, n):
    a = np.arange(n * (rows - 1))
    b = a - a % n + (a + 1) % n
    return np.concatenate([np.c_[a, b, b + n], np.c_[a, b + n, a + n]])


def rings(n, radius, height):
    angle = np.arange(n) * 2 * np.pi / n
    return np.stack(
        np.broadcast_arrays(
            np.atleast_1d(radius)[:, None] * np.cos(angle),
            np.atleast_1d(radius)[:, None] * np.sin(angle),
            np.atleast_1d(height)[:, None],
        ),
        axis=-1,
    )


def fill_height(ml):
    # The inside of the small cup is a conical frustum.
    slope = 0.009 / 0.0515
    return (
        0.0078
        + (
            (0.0205**3 + 3 * slope * max(ml, 0.0) * 1.0e-6 / np.pi) ** (1.0 / 3)
            - 0.0205
        )
        / slope
    )


def surfaces(w):
    f = w.flow
    up = w.pot.xmat.reshape(3, 3)[2]
    # Concentric rings sample the clipped liquid plane up to the inside lid.
    r = np.r_[0.0, RADIUS, np.linspace(RADIUS, 0.0, 13)]
    brew = rings(72, r, 0.015)
    level = f["intercept"] if f["count"] else 0.106
    brew[2:, :, 2] = np.clip(
        level - brew[2:, :, :2] @ up[:2] / max(0.15, up[2]), ZBASE, ZLID
    )
    brew = brew @ w.pot.xmat.reshape(3, 3).T + w.pot.xpos
    height = fill_height(f["received"])
    radius = 0.0204 + 0.009 * (height - 0.0078) / 0.0515
    cup = rings(60, [0.0, 0.0204, radius, 0.0], [0.0078, 0.0078, height, height]) + [
        CUP_X,
        0.0,
        0.0,
    ]
    if height < 0.00781:
        cup[:] = [CUP_X, 0.0, 0.008]
    # Cohorts move under gravity. Their changing cross-section is Q / speed.
    n = w.gpu.nflight
    ix = np.arange(0, n, 3)
    dt = ix * w.model.opt.timestep
    history = w.gpu.history[:1].numpy()[0]
    x, z, vx, vz, q, y, vy = history[(int(f["count"]) - 1 - ix) % n].T
    x = x + vx * dt
    y = y + vy * dt
    z = z + vz * dt - 4.905 * dt**2
    speed = np.hypot(vx, vz - 9.81 * dt)
    width = np.sqrt(q * 1.0e-6 / (np.pi * np.maximum(speed, 0.02)))
    # The ballistic jet ends at its first intersection with the cup wall
    # or liquid surface. Below the rim the solver accumulates bulk volume.
    active = (q > 0.005) & (z > height - 0.001)
    radius = 0.0205 + 0.009 * (z - 0.0078) / 0.0515
    gap = radius - np.hypot(x - CUP_X, y)
    inside = z < CUP_Z
    width[inside] = np.minimum(width[inside], np.maximum(0.0, gap[inside]))
    active &= width > 0.0
    jet = rings(16, width, z)
    jet[:, :, 0] += x[:, None]
    jet[:, :, 1] += y[:, None]
    jet[~active] = np.stack([x[~active], y[~active], z[~active]], axis=1)[:, None, :]
    # Downward ring ordering. Reverse the winding, and close empty ends.
    jet = jet[::-1].copy()
    if active.any():
        for idx in np.flatnonzero(active):
            for k in [idx - 1, idx + 1]:
                if 0 <= k < len(z) and not active[k]:
                    jet[len(z) - 1 - k] = [x[idx], y[idx], z[idx]]
    else:
        jet[:] = [CUP_X, 0.0, 0.008]
    for name, shape in [("coffee", brew), ("cup_fill", cup), ("jet", jet)]:
        yield name, shape.reshape(-1, 3), sides(*shape.shape[:2])


def draw(frontend, w, initial=False):
    from .appearance import glass

    if not hasattr(frontend, "update_mesh"):
        return
    for name, v, tri in surfaces(w):
        if initial:
            frontend.add_deformable_mesh(
                name, v, tri, color=(0.194, 0.059, 0.012), solid=True
            )
            if hasattr(frontend, "set_source_metadata"):
                finish = glass(1.334, (0.91, 0.68, 0.38), 0.89, 0.015)
                if name != "coffee":
                    finish = {"roughness": 0.16, "clearcoat": 0.45}
                frontend.set_source_metadata(name, {"pbr": finish})
        else:
            frontend.update_pose(name, np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0]))
            frontend.update_mesh(name, v)
