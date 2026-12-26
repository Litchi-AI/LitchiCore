import numpy as np


def lines(d, j):
    for i in [0, 1]:
        n = max(int(k[-2:]) for k in d["names"] if k.startswith(f"lace{i}_"))
        yield (
            np.vstack(
                (d["line"][j, i, : n + 1], d["tips"][j, i] * 2.0 - d["line"][j, i, n])
            )
            * 1000
        )


def intersections(a, b):
    diff = b[None, :-1, :2] - a[:-1, None, :2]
    x, y = np.broadcast_arrays(np.diff(a, axis=0)[:, None], np.diff(b, axis=0)[None])
    z = np.stack([x[:, :, :2], -y[:, :, :2]], axis=-1)
    mask = abs(np.linalg.det(z)) > 1.0e-6
    st = np.zeros_like(diff) - 1
    st[mask] = np.linalg.solve(z[mask], diff[mask, ..., None])[..., 0]
    for i, k in zip(*np.where(((st >= 0) & (st < 1)).all(axis=-1))):
        s, t = st[i, k]
        u = a[i] + x[i, k] * s
        v = b[k] + y[i, k] * t
        yield [
            int(i),
            int(k),
            round(float(u[0]), 2),
            round(float(u[1]), 2),
            round(float(u[2] - v[2]), 2),
        ]
