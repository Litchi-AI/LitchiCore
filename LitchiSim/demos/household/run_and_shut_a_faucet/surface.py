"""Surface reconstruction only. Every position and gas load comes from a saved SPH frame."""

import numpy as np
from scipy.ndimage import gaussian_filter
from skimage.measure import marching_cubes

from .aerator import ORIGIN, basin, radii


def empty():
    return (
        np.zeros((3, 3), "f") - np.array([0.0, 0.0, 1.5], "f"),
        np.array([[0, 1, 2]], "i"),
        np.tile(np.array([0, 0, 1.0], "f"), (3, 1)),
    )


def normals(n):
    return n / np.maximum(1.0e-12, np.linalg.norm(n, axis=-1, keepdims=True))


def splat(x, low, shape, step):
    """Multilinear deposition with unit integral, before the reconstruction filter."""
    u = (x - low) / step
    i = np.floor(u).astype("i")
    f = u - i
    a = np.zeros(shape, "f")
    for delta in np.ndindex(*(2,) * len(shape)):
        ind = tuple((i + delta).T)
        w = np.prod(np.where(np.asarray(delta), f, 1 - f), axis=1)
        np.add.at(a, ind, w)
    return a


def stream(x, d):
    if len(x) < 3:
        return empty()
    cell = d * 0.72
    lo = x.min(0) - 5 * cell
    hi = x.max(0) + 5 * cell
    a = splat(x, lo, np.ceil((hi - lo) / cell).astype(int) + 1, cell)
    a = gaussian_filter(a, (1.24, 1.24, 1.31), truncate=3.2) * (d / cell) ** 3
    if a.max() < 0.265:
        return empty()
    p, f, n, _ = marching_cubes(
        a, 0.265, gradient_direction="ascent", allow_degenerate=False
    )
    if (
        np.mean(
            np.einsum(
                "ij,ij->i",
                np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]]),
                n[f[:, 0]],
            )
        )
        < 0
    ):
        f = f[:, ::-1]
    return (p * cell + lo).astype("f"), f.astype("i"), n.astype("f")


def sheet(x, d):
    # Map the shallow layer to the actual revolved enamel. Integrating deposited
    # depth over the XY grid recovers its particle volume before meshing.
    if len(x) < 2:
        return empty()
    step = 0.00128
    lo = np.array([-0.197, -0.226])
    shape = (309, 253)
    h = splat(x[:, :2], lo, shape, step) * d**3 / (step**2)
    wet = gaussian_filter(h, 1.65)
    h = wet * 0.8 + gaussian_filter(h, 0.91) * 0.2
    ix, iy = np.indices(shape)
    xy = np.stack([lo[0] + ix * step, lo[1] + iy * step], axis=2)
    radius = np.hypot(xy[:, :, 0], (xy[:, :, 1] + 0.065) / 0.79)
    r0 = np.hypot(xy[:, :, 0], xy[:, :, 1] + 0.065)
    base = basin(radius)
    # The opening and rolled metal lip are part of the fixture.
    base = np.where(r0 < 0.00955, -0.091, base)
    zs = base + h
    zs = gaussian_filter(zs, 0.68)
    # A rolled sink has a smoothly varying slope between the coarse mesh rings.
    # Keep the actual clearances, smooth just the enamel component of the normals.
    grad = np.gradient(gaussian_filter(base, 7.0) + gaussian_filter(h, 1.05), step)
    N = normals(np.stack([-grad[0], -grad[1], np.ones(shape)], axis=2))
    use = (h > 0.00017) & (radius < 0.178) & (r0 > 0.0084)
    if not np.any(use):
        return empty()
    i, j = np.nonzero(use[:-1, :-1] | use[1:, :-1] | use[:-1, 1:] | use[1:, 1:])
    # Transparent upper interface. Terminate its edges under the enamel.
    ids = np.stack(
        [
            i * shape[1] + j,
            (i + 1) * shape[1] + j,
            (i + 1) * shape[1] + j + 1,
            i * shape[1] + j + 1,
        ],
        axis=1,
    )
    keep, rev = np.unique(ids.ravel(), return_inverse=True)
    ids = rev.reshape(-1, 4)
    fs = ids[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3)
    z = np.where(use, zs, base - 0.00020)
    pos = np.dstack([xy, z]).reshape(-1, 3)[keep]
    return pos.astype("f"), fs.astype("i"), N.reshape(-1, 3)[keep].astype("f")


def beads(x, r):
    if len(x) == 0:
        return empty()
    # Octahedra with radial normals. At presentation scale these are subpixel.
    dirs = np.array(
        [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], "f"
    )
    tris = np.array(
        [
            [4, 0, 2],
            [4, 2, 1],
            [4, 1, 3],
            [4, 3, 0],
            [5, 2, 0],
            [5, 1, 2],
            [5, 3, 1],
            [5, 0, 3],
        ],
        "i",
    )
    p = x[:, None, :] + np.asarray(r)[:, None, None] * dirs
    f = tris[None, :, :] + np.arange(len(x), dtype="i")[:, None, None] * 6
    return p.reshape(-1, 3).astype("f"), f.reshape(-1, 3), np.tile(dirs, (len(x), 1))


def bubbles(x, b, ids, d):
    # Unresolved bubbles are clustered into two equal-volume scattering proxies.
    # They inherit the velocity, rise displacement and escape of each packet.
    active = (b[:, 3] > 0.0008) & (radii(x) < 0.181)
    if not active.any():
        return empty()
    idx = ids[active].astype(float)
    volume = b[active, 3] * d**3
    carrier = x[active].copy()
    carrier[:, 2] += b[active, 2]
    v = normals(
        np.stack(
            [np.sin(idx * 57.27), np.sin(idx * 17.383), np.cos(idx * 31.32)], axis=1
        )
    )
    o = v * d * 0.30
    R = np.cbrt(volume * 3 / (8 * np.pi))
    return beads(np.vstack([carrier + o, carrier - o]), np.tile(R, 2))


def extract(path, frame, d):
    source = path / f"{frame:03d}.npz"
    with np.load(source) as f:
        x = f["pos"]
        b = f["phase"]
        ids = f["ids"]
    if not len(x):
        return [empty() for _ in range(4)]
    r = radii(x)
    layer = x[:, 2] - basin(r)
    z = x[:, 2]
    radial = np.linalg.norm(x[:, :2] - ORIGIN[:2], axis=1)
    jet = (radial < 0.018) & (layer > 0.0008) & (z > -0.068)
    wet = (~jet) & (layer < 0.0033) & (r < 0.178)
    free = (~jet) & (~wet) & (r < 0.32)
    return [
        stream(x[jet], d),
        sheet(x[wet], d),
        beads(x[free], np.full(free.sum(), d * 0.62)),
        bubbles(x, b, ids, d),
    ]
