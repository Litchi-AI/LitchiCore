"""Cut and weld a box-bottom PE shopping carrier with two integral handle loops."""

import numpy as np

FPS = 24
DURATION = 6.0


def pattern(cell):
    """Return assembly positions, planar triangle corners, grip nodes and print coordinates.

    Each panel is measured in its own flat chart. Matching lattice addresses
    weld the base, sides and handle crowns without adding coincident sheets.
    """
    if not np.isfinite(cell) or not 0.003 <= cell <= 0.012:
        raise ValueError("cell_m must be within [0.003, 0.012] for the handle pattern")
    nx, ny, nz, strap, reach = (round(length / cell) for length in (0.24, 0.128, 0.216, 0.048, 0.128))
    dx, dy, dz = 0.24 / nx, 0.128 / ny, 0.216 / nz
    arc = 0.128 / reach
    positions, faces, corners, chart = [], [], [], []
    lookup = {}
    grips = [[], []]

    def index(i, j, k):
        key = (i, j, k)
        if key in lookup:
            return lookup[key]
        x, y, z = i * dx - 0.12, j * dy - 0.064, k * dz
        if k > nz:
            u = (k - nz) / reach
            # Fold the two ends of a strip together at the crown. Its material
            # length stays .128 m on each side of the transverse weld.
            y *= 1 - u
            z = 0.216 + u * np.sqrt(0.128**2 - 0.064**2)
        if k == nz + reach:
            key = (i, 0, k)
            if key in lookup:
                return lookup[key]
            if abs(abs(x) - 0.096) < 0.017:
                grips[int(x > 0)].append(len(positions))
        # Shallow manufacturing creases in the starting placement only.
        weight = np.sin(np.pi * min(k, nz) / nz)
        y += weight * (0.0018 * np.sin(113 * x + 5 * z) + 0.0011 * np.sin(182 * x - 32 * z))
        x += weight * 0.0016 * np.sin(83 * y + 18 * z)
        lookup[key] = len(positions)
        positions.append((x, y, z + 0.003))
        chart.append((i / nx, j / ny, k / nz))
        return lookup[key]

    def panel(nu, nv, point, du, dv, flip=False, cut=False):
        for v in range(nv):
            for u in range(nu):
                if cut and v >= nz:
                    # Round the two inner returns at the throat.
                    extra = (3, 2, 1, 1)[v - nz] if v - nz < 4 else 0
                    if strap + extra <= u < nu - strap - extra:
                        continue
                ids = [index(*point(u + a, v + b)) for a, b in ((0, 0), (1, 0), (1, 1), (0, 1))]
                h = arc if cut and v >= nz else dv
                uv = [(0, 0), (du, 0), (du, h), (0, h)]
                tris = ((0, 1, 2), (0, 2, 3)) if (u + v) % 2 == 0 else ((0, 1, 3), (1, 2, 3))
                for tri in tris:
                    order = tri[::-1] if flip else tri
                    faces.append([ids[q] for q in order])
                    corners.append([uv[q] for q in order])

    panel(nx, ny, lambda i, j: (i, j, 0), dx, dy, flip=True)
    for j in (0, ny):
        panel(nx, nz + reach, lambda i, k: (i, j, k), dx, dz, flip=bool(j), cut=True)
    for i in (0, nx):
        panel(ny, nz, lambda j, k: (i, j, k), dy, dz, flip=not i)
    chart = np.array(chart)
    return dict(
        points=np.array(positions),
        tris=np.array(faces, np.int32),
        s=chart[:, 0],
        chart=chart,
        corners=np.array(corners),
        grips=np.array(grips, np.int32),
    )


def tracks(grid, motion, frames):
    """Collect, lift, transfer and lower the two jaws. There is no motion track for the load."""
    time = np.arange(frames + 1) / FPS

    def ramp(start, end):
        u = np.clip((time - start) / (end - start), 0.0, 1.0)
        return u**3 * (10 - 15 * u + 6 * u**2)

    gather = ramp(0.32, 1.36) - ramp(4.64, 5.64)
    lift = ramp(0.88, 2.00) - ramp(3.90, 5.16)
    travel = ramp(2.00, 3.55)
    x = motion["travel_m"] * (travel - 0.5)
    z = motion["lift_m"] * lift - 0.025 * (1 - gather)
    spacing = 0.192 + gather * (motion["collected_spacing_m"] - 0.192)
    targets = np.broadcast_to(grid["points"][grid["grips"]], (len(time), *grid["grips"].shape, 3)).copy()
    centers = targets.mean(axis=2)
    for side, sign in enumerate((-1, 1)):
        targets[:, side, :, 0] += (x + sign * spacing / 2 - centers[:, side, 0])[:, None]
        targets[:, side, :, 1] += (0.018 * np.sin(np.pi * travel) + sign * 0.009 * gather)[:, None]
        targets[:, side, :, 2] += (z + sign * 0.010 * np.sin(np.pi * travel))[:, None]
    return targets.astype(np.float32)
