"""Moulded parts, drilled beads and the deforming fibre bundles in tool coordinates."""

import numpy as np

from litchisim.render.ovrtx.workshop import tube, verts

from .surfaces import filament_finish
from .scene import (
    CREST,
    DEPTH,
    FLOOR,
    LENGTH,
    MM,
    PITCH,
    PROFILE,
    RAMP,
    ROUND,
    START,
    STRIPS,
    TOE,
    WALL,
    WIDTH,
    N,
    bending,
    corner,
    height,
)

IVORY = (0.809, 0.799, 0.717)
SHELL = (0.714, 0.733, 0.711)
EDGE = (0.063, 0.102, 0.11)
GRIP = (0.045, 0.155, 0.164)
BEADS = [
    (0.81, 0.032, 0.041),
    (0.94, 0.25, 0.013),
    (0.99, 0.65, 0.025),
    (0.009, 0.53, 0.324),
    (0.012, 0.255, 0.72),
    (0.289, 0.055, 0.622),
    (0.818, 0.055, 0.327),
    (0.021, 0.045, 0.097),
    (0.92, 0.89, 0.706),
    (0.066, 0.556, 0.805),
    (0.41, 0.67, 0.037),
]


def panels(rows, cols, *, loop=False, caps=False):
    """Triangle strips around sections, optionally closing the profile."""
    i = np.arange((rows if loop else rows - 1) * cols)
    j = np.where(i % cols == cols - 1, i - cols + 1, i + 1)
    f = np.vstack((np.c_[i, j, j + cols], np.c_[i, j + cols, i + cols])) % (rows * cols)
    if caps:
        a = np.arange(1, cols - 1)
        cap = np.c_[a * 0, a, a + 1]
        f = np.vstack([f, cap[:, ::-1], cap + (rows - 1) * cols])
    return f


def rounded(sc, xyz, dimensions, r, c, finish="", bevel=None):
    """Rounded rectangular moulding with tangent transition to the end faces."""
    x, y, z = np.array(dimensions) * 0.5
    b = bevel if bevel is not None else min(0.7 * r, 0.66 * z)
    t = np.concatenate([i * np.pi / 2 + np.linspace(0, np.pi / 2, 9) for i in range(4)])
    u = np.c_[np.cos(t), np.sin(t)]
    arc = np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]]).repeat(9, axis=0) * [
        x - r,
        y - r,
    ]
    v = []
    for side in [-1, 1]:
        for a in np.linspace(0, np.pi * 0.5, 5)[::side]:
            width = r - b + b * np.cos(a)
            v.append(
                np.c_[arc + width * u, np.full(len(t), side * (z - b + b * np.sin(a)))]
            )
    sc.mesh(
        (np.vstack(v) + xyz) * MM,
        panels(len(v), len(t), caps=True),
        c,
        finish,
        smooth=True,
    )


def pan(sc):
    sc.parent = sc.anchor(sc.m.body("pan").id)
    # Follow the same envelope as the four collision segments at each return.
    points = [[-5, WIDTH]]
    for side in (1, -1):
        for a in np.linspace(0, np.pi / 2, 19)[::-side]:
            points.append(corner(side, a, ROUND))
    points.append([-5, -WIDTH])
    path = np.array(points)
    floor = path.copy()
    floor[[0, -1], 0] = -RAMP
    v = np.vstack([np.c_[floor, np.full(len(floor), z)] for z in [0, FLOOR]])
    sc.mesh(v * MM, panels(2, len(floor), caps=True), IVORY)
    # Inward normals, a self-returning rim and a small radius where dirt
    # would otherwise lodge at the wall of the scoop.
    normal = np.c_[-np.gradient(path, axis=0)[:, 1], np.gradient(path, axis=0)[:, 0]]
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    h = height(path[:, 0])
    strips = []
    for w, z in [
        (0, 0),
        (0, h - 1.1),
        (0.2, h - 0.45),
        (0.58, h - 0.12),
        (WALL / 2, h),
        (WALL - 0.42, h - 0.22),
        (WALL, h - 0.81),
        (WALL, FLOOR + 1.2),
        (WALL + 0.35, FLOOR + 0.35),
        (WALL + 1.2, FLOOR),
        (WALL + 1.2, 0),
    ]:
        strips.append(np.c_[path + w * normal, np.broadcast_to(z, h.shape)])
    hull = np.stack(strips, axis=1)
    sc.mesh(
        hull.reshape(-1, 3) * MM,
        panels(len(path), len(strips), caps=True),
        IVORY,
        smooth=True,
    )
    # Separate rubber edge with a shallow bevel.
    section = np.array(
        [[-RAMP, 0], [0, 0], [0, TOE], [-RAMP + 0.65, CREST], [-RAMP, CREST]]
    )
    v = np.vstack(
        [
            np.c_[section[:, 0], np.full(len(section), y), section[:, 1]]
            for y in [WIDTH, -WIDTH]
        ]
    )
    sc.mesh(v * MM, panels(2, len(section), caps=True), EDGE, "rubber")
    for x in (-14, -16):
        z = TOE - x * (CREST - TOE) / RAMP
        rounded(
            sc,
            [x, 0, z - 0.01],
            [0.4, 2 * WIDTH - 1, 0.19],
            0.18,
            (0.095, 0.137, 0.143),
            "rubber",
        )
    # Two-shot palm grip with narrow mould seams.
    rounded(sc, [-DEPTH - 58, 0, 18], [116, 45.55, 28], 11, IVORY, bevel=5.8)
    rounded(sc, [-DEPTH - 58, 0, 18], [115, 46, 17.6], 11, GRIP, "rubber", bevel=1.8)
    rounded(sc, [-DEPTH - 58, 0, 31.3], [95, 28, 1.7], 9, SHELL)
    for i in range(-3, 4):
        rounded(
            sc, [-DEPTH - 58 + i * 4, 0, 32.18], [1.75, 21 - abs(i), 0.62], 0.8, IVORY
        )
    # The socket ties the top of the handle into the back return.
    rounded(sc, [-DEPTH - 5, 0, 17.5], [13, 47, 29], 4, IVORY)


def head(sc):
    sc.parent = sc.anchor(sc.m.body("brush").id)
    rounded(sc, [0, 0, LENGTH + 5], [45.65, 124, 10], 13, IVORY, bevel=2.1)
    rounded(sc, [0, 0, LENGTH + 10], [45.82, 123.6, 1.25], 13, EDGE, "rubber")
    rounded(sc, [0, 0, LENGTH + 17], [46, 123.5, 16], 14, GRIP, "rubber", bevel=2.35)
    rounded(sc, [0, 0, LENGTH + 24], [45.75, 123.5, 12], 14, IVORY, bevel=5.4)
    rounded(sc, [0, 0, LENGTH + 29.69], [27.4, 89, 1.05], 13, SHELL)
    for i in range(-4, 5):
        rounded(
            sc,
            [0, 5 * i, LENGTH + 30.28],
            [19.8 - 0.34 * i * i, 2.55, 0.84],
            1.15,
            IVORY,
        )
    for side in (-1, 1):
        for i in range(-7, 8):
            a = np.array(
                [
                    [side * 22.88, 4.6 * i + y, LENGTH + z]
                    for y, z in [(0, 11), (0.66, 14), (0, 17.2)]
                ]
            )
            sc.mesh(
                *tube(a * MM, 0.0003, 8), (0.063, 0.198, 0.191), "rubber", smooth=True
            )


def beads(sc):
    rng = np.random.default_rng(141)
    t = np.linspace(0, 2 * np.pi, 36, endpoint=False)
    # A through bore with chamfered lips, and the same exterior as the contact hull.
    rings = [(1.85, -2.88), (2.02, -3.1), *PROFILE, (2.02, 3.1), (1.85, 2.88)]
    v = np.vstack(
        [np.c_[r * np.cos(t), r * np.sin(t), np.full(len(t), z)] for r, z in rings]
    )
    f = panels(len(rings), len(t), loop=True)
    order = rng.permutation(np.arange(N) % len(BEADS))
    for i, shade in enumerate(order):
        sc.parent = sc.anchor(sc.m.body(f"bead{i}").id)
        sc.mesh(v * MM, f, BEADS[shade], smooth=True)


def fibres(sc, young):
    """Draw a flared cluster with fine outer strands at each brush socket."""
    _, mode = bending(young)
    v = sc.poses[:, 72:START].reshape(len(sc.poses), STRIPS, 2)
    rng = np.random.default_rng(304)
    groups = [[], [], []]
    for j in range(STRIPS):
        for x in [-12.6, -4.2, 4.2, 12.6]:
            for y in [-3, 3]:
                yc = (j - (STRIPS - 1) / 2) * PITCH + y
                groups[0].append((j, x, yc, 2.77, 0.0, 0.0))
                for t in np.linspace(0, 2 * np.pi, 13, endpoint=False) + rng.uniform():
                    u, w = rng.normal(2.93, 0.33) * np.array([np.cos(t), np.sin(t)])
                    groups[rng.choice([1, 2], p=[0.74, 0.26])].append(
                        (
                            j,
                            x + u,
                            yc + w,
                            rng.uniform(0.19, 0.46),
                            rng.normal(0, 0.59),
                            rng.uniform(0, 0.78),
                        )
                    )
    for m, (strands, shade) in enumerate(
        zip(
            groups,
            [(0.016, 0.020, 0.024), (0.037, 0.045, 0.049), (0.126, 0.121, 0.113)],
            strict=True,
        )
    ):
        # Interpolate curvature along the bristle. Tips move by the recorded
        # lateral displacement and normal compression. No keyframed bends.
        steps = 7 if m == 0 else 5
        sides = 10 if m == 0 else 4
        t = np.linspace(0, 1, steps)[None, :, None]
        u = np.arange(sides)[None, None, :] * 2 * np.pi / sides
        j, x, y, r, drift, short = np.array(strands).T[:, :, None, None]
        ring = r * (0.74 + 0.26 * t)
        x0 = (
            x * (0.79 + 0.21 * t)
            + ring * np.cos(u) * (1.39 if m == 0 else 1)
            + drift * (1 - t)
        )
        y0 = y + ring * np.sin(u)
        z0 = LENGTH * (1 - t) + short * t
        base = np.stack(np.broadcast_arrays(x0, y0, z0), axis=-1).reshape(-1, 3) * MM
        faces = panels(steps, sides, caps=True)[:, ::-1]
        faces = (
            faces[None] + np.arange(len(j))[:, None, None] * steps * sides
        ).reshape(-1, 3)
        mesh = sc.geo(None, faces, shade, "rubber", sc.parent)
        if m == 0:
            filament_finish(sc, mesh, shade, faces, steps, sides)
        idx = j.ravel().astype(int)
        shape = np.repeat(
            np.interp(t.ravel(), np.linspace(0, 1, len(mode)), mode), sides
        )
        lengths = np.repeat(t.ravel(), sides)
        xyz = base.copy()
        for frame, q in enumerate(v):
            xyz[:, 0] = base[:, 0] + (q[idx, 0, None] * shape).ravel()
            xyz[:, 2] = base[:, 2] + (q[idx, 1, None] * lengths).ravel()
            mesh.GetPointsAttr().Set(verts(xyz), frame)
