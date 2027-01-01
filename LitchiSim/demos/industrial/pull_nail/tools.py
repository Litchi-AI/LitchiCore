"""Forged tool, zinc nail, and the opening in the oak offcut."""

import numpy as np
from pxr import UsdGeom, Vt

from demos.household.bead_sweeping.tools import panels, rounded
from demos.industrial.measure_board.finishes import coords
from demos.industrial.measure_board.surfaces import stage
from litchisim.render.ovrtx.workshop import verts

from .scene import BORE, CHEEK, GRAB, NAIL, PRONG, WIDTH, M, T

IRON = (0.33, 0.37, 0.39)
POLISH = (0.56, 0.60, 0.636)
ZINC = (0.415, 0.446, 0.47)
BLACK = (0.014, 0.019, 0.021)
BAND = (0.026, 0.069, 0.076)
BRASS = (0.805, 0.38, 0.032)
RECESS = (0.127, 0.151, 0.162)
CORNERS = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
RING = 32


def opening():
    """Lip and bore of the nail hole in board coordinates, one row per angle."""
    # Four flat contact walls approximate the round hole. Flare the end
    # fibres slightly where the nail passes through the surface.
    center = np.array([NAIL, 0])
    theta = np.arange(RING) * (2 * np.pi / RING) - 0.75 * np.pi
    ray = np.c_[np.cos(theta), np.sin(theta)]
    mouth = center + BORE * ray
    grain = 1 + 0.045 * np.sin(9 * theta) + 0.051 * np.sin(15 * theta)
    return center + ray * grain[:, None] * [2.08, 1.89], mouth


def pierce(p, f, sign, lip):
    """Replace the centre quad of the upper or lower board face with a ring around the lip."""
    far = np.amax(abs(p[:, :2]), axis=0) - 0.55
    corners = [np.argmin(np.linalg.norm(p[:, :2] - r * far, axis=1)) for r in CORNERS]
    keep = f[~np.all(np.isin(f, corners), axis=1)]
    assert len(keep) == len(f) - 2
    inner = np.arange(len(p), len(p) + RING)
    surround = []
    for i, c in enumerate(corners):
        start = 8 * i - 4
        surround.append([c, corners[(i + 1) % 4], inner[start + 8]])
        for j in range(start, start + 8):
            surround.append([c, inner[j + 1], inner[j]])
    faces = np.vstack((keep, np.asarray(surround)[:, :: int(sign)]))
    return np.vstack((p, np.c_[lip, np.full(RING, sign * T / 2)])), faces


def lining(sc, stock, lip, mouth):
    wall = np.vstack(
        [np.c_[mouth, np.full(RING, z)] for z in (T / 2 - 0.43, -T / 2 + 0.43)]
    )
    sc.mesh(wall * M, panels(2, RING), (0.085, 0.034, 0.012), "", stock)
    for side in (-1, 1):
        flare = np.vstack(
            (
                np.c_[lip, np.full(RING, side * T / 2)],
                np.c_[mouth, np.full(RING, side * (T / 2 - 0.43))],
            )
        )
        sc.mesh(
            flare * M, panels(2, RING)[:, ::side], (0.334, 0.172, 0.066), "", stock
        )


def plank(sc):
    # Reuse the rounded edges, end grain, and continuous board-space UVs.
    stage(sc)
    stock = sc.anchor(sc.m.body("stock").id)
    lip, mouth = opening()
    for child in sc.s.GetPrimAtPath(stock).GetChildren():
        mesh = UsdGeom.Mesh(child)
        p = np.asarray(mesh.GetPointsAttr().Get()) / M
        if np.ptp(p[:, 2]) > 1.0:
            continue
        sign = np.sign(p[0, 2])
        f = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
        points, faces = pierce(p, f, sign, lip)
        normals = np.vstack(
            (mesh.GetNormalsAttr().Get(), np.tile([0, 0, sign], (RING, 1)))
        )
        mesh.GetPointsAttr().Set(verts(points * M))
        mesh.GetNormalsAttr().Set(verts(normals))
        mesh.GetFaceVertexCountsAttr().Set(
            Vt.IntArray.FromNumpy(np.full(len(faces), 3, "i"))
        )
        mesh.GetFaceVertexIndicesAttr().Set(
            Vt.IntArray.FromNumpy(np.asarray(faces, "i").ravel())
        )
        coords(mesh, points[:, :2] / [366, 172] + 0.5)
    lining(sc, stock, lip, mouth)


def turned(sc, sections, colour, axis="z", n=64):
    # Each section is (axis coordinate, radius, offset of the face).
    a = np.arange(n) * 2 * np.pi / n
    v = np.vstack(
        [
            np.c_[r * np.cos(a), r * np.sin(a) + off, np.full(n, s)]
            for s, r, off in sections
        ]
    )
    if axis == "x":
        v = v[:, [2, 0, 1]]
    sc.mesh(v * M, panels(len(sections), n, caps=True), colour, "metal", smooth=True)


def nail(sc):
    sc.parent = sc.anchor(sc.m.body("nail").id)
    # The collision capsule uses a rounded tip. A tapered point and stamped rim
    # share the same end planes and maximum diameter in the close view.
    turned(
        sc,
        [
            (0, 0.06, 0),
            (2.75, 1.5, 0),
            (30.95, 1.5, 0),
            (31.65, 1.62, 0),
            (32, 2.05, 0),
        ],
        ZINC,
        n=32,
    )
    turned(
        sc,
        [
            (32, 2.0, 0),
            (32, 5.0, 0),
            (32.24, 5.25, 0),
            (33.39, 5.25, 0),
            (33.7, 4.83, 0),
            (33.7, 4.4, 0),
            (33.7, 0.2, 0),
        ],
        ZINC,
        n=32,
    )
    # Fine upset pattern on the flat of the nail head.
    for i in range(-6, 7):
        h = 0.69 * i
        span = 2 * np.sqrt(4.54**2 - h * h)
        sc.box(
            M * np.array([h, 0, 33.703]),
            M * np.array([0.089, span, 0.041]),
            POLISH,
            "metal",
        )
        sc.box(
            M * np.array([0, h, 33.702]),
            M * np.array([span, 0.089, 0.041]),
            POLISH,
            "metal",
        )
    for z in [28.4, 29.2, 30.0, 30.8]:
        turned(sc, [(z, 1.49, 0), (z + 0.15, 1.56, 0), (z + 0.27, 1.5, 0)], ZINC, n=32)
    sc.parent = "/World"


def forge(sc, sections, colour=IRON, axis="x"):
    # Rounded rectangles sweep the same sections as the convex collision parts.
    angles = np.concatenate(
        [i * np.pi / 2 + np.linspace(0, np.pi / 2, 7) for i in range(4)]
    )
    unit = np.c_[np.cos(angles), np.sin(angles)]
    corners = np.repeat([[1, 1], [-1, 1], [-1, -1], [1, -1]], 7, axis=0)
    rows = []
    for x, l, r, b, t, radius in sections:
        half = np.array([r - l, t - b]) * 0.5
        yz = [l, b] + half + (half - radius) * corners + unit * radius
        rows.append(np.c_[np.full(len(unit), x), yz])
    v = np.vstack(rows)
    if axis == "z":
        v = v[:, [1, 2, 0]]
    sc.mesh(
        v * M, panels(len(rows), len(unit), caps=True), colour, "metal", smooth=True
    )


def hammer(sc):
    sc.finishes[IRON, "metal"] = (
        0.118,
        {"maps": "metal", "metal": 0.77, "rough": 0.325},
    )
    sc.finishes[POLISH, "metal"] = (
        0.078,
        {"maps": "mould", "metal": 0.83, "rough": 0.227},
    )
    sc.finishes[ZINC, "metal"] = (
        0.067,
        {"maps": "mould", "metal": 0.64, "rough": 0.29},
    )
    sc.finishes[BLACK, "rubber"] = (0.071, {"maps": "rubber", "rough": 0.65})
    sc.finishes[BAND, "rubber"] = (0.05, {"maps": "mould", "rough": 0.48})
    sc.parent = sc.anchor(sc.m.body("hammer").id)
    for sign in [-1, 1]:
        rails = []
        for x, b, t, inner, outer in PRONG:
            lo, hi = sorted((inner * sign, outer * sign))
            if x == PRONG[0, 0]:
                rails.append((x, lo + 0.21, hi - 0.21, b + 0.23, t - 0.23, 0.35))
                x += 0.30
            rails.append((x, lo, hi, b, t, 0.46))
        forge(sc, rails)
    forge(
        sc,
        [
            (x, -w, w, b, t, r)
            for (x, b, t, w), r in zip(
                CHEEK, [0.48, 1.1, 1.65, 1.85, 1.9, 1.77, 1.46, 1.1], strict=True
            )
        ],
    )
    turned(
        sc,
        [
            (21, 10.1, 20.7),
            (24, 9.55, 22.0),
            (27, 8.98, 23.4),
            (30, 8.72, 24.1),
            (33, 8.95, 25.0),
            (36, 10.4, 27.8),
            (37.5, 11.55, 29.5),
        ],
        IRON,
        "x",
    )
    turned(
        sc,
        [
            (36.0, 11.5, 29.5),
            (36.7, 12.6, 29.5),
            (37.2, 12.8, 29.5),
            (46.65, 12.8, 29.5),
            (47.55, 12.1, 29.5),
            (48, 11.45, 29.5),
            (48, 10.75, 29.5),
            (48, 0.3, 29.5),
        ],
        POLISH,
        "x",
    )
    # Forged socket and a gently waisted flat steel shaft.
    forge(
        sc,
        [
            (z, -x, x, -y, y, r)
            for z, x, y, r in [
                (20, 14.9, 10.5, 5),
                (28, 13.15, 10.1, 4.6),
                (33, 11.4, 8.72, 4.1),
                (41, 9.67, 7.33, 3.6),
                (85, 8.5, 6.9, 3.16),
                (132, 9.0, 7.2, 3.35),
                (162, 9.7, 7.4, 3.65),
                (168, 9.7, 7.4, 3.65),
            ]
        ],
        axis="z",
    )
    # Long inset forging marks on both flats.
    for sign in (-1, 1):
        rounded(
            sc,
            [0, sign * 7.04, 96.7],
            [8.6, 0.55, 82.0],
            0.23,
            RECESS,
            "metal",
        )
    rounded(sc, [0, 0, GRAB], [35.6, 2 * WIDTH, 114], 8.4, BLACK, "rubber", bevel=4.8)
    for h in (167.0, 271.0):
        rounded(sc, [0, 0, h], [36.25, 33.35, 8.4], 8.6, BAND, "rubber", bevel=1.5)
        rounded(sc, [0, 0, h], [36.35, 33.45, 1.55], 8.6, BRASS, "metal", bevel=0.28)
    for h in np.arange(175, 266, 6):
        rounded(sc, [0, 0, h], [35.93, 33.08, 1.48], 8.5, BAND, "rubber", bevel=0.61)
    sc.parent = "/World"
