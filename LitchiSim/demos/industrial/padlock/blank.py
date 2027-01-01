"""Stamped brass key. All construction dimensions below are in millimetres."""

import numpy as np

from .keyway import ENTRY, LAND, PIN_PITCH, TIP, profile
from .model import HALF

FACE = (0.840, 0.650, 0.350)
EDGE = (0.930, 0.785, 0.500)
BURNISH = (0.660, 0.455, 0.205)
DIE = (0.340, 0.200, 0.080)


def band(scene, a, b, tint, smooth=False):
    n = len(a)
    i = np.arange(n)
    j = (i + 1) % n
    scene.mesh(
        np.vstack([a, b]) * 0.001,
        np.vstack([np.c_[i, j, n + j], np.c_[i, n + j, n + i]]),
        tint,
        "metal",
        smooth=smooth,
    )


def face(x, yz):
    return np.c_[np.full(len(yz), x), yz]


def bow(scene, neck=0.0, coated=False):
    # Stamp the web as an annulus with the eye near the outer end. Both
    # faces, the outer edge and the inside of the perforation share loops.
    a = np.arange(144) * np.pi / 72.0
    unit = np.c_[np.cos(a), np.sin(a)]
    outline = np.sign(unit) * np.abs(unit) ** 0.82
    outer = np.array([-53.0, 0.0]) + outline * [16.7, 15.6]
    outer[:, 0] -= neck * 1000
    eye = np.array([-61.0 - neck * 1000, 0.0])
    radial = outer - eye
    direction = radial / np.linalg.norm(radial, axis=1)[:, None]

    def edge(d):
        return outer - outline * d

    def hole(d):
        return eye + direction * [4.1 + d, 4.85 + d]

    if coated:
        face_color, edge_color = (0.60, 0.026, 0.036), (0.77, 0.062, 0.043)
        rim_color, line_color = (0.35, 0.014, 0.017), (0.16, 0.006, 0.009)
    else:
        face_color, edge_color, rim_color, line_color = FACE, EDGE, BURNISH, DIE
    half = HALF * 1.0e3
    band(scene, face(-half + 0.43, outer), face(half - 0.43, outer), rim_color, True)
    band(
        scene,
        face(half - 0.28, hole(0.0)),
        face(-half + 0.28, hole(0.0)),
        line_color,
        True,
    )
    for s in [-1, 1]:
        rings = [
            (edge(0.0), -0.43),
            (edge(0.12), -0.145),
            (edge(0.42), 0.025),
            (edge(1.25), 0.025),
            (edge(1.51), -0.18),
            (edge(1.92), -0.18),
            (edge(2.2), 0.0),
            (hole(1.05), 0.0),
            (hole(0.65), 0.065),
            (hole(0.33), 0.065),
            (hole(0.0), -0.28),
        ]
        for (a0, x), (b0, y), c in zip(
            rings[:-1],
            rings[1:],
            [
                rim_color,
                edge_color,
                face_color,
                rim_color,
                line_color,
                edge_color,
                face_color,
                rim_color,
                edge_color,
                edge_color,
            ],
            strict=True,
        ):
            p, q = face(s * (half + x), a0), face(s * (half + y), b0)
            band(scene, p if s == 1 else q, q if s == 1 else p, c)
        # Shallow coined flutes on each thumb rest.
        for y in [-51.6, -49.7, -47.8, -45.9, -44.0]:
            width = 9.5 - 0.21 * abs(y + 51.0)

            def rib(d, y=y - neck * 1000, width=width):
                return np.c_[
                    y + d * unit[:, 0],
                    (width + d) * np.sign(unit[:, 1]) * np.abs(unit[:, 1]) ** 0.4,
                ]

            band(
                scene,
                face(s * (half + 0.003), rib(0.42)),
                face(s * (half + 0.085), rib(0.24)),
                rim_color,
            )
            band(
                scene,
                face(s * (half + 0.085), rib(0.24)),
                face(s * (half + 0.09), rib(0.1)),
                edge_color,
            )


def blade(scene, offset, neck=0.0):
    # Loft a warded section with two asymmetric longitudinal cuts. Tooth
    # depths and spacing come from the GPU pin model.
    tip = TIP * 1.0e3
    pitch = PIN_PITCH * 1.0e3
    sections = [
        (-42.0 - neck * 1000, 7.0, -7.0, 1.43),
        (-38.1 - neck * 1000, 7.0, -7.0, 1.43),
        (-36.0, 5.8, -5.8, 1.43),
        (-34.0, 5.4, -5.4, 1.43),
        (-33.0, 5.4, -5.4, 1.43),
        (-32.3, 6.5, -6.5, 1.43),
        (-28.0, 6.5, -6.5, 1.43),
        (ENTRY * 1000, 6.1, -6.1, 1.25),
        (ENTRY * 1000 + 0.02, 4.6, -4.35, 1.2),
    ]
    for d, h, w in profile()[::-1]:
        y = tip - pitch - d * 1.0e3
        z = (LAND + h - w * offset) * 1.0e3
        bevel = np.clip(1.0 - (tip - y) * 0.6, 0.0, 1.0)
        sections.append((y, z, -4.35 + 1.65 * bevel, 1.2 - 0.42 * bevel))

    def section(y, z, bottom, x):
        # Full asymmetric extrusion including the two milled channels.
        p = [
            (x - 0.28, bottom),
            (x, bottom + 0.28),
            (x, -2.55),
            (x - 0.54, -2.18),
            (x - 0.54, -1.15),
            (x, -0.88),
            (x, 0.12),
            (x - 0.23, 0.35),
            (x - 0.23, 0.73),
            (x, 0.89),
            (x, z - 0.26),
            (x - 0.26, z),
            (-x + 0.26, z),
            (-x, z - 0.26),
            (-x, 0.4),
            (-x + 0.52, 0.13),
            (-x + 0.52, -0.93),
            (-x, -1.2),
            (-x, bottom + 0.25),
            (-x + 0.25, bottom),
        ]
        return np.array([[a, y, b] for a, b in p])

    loops = np.array([section(*r) for r in sections])
    tints = [
        EDGE,
        FACE,
        BURNISH,
        DIE,
        EDGE,
        FACE,
        BURNISH,
        BURNISH,
        EDGE,
        FACE,
        EDGE,
        EDGE,
        EDGE,
        FACE,
        BURNISH,
        DIE,
        EDGE,
        FACE,
        EDGE,
        BURNISH,
    ]
    n = loops.shape[1]
    for j, c in enumerate(tints):
        i = np.arange(len(loops) - 1) * 2
        faces = np.vstack((np.c_[i, i + 2, i + 1], np.c_[i + 1, i + 2, i + 3]))
        scene.mesh(loops[:, [j, (j + 1) % n]].reshape(-1, 3) * 0.001, faces, c, "metal")
    tip_face = loops[-1]
    i = np.arange(n)
    scene.mesh(
        np.vstack([tip_face, tip_face.mean(0)]) * 0.001,
        np.c_[i, (i + 1) % n, np.full(n, n)],
        BURNISH,
        "metal",
    )
