"""Harness fixture and articulated operator. All dimensions are metres."""

from __future__ import annotations

import numpy as np
import trimesh

from litchisim.assets.curves import tube_mesh

from .cinch import ANGLE, RIDGE, THROAT, N
from .ovrtx_stage import strap_mesh

GRAPHITE = (0.037, 0.054, 0.068)
SLATE = (0.079, 0.125, 0.162)
ALUMINIUM = (0.46, 0.53, 0.57)
TEAL = (0.031, 0.266, 0.294)
BRASS = (0.61, 0.294, 0.056)
GOLD = (1.0, 0.495, 0.037)
ROD_COLORS = (
    (0.035, 0.050, 0.075),
    (0.315, 0.063, 0.022),
    (0.017, 0.143, 0.217),
    (0.119, 0.165, 0.185),
    (0.04, 0.056, 0.064),
)


def box(center, size):
    m = trimesh.creation.box(extents=size)
    m.unmerge_vertices()
    return m.apply_translation(center)


def shaft(center, radius, length, axis=0, count=36):
    m = trimesh.creation.cylinder(radius, length, sections=count)
    m.apply_transform(trimesh.geometry.align_vectors([0, 0, 1], np.eye(3)[axis]))
    return m.apply_translation(center)


def block(name, frame, rgb, items, metal=0.0):
    return name, frame, rgb, trimesh.util.concatenate(items), metal


def fixture(c):
    p = c.p
    # An extrusion table with twin combs holding the ferrules in fixed sockets.
    yield block(
        "table", "static", SLATE, [box((0, -0.444, -0.035), (1.74, 1.72, 0.066))]
    )
    yield block(
        "deck",
        "static",
        (0.30, 0.346, 0.36),
        [box((0, 0.025 * i, -0.0011), (1.71, 0.0238, 0.0022)) for i in range(-51, 17)],
        0.44,
    )
    yield block(
        "back",
        "static",
        (0.121, 0.18, 0.185),
        [
            box((0, 0.43, 0.45), (2.8, 0.046, 1.05)),
            box((-0.89, -0.45, 0.45), (0.048, 1.8, 1.05)),
        ],
    )
    yield block(
        "frame",
        "static",
        ALUMINIUM,
        [
            box((-0.856, v, 0.455), (0.017, 0.019, 1.02))
            for v in (-1.18, -0.78, -0.38, 0.02, 0.38)
        ]
        + [
            box((v, 0.4, 0.455), (0.021, 0.018, 1.02))
            for v in (-0.63, -0.23, 0.17, 0.57)
        ],
        0.5,
    )
    for side in (-1, 1):
        x = p["span"] * 0.5 * side
        y = x + 0.023 * side
        z = p["support_z"]
        yield block(
            f"bearing_{side}",
            "static",
            GRAPHITE,
            [
                box((y, 0, 0.008), (0.094, 0.17, 0.016)),
                box((y, 0, 0.045), (0.031, 0.052, 0.064)),
                shaft((y, 0, z), 0.055, 0.026),
            ],
        )
        yield block(
            f"comb_{side}",
            "static",
            TEAL,
            [
                shaft((y - 0.015 * side, 0, z), 0.051, 0.007),
                box((y, 0, 0.068), (0.044, 0.078, 0.016)),
            ],
            0.07,
        )
        yield block(
            f"screws_{side}",
            "static",
            ALUMINIUM,
            [
                shaft((y + u * 0.034, v * 0.069, 0.019), 0.0058, 0.006, 2, 6)
                for u in (-1, 1)
                for v in (-1, 1)
            ],
            0.76,
        )
        for j in range(N):
            a = (j + 0.5) * ANGLE
            v, h = -p["pitch_radius"] * np.sin(a), z + p["pitch_radius"] * np.cos(a)
            yield block(
                f"collar_{side}_{j}",
                "static",
                BRASS,
                [
                    shaft((x + 0.003 * side, v, h), 0.0085, 0.010, 0, 6),
                    shaft((x - 0.005 * side, v, h), 0.007, 0.006),
                ],
                0.51,
            )
            yield block(
                f"boot_{side}_{j}",
                "static",
                GRAPHITE,
                [shaft((x - 0.009 * side, v, h), 0.0068, 0.006)],
                0.15,
            )
    x0, y0, z0 = p["base"]
    yield block(
        "foot",
        "static",
        GRAPHITE,
        [
            shaft((x0, y0, z0 - 0.006), 0.123, 0.012, 2),
            shaft((x0, y0, z0 + 0.002), 0.11, 0.004, 2),
        ],
    )
    yield block(
        "mount_bolts",
        "static",
        ALUMINIUM,
        [
            shaft(
                (x0 + 0.096 * np.cos(a), y0 + 0.096 * np.sin(a), z0 + 0.006),
                0.0065,
                0.005,
                2,
                6,
            )
            for a in np.arange(8) * np.pi / 4
        ],
        0.58,
    )
    yield from c.robot.parts
    # The housing clears the cable tangent and encloses a 2.7 mm high tunnel.
    yield block(
        "lock",
        "slot",
        GOLD,
        [
            box((0, -THROAT, 0.00262), (0.012, 0.008, 0.0025)),
            box((0, -THROAT, -0.00262), (0.012, 0.008, 0.0025)),
            box((0, -0.008, -0.00464), (0.009, 0.004, 0.0026)),
            *[box((s * 0.0052, -THROAT, 0), (0.0016, 0.008, 0.006)) for s in (-1, 1)],
        ],
    )
    yield block(
        "pawl",
        "slot",
        (0.76, 0.244, 0.012),
        [box((0, -0.007, 0.00123), (0.006, 0.0016, 0.00085))],
    )


def frames(c, f):
    ident = np.array([0.0, 0.0, 0.0, 1.0])
    return {
        "static": (np.zeros(3), ident),
        "slot": (f.slot, ident),
        **c.robot.transforms(f.frame),
    }


def ribbon(c, f):
    p = c.p
    vertices, faces = strap_mesh(f.points, f.side, f.normal, p["width"], p["thickness"])
    sections = vertices.reshape(-1, 4, 3)
    tip = np.minimum(1.0, 0.58 + 0.42 * (p["length"] - c.material) / 0.006)
    sections[:, :, 0] *= tip[:, None]
    # Teeth travel with material points, including as they pass through the slot.
    mask = np.arange(len(f.points)) % p["samples_per_tooth"] == 0
    mask &= c.material < p["length"] - 0.004
    sections[mask, 2:4] += f.normal[mask, None, :] * RIDGE
    return vertices, faces


def flexible(c, f):
    for i, points in enumerate(f.rods):
        yield f"lead_{i}", ROD_COLORS[i], *tube_mesh(points, c.radius, 24)
    yield "strap", GOLD, *ribbon(c, f)
