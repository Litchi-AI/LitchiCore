"""A bench with a padded lead tray and crimping supplies, in metres."""

import numpy as np
import trimesh

from .pickup import (
    LIP_HALF,
    LIP_OFFSET,
    PAD_HALF,
    PLUG_HALF,
    STOP_HALF,
    STOP_OFFSET,
    TRAY,
    walls,
)


def box(center, size):
    return trimesh.creation.box(extents=size).apply_translation(center)


def cylinder(center, r, h, axis=2, n=32):
    obj = trimesh.creation.cylinder(r, h, sections=n)
    if axis != 2:
        obj.apply_transform(trimesh.geometry.align_vectors([0, 0, 1], np.eye(3)[axis]))
    return obj.apply_translation(center)


def mesh(frontend, key, parts, color, static=False):
    m = trimesh.util.concatenate(parts)
    frontend.add_mesh(key, m.vertices, m.faces, color=color, solid=True)
    if static:
        frontend.update_pose(key, np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0]))


BLACK = (0.028, 0.036, 0.048)
GRAPHITE = (0.075, 0.102, 0.135)
ALLOY = (0.44, 0.51, 0.57)
BLUE = (0.035, 0.19, 0.32)
BRASS = (0.86, 0.49, 0.108)


def workbench(fe, cfg):
    def paint(key, parts, rgb):
        mesh(fe, "bench/" + key, parts, rgb, True)

    x, y, w, d, h = TRAY
    paint("top", [box((-0.07, 0, -0.047), (1.58, 1.08, 0.07))], (0.405, 0.315, 0.215))
    paint("floor", [box((0, 0, -0.84), (5, 5, 0.03))], (0.11, 0.145, 0.165))
    paint("panel", [box((0, 0.63, -0.04), (4, 0.065, 2.8))], (0.185, 0.235, 0.259))
    paint(
        "uprights",
        [
            box((u, 0.583, 0.38), (0.032, 0.035, 1.04))
            for u in (-0.76, -0.26, 0.24, 0.74)
        ],
        ALLOY,
    )
    paint(
        "shelf",
        [
            box((0, 0.492, 0.22), (1.6, 0.208, 0.019)),
            box((0, 0.392, 0.199), (1.6, 0.013, 0.025)),
        ],
        (0.10, 0.159, 0.18),
    )
    # Open parts bins with a lowered lip and handle.
    for row in range(2):
        for j in range(7):
            u, v, z = -0.65 + j * 0.222, 0.444, row * 0.241 - 0.012
            color = BLUE if (j + row) % 3 else (0.073, 0.265, 0.258)
            paint(
                f"bin{row}_{j}",
                [
                    box((u, v, z + 0.006), (0.21, 0.225, 0.012)),
                    box((u, v + 0.106, z + 0.076), (0.21, 0.012, 0.151)),
                    box((u, v - 0.107, z + 0.035), (0.21, 0.011, 0.064)),
                    *[
                        box((u + side * 0.10, v, z + 0.076), (0.010, 0.224, 0.151))
                        for side in (-1, 1)
                    ],
                    box((u, v - 0.111, z + 0.068), (0.207, 0.015, 0.007)),
                ],
                color,
            )
            paint(
                f"pull{row}_{j}",
                [box((u, v - 0.115, z + 0.039), (0.097, 0.007, 0.024))],
                (0.32, 0.38, 0.40),
            )
    bx, by, _ = cfg["robot"]["base_position"]
    paint("panda_plinth", [box((bx, by, -0.006), (0.208, 0.19, 0.012))], GRAPHITE)
    paint(
        "studs",
        [
            cylinder((bx + a * 0.083, by + b * 0.074, 0.003), 0.006, 0.006, n=6)
            for a in (-1, 1)
            for b in (-1, 1)
        ],
        ALLOY,
    )
    paint(
        "tray",
        [
            box((x, y, -0.007), (w + 0.014, d + 0.014, 0.010)),
            *[box(p, 2 * np.array(ht)) for p, ht in list(walls())[1:]],
        ],
        BLUE,
    )
    paint(
        "pad",
        [
            box((x, y, -0.001), (w - 0.004, d - 0.004, 0.002)),
            box((-0.058, -0.145, 0.00425), (0.084, 0.038, 0.0085)),
        ],
        (0.135, 0.163, 0.173),
    )
    paint(
        "trim",
        [box((x + s * w / 2, y, h), (0.012, d + 0.012, 0.003)) for s in (-1, 1)]
        + [box((x, y + s * d / 2, h), (w, 0.012, 0.003)) for s in (-1, 1)],
        (0.088, 0.31, 0.44),
    )
    paint(
        "bumpers",
        [
            box((x + s * w / 2, y + t * d / 2, h / 2), (0.024, 0.024, h + 0.006))
            for s in (-1, 1)
            for t in (-1, 1)
        ],
        GRAPHITE,
    )
    paint(
        "grab",
        [
            box((x + s * (w / 2 + 0.011), y, 0.026), (0.021, 0.095, 0.015))
            for s in (-1, 1)
        ],
        BLACK,
    )
    paint("fascia", [box((-0.07, -0.54, -0.046), (1.59, 0.018, 0.084))], GRAPHITE)
    paint("toolstrip", [box((x, -0.377, -0.009), (0.68, 0.094, 0.006))], GRAPHITE)
    paint("track", [box((x, -0.383, -0.004), (0.65, 0.035, 0.005))], ALLOY)
    for j, color in enumerate((BLUE, BLACK, (0.407, 0.45, 0.45), (0.77, 0.285, 0.037))):
        pos = [x - 0.26 + j * 0.14 + i * 0.025 for i in range(5)]
        paint(
            f"crimps{j}",
            [box((a, -0.38, 0.009), (0.023, 0.048, 0.021)) for a in pos],
            color,
        )
        paint(
            f"bushings{j}",
            [
                cylinder((a, b, 0.021), 0.005, 0.003)
                for b in (-0.393, -0.367)
                for a in pos
            ],
            BRASS,
        )
    for i, (u, v, color) in enumerate(
        [
            (0.466, 0.18, (0.7, 0.153, 0.048)),
            (0.49, -0.012, BLACK),
            (0.475, -0.207, (0.036, 0.18, 0.21)),
        ]
    ):
        paint(
            f"spool_{i}",
            [cylinder((u, v, z), 0.085, 0.008) for z in (-0.008, 0.084)]
            + [cylinder((u, v, 0.039), 0.045, 0.10)],
            GRAPHITE,
        )
        paint(
            f"wire_{i}",
            [cylinder((u, v, 0.038), 0.072, 0.084)]
            + [cylinder((u, v, 0.006 + k * 0.006), 0.073, 0.004) for k in range(12)],
            color,
        )
        paint(f"hub_{i}", [cylinder((u, v, 0.09), 0.025, 0.004)], BLACK)


def terminals(fe, count):
    mesh(
        fe,
        "plug/shell",
        [
            box((0, 0, 0), 2 * np.array(PLUG_HALF)),
            *[
                box((0, 0, z), 2 * np.array(LIP_HALF))
                for z in (-LIP_OFFSET, LIP_OFFSET)
            ],
            *[
                box((x, 0, 0), 2 * np.array(STOP_HALF))
                for x in (-STOP_OFFSET, STOP_OFFSET)
            ],
            cylinder((0.023, 0, 0), 0.0067, 0.012, 0),
            *[cylinder((0.021 + k * 0.003, 0, 0), 0.0073, 0.0016, 0) for k in range(5)],
        ],
        BLACK,
    )
    mesh(
        fe,
        "plug/ferrule",
        [
            box((-0.013, 0, 0), (0.008, 0.0304, 0.0262)),
            box((-0.017, 0, 0), (0.003, 0.020, 0.022)),
        ],
        (0.38, 0.394, 0.39),
    )
    mesh(
        fe,
        "plug/contact",
        [
            cylinder((-0.019, dy, dz), 0.0028, 0.003, 0)
            for dy in (-0.004, 0.004)
            for dz in (-0.004, 0.004)
        ],
        BRASS,
    )
    mesh(
        fe,
        "plug/latch",
        [
            box((0, 0, 0.0132), (0.014, 0.015, 0.0015)),
            *[box((u, 0, 0.014), (0.0008, 0.016, 0.001)) for u in (-0.005, 0, 0.005)],
        ],
        (0.955, 0.187, 0.017),
    )
    for j in (0, 1):
        mesh(
            fe,
            f"pad_{j}",
            [box((0, 0, 0), 2 * np.array(PAD_HALF))],
            (0.014, 0.018, 0.023),
        )
    for i in range(count):
        mesh(fe, f"sleeve_{i}", [cylinder((0, 0, 0), 0.0053, 0.014)], BLACK)
        mesh(fe, f"ring_{i}", [cylinder((0, 0, 0), 0.00545, 0.004)], BRASS)
