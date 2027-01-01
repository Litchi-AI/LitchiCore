"""Local millimetre geometry for the cut stems, rose petals and fluted glass."""

import numpy as np

from demos.household.bead_sweeping.tools import panels
from demos.household.toothpaste.objects import lathe
from demos.household.watercolor.appearance import linear
from litchisim.render.ovrtx.usd import set_mdl_surface
from litchisim.render.ovrtx.workshop import tube

from .botany import organs
from .materials import botanic, patch, uv
from .scene import RADIUS, ROSES, M, N
from .skin import deform, frames, skin, veins

JADE = linear("366c43")
STALK = linear("566d35")
VEIN = linear("82a44e")
FOLIAGE = ("244d35", "3e673c", "345f33", "4b783f")
LEAF = [linear(x) for x in FOLIAGE]
HUES = [
    ("c55035", "e87254", "f38968", "fea482", "ffb391", "ffbb9b"),
    ("da8555", "f5aa6c", "ffca93", "ffdaac", "ffe7c7", "fff0d8"),
    ("cc766f", "ed998b", "ffb9aa", "ffcfbf", "ffd8c9", "ffe6df"),
]


def glass(sc):
    sc.parent = sc.anchor(sc.m.body("vase").id)
    rows = [
        (0, 45),
        (0.45, 46.9),
        (1.5, 48),
        (3, 48.7),
        (6.5, 49),
        (40, 53.7),
        (45, 53.9),
        (51, 52.8),
        (119, 35.9),
        (124, 34.96),
        (138, 33.7),
        (152, 33.1),
        (156, 33.3),
        (162, 34.7),
        (167, 36.6),
        (169, 37.8),
        (171, 38.1),
        (172, 37.6),
        (172.5, 36.9),
        (172.65, 35.6),
        (172.25, 34.55),
        (171, 34),
        (169, 33.7),
        (158, 29.7),
        (155, 29),
        (138, 29.7),
        (123, 31),
        (48, 49.8),
        (40, 49.3),
        (16, 46.3),
        (12.2, 45.2),
        (10, 41.2),
    ]
    z, r = np.asarray(rows).T[:, :, None]
    a = np.arange(224) * np.pi / 112
    outside = np.arange(len(rows))[:, None] < 16
    relief = np.minimum(1, np.maximum(0, np.minimum(z - 2, 166 - z) / 9))
    wave = r + outside * relief * (0.45 * np.cos(28 * a) + 0.075 * np.cos(56 * a))
    xyz = np.stack(np.broadcast_arrays(wave * np.cos(a), wave * np.sin(a), z), axis=-1)
    tint = linear("167d7c")
    sc.mesh(
        xyz.reshape(-1, 3) * M, panels(*xyz.shape[:2], caps=True), tint, smooth=True
    )
    mat = sc.coat(tint, "")
    set_mdl_surface(
        mat,
        mat.GetPath().AppendChild("Optics"),
        "OmniGlass.mdl",
        "OmniGlass",
        {
            "glass_color": (0.40, 0.80, 0.885),
            "reflection_color": (1.0, 1.0, 1.0),
            "thin_walled": False,
            "depth": 0.034,
            "glass_ior": 1.48,
            "frosting_roughness": 0.026,
        },
    )


def sheet(sc, points, color):
    rows, cols = points.shape[:2]
    i = (np.arange(rows - 1)[:, None] * cols + np.arange(cols - 1)).ravel()
    f = np.vstack([np.c_[i, i + 1, i + cols], np.c_[i + 1, i + cols + 1, i + cols]])
    sc.mesh(points.reshape(-1, 3) * M, f, color, smooth=True)


def crown(sc, j, step, transforms):
    palette = [linear(s) for s in HUES[j]]
    lathe(
        sc,
        [
            (step - 23, 3.6),
            (step - 19, 5.6),
            (step - 13, 8.5),
            (step - 10, 9.0),
            (step - 7, 7.2),
        ],
        STALK,
        2,
    )

    for b in organs(j, step):
        base = sc.m.body(f"stem{j}_{b.section}").id
        parent = sc.anchor(base)
        if b.branch is not None:
            sc.mesh(*tube(b.branch * M, 0.0009), STALK, parent=parent, smooth=True)
        color = palette[b.color] if b.kind == "petal" else LEAF[b.color]
        grid = skin(sc.m, transforms, base, b)
        mesh = deform(sc, parent, grid, color)
        # Mirror alternate blades so neighbours do not repeat the same mottling.
        t, u = np.mgrid[0 : 1 : grid.shape[1] * 1j, 0 : 1 : grid.shape[2] * 1j]
        uv(mesh, np.c_[(1 - u if b.name[-1] in "13" else u).ravel(), t.ravel()])
        if b.kind == "leaf":
            veins(sc, parent, grid, VEIN)


def flowers(sc):
    transforms = frames(sc.m, sc.poses)
    botanic(sc, HUES, FOLIAGE, STALK)
    for i, (_, _, ds) in enumerate(ROSES):
        for k in range(N):
            sc.parent = sc.anchor(sc.m.body(f"stem{i}_{k}").id)
            low = -RADIUS if k == 0 else -0.16
            rows = [
                (low, RADIUS * 0.98),
                (low + 0.25, RADIUS),
                (ds - 0.19, RADIUS),
                (ds + 0.14, RADIUS * 0.99),
            ]
            z, r = np.array(rows).T[:, :, None]
            a, turn = np.linspace(0, 2 * np.pi, 65), np.linspace(0, 1, 65)
            around = np.stack(np.broadcast_arrays(np.cos(a), np.sin(a), 0 * z), -1)
            along = (k * ds + z + RADIUS) / (N * ds + 2 * RADIUS)
            st = np.stack(np.broadcast_arrays(turn + 0.31 * i, along), -1)
            patch(sc, (around * r[..., None] + z[..., None] * [0, 0, 1]) * M, st,
                  STALK, "bark", sc.parent, around)
            # Faint strips of bark and healed pruning scars on the green stem.
            for j in range(7):
                a = 2 * np.pi * j / 7 + 0.52 * i
                line = np.array(
                    [[3.761 * np.cos(a), 3.761 * np.sin(a), u] for u in (low, ds)]
                )
                sc.mesh(*tube(line * M, 0.000089, 5), linear("7c924b"), smooth=True)
            if k in (1, 4, 7):
                t, u = np.mgrid[-1:1:9j, -1:1:9j]
                angle = 2.41 * k - i + 0.63 * t
                rad = RADIUS - 0.11 + 0.48 * (1 - u * u) * (1 - t * t)
                z = 0.59 * ds + u * 1.4 + 0.88 * t * t
                sheet(
                    sc,
                    np.stack([rad * np.cos(angle), rad * np.sin(angle), z], axis=-1),
                    linear("8a8250"),
                )
            if k == 0:
                sc.disk(
                    [0, 0, (low - 0.02) * M], 0.00338, 0.00006, linear("c9c889"), ""
                )
        crown(sc, i, ds, transforms)
    sc.parent = "/World"
