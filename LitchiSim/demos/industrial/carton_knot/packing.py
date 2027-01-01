"""Procedural corrugate, flexographic print and packing table for the replay."""

import numpy as np

from litchisim.render.ovrtx.workshop import BLACK, DARK, ROOT, STEEL

PAPER = (0.537, 0.314, 0.147)
LINER = (0.605, 0.386, 0.205)
CREASING = (0.47, 0.26, 0.126)


def cardboard_stack(s):
    """Bind all corrugated blanks to the solver's single free payload."""
    import trimesh as tm
    from pxr import Gf, UsdGeom

    body = s.parent
    # Keep the printed face and base on the 604 x 452 x 118 mm contact proxy.
    s.box([0, 0, 0.05855], [0.604, 0.452, 0.0009], PAPER, "rubber")
    for z in (-0.0583, 0.0574):
        s.bevel([0, 0, z], [0.6043, 0.4523, 0.0014], 0.0005, CREASING, "rubber")

    # The flattened cartons in E144 fan out at the ends. Each pair of
    # panels shares a fold. Layout estimates are (longitudinal mm, yaw deg).
    folds = [
        (-9, -1.6),
        (12, 2.0),
        (-24, -2.8),
        (6, -0.6),
        (18, 1.4),
        (-8, -1.8),
        (-19, 2.4),
        (0, 0.0),
    ]
    layers = 2 * len(folds)
    unit = tm.creation.box()
    pitch = (0.0567 + 0.0576) / layers
    skin = 0.00078
    # Extrude a continuous fluted web between the two facings of each blank.
    u = np.linspace(-1, 1, 56 * 12 + 1)
    wave = (pitch / 2 - skin) * np.cos(56 * np.pi * u)
    i = 2 * np.arange(len(u) - 1)[:, None, None]
    faces = (i + np.array([[0, 1, 2], [2, 1, 3]])).reshape(-1, 3)
    for j in range(layers):
        # Keep the two kraft groups and top print addressable by the E144 look.
        half, sheet = divmod(j, layers // 2)
        if sheet == 0:
            # OVRTX needs an explicit transform for each animated subassembly.
            s.parent = body + f"/Side{half}"
            origin = -0.0576 + (j + layers / 4) * pitch
            frame = UsdGeom.Xform.Define(s.s, s.parent)
            frame.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, origin))
        offset, angle = folds[j // 2]
        x = offset * 0.001
        z = (sheet + 0.5 - layers / 4) * pitch
        a = np.radians(angle)
        sn, cs = np.sin(a), np.cos(a)
        axes = np.array([[cs, sn, 0], [-sn, cs, 0], [0, 0, 1]])
        # Inset the folded edges along the cord path at the waist. The
        # small overhangs at the ends stay outside the contact strip.
        width = 0.450 - 2 * abs(sn) * (0.065 + abs(x))

        v = np.empty((len(u), 2, 3))
        v[:, :, 0] = [-0.300, 0.300]
        v[:, :, 1] = (width / 2 - 0.001) * u[:, None]
        v[:, :, 2] = wave[:, None]
        s.mesh(v.reshape(-1, 3) @ axes + [x, 0, z], faces, CREASING, "liner")

        half_gap = (pitch - skin) / 2
        lower = LINER if j % 2 == 0 else PAPER
        face = [0.602, width, skin]
        edge = [0.600, 0.0008, pitch - 2 * skin]
        y = width / 2 - 0.0004
        for center, size, color in (
            ([0, 0, -half_gap], face, lower),
            ([0, 0, half_gap], face, (0.69, 0.46, 0.25)),
            ([0, -y, 0], edge, lower),
            ([0, y, 0], edge, lower),
        ):
            local = unit.vertices * size + center
            s.mesh(
                local @ axes + [x, 0, z],
                unit.faces,
                color,
                "liner" if size is edge else "rubber",
            )
    s.parent = body


def bench(s):
    s.parent = ROOT
    s.bevel(
        [0.0, 0.0, -0.023], [1.84, 1.20, 0.046], 0.009, (0.37, 0.423, 0.427), "deck"
    )
    s.box([0.0, 0.0, -0.069], [1.82, 1.175, 0.054], DARK, "rubber")
    for x in (-0.84, 0.84):
        for y in (-0.512, 0.512):
            s.box([x, y, -0.447], [0.057, 0.057, 0.74], STEEL)
            s.disk([x, y, -0.81], 0.055, 0.043, BLACK, "rubber")
    s.box([0.0, 0.0, -0.843], [10.0, 10.0, 0.021], (0.104, 0.121, 0.142), "rubber")
    for j in range(-10, 11):
        for size in ([0.004, 8.0, 0.0005], [8.0, 0.004, 0.0005]):
            p = np.array([0.40 * j, 0.40 * j, -0.8324])
            p[np.argmax(size)] = 0
            s.box(p, size, BLACK, "rubber")
    # Packing tape and the dark core seen on the adjacent table.
    for x, y in [(0.443, -0.244), (0.462, -0.117)]:
        a = np.arange(73) * np.pi / 36.0
        unit = np.c_[np.cos(a), np.sin(a)]
        layers = [
            (0.038, 0.048),
            (0.039, 0.048),
            (0.041, 0.048),
            (0.052, 0.048),
            (0.053, 0.047),
            (0.053, 0.001),
            (0.038, 0.001),
            (0.038, 0.048),
        ]
        for (r, h), (r2, h2), c in zip(
            layers[:-1],
            layers[1:],
            [
                LINER,
                CREASING,
                (0.74, 0.415, 0.101),
                (0.62, 0.323, 0.081),
                (0.403, 0.189, 0.042),
                PAPER,
                CREASING,
            ],
            strict=True,
        ):
            sides = [
                np.c_[u * unit + [x, y], np.full(len(a), z)]
                for u, z in [(r, h), (r2, h2)]
            ]
            i = np.arange(len(a) - 1)
            j = i + len(a)
            s.mesh(
                np.vstack(sides),
                np.vstack([np.c_[i, i + 1, j + 1], np.c_[i, j + 1, j]]),
                c,
                "roll",
            )
