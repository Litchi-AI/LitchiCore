"""Serving tools, horizontal free surfaces and mass-derived jet sections."""

import numpy as np
from scipy.spatial.transform import Rotation

from demos.household.bead_sweeping.tools import panels, rounded
from demos.household.courier_bag.export_replay import _points, _vertex_normals
from demos.household.toothpaste.objects import finish, profile
from demos.household.watercolor.appearance import linear

from .kitchen import BRUSHED, ring
from .station import BR, DEPTH, MOUNT, SPOON, M, g, shank


def tools(sc, r, shot):
    finish_color = {
        "base": BRUSHED,
        "egg": linear("336472"),
        "green": linear("893629"),
    }[shot]
    sc.parent = sc.anchor(sc.m.body("vessel").id)
    b = BR
    ring(
        sc,
        [0, 0, 0],
        [
            (0, b - 5),
            (0, b),
            (3, b + 2),
            (DEPTH - 6, b + 2),
            (DEPTH - 3, b + 5),
            (DEPTH, b + 4),
            (DEPTH + 1, b + 1),
            (DEPTH, b - 0.4),
            (9, b - 0.4),
            (8, b - 2),
        ],
        finish_color,
        "metal" if shot == "base" else "",
        144,
    )
    for z in (9, 13, 104):
        ring(
            sc,
            [0, 0, z],
            [(-1, b + 1), (-0.5, b + 2.8), (0.5, b + 2.8), (1.0, b + 1)],
            BRUSHED,
            "metal",
            116,
            True,
        )
    sc.parent = sc.anchor(sc.m.body("ladle").id)
    rounded(sc, [2, 0, 0], [94, 12.5, 11.8], 2.2, linear("8c4122"), "rubber")
    sc.disk([0.063, 0, 0], 0.0055, 0.028, linear("a15928"), "rubber", "x")
    sc.disk([-0.042, 0, 0], 0.0064, 0.007, BRUSHED, "metal", "x")
    p, length, a = shank(r / M)
    shaft = profile([(-length * 0.5, 3.9, 3.9), (length * 0.5, 3.9, 3.9)], 32)
    xyz = np.roll(shaft, 2, axis=-1).reshape(-1, 3) @ g.rot("y", a).T + p
    sc.mesh(xyz * M, panels(*shaft.shape[:2], caps=True), BRUSHED, "metal", smooth=True)
    arc = np.linspace(0.001, np.pi * 0.5, 36)
    rows = [
        (-s * np.cos(x), s * np.sin(x), s * np.sin(x))
        for s, angles in [(r + 0.0011, arc), (r, arc[::-1])]
        for x in angles
    ]
    bowl = profile(rows, 96)
    v = np.roll(bowl, 2, axis=-1).reshape(-1, 3) @ MOUNT + SPOON * M
    sc.mesh(v, panels(*bowl.shape[:2], caps=True), BRUSHED, "metal", smooth=True)
    sc.parent = "/World"


def circle(sc, c, name, r, n=104):
    a = np.arange(n) * np.pi * 2 / n
    i = np.arange(n)
    xy = np.vstack([np.zeros(2), np.c_[np.cos(a), np.sin(a)]]) * r
    faces = np.c_[i * 0, 1 + i, 1 + (i + 1) % n]
    part = sc.geo(None, faces, c, "food", sc.anchor(sc.m.body(name).id))
    return part, xy


def liquids(sc, r, q, history, jet, rate, egg):
    color = linear("ffb021") if egg else linear("ebd9ad")
    finish(sc, color, "food", 0.145)
    supply, xy = circle(sc, color, "vessel", BR * M)
    # Two parts of the exposed liquid boundary meet at a chord. The
    # horizontal surface inside the ladle and the wetted opening at its lip.
    a = np.linspace(0.0, 1.0, 70)
    i = np.arange(len(a) - 1) * 2
    tri = np.vstack([np.c_[i, i + 2, i + 1], np.c_[i + 1, i + 2, i + 3]])
    fluid = [
        sc.geo(None, tri, color, "food", sc.anchor(sc.m.body("ladle").id))
        for _ in range(2)
    ]
    # Equal-volume quadrature of the hemispherical interior for reconstructing
    # the level during a finite-rate pour.
    zz, xx = np.mgrid[-1:0:180j, -1:1:320j]
    inside = (xx**2 + zz**2) < 1.0
    xx = xx[inside] * r
    zz = zz[inside] * r
    weights = np.sqrt(np.maximum(0.0, r * r - xx * xx - zz * zz))
    total = weights.sum()
    capacity = 2 * np.pi * r**3 / 3
    n, sides = 36, 14
    faces = panels(n, sides, caps=True)
    stream = sc.geo(None, faces, color, "food", sc.anchor(sc.m.body("griddle").id))
    visible = stream.CreateVisibilityAttr()
    for i, (pose, state, slots) in enumerate(zip(q, history, jet, strict=True)):
        level, volume, _, _, h = state
        _points(supply, np.c_[xy, np.full(len(xy), level)], time=i)
        mat = Rotation.from_quat(pose[82:86], scalar_first=True).as_matrix()
        up = mat @ MOUNT.T[:, 2]
        sine = np.linalg.norm(up[:2])
        d = np.r_[up[:2] / sine, 0.0] if sine > 1.0e-8 else np.array([1.0, 0.0, 0.0])
        v = np.array([-d[1], d[0], 0.0])
        low = up[2] * d - [0.0, 0.0, sine]
        z = h - r
        if volume > 1.0e-9 and z > -r * sine:
            levels = xx * sine + zz * up[2]
            lo, hi = z, r * sine
            for _ in range(14):
                z = 0.5 * (lo + hi)
                if weights[levels < z].sum() < total * volume / capacity:
                    lo = z
                else:
                    hi = z
        radial = np.sqrt(max(0.0, r * r - z * z))
        chord = -z / max(sine, 1.0e-8)
        for j, (vec, origin, width, start, end) in enumerate(
            [
                (
                    d,
                    [0, 0, z],
                    radial,
                    -radial,
                    np.clip(chord * up[2], -radial, radial),
                ),
                (low, [0, 0, 0], r, np.clip(chord, -r, r), r),
            ]
        ):
            along = start + a * (end - start)
            across = np.sqrt(np.maximum(0.0, width * width - along * along))
            xyz = (
                origin
                + along[:, None, None] * vec
                + across[:, None, None] * np.array([[-1.0], [1.0]]) * v
            )
            _points(fluid[j], xyz.reshape(-1, 3) @ mat + SPOON * M, time=i)
            fluid[j].CreateVisibilityAttr().Set(
                "inherited"
                if volume > 1.0e-9 and end - start > 1.0e-7
                else "invisible",
                i,
            )
        pts = slots[slots[:, 3] > 1.0e-12]
        if len(pts) < 3:
            visible.Set("invisible", i)
            continue
        visible.Set("inherited", i)
        pts = pts[np.argsort(pts[:, 2])]
        xyz = pts[:, :3]
        length = np.linalg.norm(np.gradient(xyz, axis=0), axis=1)
        # Cross section from the volume travelling over each arc element.
        radius = np.sqrt(pts[:, 3] / (np.pi * np.maximum(length, 1.0e-5)))
        u = np.arange(len(pts))
        p = np.c_[xyz, radius]
        t = np.linspace(0, len(pts) - 1, n)
        vals = np.stack([np.interp(t, u, c) for c in p.T], axis=1)
        ang = np.arange(sides) * 2 * np.pi / sides
        radial = np.c_[np.cos(ang), np.sin(ang), 0.0 * ang]
        vertices = (vals[:, None, :3] + vals[:, None, 3:] * radial).reshape(-1, 3)
        _points(stream, vertices, _vertex_normals(vertices, faces), i)
    if not np.any(jet[:, :, 3] > 1.0e-12):
        _points(stream, np.zeros((n * sides, 3)), time=0)
