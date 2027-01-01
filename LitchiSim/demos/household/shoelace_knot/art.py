"""Build each frame from the recorded poses and material state."""

from math import copysign, cos, pi, sin

import numpy as np

from demos._bimanual import visual as vv
from demos._bimanual.studio import frame, pose_robot, setup_robot, view
from demos._bimanual.visual import (
    box,
    cyl,
    lettering,
    mat,
    mesh,
    metal,
    quads,
    ring,
    sm,
    texture,
    tube,
    unit,
    white,
)

from . import _panels, _workshop as shop


def setup(d):
    global yarn, tips, threads, sole, foam, trim
    setup_robot(d, True)
    shop.lighting()
    shop.dress()
    if not (vv.wide_view or vv.detail_view):
        vv.sc.render.resolution_y = vv.sc.render.resolution_x * 9 // 16
    yarn, textile, trim = shop.fabric()
    tips = [
        texture(mat("Sleeve", dark, 0.41), dark, light, (62, 18, 18), 0.032)
        for dark, light in [("0a3659", "1a5a94"), ("9b2c16", "d25426")]
    ]
    threads = [mat("ply", "6ab4d8", 0.62), mat("ply", "ffab66", 0.62)]
    seam = mat("Linen seam", "decba9", 0.72)
    sole = mat("Tread", "1a2731", 0.59)
    foam = shop.footbed()
    eyelet = metal.copy()
    eyelet.name = "Brushed brass"
    bsdf = eyelet.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = vv.col("b99462")
    bsdf.inputs["Roughness"].default_value = 0.32
    # Low practice shoe, fixed lower lacing and two eyelets.
    sx = [
        -134,
        -131,
        -115,
        -92,
        -56,
        -26,
        -12,
        4,
        31,
        41,
        53,
        90,
        130,
        164,
        188,
        204,
        209,
    ]
    sw = [1, 29, 48, 57, 60, 63, 68, 72, 72, 70, 69, 68, 70, 66, 54, 33, 1]
    sh = [9, 13, 14, 14, 14, 14, 14, 14, 14, 30, 30, 30, 30, 30, 30, 26, 16]
    upper = _panels.finish(textile.copy(), 352, 154, sx, sw, 37.5)
    tongue = _panels.finish(trim.copy(), 100, 112, 98, 110)
    n = 104
    for j, m in enumerate([sole, foam, upper]):
        v = []
        for x in np.linspace(-134, 209, 176):
            width = np.interp(x, sx, sw)
            z = np.interp(x, sx, sh)
            for a in 2 * pi * np.arange(n) / n:
                y = -copysign(abs(cos(a)) ** 0.59, cos(a))
                if j == 0:
                    h = 1.6 + 1.6 * copysign(abs(sin(a)) ** 0.33, sin(a))
                elif j == 1:
                    h = 6 + 3.7 * copysign(abs(sin(a)) ** 0.27, sin(a))
                else:
                    h = (
                        z - (z - 8) * (1 - (1 - y**14) ** 0.42)
                        if sin(a) > 0
                        else 8 + 2 * sin(a)
                    )
                    if sin(a) > 0:
                        h -= (
                            4.9
                            * sm(-122, -111, x)
                            * (1.0 - sm(-61, -52, x))
                            * (1.0 - sm(31, 41, abs(y * width)))
                        )
                v.append((x, y * (width + [1.7, 1.0, 0][j]), h))
        mesh(v, [p[::-1] for p in quads(176, n)], m)
    tube(
        [(-86 + 35 * cos(a), 39 * sin(a), 14.1) for a in np.arange(0, 2 * pi, 0.07)],
        2.0,
        sole,
        6,
        True,
    )
    box((0, 0, 14), (98, 110, 4), tongue, 1.6)
    box((-30, 0, 16.35), (17, 46, 0.8), shop.tab(), 0.4)
    label = lettering("WAVE", (-30, 0, 16.82), 8, white, (0, 0, pi / 2))
    label.hide_render = True  # Keep the original badge unbranded in the film.
    for i in [-1, 1]:
        box((0, 59 * i, 14.6), (36, 21, 4), textile, 1.8)
        ring((0, 64 * i, 17.15), 7, 1.15, eyelet)
        cyl((0, 64 * i, 16.75), (0, 64 * i, 17.7), 6, sole)
        for x in range(58, 142, 24):
            ring((x, 41 * i, 30.2), 5, 1.2, eyelet)
            if x < 128:
                tube(
                    [
                        (
                            x + 24 * u,
                            41 * i * cos(u * pi),
                            30.4 + (2.5 + 2.0 * i) * sin(u * pi),
                        )
                        for u in np.linspace(0, 1, 30)
                    ],
                    1.5,
                    seam,
                )
        tube([(x, i * 49, 30.3) for x in range(53, 142)], 0.94, sole)
        for xx in range(54, 141, 6):
            tube([(xx, i * 51, 30.3), (xx + 3, i * 51, 30.3)], 0.46, trim)


def draw(d, i, t):
    pose_robot(d, i)
    for ix in [0, 1]:
        num = max(int(n[-2:]) for n in d["names"] if n.startswith(f"lace{ix}_"))
        pts = d["line"][i, ix, : num + 1] * 1000
        # Chaikin fillet on the centreline, well within the rounded segment ends.
        for r in range(2):
            a, b = pts[:-1], pts[1:]
            pts = np.vstack(
                [
                    pts[0],
                    np.stack((a * 0.79 + b * 0.21, a * 0.21 + b * 0.79), 1).reshape(
                        -1, 3
                    ),
                    pts[-1],
                ]
            )
        tube(pts, 5.12, yarn[ix], 6)
        seg = np.gradient(pts, axis=0)
        u = np.zeros_like(seg)
        v = seg.copy()
        p = np.array([0.02, 0.3, 1])
        for j, s1 in enumerate(seg):
            n = unit(s1)
            p = unit(p - n * (n @ p))
            u[j] = p
            v[j] = np.cross(n, p)
        length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
        for phase in [0, pi]:
            a = (length * 0.32 + phase)[:, None]
            tube(pts + 5.03 * (u * np.cos(a) + v * np.sin(a)), 0.23, threads[ix], 2)
        with frame(d, i, f"lace{ix}_13"):
            box((7.0, 0, 0), (14, 11.7, 15.95), tips[ix], 1.65)
            for x in [3, 10]:
                box((x, 0, 0), (1.15, 11.83, 16.05), threads[ix], 0.51)
        with frame(d, i, f"lace{ix}_{num:02d}"):
            box((16, 0, 0), (32, 13.6, 15), tips[ix], 2.65)
            for x in [20, 23, 26]:
                box((x, 0, 0), (1.4, 13.71, 15.12), threads[ix], 0.65)
    zoom = sm(0.81, 2.66, t)
    if vv.detail_view or vv.wide_view:
        view((60 - 60 * zoom, 0, 70.0), (0, 34, 920), 560 - 290 * zoom)
        return

    if t < 2.6:
        _shot((123 - 78 * zoom, -4, 44 + 33 * zoom), (104, 500, 620), 631, 5.6)
    elif t < 6.84:
        _shot((-19, 0, 103), (-124, 721, 197), 477, 4.5)
    elif t < 10.48:
        _shot((-75, 0, 54), (91, 346, 726), 505, 7.1)
    else:
        settled = sm(14.16, 16.05, t)
        _shot(
            (-64 + 79 * settled, 0, 58 - 32 * settled),
            (-80, 355, 685),
            560 - 229 * settled,
            8.0,
        )


def _shot(target, direction, span, fstop):
    view(target, direction, span)
    camera = vv.sc.camera.data
    camera.dof.use_dof = True
    camera.dof.focus_distance = np.linalg.norm(direction)
    # Cycles takes aperture in metres while the shared scene uses millimetres.
    camera.dof.aperture_fstop = fstop / 1000
