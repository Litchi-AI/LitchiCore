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


def setup(d):
    global yarn, tips, threads, sole, foam, trim
    setup_robot(d, True)
    yarn = [
        texture(mat("woven cord", a, 0.57), a, b, (92, 92, 92), 0.08)
        for a, b in [("094685", "3499ed"), ("bc291a", "ff8a4e")]
    ]
    tips = [mat("tip", "145793", 0.32), mat("tip", "dc472c", 0.32)]
    threads = [mat("ply", "8ac2ea", 0.6), mat("ply", "ffba84", 0.6)]
    trim = mat("trim", "bec5bb", 0.48)
    textile = texture(
        mat("knit", "678280", 0.7), "394e55", "6a827f", (65, 180, 30), 0.11
    )
    seam = mat("seam", "f3e6ce", 0.66)
    sole = mat("sole", "223837")
    foam = mat("EVA", "e4ddce", 0.51)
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
    n = 104
    for j, m in enumerate([sole, foam, textile]):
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
    box((0, 0, 14), (98, 110, 4), trim, 1.6)
    box((-30, 0, 16.35), (17, 46, 0.8), sole, 0.4)
    lettering("WAVE", (-30, 0, 16.82), 8, white, (0, 0, pi / 2))
    for i in [-1, 1]:
        box((0, 59 * i, 14.6), (36, 21, 4), textile, 1.8)
        ring((0, 64 * i, 17.15), 7, 1.15, metal)
        cyl((0, 64 * i, 16.75), (0, 64 * i, 17.7), 6, sole)
        for x in range(58, 142, 24):
            ring((x, 41 * i, 30.2), 5, 1.2, metal)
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
    knot = sm(6.15, 8.36, t)
    high = sm(7.8, 9.5, t)
    finish = sm(13.94, 15.59, t)
    if vv.detail_view:
        view((60 - 60 * zoom, 0, 70.0), (0, 34, 920), 560 - 290 * zoom)
    else:
        view(
            (
                145 * (1 - zoom) - 39 * knot + 38 * finish,
                0,
                30 + 81 * zoom - 55 * knot - 24 * finish,
            ),
            (
                86 - 163 * zoom + 62 * finish,
                414 + 344 * zoom - 439 * high - 193 * finish,
                711 - 362 * zoom + 442 * high,
            ),
            610 - 218 * zoom + 161 * knot - 330 * finish,
        )
