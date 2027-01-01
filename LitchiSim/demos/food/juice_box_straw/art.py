"""Build each frame from the recorded poses and material state."""

from math import cos, pi, sin

import numpy as np

from demos._bimanual import visual as vv
from demos._bimanual.studio import frame, get, pose_robot, setup_robot, view
from demos._bimanual.visual import (
    ball,
    box,
    cyl,
    lathe,
    lettering,
    mat,
    mesh,
    quads,
    ring,
    sm,
    tube,
)

from . import breakfast, carton


def setup(d):
    global paper, navy, juice, red, foil, straw, mint, nectar
    global lid, panel, side, crimp, film
    setup_robot(d, True)
    breakfast.dress()
    lid = carton.lid()
    panel = carton.panel()
    side = carton.side()
    crimp = mat("seal edge", "efdca0", 0.47, 0.04)
    carton.press(crimp, 98, 0.072)
    paper = mat("coated card", "fff2ce", 0.42, 0.05, 0.12)
    carton.finish(paper, 4.2, (0.26, 0.57), 0.027)
    navy = mat("forest", "095547", 0.4)
    nectar = mat("citrus nectar", "ff9508", 0.14, 0.005, 0.53)
    juice = mat("orange", "ffb02f", 0.38)
    red = mat("stripe", "ed4b20", 0.33)
    carton.finish(juice, 1.6, (0.23, 0.56), 0.056)
    foil = mat("sealed edge", "ced0ce", 0.34, 0.89)
    carton.press(foil, 101, 0.044)
    film = mat("torn aluminium", "dedbd3", 0.33, 0.91)
    carton.finish(film, 21, (0.26, 0.62), 0.38, uv=True)
    straw = mat("PP", "fff9f1", 0.26, 0.02, 0.2)
    carton.finish(straw, 4, (0.15, 0.43), 0.012)
    plastic = straw.node_tree.nodes["Principled BSDF"]
    plastic.inputs["Transmission Weight"].default_value = 0.14
    liquid = nectar.node_tree.nodes["Principled BSDF"]
    liquid.inputs["Transmission Weight"].default_value = 0.21
    liquid.inputs["IOR"].default_value = 1.35
    liquid.inputs["Coat Roughness"].default_value = 0.07
    mint = mat("fresh", "89cb89", 0.4)


def draw(d, i, t):
    pose_robot(d, i)
    with frame(d, i, "carton"):
        for ix, sign in enumerate([-1, 1]):
            k = d["q"][i, 65 + ix] * 1000
            wall = box((sign * 33, 0, 56.75), (2, 37.9, 113.5), side, 0.71)
            carton.mapped(
                wall,
                [
                    (0.5 + sign * v.co.y / 37.9, 0.5 + v.co.z / 113.5)
                    for v in wall.data.vertices
                ],
            )
            profile = [
                (0, 19),
                (7, 19),
                (14, 19 - 0.2 * k),
                (25, 19 - k),
                (89, 19 - k),
                (96, 19 - 0.62 * k),
                (111, 19),
                (114, 19),
            ]
            v = [
                (x, sign * (19 + (y - 19) * f), z)
                for z, y in profile
                for x, f in [(-33, 0), (-30, 1), (30, 1), (33, 0)]
            ]
            face = mesh(v, quads(len(profile), 4, False), panel)
            carton.mapped(face, [(0.5 - sign * x / 66, z / 114) for x, _, z in v])

            def txt(s, z, h, m, k=k, sign=sign):
                lettering(
                    s,
                    (0, (19.28 - k) * sign, z),
                    h,
                    m,
                    (pi / 2, 0, pi if sign == 1 else 0),
                )

            txt("CITRUS", 84, 11.6, navy)
            txt("ORANGE JUICE", 72.8, 4.7, navy)
            for r, m, dy in [(21, paper, 0), (19.5, red, 0.1), (17.5, juice, 0.2)]:
                cyl(
                    (0, (19 - k) * sign, 43), (0, (19.15 + dy - k) * sign, 43), r, m, 64
                )
            for j in range(9):
                a = j * 2 * pi / 9
                cyl(
                    (0, (19.39 - k) * sign, 43),
                    (18 * cos(a), (19.39 - k) * sign, 43 + 18 * sin(a)),
                    0.53,
                    paper,
                    12,
                )
            ball((0, sign * (19.4 - k), 43), 2.1, paper)
        box((0, 0, 1), (66, 36, 2), paper, 0.63)
        box((0, 0, 106), (64, 26, 1), juice)
        a = np.arange(96) * pi / 48
        cs = np.stack((np.cos(a), np.sin(a), a * 0), 1)
        rim = 1 / np.maximum(abs(cs[:, 0]) / 34, abs(cs[:, 1]) / 19)
        v = np.vstack(
            (
                cs * 6 + [0, 0, 114],
                cs * 6 + [0, 0, 118],
                cs * rim[:, None] + [0, 0, 118],
                cs * rim[:, None] + [0, 0, 113.2],
            )
        )
        top = mesh(v, quads(4, 96), lid, False, 0.15)
        carton.mapped(top, 0.5 - v[:, :2] / (68, 38))
        box((0, -15, 119), (66, 6, 2), navy, 0.6)
        fin = box((0, -15, 121), (66, 0.9, 3), crimp, 0.4)
        carton.mapped(
            fin, [(0.5 + x.co.x / 66, 0.5 + x.co.z / 3) for x in fin.data.vertices]
        )
        edge = ring((0, 0, 118.1), 7.6, 1.4, foil)
        carton.radial(edge, 64)
        dmg = d["damage"][i]
        dent = max(0, d["depth"][i] * 1000)
        z = min(dent, 3)
        for j in range(9):
            a = np.linspace(2 * pi * j / 9, 2 * pi * (j + 1) / 9, 8)
            f = np.stack([np.cos(a), np.sin(a), 0 * a], -1)
            k = max(0, min(1, (dent - 2) / 3)) * dmg
            small = 0.01 + k * (4.0 + 0.67 * cos(j * 9))
            v = np.vstack(
                (
                    f * small + [0, 0, 118.2 - z - k * (2.1 + 0.8 * sin(7 * j))],
                    f * (3.8 + 1.3 * k) + [0, 0, 118.21 - z * 0.45 - k],
                    f * 7 + [0, 0, 118.2],
                )
            )
            petal = mesh(v, quads(3, 8, False), film)
            rest = np.vstack([f[:, :2] * radius for radius in (0.01, 3.8, 7)])
            carton.mapped(petal, 0.5 + rest / 14)
        V = d["drip"][i] * 1000
        if V > 0.01:
            radius = min(18.0, (6.0 + np.sqrt(V / 1.85 / pi)))
            h = min(1.36, V / (pi * max(1.0, radius**2 - 7**2)))
            beta = np.arange(76) * 2 * pi / 76
            disk = []
            for r0, z0 in [
                (3.0, 117.6),
                (4.0, 119 + h * 0.4),
                (7, 119.6 + h),
                (10, 118 + h),
                (radius, 118 + h * 0.6),
                (radius + 0.33, 118.1),
            ]:
                rr = min(r0, radius)
                ringr = rr * (1 + 0.04 * np.sin(3 * beta) + 0.07 * np.cos(5 * beta))
                disk += list(
                    np.stack(
                        [
                            ringr * np.cos(beta),
                            ringr * np.sin(beta) + 0.15 * (rr - 3),
                            beta * 0 + z0,
                        ],
                        1,
                    )
                )
            mesh(disk, quads(6, 76), nectar)
            spill = max(0, V - 820)
            if spill > 0:
                k = d["q"][i, 66] * 1000
                for xx in [-4] if spill < 2800 else [-4, 6, 12]:
                    q = np.linspace(0, min(117, spill / 19.0), 44)
                    v = np.stack(
                        [
                            xx + 1.2 * np.sin(q * 0.038),
                            19.7
                            - k
                            * np.clip((q - 6) / 16, 0, 1)
                            * np.clip((109 - q) / 15, 0, 1),
                            118.4 - q,
                        ],
                        1,
                    )
                    tube(v, 1.36, nectar)
                    ball(v[-1], 1.59, nectar, 16)
                if spill > 2300:
                    rr = min(36, np.sqrt((spill - 2300) / pi / 1.45))
                    ball((0, 19, 0.5), (rr, 0.72), nectar, 42)
    with frame(d, i, "shaft"):
        lathe(
            (0, 0, 0),
            [(2.72, 75), (2.72, -94.8), (2.82, -95), (3, -94.8), (3, 75)],
            straw,
        )
        for a in np.arange(3) * 2 * pi / 3:
            tube(
                [
                    (2.96 * cos(a), 2.96 * sin(a), -94),
                    (2.96 * cos(a), 2.96 * sin(a), 75),
                ],
                0.28,
                red,
                3,
            )
    with frame(d, i, "bend"):
        lathe((0, 0, 0), [(3, 6), (3, 58), (2.65, 58), (2.65, 6)], straw)
        for a in np.arange(3) * 2 * pi / 3:
            tube(
                [
                    (2.96 * cos(a), 2.96 * sin(a), 6),
                    (2.96 * cos(a), 2.96 * sin(a), 57.8),
                ],
                0.28,
                red,
                3,
            )
    a, R = get(d, i, "shaft")
    b, S = get(d, i, "bend")
    p = b - 7 * R[:, 2]
    q = b + 7 * S[:, 2]
    x = np.linspace(0, 1, 48)[:, None]
    h = (1 - x) ** 2 * p + 2 * x * (1 - x) * b + x * x * q
    tube(h, 2.96, straw)
    for j in range(1, 47, 3):
        ring(h[j], 3.08, 0.35, straw, h[j + 1] - h[j - 1], 32)
    flow = d["flight"][i]
    flow = flow[flow[:, 3] > 0]
    if len(flow) > 0:
        p = flow[:, :3] * 1000
        linkparts = np.linalg.norm(np.diff(p, axis=0), axis=1)
        cut = (linkparts > 7.0) | (
            (np.arange(len(p) - 1) > 53) & (flow[:-1, 4] % 7 == 0)
        )
        for part in np.split(np.arange(len(p)), np.where(cut)[0] + 1):
            if len(part):
                length = max(
                    1.0, np.sum(np.linalg.norm(np.diff(p[part], axis=0), axis=1))
                )
                vol = flow[part, 3].sum() * 1e9
                rr = np.clip(np.sqrt(vol / (pi * length)), 0.15, 2.62)
                if len(part) > 1:
                    tube(p[part], rr, nectar, 4)
                    ball(p[part[-1]], rr, nectar, 12)
                else:
                    ball(p[part[0]], (vol * 0.75 / pi) ** (1 / 3), nectar, 12)
    pool = d["pool"][: d["settled"][i]]
    if len(pool):
        for cell in np.unique(np.floor(pool[:, 0] * 100)):
            a = pool[np.floor(pool[:, 0] * 100) == cell]
            vol = a[:, 2].sum() * 1e9
            radius = (vol * 0.75 / pi / 0.083) ** (1.0 / 3)
            p = (a[:, :2] * a[:, 2, None]).sum(0) * 1.0e3 / a[:, 2].sum()
            ball((*p, 0.17), (radius, radius * 0.083), nectar, 22)
    if vv.detail_view:
        focus = sm(6.4, 7.73, t)
        view((0, 2, 96 + 20 * focus), (-87, 465, 190 + 218 * focus), 149 - 64 * focus)
    else:
        _counter_view(t)


def _counter_view(t):
    """Show the fold, puncture, squeeze and full jet in four native-time shots."""
    if t < 2.64:
        push = sm(0.15, 2.5, t)
        target, offset, span = (-12, 0, 201 + 44 * push), (125, 680, 141), 562 - 83 * push
        stop = 4.5
    elif t < 5.24:
        push = sm(2.64, 3.84, t)
        # Aim above the foil, keeping the overlapping folded edges out of the macro.
        target = (0, 0, 126 - 1.5 * push)
        offset, span = (34, 180, 210), 114 - 55 * push
        stop = 17
    elif t < 7.8:
        target, offset, span = (-18, 0, 75), (-147, 524, 192), 312
        stop = 5.6
    else:
        target, offset, span = (-117, 0, 126), (-105, 890, 420), 618
        stop = 4.5
    view(target, offset, span)
    if not vv.wide_view:
        cam = vv.sc.camera
        cam.data.dof.use_dof = True
        # Blender's lens is in mm but this scene uses one coordinate unit per mm.
        cam.data.dof.aperture_fstop = stop / 1000
        cam.data.dof.focus_distance = np.linalg.norm(offset)
