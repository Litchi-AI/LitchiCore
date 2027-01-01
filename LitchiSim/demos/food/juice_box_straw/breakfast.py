"""Static breakfast counter behind the recorded work envelope. Units are mm."""

from math import cos, pi, sin

import bpy
import numpy as np

from demos._bimanual import visual as vv
from demos._bimanual.visual import ball, box, cyl, lathe, light, mat, ring, texture, tube

from . import carton


def _crockery():
    glaze = mat("warm porcelain", "f4e7ce", 0.26, 0, 0.28)
    band = mat("ocean slip", "326969", 0.23, 0, 0.27)
    coffee = mat("coffee", "321b0d", 0.11, 0, 0.64)
    p = (-256, -520, 0)
    lathe(p, [(28, 0), (32, 1), (35, 6), (40, 86), (39, 88), (37, 88),
              (36, 86), (31, 10), (1, 8)], band, 80)
    ring((-256, -520, 86), 39, 1.2, glaze)
    cyl((-256, -520, 70), (-256, -520, 72), 35.2, coffee, 64)
    tube([(-292 - 30 * sin(t), -520, 45 + 25 * cos(t))
          for t in np.linspace(0, pi, 36)], 5, band)
    for z in range(0, 21, 7):
        lathe((-662, -604, z), [(52, 0), (56, 0), (57, 3), (83, 10),
                                 (102, 23), (102, 25), (100, 26),
                                 (82, 15), (57, 7), (0.1, 7)], glaze)
        ring((-662, -604, z + 23), 101.8, 0.8, band)
    lathe((199, -570, 0), [(55, 0), (62, 0), (64, 4), (86, 10), (98, 23),
                           (107, 43), (109, 55), (107, 57), (105, 55),
                           (99, 33), (89, 20), (77, 15), (0.1, 15)], glaze, 96)
    ring((199, -570, 48), 108, 1.1, band, n=96)
    stem = mat("calyx", "65552a", 0.54)
    for x, y, z, tint in [(160, -555, 49, "dd5910"), (235, -551, 49, "eb8316"),
                          (201, -618, 49, "eb6b0d"), (198.66, -574.68, 103.28, "e46a00")]:
        peel = texture(mat("satsuma", tint, 0.42), tint, "ffc23f", (68,) * 3, 0.38)
        ball((x, y, z), (36, 34), peel, 48)
        ball((x, y, z + 33.5), (5, 1.7), stem)
    leaf = mat("citrus leaf", "40591b", 0.39)
    for direction in (-1, 1):
        blade = [
            (199 + direction * 50 * t, -575 + direction * 13 * t + k * 34 * t * (1 - t),
             137 + (21 + direction * 7 - 3 * abs(k)) * sin(pi * t) - 4 * t)
            for t in np.linspace(0.001, 0.999, 18)
            for k in (-1, 0, 1)
        ]
        vv.mesh(blade, vv.quads(18, 3, False), leaf)


def _kitchen():
    grout = mat("warm grout", "a79f8f", 0.72)
    box((0, -824, 440), (3100, 52, 2400), grout)
    colors = ("97a9a0", "9aafa6", "91a89e", "93a99f")
    tiles = [mat("celadon", c, 0.31, 0, 0.25) for c in colors]
    rng = np.random.default_rng(34)
    for j in range(11):
        for i in range(-7, 8):
            x = i * 192 + 96 * (j % 2)
            box(
                (x, -795.5, 48 + 96 * j),
                (189.5, 5, 93.5),
                rng.choice(tiles),
                1.9,
                (0, rng.uniform(-0.004, 0.004), 0),
            )
    oak = texture(mat("oiled oak", "976348"), "60351c", "ce9e63", (8, 44, 15), 0.18)
    box((0, -716, 344), (2280, 154, 24), oak, 2)
    enamel = mat("oatmeal enamel", "efe4cb", 0.27, 0, 0.23)
    crocks = mat("slate glaze", "204541", 0.22, 0, 0.32)
    for x, h, m in [(-385, 146, enamel), (-250, 183, enamel), (144, 138, crocks),
                    (278, 107, crocks), (562, 180, enamel)]:
        cyl((x, -719, 356), (x, -719, 356 + h), 56, m, 64, 6)
        cyl((x, -719, 356 + h), (x, -719, 369 + h), 55, oak, 64, 2)
    _crockery()
    _herbs()
    glass = vv.transparent("ribbed tumbler", "f9fdfd", 0.034, 0.045)

    def flutes(x, y, z):
        scale = 1 + 0.013 * np.sin(26 * np.arctan2(y, x)) * np.clip((100 - z) / 20, 0, 1)
        return x * scale, y * scale

    lathe(
        (23, -527, 0),
        [(27, 0), (28, 1.5), (34, 103), (33, 104), (32, 103),
         (26, 10), (0.1, 10), (0.1, 1), (27, 0)],
        glass, 156, squish=flutes,
    )
    ring((23, -527, 103), 33, 1.2, glass)


def dress():
    sc = vv.sc
    if not (vv.wide_view or vv.detail_view):
        sc.render.resolution_y = round(sc.render.resolution_x * 9 / 16)
    for ob in list(sc.objects):
        if ob.type == "LIGHT":
            ob.hide_render = True
        elif ob.type == "MESH" and ob.active_material.name == "maple":
            _stave(ob)
    for name, color, roughness in [
        ("graphite", "404954", 0.33),
        ("base", "50565e", 0.41),
        ("pad", "819090", 0.58),
        ("ceramic shell", "dae0dd", 0.31),
    ]:
        material = bpy.data.materials[name]
        carton.finish(material, 2.1, (roughness - 0.13, roughness + 0.18), 0.044)
        bsdf = material.node_tree.nodes["Principled BSDF"]
        bsdf.inputs["Base Color"].default_value = vv.col(color)
        bsdf.inputs["Roughness"].default_value = roughness
    carton.finish(vv.metal, 1.5, (0.17, 0.44), 0.018)
    _kitchen()
    sc.world.node_tree.nodes["Background"].inputs[1].default_value = 0.48
    sc.view_settings.exposure = 0.36
    # Broad window divided into two panes, with a cool bounce from the far wall.
    for y in (-235, 45):
        light((884, y, 611), (0, 0, 132), 256, 38, "fff2dd", 2.47)
    light((-670, -500, 690), (0, -48, 180), 362, 20, "daeaff", 0.58)
    light((-250, 735, 435), (0, 0, 132), 746, 14, "f1f6ff")
    light((310, -327, 547), (0, 0, 116), 125, 5, "fff6df", 1.44)


def _stave(ob):
    # Growth lines, pin knots, a worn cup mark and a fine-grained clear finish.
    i = round(ob.location.y / 122)
    rng = np.random.default_rng(506 + i)
    x = np.linspace(-850, 850, 4096, dtype=np.float32)[None, :]
    y = np.linspace(-61, 61, 300, dtype=np.float32)[:, None]
    def irregular(h, w):
        samples = rng.uniform(-1, 1, (h, w)).astype(np.float32)
        a = np.linspace(0, w - 1.001, x.size, dtype=np.float32)
        b = np.linspace(0, h - 1.001, y.size, dtype=np.float32)[:, None]
        row = a.astype(int)
        col = b.astype(int).ravel()
        band = samples[:, row] + np.diff(samples)[:, row] * (a % 1)
        return band[col, :] + (band[col + 1, :] - band[col, :]) * (b % 1)

    p = rng.uniform(0, 6, 3)
    grain = y + 1.6 * np.sin(x / 69 + y / 31 + p[0]) + 0.45 * np.sin(x / 17 + y / 6 + p[1])
    knot = np.hypot((x - rng.uniform(-530, 530)) * 0.32, y - rng.uniform(-55, 55))
    grain += 4.5 * np.exp(-knot / 18) * np.sin(y / 7 + p[2])
    grain += 0.10 * np.sin(x / 8 + y / 1.5)
    grain += 2.3 * irregular(9, 17) + 0.6 * irregular(22, 26)
    line = 0.5 + 0.5 * np.sin(grain * 2.5 + 1.6 * np.sin(grain / 4))
    value = 1.0 + 0.084 * irregular(8, 12) + 0.069 * irregular(62, 57) - 0.11 * line**8
    value += 0.079 * irregular(239, 147)
    value += rng.normal(0, 0.023, value.shape).astype(np.float32)
    value -= 0.21 * np.exp(-knot / 8) * (1 + 0.58 * np.sin(knot * 2.6))
    if i in (-2, -1):
        r = np.hypot(x - 18, y + ob.location.y + 172)
        value -= 0.11 * np.exp(-((r - 34) ** 2) / 3) * (1 + np.sin(x / 4)) / 2
    color = np.array((147, 107, 78), np.float32) * rng.uniform(0.94, 1.055)
    oak = carton.stock("oak stave", color * value[:, :, None], 0.5 + 0.2 * (value - 1), 846)
    ob.active_material = oak
    carton.mapped(
        ob, [(0.5 + v.co.x / 1700, 0.5 + v.co.y / 121.9) for v in ob.data.vertices]
    )


def _herbs():
    pot = mat("clay", "ac5a34", 0.61)
    earth = texture(mat("soil", "412620"), "32180e", "755339", (58,) * 3, 1)
    green = [mat("basil", tint, 0.42) for tint in ("436324", "738733", "335422")]
    x, y = -424, -633
    lathe((x, y, 0), [(36, 0), (38, 1), (49, 79), (53, 79), (53, 90),
                      (51, 92), (46, 92), (45, 76), (0.1, 76)], pot)
    cyl((x, y, 76), (x, y, 84), 45, earth)
    rng = np.random.default_rng(814)
    for j in range(11):
        a = 2.4 * j
        tip = np.array([x + 49 * sin(a), y + 49 * cos(a), rng.uniform(141, 229)])
        base = np.array([x + 16 * sin(a), y + 16 * cos(a), 84])
        cyl(base, tip, 1.2, green[1], 10)
        for k in range(5):
            a += 2.5
            length = rng.uniform(32, 52)
            u = (tip - base) * (0.55 + k * 0.11) + base
            across = np.array([cos(a), -sin(a), 0])
            along = np.array([sin(a), cos(a), (k - 1) * 0.28])
            points = [
                u + length * (t * along + s * t * (1 - t) * across)
                + (0, 0, 51 * t * (0.64 - t) + 4 * abs(s) * sin(pi * t))
                for t in np.linspace(0.003, 0.997, 9)
                for s in (-1, 0, 1)
            ]
            vv.mesh(points, vv.quads(9, 3, False), green[(j + k) % 3])
