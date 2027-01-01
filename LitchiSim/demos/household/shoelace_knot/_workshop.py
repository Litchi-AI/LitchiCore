"""Local Cycles finishes and static shoe repair bench, in millimetres."""

from math import cos, pi, sin

import bpy
import numpy as np

from demos._bimanual import visual as v
from demos._bimanual.visual import box, col, cyl, lathe, link, mat, node, ring


def _ramp(m, source, low, high):
    ramp = node(m, "ValToRGB")
    a, b = ramp.color_ramp.elements
    a.color, b.color = col(low), col(high)
    link(m, source, ramp.inputs[0])
    return ramp.outputs[0]


def _relief(m, value, depth):
    bsdf = m.node_tree.nodes["Principled BSDF"]
    bump = node(m, "Bump")
    bump.inputs["Distance"].default_value = depth
    bump.inputs["Strength"].default_value = 0.55
    link(m, value, bump.inputs["Height"])
    link(m, bump.outputs[0], bsdf.inputs["Normal"])


def _grain(m, scales, depth, rough, colors=None):
    """Local coordinates keep the scale independent of the part's bounding box."""
    bsdf = m.node_tree.nodes["Principled BSDF"]
    coord = node(m, "TexCoord")
    scale = node(m, "VectorMath")
    scale.operation = "MULTIPLY"
    scale.inputs[1].default_value = scales
    link(m, coord.outputs["Object"], scale.inputs[0])
    n = node(m, "TexNoise")
    n.inputs["Scale"].default_value = 1.0
    n.inputs["Detail"].default_value = 4.0
    n.inputs["Roughness"].default_value = 0.62
    link(m, scale.outputs[0], n.inputs[0])
    fac = n.outputs["Fac"]
    if colors:
        link(m, _ramp(m, fac, *colors), bsdf.inputs["Base Color"])
    link(m, _ramp(m, fac, *[(r, r, r, 1) for r in rough]), bsdf.inputs["Roughness"])
    _relief(m, fac, depth)
    return m


def _tile(name, h):
    """Build a linear height tile in memory. No file textures or displacement."""
    rows, cols = h.shape
    image = bpy.data.images.new(name, width=cols, height=rows, alpha=False)
    image.colorspace_settings.name = "Non-Color"
    pixels = np.ones((rows, cols, 4), np.float32)
    pixels[:, :, :3] = h.clip(0, 1)[:, :, None]
    image.pixels.foreach_set(pixels.ravel())
    image.update()
    return image


def _cloth(name, tile, colors, depth, scale, uv=False):
    m = mat(name, colors[0], 0.68)
    bsdf = m.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Sheen Weight"].default_value = 0.115
    coords = node(m, "TexCoord")
    size = node(m, "VectorMath")
    size.operation = "MULTIPLY"
    size.inputs[1].default_value = (*scale, 1)
    link(m, coords.outputs["UV" if uv else "Object"], size.inputs[0])
    tex = node(m, "TexImage")
    tex.image = tile
    link(m, size.outputs[0], tex.inputs[0])
    h = tex.outputs[0]
    link(m, _ramp(m, h, *colors), bsdf.inputs["Base Color"])
    link(m, _ramp(m, h, (0.82,)*4, (0.48,)*4), bsdf.inputs["Roughness"])
    _relief(m, h, depth)
    return m


def fabric():
    # POLY bevel UVs run from root to tip along U, around the cord along V.
    # The original two fillet passes preserve knot indices, even while bending.
    y, x = np.mgrid[0:512, 0:512].astype(np.float32) / 512
    a, b = 12*x + 8*y, 12*x - 8*y
    over = (np.floor(a) + np.floor(b)) % 4 < 2
    u, w = np.where(over, a, b), np.where(over, b, a)
    high = abs(np.sin(pi*u))**0.37
    fibers = np.cos(10*pi*u + 0.7*np.sin(2*pi*w))
    rng = np.random.default_rng(39)
    h = 0.08 + high*(0.62 + 0.19*(u % 4 < 1)) + 0.082*fibers
    braid = _tile("Interlaced sheath", h + rng.normal(0, 0.044, h.shape))
    yarn = [
        _cloth("Indigo braid", braid, ("062456", "2799ec"), 0.38, (406/32, 1), True),
        _cloth("Poppy braid", braid, ("80180c", "ff692f"), 0.38, (224/32, 1), True),
    ]
    wale = 28*y + 0.22*np.cos(2*pi*20*x)
    knit = abs(np.sin(pi*wale))**0.5 * abs(np.sin(pi*20*x))**0.4
    upper = _tile("Canvas stitch", knit + rng.normal(0, 0.082, knit.shape))
    return (
        yarn,
        _cloth("Indigo cotton", upper, ("122837", "536870"), 0.16, (1/24, 1/24)),
        _cloth("Canvas tongue", upper, ("785d43", "ccb494"), 0.12, (1/19, 1/19)),
    )


def lighting():
    # The robot setup supplies six studio lights. Use a side window and work lights here.
    v.sc.view_settings.exposure = 0.60
    for light in bpy.data.lights:
        light.energy = 0
    bg = v.sc.world.node_tree.nodes["Background"]
    bg.inputs[0].default_value = (0.57, 0.69, 0.82, 1)
    bg.inputs[1].default_value = 0.47
    v.light((595, 252, 532), (38, 0, 48), 310, 26, "ffefd8", 1.75)
    v.light((-510, 300, 410), (0, 20, 68), 515, 7.8, "d5e7ff", 1.15)
    v.light((-250, -460, 380), (20, -50, 65), 630, 10.2, "fff2dd", 0.34)
    v.light((-72, 658, 262), (0, 0, 135), 520, 3.8, "e4efff", 0.6)
    v.light((300, -380, 530), (100, -700, 120), 275, 2.4, "ffdfb4", 1.35)
    for name, roughness, scale, depth in [
        ("ceramic shell", (0.22, 0.46), 0.43, 0.012),
        ("graphite", (0.30, 0.53), 0.92, 0.016),
        ("pad", (0.48, 0.77), 1.8, 0.032),
        ("aluminium", (0.19, 0.36), 2.1, 0.009),
        ("base", (0.27, 0.45), 0.61, 0.015),
    ]:
        _grain(bpy.data.materials[name], (scale,)*3, depth, roughness)
    _bench_oak()


def _bench_oak():
    """One physical map across the existing planks. The visible field is 1024 by 512 mm."""
    rng = np.random.default_rng(146)
    x = np.arange(-2048, 2048, dtype=np.float32)[None, :] / 4
    y = np.arange(-1024, 1024, dtype=np.float32)[:, None] / 4
    board = np.rint(y / 122)
    t = x + 163*board
    grain = y + 4.5*np.sin(0.012*t + y/83) + 1.2*np.sin(0.045*t + y/37)
    grain += 8*np.exp(-((x+203)**2/2500 + (y-76)**2/144))
    grain -= 6*np.exp(-((x-268)**2/4400 + (y+113)**2/196))
    phase = 0.89*grain + np.sin(grain*0.23 + 3*np.cos(0.013*t))
    pores = rng.standard_normal(t.shape, dtype=np.float32)
    pores = (pores + np.roll(pores, 1, 1) + np.roll(pores, 2, 1))/3
    shade = 0.56 + 0.034*board + 0.044*np.cos(0.24*grain) + 0.058*pores
    shade -= 0.116*np.maximum(0, np.cos(phase))**6
    shade += 0.05*np.sin(3.3*phase + 0.1*pores)
    shade -= 0.16*np.exp(-((abs(y-board*122)-61)/0.94)**2)
    # Old wax marks and shallow cuts, fixed to the work surface.
    for cx, cy, r in [(-128, -157, 36), (235, 52, 29), (-236, 129, 47)]:
        ring = np.hypot(x-cx, y-cy)
        shade -= (0.09+0.065*np.sin(x*0.073+0.15*y))*np.exp(-((ring-r)/1.6)**2)
    for i in range(500):
        u, w = rng.integers(360, 3710), rng.integers(290, 1770)
        length = rng.uniform(10, 132)
        angle = rng.uniform(-1.2, 1.2)
        d = np.arange(-length, length, 0.75)
        a, b = (w+d*sin(angle)).astype(int), (u+d*cos(angle)).astype(int)
        shade[a, b] += rng.uniform(-0.25, 0.15)*(1 - (d/length)**2)
    m = mat("Worn oak", "996636")
    bsdf = m.node_tree.nodes["Principled BSDF"]
    coords = node(m, "TexCoord")
    boards = [ob for ob in v.sc.objects if ob.active_material == bpy.data.materials["maple"]]
    coords.object = min(boards, key=lambda ob: abs(ob.location.y))
    size = node(m, "VectorMath")
    size.operation = "MULTIPLY_ADD"
    size.inputs[1].default_value = (1/1024, 1/512, 1)
    size.inputs[2].default_value = (0.5, 0.5, 0)
    link(m, coords.outputs["Object"], size.inputs[0])
    tex = node(m, "TexImage")
    tex.image = _tile("Wax, grain and knife marks", shade)
    link(m, size.outputs[0], tex.inputs[0])
    tone = tex.outputs[0]
    link(m, _ramp(m, tone, "422514", "c39872"), bsdf.inputs["Base Color"])
    link(m, _ramp(m, tone, (0.76,)*4, (0.32,)*4), bsdf.inputs["Roughness"])
    _relief(m, tone, 0.28)
    for ob in boards:
        ob.data.materials[0] = m


def dress():
    """All non-interactive objects sit on the bench or the back wall."""
    oak = _grain(mat("Beech", "936342"), (0.02, 0.52, 0.3), 0.12, (0.3, 0.61),
                 ("633a20", "c9905b"))
    wall = _grain(mat("Limewash", "958f7d"), (0.05,)*3, 0.4, (0.7, 0.85),
                  ("706c5c", "c4bbaa"))
    rail = mat("Stained wood", "513421", 0.53)
    brass = mat("Antiqued brass", "c79957", 0.32, 0.84)
    enamel = mat("Bottle green enamel", "193635", 0.32, 0.28, 0.23)
    iron = mat("Blued steel", "2b3030", 0.34, 0.76)
    ivory = mat("Waxed thread", "e0c18c", 0.65)
    box((0, -805, 410), (2200, 20, 880), wall, 2)
    box((0, -753, 94), (1560, 84, 20), oak, 1.8)
    box((0, -786, 40), (1670, 18, 80), rail, 1.2)
    for x in (-650, -361, -34, 285, 609):
        box((x, -789, 474), (11, 12, 740), rail, 1)
    for x, y, h, shade in [
        (-228, -754, 82, enamel), (-161, -751, 101, ivory),
        (-93, -752, 73, rail), (49, -753, 95, ivory), (120, -755, 80, enamel),
    ]:
        cyl((x, y, 104), (x, y, 108), 31, oak, 48, 1.5)
        cyl((x, y, 108), (x, y, 104+h), 26, shade, 48, 2)
        cyl((x, y, 104+h), (x, y, 108+h), 31, oak, 48, 1.5)
        cyl((x, y, 108+h), (x, y, 115+h), 11, rail, 40, 1)
    # A bank of small drawers for eyelets and ferrules.
    box((0, -645, 69), (505, 86, 138), rail, 3)
    fronts = _grain(mat("Drawer fronts", "704522"), (0.022, 0.4, 0.83), 0.18,
                    (0.31, 0.67), ("391f17", "825234"))
    for x in (-198, -99, 0, 99, 198):
        for z in (36, 101):
            box((x, -598, z), (96, 8, 62), fronts, 1.5)
            box((x, -593, z+4), (35, 2, 16), brass, 0.6)
            box((x, -591.6, z+4), (28, 0.8, 10), ivory, 0.2)
            cyl((x, -594, z-13), (x, -584, z-13), 6, iron, 32, 1.6)
    # Rolled lid and recessed inner line on the shallow wax tin.
    p = (-160, -180, 0)
    lathe(p, [(35, 0), (36, 1), (36, 12), (37, 13), (37, 18), (36, 19)], enamel, cap=True)
    for z in (1, 12, 18):
        ring((*p[:2], z), 36 if z<18 else 36.6, 0.65, brass)
    ring((*p[:2], 19), 30, 0.36, brass)
    wax = _grain(mat("Shoe wax", "321e12", 0.44, 0, 0.1), (0.17, 0.24, 0.08),
                 1.8, (0.21, 0.64), ("1d1009", "613f22"))
    cyl((*p[:2], 19), (*p[:2], 19.2), 29, wax, 64)
    # A spare blacking lid upside down, paper liner showing at the rim.
    lining = _grain(mat("Uncoated card", "bb9c73"), (0.7,)*3, 0.05,
                    (0.63, 0.83), ("755032", "c8ab83"))
    cyl((-82, -201, 0), (-82, -201, 2), 37.8, iron, 56, 0.8)
    lathe((-82, -201, 2), [(38, 0), (38, 6), (37.3, 6), (37.3, 0)], brass)
    cyl((-82, -201, 2), (-82, -201, 2.25), 35, lining, 56)
    ring((-82, -201, 8), 37.65, 0.45, iron)
    # The horsehair brush rests on its bristles.
    angle = -0.27
    def brush_point(x, y, z):
        return (261+x*cos(angle)-y*sin(angle), 173+x*sin(angle)+y*cos(angle), z)
    for z, width, material, bevel in [(22, 6, rail, 2.5), (26, 2, ivory, 0.6), (34, 14, oak, 6)]:
        box(brush_point(0, 0, z), (146, 51, width), material, bevel, (0, 0, angle))
    hair = _grain(mat("Horsehair", "403328"), (1.5, 1.5, 0.05), 0.3,
                  (0.49, 0.8), ("241a16", "846649"))
    for x in range(-60, 66, 10):
        for y in (-15, -5, 5, 15):
            lathe(brush_point(x, y, 0), [(4.8, 0), (4.9, 3), (3.8, 19)], hair, 16, cap=True)
    # A leather awl with a turned handle and a crimped brass collar.
    axis = (cos(-0.20), sin(-0.20), 0)
    pos = (245, -164, 10)
    lathe(pos, [(0.2, 0), (1, 10), (2, 44)], iron, 32, axis, cap=True)
    lathe(pos, [(4.5, 44), (5, 46), (5, 56)], brass, 40, axis, cap=True)
    lathe(pos, [(5, 56), (6, 61), (9.8, 82), (10, 103), (8, 109), (3, 111)],
          oak, 48, axis, cap=True)


def footbed():
    m = _grain(mat("EVA", "d6c4a5"), (1.9,)*3, 0.075, (0.44, 0.76))
    coord = node(m, "TexCoord")
    center = node(m, "VectorMath")
    center.operation = "ADD"
    center.inputs[1].default_value = (86, 0, -9)
    link(m, coord.outputs["Object"], center.inputs[0])
    radius = node(m, "VectorMath")
    radius.operation = "LENGTH"
    link(m, center.outputs[0], radius.inputs[0])
    scale = node(m, "MapRange")
    scale.inputs["From Min"].default_value = 39.4
    scale.inputs["From Max"].default_value = 41.2
    link(m, radius.outputs["Value"], scale.inputs[0])
    bsdf = m.node_tree.nodes["Principled BSDF"]
    link(m, _ramp(m, scale.outputs[0], "192935", "dfccad"), bsdf.inputs["Base Color"])
    return m


def tab():
    m = _grain(mat("Woven tab", "243240"), (2, 1, 2), 0.06, (0.45, 0.73))
    coord = node(m, "TexCoord")
    axis = node(m, "SeparateXYZ")
    link(m, coord.outputs["Generated"], axis.inputs[0])
    ramp = node(m, "ValToRGB")
    colors = ramp.color_ramp.elements
    ramp.color_ramp.interpolation = "CONSTANT"
    colors[0].color = colors[1].color = col("192634")
    for s in (0.22, 0.69):
        for d, c in [(0, "cdb590"), (0.026, "a74b2c"), (0.068, "cdb590"), (0.094, "192634")]:
            colors.new(s+d).color = col(c)
    link(m, axis.outputs[1], ramp.inputs[0])
    link(m, ramp.outputs[0], m.node_tree.nodes["Principled BSDF"].inputs["Base Color"])
    return m
