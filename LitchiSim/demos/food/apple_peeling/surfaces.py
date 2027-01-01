"""Procedural materials in object or fruit coordinates, in millimetres."""

import bpy

from demos._bimanual.visual import col, link, mat, node


class Shade:
    """Principled material with a compact way to add nodes.

    Lowercase keywords set node properties, capitalised ones set inputs by name.
    """

    def __init__(self, name, color="808080", rough=0.5, material=None, **sockets):
        self.m = material or mat(name, color, rough)
        self.surface = self.m.node_tree.nodes["Principled BSDF"]
        self.set(**sockets)

    def put(self, socket, value):
        if isinstance(value, bpy.types.NodeSocket):
            link(self.m, value, socket)
        else:
            socket.default_value = col(value)

    def set(self, **sockets):
        for key, value in sockets.items():
            self.put(self.surface.inputs[key.replace("_", " ")], value)
        return self

    def __call__(self, kind, *args, out=0, **kw):
        n = node(self.m, kind)
        for key, value in kw.items():
            if key[0].islower():
                setattr(n, key, value)
        for socket, value in zip(n.inputs, args, strict=False):
            self.put(socket, value)
        for key, value in kw.items():
            if key[0].isupper():
                self.put(n.inputs[key.replace("_", " ")], value)
        return n.outputs[out]

    def attribute(self, name, out="Vector"):
        return self("Attribute", attribute_name=name, out=out)

    def where(self):
        return self("TexCoord", out="Object")

    def math(self, operation, *args):
        return self("Math", *args, operation=operation)

    def vector(self, operation, *args, out=0, **kw):
        return self("VectorMath", *args, operation=operation, out=out, **kw)

    def dot(self, a, b):
        return self.vector("DOT_PRODUCT", a, b, out=1)

    def step(self, x, low, high, a=0.0, b=1.0):
        return self("MapRange", x, low, high, a, b, interpolation_type="SMOOTHSTEP")

    def mix(self, amount, a, b, blend="MIX"):
        return self("MixRGB", amount, a, b, blend_type=blend)

    def sum(self, *terms):
        """Weighted sum of (value, weight) pairs, each centred on a noise mean of 0.5."""
        total = 0.0
        for value, weight in terms:
            centred = self.math("SUBTRACT", value, 0.5)
            total = self.math("MULTIPLY_ADD", centred, weight, total)
        return total

    def noise(self, at, size=(1, 1, 1), detail=3.0, rough=0.55, distort=0.0):
        """Noise with a characteristic feature size along each axis."""
        at = self.vector("DIVIDE", at, size)
        return self(
            "TexNoise",
            at,
            Scale=1.0,
            Detail=detail,
            Roughness=rough,
            Distortion=distort,
        )

    def cells(self, at, size, out="Distance", feature="F1"):
        return self("TexVoronoi", at, Scale=1.0 / size, out=out, feature=feature)

    def bump(self, *layers):
        """Stack (height, millimetres) layers from coarse to fine."""
        normal = None
        for height, depth in layers:
            kw = {} if normal is None else {"Normal": normal}
            normal = self("Bump", Strength=1.0, Distance=depth, Height=height, **kw)
        return self.set(Normal=normal)


def apple_skin(axis, east, north):
    """Striped red skin whose streaks follow the stem axis of the fruit."""
    s = Shade("apple skin", "a8171b", 0.4, Coat_Weight=0.4)
    rest = s.attribute("rest")
    seed = s.attribute("seed", "Fac")
    height = s.math("DIVIDE", s.dot(rest, axis), 42.85)
    shift = s("CombineXYZ", 0.0, 0.0, s.math("MULTIPLY", seed, 91.0))
    moved = s.vector("ADD", rest, shift)
    level = s.vector("SCALE", axis, Scale=s.dot(rest, axis))
    outward = s.vector("NORMALIZE", s.vector("SUBTRACT", rest, level))

    def streak(across, along, detail, rough=0.55):
        at = s(
            "CombineXYZ",
            s.math("MULTIPLY", s.dot(outward, east), 42.85 / across),
            s.math("MULTIPLY", s.dot(outward, north), 42.85 / across),
            s.math("MULTIPLY_ADD", height, 42.85 / along, s.math("MULTIPLY", seed, 57)),
        )
        return s("TexNoise", at, Scale=1.0, Detail=detail, Roughness=rough)

    broad = streak(9.0, 60.0, 3)
    fine = streak(1.7, 26.0, 5, 0.65)
    hair = streak(0.55, 9.0, 3)
    dash = streak(3.4, 15.0, 3)
    blush = s.noise(moved, (46, 46, 46), 2)
    cover = s.sum((blush, 1.7), (broad, 1.0), (dash, 1.1), (fine, 1.0), (hair, 0.4))
    tone = s("ValToRGB", s.step(cover, -0.74, 0.3))
    ramp = tone.node.color_ramp
    ramp.elements[0].color = col("d6b05e")
    ramp.elements[1].color = col("7c1019")
    for at, c in [(0.24, "cb8a45"), (0.46, "ae3a28"), (0.72, "94191f")]:
        ramp.elements.new(at).color = col(c)
    deep = s.step(s.sum((fine, 0.7), (hair, 0.6)), 0.03, 0.2)
    color = s.mix(s.math("MULTIPLY", deep, 0.62), tone, "62060f")

    # The hollows at both ends keep the ground colour, the stem end is russeted.
    speck = s.noise(rest, (1.4, 1.4, 1.4), 4, 0.7)
    edge = s.math("MULTIPLY_ADD", s.sum((fine, 1.0)), 0.2, height)
    color = s.mix(s.step(edge, 0.84, 0.97, 0, 0.85), color, "a99a3a")
    russet = s.math("MULTIPLY", s.step(height, 0.93, 0.985), s.step(speck, 0.4, 0.62))
    color = s.mix(russet, color, "8d6236")
    color = s.mix(s.step(edge, -0.88, -0.98, 0, 0.8), color, "b88b35")

    # Lenticels: each cell of a 2.3 mm lattice draws its own size, many stay invisible.
    draw = s("SeparateXYZ", s.cells(moved, 2.3, "Color"))
    size = s.step(draw, 0.1, 1.0, 0.0, 0.15)
    away = s.cells(moved, 2.3)
    dots = s.step(s.math("SUBTRACT", away, size), 0.015, -0.03)
    color = s.mix(s.math("MULTIPLY", dots, 0.62), color, "deb184")
    # Wax bloom, thinned where the fruit has been handled.
    rub = s.noise(rest, (17, 17, 17), 4, 0.6)
    s.set(
        Base_Color=color,
        Roughness=s.math("ADD", s.step(rub, 0.34, 0.68, 0.36, 0.54), russet),
        Coat_Roughness=s.step(rub, 0.38, 0.62, 0.07, 0.2),
        Subsurface_Weight=0.08,
        Subsurface_Radius=(1.0, 0.22, 0.1),
        Subsurface_Scale=1.0,
    )
    return s.bump(
        (s.noise(rest, (13, 13, 13), 2), 0.45), (fine, 0.035), (dots, 0.03)
    ).m


def apple_flesh():
    """Moist cut flesh.

    The track attribute runs along and across the cut. Its third part marks the core line.
    """
    s = Shade("apple flesh", "f3e8c4", 0.36, Coat_Weight=0.4, Coat_Roughness=0.09)
    rest = s.attribute("rest")
    track = s.attribute("track")
    cloud = s.noise(rest, (8, 8, 8), 3)
    grain = s.noise(rest, (0.55, 0.55, 0.55), 3, 0.7)
    chatter = s.noise(track, (1.05, 11, 1), 3, 0.6, 0.4)
    drag = s.noise(track, (26, 0.42, 1), 3, 0.65)
    color = s.mix(s.step(cloud, 0.3, 0.7), "f2e4b8", "f7eed2")
    color = s.mix(s.step(drag, 0.56, 0.74, 0, 0.42), color, "dcc688")
    color = s.mix(s.step(grain, 0.6, 0.75, 0, 0.35), color, "fffaea")
    core = s("SeparateXYZ", track, out=2)
    color = s.mix(s.math("MULTIPLY", core, 0.6), color, "b9b26a")
    across = s.math("ABSOLUTE", s("SeparateXYZ", track, out=1))
    color = s.mix(s.step(across, 5.7, 7.1, 0, 0.42), color, "d3ca82")
    s.set(
        Base_Color=color,
        Roughness=s.step(s.noise(rest, (3.1, 3.1, 3.1), 4, 0.65), 0.34, 0.66, 0.2, 0.5),
        Subsurface_Weight=0.45,
        Subsurface_Radius=(1.0, 0.62, 0.3),
        Subsurface_Scale=2.4,
    )
    return s.bump((chatter, 0.22), (drag, 0.07), (grain, 0.09)).m


def bark():
    s = Shade("stem", "5b3d22", 0.72)
    at = s.where()
    n = s.noise(at, (0.5, 0.5, 2.6), 4, 0.7)
    s.set(Base_Color=s.mix(s.step(n, 0.36, 0.66), "3c2614", "8a6a40"))
    return s.bump((n, 0.3)).m


def plastic(name, dark, light, rough=0.45, grain=0.012, scuff=0.3, material=None, **kw):
    """Moulded shell with uneven sheen, handling marks and a fine mould texture."""
    s = Shade(name, dark, rough, material, **kw)
    at = s.where()
    patch = s.noise(at, (31, 31, 31), 4, 0.62)
    smear = s.noise(at, (5, 13, 8), 4, 0.6, 1.2)
    nick = s.step(s.noise(at, (0.35, 24, 1.1), 2), 0.72, 0.78, 0, scuff)
    color = s.mix(s.step(patch, 0.3, 0.72), dark, light)
    wear = s.math("ADD", s.sum((patch, 0.3), (smear, 0.24)), nick)
    s.set(
        Base_Color=s.mix(s.math("MULTIPLY", nick, 0.5), color, "9a9d9d"),
        Roughness=s.math("ADD", wear, rough),
    )
    return s.bump((s.noise(at, (0.42, 0.42, 0.42), 2), grain)).m


def steel(name, rough=0.24, color="c9ccce", along=(40, 0.16, 0.16), spread=1.0, material=None):
    """Ground steel. Long features follow the grinding direction."""
    s = Shade(name, color, rough, material, Metallic=1.0)
    at = s.where()
    line = s.noise(at, along, 3, 0.6)
    smear = s.noise(at, (9, 7, 11), 4, 0.6, 0.8)
    wear = s.sum((line, 0.3 * spread), (smear, 0.34 * spread))
    s.set(
        Base_Color=s.mix(s.step(smear, 0.35, 0.7, 0, spread), color, "a9adb0"),
        Roughness=s.math("ADD", wear, rough),
    )
    return s.bump((line, 0.012)).m


def silicone(name, color, light, material=None):
    s = Shade(name, color, 0.62, material, Metallic=0.0, Subsurface_Weight=0.1)
    s.set(Subsurface_Scale=1.0)
    at = s.where()
    s.set(
        Base_Color=s.mix(s.step(s.noise(at, (7, 7, 7), 4), 0.35, 0.7), color, light),
        Roughness=s.step(s.noise(at, (4, 4, 4), 3), 0.3, 0.7, 0.5, 0.72),
    )
    return s.bump((s.cells(at, 0.85), 0.05)).m


def timber(name, pale, dark, worn=0.0):
    """Straight-grained wood along local X, varied per board by the seed attribute."""
    s = Shade(name, pale, 0.5)
    at = s.where()
    seed = s.attribute("seed", "Fac")
    shift = s.vector("MULTIPLY", s("CombineXYZ", seed, seed, seed), (900, 370, 530))
    moved = s.vector("ADD", at, shift)
    ring = s.noise(moved, (520, 12, 12), 3, 0.5, 0.3)
    line = s.noise(moved, (210, 1.5, 1.5), 4, 0.65)
    fibre = s.noise(moved, (19, 0.4, 0.4), 3, 0.65)
    pore = s.step(s.noise(moved, (6, 0.3, 0.3), 2), 0.6, 0.7)
    figure = s.sum((ring, 0.9), (line, 0.65), (fibre, 0.5))
    color = s.mix(s.step(figure, -0.5, 0.5), pale, dark)
    tone = s.step(s("TexWhiteNoise", W=seed, noise_dimensions="1D"), 0, 1, 0.72, 1.14)
    color = s.vector("SCALE", color, Scale=tone)
    color = s.mix(s.math("MULTIPLY", pore, 0.45), color, "5b3c20")
    rough = s.math("MULTIPLY_ADD", s.noise(at, (60, 44, 60), 4, 0.6), 0.34, 0.3)
    layers = [(ring, 0.05), (fibre, 0.03), (pore, -0.06)]
    if worn:
        cuts = 0.0
        for turn, reach in [(0.35, 95), (-0.62, 60), (1.32, 75)]:
            turned = s("VectorRotate", at, Angle=turn, rotation_type="Z_AXIS")
            cut = s.step(s.noise(turned, (reach, 0.42, 400), 1), 0.76, 0.80)
            where = s.step(s.noise(turned, (130, 100, 400), 2), 0.47, 0.6)
            cuts = s.math("MAXIMUM", cuts, s.math("MULTIPLY", cut, where))
        color = s.mix(s.math("MULTIPLY", cuts, 0.5 * worn), color, "6b4a2b")
        layers.append((cuts, -0.12))
        stain = s.step(s.noise(at, (150, 120, 400), 5, 0.62, 0.6), 0.52, 0.68)
        color = s.mix(s.math("MULTIPLY", stain, 0.26 * worn), color, "8f6a44")
        # Two dried rings left by wet glasses.
        for x, y, r in [(-205, 128, 34), (-172, 154, 34), (238, 236, 41)]:
            away = s.vector("DISTANCE", at, (x, y, 0), out=1)
            band = s.step(s.math("ABSOLUTE", s.math("SUBTRACT", away, r)), 1.5, 0.5)
            band = s.math("MULTIPLY", band, s.step(s.noise(at, (22, 22, 22), 3), 0.4, 0.6))
            color = s.mix(s.math("MULTIPLY", band, 0.38), color, "7d5a38")
    s.set(Base_Color=color, Roughness=rough)
    return s.bump(*layers).m


def glaze(name, a, b):
    """Hand-glazed tile. The seed attribute changes each tile's colour."""
    s = Shade(name, a, 0.13, Coat_Weight=0.5, Coat_Roughness=0.06)
    at = s.where()
    seed = s.attribute("seed", "Fac")
    pool = s.noise(at, (34, 34, 34), 4, 0.6)
    tone = s.math("ADD", s("TexWhiteNoise", W=seed, noise_dimensions="1D"), s.sum((pool, 1.2)))
    s.set(
        Base_Color=s.mix(s.step(tone, 0, 1), a, b),
        Roughness=s.step(pool, 0.35, 0.7, 0.1, 0.24),
    )
    return s.bump((s.noise(at, (27, 27, 27), 2), 0.9), (pool, 0.12)).m


def ceramic(name, color, speck="6a5a48"):
    s = Shade(name, color, 0.26, Coat_Weight=0.3)
    at = s.where()
    dots = s.step(s.cells(at, 5.5), 0.13, 0.08, 0, 0.7)
    s.set(Base_Color=s.mix(dots, color, speck))
    return s.bump((s.noise(at, (18, 18, 6), 2), 0.25)).m


def linen(name, base, stripe):
    """Plain weave. The track attribute holds the flat cloth position."""
    s = Shade(name, base, 0.88, Sheen_Weight=0.25)
    flat = s.attribute("track")
    x, y = (s("SeparateXYZ", flat, out=i) for i in (0, 1))
    warp = s.math("SINE", s.math("MULTIPLY", x, 4.6))
    weft = s.math("SINE", s.math("MULTIPLY", y, 4.6))
    weave = s.math("MULTIPLY_ADD", s.math("MULTIPLY", warp, weft), 0.5, 0.5)
    slub = s.math(
        "ADD", s.noise(flat, (40, 0.9, 1), 2), s.noise(flat, (0.9, 40, 1), 2)
    )
    band = s.math("PINGPONG", x, 26.0)
    lines = s.math("MULTIPLY", s.step(band, 7.6, 8.0), s.step(band, 13.4, 13.0))
    color = s.mix(s.math("MULTIPLY", lines, 0.8), base, stripe)
    shade = s.math("MULTIPLY_ADD", s.math("ADD", slub, s.math("MULTIPLY", weave, 0.5)), 0.3, 0.55)
    s.set(Base_Color=s.vector("SCALE", color, Scale=shade))
    return s.bump((slub, 0.22), (weave, 0.22)).m


def glow(name, low, high, strength):
    """Overcast sky above a dim garden, seen only through the window and in reflections."""
    s = Shade(name, "000000", 1.0)
    z = s("SeparateXYZ", s.where(), out=2)
    s.set(
        Emission_Color=s.mix(s.step(z, -260, 60), low, high), Emission_Strength=strength
    )
    return s.m
