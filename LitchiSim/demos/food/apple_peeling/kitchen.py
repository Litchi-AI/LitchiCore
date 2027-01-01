"""Fruit counter around the recorded action. Nothing here takes part in the physics.

The worktop keeps its solved height. Every other part stays at least 20 mm outside
the volume swept by the arms, hands and peeler.
"""

from math import cos, pi, sin

import bpy
import numpy as np
from mathutils import Matrix, Vector

from demos._bimanual import visual as vv
from demos._bimanual.visual import box, col, cyl, lathe, mat, mesh, quads, tube

from . import surfaces

WALL = -604.0
# Direction from the counter towards the sun.
SUN = (0.8, 0.2, 0.5)
CORNERS = np.array(
    [
        (x, y, z)
        for z in (-0.5, 0.5)
        for x, y in [(-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)]
    ]
)
SIDES = np.array(
    [(3, 2, 1, 0), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
)


def tag(ob, name, values):
    """Store per-point values, scalar or vector, for the material."""
    values = np.asarray(values, np.float32)
    kind, field = ("FLOAT", "value") if values.ndim == 1 else ("FLOAT_VECTOR", "vector")
    data = ob.data.attributes.new(name=name, type=kind, domain="POINT")
    data.data.foreach_set(field, values.ravel())
    return ob


def blocks(centres, sizes, material, bevel, tilt=None):
    """Many separate boxes in one mesh, each with its own seed."""
    centres, sizes = np.asarray(centres, float), np.asarray(sizes, float)
    points = CORNERS[None] * sizes[:, None]
    if tilt is not None:
        points[..., 1] += np.einsum("nj,nkj->nk", tilt, points[..., [0, 2]])
    points += centres[:, None]
    n = len(centres)
    faces = (SIDES[None] + 8 * np.arange(n)[:, None, None]).reshape(-1, 4)
    ob = mesh(points.reshape(-1, 3), faces.tolist(), material, False, bevel)
    return tag(ob, "seed", np.repeat(np.arange(n) * 0.137 + 0.05, 8))


def worktop(wood):
    """Oiled block of 41 mm staves with staggered butt joints."""
    rng = np.random.default_rng(4)
    centres, sizes = [], []
    for y in np.arange(WALL + 24.5, 700, 41.0):
        x = -1500 - rng.uniform(0, 500)
        while x < 1500:
            length = rng.uniform(380, 860)
            centres.append((x + length / 2, y, -21))
            sizes.append((length - 0.15, 40.85, 42))
            x += length
    return blocks(centres, sizes, wood, 0.25)


def tiled_wall(tile, grout):
    rng = np.random.default_rng(9)
    centres, sizes = [], []
    for x in np.arange(-1488, 1500, 64.0):
        for z in np.arange(88, 1000, 184.0):
            centres.append((x, WALL + 3 + rng.uniform(-0.5, 0.5), z))
            sizes.append((61.5, 10, 181.5))
    blocks(centres, sizes, tile, 1.6, rng.normal(0, 0.006, (len(centres), 2)))
    box((0, WALL - 9, 600), (3200, 20, 1400), grout)


def fruit(material, basis, place, radius=40.0, seed=1.0, turn=(0, 0, 0), squat=0.93):
    """A loose apple with a stem hollow, shaded in the same coordinates as the subject."""
    b = np.linspace(-pi / 2, pi / 2, 56)[:, None]
    a = np.linspace(0, 2 * pi, 72, endpoint=False)[None]
    lobes = 1 + 0.018 * np.cos(5 * a + seed) * np.clip(-np.sin(b), 0, 1)
    r = 42.85 - 11 * np.exp(-26 * (1 - np.sin(b))) - 6 * np.exp(-34 * (1 + np.sin(b)))
    r = r * lobes * (1 + 0.03 * np.sin(b))
    ring = np.cos(a) * np.cos(b), np.sin(a) * np.cos(b), np.sin(b)
    unit = np.stack(np.broadcast_arrays(*ring), -1)
    points = (unit * r[..., None]).reshape(-1, 3)
    ob = mesh(points * [1, 1, squat] * (radius / 42.85), quads(56, 72), material)
    tag(ob, "rest", points @ basis)
    tag(ob, "seed", np.full(len(points), seed))
    ob.location = place
    ob.rotation_euler = turn
    return ob


def wedge(skin, flesh, pip, basis, place, turn, seed, width=pi / 3.2):
    """One cut segment resting on a flesh face, its other cut face turned to local -X."""
    a = np.linspace(0, width, 14)
    b = np.linspace(-pi / 2, pi / 2, 90)
    r = 40 - 9 * np.exp(-26 * (1 - np.sin(b))) - 5 * np.exp(-34 * (1 + np.sin(b)))
    out, up = r * np.cos(b), r * np.sin(b)
    rind = [np.outer(np.cos(a), out), np.outer(np.sin(a), out), np.outer(np.ones(14), up)]
    rind = np.stack(rind, -1)
    parts = [mesh(rind.reshape(-1, 3), quads(14, 90, False), skin)]
    tag(parts[0], "rest", rind.reshape(-1, 3) @ basis)
    tag(parts[0], "seed", np.full(14 * 90, seed))
    for side in (0, 13):
        t = np.linspace(0, 1, 60)[:, None, None]
        core = np.zeros_like(rind[side])
        core[:, 2] = 0.72 * rind[side, :, 2]
        cut = core + t * (rind[side] - core)
        ob = mesh(cut.reshape(-1, 3), quads(60, 90, False), flesh)
        tag(ob, "rest", cut.reshape(-1, 3) + seed * 50)
        # A fine green line outlines the core and joins the stem to the calyx.
        out, up = np.hypot(cut[..., 0], cut[..., 1]), cut[..., 2]
        heart = np.hypot(out / 17, (up - 1) / 20)
        line = np.exp(-(((heart - 1) * 24) ** 2))
        line += np.exp(-((out / 0.8) ** 2)) * (heart > 0.45)
        pod = 0.45 * np.exp(-(((out - 7.5) / 3.6) ** 2) - ((up - 1) / 10) ** 2)
        rim = 7.0 * np.broadcast_to(t[..., 0], up.shape) ** 9
        tag(ob, "track", np.stack([up, rim, np.minimum(1, line + pod)], -1).reshape(-1, 3))
        parts.append(ob)
    t = np.linspace(-pi / 2, pi / 2, 14)
    shape = [(max(0.02, 1.9 * cos(u) * (1 - 0.3 * sin(u))), 3.9 * sin(u)) for u in t]
    for z, lean in ((7.5, 0.25), (-6.0, -0.3))[: 1 + int(seed) % 2]:
        at = (8.5 * cos(width), 8.5 * sin(width), z)
        parts.append(lathe(at, shape, pip, 24, (lean * cos(width), lean * sin(width), 1)))
    pose = Matrix.Translation(place) @ Matrix.Rotation(turn, 4, "Z")
    pose = pose @ Matrix.Rotation(pi / 2, 4, "X")
    for ob in parts:
        ob.matrix_world = pose @ ob.matrix_basis


def crate(wood, place, size, turn):
    """Slatted box: two boards per side on corner posts, with a planked floor."""
    w, d, h = size
    start = set(bpy.data.objects)
    centres, sizes = [], []
    for z in (h * 0.27, h * 0.77):
        for sg in (-1, 1):
            centres += [(0, sg * d / 2, z)]
            sizes += [(w + 9, 9, h * 0.44)]
    for x in np.linspace(-w / 2 + 24, w / 2 - 24, 6):
        centres.append((x, 0, 8))
        sizes.append((44, d - 11, 7))
    ob = blocks(centres[:4], sizes[:4], wood, 0.8)
    turned = [(y, x, z) for x, y, z in centres[4:]], [(b, a, c) for a, b, c in sizes[4:]]
    floor = blocks(*turned, wood, 0.6)
    floor.rotation_euler.z = -pi / 2
    spots = [(0, x, z) for x in (-w / 2, w / 2) for z in (h * 0.27, h * 0.77)]
    ends = blocks(spots, [(d - 10, 9, h * 0.44)] * 4, wood, 0.8)
    ends.rotation_euler.z = -pi / 2
    for x in (-1, 1):
        for y in (-1, 1):
            box((x * (w / 2 - 14), y * (d / 2 - 14), h / 2 + 2), (18, 18, h - 4), wood, 0.8)
    move(set(bpy.data.objects) - start, place, turn)
    return ob


def move(parts, place, turn=0.0):
    pose = Matrix.Translation(place) @ Matrix.Rotation(turn, 4, "Z")
    for ob in parts:
        ob.matrix_world = pose @ ob.matrix_basis


def cloth(material, place, size, turn):
    """A tea towel folded in three, lying flat with soft pressed folds."""
    w, d = size
    x = np.linspace(-w / 2, w / 2, 150)
    for layer in range(3):
        y = np.linspace(-d / 2 + 5 * layer, d / 2 - 3 * layer, 110)
        X, Y = np.meshgrid(x - 2.0 * layer, y, indexing="ij")
        edge = np.minimum(d / 2 - 3 * layer - Y, Y + d / 2 - 5 * layer)
        Z = 1.3 + 2.5 * layer + 1.4 * np.sin(X * 0.021 + 1.3 * layer) * np.sin(Y * 0.031 + 0.4)
        Z += 1.9 * np.exp(-(((Y + 0.24 * X - 18) / 9) ** 2))
        Z += 1.1 * np.exp(-(((Y - 0.1 * X + 41) / 7) ** 2))
        Z = np.maximum(0.5 + 2.2 * layer, Z) - 1.6 * np.exp(-edge / 2.5)
        X = X + 1.6 * np.sin(Y * 0.045 + layer)
        points = np.stack([X, Y, np.maximum(Z, 0.35)], -1).reshape(-1, 3)
        ob = mesh(points, quads(150, 110, False), material)
        tag(ob, "track", np.stack([X, Y + 37 * layer, 0 * X], -1).reshape(-1, 3))
        fold = ob.modifiers.new("cloth thickness", "SOLIDIFY")
        fold.thickness, fold.offset = 1.1, -1
        move([ob], place, turn)


def bowl(material, place, radius, height):
    t = np.linspace(0, pi / 2, 26)
    outer = [(0.36 * radius, 0), (0.38 * radius, 4)] + [
        (radius * (0.38 + 0.62 * sin(a)), 4 + (height - 4) * (1 - cos(a))) for a in t
    ]
    inner = [(r - 4.5, max(z + 0.5, 7)) for r, z in outer[:1:-1]]
    return lathe(place, outer + [(radius - 2.2, height + 1.8)] + inner + [(0.01, 7)], material, 96)


def leaf(material, place, length, turn):
    """Pointed leaf with a raised midrib and slightly rolled edge."""
    u = np.linspace(0, 1, 26)[:, None]
    v = np.linspace(-1, 1, 11)[None]
    half = 0.27 * length * np.sin(pi * u**0.8) ** 0.8
    x = np.broadcast_to(length * (u - 0.5), (26, 11))
    z = 0.12 * length * np.sin(pi * u) + 0.35 * np.abs(v) * half - 0.3 * half * v**4
    ob = mesh(np.stack([x, half * v, z], -1).reshape(-1, 3), quads(26, 11, False), material)
    ob.location, ob.rotation_euler = place, turn


def window(sky):
    """Side window placed so that the sun reaches the apple through its upper pane."""
    paint = mat("window paint", "d9d6cc", 0.38)
    plaster = mat("plaster", "cfcbc1", 0.9)
    x, w, h = 1530, 900, 1160
    y, z = x * SUN[1] / SUN[0] + w / 4, 200 + x * SUN[2] / SUN[0] - 320
    view = mesh([(0, -w, -h), (0, w, -h), (0, w, h), (0, -w, h)], [(3, 2, 1, 0)], sky, False)
    view.location = (x + 330, y, z)
    view.visible_shadow = False
    for sg in (-1, 1):
        box((x, y + sg * w / 2, z), (70, 58, h + 58), paint, 2)
        box((x, y, z + sg * h / 2), (70, w, 58), paint, 2)
        box((x + 40, y + sg * (w / 2 + 800), 900), (60, 1600, 2700), plaster)
    box((x, y, z), (46, 34, h), paint, 2)
    box((x, y, z + 40), (46, w, 30), paint, 2)
    low, high = z - h / 2, z + h / 2
    box((x + 40, y, low / 2 - 60), (60, w, low + 120), plaster)
    box((x + 40, y, high / 2 + 1150), (60, w, 2300 - high), plaster)


def aim(ob, target):
    direction = Vector(target) - Vector(ob.location)
    ob.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


def lamps():
    """Sun through the window, a warm strip under the shelf and light from the room."""
    data = bpy.data.lights.new("sun", "SUN")
    data.energy, data.angle, data.color = 3.6, 0.03, col("fff0da")[:3]
    sun = vv.obj("sun", data)
    sun.location = np.array(SUN) * 3000
    aim(sun, (0, 0, 0))
    vv.light((-120, WALL + 90, 600), (-60, WALL + 260, 0), 1000, 1.2, "ffd6a6", 0.05)
    # The rest of the room: pale ceiling above, dim floor and furniture below.
    room = vv.sc.world
    back = room.node_tree.nodes["Background"]
    up = vv.node(room, "SeparateXYZ")
    vv.link(room, vv.node(room, "TexCoord").outputs["Generated"], up.inputs[0])
    ramp = vv.node(room, "ValToRGB")
    vv.link(room, up.outputs[2], ramp.inputs[0])
    vv.link(room, ramp.outputs[0], back.inputs[0])
    ramp.color_ramp.elements[0].color = (0.15, 0.14, 0.13, 1)
    ramp.color_ramp.elements[1].color = (0.88, 0.92, 0.96, 1)
    ramp.color_ramp.elements[1].position = 0.55
    back.inputs[1].default_value = 0.72


def build(skin, flesh, basis):
    board = surfaces.timber("oiled maple", "dabd97", "b48f64", worn=1.0)
    worktop(board)
    grout = mat("grout", "cbc8bc", 0.92)
    tiled_wall(surfaces.glaze("green glaze", "7f9684", "a9b8a3"), grout)
    window(surfaces.glow("daylight", "76826e", "e3edf8", 11.0))
    pine = surfaces.timber("crate pine", "d0b186", "a27d54")

    x, y = -330, -452
    turn = 0.06
    crate(pine, (x, y, -3.9), (330, 214, 118), turn)
    rng = np.random.default_rng(21)
    spots = [(i * 79 - 118.5, j * 80 - 40, 8 + 36.5) for i in range(4) for j in range(2)]
    spots += [(i * 80 - 80, 1.0, 8 + 36.5 + 51) for i in range(3)]
    for k, (a, b, c) in enumerate(spots):
        at = (x + a * cos(turn) - b * sin(turn), y + a * sin(turn) + b * cos(turn), c)
        fruit(skin, basis, at, 39.2 + rng.uniform(-0.6, 0.4), 1.0 + k, rng.uniform(-0.8, 0.8, 3))

    stoneware = surfaces.ceramic("stoneware", "d8d2c4")
    bowl(stoneware, (-60, -474, 0.3), 92, 74)
    lemon = surfaces.Shade("lemon", "e3b21c", 0.38, Coat_Weight=0.2)
    lemon.set(Subsurface_Weight=0.12, Subsurface_Scale=1.0)
    lemon.bump((lemon.cells(lemon.where(), 2.1), 0.22))
    shape = [
        (max(0.05, 27 * cos(u) ** 0.92), 34 * sin(u) + 6 * np.copysign(sin(u) ** 14, u))
        for u in np.linspace(-pi / 2, pi / 2, 40)
    ]
    # Solved so that three lemons touch the bowl and the fourth rests on them.
    piled = [(-42, 14, 37, 1.29), (36, 16, 34.5, 1.85), (-3.5, -32, 34.5, 1.39)]
    piled.append((7.5, 10, 80.5, 4.02))
    for k, (a, b, c, turn) in enumerate(piled):
        lathe((-60 + a, -474 + b, c), shape, lemon.m, 64, (cos(turn), sin(turn), 0.12 * (-1) ** k))

    towel = surfaces.linen("linen", "ded9cc", "3f5a78")
    cloth(towel, (-262, 92, 0), (250, 178), 0.3)
    plate = bowl(stoneware, (-268, -118, 0.3), 100, 17)
    plate.name = "plate"
    pip = mat("pip", "3a1e10", 0.3)
    for k, (reach, side, turn) in enumerate([(53, 4, -2.05), (10, -7, -2.32), (-33, 5, -2.1)]):
        at = (-268 + 0.6 * reach - 0.8 * side, -118 + 0.8 * reach + 0.6 * side, 7.4)
        wedge(skin, flesh, pip, basis, at, turn, 20.0 + k)

    green = surfaces.Shade("leaf", "3d5a24", 0.42, Coat_Weight=0.2)
    green.set(Subsurface_Weight=0.1, Subsurface_Scale=1.0)
    leaf(green.m, (-196, -398, 0.3), 74, (0, 0, 0.5))
    leaf(green.m, (-236, -300, 0.3), 62, (0, 0, 2.4))

    metal = surfaces.steel("rail steel")
    cyl((-1100, WALL + 44, 330), (1100, WALL + 44, 330), 6, metal, 32, 1)
    for a in (-900, -300, 300, 900):
        cyl((a, WALL + 8, 330), (a, WALL + 44, 330), 5, metal, 24, 1)
        cyl((a, WALL + 8, 330), (a, WALL + 13, 330), 17, metal, 40, 1)
    box((0, WALL + 82, 668), (2200, 148, 26), pine, 1.5)
    for a in (-800, 0, 800):
        tube([(a, WALL + 9, 560), (a, WALL + 9, 652), (a, WALL + 140, 652)], 5, metal)
    lamps()
