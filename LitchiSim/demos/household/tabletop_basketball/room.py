"""The games room around the table, its lamps and both robots. Nothing here takes part in the physics."""

import os
import shutil
from pathlib import Path

import mujoco as mj
import numpy as np
import trimesh
from PIL import Image, ImageDraw, ImageFont
from pxr import UsdLux
from scipy.ndimage import gaussian_filter
from scipy.spatial.transform import Rotation

from demos.industrial.insole_trimming.replay import surface
from litchisim.render.finish import normal_map
from litchisim.render.ovrtx.solids import (
    creased,
    grid_faces,
    lathe,
    rounded_box,
    tube,
)

from .court import disk, slab
from .finishes import baked, fractal, mix, ramp, scratches

DATA = Path(__file__).resolve().parents[3] / "data/runtime"
COVERS = DATA / "robots/dual_fr3_linker_l20/meshes/fr3v2/visual"
# Maker's marks are painted over: link -> (finish of the lettering, finish below it).
LETTERING = {
    0: ("shell", "joint"),
    5: ("joint", "shell"),
    6: ("shell", "joint"),
    7: ("shell", "joint"),
}
FLOOR, BACK, LEFT, RAIL = -0.80, 1.74, -3.4, 0.10
CARTON = np.array([-0.50, 0.405, 0.0]), np.array([0.40, 0.27, 0.062]), 0.14
PAD = np.array([-0.265, -0.285, 0.0]), 0.42
DICE = [(-0.150, -0.262, 0.5), (-0.128, -0.284, 1.2)]


def yaw(angle):
    return Rotation.from_euler("z", angle).as_matrix()


def covers(link):
    """Yield (finish, solid) of one arm cover, sorted by the colours of the CAD model."""
    groups = {"joint": [], "trim": [], "shell": []}
    lettering, ground = LETTERING.get(link, (None, None))
    design = trimesh.load(COVERS / f"link{link}.dae", force="scene", process=False)
    for part in design.dump():
        rgb = np.asarray(part.visual.material.main_color[:3], float) / 255
        if np.ptp(rgb) > 0.3:
            continue  # coloured service marks
        tone = rgb.mean()
        finish = "joint" if tone < 0.2 else "trim" if tone < 0.8 else "shell"
        pieces = [part]
        if finish == lettering:
            part.merge_vertices(merge_norm=True, merge_tex=True)
            pieces = part.split(only_watertight=False)
        for piece in pieces:
            letter = finish == lettering and piece.extents.max() < 0.05
            groups[ground if letter else finish].append(piece.triangles)
    for finish, triangles in groups.items():
        if triangles:
            v = np.concatenate(triangles).reshape(-1, 3)
            yield finish, creased(v, np.arange(len(v)).reshape(-1, 3), 38)


def robots(sc):
    m = sc.m
    for j in range(8):
        for finish, part in covers(j):
            for side in ("left", "right"):
                sc.add(finish, part, parent=sc.body(f"{side}_fr3v2_link{j}"))
    dark = "flange", "_VL", "MP_visual", "mount", "link0", "link7", "_abd"
    for i in range(m.ngeom):
        name = m.body(m.geom_bodyid[i]).name
        if not name.startswith(("left_", "right_")) or m.geom_rgba[i, 3] < 0.1:
            continue
        if m.geom_contype[i] or m.geom_conaffinity[i]:
            continue
        if m.geom_type[i] != mj.mjtGeom.mjGEOM_MESH:
            raise ValueError(f"unexpected visual shape on {name}")
        label = m.mesh(m.geom_dataid[i]).name
        if "elastomer" in label or "sensor" in name:
            finish = "rubber"
        else:
            finish = "joint" if any(t in label + name for t in dark) else "shell"
        v, f = surface(m, i)
        sc.add(finish, creased(v, f, 38), parent=sc.body(name))


@baked("covers")
def cover_maps():
    """Spines of 24 invented games, one atlas cell each, lettered from the bottom to the top."""
    rng = np.random.default_rng(88)
    inks = np.array([
        [0.42, 0.045, 0.030], [0.52, 0.24, 0.035], [0.030, 0.13, 0.20], [0.035, 0.17, 0.11],
        [0.55, 0.50, 0.40], [0.020, 0.028, 0.055], [0.20, 0.055, 0.12], [0.50, 0.12, 0.025],
    ])  # fmt: skip
    titles = """KITES|PAPER BOATS|NORTH WIND|HEDGEROW|TIN SOUP|LANTERNS|NIGHT TRAM|ORCHARD
    |MARBLE RUN|LOW TIDE|BEEKEEPERS|SIX BRIDGES|WOOL & YARN|FERRY|OWL POST|HARVEST
    |SNOW DAY|ATTIC|TEN KNOTS|MILL POND|SPARROWS|LONG ROAD|SALT|DOMINOES""".split("|")
    h, w = 160, 768
    y, x = np.mgrid[:h, :w] / h
    page = np.empty((4 * w, 6 * h, 3), np.float32)
    for k, title in enumerate(titles):
        ground, accent, light = inks[rng.choice(8, 3, replace=False)]
        light = light if abs(light - ground).max() > 0.3 else inks[4 if ground[1] < 0.4 else 5]
        cell = np.ones((h, w, 1)) * ground
        lean, start = rng.uniform(-0.5, 0.5), rng.uniform(3.7, 4.0)
        cell[x + lean * y > start] = accent
        cell[abs(x + lean * y - start + 0.16) < 0.04] = light
        cell[np.hypot(x - 0.5, y - 0.5) < 0.27] = accent
        cell[abs(np.hypot(x - 0.5, y - 0.5) - 0.27) < 0.03] = light
        sign = Image.new("L", (w, h))
        title = title.strip()
        font = ImageFont.load_default(min(74, 640 // len(title)))
        ImageDraw.Draw(sign).text((1.0 * h, h / 2), title, 255, font, "lm")
        cell = mix(cell, light, np.asarray(sign, np.float32)[..., None] / 255)
        i, j = divmod(k, 6)
        page[w * i : w * (i + 1), h * j : h * (j + 1)] = np.rot90(cell)
    return dict(color=page)


@baked("carton")
def carton_maps():
    """The lid of the toy's own box: a drawn ball, a hoop and corners rubbed down to the board."""
    rng = np.random.default_rng(17)
    h, w = 1382, 2048
    y, x = np.mgrid[:h, :w] * (0.4 / w)
    x, y = x - 0.2, 0.135 - y
    color = np.ones((h, w, 1)) * np.array([0.012, 0.045, 0.062])
    soft = 0.4 / w

    def lay(tint, d):
        nonlocal color
        color = mix(color, np.array(tint), np.clip(0.5 - d / soft, 0, 1)[..., None])

    for k, tint in enumerate([(0.020, 0.20, 0.17), (0.72, 0.66, 0.50), (0.62, 0.10, 0.02)]):
        lay(tint, abs(y + 0.095 + 0.012 * k) - 0.004)
    bx, by, r = -0.112, 0.022, 0.062
    d = np.hypot(x - bx, y - by)
    lay((0.60, 0.15, 0.025), d - r)
    for seam in (x - bx - 0.3 * (y - by), y - by + 0.3 * (x - bx),
                 np.hypot(x - bx - 0.088, y - by + 0.02) - 0.062,
                 np.hypot(x - bx + 0.088, y - by - 0.02) - 0.062):
        lay((0.012, 0.045, 0.062), np.maximum(abs(seam) - 0.0014, d - r))
    edge = np.minimum(0.2 - abs(x), 0.135 - abs(y))
    rub = fractal((h, w), (16, 24), rng, 0.5)
    worn = ramp(0.0045, 0.0005, edge + 0.004 * rub) * ramp(0.35, 0.6, rub)
    lines = gaussian_filter(scratches((h, w), 90, 120, rng), 0.7) * 1.5
    color = mix(color, np.array([0.50, 0.42, 0.31]), np.clip(worn + 0.35 * lines, 0, 1)[..., None])
    rough = 0.34 + 0.16 * rub + 0.2 * lines + 0.3 * worn
    return dict(color=color, rough=rough)


@baked("sheet")
def pad_maps():
    """A ruled score sheet with pencil tallies."""
    rng = np.random.default_rng(5)
    h, w = 1448, 1024
    page = np.ones((h, w), np.float32)
    page[180::84] = page[181::84] = 0.62
    for c in (340, 560, 780):
        page[180:, c : c + 2] = 0.62
    page[96:104, 90:420] = 0.35
    stroke = np.zeros((h, w), np.float32)
    for row in range(9):
        for col, c in enumerate((360, 580, 800)):
            for k in range(rng.integers(0, 6) if row < 6 else 0):
                s = np.linspace(0, 1, 60)
                a = np.array([222 + 84 * row, c + 18 + 24 * k]) + rng.normal(0, 3, 2)
                line = a + s[:, None] * ([46, 4] if k < 4 else [18, -96]) + [0, 0]
                i, j = line.round().astype(int).T
                stroke[i, j] = 1
    stroke = np.clip(gaussian_filter(stroke, 1.4) * 5, 0, 1)
    tone = page * (1 - 0.72 * stroke)
    return dict(color=tone[..., None] * np.array([0.78, 0.76, 0.69]))


@baked("birch")
def birch_maps():
    """Clear-coated birch ply for the shelf and chairs. One tile is 0.6 x 0.3 m."""
    rng = np.random.default_rng(71)
    figure = fractal((1024, 2048), (22, 2), rng, 0.55)
    fleck = fractal((1024, 2048), (300, 24), rng, 0.4)
    tone = 0.86 + 0.20 * figure - 0.10 * fleck
    return dict(color=tone[..., None] * np.array([0.50, 0.34, 0.185]),
        rough=0.36 + 0.12 * fleck,
        normal=normal_map(1.2e-5 * fleck, 0.3 / 1024),
    )


def walls(sc):
    top = 1.9
    for name, size, centre in [
        ("wall", [6.4, 0.04, top - RAIL], [LEFT + 3.2, BACK + 0.02, (top + RAIL) / 2]),
        ("wall", [0.04, 4.2, top - RAIL], [LEFT - 0.02, BACK - 2.1, (top + RAIL) / 2]),
        ("floor", [6.4, 5.6, 0.04], [LEFT + 3.2, BACK - 2.8, FLOOR - 0.02]),
    ]:
        sc.add(name, rounded_box(size, centre, 0.001))
    # Tongue-and-groove boards below the chair rail.
    pitch, tall = 0.095, RAIL - FLOOR
    middle = (RAIL + FLOOR) / 2
    back = [LEFT + pitch * (k + 0.5) for k in range(66)]
    side = [BACK - pitch * (k + 0.5) for k in range(44)]
    sc.add("panel", *(rounded_box([pitch - 0.0015, 0.016, tall], [x, BACK - 0.008, middle], 0.004) for x in back),
           *(rounded_box([0.016, pitch - 0.0015, tall], [LEFT + 0.008, y, middle], 0.004) for y in side))
    for z, h, d in ((RAIL + 0.012, 0.050, 0.034), (FLOOR + 0.05, 0.10, 0.028)):
        sc.add("panel", rounded_box([6.4, d, h], [LEFT + 3.2, BACK - d / 2, z], 0.007),
               rounded_box([d, 4.2, h], [LEFT + d / 2, BACK - 2.1, z], 0.007))


def shelf(sc):
    """Birch cubes full of games against the back wall."""
    rng = np.random.default_rng(12)
    ply, depth, front = 0.018, 0.34, 1.34
    x0, wide, tall, columns, base = -0.95, 0.375, 0.345, 6, FLOOR + 0.07
    y = front + depth / 2
    turned = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]])
    boards = [
        rounded_box([2 * tall + ply, depth, ply], radius=0.001).moved([x0 + wide * i, y, base + tall], turned)
        for i in range(columns + 1)
    ]
    long = wide * columns + ply
    middle = x0 + wide * columns / 2
    boards += [rounded_box([long, depth, ply], [middle, y - 0.001, base + tall * k], 0.001) for k in range(3)]
    sc.add("birch", *boards)
    sc.add("birch", rounded_box([long, 0.006, 2 * tall], [middle, front + depth - 0.003, base + tall], 0.001))
    sc.add("black", rounded_box([long - 0.06, depth - 0.06, 0.07], [middle, y, FLOOR + 0.035], 0.002))

    boxes = []

    def game(size, centre):
        part = rounded_box(size, centre, 0.0015)
        i, j = divmod(int(rng.integers(24)), 6)
        flat = (part.v[:, [0, 2]] - np.array(centre)[[0, 2]]) / np.array(size)[[0, 2]] + 0.5
        if size[0] > size[2]:
            flat = np.c_[1 - flat[:, 1], flat[:, 0]]
        boxes.append(part._replace(uv=(np.clip(flat, 0.01, 0.99) + [j, 3 - i]) / [6, 4]))

    def pile(cx, z, count, width=0.29):
        for _ in range(count):
            h = rng.uniform(0.038, 0.068)
            w, d = width * rng.uniform(0.85, 1), rng.uniform(0.24, 0.29)
            game([w, d, h], [cx + rng.uniform(-0.01, 0.01), front + 0.018 + d / 2, z + h / 2])
            z += h

    for row in range(2):
        for i in range(columns):
            cx, z = x0 + wide * (i + 0.5), base + tall * row + ply / 2
            if (i + row) % 2:
                pile(cx, z, 5)
                continue
            x = cx - wide / 2 + 0.014
            while x < cx + wide / 2 - 0.085:
                w, h, d = rng.uniform(0.036, 0.068), rng.uniform(0.23, 0.30), rng.uniform(0.24, 0.29)
                game([w, d, h], [x + w / 2, front + 0.016 + d / 2, z + h / 2])
                x += w + 0.0006
    lid = base + 2 * tall + ply / 2
    pile(x0 + 0.24, lid, 3)
    pile(x0 + 1.50, lid, 4)
    sc.add("covers", *boxes)
    # A glazed pot of brushes and a globe lamp keep the piles company.
    pot = [(0, 0), (0.040, 0), (0.052, 0.012), (0.054, 0.095), (0.050, 0.098), (0.049, 0.03), (0, 0.028)]
    sc.add("milk", lathe(pot, 64).moved([x0 + 0.62, front + 0.16, lid]))
    sticks = []
    for a in np.arange(7) * 0.9:
        lean, tip = np.array([np.cos(a), np.sin(a)]), 0.2 + 0.03 * np.sin(3 * a)
        sticks.append(tube([[*0.01 * lean, 0.03], [*0.05 * lean, tip]], 0.0035, 10))
    sc.add("birch", *(p.moved([x0 + 0.62, front + 0.16, lid]) for p in sticks))


def chair(sc, x, y, angle):
    """A bent ply shell on a steel frame, facing the table."""
    turn, seat = yaw(angle), -0.35
    u, s = np.linspace(-1, 1, 25), np.linspace(0, 1, 13)
    # The rounded back curves round the sitter.
    span = 0.19 * np.sqrt(np.clip(1 - (abs(2 * s - 1) ** 5), 0.05, 1))
    across = span[:, None] * u
    bow = 0.17 + 0.045 * (1 - (across / 0.19) ** 2) + 0.05 * s[:, None]
    face = np.dstack([across, bow, np.broadcast_to(0.24 + 0.20 * s[:, None], across.shape)])
    v = np.concatenate([face, face + [0, 0.010, 0]]).reshape(-1, 3)
    f = grid_faces(13, 25)
    rim = np.r_[np.arange(25), np.arange(1, 13) * 25 + 24, np.arange(23, -1, -1) + 300, np.arange(11, 0, -1) * 25]
    after = np.roll(rim, -1)
    f = np.concatenate([f, f[:, ::-1] + 325, np.c_[rim, after, after + 325], np.c_[rim, after + 325, rim + 325]])
    sc.add("birch", creased(v, f, 40).moved([x, y, seat], turn))
    sc.add("birch", slab([0, 0, 0], [0.38, 0.38, 0.012], 0.07, 0.003).moved([x, y, seat], turn))
    legs = []
    ground = FLOOR - seat
    for k in (-1, 1):
        hoop = [[0.17, -0.19, ground], [0.165, -0.16, -0.017], [0.165, 0.14, -0.017], [0.17, 0.21, ground]]
        post = [[0.12, 0.05, -0.017], [0.12, 0.19, 0.0], [0.12, 0.225, 0.10], [0.12, 0.275, 0.40]]
        legs += [tube(np.array(line) * [k, 1, 1], r, 14) for line, r in ((hoop, 0.010), (post, 0.008))]
    sc.add("black", *(p.moved([x, y, seat], turn) for p in legs))


def table(sc):
    """The glued pine top keeps the collision box; its frame and what lies on it are set dressing."""
    g = sc.m.geom("table")
    w, d, h = 2 * g.size
    top = rounded_box([w, d, h], g.pos, 0.003, 4)
    # Edge bands run lengthwise and share the panel's texture frame.
    uv = np.where(abs(top.n[:, 2:]) > 0.7, top.v[:, :2], np.c_[top.v[:, :2].sum(1), top.v[:, 2]])
    sc.add("wood", top._replace(uv=uv + [w / 2, d / 2]))
    under = -h
    legs = [rounded_box([0.05, 0.05, under - FLOOR], [x, y, (under + FLOOR) / 2], 0.003)
            for x in (-0.80, 0.80) for y in (-0.58, 0.58)]
    legs += [rounded_box([1.55, 0.03, 0.06], [0, y, under - 0.03], 0.003) for y in (-0.58, 0.58)]
    legs += [rounded_box([0.03, 1.11, 0.06], [x, 0, under - 0.03], 0.003) for x in (-0.80, 0.80)]
    sc.add("black", *legs)

    place, size, angle = CARTON
    turn = yaw(angle)
    lid = rounded_box(size - [0, 0, 0.012], [0, 0, 0.031 + 0.006], 0.0012)
    # The printed sheet folds over the sides, which repeat the rim of the drawing.
    drop = lid.v[:, 2].max() - lid.v[:, 2:]
    flat = lid.v[:, :2] - np.where(abs(lid.n[:, :2]) > 0.7, np.sign(lid.n[:, :2]) * drop, 0)
    sc.add("carton", lid._replace(uv=flat / size[:2] + 0.5).moved(place, turn))
    sc.add("paper", rounded_box([size[0] - 0.004, size[1] - 0.004, 0.03], [0, 0, 0.015], 0.001).moved(place, turn))

    place, angle = PAD
    turn = yaw(angle)
    sheet = rounded_box([0.105, 0.1485, 0.0055], [0, 0, 0.00275], 0.0004)
    sc.add("sheet", sheet._replace(uv=sheet.v[:, :2] / [0.105, 0.1485] + 0.5).moved(place, turn))
    sc.add("tangerine", rounded_box([0.106, 0.010, 0.0062], [0, 0.0700, 0.0031], 0.0006).moved(place, turn))
    # A hexagonal pencil lies across the sheet.
    pencil = lathe([(0, 0), (0.0006, 0.0005), (0.0009, 0.003)], 24), lathe([(0.0009, 0.003), (0.0036, 0.021)], 24)
    body = lathe([(0.0037, 0.021), (0.0037, 0.150), (0.0033, 0.151), (0, 0.151)], 6, 20)
    down = Rotation.from_euler("yz", [np.pi / 2, 0.55]).as_matrix()
    at = np.array([-0.052, -0.052, 0.0055 + 0.0034])
    for finish, part in zip(("black", "birch", "teal"), (*pencil, body)):
        sc.add(finish, part.moved(at, down).moved(place, turn))
    pips = {1: [(0, 0)], 2: [(-1, -1), (1, 1)], 3: [(-1, -1), (0, 0), (1, 1)],
            5: [(-1, -1), (-1, 1), (0, 0), (1, -1), (1, 1)]}  # fmt: skip
    for (x, y, angle), faces in zip(DICE, ((5, 1, 3), (3, 2, 1))):
        turn = yaw(angle)
        sc.add("white", rounded_box([0.016] * 3, [0, 0, 0.008], 0.0022, 4).moved([x, y, 0], turn))
        frames = np.eye(3), np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]]), np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]])
        for count, side in zip(faces, frames):
            spots = [disk([0.0042 * a, 0.0042 * b, 0.00795], 0.0014, 0.0002) for a, b in pips[count]]
            sc.add("black", *(p.moved([0, 0, 0], side).moved([x, y, 0.008], turn) for p in spots))


def lamps(sc):
    """A small window on the right is the key; a wide pale one behind the camera opens the shadows."""
    eye, aim = np.array([2.0, 0.10, 1.15]), np.array([-0.05, 0.03, 0.12])
    sc.light("Window", (0.50, 0.66), eye, aim, 105000, (1.0, 0.955, 0.89))
    # Glazing bars just inside the panes cut the reflection and the shadows.
    z = (eye - aim) / np.linalg.norm(eye - aim)
    x = np.cross([0, 0, 1], z)
    x /= np.linalg.norm(x)
    frame = np.c_[x, np.cross(z, x), z]
    bars = [rounded_box([0.03, 0.72, 0.02], [k * 0.265, 0, 0]) for k in (-1, 0, 1)]
    bars += [rounded_box([0.56, 0.03, 0.02], [0, k * 0.345, 0]) for k in (-1, 0, 1)]
    sc.add("white", *(b.moved(eye - 0.05 * z, frame) for b in bars))
    sc.light("Garden", (1.6, 1.2), (-0.9, -1.9, 1.2), aim, 2500, (0.94, 0.98, 1.0))
    sc.light("Pendant", 0.11, (-0.85, 0.95, 1.35), (-0.1, 0, 0.15), 75000, (1.0, 0.80, 0.58))
    sc.light("Room", (2.4, 0.6), (-0.6, 0.5, 1.80), (-1.2, 1.7, -0.3), 3000, (1.0, 0.86, 0.70))
    sky = UsdLux.DomeLight.Define(sc.lamps, "/World/Lights/Bounce")
    sky.CreateIntensityAttr(115.0)
    sky.CreateColorAttr((0.90, 0.96, 1.12))
    picture = shutil.copy(DATA / "measure_board/shop.hdr", sc.maps)
    sky.CreateTextureFileAttr(Path(os.path.relpath(picture, sc.folder)).as_posix())
    sky.CreateTextureFormatAttr("latlong")


def furnish(sc):
    maps = sc.maps
    sc.look("panel", (0.40, 0.385, 0.33), 0.42, 0.45)
    sc.look("covers", **cover_maps(maps), rough=0.38, specular=0.5)
    sc.look("carton", **carton_maps(maps), specular=0.5)
    sc.look("sheet", **pad_maps(maps), rough=0.8, specular=0.3)
    sc.look("birch", **birch_maps(maps), specular=0.5, tile=(0.6, 0.3))
    walls(sc)
    shelf(sc)
    chair(sc, -0.42, 1.02, 0.12)
    chair(sc, 0.36, 1.00, -0.16)
    table(sc)
    lamps(sc)
