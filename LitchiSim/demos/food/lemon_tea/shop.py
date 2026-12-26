"""The lemon-tea shop around the two arms: render-only, static, under ``/World/Shop``.

The steel service counter keeps the simulated table height. Everything else stays outside the volume the arms sweep.
The operator looks down -X: the tiled wall is behind the urn and daylight arrives from the shop front at +Y.
"""

import numpy as np
from pxr import Sdf, UsdLux
from scipy.spatial.transform import Rotation

from litchisim.core.demo_registry import repository_root
from litchisim.render.ovrtx.film import area_light
from litchisim.render.ovrtx.solids import grid_faces, lathe, merge, rounded_box, tube

from .bar import CHROME, CREAM, RUBBER, glass
from .motion import TABLE

OAK = repository_root() / "data/runtime/sets/home_rooms/textures/oak_veneer_01"     # Poly Haven, CC0
LEAVES = repository_root() / "data/runtime/plants/potted_plant_02"

WALL, FRONT = -0.86, 0.50
LEFT, RIGHT = -1.45, 1.95
FLOOR = TABLE - 0.90
CEILING = FLOOR + 2.75
SHELF = TABLE + 0.50

INOX = (0.60, 0.605, 0.60)
WHITE = (0.82, 0.81, 0.77)
GREEN = (0.018, 0.105, 0.052)
KRAFT = (0.44, 0.29, 0.16)
CARD = (0.80, 0.78, 0.70)
BLACK = (0.03, 0.032, 0.034)
MENU = ((313.0, 229.0, 74.0), (754.0, 621.0, 379.0))     # nits of two lit boards, seen only as reflections


def slab(w, centre, size, material, span, offset=(0, 0), radius=0.0005):
    part = rounded_box(size, centre, radius, 3)
    w.planar(part.v, part.f, material, span, offset=offset)


def rolled(rng):
    return Rotation.random(random_state=int(rng.integers(1 << 30))).as_matrix()


# -- the room --------------------------------------------------------------------------------


def room(w, green):
    white = w.photo("white")
    plaster = w.photo("plaster", specular_reflection_weight=0.3, specular_reflection_roughness=0.75)
    back, tall, half = 3.4, CEILING - FLOOR, (FLOOR + CEILING) / 2
    mid, depth, span = (back + WALL) / 2, back - WALL, 7.0
    slab(w, [mid, 0.9, FLOOR - 0.05], [depth, span, 0.1], white, 1.6)
    w.box([mid, 0.9, CEILING + 0.05], [depth, span, 0.1], (0.035, 0.037, 0.036), "matte")
    # The tiled wall behind the urn: glazed green to the ceiling rail, 60 x 200 mm, stacked.
    slab(w, [WALL - 0.05, 0.9, half], [0.1, span, tall], green, 1.0, offset=(0, 0.044))
    slab(w, [mid, -2.65, half], [depth, 0.1, tall], plaster, 1.5)
    slab(w, [back + 0.05, 0.9, half], [0.1, span, tall], plaster, 1.5)
    # The shop front: a white reveal, dark aluminium mullions and the street beyond.
    y = 4.4
    for x0, x1, z0, z1 in ((WALL, 0.72, FLOOR, CEILING), (3.28, back, FLOOR, CEILING), (WALL, back, CEILING - 0.45, CEILING),
                           (WALL, back, FLOOR, FLOOR + 0.32)):
        slab(w, [(x0 + x1) / 2, y, (z0 + z1) / 2], [x1 - x0, 0.14, z1 - z0], plaster, 1.5)
    for x in (0.74, 1.59, 2.43, 3.26):
        w.block([x, y - 0.02, half], [0.05, 0.09, tall - 0.4], 0.004, BLACK)
    w.block([2.0, y - 0.02, FLOOR + 1.62], [2.5, 0.08, 0.05], 0.004, BLACK)
    street = w.omni("street", diffuse_reflection_weight=0.0, specular_reflection_weight=0.3, specular_reflection_roughness=0.2,
                    emission_weight=1.0, emission_intensity=1300.0, emission_color_image=w.maps / "street.png")
    uv = np.array([[0, 0], [1, 0], [0, 1], [1, 1]])
    view = np.c_[5.8 * uv[:, 0] - 0.7, np.full(4, y + 1.2), 3.0 * uv[:, 1] + FLOOR - 0.15]
    w.skin(view, grid_faces(2, 2), street, uv)
    # A low cabinet and two lit drinks boards on the customer side; the polished steel sees these.
    w.block([3.1, 0.6, FLOOR + 0.5], [0.5, 2.4, 1.0], 0.006, (0.36, 0.23, 0.12))
    w.box([3.36, 0.0, FLOOR + 1.72], [0.002, 1.0, 0.56], MENU[0], "glow")
    w.box([3.36, 1.15, FLOOR + 1.72], [0.002, 1.0, 0.56], MENU[1], "glow")
    # The tiled return that closes the bar past the take-away end.
    slab(w, [(WALL + 0.34) / 2, 2.05, half], [0.34 - WALL, 0.1, tall], green, 1.0, offset=(0.3, 0.044))
    w.block([0.345, 2.05, half], [0.012, 0.112, tall], 0.003, CHROME, "metal")


def counter(w):
    """Folded stainless worktop with a rolled nose, an upstand and a fridge cabinet below."""
    steel = w.photo("counter", metalness=1.0, specular_reflection_anisotropy=0.35, diffuse_reflection_weight=0.85)
    x, depth = (WALL + FRONT) / 2, FRONT - WALL
    y, length = (LEFT + RIGHT) / 2, RIGHT - LEFT
    z, t = TABLE, 0.036
    slab(w, [x, y, z - t / 2], [depth, length, t], steel, 0.9, (0.13, 0.31), 0.007)
    slab(w, [WALL + 0.011, y, z + 0.045], [0.018, length, 0.12], steel, 0.9, (0.4, 0.2), 0.004)
    # A TIG seam between two sheets, dressed flat and never quite invisible.
    w.box([x, 0.665, z + 0.00003], [depth - 0.02, 0.0011, 0.00012], (0.36, 0.36, 0.36))
    w.box([x - 0.02, y, (z - t + FLOOR + 0.1) / 2], [depth - 0.09, length - 0.04, z - t - FLOOR - 0.1], INOX)
    for k in range(6):
        y = LEFT + length * (k + 0.5) / 6
        w.block([FRONT - 0.052, y, z - 0.44], [0.022, length / 6 - 0.008, 0.70], 0.004, INOX, "metal")
        w.block([FRONT - 0.030, y, z - 0.14], [0.022, length / 6 - 0.12, 0.018], 0.005, CHROME, "metal")


def shelves(w, oak):
    y, length = (LEFT + RIGHT) / 2 - 0.1, RIGHT - LEFT - 0.5
    for k, z in enumerate((SHELF, SHELF + 0.36)):
        slab(w, [WALL + 0.105, y, z], [0.21, length, 0.028], oak, 0.62, (0.21 * k, 0.4 * k), 0.0025)
        for s in np.linspace(y - length / 2 + 0.25, y + length / 2 - 0.25, 4):
            w.block([WALL + 0.085, s, z - 0.025], [0.17, 0.014, 0.018], 0.002, BLACK, "metal")
            w.block([WALL + 0.006, s, z - 0.075], [0.010, 0.014, 0.12], 0.002, BLACK, "metal")
        # The LED profile tucked behind the shelf lip.
        w.block([WALL + 0.17, y, z - 0.020], [0.020, length - 0.08, 0.010], 0.002, (0.5, 0.5, 0.5), "metal")
        w.box([WALL + 0.17, y, z - 0.0258], [0.013, length - 0.10, 0.0012], (6800.0, 5000.0, 3200.0), "glow")


# -- things people leave on a counter ----------------------------------------------------------


def cup_stack(w, plastic, x, y, z, count, rng):
    """Nested clear cups, mouth down: the rims make the ribbed look of a real sleeve."""
    r0, r1, h, t = 0.029, 0.046, 0.1472, 0.0007
    rim = [(r1, h - 0.0022), (r1 + 0.0028, h - 0.0022), (r1 + 0.0028, h), (r1 - t, h)]
    shell = lathe([(0, 0), (r0, 0), *rim, (r0 - t, t), (0, t)], 48)
    for k in range(count):
        place = [x + rng.normal(0, 0.0006), y + rng.normal(0, 0.0006), z + h + 0.0115 * k]
        w.skin(shell.v * [1, -1, -1] + place, shell.f, plastic, degrees=40.0)


def pump_bottle(w, x, y, z, liquid, yaw):
    black = (0.045, 0.045, 0.045)
    bottle = [(0, 0), (0.033, 0), (0.036, 0.003), (0.036, 0.165), (0.031, 0.182), (0.014, 0.196), (0.014, 0.206), (0, 0.206)]
    w.lathe([x, y, z], bottle, liquid)
    w.lathe([x, y, z], [(0.0363, 0.055), (0.0366, 0.055), (0.0366, 0.135), (0.0363, 0.135)], CARD, "matte")
    pump = [(0, 0), (0.016, 0), (0.016, 0.018), (0.007, 0.020), (0.005, 0.022), (0.005, 0.050), (0, 0.050)]
    w.lathe([x, y, z + 0.204], pump, black)
    along = np.array([np.cos(yaw), np.sin(yaw), 0])
    path = [x, y, z + 0.256] + np.outer([-0.012, 0, 0.034, 0.044], along)
    path[-1, 2] -= 0.012
    nozzle = tube(path, 0.0052, 16)
    w.mesh(nozzle.v, nozzle.f, black, smooth=True)


def jar(w, crystal, x, y, z, fill, rng):
    """Dry goods in a clip-top jar."""
    r, h = 0.052, 0.155
    pot = lathe([(0, 0), (r, 0), (r, h), (r - 0.003, h), (r - 0.003, 0.004), (0, 0.004)], 64)
    w.skin(pot.v + [x, y, z], pot.f, crystal, degrees=30.0)
    level = h * rng.uniform(0.55, 0.85)
    w.lathe([x, y, z], [(0, 0.005), (r - 0.0036, 0.005), (r - 0.0036, level), (0, level + 0.006)], fill, "matte")
    w.lathe([x, y, z + h], [(0, 0), (r + 0.002, 0), (r + 0.002, 0.014), (r - 0.003, 0.018), (0, 0.018)], KRAFT)


def canister(w, x, y, z, r, h, color):
    tin = [(0, 0), (r, 0), (r, h * 0.82), (r + 0.0008, h * 0.82), (r + 0.0008, h - 0.004), (r - 0.003, h), (0, h)]
    w.lathe([x, y, z], tin, color)
    label = [(r + 0.0004, h * 0.24), (r + 0.0007, h * 0.24), (r + 0.0007, h * 0.56), (r + 0.0004, h * 0.56)]
    w.lathe([x, y, z], label, (0.80, 0.74, 0.58), "matte")


def lemon(w, zest, centre, rotation, scale):
    """Uncut stock fruit, with the pointed blossom end the simulated ellipsoid leaves out."""
    polar, a = np.linspace(0.001, np.pi - 0.001, 41)[:, None], np.linspace(0, 2 * np.pi, 49)
    x, q = np.cos(polar), np.sin(polar)
    axial = 0.034 * x - 0.0065 * np.exp(-(((1 + x) / 0.075) ** 1.2)) + 0.002 * np.exp(-(((1 - x) / 0.04) ** 1.2))
    radius = 0.0225 * q * (1 - 0.20 * np.exp(-(((1 + x) / 0.16) ** 2))) * (1 + 0.012 * np.sin(5 * a) * q)
    v = np.dstack(np.broadcast_arrays(axial, radius * np.cos(a), radius * np.sin(a))).reshape(-1, 3)
    uv = np.dstack(np.broadcast_arrays(a / (2 * np.pi) + 0.5, 0.5 + 0.49 * x)).reshape(-1, 2)
    w.skin(v * scale @ rotation.T + centre, grid_faces(*radius.shape)[:, ::-1], zest, uv, degrees=180.0)


def crate(w, pine, zest, x, y, z, rng):
    """A slatted fruit crate with this morning's lemons."""
    sx, sy, h = 0.30, 0.40, 0.115
    for s in (-1, 1):
        for k in range(2):
            slab(w, [x + s * sx / 2, y, z + 0.030 + 0.055 * k], [0.009, sy, 0.043], pine, 0.5, (0.1 * k + 0.3 * s, 0.2), 0.0012)
            slab(w, [x, y + s * sy / 2, z + 0.030 + 0.055 * k], [sx, 0.009, 0.043], pine, 0.5, (0.3, 0.1 * k + 0.4 * s), 0.0012)
        for t in (-1, 1):
            post = [x + s * (sx / 2 - 0.012), y + t * (sy / 2 - 0.012), z + h / 2]
            slab(w, post, [0.016, 0.016, h], pine, 0.5, (0.7, 0.1), 0.0012)
    slab(w, [x, y, z + 0.006], [sx, sy, 0.008], pine, 0.5, (0.2, 0.6))
    for level, count, spread in ((0.034, 20, 1.0), (0.071, 18, 1.0), (0.104, 11, 0.72)):
        for cell in rng.permutation(30)[:count]:
            i, j = divmod(cell, 6)
            place = [x + (i - 2) * 0.053 * spread, y + (j - 2.5) * 0.060 * spread, z + level] + rng.normal(0, 0.003, 3)
            lemon(w, zest, place, rolled(rng), rng.uniform(0.92, 1.06))


# Outline of the scanned leaf in pixels: column, upper edge, lower edge, for the blade and its two lobes by the stalk.
OUTLINE = ((5, 165, 165), (60, 125, 195), (100, 92, 245), (150, 64, 295), (200, 44, 324), (260, 33, 331), (325, 28, 334))
LOBE_UP = ((325, 28, 178), (345, 27, 160), (395, 22, 136), (440, 15, 108), (470, 10, 62), (498, 6, 10))
LOBE_DOWN = ((325, 182, 334), (350, 198, 334), (395, 202, 333), (440, 206, 331), (470, 238, 328), (490, 300, 324))


def leaf(w, material, base, heading, length, pitch, droop):
    """One scanned leaf on an arching blade; ``base`` is the petiole joint."""
    grids = []
    for table, n in ((OUTLINE, 14), (LOBE_UP, 8), (LOBE_DOWN, 8)):
        at, *edges = np.transpose(table).astype(float)
        column = np.linspace(at[0], at[-1], n)
        top, low = (np.interp(column, at, edge)[:, None] for edge in edges)
        row = top + (low - top) * np.linspace(0, 1, 9)
        pixel = np.dstack(np.broadcast_arrays(column[:, None], row)).reshape(-1, 2)
        grids.append((pixel, grid_faces(n, 9), pixel, pixel))
    pixel, f = merge(grids)[:2]
    along, across = (325 - pixel[:, 0]) / 320 * length, (180 - pixel[:, 1]) / 320 * length
    angle = pitch - droop * np.clip(along / length, -0.6, 1)
    rise = -0.35 * np.abs(across) ** 1.5 / length**0.5 + 0.010 * np.sin(38 * along / length) * np.abs(across) / length
    v = np.c_[along * np.cos(angle) - rise * np.sin(angle), across, along * np.sin(angle) + rise * np.cos(angle)]
    v = v @ Rotation.from_euler("z", -heading).as_matrix() + base
    w.skin(v, f, material, pixel / [512, -340] + [0, 1], degrees=60.0)


def plant(w, leaves, x, y, z, rng, size=1.0, pot=(0.74, 0.72, 0.66)):
    h = 0.115 * size
    shell = [(0, 0), (0.048 * size, 0), (0.066 * size, h), (0.062 * size, h), (0.058 * size, h - 0.012), (0, h - 0.012)]
    w.lathe([x, y, z], shell, pot)
    w.lathe([x, y, z + h - 0.013], [(0, 0), (0.057 * size, 0), (0.054 * size, 0.004), (0, 0.008)], (0.035, 0.022, 0.014), "matte")
    for k in range(13):
        heading = 2.4 * k + rng.normal(0, 0.25)
        lean = rng.uniform(0.15, 0.95)
        stem = size * rng.uniform(0.11, 0.21)
        out = np.array([np.cos(heading), np.sin(heading), 0])
        u = np.linspace(0, 1, 9)[:, None]
        rise = np.array([0, 0, 1]) * (1 - 0.35 * lean * u)
        path = [x, y, z + h - 0.006] + 0.018 * size * out + stem * u * (np.sin(lean) * u * out + rise)
        stalk = tube(path, 0.0017 * size, 8)
        w.mesh(stalk.v, stalk.f, (0.10, 0.20, 0.045), smooth=True)
        length, pitch, droop = size * rng.uniform(0.085, 0.135), rng.uniform(-0.1, 0.35), rng.uniform(0.5, 1.2)
        leaf(w, leaves[k % 2], path[-1], heading, length, pitch, droop)


def ice_bin(w, x, y, sx, sy, rng):
    """A drop-in ice well: a steel rim and cubes heaped above the counter line."""
    ice = glass(w, "Ice", (0.97, 0.985, 0.99), ior=1.31, frost=0.12)
    z = TABLE
    for s in (-1, 1):
        w.block([x + s * (sx / 2 - 0.008), y, z + 0.016], [0.016, sy, 0.036], 0.004, CHROME, "metal")
        w.block([x, y + s * (sy / 2 - 0.008), z + 0.016], [sx, 0.016, 0.036], 0.004, CHROME, "metal")
    w.box([x, y, z + 0.001], [sx - 0.03, sy - 0.03, 0.002], (0.75, 0.78, 0.79), "metal")
    for layer in range(3):
        shrink = 0.028 + 0.012 * layer
        for px in np.arange(-sx / 2 + shrink, sx / 2 - shrink, 0.024):
            for py in np.arange(-sy / 2 + shrink, sy / 2 - shrink, 0.024):
                if rng.random() < 0.12 + 0.10 * layer:
                    continue
                cube = rounded_box(rng.uniform(0.019, 0.024, 3), radius=0.0032)
                turn = rolled(rng)
                place = [x + px + rng.normal(0, 0.003), y + py + rng.normal(0, 0.003), z + 0.014 + 0.017 * layer]
                w.skin(cube.v @ turn.T + place, cube.f, ice, degrees=50.0)


def sealer(w, x, y):
    """Cup sealing machine: steel housing, a dark head with a lit counter and a steel nose."""
    z = TABLE
    w.block([x, y, z + 0.27], [0.34, 0.27, 0.50], 0.014, INOX, "metal")
    w.block([x + 0.19, y, z + 0.40], [0.08, 0.25, 0.22], 0.010, (0.06, 0.065, 0.07))
    w.block([x + 0.19, y, z + 0.035], [0.16, 0.25, 0.05], 0.008, CHROME, "metal")
    w.box([x + 0.2315, y - 0.05, z + 0.44], [0.001, 0.07, 0.026], (80.0, 520.0, 160.0), "glow")
    for k in range(3):
        w.disk([x + 0.232, y + 0.025 + 0.03 * k, z + 0.44], 0.008, 0.004, (0.5, 0.5, 0.5), "", "x")


def paper_sleeve(w, wrap, x, y, count):
    """Nested printed cups, mouth down."""
    for k in range(count):
        base = [x, y, TABLE + 0.012 * k]
        foot = [(0.0, 0.1095)] if k == count - 1 else []
        w.revolve(base, [(0.0428, 0.0), (0.0325, 0.1095), *foot], wrap, height=0.114)
        w.lathe(base, [(0.0420, 0.0), (0.0444, 0.0008), (0.0444, 0.0026), (0.0428, 0.0034)], CREAM)


def far_end(w, leaves):
    """The take-away end of the counter, past the sealing machine: cups, straws and a plant."""
    wrap = w.photo("sleeve", "cup", specular_reflection_roughness=0.45)
    for x, y, count in ((-0.10, 1.56, 7), (0.005, 1.60, 5), (0.11, 1.55, 8), (-0.05, 1.71, 9)):
        paper_sleeve(w, wrap, x, y, count)
    pot = np.array([0.265, 1.52, TABLE])
    beaker = [(0, 0), (0.042, 0), (0.044, 0.003), (0.044, 0.135), (0.041, 0.135), (0.041, 0.006), (0, 0.006)]
    w.lathe(pot, beaker, CHROME, "metal")
    rng = np.random.default_rng(3)
    for k in range(26):
        a, r = rng.uniform(0, 2 * np.pi), 0.030 * np.sqrt(rng.random())
        out = r * np.array([np.cos(a), np.sin(a), 0])
        straw = tube([pot + 0.6 * out + [0, 0, 0.010], pot + 1.25 * out + [0, 0, 0.205 + rng.uniform(-0.006, 0.006)]], 0.0034, 12)
        w.mesh(straw.v, straw.f, ((0.05, 0.22, 0.10), (0.78, 0.60, 0.08), CARD)[k % 3], smooth=True)
    plant(w, leaves, 0.385, 1.66, TABLE, np.random.default_rng(17), pot=(0.42, 0.17, 0.09))


def outlet(w, y, z):
    w.block([WALL + 0.005, y, z], [0.010, 0.086, 0.086], 0.003, WHITE)
    for s in (-1, 1):
        w.box([WALL + 0.0103, y + 0.011 * s, z + 0.012], [0.001, 0.0022, 0.012], BLACK, "")
    w.block([WALL + 0.020, y, z - 0.014], [0.026, 0.030, 0.026], 0.005, BLACK, "rubber")


def dress(w, oak, leaves, zest):
    """Shelves and counter line along the wall: cups, tea tins, jars and planting, never evenly spaced."""
    rng = np.random.default_rng(88)
    plastic = glass(w, "Pet", (0.97, 0.985, 0.985), ior=1.3, thin=True, frost=0.06)
    crystal = glass(w, "Crystal", (0.985, 0.995, 0.99))
    x, top, high = WALL + 0.11, SHELF + 0.014, SHELF + 0.374
    for k, count in enumerate((11, 13, 9, 12)):
        cup_stack(w, plastic, x + rng.normal(0, 0.006), -1.10 + 0.112 * k, top, count, rng)
    for k, color in enumerate((GREEN, (0.50, 0.33, 0.05), (0.30, 0.05, 0.025))):
        canister(w, x + rng.normal(0, 0.008), -0.555 + 0.112 * k, top, 0.047, 0.135, color)
    jar(w, crystal, x, -0.17, top, (0.075, 0.036, 0.017), rng)
    jar(w, crystal, x + 0.01, -0.045, top, (0.42, 0.25, 0.04), rng)
    plant(w, leaves, x + 0.02, 0.19, top, rng, 0.95)
    for k, count in enumerate((12, 10, 13, 11, 12)):
        cup_stack(w, plastic, x + rng.normal(0, 0.006), 0.44 + 0.112 * k, top, count, rng)
    jar(w, crystal, x, 1.06, top, (0.06, 0.07, 0.02), rng)
    canister(w, x, 1.19, top, 0.047, 0.135, GREEN)
    for k, y in enumerate((-0.95, -0.80, -0.42, 0.62, 0.74)):
        canister(w, x, y, high, 0.055, 0.16 + 0.02 * (k % 2), ((0.62, 0.58, 0.47), GREEN, KRAFT)[k % 3])
    plant(w, leaves, x, -0.14, high, rng, 1.05, pot=(0.30, 0.12, 0.07))
    plant(w, leaves, x, 1.02, high, rng)
    for k, syrup in enumerate(((0.30, 0.105, 0.012), (0.055, 0.022, 0.009), (0.60, 0.44, 0.10), (0.24, 0.27, 0.07))):
        pump_bottle(w, WALL + 0.085 + rng.normal(0, 0.006), -0.93 + 0.098 * k, TABLE, syrup, rng.normal(0.1, 0.35))
    crate(w, oak, zest, WALL + 0.215, 1.17, TABLE, rng)
    sealer(w, WALL + 0.25, 1.62)
    outlet(w, -0.30, TABLE + 0.27)
    outlet(w, 0.72, TABLE + 0.27)
    cable = [[0.034, 0.72, 0.256], [0.06, 0.725, 0.17], [0.035, 0.74, 0.135], [0.06, 0.80, 0.02], [0.10, 0.93, 0.004]]
    w.rod(np.array(cable) + [WALL, 0, TABLE], 0.0035, RUBBER, "rubber")


def lights(w):
    """Late-morning daylight from the shop front, warm track lamps over the bar, the LED shelves."""
    aim = [0.0, 0.0, 0.0]
    area_light(w.rig, "/World/Light/Transom", (1.0, 0.55), [1.55, 2.60, 1.62], aim, 85000.0, (0.919, 1.007, 1.172))
    area_light(w.rig, "/World/Light/ShopFront", (2.4, 1.7), [2.05, 4.0, 0.85], aim, 15000.0, (0.874, 1.009, 1.280))
    area_light(w.rig, "/World/Light/Entrance", (0.9, 1.6), [2.9, -1.6, 0.9], aim, 900.0, (0.974, 1.003, 1.052))
    area_light(w.rig, "/World/Light/Wash", (0.9, 0.10), [-0.20, 1.45, CEILING - 0.12], [-0.25, 2.0, FLOOR + 1.25], 14000.0,
               (1.283, 0.958, 0.578))
    w.box([0.42, 0.45, CEILING - 0.022], [0.035, 3.2, 0.022], BLACK, "")
    for k, y in enumerate((-0.75, 0.05, 0.85, 1.65)):
        can = [(0, 0.07), (0.034, 0.07), (0.036, 0.0), (0.030, 0.0), (0.024, 0.02), (0, 0.02)]
        w.lathe([0.42, y, CEILING - 0.10], can, BLACK)
        lamp = area_light(w.rig, f"/World/Light/Track{k}", (0.05, 0.05), [0.42, y, CEILING - 0.085], [-0.10, y * 0.9, 0.0],
                          450000.0, (1.314, 0.953, 0.544))
        beam = UsdLux.ShapingAPI.Apply(lamp.GetPrim())
        beam.CreateShapingConeAngleAttr(34.0)
        beam.CreateShapingConeSoftnessAttr(0.5)
    # A little of the unfiltered image keeps detail behind glass and leaves the grain a sensor has.
    product = w.rig.OverridePrim("/Render/Camera")
    product.CreateAttribute("omni:rtx:pt:denoising:blendFactor", Sdf.ValueTypeNames.Float, custom=False).Set(0.06)
    product.CreateAttribute("omni:rtx:pt:limits:maxGlossyBounces", Sdf.ValueTypeNames.UInt, custom=False).Set(12)


def build(w, zest):
    w.node("/World/Shop")
    oak = w.omni("oak", diffuse_reflection_weight=1.0, diffuse_reflection_color_image=OAK / "oak_veneer_01_diff_2k.jpg",
                 geometry_normal_image=OAK / "oak_veneer_01_nor_gl_2k.jpg",
                 specular_reflection_roughness_image=OAK / "oak_veneer_01_rough_2k.jpg")
    leaves = [w.omni(f"leaf_{age}", diffuse_reflection_weight=1.0, diffuse_reflection_color_image=LEAVES / f"{age}.png",
                     specular_reflection_roughness=0.34, thin_walled=True, enable_diffuse_transmission=True,
                     subsurface_weight=0.35, subsurface_transmission_color_image=LEAVES / f"{age}.png")
              for age in ("broad", "young")]
    room(w, w.photo("green", coat_weight=0.25, coat_roughness=0.06))
    counter(w)
    shelves(w, oak)
    dress(w, oak, leaves, zest)
    far_end(w, leaves)
    ice_bin(w, WALL + 0.20, 0.66, 0.26, 0.34, np.random.default_rng(5))
    lights(w)
