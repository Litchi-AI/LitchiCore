"""The fruit and vegetable shop around the counter. Distances are metres and nothing here moves.

The counter top is z = 0. A crate, a price card and a loose mandarin stand on its left, a scale on its right.
Across the aisle a stepped stand of produce leans on a tiled wall.
"""

from pathlib import Path

import numpy as np
from litchisim.render.ovrtx.film import area_light, look_at, matrix, new_stage, omni_surface, write_mesh
from litchisim.render.ovrtx.solids import Part, creased, grid_faces, lathe, merge, rounded_box, tube, unit
from pxr import Sdf, UsdLux
from scipy.spatial.transform import Rotation

from . import finish
from .hardware import counter

FLOOR = -0.90
WALL = 2.20
CRATE_AT = np.array([-0.557, 0.20, 0.0])
CRATE_SIZE = (0.348, 0.243, 0.118)
SIDE = -2.70
# Toward the sun, which stands a little behind the counter and shines through the side window.
SUN = np.array([-0.77, 0.16, 0.62])
SCALE_AT = np.array([0.66, 0.34, 0.0])


def turn(x=0.0, y=0.0, z=0.0):
    """Rotation matrix for degrees about the fixed x, y and z axes, in that order."""
    return Rotation.from_euler("xyz", (x, y, z), degrees=True).as_matrix()


class Dressing:
    """The stage being written and its named finishes."""

    def __init__(self, stage, folder):
        self.stage, self.folder, self.finishes, self.count = stage, folder, {}, 0

    def look(self, name, *, tile=1.0, specular=0.5, **inputs):
        """Define an OmniSurface finish. One texture tile covers ``tile`` metres."""
        inputs = dict(diffuse_reflection_weight=1.0, specular_reflection_weight=specular) | inputs
        self.finishes[name] = omni_surface(self.stage, f"/World/Looks/{name}", **inputs), tile

    def add(self, name, *parts, parent="/World/Market"):
        """Place solids that share a finish."""
        material, tile = self.finishes[name]
        self.count += 1
        return write_mesh(self.stage, f"{parent}/{name}_{self.count}", *merge(parts), material, tile=tile)


# --- solids ---------------------------------------------------------------------------------------------------------


def board(size, centre=(0.0, 0.0, 0.0), rotation=None, *, rng, radius=0.0012):
    """A sawn slat. Grain follows its longest side and the two short ends show end grain."""
    part = rounded_box(size, radius=radius, steps=1)
    long, wide, thin = np.argsort(size)[::-1]
    along, across = part.v[:, long], np.where(abs(part.n[:, thin]) > 0.7, part.v[:, wide], part.v[:, thin])
    width, height = finish.CRATE
    u = along + rng.uniform(size[long] / 2, max(width - size[long] / 2, size[long] / 2 + 1e-3))
    v = across + rng.uniform(0.04, height * 5 / 6 - 0.04)
    ends = abs(part.n[:, long]) > 0.7
    u = np.where(ends, part.v[:, wide] + rng.uniform(0.05, 0.85), u)
    v = np.where(ends, part.v[:, thin] + height * 11 / 12, v)
    return part._replace(uv=np.c_[u, v]).moved(centre, rotation)


def crate(size, rng):
    """A nailed slat crate standing on z = 0, open at the top. Returns its wood and its nails."""
    w, d, h = size
    slat, gap = (h - 0.010) / 2, 0.010
    wood, nails = [], []
    for level in (slat / 2, 1.5 * slat + gap):
        for s in (-1, 1):
            wood.append(board((w, 0.008, slat), (0, s * (d / 2 - 0.004), level), rng=rng))
            wood.append(board((0.008, d - 0.018, slat), (s * (w / 2 - 0.004), 0, level), rng=rng))
            for sx in (-1, 1):
                for dz in (-0.3, 0.3):
                    at = (sx * (w / 2 - 0.018), s * (d / 2 + 0.0002), level + dz * slat)
                    nails.append(lathe([(0, 0), (0.0021, 0), (0.0017, 0.0007), (0, 0.0009)][::-1], 12).moved(at, turn(x=-90 * s)))
    for sx in (-1, 1):
        for sy in (-1, 1):
            post = (0.020, 0.020, h + 0.012)
            wood.append(board(post, (sx * (w / 2 - 0.0185), sy * (d / 2 - 0.0185), post[2] / 2), rng=rng))
    count = 5
    for i in range(count):
        y = (i - (count - 1) / 2) * (d - 0.020) / count
        wood.append(board((w - 0.018, (d - 0.020) / count - 0.006, 0.007), (0, y, 0.012), rng=rng))
    return merge(wood), merge(nails)


def globe(outline, radius, rng, *, rows=40, lumps=0.012, lobes=0.0):
    """A fruit about z. ``outline`` gives distance from the axis and height for polar angles 0 (stem) to pi."""
    lat, lon = np.linspace(0, np.pi, rows + 1), np.linspace(0, 2 * np.pi, 2 * rows + 1)
    r, z = outline(lat)
    d = np.stack(np.broadcast_arrays(np.sin(lat)[:, None] * np.cos(lon), np.sin(lat)[:, None] * np.sin(lon), np.cos(lat)[:, None]), 2)
    swell = 1 + lumps * finish.sphere_noise(d, 1.9, rng, 2) + lobes * np.cos(5 * lon) * np.sin(lat)[:, None]
    v = radius * swell[..., None] * np.stack(np.broadcast_arrays(r[:, None] * np.cos(lon), r[:, None] * np.sin(lon), z[:, None]), 2)
    du, dv = np.gradient(v, axis=1), np.gradient(v, axis=0)
    du[:, 0] = du[:, -1] = v[:, 1] - v[:, -2]
    n = unit(np.cross(dv, du))
    n[0], n[-1] = (0, 0, 1), (0, 0, -1)
    uv = np.stack(np.broadcast_arrays(lon / (2 * np.pi), 1 - lat[:, None] / np.pi), 2)
    return Part(v.reshape(-1, 3), grid_faces(rows + 1, 2 * rows + 1)[:, ::-1], n.reshape(-1, 3), uv.reshape(-1, 2))


def mandarin(lat):
    """Oblate, with a shallow neck at the stem and a dimple at the blossom end."""
    r = np.sin(lat)
    z = 0.90 * np.cos(lat) - 0.055 * np.exp(-((lat / 0.22) ** 2)) + 0.022 * np.exp(-((lat - 0.42) ** 2) / 0.03)
    return r, z + 0.09 * np.exp(-(((np.pi - lat) / 0.24) ** 2))


def apple(lat):
    return np.sin(lat) * (1 - 0.06 * np.cos(lat) ** 2 + 0.05 * np.cos(lat)), 0.92 * np.cos(lat) - 0.30 * np.exp(-((lat / 0.33) ** 2))


def lemon(lat):
    tip = np.exp(-((lat / 0.24) ** 2)) + np.exp(-(((np.pi - lat) / 0.24) ** 2))
    return 0.74 * np.sin(lat), np.cos(lat) * (0.88 + 0.12 * tip)


def pear(lat):
    return 0.70 * np.sin(lat) * (1 - 0.26 * np.cos(lat)), np.cos(lat)


def baton(ratio, taper=0.0):
    """A cucumber, courgette or carrot of unit half length."""

    def outline(lat):
        z = np.cos(lat)
        return ratio * np.maximum(1 - abs(z) ** 5, 0) ** 0.5 * (1 + taper * z), z

    return outline


def leaf(length, width, rng, *, rows=15, cols=9, curl=0.35, ruffle=0.0):
    """A leaf from the origin along +x with a folded midrib."""
    s, t = np.linspace(0, 1, rows), np.linspace(-1, 1, cols)
    half = width / 2 * np.sin(np.pi * np.clip(s, 0.004, 0.996) ** 0.82) ** 0.85
    x = length * s[:, None] * np.ones(cols)
    y = half[:, None] * t
    z = 0.32 * abs(y) - curl * length * s[:, None] ** 2 + rng.uniform(-0.06, 0.06) * length * np.sin(2 * np.pi * s)[:, None] * t
    z = z + ruffle * half[:, None] * abs(t) ** 2 * np.sin(17 * s[:, None] + rng.uniform(0, 6) + 2 * np.sign(t))
    v = np.stack([x, y, z], 2)
    n = unit(np.cross(np.gradient(v, axis=0), np.gradient(v, axis=1)) + (0, 0, 1e-12))
    uv = np.stack(np.broadcast_arrays(s[:, None], 0.5 + 0.5 * t), 2)
    return Part(v.reshape(-1, 3), grid_faces(rows, cols)[:, ::-1], n.reshape(-1, 3), uv.reshape(-1, 2))


def bunch(rng, size=0.17, count=13):
    """Leafy greens tied at the root, which is the origin. Leaves fan toward +z."""
    parts = []
    for k in range(count):
        blade = leaf(size * rng.uniform(0.75, 1.1), size * rng.uniform(0.42, 0.62), rng, curl=rng.uniform(0.1, 0.5), ruffle=0.30)
        parts.append(blade.moved(rotation=turn(x=rng.uniform(-40, 40), y=-rng.uniform(38, 88), z=360 * k / count + rng.uniform(-15, 15))))
    return merge(parts)


# --- packing --------------------------------------------------------------------------------------------------------


def heap(width, depth, radius, layers, rng):
    """Centres of touching balls: a square bed with every further layer in the hollows of the one below."""
    nx, ny = max(int(width / (2 * radius)), 1), max(int(depth / (2 * radius)), 1)
    px, py = width / nx, depth / ny
    rise = np.sqrt(max((2 * radius) ** 2 - (px**2 + py**2) / 4, 0.0))
    at = []
    for k in range(layers):
        for i in range(nx - k):
            for j in range(ny - k):
                at.append(((i - (nx - k - 1) / 2) * px, (j - (ny - k - 1) / 2) * py, radius + k * rise))
    return np.array(at)


def filling(kind, width, depth, rng):
    """Produce for one display crate, resting on z = 0."""
    shape, radius, half = PRODUCE[kind][:3]
    if kind in ("Kale", "Lettuce"):
        spots = [(x, y) for x in np.linspace(-1, 1, 3) * (width / 2 - 0.07) for y in (-depth / 5, depth / 5)]
        return [bunch(rng).moved((x, y, 0.004), turn(x=rng.uniform(-10, 24), z=rng.uniform(0, 360))) for x, y in spots]
    parts = []
    if half:
        # Long vegetables lie side by side along the depth of the crate.
        for x, _, z in heap(width, 2 * radius, radius * 1.03, 1, rng):
            for k in range(3):
                if abs(x) < width / 2 - k * radius:
                    lift = z + k * 1.75 * radius
                    shift = (k % 2) * radius
                    if abs(x + shift) < width / 2 - radius:
                        rod = globe(shape, half * rng.uniform(0.86, 1.0), rng, rows=16, lumps=0.02)
                        parts.append(rod.moved((x + shift, rng.uniform(-0.012, 0.012), lift), turn(x=90, z=rng.uniform(-2, 2))))
        return parts
    for at in heap(width, depth, radius * 1.03, 3, rng):
        parts.append(globe(shape, radius, rng, rows=16).moved(at, Rotation.random(random_state=rng.integers(1 << 30)).as_matrix()))
    return parts


# Outline, radius, half length of batons, skin colours in sRGB, roughness, price.
PRODUCE = {
    "Avocado": (pear, 0.042, 0, (0.13, 0.17, 0.08), (0.24, 0.29, 0.12), 0.48, 1.20),
    "Lime": (lemon, 0.036, 0, (0.25, 0.38, 0.12), (0.38, 0.48, 0.17), 0.34, 0.45),
    "Cucumber": (baton(0.17), 0.0215, 0.125, (0.09, 0.22, 0.09), (0.17, 0.33, 0.13), 0.38, 0.90),
    "Courgette": (baton(0.21, 0.10), 0.026, 0.115, (0.13, 0.25, 0.10), (0.27, 0.38, 0.17), 0.36, 1.75),
    "RedApple": (apple, 0.040, 0, (0.56, 0.08, 0.08), (0.70, 0.32, 0.15), 0.26, 2.30),
    "Lemon": (lemon, 0.038, 0, (0.90, 0.72, 0.14), (0.86, 0.65, 0.10), 0.36, 0.55),
    "Tomato": (apple, 0.036, 0, (0.68, 0.15, 0.09), (0.74, 0.27, 0.12), 0.18, 2.60),
    "Aubergine": (baton(0.33, -0.22), 0.040, 0.110, (0.12, 0.05, 0.13), (0.16, 0.07, 0.16), 0.16, 1.95),
    "Carrot": (baton(0.15, 0.32), 0.0225, 0.115, (0.86, 0.42, 0.10), (0.78, 0.34, 0.08), 0.42, 1.15),
    "Kale": (None, 0, 0, (0.10, 0.24, 0.11), (0.18, 0.35, 0.14), 0.50, 1.60),
    "Lettuce": (None, 0, 0, (0.33, 0.52, 0.16), (0.48, 0.64, 0.25), 0.45, 1.30),
}
TITLES = {"RedApple": "Apples"}
# Dark greens stand behind the bag's path; warm colours stay at the two ends.
TIERS = (
    ("Carrot", "Lemon", "Avocado", "Courgette", "Avocado", "Cucumber", "Lemon", "RedApple"),
    ("RedApple", "Lettuce", "Cucumber", "Avocado", "Kale", "Lime", "Tomato", "Aubergine"),
    ("Lettuce", "Tomato", "Kale", "Cucumber", "Kale", "Avocado", "Kale", "Lettuce"),
)


# --- the shop -------------------------------------------------------------------------------------------------------


def finishes(shop):
    look, folder = shop.look, shop.folder
    look("Maple", **finish.counter_maps(folder), tile=finish.COUNTER, specular=0.55, geometry_normal_strength=1.0)
    look("Slat", **finish.crate_maps(folder), tile=finish.CRATE, specular=0.25, specular_reflection_roughness=0.62)
    stained = finish.crate_maps(folder, "stained", (0.62, 0.52, 0.44))
    look("StainedSlat", **stained, tile=finish.CRATE, specular=0.3, specular_reflection_roughness=0.55)
    look("Stand", diffuse_reflection_color=(0.030, 0.034, 0.032), specular=0.4, specular_reflection_roughness=0.5)
    look("Cabinet", diffuse_reflection_color=(0.040, 0.062, 0.058), specular=0.4, specular_reflection_roughness=0.45)
    look("Floor", diffuse_reflection_color=(0.105, 0.095, 0.083), specular=0.5, specular_reflection_roughness=0.35)
    look("Nail", diffuse_reflection_color=(0.34, 0.32, 0.29), specular_reflection_roughness=0.38, specular=1.0, metalness=1.0)
    tiles = finish.tile_maps(folder)
    for k, colour in enumerate(((0.028, 0.098, 0.094), (0.034, 0.113, 0.108), (0.040, 0.126, 0.118), (0.024, 0.086, 0.086))):
        look(f"Tile{k}", diffuse_reflection_color=colour, **tiles, specular=0.8, tile=0.6)
    look("Plaster", diffuse_reflection_color=(0.46, 0.43, 0.38), specular=0.1, specular_reflection_roughness=0.9)
    look("Mortar", diffuse_reflection_color=(0.075, 0.090, 0.085), specular=0.2, specular_reflection_roughness=0.85)
    for k, (ripe, blush) in enumerate((((0.96, 0.60, 0.15), (0.93, 0.47, 0.08)), ((0.96, 0.66, 0.19), (0.94, 0.54, 0.11)))):
        look(f"Peel{k}", **finish.peel_maps(folder, f"peel{k}", ripe, blush, 40 + k, width=1024), specular=0.6)
    look("Leaf", **finish.leaf_maps(folder), specular=0.6, thin_walled=True, enable_diffuse_transmission=True, subsurface_weight=0.25,
         subsurface_transmission_color=(0.20, 0.34, 0.03), subsurface_scattering_color=(0.12, 0.25, 0.03))
    look("Twig", diffuse_reflection_color=(0.115, 0.105, 0.035), specular=0.2, specular_reflection_roughness=0.7)
    look("Slate", **finish.slate_maps(folder, "card", (("MANDARINS", 92, 130), ("2.40 / kg", 118, 292)), 9), specular=0.2)
    for name, (_, _, _, a, b, rough, price) in PRODUCE.items():
        maps = finish.skin_maps(folder, name.lower(), a, b, sum(map(ord, name)), speck=0.25 if name in ("Avocado", "Cucumber") else 0.0, rough=rough)
        look(name, **maps, specular=0.55)
        words = ((TITLES.get(name, name).upper(), 84, 120), (f"{price:.2f}", 170, 285))
        look(f"Card{name}", **finish.slate_maps(folder, f"card_{name.lower()}", words, len(name), 9.0), specular=0.2)
    look("Enamel", diffuse_reflection_color=(0.60, 0.60, 0.56), specular=0.6, specular_reflection_roughness=0.30)
    look("Platter", diffuse_reflection_color=(0.55, 0.56, 0.57), specular=1.0, metalness=1.0, specular_reflection_roughness=0.42)
    look("Black", diffuse_reflection_color=(0.016, 0.017, 0.018), specular=0.5, specular_reflection_roughness=0.35)
    look("Screen", **finish.display_map(folder), specular=0.7)


def work_surface(shop):
    """The counter keeps the collision shape. Staves run along x, and the sawn ends show end grain."""
    top = counter()
    part = creased(top.vertices, top.faces, 30)
    x, y, z = part.v.T
    uv = np.c_[x + finish.COUNTER[0] / 2, y + 0.54 - np.where(part.n[:, 1] < -0.7, z, 0.0)]
    ends = (abs(part.n[:, 0]) > 0.7).reshape(-1, 3).all(1)
    for name, pick, st in (("Maple", ~ends, uv), ("Slat", ends, np.c_[y + 0.54, z + finish.CRATE[1] * 23 / 24])):
        k = np.repeat(pick, 3)
        shop.add(name, Part(part.v[k], np.arange(k.sum()).reshape(-1, 3), part.n[k], st[k]), parent="/World/Counter")
    shop.add("Cabinet", rounded_box((2.30, 1.16, -0.05 - FLOOR), (0, 0.10, (FLOOR - 0.05) / 2), 0.004), parent="/World/Counter")


def mandarins(shop):
    """A heaped crate, its price card and one fruit that rolled out."""
    rng = np.random.default_rng(147)
    wood, nails = crate(CRATE_SIZE, rng)
    shop.add("Slat", wood.moved(CRATE_AT))
    shop.add("Nail", nails.moved(CRATE_AT))
    groups, twigs, leaves = ([], []), [], []

    def place(at, radius, stem, leafy):
        # The stem pole turns to ``stem``. A fruit placed at height 0 rests on the counter.
        stem = unit(np.asarray(stem, float))
        side = unit(np.cross((0.3, 1.0, 0.1), stem))
        pose = np.column_stack([side, np.cross(stem, side), stem]) @ turn(z=rng.uniform(0, 360))
        fruit = globe(mandarin, radius, rng, rows=64).moved(rotation=pose)
        if at[2] == 0:
            at = at - (0, 0, fruit.v[:, 2].min())
        groups[rng.integers(2)].append(fruit.moved(at))
        if leafy:
            foot = np.array([0, 0, 0.84 * radius])
            bend = foot + np.array([[0, 0, 0], [0.001, 0, 0.004], [0.004, 0.001, 0.009]])
            twigs.append(tube(bend, [0.0021, 0.0017, 0.0015], 10).moved(at, pose))
            for k in range(leafy):
                blade = leaf(rng.uniform(0.044, 0.056), rng.uniform(0.020, 0.025), rng, rows=25, cols=13, curl=0.45)
                blade = blade.moved(bend[1 + k % 2], turn(x=rng.uniform(-14, 14), y=rng.uniform(-22, -4), z=150 * k + rng.uniform(0, 40)))
                leaves.append(blade.moved(at, pose))

    bed = heap(CRATE_SIZE[0] - 0.030, CRATE_SIZE[1] - 0.030, 0.0347, 2, rng)
    for k, at in enumerate(bed):
        lean = np.r_[rng.normal(0, 0.55, 2), 1.0]
        place(CRATE_AT + at + (0, 0, 0.0165), rng.uniform(0.0330, 0.0345), lean, {12: 2, 15: 1, 17: 2, 9: 1}.get(k, 0))
    place(np.array([-0.440, -0.035, 0.0]), 0.0340, (0.42, -0.62, 0.66), 2)
    for k, parts in enumerate(groups):
        shop.add(f"Peel{k}", *parts)
    shop.add("Twig", *twigs)
    shop.add("Leaf", *leaves)
    # The card hangs from the top slat on the customer side.
    shop.add("Slate", card(0.088, 0.054, CRATE_AT + (0.085, -CRATE_SIZE[1] / 2 - 0.0035, 0.078), turn(x=-4)))


def card(width, height, centre, rotation):
    """A slate whose lettering faces -y."""
    part = rounded_box((width, 0.003, height), radius=0.0007, steps=1)
    front = part.n[:, 1] < -0.7
    uv = np.where(front[:, None], np.c_[part.v[:, 0] / width + 0.5, part.v[:, 2] / height + 0.5], 0.02)
    return part._replace(uv=uv).moved(centre, rotation)


def scale(shop):
    """A counter scale with a steel platter and a display turned to the customer."""
    pose = turn(z=-14)

    def add(name, *parts):
        shop.add(name, *(part.moved(SCALE_AT, pose) for part in parts))

    add("Black", *(rounded_box((0.026, 0.026, 0.012), (x, y, 0.006), 0.002) for x in (-0.095, 0.095) for y in (-0.095, 0.095)),
        rounded_box((0.10, 0.10, 0.016), (0, 0.012, 0.071), 0.003),
        rounded_box((0.128, 0.006, 0.036), (0, -0.1195, 0.036), 0.002).moved(rotation=None))
    add("Enamel", rounded_box((0.236, 0.236, 0.052), (0, 0, 0.038), 0.010, 4))
    add("Platter", rounded_box((0.250, 0.215, 0.007), (0, 0.012, 0.0825), 0.0034, 3))
    screen = rounded_box((0.106, 0.002, 0.024), radius=0.0006, steps=1)
    front = screen.n[:, 1] < -0.7
    uv = np.where(front[:, None], np.c_[screen.v[:, 0] / 0.106 + 0.5, screen.v[:, 2] / 0.024 + 0.5], 0.01)
    add("Screen", screen._replace(uv=uv).moved((0, -0.1225, 0.037)))


def stand(shop):
    """Three tilted treads that carry display crates, closed down to the floor."""
    rng = np.random.default_rng(71)
    left, right = -2.26, 1.42
    outline = [(1.20, FLOOR), (1.20, -0.170), (1.53, -0.108), (1.53, 0.010), (1.86, 0.072), (1.86, 0.190), (2.17, 0.248), (2.17, FLOOR)]
    y, z = np.array(outline).T
    k = len(outline)
    v = np.vstack([np.c_[np.full(k, left), y, z], np.c_[np.full(k, right), y, z]])
    f = [t for i in range(k - 1) for t in ((i, i + k + 1, i + k), (i, i + 1, i + k + 1))]
    f += [t for i, j, m in ((0, 1, 2), (0, 2, 3), (0, 3, 4), (0, 4, 5), (0, 5, 6), (0, 6, 7)) for t in ((i, m, j), (i + k, j + k, m + k))]
    shop.add("Stand", creased(v, np.array(f), 20))
    size = (0.420, 0.300, 0.100)
    slope = np.degrees(np.arctan2(0.062, 0.33))
    tilt = turn(x=slope)
    contents = {}
    for tier, names in enumerate(TIERS):
        foot, height = outline[1 + 2 * tier]
        for i, kind in enumerate(names):
            at = np.array([left + 0.24 + 0.452 * i, foot, height]) + tilt @ (0, size[1] / 2 + 0.008, 0.0005)
            shop.add("StainedSlat", crate(size, rng)[0].moved(at, tilt))
            for part in filling(kind, size[0] - 0.024, size[1] - 0.040, rng):
                contents.setdefault(kind, []).append(part.moved(at + tilt @ (0, 0, 0.0165), tilt))
            if (i + tier) % 2:
                shop.add(f"Card{kind}", card(0.105, 0.064, at + tilt @ (rng.uniform(-0.08, 0.08), -size[1] / 2 - 0.003, 0.055), tilt))
    for kind, parts in contents.items():
        shop.add(kind, *parts)


def room(shop):
    """Floor and a wall of hand-set metro tiles in running bond."""
    rng = np.random.default_rng(12)
    shop.add("Floor", rounded_box((9.0, 6.0, 0.04), (-0.4, 0.0, FLOOR - 0.02)))
    shop.add("Mortar", rounded_box((6.6, 0.05, 2.6), (-0.4, WALL + 0.031, FLOOR + 1.3)))
    groups = [[], [], [], []]
    tile, width, height = rounded_box((0.150, 0.008, 0.075), radius=0.0022, steps=1), 0.153, 0.078
    for j in range(-1, 14):
        for i in range(-22, 16):
            at = ((i + 0.5 * (j % 2)) * width + rng.normal(0, 3e-4), WALL + 0.002 + rng.normal(0, 3e-4), 0.18 + j * height)
            part = tile.moved(at, turn(x=rng.normal(0, 0.3), z=rng.normal(0, 0.3)))
            groups[rng.choice(4, p=(0.4, 0.3, 0.15, 0.15))].append(part._replace(uv=part.v[:, [0, 2]] + rng.uniform(0, 0.6, 2)))
    for k, parts in enumerate(groups):
        shop.add(f"Tile{k}", *parts)
    # The side wall has a high window. Its panes shape the sun on the counter.
    near, far, low, high = -0.10, 1.45, 1.72, 2.72
    for y0, y1, z0, z1 in ((-3, 3, FLOOR, low), (-3, 3, high, 3.4), (-3, near, low, high), (far, 3, low, high)):
        shop.add("Plaster", rounded_box((0.10, y1 - y0, z1 - z0), (SIDE - 0.05, (y0 + y1) / 2, (z0 + z1) / 2)))
    middle, centre = (low + high) / 2, (near + far) / 2
    shop.add("Stand", rounded_box((0.05, far - near, 0.035), (SIDE - 0.05, centre, middle)),
             *(rounded_box((0.05, 0.035, high - low), (SIDE - 0.05, y, middle)) for y in np.linspace(near, far, 4)[1:-1]))


def market(stage, output):
    """Author the whole set. Its maps go to ``output/maps``."""
    shop = Dressing(stage, finish.maps_folder(output))
    finishes(shop)
    for part in (work_surface, mandarins, scale, stand, room):
        part(shop)
    return shop


def lighting(path):
    """Low sun through a side window, sky light from the shop front, a lamp behind the bag and warm shelf spots."""
    path = Path(path)
    stage = new_stage(path)
    dome = UsdLux.DomeLight.Define(stage, "/MarketLighting/Ambient")
    dome.CreateIntensityAttr(620.0)
    dome.CreateTextureFileAttr(Sdf.AssetPath("./maps/" + finish.room_map(path.parent / "maps").name))
    dome.CreateTextureFormatAttr(UsdLux.Tokens.latlong)
    sun = UsdLux.DistantLight.Define(stage, "/MarketLighting/Sun")
    sun.CreateIntensityAttr(2300.0)
    sun.CreateAngleAttr(1.1)
    sun.CreateColorAttr((1.0, 0.925, 0.82))
    sun.AddTransformOp().Set(matrix(look_at((0, 0, 0), -SUN)))

    def lamp(name, size, eye, target, intensity, colour):
        area_light(stage, "/MarketLighting/" + name, size, eye, target, intensity, colour)

    lamp("Window", (1.05, 0.95), (-1.35, -1.05, 1.25), (0, 0, 0.20), 8000, (0.93, 0.97, 1.0))
    lamp("Rim", (0.80, 0.22), (0.62, 0.86, 1.12), (0, 0, 0.22), 14000, (1.0, 0.93, 0.82))
    for k, x in enumerate((-1.75, -0.85, 0.05, 0.95)):
        lamp(f"Shelf{k}", 0.07, (x, 1.18, 1.45), (x, 1.80, 0.10), 90000, (1.0, 0.82, 0.62))
    stage.Save()
