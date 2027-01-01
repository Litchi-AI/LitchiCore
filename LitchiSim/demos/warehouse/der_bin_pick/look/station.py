"""The harness assembly station: finishes, bench, bins, wall and lights. Render-only, in metres."""

from pathlib import Path

import numpy as np
from pxr import Sdf, UsdGeom, UsdLux
from scipy.spatial.transform import Rotation

from litchisim.render.ovrtx.film import area_light, omni_surface, write_mesh
from litchisim.render.ovrtx.solids import Part, box_uv, lathe, merge, rounded_box, tube

from . import maps

TOP = -0.012  # bench surface
FLOOR = -0.825
WALL = 0.5975
WINDOW, LAMP = (0.86, 0.94, 1.0), (1.0, 0.80, 0.58)
# Recorded shapes that the station replaces with finer ones in the same place.
REPLACED = (
    "top floor panel uprights shelf fascia "
    + " ".join(f"bin{r}_{j} pull{r}_{j}" for r in range(2) for j in range(7))
    + " "
    + " ".join(f"crimps{j} bushings{j}" for j in range(4))
    + " "
    + " ".join(f"spool_{j} wire_{j} hub_{j}" for j in range(3))
).split()
ROUTES = (  # harness on the assembly board, board metres
    ((0.07, 0.17), (0.36, 0.17), (0.62, 0.17), (0.82, 0.31), (1.00, 0.31)),
    ((0.07, 0.16), (0.36, 0.16), (0.52, 0.16), (0.60, 0.07), (0.74, 0.07)),
    ((0.07, 0.18), (0.26, 0.18), (0.42, 0.36), (0.60, 0.36)),
    ((0.07, 0.17), (0.62, 0.17), (0.84, 0.15), (1.00, 0.15)),
)


class Scene:
    """The render-only layer being written, with its named finishes. Maps lie next to the layer."""

    def __init__(self, stage):
        self.stage, self.finishes, self.count = stage, {}, 0

    def look(self, name, color, rough, normal=None, tile=1.0, specular=0.5, **extra):
        """Define a finish. Colour, roughness and normal are values or maps; one map tile covers ``tile`` metres."""
        inputs = dict(diffuse_reflection_weight=1.0, specular_reflection_weight=specular, **extra)
        for key, value in (
            ("diffuse_reflection_color", color),
            ("specular_reflection_roughness", rough),
            ("geometry_normal", normal),
        ):
            if value is not None:
                inputs[f"{key}_image" if isinstance(value, Path) else key] = value
        self.finishes[name] = omni_surface(self.stage, f"/World/Looks/{name}", **inputs), tile

    def save(self):
        """Point every map at its file relative to the layer, so the folder can move."""
        layer = self.stage.GetRootLayer()
        folder = Path(layer.realPath).parent
        for prim in self.stage.TraverseAll():
            for attribute in prim.GetAttributes():
                value = attribute.Get()
                if isinstance(value, Sdf.AssetPath) and Path(value.path).is_absolute():
                    attribute.Set(Sdf.AssetPath("./" + Path(value.path).relative_to(folder).as_posix()))
        layer.Save()

    def add(self, finish, *parts, path=None):
        material, tile = self.finishes[finish]
        self.count += 1
        path = path or f"/World/Station/{finish}_{self.count}"
        return write_mesh(self.stage, path, *merge(parts), material, tile=tile)


def finishes(scene, folder):
    """Draw the maps into ``folder`` and define every material."""
    look, metal = scene.look, dict(specular=1.0, metalness=1.0)
    for name, color, text, ink in (
        ("orange", (0.70, 0.105, 0.004), "FHLR2G  10 mm2  600 V  T180", (0.03, 0.03, 0.03)),
        ("black", (0.021, 0.022, 0.024), "H07RN-F  10 mm2", (0.45, 0.45, 0.43)),
        ("teal", (0.035, 0.150, 0.165), "FLRY-B  10 mm2  60 V", (0.55, 0.55, 0.52)),
        ("navy", (0.022, 0.036, 0.066), "FLRY-B  10 mm2  60 V", (0.55, 0.55, 0.52)),
    ):
        look(name, **maps.insulation(folder, name, color, text, ink, len(scene.finishes) + 1), specular=0.45)
    look("nylon", **maps.nylon(folder, 0.04), tile=0.04, round_edges_radius=0.0002)
    look("rubber", **maps.rubber(folder, 0.016), tile=0.016, specular=0.35)
    look("tin", **maps.plating(folder, "tin", (0.74, 0.74, 0.72), 0.012, 13), tile=0.012, **metal)
    look("gold", **maps.plating(folder, "gold", (0.93, 0.60, 0.22), 0.012, 26), tile=0.012, **metal)
    shell = maps.shell(folder, 0.32)
    look("shell", **shell, tile=0.32, specular=0.6, coat_weight=0.25, coat_roughness=0.12)
    look("cast", (0.46, 0.465, 0.46), shell["rough"], shell["normal"], 0.32)
    look("joint", (0.12, 0.125, 0.13), shell["rough"], shell["normal"], 0.32)
    look("accent", (0.03, 0.17, 0.34), 0.35)
    look("signal", (0.05, 0.42, 0.10), 0.35)
    look("machined", **maps.machined(folder, 0.03), tile=0.03, **metal)
    look("steel", (0.60, 0.60, 0.59), 0.28, **metal)
    look("tray", **maps.powder(folder, "tray", (0.044, 0.074, 0.096), 0.16, 16, 0.5), tile=0.16, round_edges_radius=0.0012)
    look("rim", **maps.powder(folder, "rim", (0.070, 0.112, 0.142), 0.16, 27, 1.5), tile=0.16, round_edges_radius=0.0010)
    look("graphite", **maps.powder(folder, "graphite", (0.055, 0.060, 0.066), 0.16, 28, 0.35), tile=0.16)
    look("liner", **maps.liner(folder), specular=0.35)
    top = maps.worktop(folder)
    look("worktop", **top, specular=0.45)
    look("endgrain", folder / "worktop_end_color.png", 0.7, tile=8 * maps.WORKTOP[1] / 25, specular=0.25)
    look("floor", **maps.concrete(folder, 2.4), tile=2.4)
    look("wall", **maps.plaster(folder, 1.6), tile=1.6, specular=0.3)
    moulding = maps.moulding(folder, 0.2)
    for name, color in (
        ("bin", (0.046, 0.074, 0.098)),
        ("bin_grey", (0.120, 0.128, 0.132)),
        ("natural", (0.50, 0.475, 0.41)),
        ("blue", (0.030, 0.105, 0.260)),
        ("red", (0.360, 0.035, 0.028)),
        ("jet", (0.018, 0.019, 0.020)),
    ):
        look(name, color, moulding["rough"], moulding["normal"], 0.2)
    look("corner", (0.030, 0.032, 0.035), moulding["rough"], moulding["normal"], 0.2, round_edges_radius=0.0025)
    look("latch", (0.62, 0.085, 0.004), moulding["rough"], moulding["normal"], 0.2, round_edges_radius=0.0003)
    look("support", **maps.milled(folder, 0.05), tile=0.05, round_edges_radius=0.0008)
    look("shrink", (0.017, 0.017, 0.018), 0.33, moulding["normal"], 0.05)
    look("void", (0.004, 0.004, 0.004), 0.9, specular=0.0)
    look("carton", **maps.carton(folder, 0.3), tile=0.3, specular=0.2)
    look("cards", **maps.cards(folder), rough=0.55, specular=0.35)
    look("formboard", **maps.formboard(folder, ROUTES), rough=0.42, specular=0.4)
    look("order", **maps.order(folder), rough=0.6, specular=0.3)
    look("tape", (0.24, 0.135, 0.055), 0.18, specular=0.7)
    look("ply", (0.40, 0.29, 0.17), 0.6, specular=0.3)
    scene.finishes["diffuser"] = (
        omni_surface(scene.stage, "/World/Looks/diffuser", diffuse_reflection_weight=0.0, emission_weight=1.0,
                     specular_reflection_weight=0.0, emission_intensity=1500.0, emission_color=LAMP),
        1.0,
    )


def panel(width, height, centre, rows=1, row=0):
    """A flat print facing -y that shows ``row`` of an image with ``rows`` stacked rows."""
    x, z = np.array([-1, 1, 1, -1]) * width / 2, np.array([-1, -1, 1, 1]) * height / 2
    uv = np.c_[x / width + 0.5, (z / height + 0.5 + rows - 1 - row) / rows]
    v = np.c_[x, np.zeros(4), z] + centre
    return Part(v, np.array([[0, 1, 2], [0, 2, 3]]), np.tile([0.0, -1.0, 0.0], (4, 1)), uv)


# Small stock -------------------------------------------------------------------------------------------------


def housing(ways, pitch=0.0052, depth=0.022):
    """A two-row connector housing, its cavities and its latch, centred, mating face towards +z."""
    w, d = ways / 2 * pitch + 0.004, 2 * pitch + 0.004
    body = [rounded_box((w, d, depth), radius=0.0008), rounded_box((w * 0.35, 0.002, depth * 0.6), (0, d / 2, 0), 0.0006)]
    body.append(rounded_box((w + 0.0016, d + 0.0016, 0.003), (0, 0, -depth / 4), 0.0006))
    holes = [
        rounded_box((pitch * 0.66, pitch * 0.66, 0.0008), ((i - ways / 4 + 0.5) * pitch, (j - 0.5) * pitch, depth / 2), 1e-4)
        for i in range(ways // 2)
        for j in range(2)
    ]
    return merge(body), merge(holes)


def ring_terminal():
    disc = lathe([(0.0034, -0.0005), (0.0066, -0.0005), (0.0066, 0.0005), (0.0034, 0.0005), (0.0034, -0.0005)], 20)
    return merge([disc, rounded_box((0.006, 0.005, 0.001), (0.0082, 0, 0), 2e-4), tube([(0.010, 0, 0.0016), (0.021, 0, 0.0016)], 0.0028, 12)])


def grommet():
    return lathe([(0.005, -0.004), (0.010, -0.004), (0.010, -0.0012), (0.0078, -0.001), (0.0078, 0.001),
                  (0.010, 0.0012), (0.010, 0.004), (0.005, 0.004), (0.005, -0.004)], 18)


def sleeve():
    return tube([(-0.018, 0, 0), (0.0, 0.0006, 0), (0.018, 0, 0)], 0.0032, 10)


def edge_clip():
    return merge([rounded_box((0.016, 0.008, 0.003), radius=6e-4), rounded_box((0.004, 0.008, 0.012), (-0.006, 0, 0.006), 6e-4),
                  rounded_box((0.004, 0.008, 0.012), (0.006, 0, 0.006), 6e-4)])


STOCK = (  # finish, solid and count for each bin, lower row first
    ("tin", ring_terminal, 150), ("red", sleeve, 130), ("jet", lambda: housing(8)[0], 60), ("jet", grommet, 90),
    ("natural", edge_clip, 90), ("jet", sleeve, 130), ("bin_grey", lambda: housing(4)[0], 90),
    ("tin", ring_terminal, 150), ("blue", grommet, 90), ("jet", sleeve, 130), ("gold", ring_terminal, 140),
    ("blue", lambda: housing(12)[0], 45), ("latch", edge_clip, 80), ("jet", grommet, 90),
)


def heap(solid, count, size, base, rng):
    """Loose parts lying in a shallow mound, each wholly inside ``size``."""
    w, d, h = size
    x, y = rng.uniform(-w / 2, w / 2, count), rng.uniform(-d / 2, d / 2, count)
    level = rng.uniform(0.35, 1.0, count) * (0.75 + 0.25 * np.cos(np.pi * x / w) * np.cos(np.pi * y / d))
    turns = Rotation.from_euler("zyx", np.c_[rng.uniform(0, 360, count), rng.normal(0, 26, (count, 2))], degrees=True)
    low, high = np.array([-w / 2, -d / 2, 0]), np.array([w / 2, d / 2, np.inf])
    parts = []
    for at, turn in zip(np.c_[x, y, h * level], turns.as_matrix()):
        part = solid.moved(rotation=turn)
        parts.append(part.moved(base + np.clip(at, low - part.v.min(0), high - part.v.max(0))))
    return parts


# Furniture ---------------------------------------------------------------------------------------------------


def bench(scene):
    w, d = maps.WORKTOP
    top = rounded_box((w, d, 0.07), (-0.07, 0, TOP - 0.035), 0.003, 3)
    ends = np.abs(top.n[top.f[:, 0]])[:, 0] > 0.9
    corner = np.array([-0.07 - w / 2, -d / 2])
    flat = box_uv(top.v, top.n)
    grain = np.where(np.abs(top.n[:, [2]]) > 0.5, top.v[:, :2] - corner, np.c_[top.v[:, 0] - corner[0], top.v[:, 2] - TOP])
    scene.add("worktop", top._replace(f=top.f[~ends], uv=grain / (w, d)))
    scene.add("endgrain", top._replace(f=top.f[ends], uv=flat - [corner[1], TOP]))
    scene.add("graphite", rounded_box((1.59, 0.018, 0.084), (-0.07, -0.54, -0.046), 0.003))
    leg = TOP - 0.07 - FLOOR
    posts = [(x, y) for x in (-0.80, 0.66) for y in (-0.47, 0.47)]
    scene.add("machined", *[rounded_box((0.045, 0.045, leg), (x, y, FLOOR + leg / 2), 0.003) for x, y in posts])
    scene.add("machined", *[rounded_box((1.415, 0.04, 0.04), (-0.07, y, -0.115), 0.003) for y in (-0.47, 0.47)])
    scene.add("machined", *[rounded_box((0.04, 0.895, 0.04), (x, 0, z), 0.003) for x in (-0.80, 0.66) for z in (-0.115, -0.62)])
    scene.add("jet", *[lathe([(0, 0), (0.03, 0), (0.03, 0.008), (0, 0.012)]).moved((x, y, FLOOR)) for x, y in posts])


def room(scene):
    scene.add("floor", rounded_box((9, 9, 0.03), (0, -2, FLOOR - 0.015), 0.001))
    scene.add("wall", rounded_box((7.0, 0.065, 3.4), (0.2, WALL + 0.0325, 0.86), 0.001),
              rounded_box((0.065, 6, 3.4), (-3.2, -2.3, 0.86), 0.001))
    scene.add("graphite", rounded_box((7.0, 0.012, 0.09), (0.2, WALL - 0.006, FLOOR + 0.045), 0.002),
              rounded_box((0.012, 6, 0.09), (-3.161, -2.3, FLOOR + 0.045), 0.002))


def rack(scene, rng):
    """Steel shelving with cartons, left of the bench and against the wall."""
    x0, x1, y0, y1 = -2.75, -1.35, 0.10, 0.56
    posts = [rounded_box((0.04, 0.04, 1.95), (x, y, FLOOR + 0.975), 0.003) for x in (x0, x1) for y in (y0, y1)]
    levels = FLOOR + np.array([0.12, 0.62, 1.12, 1.62])
    decks = [rounded_box((x1 - x0, y1 - y0, 0.03), ((x0 + x1) / 2, (y0 + y1) / 2, z), 0.003) for z in levels]
    scene.add("graphite", *posts, *decks)
    turn = Rotation.from_euler("z", 90, degrees=True).as_matrix()
    boxes, tapes, labels = {"carton": [], "bin": [], "bin_grey": []}, [], []
    for z in levels:
        for x in np.arange(x0 + 0.17, x1 - 0.1, 0.27):
            finish = rng.choice(["carton", "bin", "bin_grey", ""], p=[0.55, 0.2, 0.1, 0.15])
            if not finish:
                continue
            size = np.array([rng.uniform(0.19, 0.25), rng.uniform(0.28, 0.38), rng.uniform(0.16, 0.34)])
            middle = np.array([x, 0.31, z + 0.0155 + size[2] / 2])
            boxes[finish].append(rounded_box(size, middle, 0.004))
            if finish == "carton":
                front, side = middle - (0, size[1] / 2 + 0.0006, 0), middle + (size[0] / 2 + 0.0006, 0, 0)
                tapes += [rounded_box((0.05, size[1] + 0.001, 0.001), middle + (0, 0, size[2] / 2), 0.0004),
                          rounded_box((0.05, 0.001, 0.07), front + (0, 0, size[2] / 2 - 0.035), 0.0004)]
                card = panel(0.150, 0.050, (0, 0, 0), maps.CARDS, 14 + len(tapes) // 2 % 2)
                labels += [card.moved(front - (0, 0, 0.02)), card.moved(side + (0, -0.05, 0.03), turn)]
    for finish, parts in boxes.items():
        scene.add(finish, *parts)
    scene.add("tape", *tapes)
    scene.add("cards", *labels)


def shelving(scene, rng):
    """Uprights, shelf and fourteen stacking bins in their recorded places."""
    scene.add("machined", *[rounded_box((0.032, 0.035, 1.24), (u, 0.580, 0.48), 0.002) for u in (-0.76, -0.26, 0.24, 0.74)])
    scene.add("graphite", rounded_box((1.6, 0.208, 0.019), (0, 0.492, 0.22), 0.002),
              rounded_box((1.6, 0.013, 0.025), (0, 0.392, 0.199), 0.002))
    for k in range(14):
        row, j = divmod(k, 7)
        at = np.array([-0.65 + j * 0.222, 0.444, row * 0.241 - 0.012])
        finish = "bin_grey" if k in (3, 8, 13) else "bin"
        side = [rounded_box((0.005, 0.224, 0.151), at + (s * 0.1025, 0, 0.0755), 0.002) for s in (-1, 1)]
        flange = [rounded_box((0.010, 0.224, 0.005), at + (s * 0.100, 0, 0.1485), 0.002) for s in (-1, 1)]
        ribs = [rounded_box((0.0035, 0.004, 0.120), at + (s * 0.1045, y, 0.070), 0.001) for s in (-1, 1) for y in (-0.06, 0, 0.06)]
        scene.add(finish, rounded_box((0.21, 0.225, 0.006), at + (0, 0, 0.003), 0.002),
                  rounded_box((0.21, 0.005, 0.151), at + (0, 0.1095, 0.0755), 0.002),
                  rounded_box((0.21, 0.005, 0.064), at + (0, -0.1095, 0.035), 0.002),
                  rounded_box((0.207, 0.013, 0.007), at + (0, -0.112, 0.068), 0.003), *side, *flange, *ribs)
        scene.add("cards", panel(*maps.CARD, at + (0, -0.1123, 0.036), maps.CARDS, k))
        kind, solid, count = STOCK[k]
        scene.add(kind, *heap(solid(), count, (0.186, 0.196, 0.088), at + (0, 0, 0.006), rng))


def assembly_board(scene, rng):
    """Wiring drawing with pegs, a half-laid harness and its connectors, hung on the uprights."""
    w, h = maps.BOARD
    centre = np.array([0.20, 0.5535, 0.715])
    face = centre[1] - 0.0095
    scene.add("ply", rounded_box((w, 0.018, h), centre, 0.002))
    scene.add("formboard", panel(w - 0.006, h - 0.006, (centre[0], face - 0.0004, centre[2])))
    corner = np.array([centre[0] - w / 2, 0, centre[2] - h / 2])

    def at(p, lift):
        return corner + (p[0], face - lift, p[1])

    pegs, ties = [], []
    for route in ROUTES:
        path = np.asarray(route, float)
        for a, b in zip(path[:-1], path[1:]):
            normal = np.array([a[1] - b[1], b[0] - a[0]]) / np.linalg.norm(b - a)
            for t in (0.25, 0.75):
                p = a + t * (b - a)
                pegs += [tube([at(p + s * 0.013 * normal, 0), at(p + s * 0.013 * normal, 0.045)], 0.0018, 8) for s in (-1, 1)]
            p = (a + b) / 2
            ring = [at(p + 0.0085 * np.cos(q) * normal, 0.011 + 0.0085 * np.sin(q)) for q in np.linspace(0, 2 * np.pi, 20, False)]
            ties.append(tube(ring, 0.0016, 6, closed=True))
    scene.add("steel", *pegs)
    scene.add("natural", *ties)
    colors = "red", "black", "blue", "natural", "teal", "jet", "orange"
    wires = {name: [] for name in colors}
    for k in range(18):
        route = np.asarray(ROUTES[k % len(ROUTES)], float)
        q = rng.uniform(0, 2 * np.pi)
        offset = 0.0045 * np.sqrt(rng.random()) * np.array([np.cos(q), np.sin(q)])
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(route, axis=0), axis=1))]
        t = np.linspace(0, s[-1], 60)
        line = np.c_[np.interp(t, s, route[:, 0]), np.interp(t, s, route[:, 1])]
        for _ in range(12):  # round the corners
            line[1:-1] = (line[:-2] + 2 * line[1:-1] + line[2:]) / 4
        wires[colors[k % 7]].append(tube([at(p + (0, offset[0]), 0.011 + offset[1]) for p in line], 0.0014, 8))
    for name, group in wires.items():
        scene.add(name, *group)
    turn = Rotation.from_euler("y", 90, degrees=True).as_matrix()
    for route, ways, finish in zip(ROUTES, (12, 8, 8, 12), ("natural", "jet", "blue", "bin_grey")):
        body, holes = housing(ways, 0.0062, 0.028)
        place = at(route[-1], 0.012)
        scene.add(finish, body.moved(place, turn))
        scene.add("void", holes.moved(place, turn))


def connector_rail(scene):
    """Housings waiting in the assembly rail, on the footprint of the recorded crimp strip."""
    groups = "natural", "jet", "bin_grey", "blue"
    for j, finish in enumerate(groups):
        body, holes = housing(16, 0.0052, 0.0205)
        turn = Rotation.from_euler("z", 90, degrees=True).as_matrix()
        places = [(0.026 - 0.26 + j * 0.14 + i * 0.025, -0.38, 0.00875) for i in range(5)]
        scene.add(finish, *[body.moved(p, turn) for p in places])
        scene.add("void", *[holes.moved(p, turn) for p in places])


def pliers():
    """Crimping pliers lying flat: steel parts and grips."""
    steel = [rounded_box((0.058, 0.034, 0.010), (0.012, 0, 0), 0.002)]
    steel += [rounded_box((0.036, 0.012, 0.009), (0.054, s * 0.0085, 0), 0.0015) for s in (-1, 1)]
    steel += [lathe([(0.0055, 0.0), (0.0055, 0.0068), (0.0045, 0.0075), (0, 0.0075)]).moved((x, y, 0)) for x, y in
              ((0.026, 0.009), (0.026, -0.009), (-0.008, 0.0))]
    grips = []
    for s in (-1, 1):
        line = np.array([(-0.012, 0.010), (-0.035, 0.018), (-0.070, 0.029), (-0.110, 0.034), (-0.150, 0.030), (-0.172, 0.022)])
        t = np.linspace(0, 5, 26)
        path = np.c_[np.interp(t, range(6), line[:, 0]), s * np.interp(t, range(6), line[:, 1]), np.zeros(26)]
        for _ in range(4):
            path[1:-1] = (path[:-2] + 2 * path[1:-1] + path[2:]) / 4
        steel.append(tube(path[:9], 0.0045, 12))
        grips.append(tube(path[7:], np.r_[0.0052, np.full(16, 0.0076), 0.0070, 0.0045], 16))
    return merge(steel), merge(grips)


def bench_top(scene):
    """What the last shift left on the bench: a work order, pliers and a few terminals and sleeves."""
    turn = Rotation.from_euler("z", -14, degrees=True).as_matrix()
    flat = Rotation.from_euler("x", -90, degrees=True).as_matrix()
    scene.add("order", panel(0.148, 0.210, (0, 0, 0)).moved((-0.70, -0.31, TOP + 0.0004), turn @ flat))
    steel, grips = pliers()
    turn = Rotation.from_euler("z", 38, degrees=True).as_matrix()
    scene.add("steel", steel.moved((-0.48, -0.335, TOP + 0.0076), turn))
    scene.add("red", grips.moved((-0.48, -0.335, TOP + 0.0076), turn))
    for finish, solid, rest, places in (  # x, y and heading in degrees
        ("tin", ring_terminal(), 0.0012, ((-0.222, -0.268, 65), (-0.180, -0.292, 200), (-0.290, -0.300, 150), (-0.375, -0.268, -20))),
        ("jet", sleeve(), 0.0032, ((-0.150, -0.268, 10), (-0.315, -0.268, 35))),
    ):
        spins = Rotation.from_euler("z", [[p[2]] for p in places], degrees=True).as_matrix()
        scene.add(finish, *[solid.moved((x, y, TOP + rest), spin) for (x, y, _), spin in zip(places, spins)])


def spools(scene):
    for x, y, finish, card in ((0.466, 0.18, "red", 4), (0.49, -0.012, "black", 5), (0.475, -0.207, "teal", 8)):
        def rim(z):
            flange = lathe([(0.0125, 0.004), (0.030, 0.004), (0.033, 0.0028), (0.078, 0.0028), (0.080, 0.004), (0.084, 0.004),
                          (0.085, 0.003), (0.085, -0.003), (0.084, -0.004), (0.0125, -0.004), (0.0125, 0.004)][::-1])
            return flange._replace(uv=flange.v[:, :2]).moved((x, y, z))  # mapped flat, not round the axis

        scene.add("graphite", rim(-0.008), rim(0.084))
        scene.add("jet", lathe([(0.0128, -0.004), (0.0128, 0.0875)][::-1], 48).moved((x, y, 0)))
        angle = np.linspace(-np.pi / 2, np.pi / 2, 7)
        turns = np.concatenate([np.c_[0.0705 + 0.0021 * np.cos(angle), z + 0.0021 * np.sin(angle)] for z in np.arange(-0.0018, 0.079, 0.0042)])
        scene.add(finish, lathe(turns, 128, 120.0).moved((x, y, 0)))


def lamp(scene):
    """Bench luminaire on two arms from the uprights."""
    scene.add("machined", rounded_box((1.10, 0.085, 0.030), (0.0, 0.36, 1.235), 0.004),
              *[rounded_box((0.022, 0.26, 0.022), (x, 0.47, 1.261), 0.002) for x in (-0.26, 0.24)])
    scene.add("diffuser", rounded_box((1.06, 0.060, 0.004), (0.0, 0.36, 1.219), 0.001))


def lights(scene, folder):
    window, bar, fill = 30000.0, 34000.0, 390.0
    area_light(scene.stage, "/World/Lights/Window", (0.9, 1.1), (1.75, 0.10, 1.05), (-0.1, -0.1, 0.05), window, WINDOW)
    area_light(scene.stage, "/World/Lights/Bench", (1.04, 0.055), (0.0, 0.36, 1.214), (0.0, 0.10, 0.0), bar, LAMP)
    dome = UsdLux.DomeLight.Define(scene.stage, "/World/Lights/Room")
    dome.CreateIntensityAttr(fill)
    dome.CreateTextureFormatAttr("latlong")
    dome.CreateTextureFileAttr(Sdf.AssetPath(maps.surroundings(folder)["color"].as_posix()))
    UsdGeom.Xformable(dome).AddRotateXYZOp().Set((90.0, 0.0, 0.0))


def build(scene, folder):
    rng = np.random.default_rng(41)
    bench(scene)
    room(scene)
    rack(scene, rng)
    shelving(scene, rng)
    assembly_board(scene, rng)
    connector_rail(scene)
    bench_top(scene)
    spools(scene)
    lamp(scene)
    lights(scene, folder)
