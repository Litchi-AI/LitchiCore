"""The working desk around the recorded action: every static object, finish and light. Distances are metres.

The table plane z = 0 of the simulation is the top of the drawing sheet, and the oak lies one sheet lower.
The camera works from +y, so +x is on the left of the picture. Nothing here takes part in the simulation.
"""

from pathlib import Path

import numpy as np
from pxr import Gf, UsdGeom, UsdLux
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation

from litchisim.render.ovrtx.film import area_light, new_stage, omni_surface, write_mesh
from litchisim.render.ovrtx.solids import Part, grid_faces, lathe, merge, rounded_box, tube, unit

from . import textures
from .scene import TAIL, TIP, section

HALF = 0.87, 0.74  # half size of the simulated table
WOOD = -0.0003
FLOOR = -0.80
CEILING = 1.75
BACK = -0.80  # wall behind the desk
SIDE = -1.30  # wall with the window
WINDOW = (0.50, 2.00), (0.25, 1.45)  # y and z of the opening
SHEET = 0.060, 0.040, -2.5  # centre and turn (degrees) of the drawing sheet
DAY, SUN, LAMP = (0.86, 0.94, 1.0), (1.0, 0.92, 0.80), (1.0, 0.76, 0.50)

# Cap, barrel and print colours of the two simulated markers, their code and name, and the roll of the print.
PENS = dict(
    yellow=((0.88, 0.57, 0.020), (0.84, 0.69, 0.075), (0.09, 0.045, 0.01), "23", "deep yellow", 38),
    violet=((0.153, 0.134, 0.415), (0.033, 0.036, 0.066), (0.86, 0.85, 0.78), "81", "blue violet", 52),
)
SPARE = dict(
    red=(0.56, 0.030, 0.022),
    blue=(0.035, 0.17, 0.33),
    green=(0.075, 0.23, 0.085),
    grey=(0.20, 0.205, 0.21),
)


def turn(x=0.0, y=0.0, z=0.0):
    """Rotation matrix for degrees about the fixed x, y and z axes, in that order."""
    return Rotation.from_euler("xyz", (x, y, z), degrees=True).as_matrix()


class Desk:
    """The stage being written, its light layer and named finishes. Map paths stay relative to the stage."""

    def __init__(self, folder, frames, fps):
        self.stage = new_stage(folder / "stage.usdc", frames=frames, fps=fps)
        self.lighting = new_stage(folder / "lights.usda", fps=fps)
        self.finishes = {}
        self.parts = 0

    def look(self, name, color, rough=0.5, specular=0.5, normal=None, tile=1.0, **extra):
        """Define a finish. Colour and roughness are values or maps; one tile covers ``tile`` metres."""
        inputs = dict(
            diffuse_reflection_weight=1.0, specular_reflection_weight=specular, **extra
        )
        for key, value in (
            ("diffuse_reflection_color", color),
            ("specular_reflection_roughness", rough),
            ("geometry_normal", normal),
        ):
            if isinstance(value, Path):
                inputs[f"{key}_image"] = Path("../maps") / value.name
            elif value is not None:
                inputs[key] = value
        self.finishes[name] = (
            omni_surface(self.stage, f"/World/Looks/{name}", **inputs),
            tile,
        )

    def add(self, finish, *parts, parent="/World/Desk"):
        """Place solids that share a finish."""
        material, tile = self.finishes[finish]
        self.parts += 1
        path = f"{parent}/{finish}_{self.parts}"
        return write_mesh(self.stage, path, *merge(parts), material, tile=tile)

    def light(self, name, size, position, aim, intensity, color):
        return area_light(
            self.lighting, f"/World/Lights/{name}", size, position, aim, intensity, color
        )

    def save(self):
        self.stage.Save()
        self.lighting.Save()


def bake(folder):
    """Write every map once per output directory and return the paths by finish."""
    cover, hand, alloy, pad = textures.shells(folder)
    inks = [PENS["yellow"][0], PENS["violet"][0], *SPARE.values()]
    maps = dict(
        cover=cover, hand=hand, alloy=alloy, pad=pad,
        oak=textures.oak(folder), sheet=textures.sheet(folder, inks),
        band=textures.band_maps(folder), wall=textures.wall(folder),
        pages=textures.pages(folder),
    )
    for k, (name, pen) in enumerate(PENS.items()):
        maps[name] = textures.pen_maps(folder, name, *pen, 80 + 10 * k)
    return maps


def finishes(desk, maps):
    look = desk.look
    look("cover", **maps["cover"], specular=0.6, tile=0.3)
    look("hand", **maps["hand"], specular=0.7, tile=0.05)
    look("alloy", **maps["alloy"], specular=1.0, tile=0.05, metalness=1.0)
    look("anodised", (0.030, 0.031, 0.034), 0.30, 0.9)
    look("pad", **maps["pad"], specular=0.35, tile=0.05)
    look("joint", (0.022, 0.023, 0.026), 0.38, 0.5)
    look("trim", (0.36, 0.37, 0.39), 0.34, 0.7)
    look("oak", **maps["oak"], specular=0.55, tile=textures.DESK)
    look("sheet", **maps["sheet"], rough=0.82, specular=0.22)
    look("wall", **maps["wall"], rough=0.72, specular=0.25, tile=0.8)
    look("pages", **maps["pages"], rough=0.8, specular=0.2, tile=0.04)
    look("band", **maps["band"], specular=0.45)
    for name in PENS:
        look(name, **maps[name], specular=0.8)
        look(f"{name}_end", PENS[name][0], 0.24, 0.8)
    for name, color in SPARE.items():
        look(name, color, 0.24, 0.8)
    look("barrel", (0.62, 0.62, 0.60), 0.34, 0.6)
    look("ink", (0.012, 0.014, 0.022), 0.45, 0.5)
    look("tape", (0.62, 0.55, 0.40), 0.62, 0.3)
    look("steel", (0.52, 0.52, 0.51), 0.28, 1.0, metalness=1.0)
    look("black", (0.020, 0.021, 0.022), 0.42, 0.5)
    look("lamp", (0.055, 0.105, 0.095), 0.30, 0.7)
    look("reflector", (0.72, 0.70, 0.66), 0.45, 0.5)
    look("china", (0.66, 0.64, 0.58), 0.16, 0.8)
    look("coffee", (0.022, 0.010, 0.005), 0.08, 0.8)
    look("cork", (0.26, 0.17, 0.10), 0.9, 0.1)
    look("leaf", (0.050, 0.115, 0.040), 0.42, 0.5)
    look("card", (0.66, 0.64, 0.58), 0.7, 0.2)
    look("cloth_blue", (0.045, 0.085, 0.135), 0.75, 0.25)
    look("cloth_rust", (0.27, 0.075, 0.035), 0.75, 0.25)
    look("cloth_sand", (0.36, 0.30, 0.21), 0.75, 0.25)
    look("floor", (0.12, 0.095, 0.075), 0.5, 0.4)
    look("plaster", (0.50, 0.49, 0.46), 0.8, 0.2)
    look("frame", (0.62, 0.61, 0.58), 0.4, 0.5)
    look("bulb", (0.0, 0.0, 0.0), 0.5, 0.0, emission_weight=1.0,
         emission_intensity=9000.0, emission_color=LAMP)


def pen(profile=None):
    """A marker barrel that stays inside its collision hull: grooves and seams only cut inwards.

    u runs from the cap end to the tail, v once around from the +y side.
    """
    ring = section()
    angle = np.arctan2(ring[:, 1], ring[:, 0]) % (2 * np.pi)
    ring = ring[np.argsort(angle)]
    side = np.roll(ring, -1, axis=0) - ring
    flat = unit(np.c_[side[:, 1], -side[:, 0]])
    n = unit(flat + np.roll(flat, 1, axis=0))
    ring, n = np.vstack([ring, ring[:1]]), np.vstack([n, n[:1]])
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(ring, axis=0), axis=1))]
    v = arc / arc[-1] + np.arctan2(ring[0, 1], ring[0, 0]) / (2 * np.pi)

    x = np.unique(np.r_[
        np.linspace(TAIL, TIP, 60), TAIL + 0.003, TIP - 0.003,
        np.arange(-0.0490, -0.0315, 0.00015), np.arange(0.1175, 0.1345, 0.00015),
        np.arange(-0.0240, -0.0200, 0.0001), np.arange(0.1040, 0.1085, 0.0001),
    ])
    scale = np.interp(x, [TAIL, TAIL + 0.003, TIP - 0.003, TIP], [0.86, 1, 1, 0.86])
    groove = np.zeros_like(x)
    for low, high in ((-0.0485, -0.0320), (0.1180, 0.1340)):  # grip ribs of both caps
        inside = (x > low) & (x < high)
        groove[inside] += 0.00022 * (0.5 - 0.5 * np.cos(2 * np.pi * (x[inside] - low) / 0.00165)) ** 2
    for at, width, depth in ((0.1057, 0.00055, 0.0007), (-0.0220, 0.0007, 0.0007)):
        groove += depth * np.exp(-(((x - at) / width) ** 4))
    points = np.empty((len(x), len(ring), 3))
    points[..., 0] = x[:, None]
    points[..., 1:] = scale[:, None, None] * ring - groove[:, None, None] * n
    slope = np.gradient(scale * 0.0135 - groove, x)
    slope[(x <= TAIL + 0.0031) | (x >= TIP - 0.0031)] *= 0.8
    normal = np.empty_like(points)
    normal[..., 0] = -slope[:, None]
    normal[..., 1:] = n
    u = np.broadcast_to(((TIP - x) / (TIP - TAIL))[:, None], points.shape[:2])
    uv = np.dstack([u, np.broadcast_to(v, u.shape)])
    f = grid_faces(len(x), len(ring))
    return Part(points.reshape(-1, 3), f[:, ::-1], unit(normal).reshape(-1, 3), uv.reshape(-1, 2))


def pen_ends():
    """The end faces, and the ink ring and colour disc set into each."""
    ring = section() * 0.86
    ring = ring[np.argsort(np.arctan2(ring[:, 1], ring[:, 0]))]
    faces, rings, discs = [], [], []
    for end, sign in ((TAIL, -1), (TIP, 1)):
        fan = np.c_[np.zeros(len(ring) - 2, int), np.arange(1, len(ring) - 1), np.arange(2, len(ring))]
        v = np.c_[np.full(len(ring), end), ring]
        faces.append(Part(v, fan[:, ::sign], np.tile([sign, 0.0, 0.0], (len(v), 1)), ring))
        for out, radius, height in ((rings, 0.0084, 0.00004), (discs, 0.0072, 0.00008)):
            disc = lathe([(radius, 0), (radius - 0.0002, height), (0, height)], 40)
            out.append(disc.moved((end, 0, 0), turn(y=90 * sign)))
    return faces + discs, rings


def add_marker(desk, name, parent):
    """One of the two recorded markers, in its body frame."""
    faces, rings = pen_ends()
    desk.add(name, pen(), parent=parent)
    desk.add(f"{name}_end", *faces, parent=parent)
    desk.add("ink", *rings, parent=parent)


def add_table(desk):
    """Edge-glued oak staves on a steel frame, and the drawing sheet taped to them."""
    rng = np.random.default_rng(3)
    (hx, hy), thick = HALF, 0.0297
    edges = np.linspace(-hy, hy, 15)
    for low, high in zip(edges[:-1], edges[1:]):
        stave = rounded_box((2 * hx, high - low, thick), (0, (low + high) / 2, WOOD - thick / 2), 0.0005, 1)
        row = (rng.integers(textures.STAVES) + 0.5) * textures.DESK[1] / textures.STAVES
        flip = rng.choice([-1, 1])
        uv = np.c_[flip * stave.v[:, 0] + rng.uniform(0, textures.DESK[0]),
                   flip * (stave.v[:, 1] - (low + high) / 2) + stave.v[:, 2] - WOOD + row]
        desk.add("oak", stave._replace(uv=uv))
    under = WOOD - thick
    legs = [rounded_box((0.045, 0.045, under - FLOOR), (x, y, (under + FLOOR) / 2), 0.003)
            for x in (0.06 - hx, hx - 0.06) for y in (0.06 - hy, hy - 0.06)]
    rails = [rounded_box((2 * hx - 0.12, 0.02, 0.05), (0, y, under - 0.025), 0.002)
             for y in (0.06 - hy, hy - 0.06)]
    desk.add("black", *legs, *rails)

    cx, cy, angle = SHEET
    w, h = textures.SHEET
    sheet = rounded_box((w, h, -WOOD), (0, 0, WOOD / 2), 0.00005, 1)
    uv = np.c_[0.5 - sheet.v[:, 0] / w, 0.5 - sheet.v[:, 1] / h]
    desk.add("sheet", sheet._replace(uv=uv).moved((cx, cy, 0), turn(z=angle)))
    for sx in (-1, 1):
        for sy in (-1, 1):
            corner = turn(z=angle) @ (sx * w / 2, sy * h / 2, 0)
            strip = rounded_box((0.052, 0.015, 0.00012), (0, 0, 0.00006), 0.00005, 1)
            desk.add("tape", strip.moved(corner + (cx, cy, 0), turn(z=-45 * sx * sy + rng.normal(0, 6))))


def book(size, finish, desk, at, angle):
    """A cloth-bound book lying flat; ``at`` is the centre of its underside."""
    w, d, h = size
    place = dict(offset=at, rotation=turn(z=angle))
    boards = [rounded_box((w, d, 0.0026), (0, 0, z), 0.0008) for z in (0.0013, h - 0.0013)]
    spine = rounded_box((0.0026, d, h), (w / 2 - 0.0013, 0, h / 2), 0.001)
    desk.add(finish, *(p.moved(**place) for p in (*boards, spine)))
    block = rounded_box((w - 0.008, d - 0.008, h - 0.0052), (0, 0, h / 2), 0.0004, 1)
    side = abs(block.n[:, 2]) < 0.5
    uv = np.where(side[:, None], np.c_[block.v[:, 0] + block.v[:, 1], block.v[:, 2]], block.uv)
    desk.add("pages", block._replace(uv=uv).moved(**place))


def marker_cup(desk, x, y):
    """A china cup with the rest of the set, caps up."""
    rng = np.random.default_rng(12)
    r, h = 0.041, 0.098
    desk.add("china", lathe([(0, 0), (r - 0.003, 0), (r, 0.003), (r, h - 0.001), (r - 0.001, h), (r - 0.003, h - 0.001),
                             (r - 0.004, 0.006), (0, 0.006)], 96).moved((x, y, WOOD)))
    barrel = lathe([(0, 0), (0.0110, 0), (0.0125, 0.0015), (0.0125, 0.158), (0.0118, 0.1585)], 40)
    cap = lathe([(0.0118, 0.1592), (0.0130, 0.1595), (0.0130, 0.1885), (0.0115, 0.191), (0, 0.191)], 40)
    names = list(SPARE)
    for k in range(6):
        a = 2 * np.pi * k / 6 + 0.3
        lean = turn(x=-np.degrees(0.13) * np.sin(a), y=np.degrees(0.13) * np.cos(a))
        foot = np.array([x, y, WOOD + 0.0085]) + 0.013 * np.array([np.cos(a), np.sin(a), 0])
        foot[2] += rng.uniform(0, 0.001)
        desk.add("barrel", barrel.moved(foot, lean))
        desk.add(names[k % 4], cap.moved(foot, lean))


def desk_lamp(desk, x, y):
    """A task lamp on a weighted base; its head hangs between the two arms."""
    head = np.array([x + 0.055, y + 0.135, 0.405])
    axis = unit(np.array([-0.10, 0.42, -1.0]))
    base = lathe([(0, 0), (0.078, 0), (0.080, 0.002), (0.080, 0.014), (0.076, 0.018), (0, 0.020)], 80)
    desk.add("lamp", base.moved((x, y, WOOD)))
    knee = np.array([x + 0.02, y - 0.02, 0.30])
    neck = head - 0.055 * axis
    desk.add("steel", tube([(x, y, 0.018), knee], 0.0055, 20), tube([knee, neck], 0.0055, 20))
    joint = lathe([(0, -0.013), (0.011, -0.013), (0.012, -0.012), (0.012, 0.012), (0.011, 0.013), (0, 0.013)], 32)
    desk.add("black", joint.moved(knee, turn(y=90)), joint.moved(neck, turn(y=90)),
             lathe([(0, 0), (0.013, 0), (0.013, 0.02), (0, 0.022)], 32).moved((x, y, 0.012)))
    # The shade opens along its own -z.
    frame = Rotation.align_vectors([axis], [[0, 0, -1]])[0].as_matrix()
    outer = lathe([(0.066, 0), (0.060, 0.030), (0.036, 0.066), (0.020, 0.074), (0.018, 0.092), (0, 0.094)], 80, 50)
    inner = lathe([(0, 0.066), (0.034, 0.063), (0.058, 0.029), (0.0645, 0), (0.066, 0)], 80, 50)
    bulb = lathe([(0, 0.008), (0.016, 0.014), (0.021, 0.028), (0.013, 0.050), (0, 0.054)], 40, 60)
    desk.add("lamp", outer.moved(head, frame))
    desk.add("reflector", inner.moved(head, frame))
    desk.add("bulb", bulb.moved(head, frame))
    desk.light("Lamp", 0.050, head + 0.004 * axis, head + axis, 11000.0, LAMP)
    cord([(x, y - 0.078, 0.008), (x - 0.03, y - 0.098, 0.004), (x - 0.10, BACK + 0.030, 0.004),
          (x - 0.13, BACK + 0.022, -0.05), (x - 0.13, BACK + 0.022, -0.5)], 0.0028, desk)


def cord(points, radius, desk):
    points = np.asarray(points, float)
    along = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    path = PchipInterpolator(along, points)(np.linspace(0, along[-1], 90))
    desk.add("black", tube(path, radius, 14))


def add_tools(desk):
    """Things in use, all outside the volume swept by the arms, the pens and the band."""
    desk_lamp(desk, 0.165, -0.615)
    marker_cup(desk, 0.365, -0.455)
    for k, (size, finish, angle) in enumerate((
            ((0.215, 0.150, 0.026), "cloth_blue", 4), ((0.200, 0.142, 0.018), "cloth_sand", -5),
            ((0.180, 0.125, 0.022), "cloth_rust", 9))):
        book(size, finish, desk, (0.530, -0.610, WOOD + (0, 0.026, 0.044)[k]), 180 + angle)
    # A plastic rule and a pencil beside the sheet, on the side of the draughtsman.
    lies = dict(offset=(0.10, 0.300, WOOD), rotation=turn(z=3))
    desk.add("frame", rounded_box((0.312, 0.030, 0.0024), (0, 0, 0.0012), 0.0008).moved(**lies))
    ticks = [(k, 0.0080 if k % 10 == 0 else 0.0058 if k % 5 == 0 else 0.0038) for k in range(301)]
    desk.add("ink", *(rounded_box((0.00022, length, 0.00004), (0.150 - 0.001 * k, 0.0138 - length / 2, 0.00241),
                                  0.00001, 1).moved(**lies) for k, length in ticks))
    pencil = lathe([(0, 0), (0.0036, 0), (0.0036, 0.150)], 6, 20)
    point = lathe([(0.0036, 0.150), (0.0011, 0.1645), (0, 0.1645)], 24)
    lead = lathe([(0.0011, 0.1645), (0.0003, 0.1695), (0, 0.170)], 16)
    laid = dict(offset=(-0.12, 0.292, WOOD + 0.0036), rotation=turn(y=90, z=-17))
    desk.add("cloth_rust", pencil.moved(**laid))
    desk.add("tape", point.moved(**laid))
    desk.add("black", lead.moved(**laid))
    desk.add("card", rounded_box((0.042, 0.018, 0.011), (-0.155, 0.250, WOOD + 0.0055), 0.003)
             .moved(rotation=turn(z=4)))
    r, h = 0.040, 0.088
    mug = lathe([(0, 0), (r - 0.004, 0), (r, 0.004), (r, h - 0.001), (r - 0.0015, h), (r - 0.003, h - 0.001),
                 (r - 0.004, 0.008), (0, 0.008)], 96)
    a = np.linspace(-1.35, 1.35, 24)
    handle = np.c_[-r - 0.021 * np.cos(a) + 0.004, 0 * a, h / 2 + 0.026 * np.sin(a)]
    at = (-0.52, -0.24, WOOD)
    desk.add("china", mug.moved(at), tube(handle, 0.0042, 16).moved(at))
    desk.add("coffee", lathe([(r - 0.0038, h * 0.72), (0, h * 0.72)], 64).moved(at))


def add_riser(desk):
    """An oak riser against the wall with a storage box, a tray of paper and two upright books."""
    x, y, w, d, h, t = -0.590, BACK + 0.105, 0.470, 0.200, 0.115, 0.016

    def board(size, at, along=0):
        """One board with the grain along its length."""
        part = rounded_box(size, at, 0.0012, 2)
        across = [k for k in range(3) if k != along]
        uv = np.c_[part.v[:, along] + 0.7, part.v[:, across].sum(axis=1) + 0.36]
        return part._replace(uv=uv)

    desk.add("oak", board((w, d, t), (x, y, WOOD + h - t / 2)),
             *(board((t, d - 0.01, h - t), (x + s * (w / 2 - 0.03), y, WOOD + (h - t) / 2), 1) for s in (-1, 1)))
    top = WOOD + h
    desk.add("card", rounded_box((0.200, 0.150, 0.075), (x + 0.075, y + 0.005, WOOD + 0.0375), 0.002))
    desk.add("cloth_blue", rounded_box((0.206, 0.156, 0.022), (x + 0.075, y + 0.005, WOOD + 0.0855 - 0.010), 0.002))
    book((0.190, 0.140, 0.024), "cloth_rust", desk, (x - 0.09, y, top), 174)
    book((0.170, 0.125, 0.016), "cloth_sand", desk, (x - 0.09, y + 0.004, top + 0.024), 187)
    pot = lathe([(0, 0), (0.036, 0), (0.040, 0.004), (0.046, 0.075), (0.0445, 0.076), (0.0425, 0.075),
                 (0.038, 0.058), (0, 0.058)], 80)
    desk.add("cork", pot.moved((x + 0.13, y + 0.01, top)))
    rng = np.random.default_rng(21)
    leaves = []
    for k in range(26):
        a, lean, size = rng.uniform(0, 2 * np.pi), rng.uniform(0.25, 1.15), rng.uniform(0.045, 0.085)
        t_ = np.linspace(0, 1, 9)[:, None]
        out = np.array([np.cos(a), np.sin(a), 0])
        spine = size * (np.sin(lean) * t_ * out + (np.cos(lean) * t_ - 0.35 * lean * t_**2) * [0, 0, 1])
        half = 0.0085 * np.sin(np.pi * np.clip(t_, 0.02, 0.99)) ** 0.7
        side = np.array([-np.sin(a), np.cos(a), 0])
        v = np.concatenate([spine - half * side + 0.0015 * out, spine, spine + half * side + 0.0015 * out])
        v = v.reshape(3, 9, 3).transpose(1, 0, 2)
        n = unit(np.cross(np.gradient(v, axis=1), np.gradient(v, axis=0)))
        f = grid_faces(9, 3)
        uv = np.zeros((27, 2))
        for sign in (1, -1):
            shell = Part((v + 0.0002 * sign * n).reshape(-1, 3), f[:, ::sign], sign * n.reshape(-1, 3), uv)
            leaves.append(shell.moved((x + 0.13, y + 0.01, top + 0.058)))
    desk.add("leaf", *leaves)


def add_wall(desk):
    """A cork board with pinned cards and a socket behind the desk."""
    x, z, w, h = 0.42, 0.44, 0.92, 0.56
    desk.add("cork", rounded_box((w, 0.010, h), (x, BACK + 0.007, z), 0.001))
    bars = [rounded_box((w + 0.036, 0.016, 0.018), (x, BACK + 0.008, z + s * h / 2), 0.002) for s in (-1, 1)]
    bars += [rounded_box((0.018, 0.016, h), (x + s * w / 2, BACK + 0.008, z), 0.002) for s in (-1, 1)]
    desk.add("frame", *bars)
    rng = np.random.default_rng(9)
    cards = ((0.12, 0.52, 0.148, 0.105, "sheet"), (0.33, 0.36, 0.105, 0.148, "card"),
             (0.40, 0.58, 0.148, 0.105, "cloth_sand"), (0.60, 0.42, 0.21, 0.148, "sheet"),
             (0.76, 0.60, 0.105, 0.148, "cloth_blue"))
    for cx, cz, cw, ch, finish in cards:
        card = rounded_box((cw, 0.0006, ch), (0, 0, 0), 0.0001, 1)
        uv = np.c_[0.5 - card.v[:, 0] / cw, 0.5 + card.v[:, 2] / ch]
        lean = turn(y=rng.normal(0, 2.5))
        desk.add(finish, card._replace(uv=uv).moved((cx, BACK + 0.0135, cz), lean))
        pin = lathe([(0, 0), (0.0045, 0), (0.0035, 0.006), (0.0045, 0.009), (0, 0.010)], 24)
        desk.add("red", pin.moved((cx, BACK + 0.0138, cz + ch / 2 - 0.008), turn(x=-90)))
    plate = rounded_box((0.146, 0.009, 0.086), (-0.42, BACK + 0.0045, 0.20), 0.002)
    desk.add("frame", plate)


def add_room(desk):
    """Walls, floor and ceiling close the room, so shadows are filled by light from real surfaces."""
    right, front, t = 2.2, 2.6, 0.10
    width, depth, height = right - SIDE, front - BACK, CEILING - FLOOR
    mx, my, mz = (right + SIDE) / 2, (front + BACK) / 2, (CEILING + FLOOR) / 2
    desk.add("wall", rounded_box((width + 2 * t, t, height), (mx, BACK - t / 2, mz), 0.001, 1))
    desk.add("plaster",
             rounded_box((width + 2 * t, t, height), (mx, front + t / 2, mz), 0.001, 1),
             rounded_box((t, depth, height), (right + t / 2, my, mz), 0.001, 1),
             rounded_box((width + 2 * t, depth + 2 * t, t), (mx, my, CEILING + t / 2), 0.001, 1))
    desk.add("floor", rounded_box((width + 2 * t, depth + 2 * t, t), (mx, my, FLOOR - t / 2), 0.001, 1))
    (y0, y1), (z0, z1) = WINDOW
    x = SIDE - t / 2
    desk.add("plaster",
             rounded_box((t, y0 - BACK, height), (x, (y0 + BACK) / 2, mz), 0.001, 1),
             rounded_box((t, front - y1, height), (x, (front + y1) / 2, mz), 0.001, 1),
             rounded_box((t, y1 - y0, z0 - FLOOR), (x, (y0 + y1) / 2, (z0 + FLOOR) / 2), 0.001, 1),
             rounded_box((t, y1 - y0, CEILING - z1), (x, (y0 + y1) / 2, (z1 + CEILING) / 2), 0.001, 1))
    ym, zm = (y0 + y1) / 2, (z0 + z1) / 2
    desk.add("frame",
             *(rounded_box((0.05, 0.045, z1 - z0), (x, y, zm), 0.003) for y in (y0 + 0.02, ym, y1 - 0.02)),
             *(rounded_box((0.05, y1 - y0, 0.045), (x, ym, z), 0.003) for z in (z0 + 0.02, zm, z1 - 0.02)))


def add_lights(desk):
    """Sky through four panes, low sun through the same opening, and the room behind the camera."""
    (y0, y1), (z0, z1) = WINDOW
    w, h = (y1 - y0) / 2 - 0.05, (z1 - z0) / 2 - 0.05
    for k, (sy, sz) in enumerate(((-1, -1), (1, -1), (-1, 1), (1, 1))):
        at = np.array([SIDE + 0.01, (y0 + y1) / 2 + sy * (y1 - y0) / 4, (z0 + z1) / 2 + sz * (z1 - z0) / 4])
        desk.light(f"Pane{k}", (w, h), at, at + (1, 0, 0), 5600.0, DAY)
    sun = UsdLux.DistantLight.Define(desk.lighting, "/World/Lights/Sun")
    sun.CreateIntensityAttr(2300.0)
    sun.CreateAngleAttr(2.5)
    sun.CreateColorAttr(SUN)
    direction = Rotation.align_vectors([[1.0, -1.0, -0.92]], [[0, 0, -1]])[0].as_quat()
    op = UsdGeom.Xformable(sun).AddOrientOp(UsdGeom.XformOp.PrecisionDouble)
    op.Set(Gf.Quatd(direction[3], *direction[:3]))
    desk.light("Room", (1.6, 1.0), (1.2, 2.3, 1.5), (0, 0, 0), 330.0, (1.0, 0.94, 0.87))


def build(folder, maps, frames, fps):
    """A new stage with the furnished room; the caller adds what moves and saves it."""
    desk = Desk(folder, frames, fps)
    finishes(desk, maps)
    for add in (add_table, add_tools, add_riser, add_wall, add_room, add_lights):
        add(desk)
    return desk
