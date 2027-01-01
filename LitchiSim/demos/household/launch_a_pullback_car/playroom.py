"""The children's activity table around the recorded action: materials, furniture, toys and window light.

Everything here is render-only and rests on the table or the wall, clear of the space swept by the car and the robot.
"""

import numpy as np

from litchisim.render.ovrtx.film import area_light, look_at, new_stage, omni_surface, write_mesh
from litchisim.render.ovrtx.solids import Part, lathe, merge, rounded_box

from . import finishes

WALL_Y = 0.598                                      # front face of the recorded study wall
SUN, SKY, WINDOW_SHIFT = 2.6e7, 5200, (0.17, 0.10)    # light strengths, and the pane that lights the track
SHELF_X, SHELF_Y, SHELF_TOP = (0.275, 0.865), (0.385, 0.585), 0.178
RED, BLUE, YELLOW, GREEN = (0.50, 0.030, 0.022), (0.020, 0.090, 0.34), (0.70, 0.36, 0.025), (0.045, 0.25, 0.075)


def turn(degrees):
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


class Room:
    """Stage, materials and lights of one film; props of one material are merged into one mesh."""

    def __init__(self, folder, frames, fps):
        (folder / "maps").mkdir(parents=True, exist_ok=True)
        self.folder = folder
        self.stage = new_stage(folder / "stage.usdc", frames=frames, fps=fps)
        self.lights = new_stage(folder / "lights.usda", fps=fps)
        self.materials, self.tiles, self.parts = {}, {}, {}

    def finish(self, name, tile=1.0, maps=None, **inputs):
        """A material; ``maps`` are files under the stage folder and are referenced relative to it."""
        inputs |= {key: path.relative_to(self.folder) for key, path in (maps or {}).items()}
        self.materials[name] = omni_surface(self.stage, f"/World/Looks/{name}", **inputs)
        self.tiles[name] = tile

    def add(self, material, *parts):
        self.parts.setdefault(material, []).extend(parts)

    def write(self, path, material, part):
        write_mesh(self.stage, path, *part, self.materials[material], tile=self.tiles[material])

    def light(self, name, *args, **kwargs):
        area_light(self.lights, f"/World/Lights/{name}", *args, **kwargs)

    def save(self):
        for material, parts in self.parts.items():
            self.write(f"/World/Playroom/{material}", material, merge(parts))
        self.stage.GetRootLayer().Save()
        self.lights.GetRootLayer().Save()


def define_finishes(room):
    maps = room.folder / "maps"
    f = finishes
    room.finish("table", (f.TABLE_X[1] - f.TABLE_X[0], f.TABLE_Y[1] - f.TABLE_Y[0]), f.table(maps),
                specular_reflection_weight=0.8)
    room.finish("wall", 0.6, f.wall(maps, "wall", 40, (0.60, 0.545, 0.44)))
    room.finish("wainscot", 0.6, f.wall(maps, "wainscot", 41, (0.155, 0.285, 0.275), groove=0.06))
    room.finish("beech", 0.4, f.wood(maps, "beech", 62, (1.0, 1.0, 1.0)), round_edges_radius=0.0004)
    room.finish("letters", 1.0, f.letters(maps), specular_reflection_roughness=0.42)
    room.finish("drawings", (0.42, 0.146), f.drawings(maps), specular_reflection_roughness=0.75, specular_reflection_weight=0.3)
    room.finish("page", diffuse_reflection_color=(0.70, 0.66, 0.56), specular_reflection_roughness=0.8)
    room.finish("tape", diffuse_reflection_color=(0.66, 0.55, 0.30), specular_reflection_roughness=0.5)
    room.finish("card", diffuse_reflection_color=(0.115, 0.080, 0.050), specular_reflection_roughness=0.8)
    for name, colour in (("red", RED), ("blue", BLUE), ("yellow", YELLOW), ("green", GREEN)):
        room.finish(f"{name}_plastic", diffuse_reflection_color=colour, specular_reflection_roughness=0.24)
        room.finish(f"{name}_wax", diffuse_reflection_color=np.multiply(colour, 0.85), specular_reflection_roughness=0.46,
                    subsurface_weight=0.0)
        room.finish(f"{name}_cloth", diffuse_reflection_color=np.multiply(colour, 0.75) + 0.02, specular_reflection_roughness=0.7)
    room.finish("tin", diffuse_reflection_color=(0.72, 0.72, 0.70), metalness=1.0, specular_reflection_roughness=0.28)


def block(room, letters, x, y, z, degrees, size=0.034):
    """A printed cube: letters for its left, right, front, back, bottom and top faces."""
    part = rounded_box((size,) * 3, radius=0.0022, steps=3)
    corners = len(part.v) // 6
    uv = np.empty((len(part.v), 2))
    for face, (across, up, sign) in enumerate(((1, 2, -1), (1, 2, 1), (0, 2, 1), (0, 2, -1), (0, 1, -1), (0, 1, 1))):
        rows = np.s_[face * corners:(face + 1) * corners]
        cell = "ABC7RDOGPL3SEKTN".index(letters[face])
        uv[rows] = (np.c_[sign * part.v[rows, across], part.v[rows, up]] / size + 0.5 + [cell % 4, 3 - cell // 4]) / 4
    room.add("letters", part._replace(uv=uv).moved((x, y, z + size / 2), turn(degrees)))


def crayon(room, colour, position, heading, length=0.076, pitch=0.0):
    """A used crayon: a worn tip, a paper sleeve and two dark bands. It lies along ``heading`` or stands at ``pitch``."""
    r = 0.0041
    wax = lathe([(0, 0), (r, 0.0004), (r, length - 0.011), (0.0021, length - 0.0015), (0.0012, length), (0, length + 0.0002)], 28)
    sleeve = lathe([(r + 0.0002, 0.007), (r + 0.0002, length - 0.017)], 28)
    bands = [lathe([(r + 0.0003, z), (r + 0.0003, z + 0.0026)], 28) for z in (0.010, length - 0.0225)]
    a, b = np.radians(heading), np.radians(pitch)
    axis = np.array([np.cos(a) * np.cos(b), np.sin(a) * np.cos(b), np.sin(b)])
    side = np.array([-np.sin(a), np.cos(a), 0])
    pose = np.column_stack([np.cross(side, axis), side, axis])
    for name, part in ((f"{colour}_wax", wax), (f"{colour}_cloth", sleeve), ("card", merge(bands))):
        room.add(name, part.moved(np.add(position, (0, 0, 0 if pitch else r + 0.0003)), pose))


def sheet(room, half, centre, rotation, size=(0.210, 0.146)):
    """One drawing: a paper rectangle whose print is the left or right half of the drawings map."""
    x, y = np.meshgrid(np.linspace(-0.5, 0.5, 2) * size[0], np.linspace(-0.5, 0.5, 2) * size[1])
    uv = np.c_[x.ravel() + size[0] * (half + 0.5), y.ravel() + size[1] / 2]
    room.add("drawings", Part(np.c_[x.ravel(), y.ravel(), np.zeros(4)], np.array([[0, 1, 3], [0, 3, 2]]),
                              np.tile([0.0, 0, 1], (4, 1)), uv).moved(centre, rotation))


def add_wall(room):
    """Boarded wainscot, a rail and two taped drawings, all fixed to the recorded wall."""
    panel = rounded_box((3.2, 0.003, 0.152), radius=0.0005)
    room.add("wainscot", panel._replace(uv=panel.v[:, [0, 2]]).moved((0, WALL_Y - 0.0015, 0.076)))
    room.add("beech", rounded_box((3.2, 0.007, 0.016), (0, WALL_Y - 0.0035, 0.160), 0.002))
    upright = np.column_stack([(1, 0, 0), (0, 0, 1), (0, -1, 0)])
    for half, x, z, degrees in ((0, -0.095, 0.262, 2), (1, 0.150, 0.257, -3)):
        room_turn = upright @ turn(degrees)
        sheet(room, half, (x, WALL_Y - 0.0012, z), room_turn)
        for side in (-1, 1):
            corner = np.array([x, WALL_Y - 0.0016, z]) + room_turn @ (side * 0.096, 0.066, 0)
            room.add("tape", rounded_box((0.034, 0.012, 0.0003), radius=0.0001).moved(corner, room_turn @ turn(-side * 42)))


def book(room, colour, x, y, z, thick, tall, deep, lean=0.0):
    """A standing hardback with its spine towards the camera."""
    c, s = np.cos(np.radians(lean)), np.sin(np.radians(lean))
    pose = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    cover = [rounded_box((0.0024, deep, tall), (side * (thick / 2 - 0.0012), deep / 2, tall / 2), 0.0008) for side in (-1, 1)]
    cover.append(rounded_box((thick, 0.0026, tall), (0, 0.0013, tall / 2), 0.0012))
    label = rounded_box((thick * 0.62, 0.0006, tall * 0.34), (0, -0.0002, tall * 0.62), 0.0002)
    pages = rounded_box((thick - 0.0052, deep - 0.006, tall - 0.006), (0, deep / 2 + 0.0005, tall / 2), 0.0004)
    for name, part in ((f"{colour}_cloth", merge(cover)), ("page", merge([pages, label]))):
        room.add(name, part.moved((x, y, z), pose))


def add_shelf(room):
    """A low open shelf on the table with bins, blocks and books, and toys on top."""
    (left, right), (front, back) = SHELF_X, SHELF_Y
    wide, deep, board = right - left, back - front, 0.012
    middle, depth = (left + right) / 2, (front + back) / 2
    for z in (board / 2, SHELF_TOP - board / 2):
        room.add("beech", rounded_box((wide, deep, board), (middle, depth, z), 0.0016))
    uprights = np.linspace(left + board / 2, right - board / 2, 4)
    for x in uprights:
        side = rounded_box((SHELF_TOP - 2 * board, deep - 0.002, board), radius=0.0012)
        lift = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]])
        room.add("beech", side.moved((x, depth, SHELF_TOP / 2), lift))
    room.add("page", rounded_box((wide - 0.004, 0.004, SHELF_TOP - 0.004), (middle, back + 0.002, SHELF_TOP / 2), 0.0008))

    # First bay: a yellow bin of loose bricks.
    x0, x1 = uprights[0] + board / 2, uprights[1] - board / 2
    centre, z = (x0 + x1) / 2, board
    bin_wide, bin_deep, bin_tall, wall = x1 - x0 - 0.020, deep - 0.040, 0.078, 0.003
    y0 = front + 0.012
    room.add("yellow_plastic", rounded_box((bin_wide, bin_deep, wall), (centre, y0 + bin_deep / 2, z + wall / 2), 0.001),
             *(rounded_box((bin_wide, wall, bin_tall), (centre, y, z + bin_tall / 2), 0.0014) for y in (y0, y0 + bin_deep)),
             *(rounded_box((wall, bin_deep, bin_tall), (centre + s * bin_wide / 2, y0 + bin_deep / 2, z + bin_tall / 2), 0.0014) for s in (-1, 1)),
             rounded_box((bin_wide + 0.008, 0.008, 0.006), (centre, y0 - 0.002, z + bin_tall), 0.0025))
    rng = np.random.default_rng(71)
    for k in range(26):
        at = centre + rng.uniform(-0.40, 0.40) * bin_wide, y0 + rng.uniform(0.14, 0.86) * bin_deep, z + bin_tall + rng.uniform(-0.022, 0.008)
        q, _ = np.linalg.qr(rng.standard_normal((3, 3)))
        name = ("red", "blue", "green", "yellow")[k % 4]
        room.add(f"{name}_plastic", rounded_box((0.032, 0.016, 0.012), radius=0.0012).moved(at, q * np.sign(np.linalg.det(q))))

    # Second bay: picture books, the last one leaning on its neighbours.
    x = uprights[1] + board / 2 + 0.004
    for colour, thick, tall in (("red", 0.016, 0.134), ("green", 0.012, 0.142), ("blue", 0.020, 0.126), ("yellow", 0.011, 0.138),
                                ("red", 0.013, 0.120), ("blue", 0.015, 0.140), ("green", 0.018, 0.128)):
        book(room, colour, x + thick / 2, front + 0.018, board, thick, tall, 0.120)
        x += thick + 0.0008
    book(room, "yellow", x + 0.012, front + 0.018, board + 0.0008, 0.012, 0.130, 0.120, -7)

    # Third bay: a blue bin.
    centre = (uprights[2] + uprights[3]) / 2
    room.add("blue_plastic", rounded_box((x1 - x0 - 0.020, deep - 0.04, 0.090), (centre, depth, board + 0.045), 0.006))

    # On top: ring stacker, tin of crayons and two flat books.
    x, y, z = left + 0.075, front + 0.082, SHELF_TOP
    room.add("beech", lathe([(0, 0), (0.040, 0), (0.042, 0.002), (0.042, 0.009), (0.040, 0.011), (0, 0.011)], 72).moved((x, y, z)))
    height = z + 0.011
    for colour, radius in (("blue", 0.0385), ("green", 0.0345), ("yellow", 0.0305), ("red", 0.0265)):
        a = np.linspace(-np.pi, np.pi, 29)
        ring = np.c_[radius - 0.0095 + 0.0095 * np.cos(a), 0.0085 + 0.0085 * np.sin(a)]
        room.add(f"{colour}_plastic", lathe(ring, 72).moved((x, y, height)))
        height += 0.017
    room.add("beech", lathe([(0, 0), (0.006, 0), (0.006, 0.078), (0.010, 0.082), (0.012, 0.090), (0.008, 0.099), (0, 0.101)], 40, 70).moved((x, y, z + 0.010)))
    x, y = left + 0.190, front + 0.060
    room.add("tin", lathe([(0, 0.001), (0.026, 0.001), (0.027, 0.002), (0.027, 0.058), (0.0278, 0.059), (0.0278, 0.0605), (0.0262, 0.0605),
                           (0.0262, 0.003), (0, 0.003)], 72).moved((x, y, z)))
    for k, colour in enumerate(("red", "yellow", "blue", "green", "blue", "red")):
        a = 2 * np.pi * k / 6 + 0.3
        foot = x - 0.006 * np.cos(a), y - 0.006 * np.sin(a), z + 0.0035
        crayon(room, colour, foot, np.degrees(a), 0.078 - 0.004 * (k % 3), 76)
    for k, (colour, degrees) in enumerate((("green", 4), ("red", -5))):
        flat = np.column_stack([(0, 0, 1), (0, 1, 0), (-1, 0, 0)])
        rotation = turn(degrees) @ flat
        cover = merge([rounded_box((0.0022, 0.130, 0.170), (s * 0.0068, 0, 0), 0.0007) for s in (-1, 1)]
                      + [rounded_box((0.0158, 0.0024, 0.170), (0, -0.065, 0), 0.001)])
        at = left + 0.330, front + 0.095, SHELF_TOP + 0.0079 + 0.0160 * k
        room.add(f"{colour}_cloth", cover.moved(at, rotation))
        room.add("page", rounded_box((0.0112, 0.124, 0.164), (0, 0.001, 0), 0.0003).moved(at, rotation))


def add_table_toys(room):
    """Letter blocks, a drawing and stray crayons on the table."""
    block(room, "KTOCEA", 0.176, 0.352, 0, 17)
    block(room, "GBRLNS", 0.216, 0.360, 0, -9)
    block(room, "E3CPAT", 0.195, 0.355, 0.034, 5)
    sheet(room, 1, (0.365, 0.196, 0.0003), turn(-11))
    crayon(room, "blue", (0.268, 0.137, 0.0002), 24, 0.070)
    crayon(room, "yellow", (0.300, 0.296, 0), -32, 0.074)
    crayon(room, "red", (0.300, -0.182, 0), 158, 0.058)
    crayon(room, "green", (-0.250, -0.196, 0), 21, 0.072)


def add_lights(room):
    """Low sun through a paned window on the right, with the sky in its panes; a warm lamp behind rims the hand and car."""
    sun, aim = np.array([2.35, -1.75, 1.85]), np.array([0.07, 0.10, 0.03])
    view = look_at(sun, aim)[:3, :3]
    centre = sun + 0.46 * (aim - sun) + view @ (WINDOW_SHIFT[0], WINDOW_SHIFT[1], 0)
    wide, tall, bar, border = 0.32, 0.36, 0.030, 0.9
    room.light("Sun", 0.028, sun, aim, SUN, (1.0, 0.89, 0.74))
    for i in (-1, 1):
        for k in (-1, 1):
            eye = centre + view @ (i * (wide + bar) / 2, k * (tall + bar) / 2, 0)
            room.light(f"Pane{(i + 1) // 2}{(k + 1) // 2}", (wide, tall), eye, eye - view[:, 2], SKY, (0.88, 0.95, 1.0))
    frame = [((2 * wide + bar, bar), (0, 0)), ((bar, 2 * tall + bar), (0, 0))]
    frame += [((border, 3), (side * (wide + (bar + border) / 2), 0)) for side in (-1, 1)]
    frame += [((2 * wide + bar, border), (0, side * (tall + (bar + border) / 2))) for side in (-1, 1)]
    for (w, h), (x, y) in frame:
        room.add("card", rounded_box((w, h, 0.004), radius=0.001).moved(centre + view @ (x, y, 0.01), view))
    room.light("Lamp", (0.50, 0.22), (0.62, 0.56, 1.02), (0.02, 0.0, 0.04), 4200, (1.0, 0.86, 0.70))
    room.light("Bounce", (1.8, 1.2), (-1.5, -1.7, 1.1), (0, 0, 0.1), 130, (0.97, 0.97, 1.0))
    from pxr import Sdf, UsdLux

    dome = UsdLux.DomeLight.Define(room.lights, "/World/Lights/Room")
    dome.CreateTextureFileAttr(Sdf.AssetPath(finishes.room_light(room.folder / "maps").relative_to(room.folder).as_posix()))
    dome.CreateTextureFormatAttr(UsdLux.Tokens.latlong)
    dome.CreateIntensityAttr(170.0)


def build(folder, frames, fps) -> Room:
    room = Room(folder, frames, fps)
    define_finishes(room)
    for part in (add_wall, add_shelf, add_table_toys, add_lights):
        part(room)
    return room
