"""Build the render-only kitchen of ``laboratory/trash_bag`` (``kitchen.usdc`` beside this file).

    python data/runtime/trash_bag/set/build_set.py

The bin and both arms stand on the floor (z = 0.87 in the shot's frame), each arm on a steel plate that fills the 30 mm
under its flange. The wood, plaster and garden sky are the Poly Haven (CC0) files of ``data/runtime/sets/home_rooms``;
build_textures.py draws the rest. Deterministic.
"""
from __future__ import annotations

from collections import defaultdict
from itertools import product
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation

from litchisim.render.ovrtx.film import area_light, write_mesh
from litchisim.render.ovrtx.solids import Part, grid_faces, merge, rounded_box, tube, unit

HERE = Path(__file__).resolve().parent
E = "/Environment"
FLOOR = 0.87
FRONT, WALL = 0.46, 1.07                             # the cabinet fronts and the wall behind them [y]
TOP = FLOOR + 0.90                                   # the worktop's upper face
XL, XR, YF, CEIL = -2.15, 2.45, -3.2, FLOOR + 2.55
WINDOW = (-1.02, 0.12, FLOOR + 1.14, FLOOR + 2.16)   # over the sink: x and z ranges
DOOR = (-1.75, -0.35, FLOOR + 0.06, FLOOR + 2.10)    # glazed door in the left wall: y and z ranges
BASES = ((-0.49, 0.045, 1.0), (0.49, 0.045, -1.0))   # the arms' flanges and which way each faces


def room_maps(name):
    base = f"../../sets/home_rooms/textures/{name}/{name}"
    return dict(diff=f"{base}_diff_2k.jpg", rough=f"{base}_rough_2k.jpg", nor=f"{base}_nor_gl_2k.jpg")


TERRY = "../../textiles/terry_hand_towel/loop_pile"
MATERIALS = {
    "floor_oak": dict(maps=room_maps("wood_floor"), tile=(1.5, 1.5), normal=0.8, rough_scale=0.82, tint=(1.16, 1.17, 1.16)),
    "wall_plaster": dict(maps=room_maps("painted_plaster_wall"), tile=(2.0, 2.0), normal=0.25, tint=(1.45, 1.42, 1.36)),
    "cabinet_green": dict(color=(0.138, 0.184, 0.143), tile=(0.9, 0.9), normal=0.9,
                          maps=dict(rough="./textures/paint_rough.png", nor="./textures/paint_normal.png")),
    "carcass": dict(color=(0.012, 0.014, 0.013), roughness=0.8),
    "worktop_oak": dict(maps=room_maps("oak_veneer_01"), tile=(0.8, 0.8), normal=0.5, rough_scale=0.8),
    "tile": dict(color=(0.76, 0.75, 0.71), roughness=0.16),
    "grout": dict(color=(0.42, 0.41, 0.385), roughness=0.9),
    "trim_white": dict(color=(0.80, 0.79, 0.76), roughness=0.38),
    "handle_steel": dict(color=(0.62, 0.60, 0.56), roughness=0.30, metallic=1.0),
    "tap_chrome": dict(color=(0.70, 0.70, 0.70), roughness=0.12, metallic=1.0),
    "mount_plate": dict(color=(0.055, 0.057, 0.06), roughness=0.42, metallic=0.75),
    "bolt": dict(color=(0.45, 0.45, 0.44), roughness=0.34, metallic=1.0),
    "cable": dict(color=(0.012, 0.012, 0.013), roughness=0.55),
    "stoneware": dict(color=(0.60, 0.56, 0.49), roughness=0.34),
    "board_walnut": dict(maps=room_maps("walnut_veneer"), tile=(0.5, 0.5), normal=0.6),
    "utensil": dict(color=(0.50, 0.33, 0.18), roughness=0.6),
    "towel": dict(maps=dict(diff=f"{TERRY}.jpg", nor=f"{TERRY}_normal_gl.jpg"), tile=(0.24, 0.432), roughness=0.95),
    "roll_film": dict(color=(0.80, 0.81, 0.81), roughness=0.30),
    "bag_box": dict(maps=dict(diff="./textures/box_albedo.png"), roughness=0.45),
    "soap_bottle": dict(color=(0.20, 0.10, 0.03), roughness=0.12),
    "socket": dict(color=(0.74, 0.73, 0.70), roughness=0.30),
    "socket_hole": dict(color=(0.02, 0.02, 0.02), roughness=0.7),
}


def preview_surface(stage, name, color=None, roughness=0.5, metallic=0.0, *, maps=None, tile=(1.0, 1.0), normal=1.0,
                    rough_scale=1.0, tint=(1.0, 1.0, 1.0)):
    """A UsdPreviewSurface with optional diff, rough and nor maps; one tile covers ``tile`` metres."""
    f, base, maps = Sdf.ValueTypeNames, f"{E}/Looks/{name}", maps or {}
    material = UsdShade.Material.Define(stage, base)

    def node(label, kind, **inputs):
        shader = UsdShade.Shader.Define(stage, f"{base}/{label}")
        shader.CreateIdAttr(kind)
        for key, (type_name, value) in inputs.items():
            port = shader.CreateInput(key, type_name)
            if isinstance(value, UsdShade.Output):
                port.ConnectToSource(value)
            else:
                port.Set(value)
        return shader

    def texture(label, space, output, type_name, scale, bias=(0.0, 0.0, 0.0, 0.0)):
        return node(label, "UsdUVTexture", file=(f.Asset, maps[label]), st=(f.Float2, st), wrapS=(f.Token, "repeat"),
                    wrapT=(f.Token, "repeat"), sourceColorSpace=(f.Token, space), scale=(f.Float4, Gf.Vec4f(*scale)),
                    bias=(f.Float4, Gf.Vec4f(*bias))).CreateOutput(output, type_name)

    if maps:
        metres = node("st", "UsdPrimvarReader_float2", varname=(f.Token, "st")).CreateOutput("result", f.Float2)
        place = {"in": (f.Float2, metres), "scale": (f.Float2, Gf.Vec2f(1 / tile[0], 1 / tile[1]))}
        st = node("place", "UsdTransform2d", **place).CreateOutput("result", f.Float2)
    inputs = dict(metallic=(f.Float, metallic))
    inputs["diffuseColor"] = f.Color3f, (
        texture("diff", "sRGB", "rgb", f.Float3, (*tint, 1)) if "diff" in maps else Gf.Vec3f(*color))
    inputs["roughness"] = f.Float, (
        texture("rough", "raw", "r", f.Float, (*[rough_scale] * 3, 1)) if "rough" in maps else roughness)
    if "nor" in maps:
        k = normal
        inputs["normal"] = f.Normal3f, texture("nor", "raw", "rgb", f.Float3, (2 * k, 2 * k, 2, 1), (-k, -k, -1, 0))
    surface = node("Surface", "UsdPreviewSurface", **inputs)
    material.CreateSurfaceOutput().ConnectToSource(surface.ConnectableAPI(), "surface")


def sheet(grid, uv=None) -> Part:
    """A smooth surface through a (rows, columns, 3) grid."""
    n = unit(np.cross(np.gradient(grid, axis=0), np.gradient(grid, axis=1)))
    uv = np.zeros((*grid.shape[:2], 2)) if uv is None else uv
    return Part(grid.reshape(-1, 3), grid_faces(*grid.shape[:2])[:, ::-1], n.reshape(-1, 3), uv.reshape(-1, 2))


def turned(profile, centre, sections=48) -> Part:
    """Revolve (radius, z) rows around z, shaded smooth over every corner of the outline."""
    r, z = np.asarray(profile, float).T
    t = np.linspace(0, 2 * np.pi, sections + 1)[:, None]
    return sheet(np.stack(np.broadcast_arrays(r * np.cos(t), r * np.sin(t), z), 2) + centre)


def smooth_path(points, n=60):
    """A rounded path through waypoints."""
    points = np.asarray(points, float)
    t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    path = PchipInterpolator(t, points)(np.linspace(0, t[-1], n))
    for _ in range(6):
        path[1:-1] = 0.5 * path[1:-1] + 0.25 * (path[2:] + path[:-2])
    return path


def turn(axes, degrees):
    return Rotation.from_euler(axes, degrees, degrees=True).as_matrix()


class Kitchen:
    """Parts gathered by material; ``write`` draws one mesh for each."""

    def __init__(self):
        self.parts = defaultdict(list)
        self.rng = np.random.default_rng(8)

    def add(self, material, part):
        self.parts[material].append(part)

    def box(self, material, lo, hi, r=0.0015, grain=2, at=(0.0, 0.0, 0.0), rotation=None, whole_map=False):
        """A round-edged box from lo to hi, then turned and moved. The texture's v runs along axis ``grain`` from a random
        offset; ``whole_map`` shows the full image on every face instead."""
        lo, hi = np.asarray(lo, float), np.asarray(hi, float)
        part = rounded_box(hi - lo, (lo + hi) / 2, min(r, 0.225 * (hi - lo).min()), steps=1)
        facing = np.repeat(np.arange(3), len(part.v) // 3)           # the axis each face of the box looks along
        across = np.array([pair[::-1] if pair[0] == grain else pair for pair in ((1, 2), (0, 2), (0, 1))])[facing]
        offset = self.rng.random(2) * 3.0
        uv = np.take_along_axis((part.v - lo) / (hi - lo) if whole_map else part.v, across, 1)
        self.add(material, part._replace(uv=uv if whole_map else uv + offset).moved(at, rotation))

    def write(self, stage):
        for name, parts in self.parts.items():
            write_mesh(stage, f"{E}/Parts/{name}", *merge(parts), UsdShade.Material.Get(stage, f"{E}/Looks/{name}"))


def room(k):
    """Floor, ceiling, walls with the window and the glazed door, skirting."""
    k.box("floor_oak", (XL - 0.1, YF - 0.1, FLOOR - 0.02), (XR + 0.1, WALL + 0.1, FLOOR), grain=1)
    k.box("trim_white", (XL - 0.1, YF - 0.1, CEIL), (XR + 0.1, WALL + 0.1, CEIL + 0.02))
    thick = 0.14
    x0, x1, z0, z1 = WINDOW
    for a, b, c, d in ((XL, FLOOR, x0, CEIL), (x1, FLOOR, XR, CEIL), (x0, FLOOR, x1, z0), (x0, z1, x1, CEIL)):
        k.box("wall_plaster", (a, WALL, b), (c, WALL + thick, d), r=0.0005)
    y0, y1, d0, d1 = DOOR
    for a, b, c, d in ((YF, FLOOR, y0, CEIL), (y1, FLOOR, WALL, CEIL), (y0, d1, y1, CEIL), (y0, FLOOR, y1, d0)):
        k.box("wall_plaster", (XL - thick, a, b), (XL, c, d), r=0.0005)
    k.box("wall_plaster", (XR, YF, FLOOR), (XR + thick, WALL, CEIL), r=0.0005)
    k.box("wall_plaster", (XL, YF - thick, FLOOR), (XR, YF, CEIL), r=0.0005)
    for a, b in ((z0, z0 + 0.055), (z1 - 0.055, z1)):                                     # the window's frame and sill
        k.box("trim_white", (x0, WALL + 0.05, a), (x1, WALL + 0.11, b), r=0.004)
    middle = (x0 + x1) / 2
    for a, b in ((x0, x0 + 0.055), (x1 - 0.055, x1), (middle - 0.035, middle + 0.035)):
        k.box("trim_white", (a, WALL + 0.052, z0), (b, WALL + 0.108, z1), r=0.004)
    k.box("trim_white", (x0 - 0.02, WALL - 0.05, z0 - 0.03), (x1 + 0.02, WALL + 0.05, z0), r=0.005)
    middle = (y0 + y1) / 2
    for a, b in ((y0, y0 + 0.09), (y1 - 0.09, y1), (middle - 0.05, middle + 0.05)):       # the door's frame and bars
        k.box("trim_white", (XL - 0.09, a, d0), (XL - 0.03, b, d1), r=0.004)
    for a, b in ((d0, d0 + 0.12), (d1 - 0.09, d1)):
        k.box("trim_white", (XL - 0.088, y0, a), (XL - 0.032, y1, b), r=0.004)
    for z in np.linspace(d0 + 0.12, d1 - 0.09, 5)[1:-1]:
        k.box("trim_white", (XL - 0.075, y0, z - 0.012), (XL - 0.045, y1, z + 0.012), r=0.003)
    k.box("trim_white", (XL, y1, FLOOR), (XL + 0.016, WALL, FLOOR + 0.10), r=0.004)
    k.box("trim_white", (XL, YF, FLOOR), (XR, YF + 0.016, FLOOR + 0.10), r=0.004)


def shaker_front(k, x0, x1, z0, z1, rail=0.062):
    """Two stiles, two rails and a recessed panel."""
    y, green = FRONT, "cabinet_green"
    k.box(green, (x0, y, z0), (x0 + rail, y + 0.02, z1), r=0.002)
    k.box(green, (x1 - rail, y, z0), (x1, y + 0.02, z1), r=0.002)
    k.box(green, (x0 + rail, y, z1 - rail), (x1 - rail, y + 0.02, z1), r=0.002, grain=0)
    k.box(green, (x0 + rail, y, z0), (x1 - rail, y + 0.02, z0 + rail), r=0.002, grain=0)
    inner = rail - 0.004
    k.box(green, (x0 + inner, y + 0.009, z0 + inner), (x1 - inner, y + 0.018, z1 - inner), r=0.0005)


def handle(k, x, z, vertical=False, length=0.16):
    """A 10 mm bar on two posts."""
    d = np.array([0.0, 0.0, 1.0] if vertical else [1.0, 0.0, 0.0])
    c = np.array([x, FRONT - 0.030, z])
    k.add("handle_steel", tube(c + np.outer([-0.5, -0.17, 0.17, 0.5], d) * length, 0.005))
    for s in (-1, 1):
        post = c + s * d * (length / 2 - 0.018)
        k.add("handle_steel", tube(post + np.outer([0, 0.015, 0.031], [0, 1, 0]), 0.0042))


def cabinets(k):
    """A run of 0.6 m base units with slightly uneven gaps, the plinth and the worktop."""
    z0, z1 = FLOOR + 0.105, TOP - 0.045
    k.box("carcass", (XL, FRONT + 0.022, FLOOR + 0.10), (XR, WALL, TOP - 0.04))
    k.box("cabinet_green", (XL, FRONT + 0.062, FLOOR + 0.004), (XR, FRONT + 0.078, FLOOR + 0.104), grain=0)
    k.box("worktop_oak", (XL, FRONT - 0.022, TOP - 0.038), (XR, WALL, TOP), r=0.003, grain=0)
    jitter = k.rng.normal(0, 0.0006, (20, 2))
    for i, x in enumerate(np.arange(-2.02, 2.46, 0.60)):
        a, b = x + 0.0018 + jitter[i, 0], min(x + 0.60, XR) - 0.0018 + jitter[i, 1]
        if i % 4 == 1:                                         # a stack of three drawers
            cuts = [z0, z0 + 0.285, z0 + 0.57, z1]
            for lo, hi in zip(cuts, cuts[1:]):
                shaker_front(k, a, b, lo + 0.0018, hi - 0.0018)
                handle(k, (a + b) / 2, hi - 0.031)
        else:                                                  # a drawer over a door
            cut = z1 - 0.150 + jitter[i, 0]
            shaker_front(k, a, b, cut + 0.0018, z1, rail=0.040)
            handle(k, (a + b) / 2, (cut + z1) / 2)
            shaker_front(k, a, b, z0, cut - 0.0018)
            handle(k, b - 0.031 if i % 2 else a + 0.031, cut - 0.14, vertical=True)


def wall_tiles(k):
    """65 x 200 mm tiles in running bond, each a little out of true."""
    x0, x1, sill = WINDOW[0] - 0.02, WINDOW[1] + 0.02, WINDOW[2] - 0.032
    k.box("grout", (XL, WALL - 0.006, TOP), (XR, WALL, sill))
    k.box("grout", (x1, WALL - 0.006, sill), (XR, WALL, TOP + 0.62))
    k.box("grout", (XL, WALL - 0.006, sill), (x0, WALL, TOP + 0.62))
    height, width, gap = 0.065, 0.200, 0.003
    for row in range(9):
        z = TOP + 0.002 + row * (height + gap)
        for column in range(-1, 24):
            x = XL + (column + 0.5 * (row % 2)) * (width + gap)
            if x < XL or (z + height > sill and x + width > x0 and x < x1):
                continue
            right = min(x + width, XR)
            half = np.array([right - x, 0.009, height]) / 2
            k.box("tile", -half, half, r=0.003, rotation=turn("xz", k.rng.normal(0, 0.45, 2)),
                  at=((x + right) / 2, WALL - 0.0085, z + height / 2))


def worktop(k):
    """The tap, soap, a leaning board, a crock of utensils and a socket."""
    tap = np.array([-0.45, WALL - 0.10, TOP])
    k.add("tap_chrome", turned([(0.026, 0), (0.026, 0.006), (0.016, 0.012), (0.015, 0.06), (0.011, 0.065)], tap, 32))
    spout = [(0, 0, 0.05), (0, 0, 0.30), (0, -0.05, 0.37), (0, -0.14, 0.37), (0, -0.19, 0.30), (0, -0.19, 0.25)]
    k.add("tap_chrome", tube(smooth_path(tap + spout), 0.010, 20))
    k.add("tap_chrome", tube(tap + [(0.015, 0, 0.04), (0.045, 0, 0.045), (0.085, 0, 0.055)], 0.005))
    soap = np.array([-0.22, WALL - 0.11, TOP])
    k.add("soap_bottle", turned([(0, 0.001), (0.030, 0.001), (0.032, 0.006), (0.032, 0.115), (0.026, 0.135), (0.012, 0.145),
                                 (0.012, 0.160)], soap, 36))
    pump = [(0, 0, 0.155), (0, 0, 0.20), (-0.015, -0.02, 0.205), (-0.03, -0.04, 0.20)]
    k.add("cable", tube(smooth_path(soap + pump, 24), 0.0045))
    k.box("board_walnut", (-0.14, -0.011, 0.0), (0.14, 0.011, 0.40), r=0.006, rotation=turn("x", -9.0),
          at=(0.60, WALL - 0.088, TOP + 0.003))
    crock = np.array([0.93, WALL - 0.16, TOP])
    k.add("stoneware", turned([(0, 0.002), (0.052, 0.002), (0.056, 0.010), (0.058, 0.13), (0.060, 0.15), (0.057, 0.152),
                               (0.052, 0.145), (0.051, 0.02), (0, 0.018)], crock))
    for dx, dy, tilt, length in ((0.02, 0.0, 9, 0.30), (-0.018, 0.012, -11, 0.28), (0.0, -0.02, 4, 0.33)):
        base, lean = crock + [dx * 0.4, dy * 0.4, 0.02], turn("y", tilt)
        k.add("utensil", tube(base + np.outer([0, 0.5, 1], lean[:, 2]) * length, 0.0055))
        k.box("utensil", (-0.022, -0.004, 0), (0.022, 0.004, 0.065), r=0.0035, rotation=lean,
              at=base + lean[:, 2] * (length - 0.01))
    x, z = 0.36, TOP + 0.22
    k.box("socket", (x - 0.043, WALL - 0.024, z - 0.043), (x + 0.043, WALL - 0.0125, z + 0.043), r=0.005)
    k.box("socket_hole", (x - 0.019, WALL - 0.0245, z - 0.019), (x + 0.019, WALL - 0.0235, z + 0.019), r=0.0004)


def towel(k, x, z):
    """A hand towel folded over a drawer bar in soft folds; s runs from the front hem over the bar to the back one."""
    width, drop, over = 0.23, 0.36, 0.0115
    a, s = np.meshgrid(np.linspace(0, 1, 60), np.linspace(-1, 1, 81), indexing="ij")
    front = s < 0
    length = np.abs(s) * np.where(front, drop, drop * 0.82)
    hang = np.minimum(length / 0.10, 1.0)
    wave = hang * (0.0065 * np.sin(2 * np.pi * 2.3 * a + 0.5) + 0.0035 * np.sin(2 * np.pi * 5.1 * a + 1.7))
    angle, on_bar = length / 0.0075, length < over
    depth = np.where(front, -1, 1) * 0.0075 * np.where(on_bar, np.sin(angle), 1.0)
    grid = np.stack([x + (a - 0.5) * width * (1 - 0.05 * hang * length / drop),
                     FRONT - 0.030 + depth + np.where(front, wave - 0.004, np.minimum(wave, 0.002)),
                     z + np.where(on_bar, 0.0075 * np.cos(angle), over - length)], 2)
    k.add("towel", sheet(grid, np.stack([a * 0.24, (s + 1) / 2 * 0.432], 2)))


def arm_mounts(k):
    """The arms' bolted plates and their cables, and the bin's foot ring."""
    for x, y, side in BASES:
        lo, hi = sorted((x - side * 0.185, x + side * 0.105))
        k.box("mount_plate", (lo, y - 0.125, FLOOR), (hi, y + 0.125, FLOOR + 0.030), r=0.002)
        for px, py in product((lo + 0.018, hi - 0.018), (y - 0.107, y + 0.107)):
            k.add("bolt", turned([(0.0032, 0.0302), (0.0034, 0.0362), (0.0068, 0.0368), (0.0072, 0.0358), (0.0072, 0.0300)],
                                 (px, py, FLOOR), 24))
        for j, dy in enumerate((-0.022, 0.018)):
            plug = np.array([x - side * 0.084, y + dy, FLOOR + 0.075 + 0.012 * j])
            on_floor = [(plug[0] - side * reach, depth, FLOOR + 0.0042) for reach, depth in (
                (0.27, y + 0.16 + 0.05 * j), (0.48, FRONT - 0.05 + 0.04 * j), (1.2, FRONT + 0.005 + 0.03 * j))]
            k.add("cable", tube(smooth_path([plug, plug + [-side * 0.10, 0, 0.002],
                                            plug + [-side * 0.17, 0.02, -0.066 - 0.012 * j], *on_floor], 120), 0.0042, 12))
    k.add("cable", turned([(0.100, 0.0002), (0.1092, 0.0002), (0.1106, 0.0020), (0.1114, 0.0120), (0.1104, 0.0145),
                           (0.1076, 0.0150)], (0.0, -0.12, FLOOR), 96))


def bags_and_bowl(k):
    """Along the plinth, behind the arms' reach: the box the bags came in, a roll of them and the cat's bowl."""
    k.box("bag_box", (-0.125, -0.036, 0.0), (0.125, 0.036, 0.118), r=0.0012, whole_map=True, rotation=turn("z", -7.0),
          at=(0.185, FRONT - 0.052, FLOOR))
    k.add("tap_chrome", turned([(0.0, 0.004), (0.060, 0.004), (0.066, 0.010), (0.074, 0.044), (0.0775, 0.046), (0.0785, 0.043),
                                (0.083, 0.012), (0.084, 0.002), (0.080, 0.0004)], (-0.335, FRONT - 0.080, FLOOR), 72))

    def unroll(x, y, z):
        grid = np.stack(np.broadcast_arrays(x, y, z), 2)
        k.add("roll_film", sheet(grid @ turn("z", 14.0).T + [0.43, FRONT - 0.075, FLOOR]))

    r, x = 0.031, np.linspace(-0.1075, 0.1075, 18)[:, None]
    t = np.linspace(0, 2 * np.pi, 73)
    radius = r + 0.0007 * np.sin(5 * t) * np.linspace(0.2, 1, 18)[:, None]
    unroll(x, radius * np.cos(t), r + radius * np.sin(t))
    q = np.linspace(0, 0.085, 30)                              # the next bag's edge hangs loose
    unroll(x, -0.006 - q, 0.0012 + 0.010 * (q / 0.085) ** 2 * (0.6 + 0.4 * np.sin(40 * x)) + 0.0012 * np.sin(90 * x + 60 * q))
    t = np.linspace(0, 18 * np.pi, 328)[:, None]               # the wound layers seen on the roll's end
    radius = np.linspace(0.009, r, 328)[:, None] + [0.0, 0.0024]
    end = 0.0022 * np.cos(t * 0.37) * np.linspace(1, 0.2, 328)[:, None] - [0.0, 0.0015]
    unroll(-0.1075 - end, radius * np.cos(t), r + radius * np.sin(t))


def lights(stage):
    """The garden sky outside, daylight through the window and the door, low sun through the door, four warm downlights."""
    sky = UsdLux.DomeLight.Define(stage, f"{E}/Sky")
    sky.CreateTextureFileAttr("../../sets/home_rooms/hdri/residential_garden_2k.hdr")
    sky.CreateTextureFormatAttr("latlong")
    sky.CreateIntensityAttr(1850.0)
    UsdGeom.Xformable(sky).AddRotateZOp().Set(60.0)
    day = (0.97, 0.985, 1.0)
    x0, x1, z0, z1 = WINDOW
    eye = np.array([(x0 + x1) / 2, WALL + 0.03, (z0 + z1) / 2])
    area_light(stage, f"{E}/WindowLight", (x1 - x0 - 0.1, z1 - z0 - 0.1), eye, eye - [0, 1, 0], 20000.0, day)
    y0, y1, z0, z1 = DOOR
    eye = np.array([XL - 0.02, (y0 + y1) / 2, (z0 + z1) / 2])
    area_light(stage, f"{E}/DoorLight", (y1 - y0 - 0.2, z1 - z0 - 0.2), eye, eye + [1, 0, 0], 5500.0, day)
    for i, (x, y) in enumerate(((-0.75, -0.55), (0.65, -0.55), (-0.75, -1.9), (0.65, -1.9))):
        area_light(stage, f"{E}/Downlight_{i}", 0.045, (x, y, CEIL - 0.004), (x, y, FLOOR), 60000.0, (1.0, 0.86, 0.70),
                   visible=True)
    sun = UsdLux.DistantLight.Define(stage, f"{E}/Sun")
    sun.CreateIntensityAttr(4500.0)
    sun.CreateAngleAttr(1.1)
    sun.CreateColorAttr(Gf.Vec3f(1.0, 0.90, 0.76))
    aim = Gf.Vec3d(1.0, 0.33, -0.43)                           # in at the door, across the bag, onto the floor and the fronts
    UsdGeom.Xformable(sun).AddTransformOp().Set(Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(0, 0, -1), aim)))


def build(path: Path):
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, E).GetPrim())
    for name, look in MATERIALS.items():
        preview_surface(stage, name, **look)
    kitchen = Kitchen()
    room(kitchen)
    cabinets(kitchen)
    wall_tiles(kitchen)
    worktop(kitchen)
    towel(kitchen, 0.88, TOP - 0.045 - 0.075)
    arm_mounts(kitchen)
    bags_and_bowl(kitchen)
    kitchen.write(stage)
    lights(stage)
    stage.GetRootLayer().Export(str(path))


if __name__ == "__main__":
    build(HERE / "kitchen.usdc")
