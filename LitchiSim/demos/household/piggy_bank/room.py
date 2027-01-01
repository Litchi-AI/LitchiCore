"""Render-only sideboard, panelled wall, props and window light. Nothing here enters the simulation.

Metres, with the desk surface at z = 0. Props keep clear of the recorded sweep of arms, mallet and shards.
"""

import numpy as np
from pxr import Gf, Sdf, UsdGeom, UsdLux

from litchisim.render.ovrtx.film import area_light, new_stage
from litchisim.render.ovrtx.solids import Part, grid_faces, lathe, merge, rounded_box, tube, unit

from .textures import BOARDS, WOOD

WALL = 0.86  # face of the back wall
LEFT, RIGHT = -1.15, 1.45  # ends of the sideboard
FLOOR = -0.80
PAINT = (0.205, 0.250, 0.205)
SUN = np.array([0.62, -0.62, 0.66])  # direction to the sun
TOWARD = np.array([1.0, -1.0, 0.0]) / np.sqrt(2)  # from the pig to the window wall
ACROSS = np.array([-1.0, -1.0, 0.0]) / np.sqrt(2)


def boards(edge):
    """Glued walnut boards along x. The simulated desk ends at ``edge``; one more strip reaches the wall."""
    lines = np.r_[np.linspace(-edge, edge, 11), (edge + WALL) / 2, WALL]
    rng = np.random.default_rng(4)
    parts = []
    for i, (a, b) in enumerate(zip(lines[:-1], lines[1:], strict=True)):
        size = [RIGHT - LEFT, b - a - 2e-4, 0.050]
        part = rounded_box(size, [(LEFT + RIGHT) / 2, (a + b) / 2, -0.025], 0.0003)
        u = part.v[:, 0] + rng.random() * WOOD[0]
        v = (i * 3 % BOARDS + 0.5) * WOOD[1] / BOARDS + part.v[:, 1] - (a + b) / 2
        parts.append(part._replace(uv=np.c_[u, v]))
    return merge(parts)


def panel(x0, x1, z0, z1, y):
    """A raised field inside a stepped frame on the wall."""
    steps = [(0.0, 0.0), (0.004, 0.007), (0.011, 0.007), (0.016, 0.002), (0.045, 0.002), (0.062, 0.009)]
    parts = []
    corners = np.array([[x0, z0], [x1, z0], [x1, z1], [x0, z1]])
    middle = np.sign(np.array([(x0 + x1) / 2, (z0 + z1) / 2]) - corners)

    def ring(inset, depth):
        p = corners + middle * inset
        return np.c_[p[:, 0], np.full(4, y + depth), p[:, 1]]

    for (a, d), (b, e) in zip(steps[:-1], steps[1:], strict=True):
        outer, inner = ring(a, d), ring(b, e)
        for k in range(4):
            v = np.array([outer[k], outer[k - 3], inner[k - 3], inner[k]])
            n = unit(np.cross(v[1] - v[0], v[3] - v[0]))
            parts.append(Part(v, np.array([[0, 1, 2], [0, 2, 3]]), np.tile(n, (4, 1)), v[:, [0, 2]]))
    v = ring(*steps[-1])
    parts.append(Part(v, np.array([[0, 1, 2], [0, 2, 3]]), np.tile([0.0, -1, 0], (4, 1)), v[:, [0, 2]]))
    return merge(parts)


def box(low, high, radius=0.002):
    low, high = np.array(low, float), np.array(high, float)
    return rounded_box(high - low, (low + high) / 2, radius)


def wall(sc):
    top, low = 0.36, 0.045
    sc.finish("paint", base_color=PAINT, roughness=0.42, smudge=0.05, mottle=0.05, mottle_frequency=6.0,
              relief_strength=0.10, relief_frequency=420.0)
    sc.finish("plaster", base_color=(0.36, 0.385, 0.33), roughness=0.75, smudge=0.05, mottle=0.06,
              mottle_frequency=3.0, relief_strength=0.25, relief_frequency=260.0)
    width, stile = 0.44, 0.07
    edges = np.arange(-1.70, 2.7, width)
    parts = [box([-2.6, WALL, top - stile], [3.6, WALL + 0.03, top]), box([-2.6, WALL, FLOOR], [3.6, WALL + 0.03, low])]
    for x in edges:
        parts.append(box([x - stile / 2, WALL, low], [x + stile / 2, WALL + 0.03, top - stile]))
        if x < edges[-1]:
            parts.append(panel(x + stile / 2, x + width - stile / 2, low, top - stile, WALL))
    # Cap rail with a cove below it.
    parts.append(box([-2.6, WALL - 0.022, top], [3.6, WALL + 0.03, top + 0.018], 0.006))
    parts.append(box([-2.6, WALL - 0.010, top - 0.014], [3.6, WALL + 0.03, top + 0.001], 0.004))
    sc.put("/World/Room/panelling", merge(parts), "paint")
    sc.put("/World/Room/plaster", box([-2.6, WALL + 0.008, top], [3.6, WALL + 0.06, 2.0]), "plaster")


def carcass(sc, edge):
    """Doors, plinth and floor carry the top; they matter for bounce light only."""
    sc.look("carcass", diffuse_reflection_color=(0.10, 0.050, 0.026), specular_reflection_roughness=0.45)
    sc.put("/World/Room/carcass", merge([
        box([LEFT + 0.03, -edge + 0.03, FLOOR + 0.08], [RIGHT - 0.03, WALL, -0.0502], 0.003),
        box([LEFT + 0.06, -edge + 0.07, FLOOR], [RIGHT - 0.06, WALL, FLOOR + 0.0801], 0.003),
    ]), "carcass")
    sc.look("floor", diffuse_reflection_color=(0.20, 0.13, 0.08), specular_reflection_roughness=0.5)
    sc.put("/World/Room/floor", box([-4, -4, FLOOR - 0.05], [4, WALL, FLOOR]), "floor")


def books(sc):
    """Three cloth-bound books and a brass bell on the right, resting on the walnut."""
    z = 0.0
    for i, (size, turn, tint) in enumerate((
        ([0.245, 0.170, 0.034], 0.10, (0.052, 0.085, 0.120)),
        ([0.215, 0.150, 0.026], -0.07, (0.270, 0.072, 0.040)),
        ([0.190, 0.130, 0.021], 0.16, (0.330, 0.265, 0.160)),
    )):
        w, d, h = size
        c, s = np.cos(turn), np.sin(turn)
        spin = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        cover = merge([
            box([-w / 2, -d / 2, 0], [w / 2, d / 2, 0.0028], 0.001),
            box([-w / 2, -d / 2, h - 0.0028], [w / 2, d / 2, h], 0.001),
            box([-w / 2, -d / 2, 0], [w / 2, -d / 2 + 0.0035, h], 0.0016),
        ]).moved([0.555, 0.60, z], spin)
        block = box([-w / 2 + 0.004, -d / 2 + 0.003, 0.0025], [w / 2 - 0.004, d / 2 - 0.004, h - 0.0025], 0.0005)
        block = block.moved([0.555, 0.60, z], spin)
        name = f"cloth{i}"
        sc.finish(name, base_color=tint, roughness=0.72, specular=0.5, relief_strength=0.35, relief_frequency=1500.0)
        sc.put(f"/World/Room/book{i}", cover, name)
        sc.put(f"/World/Room/pages{i}", block, "pages", 0.06)
        z += h
    sc.finish("bronze", base_color=(0.62, 0.40, 0.17), roughness=0.27, metalness=1.0, smudge=0.10)
    bell = [(0.0, 0.0), (0.030, 0.0), (0.030, 0.003), (0.026, 0.010), (0.021, 0.030), (0.015, 0.041),
            (0.004, 0.045), (0.004, 0.050), (0.006, 0.054), (0.004, 0.0585), (0.0, 0.060)]
    sc.put("/World/Room/bell", lathe(bell).moved([0.545, 0.595, z]), "bronze")


def notebook(sc):
    """A savings book and pencil at the near right."""
    c, s = np.cos(-0.42), np.sin(-0.42)
    spin = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    at = [0.43, 0.29, 0.0]
    sc.finish("leather", base_color=(0.085, 0.040, 0.022), roughness=0.48, smudge=0.10, relief_strength=0.5,
              relief_frequency=1100.0)
    sc.put("/World/Room/notebook", merge([
        box([-0.055, -0.085, 0], [0.055, 0.085, 0.0018], 0.0008),
        box([-0.055, -0.085, 0.0102], [0.055, 0.085, 0.012], 0.0008),
        box([-0.055, -0.085, 0], [-0.052, 0.085, 0.012], 0.0012),
    ]).moved(at, spin), "leather")
    sheets = box([-0.053, -0.083, 0.0016], [0.0525, 0.083, 0.0104], 0.0004)
    sc.put("/World/Room/sheets", sheets.moved(at, spin), "pages", 0.06)
    path = np.array([[-0.02, -0.075, 0.0157], [0.028, 0.085, 0.0157]]) @ spin.T + at
    sc.finish("lacquer", base_color=(0.42, 0.10, 0.045), roughness=0.22)
    sc.put("/World/Room/pencil", tube(path, 0.0036, 6), "lacquer")


def picture(sc):
    """A small framed landscape leaning on the top rail of the panelling, its lower edge on the walnut."""
    w, h, depth = 0.24, 0.306, 0.018
    lean = np.arcsin(0.055 / h)
    c, s = np.cos(lean), np.sin(lean)
    spin = np.array([[1, 0, 0], [0, c, s], [0, -s, c]])
    b = 0.022
    frame = merge([
        box([-w / 2, 0, 0], [w / 2, depth, b], 0.004), box([-w / 2, 0, h - b], [w / 2, depth, h], 0.004),
        box([-w / 2, 0, 0], [-w / 2 + b, depth, h], 0.004), box([w / 2 - b, 0, 0], [w / 2, depth, h], 0.004),
    ])
    turned = frame.moved(rotation=spin).v
    at = [0.335, WALL - turned[:, 1].max(), -turned[:, 2].min()]
    sc.finish("gilt", base_color=(0.40, 0.25, 0.10), roughness=0.36, metalness=0.85, smudge=0.12)
    sc.put("/World/Room/frame", frame.moved(at, spin), "gilt")
    x, z = np.array([-w / 2 + b, w / 2 - b]), np.array([b, h - b])
    v = np.array([[x[0], 0.010, z[0]], [x[1], 0.010, z[0]], [x[1], 0.010, z[1]], [x[0], 0.010, z[1]]])
    uv = np.array([[0, 0], [1, 0], [1, 1], [0, 1.0]])
    art = Part(v, np.array([[0, 1, 2], [0, 2, 3]]), np.tile([0.0, -1, 0], (4, 1)), uv)
    sc.look("painting", diffuse_reflection_color_image=sc.map("painting_color"), specular_reflection_roughness=0.35)
    sc.put("/World/Room/painting", art.moved(at, spin), "painting")


def stems(sc):
    """Dried branches in a stoneware vase."""
    at = np.array([0.80, 0.70, 0.0])
    profile = [(0, 0), (0.036, 0), (0.040, 0.004), (0.058, 0.055), (0.060, 0.085), (0.044, 0.130), (0.021, 0.158),
               (0.020, 0.176), (0.026, 0.186), (0.024, 0.187), (0.017, 0.176), (0.017, 0.155), (0, 0.14)]
    sc.finish(
        "stoneware", base_color=(0.46, 0.43, 0.37), roughness=0.38, smudge=0.12, mottle=0.16, relief_strength=0.12
    )
    sc.put("/World/Room/vase", lathe(profile, crease=60).moved(at), "stoneware")
    rng = np.random.default_rng(3)
    wood, leaves = [], []
    for k in range(7):
        a, reach = rng.uniform(0, 2 * np.pi), rng.uniform(0.05, 0.15)
        side = np.array([np.cos(a), 0.45 * np.sin(a), 0])
        t = np.linspace(0, 1, 14)[:, None]
        path = at + [0, 0, 0.15] + side * reach * t**1.6 + np.array([0, 0, rng.uniform(0.24, 0.36)]) * t
        wood.append(tube(path, np.linspace(0.0014, 0.0006, 14), 6))
        for j in range(3, 14):
            for sign in (-1, 1):
                size = rng.uniform(0.011, 0.018) * (1.25 - 0.5 * j / 14)
                x = unit(side * sign + rng.normal(0, 0.5, 3) + [0, 0, 0.5])
                y = unit(np.cross(x, rng.normal(size=3)))
                p = np.linspace(0, 2 * np.pi, 11)[:-1]
                v = path[j] + size * ((1 + np.cos(p))[:, None] * x + 0.48 * np.sin(p)[:, None] * y)
                f = np.array([[0, i, i + 1] for i in range(1, 9)])
                leaves.append(Part(v, f, np.tile(np.cross(x, y), (10, 1)), np.zeros((10, 2))))
    sc.finish("twig", base_color=(0.12, 0.075, 0.04), roughness=0.7)
    sc.finish("leaf", base_color=(0.23, 0.235, 0.135), roughness=0.6, mottle=0.25, mottle_frequency=30.0)
    sc.put("/World/Room/twigs", merge(wood), "twig")
    sc.put("/World/Room/leaves", merge(leaves), "leaf")


def lamp(sc):
    """A linen table lamp, plugged into the wall behind the books."""
    x, y = 1.26, 0.58
    base = [(0, 0), (0.062, 0), (0.064, 0.006), (0.058, 0.014), (0.024, 0.026), (0.034, 0.060), (0.048, 0.100),
            (0.040, 0.150), (0.018, 0.182), (0.012, 0.196), (0.009, 0.255), (0, 0.255)]
    sc.finish("celadon", base_color=(0.16, 0.24, 0.22), roughness=0.16, smudge=0.05, mottle=0.15)
    sc.put("/World/Room/lamp", lathe(base, crease=50).moved([x, y, 0]), "celadon")
    angle = np.linspace(0, 2 * np.pi, 73)
    r = np.linspace(0.135, 0.095, 12)[:, None]
    z = np.broadcast_to(np.linspace(0.235, 0.435, 12)[:, None], (12, 73))
    v = np.stack([x + r * np.cos(angle), y + r * np.sin(angle), z], -1)
    n = np.stack(np.broadcast_arrays(np.cos(angle), np.sin(angle), np.full_like(z, 0.2)), -1)
    uv = np.stack(np.broadcast_arrays(angle / np.pi * 3, np.linspace(0, 1, 12)[:, None]), -1)
    sc.look("shade", diffuse_reflection_color_image=sc.map("shade_color"), specular_reflection_weight=0.0)
    shade = Part(v.reshape(-1, 3), grid_faces(12, 73), unit(n).reshape(-1, 3), uv.reshape(-1, 2))
    sc.put("/World/Room/shade", shade, "shade")
    plate = np.array([0.045, 0.0045, 0.045])
    sc.finish("bakelite", base_color=(0.50, 0.46, 0.37), roughness=0.3)
    centre = np.array([0.94, WALL - 0.0045, 0.185])
    sc.put("/World/Room/socket", merge([
        box(centre - plate, centre + plate, 0.002),
        box(centre + [-0.012, -0.028, -0.012], centre + [0.012, -0.004, 0.012], 0.004),
    ]), "bakelite")
    t = np.linspace(0, 1, 40)[:, None]
    p = np.array([centre + [0, -0.028, 0], [0.945, 0.78, 0.0025], [1.16, 0.70, 0.0025], [x + 0.03, y + 0.055, 0.0025]])
    cord = ((1 - t) ** 3 * p[0] + 3 * t * (1 - t) ** 2 * p[1] + 3 * t**2 * (1 - t) * p[2] + t**3 * p[3])
    cord[:, 2] = np.maximum(cord[:, 2], 0.0025)
    sc.finish("cord", base_color=(0.05, 0.035, 0.028), roughness=0.6)
    sc.put("/World/Room/cord", tube(cord, 0.0024, 8), "cord")


def furnish(sc, edge):
    sc.look(
        "walnut",
        diffuse_reflection_color_image=sc.map("walnut_color"),
        specular_reflection_weight=0.9,
        specular_reflection_roughness_image=sc.map("walnut_rough"),
        geometry_normal_image=sc.map("walnut_normal"),
    )
    sc.put("/World/Room/top", boards(edge), "walnut", WOOD)
    sc.look("pages", diffuse_reflection_color_image=sc.map("pages_color"), specular_reflection_weight=0.2)
    carcass(sc, edge)
    wall(sc)
    picture(sc)
    books(sc)
    notebook(sc)
    stems(sc)
    lamp(sc)
    bay(sc)


def window():
    """Lower corner and size of each pane in the window wall, as (across, height) in metres."""
    across = -1.32 + 0.54 * np.arange(3)
    rows = ((0.84, 0.40), (1.28, 0.44), (1.76, 0.44))
    return [((u, v), (0.50, h), row) for row, (v, h) in enumerate(rows) for u in across]


def upright(across, height, depth=0.0):
    """A point on the window wall; ``depth`` is measured into the room."""
    return ACROSS * across - TOWARD * (depth - 1.90) + [0, 0, height]


def bay(sc):
    """The wall behind the camera on the right. Its bars shape the sun and show in the glaze."""
    panes = window()
    cuts = [np.unique(np.round([(p[k], p[k] + size[k]) for p, size, _ in panes], 6)) for k in (0, 1)]
    u, v = np.r_[-2.6, cuts[0], 2.6], np.r_[FLOOR, cuts[1], 2.7]
    parts = []
    for i, (a, b) in enumerate(zip(u[:-1], u[1:], strict=True)):
        for j, (c, d) in enumerate(zip(v[:-1], v[1:], strict=True)):
            if i % 2 and j % 2:
                continue
            part = rounded_box([b - a + 1e-4, 0.07, d - c + 1e-4], [(a + b) / 2, 0.0, (c + d) / 2], 0.001)
            spin = np.stack([ACROSS, TOWARD, [0, 0, 1.0]])
            parts.append(part.moved(TOWARD * 1.93, spin.T))
    sc.finish("sash", base_color=(0.62, 0.60, 0.54), roughness=0.4)
    sc.put("/World/Room/bay", merge(parts), "sash")


def light(path):
    """Morning sun and sky through the panes, over a dim room. ``render_usd`` reads only this layer."""
    stage = new_stage(path)
    dome = UsdLux.DomeLight.Define(stage, "/World/RoomFill")
    dome.CreateTextureFileAttr(Sdf.AssetPath("./maps/shop.hdr"))
    dome.CreateTextureFormatAttr("latlong")
    dome.CreateIntensityAttr(290.0)
    dome.CreateColorAttr(Gf.Vec3f(0.92, 0.96, 1.0))
    UsdGeom.Xformable(dome).AddRotateXYZOp().Set((90, 0, 117))
    for i, ((u, v), (w, h), row) in enumerate(window()):
        at = upright(u + w / 2, v + h / 2, 0.01)
        sky = ((0.97, 0.96, 0.92), (0.93, 0.97, 1.0), (0.80, 0.90, 1.0))[row]
        area_light(stage, f"/World/Pane{i}", (w, h), at, at - TOWARD, (4200, 5900, 6700)[row], sky)
    sun = UsdLux.DistantLight.Define(stage, "/World/Sun")
    sun.CreateIntensityAttr(2000.0)
    sun.CreateAngleAttr(1.0)
    sun.CreateColorAttr(Gf.Vec3f(1.0, 0.88, 0.72))
    pose = np.eye(4)
    pose[:3, 2] = z = unit(SUN)
    pose[:3, 0] = unit(np.cross([0, 0, 1.0], z))
    pose[:3, 1] = np.cross(z, pose[:3, 0])
    UsdGeom.Xformable(sun).AddTransformOp().Set(Gf.Matrix4d(pose.T.tolist()))
    stage.GetRootLayer().Save()
    return path
