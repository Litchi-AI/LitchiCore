"""The pastry counter: finishes, static set and lights. Distances are metres; the board top is z = 0.

Props are for the camera only and stay at least 2 cm outside the volume swept by the arms, hands and tools.
"""

from pathlib import Path

import numpy as np
import trimesh
from pxr import Sdf
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation

from litchisim.render.ovrtx.film import area_light, new_stage, omni_surface, write_mesh
from litchisim.render.ovrtx.solids import (
    Part,
    creased,
    grid_faces,
    lathe,
    merge,
    rounded_box,
    tube,
)

from ..rolling import BOARD, CX, CY
from . import textures

COUNTER = -2 * BOARD[2]
WALL = 0.50
LEDGE = 0.016  # top of the timber ledge along the wall


def turn(x=0.0, y=0.0, z=0.0):
    """Rotation matrix for degrees about the fixed x, y and z axes, in that order."""
    return Rotation.from_euler("xyz", (x, y, z), degrees=True).as_matrix()


class Kitchen:
    """The stage being written, its light layer and named finishes."""

    def __init__(self, file, lights, frames, fps):
        self.stage = new_stage(file, frames=frames, fps=fps)
        self.lighting = new_stage(lights)
        self.folder = file.parent
        self.maps = file.with_name(file.stem + "_maps")
        self.maps.mkdir(exist_ok=True)
        self.finishes = {}
        self.parts = 0

    def look(self, name, color, rough=0.5, specular=0.5, normal=None, tile=1.0, **extra):
        """Define a finish. Colour and roughness are values or maps; one map tile covers ``tile`` metres."""
        inputs = dict(
            diffuse_reflection_weight=1.0, specular_reflection_weight=specular, **extra
        )
        for key, value in (
            ("diffuse_reflection_color", color),
            ("specular_reflection_roughness", rough),
            ("geometry_normal", normal),
        ):
            if value is not None:
                inputs[f"{key}_image" if isinstance(value, Path) else key] = value
        path = f"/World/Looks/{name}"
        self.finishes[name] = omni_surface(self.stage, path, **inputs), tile

    def add(self, finish, *parts, parent="/World/Set"):
        """Place solids that share a finish."""
        material, tile = self.finishes[finish]
        self.parts += 1
        path = f"{parent}/{finish}_{self.parts}"
        return write_mesh(self.stage, path, *merge(parts), material, tile=tile)

    def timber(self, part, axis=0, parent="/World/Set"):
        """Place a wooden solid whose grain runs along ``axis``; its ends show end grain."""
        v, n = part.v[part.f], part.n[part.f]
        ends = abs(n[..., axis]).min(1) > 0.8
        across = [k for k in range(3) if k != axis]
        thin = across[int(np.ptp(part.v[:, across], axis=0).argmin())]
        wide = sum(across) - thin
        flat = abs(n[..., thin]).mean(1, keepdims=True) > 0.7
        for finish, keep in (("wood", ~ends), ("end_grain", ends)):
            if not keep.any():
                continue
            side = np.where(flat[keep], v[keep][..., wide], v[keep][..., thin] + 0.11)
            u = v[keep][..., axis] + 0.17 * self.parts if finish == "wood" else v[keep][..., wide]
            uv = np.stack([u, side if finish == "wood" else v[keep][..., thin]], -1)
            count = 3 * int(keep.sum())
            self.add(
                finish,
                Part(
                    v[keep].reshape(-1, 3),
                    np.arange(count).reshape(-1, 3),
                    n[keep].reshape(-1, 3),
                    uv.reshape(-1, 2),
                ),
                parent=parent,
            )

    def light(self, name, size, eye, target, intensity, color):
        path = f"/World/Lights/{name}"
        area_light(self.lighting, path, size, eye, target, intensity, color)

    def save(self):
        """Save both layers; textures are referenced relative to the stage."""
        for prim in self.stage.Traverse():
            for attribute in prim.GetAttributes():
                value = attribute.Get()
                if isinstance(value, Sdf.AssetPath) and Path(value.path).is_absolute():
                    local = Path(value.path).relative_to(self.folder)
                    attribute.Set(Sdf.AssetPath(f"./{local.as_posix()}"))
        self.stage.Save()
        self.lighting.Save()


def define_finishes(kitchen):
    look, maps = kitchen.look, kitchen.maps
    steel, shell = textures.steel_maps(maps), textures.shell_maps(maps)
    wood = textures.wood_maps(maps)
    look("board", **textures.board_maps(maps), specular=0.45)
    look("wood", **wood, specular=0.45, tile=(0.3, 0.15))
    look("end_grain", **textures.end_grain_maps(maps), rough=0.6, specular=0.3, tile=(0.12, 0.03))
    look("pin", **textures.pin_maps(maps), specular=0.45)
    look(
        "dough",
        **textures.dough_maps(maps),
        specular=0.42,
        enable_diffuse_transmission=True,
        subsurface_weight=0.35,
        subsurface_scale=0.004,
        subsurface_scattering_color=(0.94, 0.84, 0.64),
        subsurface_transmission_color=(1.0, 0.92, 0.76),
    )
    look("stone", **textures.stone_maps(maps), specular=0.55, tile=0.8)
    look("steel", **steel, specular=1.0, tile=0.4, metalness=1.0)
    look("flour", **textures.crumb_maps(maps), rough=0.95, specular=0.1, tile=0.08)
    look("cloth", **textures.cloth_maps(maps), rough=0.9, specular=0.1, tile=0.16)
    look("bamboo", **textures.bamboo_maps(maps), specular=0.4, tile=0.2)
    look("iron", (0.022, 0.021, 0.020), 0.38, 0.6, steel["normal"], 0.3)
    look("red", (0.27, 0.022, 0.015), 0.27, 0.55, wood["normal"], (0.3, 0.15))
    look("blue", (0.030, 0.072, 0.125), 0.36, 0.5, wood["normal"], (0.3, 0.15))
    look("bristle", (0.40, 0.33, 0.235), 0.6, 0.25)
    look("china", (0.72, 0.71, 0.67), 0.14, 0.8)
    look("glass", (0.78, 0.83, 0.82), 0.05, 0.9)
    look("plaster", (0.13, 0.125, 0.115), 0.8, 0.2)
    look("grout", (0.30, 0.29, 0.265), 0.85, 0.2)
    for k, color in enumerate(((0.50, 0.53, 0.48), (0.46, 0.50, 0.45), (0.54, 0.56, 0.51))):
        look(f"tile{k}", color, 0.12 + 0.04 * k, 0.8, shell["normal"], 0.3)
    look("shell", (0.57, 0.565, 0.548), shell["rough"], 0.55, shell["normal"], 0.3)
    look("trim", (0.088, 0.092, 0.100), shell["rough"], 0.5, shell["normal"], 0.3)
    look("joint", (0.030, 0.032, 0.036), 0.42, 0.5, shell["normal"], 0.3)
    look("anodised", (0.018, 0.064, 0.072), 0.34, 0.7, shell["normal"], 0.3)
    look("silicone", (0.55, 0.56, 0.54), 0.55, 0.35)


def slab(width, depth, height, corner, edge=0.002):
    """A board with rounded corners and rolled edges. The top is z = 0."""
    angle = np.concatenate(
        [np.linspace(q, q + np.pi / 2, 13) for q in np.arange(4) * np.pi / 2]
    )
    ring = np.c_[np.cos(angle), np.sin(angle)]
    centre = np.repeat([[1, 1], [-1, 1], [-1, -1], [1, -1]], 13, axis=0)
    centre = centre * (width / 2 - corner, depth / 2 - corner)
    a = np.linspace(0, np.pi / 2, 6)
    rows = [(edge * (1 - np.sin(t)), -edge * (1 - np.cos(t))) for t in a]
    rows += [(inset, -height - z) for inset, z in rows]
    rings = [np.insert(centre + (corner - i) * ring, 2, z, axis=1) for i, z in rows]
    hull = trimesh.convex.convex_hull(np.vstack(rings))
    return creased(hull.vertices, hull.faces, 25.0)


def add_board(kitchen):
    """The pastry board: long grain on the front and back, end grain left and right."""
    part = slab(2 * BOARD[0], 2 * BOARD[1], 2 * BOARD[2], 0.019)
    v, n = part.v.reshape(-1, 3, 3), part.n.reshape(-1, 3, 3)
    normal = abs(n.mean(1))
    top = (n.mean(1)[:, 2] > 0.35) | (normal[:, 2] > 0.9)
    ends = ~top & (normal[:, 0] > normal[:, 1])
    planar = v[..., :2] / (2 * BOARD[0], 2 * BOARD[1]) + 0.5
    for finish, keep, uv in (
        ("board", top, planar),
        ("end_grain", ends, v[..., 1:]),
        ("wood", ~top & ~ends, v[..., ::2]),
    ):
        count = 3 * int(keep.sum())
        kitchen.add(
            finish,
            Part(
                v[keep].reshape(-1, 3) + (CX, CY, 0),
                np.arange(count).reshape(-1, 3),
                n[keep].reshape(-1, 3),
                uv[keep].reshape(-1, 2),
            ),
            parent="/World/Board",
        )


def add_crumbs(kitchen):
    """Clumps of flour behind the work and on the counter, large enough to cast a shadow."""
    rng = np.random.default_rng(83)
    ball = trimesh.creation.icosphere(subdivisions=1)
    parts = []
    for x, y, dx, dy, z, count in (
        (0.10, 0.285, 0.050, 0.022, 0.0, 240),
        (-0.10, 0.270, 0.045, 0.030, 0.0, 150),
        (0.50, 0.110, 0.030, 0.050, COUNTER, 130),
    ):
        for _ in range(count):
            px, py = rng.normal(x, dx), rng.normal(y, dy)
            size = min(rng.gamma(1.6, 0.00026), 0.0016)
            on_board = abs(px - CX) < 0.365 and abs(py - CY) < 0.223
            if (z == 0.0) != on_board or (py < 0.20 if on_board else px < 0.43):
                continue
            stretch = rng.uniform(0.6, 1.4, 3) * (1, 1, 0.6)
            v = ball.vertices * rng.uniform(0.6, 1.3, (len(ball.vertices), 1)) * stretch * size
            v = v @ turn(z=rng.uniform(0, 360)).T
            v = v - (0, 0, v[:, 2].min()) + (px, py, z)
            n = trimesh.Trimesh(v, ball.faces, process=False).vertex_normals
            parts.append(Part(v, ball.faces, n, v[:, :2]))
    kitchen.add("flour", *parts)


def add_scraper(kitchen):
    """A bench scraper left on the floured part of the board."""
    at, r = (0.185, 0.302, 0.0), turn(z=-14)
    kitchen.add("steel", rounded_box((0.128, 0.078, 0.0012), (0, 0, 0.0008), 0.0005, 1).moved(at, r))
    grip = rounded_box((0.130, 0.024, 0.019), (0, 0.043, 0.0096), 0.0075, 4)
    kitchen.timber(grip.moved(at, r))
    rivet = lathe([(0.0032, 0), (0.0030, 0.0005), (0, 0.0006)], 24)
    kitchen.add("steel", *(rivet.moved((x, 0.043, 0.0191)).moved(at, r) for x in (-0.042, 0.042)))


def loft(stations):
    """A turned and flattened bar through ``(x, y, half width, half height)`` sections, lying on z = 0."""
    x, y, w, h = np.array(stations).T
    at = np.linspace(x[0], x[-1], 160)
    y, w, h = (PchipInterpolator(x, k)(at) for k in (y, w, h))
    a = np.linspace(0, 2 * np.pi, 49)
    c, s = np.cos(a), np.sin(a)
    c, s = np.sign(c) * abs(c) ** 0.62, np.sign(s) * abs(s) ** 0.62
    rise = h.max()
    v = np.dstack(
        [np.repeat(at[:, None], 49, 1), y[:, None] + w[:, None] * c, rise + h[:, None] * s]
    )
    hub = np.array([[at[0], y[0], rise], [at[-1], y[-1], rise]])
    last = 49 * 159
    k = np.arange(48)
    ends = [np.c_[np.full(48, 7840), k + 1, k], np.c_[np.full(48, 7841), last + k, last + k + 1]]
    f = np.vstack([grid_faces(160, 49), *ends])
    return creased(np.vstack([v.reshape(-1, 3), hub]), f, 40.0)


def add_brush(kitchen):
    """A bench brush lying beside the board: a painted back and rows of bristles."""
    rng = np.random.default_rng(89)
    at, r = (0.487, 0.235, COUNTER), turn(z=97)
    stock = loft(
        # x, y, half width, half height: the block, its neck and the grip
        [
            (-0.077, 0.0, 0.0125, 0.0080),
            (-0.074, 0.0, 0.0145, 0.0098),
            (0.052, 0.0, 0.0150, 0.0102),
            (0.070, 0.0005, 0.0125, 0.0096),
            (0.090, 0.0010, 0.0086, 0.0080),
            (0.125, 0.0010, 0.0098, 0.0086),
            (0.165, 0.0010, 0.0108, 0.0088),
            (0.182, 0.0010, 0.0090, 0.0074),
            (0.187, 0.0010, 0.0060, 0.0050),
        ]
    )
    kitchen.add("blue", stock.moved(at, r))
    hairs = []
    for x in np.linspace(-0.070, 0.070, 44):
        for z in (0.005, 0.009, 0.013, 0.017):
            splay = rng.normal(0, 0.0022)
            for _ in range(13):
                foot = np.array([x, -0.0145, z]) + rng.normal(0, 0.0009, 3)
                lean = np.array([splay + rng.normal(0, 0.0016) + 0.06 * x, -0.040, -0.12 * z])
                tip = foot + lean * rng.uniform(0.95, 1.04)
                tip[2] = max(tip[2], 0.0005)
                middle = (foot + tip) / 2 + (0, 0, 0.0008)
                hairs.append(tube([foot, middle, tip], [0.00022, 0.00020, 0.00013], 4).moved(at, r))
    kitchen.add("bristle", *hairs)


def add_flour_bowl(kitchen):
    """An enamel bowl of flour with a scoop taken out of it."""
    at = np.array([0.562, 0.062, COUNTER])
    a = np.linspace(0, 1, 16)
    side = np.c_[0.040 + 0.048 * a**0.7, 0.004 + 0.052 * a**1.3]
    outer = [(0, 0), (0.038, 0), *side, (0.0905, 0.0570)]
    inner = [(0.0905, 0.0582), (0.0868, 0.0572), *(side[::-1] - (0.0022, -0.0012)), (0, 0.0055)]
    kitchen.add("china", lathe(outer + inner, 120, 60).moved(at))
    rng = np.random.default_rng(97)
    r, t = np.meshgrid(np.linspace(0, 1, 90), np.linspace(0, 2 * np.pi, 241))
    x, y = r * np.cos(t), r * np.sin(t)
    noise = textures.cloud((512, 512), (4, 4), rng, 4, 0.36)
    lump = noise[((y + 1) * 255).astype(int), ((x + 1) * 255).astype(int)]
    z = 0.041 + 0.013 * (1 - r * r) + 0.006 * (lump - 0.5)
    z -= 0.020 * np.exp(-(((x + 0.32) / 0.36) ** 2) - ((y - 0.18) / 0.27) ** 2)
    v = np.dstack([0.0795 * x, 0.0795 * y, z]).reshape(-1, 3)
    f = grid_faces(*r.shape)
    n = trimesh.Trimesh(v, f, process=False).vertex_normals
    kitchen.add("flour", Part(v, f, n * np.sign(n[:, 2:] + 1e-9), v[:, :2]).moved(at))


def add_steamer(kitchen):
    """An iron pan with a bamboo steamer tier standing in it, left of the board."""
    at = np.array([-0.492, 0.262, COUNTER])
    pan = [(0, 0), (0.100, 0), (0.112, 0.006), (0.126, 0.040), (0.1275, 0.0415), (0.1225, 0.0415)]
    pan += [(0.108, 0.009), (0.098, 0.005), (0, 0.005)]
    kitchen.add("iron", lathe(pan, 144, 50).moved(at))
    r0, base = 0.098, 0.005
    band = [(r0, base), (r0, base + 0.012), (r0 + 0.003, base + 0.013), (r0 + 0.003, base + 0.024)]
    band += [(r0, base + 0.025), (r0, base + 0.062), (r0 - 0.007, base + 0.062), (r0 - 0.007, base + 0.024)]
    ring = lathe(band, 144, 30)
    slats = []
    for x in np.arange(-0.080, 0.081, 0.0115):
        length = 2 * np.sqrt((r0 - 0.007) ** 2 - x * x)
        slats.append(rounded_box((length, 0.0088, 0.004), radius=0.0015).moved((x, 0, base + 0.030), turn(z=90)))
    kitchen.add("bamboo", ring.moved(at), *(s.moved(at, turn(z=24)) for s in slats))
    ties = []
    for a in np.deg2rad((20, 28, 145, 153, 262, 270)):
        way = np.array([np.cos(a), np.sin(a), 0.0])
        loop = [way * (r0 + 0.004) + (0, 0, base + z) for z in np.linspace(0.030, 0.063, 5)]
        ties.append(tube([*loop, way * (r0 - 0.008) + (0, 0, base + 0.063)], 0.0012, 6).moved(at))
    kitchen.add("bamboo", *ties)


def add_towel(kitchen):
    """A linen towel folded in three: one sheet that turns back on itself at both sides."""
    rng = np.random.default_rng(101)
    turns, half, lift = np.linspace(-np.pi / 2, np.pi / 2, 14), 0.062, 0.0021
    path = [(-half + 0.004, 0.0012)]
    for k, side in enumerate((1, -1)):
        middle = 0.0012 + lift * (2 * k + 1)
        reach = half - 0.0025 * k - lift
        path += [(side * (reach + lift * np.cos(a)), middle + lift * np.sin(a)) for a in turns]
    path.append((half - 0.011, 0.0012 + 4 * lift))
    path = np.array(path)
    length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    s = np.unique(np.r_[length, np.linspace(0, length[-1], 420)])
    x, z = (np.interp(s, length, path[:, k]) for k in (0, 1))
    y = np.linspace(-0.088, 0.088, 170)
    xx, yy = np.meshgrid(x, y)
    ripple = sum(
        h * np.sin(q * (xx * np.cos(t) + yy * np.sin(t)) + p)
        for h, q, t, p in zip(
            (0.45, 0.30, 0.16), (42, 83, 170), rng.uniform(0, 3.1, 3), rng.uniform(0, 6.2, 3)
        )
    )
    zz = z * (1.15 + 0.55 * ripple)
    xx = xx + 0.0016 * np.sin(31 * yy + 1.0) + 0.0007 * np.sin(97 * yy)
    yy = yy + 0.0018 * np.sin(29 * xx + 2.0) + 0.0012 * np.sin(5 * s / s[-1] * np.pi)
    v = np.dstack([xx, yy, zz]).reshape(-1, 3)
    f = grid_faces(*xx.shape)
    n = trimesh.Trimesh(v, f, process=False).vertex_normals
    uv = np.dstack(np.meshgrid(s, y)).reshape(-1, 2)
    kitchen.add("cloth", Part(v, f, n, uv).moved((-0.437, 0.032, COUNTER), turn(z=6)))


def add_wall(kitchen):
    """Hand-set glazed tiles behind a timber ledge with jars on it."""
    rng = np.random.default_rng(103)
    kitchen.add("grout", rounded_box((2.6, 0.03, 1.5), (0.1, WALL + 0.0185, COUNTER + 0.75)))
    pitch, groups = 0.1028, [[], [], []]
    tile = rounded_box((0.1, 0.008, 0.1), radius=0.0025, steps=2)
    for j in range(14):
        for i in range(-12, 13):
            at = (0.1 + i * pitch, WALL + rng.normal(0, 2e-4), LEDGE + (j + 0.5) * pitch)
            tilt = turn(x=rng.normal(0, 0.25), z=rng.normal(0, 0.25))
            part = tile.moved(at, tilt)
            uv = part.v[:, [0, 2]] + rng.uniform(0, 0.3, 2)
            groups[rng.choice(3, p=(0.55, 0.25, 0.20))].append(part._replace(uv=uv))
    for k, parts in enumerate(groups):
        kitchen.add(f"tile{k}", *parts)
    depth, height = 0.092, LEDGE - COUNTER
    ledge = rounded_box((2.2, depth, height), (0.1, WALL - 0.004 - depth / 2, COUNTER + height / 2), 0.004, 3)
    kitchen.timber(ledge)

    crock = [(0, 0), (0.036, 0), (0.041, 0.004), (0.042, 0.060), (0.040, 0.064), (0.036, 0.064)]
    crock += [(0.0355, 0.058), (0.0355, 0.040), (0, 0.040)]
    ramekin = [(0, 0), (0.026, 0), (0.030, 0.003), (0.031, 0.030), (0.029, 0.0312), (0.0285, 0.028), (0.0275, 0.018), (0, 0.018)]
    kitchen.add("china", lathe(crock, 96, 40).moved((0.405, 0.447, LEDGE)), lathe(ramekin, 96, 40).moved((0.305, 0.452, LEDGE)))
    kitchen.add("blue", lathe([(0.0424, 0.049), (0.0424, 0.054), (0.0419, 0.0545)], 96).moved((0.405, 0.447, LEDGE)))
    heap = [(0.0352, 0.041), (0.026, 0.047), (0.012, 0.050), (0, 0.051)]
    kitchen.add("flour", lathe(heap, 64, 60).moved((0.405, 0.447, LEDGE)))
    canister = [(0, 0), (0.046, 0), (0.048, 0.002), (0.048, 0.098), (0, 0.098)]
    lid = [(0.0495, 0.096), (0.0495, 0.108), (0.047, 0.1105), (0.012, 0.1105), (0.011, 0.118), (0.014, 0.126), (0, 0.128)]
    kitchen.add("steel", lathe(canister, 96, 40).moved((0.515, 0.444, LEDGE)), lathe(lid, 96, 40).moved((0.515, 0.444, LEDGE)))


def add_room(kitchen):
    """The counter on its cabinet, and the surfaces that only light and reflections see."""
    kitchen.add("blue", rounded_box((1.62, 1.24, 0.82), (0, -0.13, COUNTER - 0.44), 0.003))
    kitchen.add("plaster", rounded_box((6.0, 6.0, 0.04), (0, -1.5, COUNTER - 0.87)))
    kitchen.add("stone", rounded_box((1.68, 1.293, 0.03), (0, -0.1435, COUNTER - 0.015), 0.004, 3))
    kitchen.add("plaster", rounded_box((3.4, 3.4, 0.04), (0, -1.0, 1.95)))
    kitchen.add("plaster", rounded_box((2.6, 0.03, 0.55), (0.1, WALL + 0.0185, 1.70)))


def add_lights(kitchen):
    """A window high in the back wall is the key; the lamp on the right only rims and fills."""
    kitchen.light("Window", (0.70, 0.45), (-0.58, 0.455, 0.80), (0.04, 0.02, 0.0), 24000, (1.0, 0.955, 0.89))
    kitchen.light("Lamp", (0.30, 0.30), (0.95, 0.30, 0.85), (0.10, 0.0, 0.0), 4200, (1.0, 0.80, 0.58))
    kitchen.light("Room", (1.8, 1.2), (0.3, -2.2, 1.35), (0.0, 0.0, 0.0), 330, (0.93, 0.96, 1.0))
    dome = kitchen.lighting.DefinePrim("/World/Lights/Dome", "DomeLight")
    dome.CreateAttribute("inputs:intensity", Sdf.ValueTypeNames.Float).Set(60.0)


def build(file, lights, frames, fps) -> Kitchen:
    """Author the static set. Its textures go beside the stage."""
    kitchen = Kitchen(file, lights, frames, fps)
    define_finishes(kitchen)
    for part in (
        add_room,
        add_board,
        add_crumbs,
        add_scraper,
        add_brush,
        add_flour_bowl,
        add_steamer,
        add_towel,
        add_wall,
        add_lights,
    ):
        part(kitchen)
    return kitchen
