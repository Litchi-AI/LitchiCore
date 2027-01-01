"""The render-only kitchen around the captured faucet. Fixture sizes come from the simulated parts."""

import numpy as np
from pxr import Gf, UsdGeom, UsdLux
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

from litchisim.render.ovrtx.film import (
    area_light,
    look_at,
    matrix,
    omni_surface,
    write_mesh,
)
from litchisim.render.ovrtx.solids import (
    Part,
    creased,
    grid_faces,
    lathe,
    merge,
    rounded_box,
    tube,
    unit,
)

from .aerator import PIVOT, YAW
from .basin import ENAMEL_PROFILE, NOZZLE
from .finishes import CLOTH, ENAMEL, LABEL, METAL, SHELL, STONE, TILE, TIMBER, WALL

WALL_Y = 0.269
CENTRE = np.array([0.0, -0.065])
SQUASH = 0.79
JOINT = 0.0026
SUN = np.array([-1.90, -1.24, 0.98])
WINDOW = (-1.70, -0.70), (0.12, 1.44)
SWIVEL = Rotation.from_euler("z", YAW, degrees=True).as_matrix()

STATIC = (
    "backsplash apron tap_mount tap_base left_rose left_pillar right_rose right_pillar right_handle right_cap "
    "enamel stone waste_rim waste spout aerator screen running_water aerated_core "
    "grout_v__3 grout_v__2 grout_v__1 grout_v_1 grout_v_2 grout_v_3 grout_h_1 grout_h_2 grout_h_3 grout_h_4"
).split()


def turned(radius, low, high, bevel=0.0008, grooves=()):
    """A turned cylinder with rolled edges inside its nominal envelope."""
    arc = np.linspace(0, np.pi / 2, 7)
    foot = np.c_[radius - bevel + bevel * np.sin(arc), low + bevel - bevel * np.cos(arc)]
    head = np.c_[radius - bevel + bevel * np.cos(arc), high - bevel + bevel * np.sin(arc)]
    side = [(radius, low + 1.3 * bevel)]
    for z in grooves:
        side += [(radius, z - 5e-4), (radius - 3e-4, z - 2e-4), (radius - 3e-4, z + 2e-4), (radius, z + 5e-4)]
    side += [(radius, high - 1.3 * bevel)]
    cap = [(radius - 1.3 * bevel, high), (radius * 0.5, high), (1e-6, high)]
    base = [(1e-6, low), (radius - 1.3 * bevel, low)]
    return lathe(np.vstack([base, foot, side, head, cap]), 128)


def ellipsoid(size, rings=48, sections=96):
    """Outward ellipsoid with semi-axes ``size``."""
    a, b = np.meshgrid(np.linspace(-np.pi / 2, np.pi / 2, rings), np.linspace(0, 2 * np.pi, sections), indexing="ij")
    n = np.dstack([np.cos(a) * np.cos(b), np.cos(a) * np.sin(b), np.sin(a)]).reshape(-1, 3)
    return Part(n * size, grid_faces(rings, sections), unit(n / size), np.c_[(b * size[0]).ravel(), (a * size[0]).ravel()])


def capsule(radius, half):
    """A capsule along z."""
    arc = np.linspace(-np.pi / 2, 0, 20)
    low = np.c_[radius * np.cos(arc), -half + radius * np.sin(arc)]
    profile = np.vstack([low, low[::-1] * [1, -1]])
    profile[[0, -1], 0] = 1e-6
    return lathe(profile, 72)


def spout_path(count=161):
    t = np.linspace(0, 1, count)[:, None]
    p = np.array([[0, 0.103, 0.043], [0, 0.103, 0.300], [0, -0.059, 0.270], NOZZLE + [0, 0, 0.013]])
    path = (1 - t) ** 3 * p[0] + 3 * t * (1 - t) ** 2 * p[1] + 3 * t * t * (1 - t) * p[2] + t**3 * p[3]
    return (path - PIVOT) @ SWIVEL.T + PIVOT


def bowl(sections=288):
    """The simulated enamel section at a fine pitch, shaded as one rolled sheet."""
    ring = np.array(ENAMEL_PROFILE)
    fine = np.unique(np.r_[np.arange(ring[0, 0], ring[-1, 0], 0.0008), ring[:, 0]])
    z = np.interp(fine, *ring.T)
    slope = np.gradient(z, fine)
    wide = gaussian_filter1d(slope, 11, mode="nearest")
    rim = gaussian_filter1d(slope, 2.0, mode="nearest")
    slope = np.where(fine < 0.165, wide, rim)
    angle = np.linspace(0, 2 * np.pi, sections + 1)
    r, a = np.meshgrid(fine, angle, indexing="ij")
    v = np.dstack([r * np.cos(a), r * np.sin(a) * SQUASH + CENTRE[1], np.repeat(z[:, None], sections + 1, 1)])
    run = fine[0] + np.r_[0, np.cumsum(np.hypot(np.diff(fine), np.diff(z)))]  # texture follows the wall
    uv = run[:, None, None] * np.dstack([np.cos(a), np.sin(a)])
    n = np.dstack([-slope[:, None] * np.cos(a), -slope[:, None] * np.sin(a) / SQUASH, np.ones_like(a)])
    return Part(v.reshape(-1, 3), grid_faces(*r.shape)[:, ::-1], unit(n).reshape(-1, 3), uv.reshape(-1, 2))


def ellipse(rx, ry, angle):
    return np.c_[rx * np.cos(angle), ry * np.sin(angle)] + CENTRE


def counter(half=1.10, front=-0.365):
    """Stone with the simulated cutout, carried to the wall, with an eased front edge."""
    angle = np.linspace(0, 2 * np.pi, 289)
    d = np.c_[np.cos(angle), np.sin(angle)]
    with np.errstate(divide="ignore"):
        reach_x = half / np.abs(d[:, 0])
        reach_y = np.where(d[:, 1] > 0, WALL_Y + 0.004 - CENTRE[1], CENTRE[1] - front - 0.003) / np.abs(d[:, 1])
    outer = d * np.minimum(reach_x, reach_y)[:, None] + CENTRE
    corners = np.array([[x, y] for x in (-half, half) for y in (front + 0.003, WALL_Y + 0.004)])
    for corner in corners:  # snap the nearest ray so the slab keeps square corners
        outer[np.argmin(np.linalg.norm(outer - corner, axis=1))] = corner
    outer[-1] = outer[0]
    ease = np.linspace(0, np.pi / 2, 5)
    rows = [np.c_[outer, np.zeros(len(d))]]
    normals = [np.tile([0, 0, 1.0], (len(d), 1))]
    for a in ease:
        inset = 0.0012 * (1 - np.sin(a))
        rows.append(np.c_[ellipse(0.185 + inset, 0.146 + inset, angle), np.full(len(d), -0.0012 * (1 - np.cos(a)))])
        normals.append(np.c_[-d * np.sin(a), np.full(len(d), np.cos(a))])
    rows.append(np.c_[ellipse(0.185, 0.146, angle), np.full(len(d), -0.022)])
    normals.append(np.c_[-d, np.zeros(len(d))])
    v = np.array(rows)
    top = Part(v.reshape(-1, 3), grid_faces(len(rows), len(d)), np.array(normals).reshape(-1, 3), v[..., :2].reshape(-1, 2))
    top = top._replace(uv=top.uv + np.c_[0 * top.v[:, 2], top.v[:, 2]])
    x = np.array([-half, half])
    arc = np.linspace(0, np.pi / 2, 7)
    edge = np.vstack([np.c_[front + 0.003 - 0.003 * np.sin(arc), -0.003 + 0.003 * np.cos(arc)], [[front, -0.034]]])
    out = np.vstack([np.c_[-np.sin(arc), np.cos(arc)], [[-1, 0]]])
    v = np.array([[[a, y, z] for a in x] for y, z in edge])
    n = np.array([[[0, ny, nz]] * 2 for ny, nz in out])
    run = np.r_[0, np.cumsum(np.linalg.norm(np.diff(edge, axis=0), axis=1))]
    uv = np.array([[[a, front - s] for a in x] for s in run])
    lip = Part(v.reshape(-1, 3), grid_faces(len(edge), 2)[:, ::-1], n.reshape(-1, 3), uv.reshape(-1, 2))
    return merge([top, lip])


def tiles(columns=7, rows=9):
    """Stack-bonded tiles on the simulated 151 x 75 mm joints, each set very slightly out of plane."""
    rng = np.random.default_rng(5)
    blank = rounded_box((TILE[0] - JOINT, 0.008, TILE[1] - JOINT), radius=0.0014, steps=3)
    parts = []
    for i in range(-columns, columns):
        for k in range(rows):
            lean = Rotation.from_euler("xz", rng.normal(0, 0.16, 2), degrees=True).as_matrix()
            offset = np.array([(i + 0.5) * TILE[0], WALL_Y + 0.004 + rng.uniform(0, 2.5e-4), (k + 0.5) * TILE[1]])
            tile = blank.moved(offset, lean)
            parts.append(tile._replace(uv=(blank.v + [(i + 0.5) * TILE[0], 0, (k + 0.5) * TILE[1]])[:, [0, 2]]))
    return merge(parts)


def panel(corner, a, b):
    """A flat rectangle from one corner along two edges."""
    corner, a, b = (np.asarray(x, float) for x in (corner, a, b))
    v = np.array([corner, corner + a, corner + b, corner + a + b])
    s = np.array([[0, 0], [1, 0], [0, 1], [1, 1]]) * [np.linalg.norm(a), np.linalg.norm(b)]
    return Part(v, np.array([[0, 1, 3], [0, 3, 2]]), np.tile(unit(np.cross(a, b)), (4, 1)), s)


class Kitchen:
    def __init__(self, stage, finishes, root="/Kitchen"):
        self.stage, self.finishes, self.root = stage, finishes, root
        UsdGeom.Xform.Define(stage, root)
        self.placed = {}

    def plain(self, name, **inputs):
        return omni_surface(self.stage, f"{self.finishes.root}/{name}", **inputs)

    def add(self, name, part, material, tile=1.0, parent=None):
        path = f"{parent or self.root}/{name}"
        if parent is None:
            self.placed[name] = part.v
        return write_mesh(self.stage, path, *part, material, tile=tile)

    def fixture(self, env):
        """Replace static captured parts and dress the moving lever inside its own transforms."""
        for name in STATIC:
            prim = self.stage.GetPrimAtPath(f"{env}/{name}")
            if not prim:
                raise ValueError(f"Expected a native faucet capture with {name}")
            prim.SetActive(False)
        chrome = self.finishes.chrome()
        dark = self.plain(
            "Cavity",
            diffuse_reflection_color=(0.012, 0.013, 0.013),
            specular_reflection_roughness=0.4,
        )
        tap = np.array([0, 0.103, 0])
        side = np.array([0.101, 0.1, 0])
        outlet = (NOZZLE - PIVOT) @ SWIVEL.T + PIVOT
        arm = capsule(0.0063, 0.0308)
        body = [
            turned(0.026, 0.0, 0.008, 0.0014).moved(tap),
            turned(0.018, 0.006, 0.048, 0.0014).moved(tap),
            tube(spout_path(), 0.009, 80),
            turned(0.012, 0, 0.016, 0.0010, grooves=(0.0035, 0.0125)).moved(outlet),
            turned(0.022, 0, 0.010, 0.0014).moved(side * [-1, 1, 1]),
            turned(0.014, 0.0095, 0.0405, 0.0009).moved(side * [-1, 1, 1]),
            turned(0.022, 0, 0.010, 0.0014).moved(side),
            turned(0.014, 0.007, 0.045, 0.0009).moved(side),
            turned(0.014, 0.041, 0.053, 0.0014).moved(side),
        ]
        captured = self.stage.GetPrimAtPath(f"{env}/right_handle")
        placement = np.array(UsdGeom.XformCache(0).GetLocalToWorldTransform(captured))
        body.append(arm.moved(placement[3, :3], placement[:3, :3].T))
        self.add("Tap", merge(body), chrome, METAL)
        self.add("Screen", turned(0.008, -0.0003, 0.0001, 1e-5).moved(outlet), dark)
        for name, part in {
            "left_cap": turned(0.014, -0.006, 0.006, 0.0014),
            "lever_arm": arm,
            "paddle": ellipsoid(np.array([0.012, 0.007, 0.0055])),
        }.items():
            self.stage.GetPrimAtPath(f"{env}/{name}/Geometry").SetActive(False)
            self.add("Film", part, chrome, METAL, f"{env}/{name}")
        rim = lathe([(0.0095, -0.096), (0.0095, -0.0872), (0.0099, -0.0868), (0.0196, -0.0868), (0.0206, -0.0871), (0.021, -0.0878)], 128)
        self.add("Waste", rim.moved([*CENTRE, 0]), chrome, METAL)
        self.add("Drain", turned(0.0105, -0.0965, -0.0955, 1e-4).moved([*CENTRE, 0]), dark)
        self.add("Bowl", bowl(), self.finishes.enamel(), ENAMEL)
        bead = self.plain("Sealant", diffuse_reflection_color=(0.20, 0.195, 0.175), specular_reflection_roughness=0.38)
        angle = np.linspace(0, 2 * np.pi, 240, endpoint=False)
        seal = np.c_[ellipse(0.1895, 0.1895 * SQUASH, angle), np.full(240, -0.0006)]
        self.add("RimSeal", tube(seal, 0.0010, 10, closed=True), bead)

    def shell(self):
        """Tiled wall, stone counter and the sealed joint between them."""
        self.add("Tiles", tiles(), self.finishes.glazed_tile(), WALL)
        grout = self.plain("Grout", diffuse_reflection_color=(0.33, 0.315, 0.275), specular_reflection_weight=0.2, specular_reflection_roughness=0.8)
        self.add("Grout", panel((-1.2, WALL_Y + 0.0016, 0), (2.4, 0, 0), (0, 0, 0.70)), grout)
        self.add("Counter", counter(), self.finishes.terrazzo(), STONE)
        caulk = self.plain("Caulk", diffuse_reflection_color=(0.50, 0.485, 0.44), specular_reflection_roughness=0.35)
        run = np.linspace(-1.1, 1.1, 60)
        wave = 2e-4 * np.sin(run * 41) + 1.5e-4 * np.sin(run * 97)
        self.add("Caulk", tube(np.c_[run, WALL_Y - 0.0004 + 0 * run, 0.0002 + wave], 0.0030, 12), caulk)

    def room(self):
        """What the chrome sees behind the camera: walls, ceiling, floor and a run of dark units."""
        plaster = self.plain("Plaster", diffuse_reflection_color=(0.52, 0.50, 0.46), specular_reflection_weight=0.0)
        boards = self.plain("Boards", diffuse_reflection_color=(0.17, 0.10, 0.055), specular_reflection_roughness=0.35)
        units = self.plain("Units", diffuse_reflection_color=(0.030, 0.040, 0.038), specular_reflection_roughness=0.35)
        self.add("Ceiling", panel((-1.9, -2.7, 1.55), (0, 3.0, 0), (4.1, 0, 0)), plaster)
        self.add("Floor", panel((-1.9, -2.7, -0.92), (4.1, 0, 0), (0, 3.0, 0)), boards)
        self.add("Upper", panel((-1.9, 0.275, 0.675), (4.1, 0, 0), (0, 0, 0.9)), plaster)
        self.add("Far", panel((-1.9, -2.7, -0.92), (0, 0, 2.5), (4.1, 0, 0)), plaster)
        self.add("East", panel((2.2, -2.7, -0.92), (0, 0, 2.5), (0, 3.0, 0)), plaster)
        (y0, y1), (z0, z1) = WINDOW
        west = [
            panel((-1.9, -2.7, -0.92), (0, y0 + 2.7, 0), (0, 0, 2.5)),
            panel((-1.9, y1, -0.92), (0, 0.3 - y1, 0), (0, 0, 2.5)),
            panel((-1.9, y0, -0.92), (0, y1 - y0, 0), (0, 0, z0 + 0.92)),
            panel((-1.9, y0, z1), (0, y1 - y0, 0), (0, 0, 1.58 - z1)),
        ]
        self.add("West", merge(west), plaster)
        bars = [rounded_box((0.05, 0.045, z1 - z0), (-1.9, y, (z0 + z1) / 2), 0.004) for y in np.linspace(y0, y1, 3)]
        bars += [rounded_box((0.05, y1 - y0, 0.045), (-1.9, (y0 + y1) / 2, z), 0.004) for z in np.linspace(z0, z1, 4)]
        self.add("Casement", merge(bars), plaster)
        fronts = [rounded_box((0.594, 0.02, 0.80), (-1.2 + 0.6 * i, -2.05, -0.47), 0.003) for i in range(6)]
        fronts += [rounded_box((0.594, 0.02, 0.62), (-1.2 + 0.6 * i, -2.32, 0.95), 0.003) for i in range(1, 6)]
        fronts += [rounded_box((4.0, 0.62, 0.03), (0.15, -2.35, 0.0), 0.003)]
        self.add("Units", merge(fronts), units)

    def hand(self, env):
        """Dress the captured shells; every vertex keeps its captured place."""
        cover = self.finishes.shell("Cover", (0.54, 0.53, 0.505), 0.34, seed=80)
        frame = self.finishes.shell("Joint", (0.060, 0.063, 0.068), 0.40, seed=84)
        flange = self.finishes.shell("Anodised", (0.20, 0.205, 0.215), 0.34, metal=0.85, seed=88)
        pad = self.finishes.shell("Pad", (0.105, 0.135, 0.155), 0.52, seed=92)
        for prim in self.stage.GetPrimAtPath(env).GetChildren():
            name = prim.GetName()
            if not (name.startswith("r_") and name.endswith("_skin")):
                continue
            source = UsdGeom.Mesh(self.stage.GetPrimAtPath(f"{prim.GetPath()}/Geometry"))
            v = np.array(source.GetPointsAttr().Get(), float)
            f = np.array(source.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
            if "sensor" in name:
                material = pad
            elif "mount" in name:
                material = flange
            elif "proximal_abd" in name:
                material = frame
            else:
                material = cover
            source.GetPrim().SetActive(False)
            self.add("Film", creased(v, f, 38.0), material, SHELL, str(prim.GetPath()))

    def props(self):
        """Things kept by a sink, all standing on the counter and clear of the hand."""
        self.bottle(np.array([0.285, 0.178]))
        self.brushes(np.array([0.382, 0.196]))
        self.towel(np.array([0.33, -0.02]))

    def bottle(self, at):
        amber = self.plain(
            "Amber",
            diffuse_reflection_weight=0.0,
            specular_reflection_roughness=0.04,
            specular_reflection_ior=1.5,
            enable_specular_transmission=True,
            specular_transmission_weight=1.0,
            specular_transmission_color=(0.62, 0.23, 0.035),
        )
        soap = self.plain(
            "Soap", diffuse_reflection_color=(0.16, 0.060, 0.014), specular_reflection_roughness=0.15
        )
        black = self.plain("Pump", diffuse_reflection_color=(0.018, 0.018, 0.019), specular_reflection_roughness=0.28)
        arc = np.linspace(0, np.pi / 2, 9)
        shoulder = np.c_[0.0145 + 0.0175 * np.cos(arc), 0.112 + 0.0175 * np.sin(arc)]
        foot = np.c_[0.028 + 0.004 * np.sin(arc), 0.004 - 0.004 * np.cos(arc)]
        outer = np.vstack([[[1e-6, 0]], foot, [[0.032, 0.008]], shoulder, [[0.0135, 0.133], [0.0135, 0.142]]])
        inner = np.c_[np.maximum(outer[::-1, 0] - 0.0022, 1e-6), np.maximum(outer[::-1, 1], 0.0035)]
        place = np.r_[at, 0]
        self.add("Bottle", lathe(np.vstack([outer, inner]), 128).moved(place), amber)
        fill = np.vstack([[[1e-6, 0.0037], [0.0275, 0.0037], [0.0296, 0.008]], [[0.0296, 0.078], [1e-6, 0.078]]])
        self.add("BottleSoap", lathe(fill, 96).moved(place), soap)
        wrap = lathe([(0.03215, 0.030), (0.0323, 0.0302), (0.0323, 0.0838), (0.03215, 0.084)], 128)
        front = Rotation.from_euler("z", 152, degrees=True).as_matrix()
        self.add("BottleLabel", wrap.moved(place, front), self.finishes.label(), LABEL)
        turn = Rotation.from_euler("z", 212, degrees=True).as_matrix()
        nozzle = np.array([[0, 0, 0.183], [0.018, 0, 0.1835], [0.034, 0, 0.181], [0.041, 0, 0.1755]])
        self.add(
            "BottlePump",
            merge(
                [
                    turned(0.0160, 0.134, 0.152, 0.0012, grooves=(0.140, 0.146)),
                    turned(0.0042, 0.150, 0.178, 0.0004),
                    turned(0.0110, 0.176, 0.190, 0.0025),
                    tube(nozzle, np.array([0.0055, 0.0052, 0.0045, 0.0038]), 24),
                ]
            ).moved(place, turn),
            black,
        )

    def brushes(self, at):
        clay = self.plain("Stoneware", diffuse_reflection_color=(0.47, 0.44, 0.38), specular_reflection_roughness=0.30, specular_reflection_ior=1.5)
        bristle = self.plain("Bristle", diffuse_reflection_color=(0.36, 0.25, 0.13), specular_reflection_roughness=0.6)
        place = np.r_[at, 0]
        cup = [(1e-6, 0), (0.034, 0), (0.0365, 0.002), (0.0395, 0.06), (0.0410, 0.094), (0.0405, 0.0965), (0.0385, 0.0968), (0.0370, 0.094), (0.0355, 0.06), (0.0335, 0.006), (1e-6, 0.005)]
        self.add("Cup", lathe(cup, 128).moved(place), clay)
        wood = self.finishes.timber()
        handles, hairs = [], []
        rng = np.random.default_rng(8)
        for lean, toward, roll, length in ((12, 25, 12, 0.176), (14, 165, -28, 0.158)):
            axis = Rotation.from_euler("zyz", [roll - toward, lean, toward], degrees=True).as_matrix()
            foot = place + np.r_[-axis[:2, 2] / np.hypot(*axis[:2, 2]) * 0.024, 0.0065]
            z = np.linspace(0, length, 24)
            width = 0.0048 + 0.0016 * np.sin(z / length * np.pi) + 0.0012 * (z / length)
            handles.append(tube(np.c_[0 * z, 0 * z, z], width, 28).moved(foot, axis))
            head = foot + axis @ [0, 0, length]
            handles.append(turned(0.021, -0.004, 0.012, 0.003).moved(head, axis @ Rotation.from_euler("x", 90, degrees=True).as_matrix()))
            r, a = 0.018 * np.sqrt(rng.random(420)), rng.random(420) * 2 * np.pi
            out = axis @ Rotation.from_euler("x", 90, degrees=True).as_matrix()
            for x, y in np.c_[r * np.cos(a), r * np.sin(a)]:
                tip = np.array([x * 1.15, y * 1.15, 0.030]) + rng.normal(0, 0.0011, 3)
                hairs.append(tube(np.array([[x, y, 0.011], tip]), 0.00028, 5).moved(head, out))
        self.add("Handles", merge(handles), wood, TIMBER)
        self.add("Bristles", merge(hairs), bristle)

    def towel(self, at):
        """One striped cloth folded back and forth, so its folds and open ends both show."""
        layers, pitch, thick, half = 4, 0.0046, 0.0019, np.array([0.070, 0.105])
        path, out = [], []
        for i in range(layers):
            way = 1 if i % 2 == 0 else -1
            x = np.linspace(-half[0], half[0], 70)[::way]
            path.append(np.c_[x, np.full(70, (i + 0.5) * pitch)])
            if i < layers - 1:
                a = np.linspace(-np.pi / 2, np.pi / 2, 14)[1:-1]
                path.append(np.c_[way * (half[0] + pitch / 2 * np.cos(a)), (i + 1) * pitch + pitch / 2 * np.sin(a)])
        path = np.vstack(path)
        t = unit(np.gradient(path, axis=0))
        out = np.c_[-t[:, 1], t[:, 0]]
        run = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
        # Rows on the stripe edges keep the woven stripes straight.
        stripes = np.array([[0.066, 0.074], [0.079, 0.082]]) / half[1]
        y = np.unique(np.r_[np.linspace(-1, 1, 160), stripes.ravel(), -stripes.ravel()])
        ply = path[:, 1] / (layers * pitch)
        parts = []
        for sign in (1, -1):
            p = path + sign * thick / 2 * out
            x = p[:, None, 0] * (1 + 0.035 * np.sin(2.1 * y + 5 * ply[:, None]) * ply[:, None])
            z = p[:, None, 1] + ply[:, None] * (
                0.0016 * np.sin(p[:, None, 0] * 47 + 1.3) * np.sin(y * 3.1 + 0.6) + 0.0011 * np.sin(y * 7.3 + p[:, None, 0] * 60)
            )
            edge = half[1] * (1 + 0.020 * np.sin(p[:, None, 0] * 38 + 9 * ply[:, None]) + 0.03 * (ply[:, None] - 0.5))
            v = np.dstack([np.broadcast_to(x, z.shape), y * edge, z])
            n = unit(np.cross(np.gradient(v, axis=0), np.gradient(v, axis=1))) * sign
            f = grid_faces(len(path), len(y))
            uv = np.dstack(np.broadcast_arrays(run[:, None], y * half[1]))
            parts.append(Part(v.reshape(-1, 3), f, n.reshape(-1, 3), uv.reshape(-1, 2)))
        cloth = merge(parts)
        cloth = cloth.moved(np.r_[at, -cloth.v[:, 2].min()], Rotation.from_euler("z", -16, degrees=True).as_matrix())
        along = np.abs(cloth.uv[cloth.f, 1].mean(1)) / half[1]
        stripe = ((along[:, None] > stripes[:, 0]) & (along[:, None] < stripes[:, 1])).any(1)
        self.add("Towel", cloth._replace(f=cloth.f[~stripe]), self.finishes.linen(), CLOTH)
        self.add("TowelStripe", cloth._replace(f=cloth.f[stripe]), self.finishes.linen("Stripe", (0.040, 0.085, 0.075)), CLOTH)

    def lights(self, sky=23000.0, sun=4200.0):
        """Late sun and open sky through a six-pane window on the left."""
        (y0, y1), (z0, z1) = WINDOW
        size = np.array([(y1 - y0) / 2, (z1 - z0) / 3])
        for i in range(2):
            for k in range(3):
                eye = np.array([-1.87, y0 + (i + 0.5) * size[0], z0 + (k + 0.5) * size[1]])
                color = np.array([0.86, 0.93, 1.0]) * (0.75 + 0.25 * k)
                area_light(self.stage, f"{self.root}/Sky_{i}{k}", size - 0.045, eye, eye + [1, 0, 0], sky, color)
        light = UsdLux.DistantLight.Define(self.stage, f"{self.root}/Sun")
        light.CreateAngleAttr(0.9)
        light.CreateIntensityAttr(sun)
        light.CreateColorAttr(Gf.Vec3f(1.0, 0.83, 0.64))
        UsdGeom.Xformable(light).AddTransformOp().Set(matrix(look_at(SUN, (0, 0, 0))))
