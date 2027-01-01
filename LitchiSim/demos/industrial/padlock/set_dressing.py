"""Render-only hardware bench behind the recorded motion. Nothing here enters the simulation."""

import numpy as np
import trimesh as tm
from pxr import Gf, UsdGeom

from litchisim.render.ovrtx.workshop import BLACK, ROOT, STEEL

from .finishes import MAT

FLOOR = -0.73
LEDGE = 0.0
BOARD = 1.095  # Front face of the pegboard.
WALL = 1.16
CHROME = (0.62, 0.63, 0.64)
OXIDE = (0.10, 0.105, 0.115)
BLANK = (0.80, 0.56, 0.24)
ZINC = (0.150, 0.153, 0.158)
BIN = (0.030, 0.085, 0.145)
CAST = (0.085, 0.135, 0.150)
TIMBER = (0.42, 0.27, 0.14)


def turn(a):
    """Rotation in the plane of the wall, clockwise as the camera sees it."""
    c, s = np.cos(a), np.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


class Hung:
    """Parts drawn flat in wall coordinates ``(out, across, up)`` and hung at one point."""

    def __init__(self, scene, y, z, lean=0.0, out=0.014):
        self.scene, self.at = scene, np.array([BOARD - out, y, z])
        self.basis = turn(lean) @ np.diag([-1.0, 1.0, 1.0])

    def put(self, part, at, color, finish="metal", smooth=False):
        v = (part.vertices + at) @ self.basis.T + self.at
        self.scene.mesh(v, part.faces[:, ::-1], color, finish, smooth=smooth)

    def bar(self, at, size, color, finish="metal", r=0.0015):
        unit = tm.creation.icosphere(subdivisions=1, radius=r).vertices
        corners = tm.creation.box(extents=np.array(size) - 2 * r).vertices
        hull = tm.convex.convex_hull((unit[:, None] + corners).reshape(-1, 3))
        self.put(hull, at, color, finish, True)

    def rod(self, at, radius, length, color, finish="metal", n=20):
        self.put(tm.creation.cylinder(radius, length, sections=n), at, color, finish)

    def ring(self, at, inner, outer, depth, color, finish="metal"):
        part = tm.creation.annulus(inner, outer, depth, sections=40)
        part.vertices = part.vertices[:, [2, 0, 1]]
        self.put(part, at, color, finish)


def hook(scene, y, z, reach=0.026):
    path = [[BOARD + 0.002, y, z], [BOARD - reach, y, z], [BOARD - reach - 0.004, y, z + 0.007]]
    scene.wire(path, 0.0017, CHROME)


def spanner(scene, y, z, length):
    hook(scene, y, z)
    w = 0.075 * length
    tool = Hung(scene, y, z + 0.0017 - 0.62 * w)
    tool.ring([0, 0, 0], 0.62 * w, w, 0.0075, CHROME)
    tool.bar([0, 0, -0.5 * length], [0.0045, 0.052 * length, length - 1.7 * w], CHROME)
    tool.bar([0, 0, -length], [0.0065, 1.5 * w, 1.0 * w], CHROME)
    for s in (-1.0, 1.0):
        tool.bar([0, 0.62 * s * w, -length - 0.85 * w], [0.0065, 0.55 * w, 1.3 * w], CHROME)


def driver(scene, y, z, length, color):
    tool = Hung(scene, y, z, out=0.030)
    tool.rod([0, 0, 0.040], 0.0125, 0.070, color, "satin", 10)
    tool.rod([0, 0, 0.079], 0.0105, 0.010, color, "satin", 10)
    tool.rod([0, 0, 0.001], 0.0085, 0.010, BLACK, "rubber")
    tool.rod([0, 0, -0.5 * length], 0.0030, length, CHROME)
    tool.bar([0, 0, -length], [0.0016, 0.0075, 0.012], OXIDE, r=0.0006)


def pliers(scene, y, z, color):
    hook(scene, y, z)
    tool = Hung(scene, y, z - 0.062)
    for s in (-1.0, 1.0):
        t = np.linspace(0.0, 1.0, 16)
        path = np.c_[0 * t, s * (0.006 + 0.020 * np.sin(2.3 * t)), -0.004 - 0.125 * t]
        path = path @ tool.basis.T + tool.at
        scene.wire(path[:4], 0.0045, OXIDE)
        scene.mesh(*_tube(path[3:], 0.0068), color, "rubber", smooth=True)
        tool.bar([0, 0.0052 * s, 0.032], [0.009, 0.0095, 0.050], OXIDE)
    tool.ring([0, 0, 0.004], 0.0, 0.0135, 0.012, OXIDE)


def _tube(path, radius):
    from litchisim.render.ovrtx.workshop import tube

    return tube(path, radius, 14)


def hammer(scene, y, z):
    for s in (-1.0, 1.0):
        hook(scene, y + 0.022 * s, z, 0.036)
    tool = Hung(scene, y, z + 0.017, out=0.020)
    tool.bar([0, 0.004, 0], [0.026, 0.075, 0.026], OXIDE, r=0.004)
    tool.bar([0, 0.045, 0], [0.024, 0.016, 0.024], CHROME, r=0.004)
    tool.bar([0, -0.048, -0.002], [0.022, 0.036, 0.012], OXIDE, r=0.004)
    tool.bar([0, 0, -0.145], [0.018, 0.026, 0.275], TIMBER, "satin", 0.008)


def blanks(scene, y, z):
    """A hook strip of uncut brass keys, two rows of seven."""
    scene.box([BOARD - 0.006, y, z], [0.012, 0.300, 0.132], (0.115, 0.12, 0.115), "satin")
    rng = np.random.default_rng(31)
    for row in range(2):
        for col in range(7):
            at = [y + 0.042 * (col - 3), z + 0.052 - 0.068 * row]
            scene.wire([[BOARD - 0.010, *at], [BOARD - 0.026, *at], [BOARD - 0.028, at[0], at[1] + 0.004]],
                       0.0011, CHROME)
            for k in range(1 + int(rng.integers(3))):
                key = Hung(scene, at[0], at[1] - 0.004, rng.uniform(-0.10, 0.10), 0.016 + 0.0028 * k)
                key.ring([0, 0, -0.0045], 0.0032, 0.0105, 0.0020, BLANK)
                key.bar([0, 0, -0.028], [0.0019, 0.0072, 0.030], BLANK, r=0.0006)


def parts_bin(scene, x, y, color, fill, rng):
    """Open-fronted stacking bin on the ledge, with its fasteners."""
    w, d, h, t = 0.105, 0.150, 0.072, 0.0022
    z = LEDGE
    scene.box([x, y, z + 0.5 * t], [d, w, t], color, "satin")
    scene.box([x + 0.5 * d, y, z + 0.5 * h], [t, w, h], color, "satin")
    scene.box([x - 0.5 * d, y, z + 0.018], [t, w, 0.036], color, "satin")
    for s in (-1.0, 1.0):
        a = [[-0.5 * d, 0], [0.5 * d, 0], [0.5 * d, h], [-0.12 * d, h], [-0.5 * d, 0.036]]
        side = np.array([[x + p, y + 0.5 * s * w, z + q] for p, q in a])
        scene.mesh(np.vstack([side, side - [0, s * t, 0]]),
                   [[0, 1, 2], [0, 2, 3], [0, 3, 4], [5, 7, 6], [5, 8, 7], [5, 9, 8]], color, "satin")
        rim = np.array([side[2], side[3], side[4]]) - [0, 0.5 * s * t, 0]
        scene.wire(rim, 0.0021, tuple(1.25 * np.array(color)))
    scene.box([x - 0.5 * d - 0.0012, y, z + 0.019], [0.0006, 0.060, 0.020], (0.62, 0.59, 0.50), "")
    # A heap of short bolts, denser in the middle, resting inside the walls.
    for px, py, a, b in rng.uniform([-0.40, -0.36, 0, -0.5], [0.40, 0.36, 2 * np.pi, 0.5], (60, 4)):
        rise = 0.030 * (1.0 - 1.6 * (px**2 + py**2)) * rng.uniform(0.75, 1.0)
        axis = np.array([np.cos(a) * np.cos(b), np.sin(a) * np.cos(b), np.sin(b)])
        frame = tm.geometry.align_vectors([0, 0, 1], axis)[:3, :3]
        at = np.array([x + 0.9 * px * d, y + 0.9 * py * w, z + t + 0.004 + rise])
        for r, length, off, n in ((0.0030, 0.024, 0.0, 10), (0.0056, 0.0042, 0.0135, 6)):
            part = tm.creation.cylinder(r, length, sections=n)
            scene.mesh((part.vertices + [0, 0, off]) @ frame.T + at, part.faces, fill)


def vise(scene, x, y):
    """Cast bench vise bolted near the back corner, jaws opening along y."""
    for s in (-1.0, 1.0):
        scene.disk([x + 0.062 * s, y, 0.0125], 0.0085, 0.007, STEEL, n=6)
        scene.disk([x + 0.062 * s, y, 0.0168], 0.0050, 0.004, STEEL)
    scene.disk([x, y, 0.0045], 0.082, 0.009, CAST, "satin", n=56)
    scene.disk([x, y, 0.026], 0.052, 0.036, CAST, "satin", n=48)
    scene.bevel([x, y + 0.012, 0.066], [0.072, 0.150, 0.050], 0.010, CAST, "satin")
    scene.bevel([x, y + 0.045, 0.104], [0.108, 0.046, 0.050], 0.008, CAST, "satin")
    scene.bevel([x, y - 0.056, 0.098], [0.108, 0.040, 0.062], 0.008, CAST, "satin")
    scene.bevel([x, y - 0.080, 0.062], [0.046, 0.075, 0.036], 0.006, CAST, "satin")
    for at in (0.0205, -0.0345):
        scene.bevel([x, y + at, 0.121], [0.104, 0.008, 0.024], 0.0012, CHROME)
    scene.disk([x, y - 0.128, 0.062], 0.0105, 0.040, CHROME, axis="y")
    scene.disk([x, y - 0.150, 0.062], 0.0150, 0.022, OXIDE, axis="y")
    bar = [[x - 0.070, y - 0.150, 0.030], [x + 0.070, y - 0.150, 0.094]]
    scene.wire(np.linspace(*bar, 6), 0.0042, CHROME)
    for end in bar:
        scene.disk(end, 0.0072, 0.012, CHROME)


def can(scene, x, y, z, color):
    scene.disk([x, y, z + 0.062], 0.033, 0.124, color, "satin", n=48)
    scene.disk([x, y, z + 0.034], 0.0332, 0.030, (0.56, 0.53, 0.44), "satin", n=48)
    scene.disk([x, y, z + 0.1255], 0.0342, 0.003, CHROME, n=48)
    scene.disk([x, y, z + 0.134], 0.0150, 0.016, BLACK, "rubber", n=28)
    scene.wire(np.array([[x, y, z + 0.142], [x - 0.004, y + 0.002, z + 0.200]]), 0.0016, (0.55, 0.05, 0.03))


def dress(scene):
    """Wall, tool board, rear ledge and bench clutter on the side the service camera faces."""
    scene.parent = ROOT
    box = scene.box
    box([WALL + 0.05, 0.0, 0.72], [0.10, 5.0, 2.90], (0.50, 0.49, 0.44), "plaster")
    box([WALL - 0.004, 0.0, FLOOR + 0.36], [0.008, 5.0, 0.72], (0.12, 0.16, 0.155), "plaster")
    # The board stands 40 mm off the wall on battens screwed through its face.
    box([BOARD + 0.003, 0.0, 0.41], [0.006, 1.829, 0.762], (0.135, 0.190, 0.180), "pegboard")
    for z in (0.052, 0.41, 0.768):
        box([0.5 * (BOARD + 0.006 + WALL), 0.0, z], [WALL - BOARD - 0.006, 1.80, 0.034], TIMBER, "satin")
        for y in np.arange(-0.84, 0.85, 0.42):
            scene.disk([BOARD - 0.0008, y, z], 0.0062, 0.0018, CHROME, axis="x", n=20)
    # Rear ledge level with the bench, on its own legs and clear of the arm base.
    box([1.0095, 0.0, LEDGE - 0.0135], [0.177, 1.829, 0.027], (0.20, 0.215, 0.215), "satin")
    box([0.9195, 0.0, LEDGE - 0.0130], [0.0025, 1.829, 0.028], ZINC)
    for y in (-0.88, 0.0, 0.88):
        for x in (0.940, 1.080):
            box([x, y, 0.5 * (FLOOR + LEDGE - 0.027)], [0.03, 0.03, LEDGE - 0.027 - FLOOR], OXIDE)

    for j, length in enumerate((0.205, 0.188, 0.170, 0.154, 0.139, 0.126, 0.114)):
        spanner(scene, 0.560 - 0.040 * j, 0.262, length)
    pliers(scene, 0.255, 0.262, (0.030, 0.105, 0.225))
    pliers(scene, 0.180, 0.262, (0.50, 0.30, 0.015))
    blanks(scene, -0.040, 0.185)
    hammer(scene, -0.255, 0.330)
    box([BOARD - 0.024, -0.450, 0.232], [0.048, 0.235, 0.006], OXIDE)
    box([BOARD - 0.003, -0.450, 0.246], [0.006, 0.235, 0.034], OXIDE)
    for j, c in enumerate(((0.55, 0.32, 0.012), (0.020, 0.022, 0.026), (0.55, 0.32, 0.012),
                           (0.016, 0.115, 0.20), (0.020, 0.022, 0.026))):
        driver(scene, -0.360 - 0.045 * j, 0.235, 0.165 - 0.017 * j, c)

    rng = np.random.default_rng(77)
    for j, y in enumerate((0.225, 0.112, -0.001, -0.114)):
        parts_bin(scene, 0.995, y, BIN, (ZINC, BLANK, OXIDE, ZINC)[j], rng)
    can(scene, 1.020, -0.310, LEDGE, (0.035, 0.12, 0.17))
    can(scene, 0.975, -0.385, LEDGE, (0.32, 0.29, 0.22))
    box([1.000, 0.480, LEDGE + 0.045], [0.150, 0.260, 0.090], (0.045, 0.075, 0.070), "satin")
    box([1.000, 0.480, LEDGE + 0.064], [0.153, 0.263, 0.0025], BLACK, "rubber")
    for y in (0.400, 0.560):
        box([0.9235, y, LEDGE + 0.061], [0.004, 0.022, 0.026], CHROME)

    if scene.free:
        # Work mat under the motion; it lies a little askew. The fixture stands on bare wood.
        slab = tm.creation.box(extents=[*MAT, 0.003])
        scene.parent = ROOT + "/mat"
        pose = UsdGeom.Xform.Define(scene.s, scene.parent)
        pose.AddTranslateOp().Set(Gf.Vec3d(0.055, -0.020, 0.0016))
        pose.AddRotateZOp().Set(0.9)
        scene.mesh(slab.vertices, slab.faces, (1.0, 1.0, 1.0), "mat")
        scene.parent = ROOT

    vise(scene, 0.470, 0.470)
    # Loose items on the bench: a steel rule, a flat file and a lid of screws.
    scene.box([0.330, -0.470, 0.0006], [0.300, 0.028, 0.0011], CHROME)
    scene.bevel([0.470, -0.545, 0.0030], [0.200, 0.020, 0.0050], 0.0012, OXIDE)
    scene.disk([0.330, -0.545, 0.0125], 0.0125, 0.095, TIMBER, "satin", axis="x", n=28)
    lid = np.array([0.245, 0.400, 0.0])
    scene.disk(lid + [0, 0, 0.0008], 0.043, 0.0016, CHROME, n=48)
    rim = np.linspace(0.0, 2.0 * np.pi, 49)
    scene.wire(np.c_[0.043 * np.cos(rim), 0.043 * np.sin(rim), 0.0055 + 0 * rim] + lid, 0.0045, CHROME)
    for px, py, a in rng.uniform([-0.026, -0.026, 0], [0.026, 0.026, 2 * np.pi], (24, 3)):
        way = np.array([np.cos(a), np.sin(a), 0.0])
        at = lid + [px, py, 0.0050]
        scene.wire(np.array([at - 0.007 * way, at + 0.007 * way]), 0.0017, BLANK)
        scene.wire(np.array([at + 0.007 * way, at + 0.0088 * way]), 0.0033, BLANK)
