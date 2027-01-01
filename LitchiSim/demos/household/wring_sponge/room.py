"""Kitchen wash station, with the props beyond the robots' swept volume."""

import numpy as np
import trimesh

from demos.household.bead_sweeping.tools import rounded
from litchisim.render.ovrtx.workshop import tube

from .finishes import hardware, stone, texture
from .skin import faces


def counter(sc):
    from pathlib import Path

    lighting(Path(sc.s.GetRootLayer().realPath).with_name("desk.usda"))
    stone(sc, sc.coat((0.351, 0.207, 0.122), "rubber"))
    rng = np.random.default_rng(251)
    sc.parent = "/World/Tile"
    _backsplash(sc, rng)
    sc.parent = "/World/Sink"
    _drainer(sc)
    sc.parent = "/World/Shelf"
    _shelf(sc)
    hardware(sc, STEEL)
    sc.parent = "/World/Soap"
    _soap(sc)
    sc.parent = "/World/Towel"
    _towel(sc)
    sc.parent = "/World"


def lighting(path):
    from pxr import Gf, Usd, UsdGeom, UsdLux

    stage = Usd.Stage.CreateNew(str(path))
    dome = UsdLux.DomeLight.Define(stage, "/Ambient")
    dome.CreateIntensityAttr(235.0)
    key = UsdLux.DistantLight.Define(stage, "/Sky")
    key.CreateIntensityAttr(897.0)
    key.CreateColorAttr((1.0, 0.908, 0.791))
    key.CreateAngleAttr(13.0)
    UsdGeom.Xformable(key).AddRotateXYZOp().Set((23.0, -32.0, -15.0))
    # Window reflections make the shallow waves visible from both sides.
    for i, (x, y, z, width, height, power) in enumerate(
        [
            (0.018, -0.562, 0.240, 0.046, 0.313, 2440.0),
            (0.475, -0.545, 0.409, 0.428, 0.487, 1370.0),
            (-0.670, 0.028, 0.538, 0.174, 0.504, 2910.0),
            (-0.670, 0.243, 0.538, 0.174, 0.504, 2910.0),
            (0.50, -0.006, 0.421, 0.094, 0.314, 3880.0),
            (0.50, 0.120, 0.421, 0.092, 0.314, 3530.0),
            (-0.432, 0.388, 0.391, 0.069, 0.356, 4150.0),
            (0.408, 0.412, 0.527, 0.113, 0.31, 1860.0),
        ]
    ):
        area = UsdLux.RectLight.Define(stage, "/TallWindow" + str(i))
        area.CreateWidthAttr(width)
        area.CreateHeightAttr(height)
        area.CreateIntensityAttr(power)
        area.CreateColorAttr((0.91, 0.96, 1.0))
        xform = Gf.Matrix4d().SetLookAt(
            Gf.Vec3d(x, y, z),
            Gf.Vec3d(0.0, -0.10, 0.047),
            Gf.Vec3d(0.0, 0.0, 1.0),
        )
        UsdGeom.Xformable(area).AddTransformOp().Set(xform.GetInverse())
    stage.GetRootLayer().Save()


STEEL = (0.45, 0.475, 0.488)
OAK = (0.335, 0.158, 0.063)
CHALK = (0.726, 0.694, 0.598)
BAND = (0.022, 0.090, 0.099)


def _backsplash(sc, rng):
    # Cut the end tiles to fit the inside corner.
    from pxr import UsdShade

    for axis, sign, wall in [(1, 1, 0.662), (0, -1, 0.854), (0, 1, 0.854)]:
        centre = [0.0, 0.0, 0.45]
        centre[axis] = sign * wall
        size = [1.694, 1.29, 1.2]
        size[axis] = 0.014
        sc.box(centre, size, (0.39, 0.382, 0.34), "rubber")
        end = size[1 - axis] / 2
        for row in range(13):
            for j in range(-6, 7):
                mid = (j + 0.5 * (row % 2)) * 0.15
                a, b = max(-end, mid - 0.0739), min(end, mid + 0.0739)
                if b <= a:
                    continue
                tile = centre.copy()
                tile[2] = 0.075 * (row + 0.5)
                tile[axis] -= sign * 0.012
                tile[1 - axis] = (a + b) / 2
                dims = [b - a, b - a, 0.0728]
                dims[axis] = 0.010
                shade = (0.84, 1.0, 1.07, 0.955)[rng.integers(4)]
                color = tuple(shade * np.array([0.118, 0.223, 0.214]))
                sc.box(tile, dims, color, "")
                surface = sc.coat(color, "").GetPath().AppendChild("surface")
                glaze = UsdShade.Shader.Get(sc.s, surface)
                glaze.GetInput("roughness").Set(0.19 + (1.0 - shade) * 0.27)
        lip = centre.copy()
        lip[axis] -= sign * 0.021
        lip[2] = 0.006
        size[axis], size[2] = 0.008, 0.012
        if axis == 1:
            size[0] = 1.658
        sc.box(lip, size, (0.49, 0.483, 0.429), "rubber")


def _turned(sc, origin, profile, color, finish=""):
    obj = trimesh.creation.revolve(np.array(profile) * 0.001, sections=80)
    sc.mesh(obj.vertices + np.array(origin) * 0.001, obj.faces, color, finish, smooth=True)


def _drainer(sc):
    # Free-standing basin in front, embossed drainboard and mixer behind.
    rounded(sc, [312, 434, 5], [451, 207, 10], 20, STEEL, "metal", 3)
    for x in np.arange(111, 524, 14):
        rounded(sc, [x, 434, 11.4], [6, 173, 2.8], 3, STEEL, "metal", 1.25)

    foot = [153, 577, 0]
    _turned(sc, foot, [(0, 0), (30, 0), (30, 3), (28, 5), (22, 5),
                       (21, 9), (21, 101), (19, 109), (14, 111), (14, 114),
                       (10, 114), (10, 186)], STEEL, "metal")
    t = np.linspace(0, np.pi, 64)
    spine = np.c_[153 + 13 * (1 - np.cos(t)), 492 + 85 * np.cos(t), 186 + 86 * np.sin(t)]
    spine = np.vstack((spine, [179, 407, 165]))
    sc.mesh(*tube(spine * 0.001, 0.010, n=36), STEEL, "metal", smooth=True)
    for z, r, h, color in [(164, 11, 2, BAND), (154, 12, 18, STEEL), (144, 9, 2, BAND)]:
        sc.disk([0.179, 0.407, z * 0.001], r * 0.001, h * 0.001, color, "metal")
    sc.disk([0.192, 0.577, 0.064], 0.018, 0.056, STEEL, "metal", "x")
    sc.disk([0.212, 0.577, 0.115], 0.005, 0.070, STEEL, "metal")
    sc.disk([0.206, 0.577, 0.064], 0.0185, 0.002, BAND, "metal", "x")
    _plates(sc, 418, 434, 12.8, 4)
    _cup(sc, [189, 431, 12.8], CHALK)


def _plates(sc, x, y, bottom, count):
    for i in range(count):
        centre = [x + 1.8 * np.cos(i * 3.9), y + 1.2 * np.sin(i * 4.1), bottom + i * 9]
        _turned(sc, centre, [(0, 4), (45, 4), (46, 0), (49, 0), (51, 4), (57, 5),
                             (73, 11), (90, 21), (91, 23), (89, 25), (85, 24),
                             (69, 15), (55, 9), (0, 9)], CHALK)
        _turned(sc, centre, [(90.6, 21.9), (91.2, 22.9), (90.4, 23.9)], BAND)


def _cup(sc, centre, color):
    _turned(sc, centre, [(0, 3), (29, 3), (30, 0), (34, 0), (35, 5), (39, 10),
                         (41, 89), (40, 92), (37, 92), (36, 89), (34, 15),
                         (30, 10), (0, 10)], color)
    t = np.linspace(-np.pi / 2, np.pi / 2, 36)
    handle = np.c_[37 + 26 * np.cos(t), 4 * np.cos(t), 49 + 27 * np.sin(t)]
    sc.mesh(*tube((handle + centre) * 0.001, 0.0055, n=16), color, smooth=True)


def _shelf(sc):
    rounded(sc, [-764, 202, 242], [146, 765, 24], 6, OAK, "rubber", 3)
    for y in (-96, 485):
        sc.box([-0.825, y * 0.001, 0.185], [0.024, 0.018, 0.09], BAND, "metal")
        sc.box([-0.754, y * 0.001, 0.221], [0.118, 0.018, 0.018], BAND, "metal")
    for y, color in [(56, CHALK), (165, BAND), (289, CHALK)]:
        _cup(sc, [-764, y, 254], color)
    sc.parent = "/World/Dishes"
    _plates(sc, -482, -112, 0, 5)


def _soap(sc):
    """Tinted pump with a wraparound botanical seal and a ribbed soap dish."""
    from pxr import UsdShade

    amber = (0.155, 0.046, 0.009)
    brass = (0.49, 0.292, 0.114)
    ink = (0.037, 0.099, 0.076)
    paper = (0.749, 0.666, 0.50)
    p = [-62, 472, 0]
    _turned(sc, p, [(0, 0), (34, 0), (37, 1), (39, 4), (39, 105),
                    (38, 113), (35, 118), (30, 122), (20, 125), (15, 126),
                    (15, 135), (0, 135)], amber)
    surface = UsdShade.Shader.Get(sc.s, sc.coat(amber, "").GetPath().AppendChild("surface"))
    surface.GetInput("roughness").Set(0.13)
    _turned(sc, p, [(39.1, 21), (39.1, 91)], paper, "rubber")
    for z in (25, 27, 85):
        _turned(sc, p, [(39.25, z), (39.25, z + 1.15)], ink)
    for i in range(4):
        a = 0.5 * i * np.pi - 1.04
        u, v = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
        for side in (-1, 1):
            for j in range(3):
                t = np.linspace(0, np.pi, 11)
                offset = (0.5 + 6 * np.sin(t / 2)) * side
                xy = np.outer(np.sqrt(39.6**2 - offset**2), u) + np.outer(offset, v)
                leaf = np.c_[xy, 48 + j * 7 + 6 * (1 - np.cos(t))]
                sc.mesh(*tube((leaf + p) * 0.001, 0.00145, n=8), ink, smooth=True)
    for z, r, h, c in [(142, 18.5, 14, brass), (154, 7, 10, BAND), (163, 12, 8, brass)]:
        sc.disk([-0.062, 0.472, z * 0.001], r * 0.001, h * 0.001, c, "metal")
    rounded(sc, [-78, 472, 171], [63, 16, 8], 7, brass, "metal", 3)
    sc.disk([-0.102, 0.472, 0.163], 0.004, 0.008, brass, "metal")

    rounded(sc, [-62, 345, 5], [96, 115, 10], 23, BAND, "", 4.5)
    for y in np.arange(307, 384, 9.5):
        rounded(sc, [-62, y, 11.5], [77, 4.5, 3], 2, CHALK, "", 1.35)
    rounded(sc, [-62, 345, 26], [65, 92, 26], 22, (0.79, 0.536, 0.288), "rubber", 12)


def _towel(sc):
    """A folded cotton tea towel, clear of the basin and both arms."""
    from pxr import Sdf, UsdGeom, Vt

    # One textile path through three folds. Keep the weave continuous.
    sections = []
    for i in range(4):
        sign = (-1) ** i
        x = np.linspace(-112, 112, 114)
        sections.append(np.c_[sign * x, np.full_like(x, 2.3 * i)])
        if i < 3:
            t = np.linspace(0, np.pi, 10)[1:-1]
            sections.append(np.c_[sign * (112 + 1.15 * np.sin(t)), 1.15 + 2.3 * i - 1.15 * np.cos(t)])
    path = np.vstack(sections)
    length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    y, u = np.meshgrid(np.linspace(-77, 77, 92), length)
    x, z = path[:, 0:1], path[:, 1:2]
    h = z / 6.9
    z = z + h * (1.9 + 0.65 * np.cos(y * 0.15 + x * 0.02) + 1.2 * np.sin(x * 0.076 + y * 0.06))
    z += 0.7 * np.exp(-((np.abs(y) - 74) / 2.1) ** 2)
    x = x + 2 * np.sin(y * 0.038) + 5.5 * h
    y_offset = y + h * (2.1 * np.cos(x * 0.042) - 4.5)
    xyz = np.stack((x, y_offset, z), axis=-1).reshape(-1, 3)
    a = -0.19
    xyz[:, :2] = xyz[:, :2] @ [[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]]
    cloth = (0.479, 0.53, 0.528)
    mesh = sc.geo((xyz + [303, -344, 0]) * 0.001, faces(*y.shape), cloth, "rubber", sc.parent, True)
    st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
        "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex
    )
    uv = np.stack((u / 225, 0.5 + y / 154), axis=-1)
    st.Set(Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(uv.reshape(-1, 2), "f")))
    j, i = np.mgrid[:1024, :1536]
    d = np.minimum(j, 1023 - j)
    pattern = ((d > 74) & (d < 115)) | (abs(d - 52) < 6) | (abs(d - 136) < 6)
    weave = 0.175 * np.sin(2 * np.pi * i / 6) * np.sin(2 * np.pi * j / 6)
    weave += 0.036 * np.cos(2 * np.pi * j / 9)
    weave += np.random.default_rng(667).normal(0, 0.046, d.shape)
    rgb = np.where(pattern[..., None], [0.16, 0.30, 0.331], [0.768, 0.744, 0.703])
    mat = sc.coat(cloth, "rubber")
    texture(sc, mat, "diffuseColor", "linen", rgb + weave[..., None])
    dy, dx = np.gradient(weave)
    texture(sc, mat, "normal", "weave", np.stack((0.5 - dx, 0.5 + dy, np.ones_like(dx)), axis=2))
