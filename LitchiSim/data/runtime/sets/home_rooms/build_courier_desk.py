"""Build the render-only study for ``household/courier_bag`` (``courier_desk.usda`` beside this file).

    python data/runtime/sets/home_rooms/build_courier_desk.py      # from the LitchiSim directory

A small study on a sunny afternoon: the robot's desk stands against a plastered wall, a casement window on its left
side throws the sun across the desk, a sideboard and a rug furnish the room, and the desk carries a lit lamp, books, a
mug, pens, scissors, keys and tape. Everything lives under ``/Environment``, nothing is simulated and nothing comes
within 2 cm of the arms' swept volume. The desk top, the cartons and the framed print are drawn with the shot
(``courier_bag/props.py``). Textures and the HDRI are Poly Haven (CC0; see SOURCES.md). Deterministic.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade
from scipy.spatial.transform import Rotation
import trimesh

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3]))
from demos.household.courier_bag.export_replay import _linear  # noqa: E402
from litchisim.render.ovrtx.film import write_mesh  # noqa: E402
from litchisim.render.ovrtx.solids import box_uv, crease_normals, grid_faces, unit  # noqa: E402

FLOOR, CEIL = -0.75, 1.85                      # the desk top is z = 0
XB, XF, YL, YR = -0.56, 2.6, -1.9, 1.15        # back wall (behind the robot), front (behind the camera), left, right
WINDOW = (-0.46, 1.10, 0.14, 1.78)             # the casement in the right wall: x and z ranges
SUN = (82.0, 44.0)                             # azimuth and elevation (deg)
LIGHT = dict(sky=800.0, window=7000.0, sun=1900.0, front=3400.0, lamp=280000.0)
E = '/Environment'


def tex(name):
    return {k: f'./textures/{name}/{name}_{s}_2k.jpg' for k, s in (('diff', 'diff'), ('rough', 'rough'), ('nor', 'nor_gl'))}


# ---------------------------------------------------------------- shapes: (vertices, triangles)

def hull(points):
    m = trimesh.convex.convex_hull(np.asarray(points, float))
    return np.asarray(m.vertices), np.asarray(m.faces)


def box(size, r=0.004, n=3):
    """A box about the origin with its edges rounded to radius r."""
    r = min(r, 0.49 * min(size))
    a = np.linspace(0, np.pi / 2, n + 1)
    arc = np.array([[np.sin(p) * np.cos(q), np.sin(p) * np.sin(q), np.cos(p)] for p in a for q in a])
    half = np.asarray(size) / 2 - r
    return hull([(half + r * arc[k]) * s for s in np.array(np.meshgrid([-1, 1], [-1, 1], [-1, 1])).T.reshape(-1, 3)
                 for k in range(len(arc))])


def lathe(profile, n=56):
    """A solid of revolution about z from (radius, z) points."""
    p = np.asarray(profile, float)
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    v = np.stack([p[:, :1] * np.cos(a), p[:, :1] * np.sin(a), p[:, 1:] * np.ones(n)], -1).reshape(-1, 3)
    i, j = np.meshgrid(np.arange(len(p) - 1), np.arange(n), indexing='ij')
    a0, a1, b0, b1 = i * n + j, i * n + (j + 1) % n, (i + 1) * n + j, (i + 1) * n + (j + 1) % n
    return v, np.concatenate([np.stack([a0, a1, b1], -1).reshape(-1, 3), np.stack([a0, b1, b0], -1).reshape(-1, 3)])


def sweep(path, a, b=None, n=14, closed=False):
    """An elliptic tube (half axes a sideways, b up) along a polyline."""
    p = np.asarray(path, float)
    b = a if b is None else b
    t = np.gradient(p, axis=0) if not closed else np.roll(p, -1, 0) - np.roll(p, 1, 0)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    up = np.array([0, 0, 1.0]) if abs(t[:, 2]).max() < 0.9 else np.array([0.31, 0.95, 0.05])
    s = np.cross(t, up)
    s /= np.linalg.norm(s, axis=1, keepdims=True)
    w = np.cross(s, t)
    q = np.linspace(0, 2 * np.pi, n, endpoint=False)
    v = (p[:, None] + a * np.cos(q)[:, None] * s[:, None] + b * np.sin(q)[:, None] * w[:, None]).reshape(-1, 3)
    m = len(p) if closed else len(p) - 1
    i, j = np.meshgrid(np.arange(m), np.arange(n), indexing='ij')
    k = (i + 1) % len(p)
    f = [np.stack([i * n + j, k * n + j, k * n + (j + 1) % n], -1).reshape(-1, 3),
         np.stack([i * n + j, k * n + (j + 1) % n, i * n + (j + 1) % n], -1).reshape(-1, 3)]
    if not closed:
        for c, rev in ((0, 1), (len(p) - 1, 0)):
            v = np.concatenate([v, p[c:c + 1]])
            ring = c * n + np.arange(n)
            f.append(np.stack([np.full(n, len(v) - 1), *((np.roll(ring, -1), ring) if rev else (ring, np.roll(ring, -1)))], -1))
    return v, np.concatenate(f)


def arc(cx, cy, rx, ry, a0, a1, n=24):
    a = np.radians(np.linspace(a0, a1, n))
    return np.stack([cx + rx * np.cos(a), cy + ry * np.sin(a), np.zeros(n)], -1)


def drape(width, height, folds, depth, rng):
    """A hanging curtain in the x-z plane: soft vertical folds, deeper towards the hem."""
    nx, nz = 160, 24
    u, v = np.meshgrid(np.linspace(0, 1, nx), np.linspace(0, 1, nz))
    phase = np.interp(np.linspace(0, 1, nx), np.linspace(0, 1, folds + 1), np.cumsum(rng.uniform(0.7, 1.3, folds + 1)))
    y = depth * np.sin(2 * np.pi * phase)[None] * (0.45 + 0.55 * v)
    p = np.stack([u * width, y, -v * height], -1).reshape(-1, 3)
    return p, grid_faces(nz, nx)


class Builder:
    def __init__(self):
        self.stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(self.stage, 'Z')
        UsdGeom.SetStageMetersPerUnit(self.stage, 1.0)
        self.stage.SetDefaultPrim(UsdGeom.Xform.Define(self.stage, E).GetPrim())
        UsdGeom.Scope.Define(self.stage, f'{E}/Looks')

    def _surface(self, name):
        mat = UsdShade.Material.Define(self.stage, f'{E}/Looks/{name}')
        s = UsdShade.Shader.Define(self.stage, f'{E}/Looks/{name}/Surface')
        s.CreateIdAttr('UsdPreviewSurface')
        mat.CreateSurfaceOutput().ConnectToSource(s.ConnectableAPI(), 'surface')
        return mat, s

    def color(self, name, rgb, roughness=0.6, metallic=0.0, clearcoat=0.0):
        """A plain material; ``rgb`` is sRGB."""
        mat, s = self._surface(name)
        s.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*map(float, _linear(rgb))))
        for key, value in (('roughness', roughness), ('metallic', metallic), ('clearcoat', clearcoat), ('opacity', 1.0)):
            s.CreateInput(key, Sdf.ValueTypeNames.Float).Set(float(value))
        return mat

    def textured(self, name, t, normal_scale, tint):
        mat, s = self._surface(name)
        base = f'{E}/Looks/{name}'
        r = UsdShade.Shader.Define(self.stage, f'{base}/st')
        r.CreateIdAttr('UsdPrimvarReader_float2')
        r.CreateInput('varname', Sdf.ValueTypeNames.Token).Set('st')
        st = r.CreateOutput('result', Sdf.ValueTypeNames.Float2)

        def node(n, file, cs, scale=None, bias=None):
            x = UsdShade.Shader.Define(self.stage, f'{base}/{n}')
            x.CreateIdAttr('UsdUVTexture')
            x.CreateInput('file', Sdf.ValueTypeNames.Asset).Set(file)
            x.CreateInput('st', Sdf.ValueTypeNames.Float2).ConnectToSource(st)
            x.CreateInput('wrapS', Sdf.ValueTypeNames.Token).Set('repeat')
            x.CreateInput('wrapT', Sdf.ValueTypeNames.Token).Set('repeat')
            x.CreateInput('sourceColorSpace', Sdf.ValueTypeNames.Token).Set(cs)
            for key, value in (('scale', scale), ('bias', bias)):
                if value is not None:
                    x.CreateInput(key, Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(*map(float, value)))
            return x
        s.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).ConnectToSource(
            node('Albedo', t['diff'], 'sRGB', (*tint, 1)).CreateOutput('rgb', Sdf.ValueTypeNames.Float3))
        s.CreateInput('roughness', Sdf.ValueTypeNames.Float).ConnectToSource(
            node('Roughness', t['rough'], 'raw').CreateOutput('r', Sdf.ValueTypeNames.Float))
        k = normal_scale
        n = node('Normal', t['nor'], 'raw', (2 * k, 2 * k, 2, 1), (-k, -k, -1, 0))
        s.CreateInput('normal', Sdf.ValueTypeNames.Normal3f).ConnectToSource(n.CreateOutput('rgb', Sdf.ValueTypeNames.Float3))
        return mat

    def add(self, path, shape, material, at=(0, 0, 0), turn=0.0, tile=1.0, tilt=None):
        """A shape with crease normals and box-projected UVs (``tile`` m), turned about z (deg; ``tilt`` (axis, deg)
        first) and moved to ``at``."""
        v, f = np.asarray(shape[0], float), np.asarray(shape[1])
        flat = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
        uv = box_uv(v[f].reshape(-1, 3) / tile + np.asarray(at, float) / tile, flat.repeat(3, axis=0)).reshape(-1, 3, 2)
        turned = Rotation.from_rotvec([0, 0, turn], degrees=True)
        if tilt:
            turned = turned * Rotation.from_rotvec(tilt[1] * unit(np.asarray(tilt[0], float)), degrees=True)
        n = turned.apply(crease_normals(v, f, 40.0).reshape(-1, 3)).reshape(-1, 3, 3)
        v = turned.apply(v) + at
        return write_mesh(self.stage, f'{E}/{path}', np.round(v, 5), f, np.round(n, 5), np.round(uv, 4), material)

    def span(self, path, x, y, z, material, tile=1.0, r=0.003):
        """A rounded box given by its x, y and z ranges."""
        lo, hi = np.array([x[0], y[0], z[0]], float), np.array([x[1], y[1], z[1]], float)
        return self.add(path, box(hi - lo, r), material, (lo + hi) / 2, tile=tile)

    def rect(self, path, width, height, center, rot_xyz, intensity, color=(1, 1, 1)):
        """A RectLight (emits along its local -Z), unseen by the camera."""
        r = UsdLux.RectLight.Define(self.stage, f'{E}/{path}')
        r.CreateWidthAttr(float(width))
        r.CreateHeightAttr(float(height))
        r.CreateIntensityAttr(float(intensity))
        r.CreateColorAttr(Gf.Vec3f(*color))
        x = UsdGeom.Xformable(r)
        x.AddTranslateOp().Set(Gf.Vec3d(*center))
        x.AddRotateXYZOp().Set(Gf.Vec3f(*rot_xyz))
        r.GetPrim().CreateAttribute('visibleInPrimaryRay', Sdf.ValueTypeNames.Bool).Set(False)


def room(b):
    floor = b.textured('floor_oak', tex('wood_floor'), 0.6, tint=(0.78, 0.74, 0.70))
    wall = b.textured('wall_plaster', tex('painted_plaster_wall'), 0.9, tint=(0.92, 0.88, 0.80))
    trim = b.color('trim_white', (0.87, 0.86, 0.83), 0.38)
    w = 0.1
    all_x, all_y, all_z = (XB - w, XF + w), (YL - w, YR + w), (FLOOR, CEIL)
    b.span('Floor', all_x, all_y, (FLOOR - 0.02, FLOOR), floor, 1.3)
    b.span('Ceiling', all_x, all_y, (CEIL, CEIL + 0.02), b.color('ceiling', (0.9, 0.89, 0.86), 0.9))
    b.span('WallBack', (XB - w, XB), all_y, all_z, wall, 1.7)
    b.span('WallLeft', (XB, XF), (YL - w, YL), all_z, wall, 1.7)
    b.span('WallFront', (XF, XF + w), all_y, all_z, wall, 1.7)
    x0, x1, z0, z1 = WINDOW
    around = ((XB, x0), all_z), ((x1, XF), all_z), ((x0, x1), (FLOOR, z0)), ((x0, x1), (z1, CEIL))
    for k, (x, z) in enumerate(around):
        b.span(f'WallRight{k}', x, (YR, YR + 0.16), z, wall, 1.7, r=0.002)
    b.span('SkirtBack', (XB, XB + 0.014), (YL, YR), (FLOOR, FLOOR + 0.08), trim)
    b.span('SkirtLeft', (XB, XF), (YL, YL + 0.014), (FLOOR, FLOOR + 0.08), trim)
    window(b, trim)
    socket(b)


def window(b, trim):
    """The casement (frame, a mullion, a glazing bar in each sash, the sill) and its curtains."""
    x0, x1, z0, z1 = WINDOW
    f = 0.05
    bars = [((x0, x0 + f), (z0, z1)), ((x1 - f, x1), (z0, z1)), ((x0, x1), (z0, z0 + f)), ((x0, x1), (z1 - f, z1)),
            ((0.29, 0.36), (z0, z1)), ((x0, x1), (1.16, 1.19))]
    for k, (x, z) in enumerate(bars):
        b.span(f'Window/bar{k}', x, (YR + 0.06, YR + 0.11), z, trim)
    b.span('Window/sill', (x0 - 0.05, x1 + 0.05), (YR - 0.05, YR + 0.06), (z0 - 0.03, z0), trim)
    linen = b.color('curtain_linen', (0.83, 0.79, 0.70), 0.95)
    rng = np.random.default_rng(3)
    # the left one is half drawn: the sun reaches the desk from x = 0.1 m on, the robot's base stands in its shade
    for k, (x, width) in enumerate(((x0 - 0.09, 0.795), (x1 - 0.12, 0.34))):
        b.add(f'Window/curtain{k}', drape(width, 2.2, round(18 * width) + 3, 0.028, rng), linen, (x, YR - 0.075, 1.82))
    b.add('Window/rail', sweep([[x0 - 0.1, 0, 0], [0.4, 0, 0], [x1 + 0.3, 0, 0]], 0.009),
          b.color('rail_black', (0.12, 0.12, 0.12), 0.4), (0, YR - 0.075, 1.83))


def socket(b):
    """A twin wall socket with the lamp's plug in it."""
    plate = b.color('socket_white', (0.88, 0.88, 0.86), 0.3)
    hole = b.color('socket_hole', (0.06, 0.06, 0.06), 0.6)
    slots = (-0.009, 0.162, 0.004), (0.009, 0.162, 0.004), (0.0, 0.128, 0.0045), (-0.009, 0.12, 0.0045), (0.009, 0.12, 0.0045)
    for k, y in enumerate((-0.665, -0.755)):
        b.span(f'Socket/plate{k}', (XB, XB + 0.009), (y - 0.043, y + 0.043), (0.10, 0.186), plate, r=0.004)
        for j, (dy, z, half) in enumerate(slots):
            b.span(f'Socket/slot{k}_{j}', (XB + 0.008, XB + 0.0095), (y + dy - 0.0011, y + dy + 0.0011),
                   (z - half, z + half), hole, r=0.0003)
    black = b.color('cable_black', (0.07, 0.07, 0.07), 0.5)
    b.span('Socket/plug', (XB + 0.009, XB + 0.04), (-0.68, -0.65), (0.108, 0.136), black, r=0.006)
    t = np.linspace(0, 1, 30)[:, None]
    p = np.array([(XB + 0.04, -0.665, 0.122), (XB + 0.13, -0.66, 0.10), (-0.47, -0.60, -0.01), (-0.40, -0.50, 0.005)])
    cable = (1 - t) ** 3 * p[0] + 3 * t * (1 - t) ** 2 * p[1] + 3 * t ** 2 * (1 - t) * p[2] + t ** 3 * p[3]
    b.add('Socket/cable', sweep(cable, 0.0032, n=10), black)


def furniture(b):
    # nothing wears the walnut; it stays so that the baked layer is the committed one
    b.textured('walnut', tex('walnut_veneer'), 0.6, tint=(0.75, 0.70, 0.66))
    oak = b.textured('oak', tex('oak_veneer_01'), 0.6, tint=(0.86, 0.80, 0.72))
    steel = b.color('desk_steel', (0.10, 0.10, 0.105), 0.45, metallic=0.4)
    # the desk's frame under the shot's desk top
    for i, (x, y) in enumerate(((-0.45, -0.55), (-0.45, 0.55), (0.80, -0.55), (0.80, 0.55))):
        b.span(f'Desk/leg{i}', (x - 0.02, x + 0.02), (y - 0.02, y + 0.02), (FLOOR, -0.04), steel)
    for i, y in enumerate((-0.55, 0.55)):
        b.span(f'Desk/rail{i}', (-0.45, 0.80), (y - 0.015, y + 0.015), (-0.09, -0.04), steel)
    b.span('Desk/rail2', (-0.465, -0.435), (-0.55, 0.55), (-0.09, -0.04), steel)
    # a sideboard along the back wall, left of the desk: two doors, round knobs
    x, y, top = (XB + 0.015, -0.17), (-1.84, -0.70), -0.06
    b.span('Sideboard/top', x, (y[0] - 0.01, y[1] + 0.01), (top - 0.022, top), oak, 0.8)
    b.span('Sideboard/body', (x[0], x[1] - 0.02), y, (FLOOR + 0.10, top - 0.022), oak, 0.8)
    brass = b.color('knob_brass', (0.72, 0.56, 0.32), 0.32, metallic=1.0)
    knob = lathe([(0, 0.022), (0.009, 0.021), (0.013, 0.014), (0.006, 0.006), (0.006, 0)], 24)
    for i, dy in enumerate((0.52, 0.042)):
        y0 = y[0] + 0.004 + i * 0.57
        b.span(f'Sideboard/door{i}', (x[1] - 0.02, x[1] - 0.002), (y0, y0 + 0.562), (FLOOR + 0.105, top - 0.027), oak, 0.8)
        b.add(f'Sideboard/knob{i}', knob, brass, (x[1] - 0.002, y0 + dy, top - 0.16), tilt=((0, 1, 0), 90))
    foot = lathe([(0, 0), (0.011, 0), (0.017, 0.10), (0, 0.10)], 20)
    for i, (px, py) in enumerate((px, py) for py in (y[0] + 0.05, y[1] - 0.05) for px in (x[0] + 0.04, x[1] - 0.05)):
        b.add(f'Sideboard/foot{i}', foot, oak, (px, py, FLOOR), tile=0.8)
    # a flat-woven rug left of the desk
    rust = b.color('rug_rust', (0.47, 0.27, 0.20), 0.98)
    cream = b.color('rug_cream', (0.74, 0.67, 0.55), 0.98)
    b.span('Rug/field', (-0.02, 2.2), (-1.72, -0.74), (FLOOR, FLOOR + 0.008), rust, r=0.003)
    for k, y in enumerate((-1.60, -1.54, -0.92, -0.86)):
        b.span(f'Rug/band{k}', (-0.02, 2.2), (y - 0.014, y + 0.014), (FLOOR + 0.002, FLOOR + 0.0088), cream, r=0.002)


def lamp(b):
    """A weighted base, a stem and an enamel shade, lit."""
    enamel = b.color('lamp_green', (0.16, 0.25, 0.22), 0.28, clearcoat=0.4)
    white = b.color('lamp_white', (0.9, 0.88, 0.83), 0.5)
    brass = b.color('lamp_brass', (0.72, 0.56, 0.32), 0.3, metallic=1.0)
    x, y = -0.42, -0.64
    shade = [(0.028, 0.270), (0.034, 0.267), (0.058, 0.236), (0.088, 0.176), (0.090, 0.172)]
    for name, profile, n, material in (
            ('base', [(0, 0.018), (0.074, 0.018), (0.080, 0.014), (0.081, 0.0), (0, 0)], 56, enamel),
            ('stem', [(0.0055, 0.018), (0.0055, 0.255), (0, 0.255)], 20, brass), ('shade', shade, 56, enamel),
            ('shade_inside', [(r - 0.0016, z - 0.0012) for r, z in shade], 56, white),
            ('finial', [(0, 0.290), (0.007, 0.285), (0.007, 0.271), (0.028, 0.270)], 24, brass)):
        b.add(f'Lamp/{name}', lathe(profile, n), material, (x, y, 0))
    bulb = UsdLux.SphereLight.Define(b.stage, f'{E}/Lamp/bulb')
    bulb.CreateRadiusAttr(0.022)
    bulb.CreateIntensityAttr(LIGHT['lamp'])
    bulb.CreateColorAttr(Gf.Vec3f(1.0, 0.72, 0.42))
    UsdGeom.Xformable(bulb).AddTranslateOp().Set(Gf.Vec3d(x + 0.026, y, 0.212))


def books(b):
    """Three of them, stacked askew."""
    page = b.color('book_page', (0.87, 0.83, 0.74), 0.9)
    x, y, z = -0.17, -0.47, 0.0
    for k, (colour, h, l, w, turn) in enumerate((((0.50, 0.19, 0.15), 0.031, 0.235, 0.165, 4),
                                                 ((0.80, 0.74, 0.62), 0.022, 0.22, 0.155, -7),
                                                 ((0.17, 0.25, 0.35), 0.027, 0.21, 0.145, 12))):
        cloth, middle = b.color(f'book_{k}', colour, 0.62), z + h / 2
        b.add(f'Books/block{k}', box((w - 0.008, l - 0.008, h - 0.005), 0.001), page, (x, y, middle), turn)
        for j, side in enumerate((-1, 1)):
            b.add(f'Books/cover{k}_{j}', box((w, l, 0.0026), 0.0011), cloth, (x, y, middle + side * (h / 2 - 0.0013)), turn)
        a = np.radians(turn)
        b.add(f'Books/spine{k}', box((0.004, l, h), 0.0018), cloth, (x + w / 2 * np.cos(a), y + w / 2 * np.sin(a), middle), turn)
        z += h


def mug_and_pens(b):
    glaze = b.color('mug_glaze', (0.83, 0.80, 0.74), 0.16, clearcoat=0.5)
    at = (0.03, -0.37, 0)
    b.add('Mug/body', lathe([(0, 0.004), (0.036, 0.004), (0.0375, 0.0), (0.040, 0.004), (0.0415, 0.02), (0.0415, 0.090),
                             (0.040, 0.0925), (0.0382, 0.090), (0.0380, 0.012), (0, 0.010)]), glaze, at)
    handle = arc(0.0, 0.0, 0.024, 0.029, -100, 100, 24)[:, [0, 2, 1]] + [0.0405, 0, 0.048]
    b.add('Mug/handle', sweep(handle, 0.0045, 0.0065), glaze, at, 35)
    b.add('Mug/coffee', lathe([(0, 0.071), (0.0381, 0.071)]), b.color('coffee', (0.13, 0.07, 0.04), 0.08), at)
    clay = b.color('cup_clay', (0.62, 0.40, 0.29), 0.75)
    x, y = -0.29, -0.36
    b.add('Pens/cup', lathe([(0, 0), (0.036, 0), (0.037, 0.002), (0.037, 0.098), (0.0345, 0.099), (0.034, 0.006), (0, 0.006)]),
          clay, (x, y, 0))
    pen = lathe([(0, 0.15), (0.0032, 0.149), (0.0038, 0.14), (0.0038, 0.0), (0, 0)], 14)
    for k, (colour, turn, lean) in enumerate((((0.10, 0.12, 0.2), 20, 13), ((0.75, 0.6, 0.2), 140, 15),
                                              ((0.12, 0.12, 0.12), 250, 11), ((0.6, 0.15, 0.12), 320, 14))):
        a = np.radians(turn)
        b.add(f'Pens/pen{k}', pen, b.color(f'pen_{k}', colour, 0.35), (x - 0.012 * np.cos(a), y - 0.012 * np.sin(a), 0.012),
              turn, tilt=((0, 1, 0), lean))


def scissors(b, steel):
    """Closed, with black bows."""
    x, y, turn = 0.235, -0.395, 118.0
    black = b.color('bow_black', (0.075, 0.075, 0.08), 0.42)
    for k, s in enumerate((-1, 1)):
        outline = (0, s * 0.001), (0, s * 0.010), (0.092, s * 0.0008), (0.085, 0), (-0.016, s * 0.008), (-0.016, -s * 0.004)
        low = 0.004 + 0.0012 * k, 0.0052 + 0.0012 * k
        b.add(f'Scissors/blade{k}', hull([(px, py, pz) for px, py in outline for pz in low]), steel, (x, y, 0), turn)
        bow = arc(-0.072, s * (0.021 + 0.002 * k), 0.026 + 0.004 * k, 0.0155 + 0.001 * k, 0, 360, 40)[:-1]
        c, d = np.cos(np.radians(s * 8)), np.sin(np.radians(s * 8))
        bow = bow @ np.array([[c, d, 0], [-d, c, 0], [0, 0, 1]])
        b.add(f'Scissors/bow{k}', sweep(bow, 0.0046, 0.0042, closed=True), black, (x, y, 0.0052), turn)
        shank = [[-0.012, s * 0.002, 0], [-0.03, s * 0.006, 0], [-0.049, s * 0.013, 0]]
        b.add(f'Scissors/shank{k}', sweep(shank, 0.0052, 0.004), black, (x, y, 0.0052), turn)
    screw = lathe([(0, 0.0086), (0.0035, 0.0084), (0.0042, 0.0074), (0.0042, 0.003), (0, 0.003)], 24)
    b.add('Scissors/screw', screw, steel, (x, y, 0))


def keys(b, steel):
    """Two on a ring with a leather tab."""
    x, y = 0.235, 0.165
    brass = b.color('key_brass', (0.74, 0.62, 0.38), 0.34, metallic=1.0)
    ring = sweep(arc(0, 0, 0.0135, 0.0135, 0, 360, 48)[:-1], 0.0009, closed=True, n=10)
    b.add('Keys/ring', ring, steel, (x, y, 0.0042), tilt=((1, 0, 0), 6))
    head = sweep(arc(0.020, 0, 0.0085, 0.0085, 0, 360, 36)[:-1], 0.0036, 0.0011, closed=True)
    for k, (metal, turn) in enumerate(((steel, 205), (brass, 238))):
        z, c, s = 0.0016 + 0.0024 * k, np.cos(np.radians(turn)), np.sin(np.radians(turn))
        b.add(f'Keys/head{k}', head, metal, (x, y, z), turn)
        b.add(f'Keys/shank{k}', box((0.030, 0.0072, 0.0021), 0.0004), metal, (x + 0.0455 * c, y + 0.0455 * s, z), turn)
        for j, (u, h) in enumerate(((0.040, 0.0030), (0.046, 0.0042), (0.052, 0.0026), (0.057, 0.0036))):
            v = 0.0036 + h / 2 - 0.0006
            b.add(f'Keys/tooth{k}_{j}', box((0.0036, h, 0.0019), 0.0003), metal, (x + u * c - v * s, y + u * s + v * c, z), turn)
    b.add('Keys/tab', box((0.058, 0.019, 0.0028), 0.0012), b.color('leather_tan', (0.55, 0.33, 0.19), 0.6),
          (x + 0.030, y + 0.028, 0.0022), 42)


def tape_roll(b):
    brown = b.color('tape_brown', (0.56, 0.38, 0.20), 0.2, clearcoat=0.6)
    card = b.color('tape_core', (0.70, 0.60, 0.46), 0.9)
    roll = [(0.0385, 0.0), (0.052, 0.0), (0.0526, 0.0008), (0.0526, 0.0452), (0.052, 0.046), (0.0385, 0.046)]
    b.add('Tape/roll', lathe(roll), brown, (0.395, 0.185, 0))
    b.add('Tape/core', lathe([(0.0385, 0.0455), (0.036, 0.0455), (0.036, 0.0005), (0.0385, 0.0005)]), card, (0.395, 0.185, 0))


def lights(b):
    """The garden sky, its daylight through the window, the sun, and a paler window far behind the camera."""
    dome = UsdLux.DomeLight.Define(b.stage, f'{E}/Sky')
    dome.CreateTextureFileAttr('./hdri/residential_garden_2k.hdr')
    dome.CreateTextureFormatAttr('latlong')
    dome.CreateIntensityAttr(LIGHT['sky'])
    UsdGeom.Xformable(dome).AddRotateZOp().Set(150.0)
    x0, x1, z0, z1 = WINDOW
    b.rect('WindowLight', x1 - x0, z1 - z0, ((x0 + x1) / 2, YR + 0.05, (z0 + z1) / 2), (-90, 0, 0), LIGHT['window'],
           (0.90, 0.95, 1.0))
    b.rect('FrontLight', 1.5, 1.5, (XF - 0.05, -0.6, 0.7), (0, 90, 0), LIGHT['front'], (0.95, 0.97, 1.0))
    sun = UsdLux.DistantLight.Define(b.stage, f'{E}/Sun')
    sun.CreateIntensityAttr(LIGHT['sun'])
    sun.CreateAngleAttr(0.9)
    sun.CreateColorAttr(Gf.Vec3f(1.0, 0.90, 0.77))
    az, el = np.radians(SUN)
    to_sun = Gf.Vec3d(float(np.cos(el) * np.cos(az)), float(np.cos(el) * np.sin(az)), float(np.sin(el)))
    UsdGeom.Xformable(sun).AddTransformOp().Set(Gf.Matrix4d(Gf.Rotation(Gf.Vec3d(0, 0, 1), to_sun), Gf.Vec3d(0)))


def build(out: Path):
    b = Builder()
    room(b)
    furniture(b)
    steel = b.color('steel_bright', (0.75, 0.75, 0.76), 0.24, metallic=1.0)
    lamp(b)
    books(b)
    mug_and_pens(b)
    scissors(b, steel)
    keys(b, steel)
    tape_roll(b)
    lights(b)
    b.stage.GetRootLayer().Export(str(out))


if __name__ == '__main__':
    build(HERE / 'courier_desk.usda')
    print('wrote', HERE / 'courier_desk.usda')
