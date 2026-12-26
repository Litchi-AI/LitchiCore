"""Build the render-only study corner for ``household/courier_bag`` (``courier_bag.usda`` beside this file).

    python data/runtime/sets/home_rooms/build_courier_bag.py

A home office around the robot's desk: wood floor, warm plaster walls, a window onto a garden (HDRI) behind the
robot, a bookshelf, a framed print and a low cabinet, daylight through the window and a soft ceiling panel. Everything lives under
``/Environment`` and nothing is simulated. The desk top, the shoebox and the riser are the shot's own props
(``courier_bag/render_look.py``). Textures and the HDRI are Poly Haven (CC0; see SOURCES.md). Deterministic.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade, Vt

HERE = Path(__file__).resolve().parent
FLOOR = -0.75     # the floor below the desk top (z = 0)
CEIL = FLOOR + 2.6
XB, YL, YR, XF = -1.15, -1.75, 1.45, 2.6   # back wall (behind the robot), left / right walls, front (behind camera)


def tex(name):
    return {k: f'./textures/{name}/{name}_{s}_2k.jpg' for k, s in (('diff', 'diff'), ('rough', 'rough'), ('nor', 'nor_gl'))}


class Builder:
    def __init__(self, path):
        self.path = path
        self.stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(self.stage, 'Z')
        UsdGeom.SetStageMetersPerUnit(self.stage, 1.0)
        self.root = UsdGeom.Xform.Define(self.stage, '/Environment')
        self.stage.SetDefaultPrim(self.root.GetPrim())
        UsdGeom.Scope.Define(self.stage, '/Environment/Looks')

    def _surface(self, name):
        mat = UsdShade.Material.Define(self.stage, f'/Environment/Looks/{name}')
        s = UsdShade.Shader.Define(self.stage, f'/Environment/Looks/{name}/Surface')
        s.CreateIdAttr('UsdPreviewSurface')
        mat.CreateSurfaceOutput().ConnectToSource(s.ConnectableAPI(), 'surface')
        return mat, s

    def color(self, name, rgb, roughness=0.6, metallic=0.0):
        mat, s = self._surface(name)
        s.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
        s.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(float(roughness))
        s.CreateInput('metallic', Sdf.ValueTypeNames.Float).Set(float(metallic))
        return mat

    def textured(self, name, t, normal_scale=0.6, roughness=None):
        mat, s = self._surface(name)
        base = f'/Environment/Looks/{name}'
        r = UsdShade.Shader.Define(self.stage, f'{base}/st')
        r.CreateIdAttr('UsdPrimvarReader_float2')
        r.CreateInput('varname', Sdf.ValueTypeNames.Token).Set('st')
        st = r.CreateOutput('result', Sdf.ValueTypeNames.Float2)

        def node(n, file, cs):
            x = UsdShade.Shader.Define(self.stage, f'{base}/{n}')
            x.CreateIdAttr('UsdUVTexture')
            x.CreateInput('file', Sdf.ValueTypeNames.Asset).Set(file)
            x.CreateInput('st', Sdf.ValueTypeNames.Float2).ConnectToSource(st)
            x.CreateInput('wrapS', Sdf.ValueTypeNames.Token).Set('repeat')
            x.CreateInput('wrapT', Sdf.ValueTypeNames.Token).Set('repeat')
            x.CreateInput('sourceColorSpace', Sdf.ValueTypeNames.Token).Set(cs)
            return x
        s.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).ConnectToSource(
            node('Albedo', t['diff'], 'sRGB').CreateOutput('rgb', Sdf.ValueTypeNames.Float3))
        if roughness is None:
            s.CreateInput('roughness', Sdf.ValueTypeNames.Float).ConnectToSource(
                node('Roughness', t['rough'], 'raw').CreateOutput('r', Sdf.ValueTypeNames.Float))
        else:
            s.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(float(roughness))
        n = node('Normal', t['nor'], 'raw')
        k = normal_scale
        n.CreateInput('scale', Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(2 * k, 2 * k, 2.0, 1))
        n.CreateInput('bias', Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(-k, -k, -1, 0))
        s.CreateInput('normal', Sdf.ValueTypeNames.Normal3f).ConnectToSource(n.CreateOutput('rgb', Sdf.ValueTypeNames.Float3))
        return mat

    def mesh(self, path, points, faces, uvs, material):
        m = UsdGeom.Mesh.Define(self.stage, path)
        m.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, p)) for p in points]))
        m.CreateFaceVertexCountsAttr([len(f) for f in faces])
        m.CreateFaceVertexIndicesAttr([int(i) for f in faces for i in f])
        m.CreateSubdivisionSchemeAttr('none')
        pv = UsdGeom.PrimvarsAPI(m).CreatePrimvar('st', Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying)
        pv.Set(Vt.Vec2fArray([Gf.Vec2f(*map(float, uv)) for uv in uvs]))
        lo, hi = np.min(points, 0), np.max(points, 0)
        m.CreateExtentAttr([Gf.Vec3f(*map(float, lo)), Gf.Vec3f(*map(float, hi))])
        UsdShade.MaterialBindingAPI.Apply(m.GetPrim()).Bind(material)
        return m

    def box(self, path, size, center, material, tile=1.0, rot_z=0.0):
        sx, sy, sz = (float(v) / 2 for v in size)
        c = np.asarray(center, float)
        ca, sa = math.cos(math.radians(rot_z)), math.sin(math.radians(rot_z))
        rot = np.array([[ca, -sa, 0], [sa, ca, 0], [0, 0, 1]])
        corners = np.array([[x, y, z] for z in (-sz, sz) for y in (-sy, sy) for x in (-sx, sx)])
        faces = {'-z': [0, 2, 3, 1], '+z': [4, 5, 7, 6], '-y': [0, 1, 5, 4], '+y': [2, 6, 7, 3],
                 '-x': [0, 4, 6, 2], '+x': [1, 3, 7, 5]}
        axes = {'-z': (0, 1), '+z': (0, 1), '-y': (0, 2), '+y': (0, 2), '-x': (1, 2), '+x': (1, 2)}
        fl, uvs = [], []
        for key, f in faces.items():
            a, b = axes[key]
            fl.append(f)
            uvs += [((corners[i][a] + c[a]) / tile, (corners[i][b] + c[b]) / tile) for i in f]
        return self.mesh(path, corners @ rot.T + c, fl, uvs, material)

    def rect(self, path, width, height, center, rot_xyz, intensity, color=(1, 1, 1)):
        """A RectLight (emits along its local -Z), unseen by the camera."""
        r = UsdLux.RectLight.Define(self.stage, path)
        r.CreateWidthAttr(float(width)); r.CreateHeightAttr(float(height))
        r.CreateIntensityAttr(float(intensity)); r.CreateColorAttr(Gf.Vec3f(*color))
        x = UsdGeom.Xformable(r)
        x.AddTranslateOp().Set(Gf.Vec3d(*center)); x.AddRotateXYZOp().Set(Gf.Vec3f(*rot_xyz))
        r.GetPrim().CreateAttribute('visibleInPrimaryRay', Sdf.ValueTypeNames.Bool).Set(False)
        return r


def wall_x(b, path, x, y_span, holes, material, facing):
    """A wall in the plane x = const from the floor to the ceiling, with rectangular openings (y0, y1, z0, z1)."""
    t = 0.1
    ys = sorted({*y_span, *[h[0] for h in holes], *[h[1] for h in holes]})
    k = 0
    for a, c in zip(ys, ys[1:]):
        spans = [(FLOOR, CEIL)]
        for h in holes:
            if h[0] <= a and c <= h[1]:
                spans = [s for lo, hi in spans for s in ((lo, min(hi, h[2])), (max(lo, h[3]), hi)) if s[1] - s[0] > 1e-6]
        for lo, hi in spans:
            b.box(f'{path}_{k}', (t, c - a, hi - lo), (x + facing * t / 2, (a + c) / 2, (lo + hi) / 2), material, 2.0)
            k += 1


def build(out: Path):
    b = Builder(out)
    E = '/Environment'
    floor = b.textured('floor_oak', tex('wood_floor'), 0.5)
    wall = b.textured('wall_plaster', tex('painted_plaster_wall'), 0.4)
    walnut = b.textured('walnut', tex('walnut_veneer'), 0.6)
    trim = b.color('trim_white', (0.85, 0.84, 0.8), 0.4)
    metal = b.color('desk_steel', (0.08, 0.08, 0.085), 0.45, metallic=0.6)
    b.box(f'{E}/Floor', (XF - XB + 0.4, YR - YL + 0.4, 0.02), ((XB + XF) / 2, (YL + YR) / 2, FLOOR - 0.01), floor, 1.4)
    b.box(f'{E}/Ceiling', (XF - XB + 0.4, YR - YL + 0.4, 0.02), ((XB + XF) / 2, (YL + YR) / 2, CEIL + 0.01), trim, 2.0)
    win = (-0.95, 0.35, FLOOR + 0.95, FLOOR + 2.25)   # the window behind the robot: y and z ranges
    wall_x(b, f'{E}/WallBack', XB, (YL, YR), [win], wall, -1)
    b.box(f'{E}/WallLeft', (XF - XB, 0.1, CEIL - FLOOR), ((XB + XF) / 2, YL - 0.05, (FLOOR + CEIL) / 2), wall, 2.0)
    b.box(f'{E}/WallRight', (XF - XB, 0.1, CEIL - FLOOR), ((XB + XF) / 2, YR + 0.05, (FLOOR + CEIL) / 2), wall, 2.0)
    b.box(f'{E}/WallFront', (0.1, YR - YL, CEIL - FLOOR), (XF + 0.05, (YL + YR) / 2, (FLOOR + CEIL) / 2), wall, 2.0)
    # window frame with one mullion each way, a sill, sheer curtains either side
    fw, d = 0.06, 0.12
    for name, (y0, y1, z0, z1) in dict(left=(win[0], win[0] + fw, win[2], win[3]), right=(win[1] - fw, win[1], win[2], win[3]),
                                       bottom=(win[0], win[1], win[2], win[2] + fw), top=(win[0], win[1], win[3] - fw, win[3]),
                                       mv=((win[0] + win[1]) / 2 - 0.02, (win[0] + win[1]) / 2 + 0.02, win[2], win[3]),
                                       mh=(win[0], win[1], (win[2] + win[3]) / 2 - 0.02, (win[2] + win[3]) / 2 + 0.02)).items():
        b.box(f'{E}/Window/{name}', (d, y1 - y0, z1 - z0), (XB - d / 2, (y0 + y1) / 2, (z0 + z1) / 2), trim, 0.5)
    b.box(f'{E}/Window/sill', (0.2, win[1] - win[0] + 0.12, 0.03), (XB + 0.06, (win[0] + win[1]) / 2, win[2] - 0.015), trim)
    b.box(f'{E}/SkirtBack', (0.018, YR - YL, 0.09), (XB + 0.009, (YL + YR) / 2, FLOOR + 0.045), trim)
    b.box(f'{E}/SkirtLeft', (XF - XB, 0.018, 0.09), ((XB + XF) / 2, YL + 0.009, FLOOR + 0.045), trim)
    # the desk's frame (its top is the shot's desk): dark steel legs and a rail
    for i, (x, y) in enumerate(((-0.45, -0.56), (-0.45, 0.56), (0.8, -0.56), (0.8, 0.56))):
        b.box(f'{E}/DeskLeg{i}', (0.05, 0.05, -FLOOR - 0.04), (x, y, (FLOOR - 0.04) / 2), metal)
    b.box(f'{E}/DeskRail', (0.04, 1.1, 0.06), (-0.45, 0.0, -0.08), metal)
    # a bookshelf on the left wall, books in muted cloth colours, a framed print over the desk's far end
    sx, sy = -0.7, YL + 0.17
    for k, z in enumerate((FLOOR + 0.02, FLOOR + 0.42, FLOOR + 0.82, FLOOR + 1.22, FLOOR + 1.62)):
        b.box(f'{E}/Shelf/board{k}', (0.85, 0.3, 0.025), (sx, sy, z), walnut, 0.6)
    for k, x in enumerate((sx - 0.43, sx + 0.43)):
        b.box(f'{E}/Shelf/side{k}', (0.025, 0.3, 1.63), (x, sy, FLOOR + 0.82), walnut, 0.6)
    rng = np.random.default_rng(4)
    palette = [(0.42, 0.16, 0.13), (0.15, 0.24, 0.33), (0.72, 0.66, 0.52), (0.2, 0.3, 0.22), (0.55, 0.5, 0.44),
               (0.12, 0.12, 0.13), (0.62, 0.42, 0.22), (0.78, 0.76, 0.7)]
    cloth = [b.color(f'book_{i}', c, 0.75) for i, c in enumerate(palette)]
    for k, z in enumerate((FLOOR + 0.42, FLOOR + 0.82, FLOOR + 1.22)):
        x, j = sx - 0.4, 0
        while x < sx + 0.3 - 0.1 * (k == 1):
            j += 1
            w, h = rng.uniform(0.022, 0.05), rng.uniform(0.2, 0.3)
            b.box(f'{E}/Shelf/book{k}_{j}', (w, rng.uniform(0.15, 0.22), h),
                  (x + w / 2, sy + 0.02, z + 0.0125 + h / 2), cloth[int(rng.integers(len(cloth)))])
            x += w + 0.002
    b.box(f'{E}/Shelf/box', (0.28, 0.24, 0.18), (sx + 0.22, sy, FLOOR + 0.02 + 0.0125 + 0.09),
          b.color('storage_box', (0.66, 0.58, 0.46), 0.85))
    b.box(f'{E}/Print/frame', (0.03, 0.62, 0.46), (XB + 0.015, YR - 0.55, FLOOR + 1.55), b.color('frame_black', (0.03, 0.03, 0.03), 0.4))
    b.box(f'{E}/Print/paper', (0.006, 0.54, 0.38), (XB + 0.033, YR - 0.55, FLOOR + 1.55), b.color('print_paper', (0.8, 0.74, 0.62), 0.9))
    # a low cabinet under the window, a plant pot on it
    b.box(f'{E}/Cabinet', (0.4, 0.9, 0.62), (XB + 0.22, YR - 0.5, FLOOR + 0.31), walnut, 0.6)
    b.box(f'{E}/Lamp/base', (0.16, 0.16, 0.02), (XB + 0.22, YR - 0.32, FLOOR + 0.63), b.color('lamp_brass', (0.7, 0.55, 0.3), 0.3, metallic=1.0))
    # light: a garden sky through the window, the window's daylight, the sun's patch, a warm ceiling panel
    d = UsdLux.DomeLight.Define(b.stage, f'{E}/Sky')
    d.CreateTextureFileAttr('./hdri/residential_garden_2k.hdr'); d.CreateTextureFormatAttr('latlong')
    d.CreateIntensityAttr(900.0)
    UsdGeom.Xformable(d).AddRotateZOp().Set(150.0)
    b.rect(f'{E}/WindowLight', win[3] - win[2], win[1] - win[0], (XB - 0.02, (win[0] + win[1]) / 2, (win[2] + win[3]) / 2),
           (0, -90, 0), 14000.0, color=(1.0, 0.97, 0.93))
    sun = UsdLux.DistantLight.Define(b.stage, f'{E}/Sun')
    sun.CreateIntensityAttr(1500.0); sun.CreateAngleAttr(1.5); sun.CreateColorAttr(Gf.Vec3f(1.0, 0.94, 0.84))
    UsdGeom.Xformable(sun).AddRotateXYZOp().Set(Gf.Vec3f(-20.0, -55.0, 10.0))
    b.rect(f'{E}/CeilingPanel', 1.0, 0.8, (0.3, -0.2, CEIL - 0.02), (0, 0, 0), 9000.0, color=(1.0, 0.93, 0.84))
    b.stage.GetRootLayer().Export(str(out))


if __name__ == '__main__':
    build(HERE / 'courier_bag.usda')
    print('wrote', HERE / 'courier_bag.usda')
