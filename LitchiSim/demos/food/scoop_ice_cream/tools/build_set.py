"""Build the render-only café corner for scoop_ice_cream (``data/runtime/scoop_ice_cream/set.usda``).

    python -m demos.food.scoop_ice_cream.tools.build_set

An oak table top (z = 0), a plaster back wall behind the robot with a large window onto a garden (HDRI), a side wall,
a wood floor, daylight through the window and a soft overhead panel. Everything lives under ``/Environment``; nothing
is simulated. Textures and the HDRI are the Poly Haven (CC0) files of ``data/runtime/sets/home_rooms`` (see its
SOURCES.md), referenced relatively. Deterministic.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade, Vt

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT/'data/runtime/scoop_ice_cream/set.usda'
TEX = '../sets/home_rooms/textures'
HDRI = '../sets/home_rooms/hdri/residential_garden_2k.hdr'
FLOOR, CEIL = -0.75, 1.95
XB, YL, YR = -1.25, -1.9, 1.5          # back wall (behind the robot), right / left walls (robot frame)


class Builder:
    def __init__(self):
        self.stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(self.stage, 'Z')
        UsdGeom.SetStageMetersPerUnit(self.stage, 1.0)
        self.stage.SetDefaultPrim(UsdGeom.Xform.Define(self.stage, '/Environment').GetPrim())
        self.looks = {}

    def textured(self, name, tex, roughness_scale=1.0):
        if name in self.looks:
            return self.looks[name]
        path = f'/Environment/Looks/{name}'
        m = UsdShade.Material.Define(self.stage, path)
        s = UsdShade.Shader.Define(self.stage, path+'/Surface')
        s.CreateIdAttr('UsdPreviewSurface')
        st = UsdShade.Shader.Define(self.stage, path+'/st')
        st.CreateIdAttr('UsdPrimvarReader_float2')
        st.CreateInput('varname', Sdf.ValueTypeNames.Token).Set('st')
        out = st.CreateOutput('result', Sdf.ValueTypeNames.Float2)
        for channel, suffix, target, kind in (('albedo', 'diff', 'diffuseColor', 'rgb'), ('rough', 'rough', 'roughness', 'r'),
                                              ('normal', 'nor_gl', 'normal', 'rgb')):
            t = UsdShade.Shader.Define(self.stage, f'{path}/{channel}')
            t.CreateIdAttr('UsdUVTexture')
            t.CreateInput('file', Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(f'{TEX}/{tex}/{tex}_{suffix}_2k.jpg'))
            t.CreateInput('sourceColorSpace', Sdf.ValueTypeNames.Token).Set('sRGB' if channel == 'albedo' else 'raw')
            t.CreateInput('st', Sdf.ValueTypeNames.Float2).ConnectToSource(out)
            t.CreateInput('wrapS', Sdf.ValueTypeNames.Token).Set('repeat')
            t.CreateInput('wrapT', Sdf.ValueTypeNames.Token).Set('repeat')
            if channel == 'normal':
                t.CreateInput('scale', Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(2, 2, 2, 1))
                t.CreateInput('bias', Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(-1, -1, -1, 0))
            if channel == 'rough':
                t.CreateInput('scale', Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(roughness_scale, 1, 1, 1))
            value_type = Sdf.ValueTypeNames.Normal3f if channel == 'normal' else (
                Sdf.ValueTypeNames.Color3f if kind == 'rgb' else Sdf.ValueTypeNames.Float)
            s.CreateInput(target, value_type).ConnectToSource(
                t.CreateOutput(kind, Sdf.ValueTypeNames.Float3 if kind == 'rgb' else Sdf.ValueTypeNames.Float))
        m.CreateSurfaceOutput().ConnectToSource(s.ConnectableAPI(), 'surface')
        self.looks[name] = m
        return m

    def color(self, name, rgb, roughness):
        path = f'/Environment/Looks/{name}'
        m = UsdShade.Material.Define(self.stage, path)
        s = UsdShade.Shader.Define(self.stage, path+'/Surface')
        s.CreateIdAttr('UsdPreviewSurface')
        s.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
        s.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(roughness)
        m.CreateSurfaceOutput().ConnectToSource(s.ConnectableAPI(), 'surface')
        return m

    def box(self, path, lo, hi, material, tile=1.0, grain_axis=0):
        """An axis-aligned box with world-scaled UVs (``tile`` metres per texture repeat)."""
        lo, hi = np.asarray(lo, float), np.asarray(hi, float)
        c = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
        quads = {0: (0, 1, 3, 2), 1: (4, 6, 7, 5), 2: (0, 4, 5, 1), 3: (2, 3, 7, 6), 4: (0, 2, 6, 4), 5: (1, 5, 7, 3)}
        axes = {0: (1, 2), 1: (1, 2), 2: (0, 2), 3: (0, 2), 4: (0, 1), 5: (0, 1)}
        points, counts, idx, st = [], [], [], []
        for face, q in quads.items():
            a, b = axes[face]
            if face >= 4 and grain_axis == 1:
                a, b = b, a
            for i in q:
                idx.append(len(points))
                points.append(c[i])
                st.append((c[i][a]/tile, c[i][b]/tile))
            counts.append(4)
        mesh = UsdGeom.Mesh.Define(self.stage, path)
        mesh.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*p) for p in points]))
        mesh.CreateFaceVertexCountsAttr(counts)
        mesh.CreateFaceVertexIndicesAttr(idx)
        mesh.CreateSubdivisionSchemeAttr('none')
        pv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar('st', Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying)
        pv.Set(Vt.Vec2fArray([Gf.Vec2f(*u) for u in st]))
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)

    def rect(self, path, width, height, center, aim, intensity, color=(1, 1, 1)):
        """A RectLight at ``center`` emitting (its local -Z) towards the point ``aim``, unseen by the camera."""
        r = UsdLux.RectLight.Define(self.stage, path)
        r.CreateWidthAttr(float(width)); r.CreateHeightAttr(float(height))
        r.CreateIntensityAttr(float(intensity)); r.CreateColorAttr(Gf.Vec3f(*color))
        z = np.asarray(center, float)-np.asarray(aim, float)
        z /= np.linalg.norm(z)
        x = np.cross([0., 0., 1.], z) if abs(z[2]) < .99 else np.array([1., 0., 0.])
        x /= np.linalg.norm(x)
        M = np.eye(4)
        M[:3, :3] = np.column_stack([x, np.cross(z, x), z])
        M[:3, 3] = center
        UsdGeom.Xformable(r).AddTransformOp().Set(Gf.Matrix4d(M.T.tolist()))
        r.GetPrim().CreateAttribute('visibleInPrimaryRay', Sdf.ValueTypeNames.Bool).Set(False)


def build(out=OUT):
    b = Builder()
    E = '/Environment'
    oak = b.textured('Oak', 'oak_veneer_01', 0.9)
    plaster = b.textured('Plaster', 'painted_plaster_wall')
    floor = b.textured('Floor', 'wood_floor')
    walnut = b.textured('Walnut', 'walnut_veneer')
    # the café table: a 4 cm oak top whose surface is z = 0, on a walnut apron
    b.box(f'{E}/Table/top', (-0.45, -0.85, -0.04), (1.05, 0.85, 0.0), oak, tile=0.8)
    b.box(f'{E}/Table/apron', (-0.40, -0.80, -0.12), (1.00, 0.80, -0.04), walnut, tile=0.8)
    b.box(f'{E}/Floor', (XB, YL, FLOOR-0.02), (2.8, YR, FLOOR), floor, tile=1.2)
    # back wall with a window (y0, y1, z0, z1)
    win = (-0.95, 0.75, 0.05, 1.45)
    t = 0.1
    b.box(f'{E}/Wall/back_left', (XB-t, YL, FLOOR), (XB, win[0], CEIL), plaster, tile=1.5)
    b.box(f'{E}/Wall/back_right', (XB-t, win[1], FLOOR), (XB, YR, CEIL), plaster, tile=1.5)
    b.box(f'{E}/Wall/back_low', (XB-t, win[0], FLOOR), (XB, win[1], win[2]), plaster, tile=1.5)
    b.box(f'{E}/Wall/back_high', (XB-t, win[0], win[3]), (XB, win[1], CEIL), plaster, tile=1.5)
    frame = b.color('WindowFrame', (0.82, 0.8, 0.76), 0.5)
    for k, (lo, hi) in enumerate((((XB-0.02, win[0], win[2]), (XB+0.03, win[0]+0.05, win[3])),
                                  ((XB-0.02, win[1]-0.05, win[2]), (XB+0.03, win[1], win[3])),
                                  ((XB-0.02, win[0], win[2]), (XB+0.05, win[1], win[2]+0.05)),
                                  ((XB-0.02, win[0], win[3]-0.05), (XB+0.03, win[1], win[3])),
                                  ((XB-0.02, -0.12, win[2]), (XB+0.03, -0.08, win[3])))):
        b.box(f'{E}/Window/frame_{k}', lo, hi, frame)
    b.box(f'{E}/Wall/left', (XB, YR, FLOOR), (2.8, YR+t, CEIL), plaster, tile=1.5)
    b.box(f'{E}/Wall/right', (XB, YL-t, FLOOR), (2.8, YL, CEIL), plaster, tile=1.5)
    b.box(f'{E}/Ceiling', (XB, YL, CEIL), (2.8, YR, CEIL+0.05), b.color('Ceiling', (0.85, 0.84, 0.82), 0.9))
    # a shelf with jars on the left wall, far behind the shot (only seen out of focus)
    b.box(f'{E}/Shelf', (-0.9, YR-0.25, 0.55), (0.2, YR, 0.575), walnut, tile=0.8)
    for k, (x, r, h, rgb) in enumerate(((-0.75, 0.05, 0.16, (0.55, 0.38, 0.22)), (-0.55, 0.04, 0.12, (0.85, 0.83, 0.78)),
                                        (-0.38, 0.055, 0.2, (0.42, 0.5, 0.36)), (-0.1, 0.045, 0.14, (0.8, 0.58, 0.4)))):
        b.box(f'{E}/Shelf/jar_{k}', (x-r, YR-0.2, 0.575), (x+r, YR-0.2+2*r, 0.575+h), b.color(f'Jar{k}', rgb, 0.4))
    # light: the garden through the window, the window's daylight, a warm soft panel above the table
    d = UsdLux.DomeLight.Define(b.stage, f'{E}/Sky')
    d.CreateTextureFileAttr(HDRI); d.CreateTextureFormatAttr('latlong')
    d.CreateIntensityAttr(700.0)
    UsdGeom.Xformable(d).AddRotateZOp().Set(200.0)
    cup = (0.40, -0.06, 0.08)
    b.rect(f'{E}/WindowLight', win[1]-win[0], win[3]-win[2], (XB+0.05, (win[0]+win[1])/2, (win[2]+win[3])/2),
           (XB+1.0, (win[0]+win[1])/2, (win[2]+win[3])/2), 9000.0, color=(1.0, 0.97, 0.93))
    b.rect(f'{E}/KeyPanel', 0.7, 0.5, (0.75, 0.75, 0.95), cup, 5500.0, color=(1.0, 0.95, 0.88))
    b.rect(f'{E}/Fill', 0.9, 0.6, (1.2, -0.8, 0.45), cup, 1200.0, color=(0.95, 0.97, 1.0))
    out.parent.mkdir(parents=True, exist_ok=True)
    b.stage.GetRootLayer().Export(str(out))
    return out


if __name__ == '__main__':
    print('wrote', build())
