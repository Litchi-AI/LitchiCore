"""Build the render-only workshop layer of glue-two-boards (``data/runtime/glue_two_boards/workshop.usda``).

    python -m demos.industrial.glue_two_boards.tools.build_set

The carpentry-shop HDRI (Poly Haven, CC0) is the visible surround and the fill. A large soft rect light stands
in for the shop's overhead fixture. Props on the bench: two bar clamps, a block plane and pine shavings. Nothing
here is simulated. Everything lives under ``/Environment``, and texture paths are relative to the layer.
Deterministic.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade, Vt

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data/runtime/glue_two_boards/workshop.usda"
E = "/Environment"


def material(stage, name, rgb, roughness, metallic=0.0, texture=None):
    mat = UsdShade.Material.Define(stage, f"{E}/Looks/{name}")
    s = UsdShade.Shader.Define(stage, f"{E}/Looks/{name}/Surface")
    s.CreateIdAttr("UsdPreviewSurface")
    s.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(roughness))
    s.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(float(metallic))
    if texture:
        r = UsdShade.Shader.Define(stage, f"{E}/Looks/{name}/st")
        r.CreateIdAttr("UsdPrimvarReader_float2")
        r.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
        t = UsdShade.Shader.Define(stage, f"{E}/Looks/{name}/Albedo")
        t.CreateIdAttr("UsdUVTexture")
        t.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(texture)
        t.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
        t.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(r.CreateOutput("result", Sdf.ValueTypeNames.Float2))
        t.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
        t.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
        s.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
            t.CreateOutput("rgb", Sdf.ValueTypeNames.Float3))
    else:
        s.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
    mat.CreateSurfaceOutput().ConnectToSource(s.ConnectableAPI(), "surface")
    return mat


def mesh(stage, path, pts, tris, mat, st=None):
    m = UsdGeom.Mesh.Define(stage, path)
    pts = np.asarray(pts, np.float32)
    m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(pts))
    m.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(tris), 3, np.int32)))
    m.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.asarray(tris, np.int32).ravel()))
    m.CreateSubdivisionSchemeAttr("none")
    m.CreateDoubleSidedAttr(True)
    m.CreateExtentAttr(Vt.Vec3fArray.FromNumpy(np.stack([pts.min(0), pts.max(0)])))
    if st is not None:
        pv = UsdGeom.PrimvarsAPI(m).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
        pv.Set(Vt.Vec2fArray.FromNumpy(np.asarray(st, np.float32)))
    UsdShade.MaterialBindingAPI.Apply(m.GetPrim()).Bind(mat)
    return m


def box(stage, path, lo, hi, mat, yaw=0.0, pivot=(0, 0)):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    c = np.array([[x, y, z] for z in (lo[2], hi[2]) for y in (lo[1], hi[1]) for x in (lo[0], hi[0])])
    if yaw:
        ca, sa = np.cos(yaw), np.sin(yaw)
        d = c[:, :2] - pivot
        c[:, :2] = pivot + d @ np.array([[ca, sa], [-sa, ca]])
    quads = [[0, 2, 3, 1], [4, 5, 7, 6], [0, 1, 5, 4], [2, 6, 7, 3], [0, 4, 6, 2], [1, 3, 7, 5]]
    tris = [[q[0], q[1], q[2]] for q in quads] + [[q[0], q[2], q[3]] for q in quads]
    return mesh(stage, path, c, tris, mat)


def bar_clamp(stage, path, x, y, length, yaw, mats):
    """A lying F-style bar clamp: steel bar, red fixed head and sliding head, black handle."""
    steel, red, black = mats
    box(stage, f"{path}/bar", (x, y - 0.0125, 0.0), (x + length, y + 0.0125, 0.006), steel, yaw, (x, y))
    box(stage, f"{path}/fixed", (x + length - 0.03, y - 0.017, 0.0), (x + length, y + 0.017, 0.085), red, yaw, (x, y))
    box(stage, f"{path}/slide", (x + 0.12, y - 0.017, 0.0), (x + 0.15, y + 0.017, 0.08), red, yaw, (x, y))
    box(stage, f"{path}/handle", (x + 0.04, y - 0.015, 0.006), (x + 0.12, y + 0.015, 0.036), black, yaw, (x, y))


def shaving(stage, path, centre, radius, width, turns, yaw, mat, rng):
    """A curled plane shaving: a thin ribbon wound on a loose spiral."""
    n = 40
    a = np.linspace(0, 2 * np.pi * turns, n)
    rr = radius * (1 + 0.35 * a / a[-1])
    x, z = rr * np.cos(a), radius * 1.2 + rr * np.sin(a)
    pts, st = [], []
    for k in range(n):
        for side in (-0.5, 0.5):
            pts.append([x[k], side * width + 0.002 * np.sin(3 * a[k]), z[k]])
            st.append([k / n, side + 0.5])
    pts = np.asarray(pts)
    ca, sa = np.cos(yaw), np.sin(yaw)
    pts[:, :2] = pts[:, :2] @ np.array([[ca, sa], [-sa, ca]])
    pts += centre
    tris = []
    for k in range(n - 1):
        i = 2 * k
        tris += [[i, i + 2, i + 3], [i, i + 3, i + 1]]
    return mesh(stage, path, pts, tris, mat, np.asarray(st) * [3.0, 0.2])


def build(out: Path = OUT) -> None:
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, "Z")
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, E)
    stage.SetDefaultPrim(root.GetPrim())
    UsdGeom.Scope.Define(stage, f"{E}/Looks")
    dome = UsdLux.DomeLight.Define(stage, f"{E}/Shop")
    dome.CreateTextureFileAttr("./hdri/carpentry_shop_01_2k.hdr")
    dome.CreateTextureFormatAttr("latlong")
    dome.CreateIntensityAttr(900.0)
    dome.AddRotateZOp().Set(110.0)
    key = UsdLux.RectLight.Define(stage, f"{E}/Overhead")
    key.CreateWidthAttr(1.2)
    key.CreateHeightAttr(0.5)
    key.CreateIntensityAttr(9000.0)
    key.CreateColorAttr(Gf.Vec3f(1.0, 0.95, 0.88))
    xf = UsdGeom.Xformable(key.GetPrim())
    xf.AddTranslateOp().Set(Gf.Vec3d(0.75, 0.25, 1.25))
    xf.AddRotateXYZOp().Set(Gf.Vec3f(0.0, -25.0, 15.0))

    steel = material(stage, "ClampSteel", (0.45, 0.46, 0.48), 0.35, 1.0)
    red = material(stage, "ClampRed", (0.62, 0.05, 0.04), 0.4)
    black = material(stage, "ClampBlack", (0.03, 0.03, 0.03), 0.6)
    bar_clamp(stage, f"{E}/ClampA", 0.62, 0.30, 0.6, 0.12, (steel, red, black))
    bar_clamp(stage, f"{E}/ClampB", 0.66, 0.40, 0.6, 0.05, (steel, red, black))
    pine = material(stage, "Shaving", (0.85, 0.72, 0.52), 0.6,
                    texture="./textures/coated_pine/coated_pine_diff_2k.jpg")
    rng = np.random.default_rng(7)
    for k in range(18):
        x = rng.uniform(0.58, 0.85)
        y = rng.uniform(-0.45, 0.20)
        if 0.58 < x < 0.62 and -0.25 < y < 0.25:
            continue
        shaving(stage, f"{E}/Shavings/s{k:02d}", np.array([x, y, 0.0]), rng.uniform(0.006, 0.012),
                rng.uniform(0.015, 0.03), rng.uniform(1.2, 2.2), rng.uniform(0, np.pi), pine, rng)
    out.parent.mkdir(parents=True, exist_ok=True)
    stage.GetRootLayer().Export(str(out))
    print(out)


if __name__ == "__main__":
    build()
