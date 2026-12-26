"""UVs in each tool's local frame and measured material maps for OVRTX."""

from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade, Vt

from demos.industrial.insole_trimming.replay import Replay

MAPS = Path(__file__).resolve().parents[3] / "data/runtime/measure_board"
TY = Sdf.ValueTypeNames


def coords(mesh, uv):
    st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
        "st",
        TY.TexCoord2fArray,
        UsdGeom.Tokens.vertex if uv.ndim == 2 else UsdGeom.Tokens.faceVarying,
    )
    st.Set(Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(uv.reshape(-1, 2), "f")))


def setup(sc, mat, *, maps=None, albedo=None, rough=None, metal=None, coat=0.0):
    root = mat.GetPath()
    sh = UsdShade.Shader.Get(sc.s, root.AppendChild("surface"))
    if rough is not None:
        sh.GetInput("roughness").Set(rough)
    if metal is not None:
        sh.GetInput("metallic").Set(metal)
    if coat:
        sh.CreateInput("clearcoat", TY.Float).Set(coat)
        sh.CreateInput("clearcoatRoughness", TY.Float).Set(0.26)

    reader = UsdShade.Shader.Define(sc.s, root.AppendChild("UV"))
    reader.CreateIdAttr("UsdPrimvarReader_float2")
    reader.CreateInput("varname", TY.Token).Set("st")
    reader.CreateOutput("result", TY.Float2)

    def texture(name, path, kind):
        if not path.is_file():
            raise FileNotFoundError(path)
        src = UsdShade.Shader.Define(sc.s, root.AppendChild(name))
        src.CreateIdAttr("UsdUVTexture")
        src.CreateInput("file", TY.Asset).Set(Sdf.AssetPath(path.resolve().as_posix()))
        srgb = name == "diffuseColor"
        src.CreateInput("sourceColorSpace", TY.Token).Set("sRGB" if srgb else "raw")
        for axis in "ST":
            src.CreateInput("wrap" + axis, TY.Token).Set("repeat")
        src.CreateInput("st", TY.Float2).ConnectToSource(
            reader.ConnectableAPI(), "result"
        )
        if name == "normal":
            src.CreateInput("scale", TY.Float4).Set(Gf.Vec4f(2, 2, 2, 1))
            src.CreateInput("bias", TY.Float4).Set(Gf.Vec4f(-1, -1, -1, 0))
        channel = "r" if kind == TY.Float else "rgb"
        src.CreateOutput(channel, TY.Float if kind == TY.Float else TY.Float3)
        sh.CreateInput(name, kind).ConnectToSource(src.ConnectableAPI(), channel)

    if maps:
        if maps != "mould" and albedo is None:
            albedo = MAPS / (maps + "_albedo.jpg")
        texture("normal", MAPS / (maps + "_normal.jpg"), TY.Normal3f)
        if rough is None:
            texture("roughness", MAPS / (maps + "_rough.jpg"), TY.Float)
    if albedo is not None:
        texture("diffuseColor", albedo, TY.Color3f)


def printed(sc, mesh, paint, uv, img, filename, rough=0.44, **surface):
    coords(mesh, uv)
    file = Path(sc.s.GetRootLayer().realPath).with_name(filename)
    img.save(file, compress_level=3)
    setup(sc, sc.coat(paint, ""), albedo=file, rough=rough, **surface)


def planar(vertices, faces, span):
    # Dominant-plane projection in part space keeps the fine pattern attached.
    tri = vertices[faces]
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    axis = np.argmax(abs(normal), axis=1)
    uv = tri[:, :, :2].copy()
    uv[axis == 0] = tri[axis == 0][:, :, (1, 2)]
    uv[axis == 1] = tri[axis == 1][:, :, (0, 2)]
    return uv / span + 0.5


class Shop(Replay):
    def __init__(self, *args, **kwargs):
        self.finishes = {}
        self.bound = set()
        super().__init__(*args, **kwargs)
        # Replay supplies the worktop geometry with face-corner UVs.
        top = self.coat(kwargs["worktop"], "rubber")
        setup(self, top, maps="bench")
        for prim in self.s.Traverse():
            if not prim.IsA(UsdGeom.Mesh):
                continue
            if (
                UsdShade.MaterialBindingAPI(prim).GetDirectBinding().GetMaterialPath()
                != top.GetPath()
            ):
                continue
            mesh = UsdGeom.Mesh(prim)
            v = np.array(mesh.GetPointsAttr().Get())
            f = np.array(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
            coords(mesh, planar(v, f, 0.55))

    def geo(self, v, f, color, finish, parent, smooth=False):
        mesh = super().geo(v, f, color, finish, parent, smooth)
        key = (color, finish)
        if key in self.finishes and v is not None:
            span, settings = self.finishes[key]
            coords(mesh, planar(v, f, span))
            if key not in self.bound:
                setup(self, self.coat(*key), **settings)
                self.bound.add(key)
        return mesh


def lighting(path):
    stage = Usd.Stage.CreateNew(str(path))
    dome = UsdLux.DomeLight.Define(stage, "/Workshop")
    dome.CreateTextureFileAttr(Sdf.AssetPath((MAPS / "shop.hdr").as_posix()))
    dome.CreateTextureFormatAttr("latlong")
    dome.CreateIntensityAttr(43.0)
    UsdGeom.Xformable(dome).AddRotateXYZOp().Set((90, 0, 117))
    sky = UsdLux.DistantLight.Define(stage, "/Daylight")
    sky.CreateIntensityAttr(283.0)
    sky.CreateAngleAttr(42.0)
    UsdGeom.Xformable(sky).AddRotateXYZOp().Set((25.0, 28.0, 14.0))
    # Soft light across the grain with a narrow highlight along the stamped steel.
    for name, xyz, w, h, power, color in (
        ("Window", (-0.18, -0.42, 0.57), 0.53, 0.42, 1050.0, (1.0, 0.952, 0.892)),
        ("Skylight", (0.26, 0.37, 0.49), 0.56, 0.17, 1690.0, (0.78, 0.89, 1.0)),
        ("Bounce", (0.41, -0.36, 0.25), 0.23, 0.48, 1190.0, (1.0, 0.95, 0.91)),
    ):
        area = UsdLux.RectLight.Define(stage, "/" + name)
        area.CreateWidthAttr(w)
        area.CreateHeightAttr(h)
        area.CreateIntensityAttr(power)
        area.CreateColorAttr(color)
        aim = Gf.Matrix4d().SetLookAt(
            Gf.Vec3d(*xyz), Gf.Vec3d(0.03, 0.0, 0.03), Gf.Vec3d(0.0, 0.0, 1.0)
        )
        UsdGeom.Xformable(area).AddTransformOp().Set(aim.GetInverse())
    stage.GetRootLayer().Save()
