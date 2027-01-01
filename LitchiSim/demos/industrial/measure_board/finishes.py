"""UVs in each tool's local frame and measured material maps for OVRTX."""

from pathlib import Path
from shutil import copyfile

import numpy as np
from PIL import Image, ImageDraw
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade, Vt

from demos.industrial.insole_trimming.replay import CARBON, CERAMIC, RUBBER, STEEL, Replay

MAPS = Path(__file__).resolve().parents[3] / "data/runtime/measure_board"
TY = Sdf.ValueTypeNames


def coords(mesh, uv):
    st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
        "st",
        TY.TexCoord2fArray,
        UsdGeom.Tokens.vertex if uv.ndim == 2 else UsdGeom.Tokens.faceVarying,
    )
    st.Set(Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(uv.reshape(-1, 2), "f")))


def _texture_asset(stage, source):
    # Keep generated maps beside the layer and bring the registered PBR
    # textures into the film directory so a moved shot needs no checkout.
    folder = Path(stage.GetRootLayer().realPath).parent
    if source.parent == folder:
        return Sdf.AssetPath("./" + source.name)
    local = folder / "maps" / source.name
    if not local.is_file():
        local.parent.mkdir(exist_ok=True)
        copyfile(source, local)
    return Sdf.AssetPath("./maps/" + source.name)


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
        src.CreateInput("file", TY.Asset).Set(_texture_asset(sc.s, path))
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


def _replace_map(sc, mat, channel, image, filename):
    path = Path(sc.s.GetRootLayer().realPath).with_name(filename)
    image.save(path, compress_level=2)
    tex = UsdShade.Shader.Get(sc.s, mat.GetPath().AppendChild(channel))
    tex.GetInput("file").Set(_texture_asset(sc.s, path))


def _bench(sc, top):
    # Keep the registered 2K surface detail in scale. Dark glue lines,
    # rubbed edges and knife scores belong to the table, never the stock.
    base = Image.open(MAPS / "bench_albedo.jpg").convert("RGB")
    rng = np.random.default_rng(72)
    w, h = base.size
    shift = np.zeros(h, "f")
    seams = (0, 285, 704, 1099, 1411, 1727, h)
    for a, b in zip(seams, seams[1:]):
        shift[a:b] = rng.uniform(-6, 8)
        shift[a : a + 3] -= [19, 44, 19]
        shift[a + 3 : a + 6] += [16, 9, 4]
    scores = Image.new("L", (w, h), 128)
    draw = ImageDraw.Draw(scores)
    for _ in range(140):
        x, y = rng.integers(0, w, 2)
        dx, dy = rng.normal(size=2) * [105, 62]
        draw.line((x, y, x + dx, y + dy), int(rng.choice([87, 112, 151, 166])))
    for x, y, r in [(300, 569, 124), (315, 572, 125), (1690, 846, 90)]:
        draw.arc((x - r, y - r, x + r, y + r), 8, 235, 112, width=5)
    wear = np.asarray(scores, "f") - 128 + shift[:, None]
    rgb = np.asarray(base, "f") + [8, 12, 13] + wear[..., None]
    setup(sc, top, maps="bench")
    _replace_map(sc, top, "diffuseColor",
                 Image.fromarray(rgb.clip(0, 255).astype("uint8")), "joinery.png")


class Shop(Replay):
    def __init__(self, *args, **kwargs):
        self.finishes = {
            (CERAMIC, ""): (0.195, {"maps": "mould", "coat": 0.11, "rough": 0.31}),
            (CARBON, ""): (0.142, {"maps": "mould", "rough": 0.44}),
            (RUBBER, "rubber"): (0.104, {"maps": "mould", "rough": 0.61}),
            (STEEL, ""): (0.086, {"maps": "metal", "metal": 0.78}),
        }
        self.bound = set()
        super().__init__(*args, **kwargs)
        # Replay supplies the worktop geometry with face-corner UVs.
        top = self.coat(kwargs["worktop"], "rubber")
        _bench(self, top)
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
            coords(mesh, planar(v, f, 0.654))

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
    dome.CreateTextureFileAttr(_texture_asset(stage, MAPS / "shop.hdr"))
    dome.CreateTextureFormatAttr("latlong")
    dome.CreateIntensityAttr(80.0)
    UsdGeom.Xformable(dome).AddRotateXYZOp().Set((90, 0, 117))
    sky = UsdLux.DistantLight.Define(stage, "/Daylight")
    sky.CreateIntensityAttr(1050.0)
    sky.CreateAngleAttr(18.0)
    UsdGeom.Xformable(sky).AddRotateXYZOp().Set((14.0, -38.0, -12.0))
    # Two oblique sources reflect in different flats of the pencil during
    # the draw. Leave the hook side open for the cool return from the right.
    for name, xyz, w, h, power, color in (
        ("Window", (-0.49, -0.09, 0.56), 0.46, 0.58, 2450.0, (1.0, 0.941, 0.845)),
        ("Skylight", (-0.103, 0.385, 0.344), 0.43, 0.105, 3500.0, (0.84, 0.91, 1.0)),
        ("TaskLight", (-0.30, -0.29, 0.30), 0.27, 0.11, 2750.0, (1.0, 0.934, 0.852)),
        ("Bounce", (0.43, -0.38, 0.32), 0.64, 0.46, 1630.0, (0.91, 0.95, 1.0)),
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
