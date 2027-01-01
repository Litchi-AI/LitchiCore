"""Render-only USD opinions for the original griddle recording."""

from pathlib import Path

import numpy as np
from PIL import Image
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade
from scipy.spatial.transform import Rotation

from . import finishes


_ENV = "/World/envs/env_0/"
_TYPES = Sdf.ValueTypeNames


def _finish(stage, name, color, roughness, metal=0., maps=None):
    path = "/Breakfast/Finishes/" + name
    material = UsdShade.Material.Define(stage, path)
    surface = UsdShade.Shader.Define(stage, path + "/Surface")
    surface.CreateIdAttr("UsdPreviewSurface")
    surface.CreateOutput("surface", _TYPES.Token)
    material.CreateSurfaceOutput().ConnectToSource(surface.ConnectableAPI(), "surface")
    surface.CreateInput("metallic", _TYPES.Float).Set(metal)
    surface.CreateInput("roughness", _TYPES.Float).Set(roughness)
    surface.CreateInput("diffuseColor", _TYPES.Color3f).Set(Gf.Vec3f(*color))
    if maps is None:
        return material

    directory = Path(stage.GetEditTarget().GetLayer().realPath).parent
    reader = UsdShade.Shader.Define(stage, path + "/UV")
    reader.CreateIdAttr("UsdPrimvarReader_float2")
    reader.CreateInput("varname", _TYPES.Token).Set("st")
    reader.CreateOutput("result", _TYPES.Float2)
    for channel, data, kind in zip(("diffuseColor", "roughness", "normal"), maps,
                                   (_TYPES.Color3f, _TYPES.Float, _TYPES.Normal3f)):
        filename = f"{name}_{channel}.png"
        if channel == "roughness":
            data = data * 255
        Image.fromarray(np.clip(data, 0, 255).astype(np.uint8)).save(directory / filename, compress_level=1)
        texture = UsdShade.Shader.Define(stage, path + "/" + channel)
        texture.CreateIdAttr("UsdUVTexture")
        texture.CreateInput("file", _TYPES.Asset).Set(Sdf.AssetPath("./" + filename))
        texture.CreateInput("sourceColorSpace", _TYPES.Token).Set("sRGB" if channel == "diffuseColor" else "raw")
        for axis in ("S", "T"):
            texture.CreateInput("wrap" + axis, _TYPES.Token).Set("repeat")
        texture.CreateInput("st", _TYPES.Float2).ConnectToSource(reader.ConnectableAPI(), "result")
        if channel == "normal":
            texture.CreateInput("scale", _TYPES.Float4).Set(Gf.Vec4f(2, 2, 2, 1))
            texture.CreateInput("bias", _TYPES.Float4).Set(Gf.Vec4f(-1, -1, -1, 0))
        output = "r" if kind == _TYPES.Float else "rgb"
        texture.CreateOutput(output, _TYPES.Float if output == "r" else _TYPES.Float3)
        surface.CreateInput(channel, kind).ConnectToSource(texture.ConnectableAPI(), output)
    return material


def _box_uv(mesh, scale, offset=(.5, .5)):
    """Planar mapping in local metres, including the thin sides of the plate."""
    xyz = np.asarray(mesh.GetPointsAttr().Get())
    tri = xyz[np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)]
    normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    axes = np.array([[1, 2], [0, 2], [0, 1]])[np.argmax(abs(normals), axis=1)]
    uv = np.take_along_axis(tri, axes[:, None, :], axis=2).reshape(-1, 2) / scale + offset
    UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", _TYPES.TexCoord2fArray, "faceVarying").Set(uv.tolist())


def _materials(stage):
    steel = _finish(stage, "Nickel", (.53, .52, .48), .27, .92)
    glass = _finish(stage, "Cooktop", (.042, .057, .068), .29, .13, finishes.hob())
    blade = _finish(stage, "Nylon", (.114, .233, .245), .32, maps=finishes.molded())
    silicone = _finish(stage, "Grip", (.037, .125, .113), .53)
    shell = _finish(stage, "Ivory", (.74, .73, .67), .28, maps=finishes.enamel())
    seal = _finish(stage, "Gasket", (.028, .031, .032), .47)
    iron = _finish(stage, "Griddle", (.025, .024, .022), .46, .16, finishes.iron())
    wall = _finish(stage, "Glaze", (.29, .32, .28), .24, maps=finishes.tile())
    beech = _finish(stage, "Beech", (.36, .167, .067), .41, maps=finishes.beech())
    for obj in stage.GetPrimAtPath(_ENV.rstrip("/")).GetChildren():
        name = obj.GetName()
        mesh = UsdGeom.Mesh(obj.GetChild("Geometry"))
        if name.startswith("crumb_"):
            _, index, side = name.split("_")
            material = _finish(stage, name, (1., 1., 1.), .58, maps=finishes.cake(int(index), side == "base"))
        elif name == "cooking_face":
            _box_uv(mesh, (.418, .622))
            material = iron
        elif name == "backsplash":
            _box_uv(mesh, (.76, .76), (.48, .38))
            material = wall
        elif name in ("blade", "bevel", "leading_edge", "shank"):
            _box_uv(mesh, (.125, .122))
            material = blade
        elif name in ("grip", "saucepan_handle", "lid_knob"):
            material = silicone
        elif name == "base":
            _box_uv(mesh, (1.022, .666))
            material = glass
        elif name.startswith("mill_") and name.endswith("_0"):
            _box_uv(mesh, (.258, .13))
            material = beech
        elif name == "control_strip":
            _box_uv(mesh, (1.022, .666))
            material = glass
        elif name.startswith(("saucepan", "griddle_handle", "handle_lug", "sink", "faucet", "hob_dial",
                              "drawer_pull", "gantry_flange", "gantry_shaft", "gantry_joint")):
            material = steel
        elif name.startswith("r_"):
            material = seal if "sensor_frame" in name or "abd_" in name or "mount" in name else shell
            if material == shell:
                _box_uv(mesh, (.087, .087))
        else:
            continue
        UsdShade.MaterialBindingAPI(mesh).Bind(material)
    return beech


def _orientation(back):
    back = back / np.linalg.norm(back)
    right = np.cross([0., 0., 1.], back)
    right /= np.linalg.norm(right)
    matrix = np.column_stack((right, np.cross(back, right), back))
    x, y, z, w = Rotation.from_matrix(matrix).as_quat()
    return Gf.Quatd(w, Gf.Vec3d(x, y, z))


def _lights(stage):
    def panel(name, pos, target, size, intensity, tint):
        light = UsdLux.RectLight.Define(stage, "/Breakfast/" + name)
        light.CreateWidthAttr(size[0])
        light.CreateHeightAttr(size[1])
        light.CreateIntensityAttr(intensity)
        light.CreateNormalizeAttr(False)
        light.CreateColorAttr(tint)
        light.AddTranslateOp().Set(Gf.Vec3d(*pos))
        light.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(_orientation(np.subtract(pos, target)))

    panel("Window", (.85, -.02, .81), (0., 0., .08), (.86, 1.08), 3080., (1., .96, .89))
    panel("Return", (-.33, -.84, .46), (0., 0., .1), (.83, .69), 1550., (.94, .96, 1.))
    panel("CounterLight", (-.12, .28, .62), (0., -.03, .06), (.65, .16), 1930., (1., .79, .59))
    panel("Transom", (-.39, .297, .344), (-.03, -.14, .06), (.73, .285), 2530., (.91, .95, 1.))
    sun = UsdLux.DistantLight.Define(stage, "/Breakfast/Morning")
    sun.CreateAngleAttr(8.)
    sun.CreateIntensityAttr(960.)
    sun.CreateColorAttr((1., .838, .65))
    sun.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(_orientation(np.array([.95, -.12, .68])))
    sky = UsdLux.DomeLight.Define(stage, "/Breakfast/Skylight")
    sky.CreateIntensityAttr(242.)
    sky.CreateColorAttr((.83, .89, 1.))


def _lens(stage, camera):
    # Custom comparison cameras retain their original pose, lens and timing.
    if (list(camera["position"]) != [.126, -.763, .355] or
            list(camera["look_target"]) != [-.008, -.18, .128] or camera["vertical_fov_deg"] != 29):
        return
    lens = UsdGeom.Camera.Get(stage, _ENV + "camera_source")
    eye_attr = lens.GetPrim().GetAttribute("xformOp:translate")
    orientation = lens.GetPrim().GetAttribute("xformOp:orient")
    samples = [(f, np.asarray(eye_attr.Get(f))) for f in eye_attr.GetTimeSamples()]
    # A 34 mm lens, USD aperture and focal length in tenths of a metre.
    lens.CreateHorizontalApertureAttr(.36)
    lens.CreateVerticalApertureAttr(.36 * camera["height"] / camera["width"])
    focal = lens.CreateFocalLengthAttr(.34)
    lens.CreateFStopAttr(3.6)
    for frame, original in samples:
        # Retain the native eased travel and withdrawal.
        pull = (original[0] - .126) / .31
        travel = original[1] + .763 + .32 * pull
        last = np.clip((travel - .165) / .165, 0., 1.)
        focal.Set(.34 + .026 * last * (1 - pull), frame)
        eye = np.array([.205, -.727 + travel, .433]) + pull * np.array([.163, -.32, .233])
        target = np.array([-.055, -.184 + travel, .137]) + pull * np.array([.018, -.205, -.039])
        focus = np.array([.02, -.19 + travel - .18 * pull, .095])
        eye_attr.Set(Gf.Vec3d(*eye), frame)
        orientation.Set(_orientation(eye - target), frame)
        lens.CreateFocusDistanceAttr().Set(float(np.linalg.norm(eye - focus)), frame)


def presentation(source, directory, camera):
    """Return a standalone stronger layer, leaving the native stage untouched."""
    layer = Sdf.Layer.CreateNew(str((Path(directory) / "breakfast.usdc").resolve()))
    stage = Usd.Stage.Open(Sdf.Layer.FindOrOpen(str(Path(source).resolve())), layer)
    stage.SetEditTarget(layer)
    layer.timeCodesPerSecond = stage.GetRootLayer().timeCodesPerSecond
    layer.framesPerSecond = layer.timeCodesPerSecond
    UsdGeom.Xform.Define(stage, "/Breakfast")
    timber = _materials(stage)
    _counter(stage, timber)
    _lights(stage)
    _lens(stage, camera)
    layer.Save()
    return Path(layer.realPath)


def _counter(stage, beech):
    """Static kitchen props. All dimensions and profiles are in metres."""
    import trimesh

    UsdGeom.Xform.Define(stage, "/Breakfast/Set")

    def place(name, shape, center, finish, uv=None, smooth=True):
        mesh = UsdGeom.Mesh.Define(stage, "/Breakfast/Set/" + name)
        mesh.CreatePointsAttr((shape.vertices + center).tolist())
        mesh.CreateFaceVertexCountsAttr([3] * len(shape.faces))
        mesh.CreateFaceVertexIndicesAttr(shape.faces.ravel().tolist())
        mesh.CreateSubdivisionSchemeAttr("none")
        if smooth:
            mesh.CreateNormalsAttr(shape.vertex_normals.tolist())
            mesh.SetNormalsInterpolation("vertex")
        if finish == beech:
            _box_uv(mesh, (.55, .27))
        if uv is not None:
            mesh.CreateDoubleSidedAttr(True)
            UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", _TYPES.TexCoord2fArray, "vertex").Set(uv.tolist())
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(finish)

    def lathe(name, center, profile, finish):
        place(name, trimesh.creation.revolve(profile, sections=80), center, finish)

    cream = _finish(stage, "Oat", (.69, .636, .512), .24)
    stone = _finish(stage, "Stoneware", (.076, .161, .153), .22)
    clay = _finish(stage, "Terracotta", (.287, .076, .045), .27)
    brass = _finish(stage, "Brass", (.55, .321, .12), .30, .86)
    batter = _finish(stage, "Batter", (.83, .64, .358), .38)
    linen = _finish(stage, "Linen", (.65, .58, .53), .8, maps=finishes.linen())

    lacquer = _finish(stage, "Cupboards", (.067, .115, .105), .41)
    oak = _finish(stage, "Oak", (.29, .18, .1), .59)
    plinth = _finish(stage, "Plinth", (.035, .042, .04), .5)
    place("Floor", trimesh.creation.box((4., 3., .03)), (0, -.7, -.891), oak, smooth=False)
    place("LowerCabinet", trimesh.creation.box((1.638, .613, .668)), (0, .032, -.542), plinth, smooth=False)
    for i, x in enumerate((-.60, -.23, .14, .51)):
        place(f"Door{i}", trimesh.creation.box((.365, .044, .586)), (x, -.2965, -.505), lacquer, smooth=False)
    place("Shelf", trimesh.creation.box((.52, .098, .021)), (.147, .329, .1725), beech, smooth=False)
    for i, x in enumerate((-.082, .36)):
        place(f"Bracket{i}", trimesh.creation.box((.014, .085, .006)), (x, .3355, .159), brass, smooth=False)
        place(f"Mount{i}", trimesh.creation.box((.014, .005, .052)), (x, .3755, .13), brass, smooth=False)
    for i, (x, width, height, glaze) in enumerate((
        (-.051, .041, .092, cream), (.047, .038, .069, clay),
        (.154, .043, .116, stone), (.31, .036, .08, cream),
    )):
        center = (x, .327 + .003 * (i % 2), .183)
        profile = [(0, 0), (width - .006, 0), (width, .004)]
        for z in np.arange(.008, height - .008, .004):
            profile.extend([(width, z), (width - .0008, z + .0015), (width, z + .003)])
        profile.extend([(width, height - .004), (width - .003, height), (0, height)])
        lathe(f"Crock{i}", center, profile, glaze)
        lid = [(0, 0), (width - .004, 0), (width, .001), (width + .0006, .002),
               (width, .007), (width - .002, .009), (width - .006, .009)]
        if i in (0, 2):
            lid.extend([(.012, .01), (.009, .012), (.009, .018), (.011, .021), (.01, .023)])
        lathe(f"Lid{i}", (x, center[1], .183 + height), lid + [(0, lid[-1][1])], beech)

    # The bowl stands on the unused left strip of the hob.
    bowl = (-.572, .012, .0348)
    lathe("MixingBowl", bowl, [(0, 0), (.036, 0), (.037, .004), (.041, .005),
                               (.052, .013), (.062, .027), (.07, .046), (.073, .063),
                               (.074, .069), (.073, .071), (.069, .071), (.067, .064),
                               (.064, .047), (.056, .028), (.047, .017), (.032, .009), (0, .009)], cream)
    lathe("Mixture", bowl, [(0, .010), (.032, .010), (.046, .017), (.055, .028), (.0618, .042),
                            (.0612, .0424), (.06, .0414), (.052, .041), (0, .041)], batter)

    rail = trimesh.creation.cylinder(.005, segment=[(-.68, .361, .202), (-.144, .361, .202)])
    place("Rail", rail, (0, 0, 0), brass)
    for i, x in enumerate((-.664, -.16)):
        pin = trimesh.creation.cylinder(.005, segment=[(x, .366, .202), (x, .378, .202)])
        place(f"Standoff{i}", pin, (0, 0, 0), brass)
    # Drape both ends over the rail, with the long end facing the room.
    arc = np.linspace(0, np.pi, 19)
    y = np.r_[np.full(30, .0053), .0053 * np.cos(arc), np.full(47, -.0053)]
    z = np.r_[np.linspace(-.107, -.003, 30), .0053 * np.sin(arc), np.linspace(-.003, -.154, 47)]
    u, v = np.meshgrid(np.linspace(0, 1, 115), np.linspace(0, 1, len(y)))
    fall = np.maximum(-z[:, None], 0) / .154
    folds = np.sin(21 * u + v) + .41 * np.sin(37 * u + .6) + .26 * np.cos(47 * u)
    xyz = np.stack((.175 * u + fall * .004, y[:, None] + .0046 * folds * fall,
                    z[:, None] - .004 * fall * np.sin(u * 8)), -1)
    a = np.arange(u.size).reshape(u.shape)[:-1, :-1].ravel()
    b = a + u.shape[1]
    faces = np.vstack((np.stack((a, b, b + 1), 1), np.stack((a, b + 1, a + 1), 1)))
    cloth = trimesh.Trimesh(xyz.reshape(-1, 3), faces, process=False)
    place("Towel", cloth, (-.53, .361, .202), linen, np.column_stack((u.ravel(), v.ravel())))
