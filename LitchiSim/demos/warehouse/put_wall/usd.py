"""Time-sampled native USD of the solved film, humanoid and fulfillment cell."""

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
import trimesh
from pxr import Gf, Sdf, Tf, Usd, UsdGeom, UsdLux, UsdShade, Vt

from .garment import print_knit
from .pouch import print_carton_ends, print_label, print_shipping_label
from .workcell import FEED, MATERIALS, PICK_BASE, RACK_Y, SCAN_CENTER


def material(stage, name, color, roughness, metal, texture=None, *, opacity=None, texture_alpha=False):
    path = f"/World/Materials/{name}"
    mat = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path + "/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    diffuse = shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f)
    diffuse.Set(Gf.Vec3f(*color))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metal)
    if opacity is not None:
        shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(opacity)
    if texture is not None:
        reader = UsdShade.Shader.Define(stage, path + "/Coordinates")
        reader.CreateIdAttr("UsdPrimvarReader_float2")
        reader.CreateInput("varname", Sdf.ValueTypeNames.String).Set("st")
        reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)
        image = UsdShade.Shader.Define(stage, path + "/Print")
        image.CreateIdAttr("UsdUVTexture")
        image.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(texture))
        image.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
        image.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), "result")
        image.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
        diffuse.ConnectToSource(image.ConnectableAPI(), "rgb")
        if texture_alpha:
            image.CreateOutput("a", Sdf.ValueTypeNames.Float)
            shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).ConnectToSource(image.ConnectableAPI(), "a")
    shader.CreateOutput("surface", Sdf.ValueTypeNames.Token)
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return mat


def make_mesh(stage, path, points, triangles, look, uv=None, smooth=False):
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(triangles), 3, np.int32)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.ascontiguousarray(triangles, np.int32).ravel()))
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    if uv is not None:
        st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, "vertex")
        st.Set(Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(uv, np.float32)))
    if smooth:
        mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    sample(mesh, points, Usd.TimeCode.Default(), triangles if smooth else None)
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(look)
    return mesh


def sample(mesh, points, time, faces=None):
    points = np.ascontiguousarray(points, np.float32)
    mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(points), time)
    extent = np.stack((points.min(0), points.max(0)))
    mesh.CreateExtentAttr().Set(Vt.Vec3fArray.FromNumpy(extent), time)
    if faces is not None:
        triangles = points[faces]
        abc = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
        normals = np.zeros_like(points)
        for j in range(3):
            np.add.at(normals, faces[:, j], abc)
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-10)
        mesh.CreateNormalsAttr().Set(Vt.Vec3fArray.FromNumpy(normals), time)


def _round_box(size, bevel):
    half = np.asarray(size) / 2
    bevel = min(bevel, float(half.min()) * .36)
    interior = trimesh.creation.box(extents=2 * (half - bevel)).vertices
    sphere = trimesh.creation.icosphere(subdivisions=1).vertices
    cloud = (interior[:, None, :] + bevel * sphere).reshape(-1, 3)
    hull = ConvexHull(cloud)
    faces = hull.simplices.copy()
    a, b, c = cloud[faces].transpose(1, 0, 2)
    swapped = np.einsum("ij,ij->i", np.cross(b - a, c - a), a) < 0
    faces[swapped] = faces[swapped, ::-1]
    _, inverse = np.unique(faces, return_inverse=True)
    return cloud[np.unique(faces)], inverse.reshape(-1, 3)


def _camera(stage, name, position, target, focal):
    camera = UsdGeom.Camera.Define(stage, "/World/" + name)
    camera.CreateHorizontalApertureAttr(36.)
    camera.CreateVerticalApertureAttr(20.25)
    camera.CreateFocalLengthAttr(focal)
    camera.CreateClippingRangeAttr(Gf.Vec2f(.025, 55.))
    camera.AddTransformOp().Set(_view(position, target))
    return camera


def _view(position, target):
    return Gf.Matrix4d().SetLookAt(
        Gf.Vec3d(*map(float, position)), Gf.Vec3d(*map(float, target)), Gf.Vec3d(0, 0, 1)
    ).GetInverse()


def _grip_view(y, z):
    target = np.array((.298, y, .780 + .67 * np.clip(z - .755, 0., .25)))
    return target + (-.16, -.51, .13), target


def _lighting(stage):
    dome = UsdLux.DomeLight.Define(stage, "/World/LightRig/Sky")
    dome.CreateIntensityAttr(105.)
    dome.CreateColorAttr(Gf.Vec3f(.93, .97, 1.))
    lights = (
        ("Key", (-.70, -.88, 2.71), (.28, -.48, .78), (1.72, 1.06), 740., (1., .92, .81)),
        ("Fill", (-.29, 1.18, 2.27), (.30, .41, .91), (1.64, 1.00), 610., (.76, .91, 1.)),
        ("Rim", (1.28, .10, 2.20), (.02, -.13, .87), (1.19, .59), 455., (.83, .98, .97)),
    )
    for name, pos, target, size, intensity, tint in lights:
        light = UsdLux.RectLight.Define(stage, "/World/LightRig/" + name)
        light.CreateWidthAttr(size[0])
        light.CreateHeightAttr(size[1])
        light.CreateIntensityAttr(intensity)
        light.CreateNormalizeAttr(False)
        light.CreateColorAttr(Gf.Vec3f(*tint))
        light.AddTransformOp().Set(
            Gf.Matrix4d().SetLookAt(Gf.Vec3d(*pos), Gf.Vec3d(*target), Gf.Vec3d(0, 0, 1)).GetInverse()
        )


class Replay:
    def __init__(self, path, cell, cfg, fps):
        self.stage = stage = Usd.Stage.CreateNew(str(path))
        stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.)
        stage.SetTimeCodesPerSecond(fps)
        stage.SetFramesPerSecond(fps)
        self.textures = path.parent / "textures"
        self.textures.mkdir()
        looks = {key: material(stage, key, *value) for key, value in MATERIALS.items()}
        camera = cfg["render"]["camera"]
        scan_y = SCAN_CENTER[1]
        configs = {
            "Overview": (camera["position"], camera["look_target"], camera.get("focal", 34.)),
            "Infeed": ((-.64, -1.60, 1.345), (.270, PICK_BASE - .23, .85), 33.),
            "Reader": ((-.54, -.96, 1.40), (.335, scan_y - .060, .985), 32.),
            "Rack": ((-.58, -.11, 1.48), (.34, RACK_Y - .102, .99), 30.),
            "SortedBins": ((-.030, RACK_Y + .130, 1.22), (.547, RACK_Y, 1.079), 21.5),
        }
        self.views = {}
        for name, (eye, target, focal) in configs.items():
            _camera(stage, name, eye, target, focal)
            self.views[name] = (_view(eye, target), focal)
        self.grip_focal = 47.
        grip = _camera(stage, "Grip", *_grip_view(FEED[0][1], .755), self.grip_focal)
        self.grip = grip.GetOrderedXformOps()[0]
        review = UsdGeom.Camera.Define(stage, "/World/Review")
        review.CreateHorizontalApertureAttr(36.)
        review.CreateVerticalApertureAttr(20.25)
        review.CreateClippingRangeAttr(Gf.Vec2f(.025, 55.))
        self.review = review.AddTransformOp(), review.CreateFocalLengthAttr()
        self.active_view = None
        self.review_cuts = []
        _lighting(stage)
        for part in cell.fixtures:
            points, triangles = _round_box(part.size, .007)
            vertices = Rotation.from_euler("z", part.yaw).apply(points) + part.center
            make_mesh(stage, "/World/Fixtures/" + Tf.MakeValidIdentifier(part.name),
                      vertices, triangles, looks[part.material])
        self.robot = []
        robot_dark = material(stage, "G1Carbon", (.052, .063, .071), .31, .27)
        robot_light = material(stage, "G1Silver", (.56, .60, .61), .27, .38)
        hand_tip = material(stage, "WujiPads", (.13, .26, .39), .35, .22)
        for name, _, points, triangles, color in cell.robot.parts:
            look = robot_dark if np.mean(color) < .42 else robot_light
            if "tip_sensor_frame" in name:
                look = hand_tip
            mesh = make_mesh(stage, "/World/G1/" + Tf.MakeValidIdentifier(name),
                             points, triangles, look, smooth=True)
            self.robot.append(mesh.AddTransformOp())
        self.packages = []
        self.garments = {}
        for i, (item, points) in enumerate(zip(cell.packages, cell.parcels.points(), strict=True)):
            product = item.spec
            name = f"{item.product}_{i}"
            path = self.textures / (name + ".png")
            envelope = item.envelope
            garment = cell.parcels.garments.get(i)
            if item.is_carton:
                print_shipping_label(product, item.barcode, path, carton=True)
            else:
                print_label(product, item.barcode, path)
            look = material(stage, name, (.52, .55, .54), product.roughness, 0. if item.is_carton else .04,
                            "./textures/" + name + ".png", texture_alpha=garment is not None)
            if item.is_carton:
                ends = self.textures / (name + "_kraft.png")
                print_carton_ends(product, ends)
                side_look = material(stage, f"{name}_kraft", (.52, .55, .54), product.roughness, 0.,
                                     "./textures/" + ends.name)
                top = make_mesh(stage, f"/World/Pouches/{name}/Face", points, envelope.faces[:2],
                                look, uv=envelope.uv)
                side_uv = .5 + envelope.points[:, 1:] / (product.width, product.height)
                sides = make_mesh(stage, f"/World/Pouches/{name}/Reverse", points, envelope.faces[2:],
                                  side_look, uv=side_uv)
                self.packages.append(((top, None), (sides, None)))
                continue
            reverse_look = look
            if garment is not None:
                rgb = tuple((np.array([int(product.base[k:k+2], 16) for k in (1, 3, 5)]) / 255.) ** 2.2)
                reverse_look = material(stage, name + "_reverse", rgb, product.roughness, 0., opacity=.26)
                knit = self.textures / (name + "_knit.png")
                print_knit(garment, knit)
                cloth_look = material(stage, name + "_textile", (.23, .28, .33), .76, 0.,
                                      "./textures/" + knit.name)
                cloth = make_mesh(stage, f"/World/Contents/{name}", cell.parcels.garment_points(i),
                                  garment.faces, cloth_look, uv=garment.uv, smooth=True)
                self.garments[i] = (cloth, garment.faces)
            skins = []
            for skin_index, side in enumerate(("Face", "Reverse")):
                faces = item.envelope.faces[skin_index::2].copy()
                uv = item.envelope.uv.copy()
                if skin_index == 1:
                    uv[:, 1] = 1. - uv[:, 1]
                mesh = make_mesh(stage, f"/World/Pouches/{name}/{side}", points, faces,
                                 look if skin_index == 0 else reverse_look,
                                 uv=uv, smooth=True)
                skins.append((mesh, faces))
            self.packages.append(skins)
        shader = UsdShade.Shader.Get(stage, "/World/Materials/signal/Surface")
        self.reader = shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f)

    def snapshot(self, cell, frame):
        time = Usd.TimeCode(frame)
        for op, (pos, quat) in zip(self.robot, cell.robot.visual_poses(), strict=True):
            mat = np.eye(4)
            mat[:3, :3] = Rotation.from_quat(quat).as_matrix()
            mat[:3, 3] = pos
            op.Set(Gf.Matrix4d(*mat.T.flatten()), time)
        for skins, points in zip(self.packages, cell.parcels.points(), strict=True):
            for mesh, faces in skins:
                sample(mesh, points, time, faces)
        for index, (mesh, faces) in self.garments.items():
            sample(mesh, cell.parcels.garment_points(index), time, faces)
        scanning = cell.stage is not None and cell.stage.name == "scan" and cell.command is not None
        self.reader.Set(Gf.Vec3f(.010, .1, .075) if scanning else Gf.Vec3f(0.), time)
        self._direct(cell, frame)

    def _direct(self, cell, frame):
        stage = cell.stage.name if cell.stage is not None else ""
        if cell.done():
            view = "SortedBins"
        elif stage in ("pinch", "lift", "lift_settle"):
            view = "Grip"
        elif frame == 1 or stage in ("pick_approach", "pick_align", "pick_reach", "carry_ready"):
            view = "Infeed"
        elif stage in ("present", "scan", "leave_reader"):
            view = "Reader"
        elif stage in ("rack_front", "insert", "lower_into_slot", "unclamp", "open_hand", "retract", "park", "settle"):
            view = "Rack"
        else:
            view = "Overview"
        if view != self.active_view:
            self.active_view = view
            self.review_cuts.append((frame, view))
        grip_view = _view(*_grip_view(FEED[min(cell.index, len(FEED) - 1)][1], cell.position[2]))
        self.grip.Set(grip_view, frame)
        transform, focal = (grip_view, self.grip_focal) if view == "Grip" else self.views[view]
        self.review[0].Set(transform, frame)
        self.review[1].Set(focal, frame)

    def save(self, frames):
        self.stage.SetStartTimeCode(1)
        self.stage.SetEndTimeCode(frames)
        self.stage.GetRootLayer().Save()
