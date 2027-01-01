"""Presentation layer for the recorded kitchen. All dimensions are metres."""

from collections import defaultdict

import numpy as np
import trimesh
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade
from scipy.spatial.transform import Rotation

from litchisim.render.ovrtx import film
from litchisim.render.ovrtx.mesh_normals import compute_facevarying_crease_normals

from . import finishes


def _material(stage, name, color, roughness, metal=0.0):
    path = "/Kitchen/Finishes/" + name
    mat = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path + "/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metal)
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return mat


def _kitchen(stage, mats):
    """Dress the existing shelf, rear counter and cabinet fronts."""
    parts = defaultdict(list)

    def box(name, center, size):
        parts[name].append(trimesh.creation.box(size).apply_translation(center))

    def vessel(name, x, y, z, section):
        mesh = trimesh.creation.revolve(np.asarray(section), sections=48)
        parts[name].append(mesh.apply_translation((x, y, z)))

    # Original back wall at 1.67, counter top at .2225, shelf .4145 to .4395.
    for row in range(3):
        for i in range(-18, 19):
            box("Tile", (.155 * i + .0775 * (row % 2), 1.665, .254 + .063 * row),
                (.152, .010, .060))
    for x in (-1.59, -.78, .04, .86, 1.68):
        box("Brass", (x, 1.656, .3505), (.019, .008, .120))
        box("Brass", (x, 1.553, .4125), (.019, .214, .004))
    for i in range(-5, 6):
        x = i * .48
        box("Panel", (x, 1.379, -.095), (.476, .002, .536))
        box("Brass", (x, 1.354, .104), (.128, .012, .009))
        for offset in (-.055, .055):
            box("Brass", (x + offset, 1.369, .104), (.009, .018, .009))
    for x, h, r, finish in [(-1.08, .126, .063, "Celadon"), (-.90, .149, .075, "Ivory"),
                            (.63, .151, .068, "Rust"),
                            (.265, .094, .059, "Celadon")]:
        vessel(finish, x, 1.51, .2225, [(0, 0), (.82*r, 0), (r, .01), (r, h-.012),
                                        (.95*r, h-.004), (.86*r, h), (0, h)])
        vessel("Oak", x, 1.51, .2225+h, [(0, 0), (.92*r, 0), (.92*r, .011),
                                         (.86*r, .014), (0, .014)])
    # The pot rests on the counter. Its two handle tabs meet the cylindrical bands.
    vessel("Steel", .462, 1.519, .2225, [(0, 0), (.05, 0), (.057, .005),
                                         (.041, .058), (.041, .066), (.039, .072),
                                         (.032, .076), (.053, .148), (.053, .157),
                                         (.046, .157), (.031, .081), (0, .081)])
    vessel("Enamel", .462, 1.519, .3795, [(0, 0), (.054, 0), (.054, .003),
                                          (.009, .01), (.011, .021), (0, .021)])
    box("Enamel", (.537, 1.519, .330), (.013, .017, .098))
    for z, half in ((.2845, .041), (.3745, .053)):
        box("Enamel", (.462 + (.0685 + half)/2, 1.519, z), (.0685-half, .015, .007))
    for x in (-.69, -.54, .23, .395, 1.03):
        vessel("Ivory", x, 1.495, .4395, [(0, 0), (.031, 0), (.033, .006),
                                           (.055, .022), (.064, .041), (.064, .048),
                                           (.061, .049), (.056, .04), (.046, .025),
                                           (.029, .009), (0, .009)])
    for name, group in parts.items():
        mesh = trimesh.util.concatenate(group)
        normals = compute_facevarying_crease_normals(mesh.vertices, mesh.faces)
        film.write_mesh(stage, "/Kitchen/" + name, mesh.vertices, mesh.faces,
                        n=normals.reshape(-1, 3, 3), material=mats[name])


def _light(stage):
    point = (0., -.29, .49)
    film.area_light(stage, "/Kitchen/Window", (1.18, 1.62), (-.83, -1.24, 1.15),
                    point, 5260, (.94, .975, 1.))
    film.area_light(stage, "/Kitchen/Skylight", (.85, .65), (.57, .37, 1.27),
                    point, 5380, (1., .865, .71))
    film.area_light(stage, "/Kitchen/Bounce", (1.45, 1.), (1.24, -1.52, .88),
                    point, 3750, (1., .955, .91))
    film.area_light(stage, "/Kitchen/UnderShelf", (2.85, .08), (0., 1.444, .412),
                    (0., 1.505, .215), 2400, (1., .75, .51))


def _front_room(stage):
    """Light the half of the kitchen behind the prescribed views.

    Those views turn away from the work lights. The original room also has no
    ceiling and its side walls stop at Y=-2, so a dim dome shows in the openings.
    """
    film.area_light(stage, "/Kitchen/Room", (4.2, 1.2), (0., -1.5, 2.2),
                    (0., -3.3, .9), 2000, (1., .93, .84))
    dome = UsdLux.DomeLight.Define(stage, "/Kitchen/Surround")
    dome.CreateIntensityAttr(160.)
    dome.CreateColorAttr(Gf.Vec3f(.86, .93, .80))


def _camera(stage, source):
    """Leave the calibrated lens and native motion in the capture intact."""
    path = "/World/envs/env_0/camera_source"
    camera = UsdGeom.Camera.Define(stage, path)
    orient = camera.GetPrim().CreateAttribute("xformOp:orient", Sdf.ValueTypeNames.Quatd)
    translate = camera.GetPrim().CreateAttribute("xformOp:translate", Sdf.ValueTypeNames.Double3)
    for frame in source.GetPrimAtPath(path).GetAttribute("xformOp:translate").GetTimeSamples():
        t = frame / source.GetTimeCodesPerSecond()
        if t < 2.5:
            target = (-.062, -.225, .406)
            azimuth, elevation, distance, stop = -77, 16, 2.425 - .046*t, 3.7
        elif t < 5.:
            u = np.clip((t - 3.1) / 1.9, 0., 1.)
            u = u*u*(3. - 2.*u)
            azimuth, elevation, distance, stop = -111 + 7*u, 16.5, .353 + .036*u, 10.
            target = (.004 + .038*u, -.294, .539 - .028*u)
        else:
            u = np.clip((t - 5.) / 2.95, 0., 1.)
            u = u*u*(3. - 2.*u)
            azimuth, elevation, distance, stop = -78 - 3*u, 19., .554, 6.3
            target = (.035, -.29, .479 - .017*u)
        a, e = np.deg2rad([azimuth, elevation])
        direction = np.array([np.cos(a)*np.cos(e), np.sin(a)*np.cos(e), np.sin(e)])
        eye = target + direction*distance
        quat = Rotation.from_matrix(film.look_at(eye, target)[:3, :3]).as_quat()
        translate.Set(Gf.Vec3d(*eye), frame)
        orient.Set(Gf.Quatd(float(quat[3]), Gf.Vec3d(*quat[:3])), frame)
        camera.CreateFocusDistanceAttr().Set(distance - (.065 if t < 2.5 else .019 if t < 5. else .009), frame)
        # The native stage uses metres. USD measures lens lengths in tenths of a unit.
        camera.CreateFStopAttr().Set(stop * 100., frame)


def environment(episode, directory):
    """Author only stronger look opinions above a native OVRTX episode."""
    source = Usd.Stage.Open(str(episode))
    directory.mkdir(parents=True, exist_ok=True)
    layer = directory / "kitchen.usdc"
    stage = film.new_stage(layer, fps=source.GetTimeCodesPerSecond())
    mats = {name: _material(stage, name, *values) for name, values in {
        "Boards": ((.32, .18, .08), .45),
        "Stoneware": ((.83, .74, .58), .2),
        "Clay": ((.38, .15, .065), .58),
        "Leaf": ((.05, .14, .035), .41),
        "Stem": ((.052, .119, .037), .58),
        "Steel": ((.55, .545, .52), .235, .91),
        "Enamel": ((.023, .032, .032), .23, .08),
        "Tile": ((.56, .57, .48), .23),
        "Panel": ((.139, .221, .215), .38),
        "Brass": ((.51, .32, .15), .30, .83),
        "Ivory": ((.72, .67, .56), .19),
        "Celadon": ((.145, .263, .245), .2),
        "Rust": ((.4, .095, .035), .28),
        "Oak": ((.33, .15, .067), .43),
        "Graphite": ((.037, .042, .048), .31, .39),
        "Cuff": ((.030, .032, .035), .60),
        "Shell": ((.6, .613, .62), .275, .06),
        "Pad": ((.073, .08, .086), .64),
        "Pith": ((.71, .555, .268), .62),
        "Peel": ((.95, .55, .09), .37),
        "Flesh": ((.95, .81, .5), .30),
        "Edge": ((.795, .636, .304), .55),
    }.items()}
    finishes.housing(mats)
    finishes.leaves(mats["Leaf"])
    finishes.wood(mats["Boards"])
    finishes.glaze(mats["Stoneware"])
    _kitchen(stage, mats)
    _light(stage)
    root = source.GetPrimAtPath("/World/envs/env_0")
    if source.GetPrimAtPath(root.GetPath().AppendChild("robot_0")):
        _camera(stage, source)
    else:
        _front_room(stage)
    fruit = finishes.fruit(root, mats)
    # prep_station groups the original fixtures by material, in insertion order.
    fixtures = {"prep_0": "Panel", "prep_9": "Brass", "prep_11": "Stoneware",
                "prep_12": "Clay", "prep_13": "Stem", "prep_14": "Leaf",
                "prep_15": "Leaf", "banana_torn_edges": "Edge"}
    for part in root.GetChildren():
        name = part.GetName()
        mesh = UsdGeom.Mesh(source.GetPrimAtPath(part.GetPath().AppendChild("Geometry")))
        if not mesh:
            continue
        dest = UsdGeom.Mesh(stage.OverridePrim(mesh.GetPath()))
        finish = fixtures.get(name)
        if name.startswith("robot_"):
            original = UsdShade.MaterialBindingAPI(mesh).ComputeBoundMaterial()[0]
            surface = original.ComputeSurfaceSource()[0]
            red = surface.GetInput("diffuseColor").Get()[0]
            finish = "Shell" if red > .5 else "Graphite" if red < .1 else "Pad"
            if finish == "Graphite" and finishes.broad_faces(mesh):
                finish = "Cuff"
        if name in {"prep_2", "prep_3", "prep_4", "prep_5"}:
            finish = "Boards"
            points = np.asarray(mesh.GetPointsAttr().Get(0))
            faces = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
            finishes.texcoords(dest, finishes.wood_uv(points, faces))
        if finish == "Stoneware":
            finishes.texcoords(dest, finishes.bowl_uv(np.asarray(mesh.GetPointsAttr().Get(0))))
        if finish == "Clay":
            points = np.asarray(mesh.GetPointsAttr().Get(0))
            faces = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
            finishes.texcoords(dest, finishes.clay_uv(points, faces, mats[finish]))
        if name == "banana_torn_edges":
            finishes.texcoords(dest, finishes.edge_uv(mesh, mats[finish]))
        if finish == "Leaf":
            finishes.texcoords(dest, finishes.leaf_uv(np.asarray(mesh.GetPointsAttr().Get(0))))
        if name in fruit:
            finish, st = fruit[name]
            finishes.texcoords(dest, st)
        if finish:
            UsdShade.MaterialBindingAPI.Apply(dest.GetPrim()).Bind(mats[finish])
        if name.startswith("robot_") or name in ("prep_11", "banana_flesh"):
            points = np.asarray(mesh.GetPointsAttr().Get(0))
            faces = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
            if name.startswith("robot_"):
                finishes.texcoords(dest, finishes.housing_uv(points, faces))
            normals = compute_facevarying_crease_normals(points, faces)
            dest.CreateNormalsAttr().Set(film.vec3(normals))
            dest.SetNormalsInterpolation("faceVarying")
    stage.GetRootLayer().Save()
    return layer
