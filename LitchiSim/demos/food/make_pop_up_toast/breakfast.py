"""A stronger USD look layer. All lengths are metres and all capture meshes stay intact."""

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade, Vt

from litchisim.render.ovrtx import film
from litchisim.render.ovrtx.solids import box_uv, crease_normals, lathe, merge, rounded_box, smoothstep, tube
from .finishes import brushed, crumb, crust, earthenware, grip, linen, oak, scale, surface


def _finishes(stage, original, objects):
    rubber = surface(stage, "Graphite", (.012, .016, .019), .49)
    chrome = surface(stage, "Polish", (.41, .45, .465), .32, .94)
    dark = surface(stage, "BlackNickel", (.075, .088, .10), .28, .79)
    shell = surface(stage, "Shell", (.034, .042, .05), .43)
    enamel = surface(stage, "DeepSea", (.027, .155, .17), .25, .19, .41)
    pearl = surface(stage, "Porcelain", (.74, .69, .58), .29, coat=.25)
    white = surface(stage, "Robot", (.62, .63, .61), .33, coat=.12)
    pad = surface(stage, "Pad", (.056, .105, .12), .63)
    timber = surface(stage, "Oak", oak)
    finishes = dict(
        counter=timber, backsplash=surface(stage, "Grout", (.135, .125, .108), .84),
        black_foot=rubber, plinth=dark, front=surface(stage, "Brush", brushed, metal=.76),
        back=enamel, left_end=enamel, divider=dark, dial_rim=chrome, shade_mark=pearl,
        end_near=surface(stage, "Scale", scale, metal=.19, coat=.41),
        shade_dial=rubber, lever=surface(stage, "Grip", grip), crumb=surface(stage, "Crumb", crumb),
        crust=surface(stage, "Crust", crust),
    )
    for item in objects:
        name = item["name"]
        path = "/World/" + item["prim_name"] + "/Geometry"
        prim = stage.OverridePrim(path)
        if name in finishes:
            material = finishes[name]
        elif name.startswith("end_"):
            material = enamel
        elif name.endswith("_lip"):
            material = chrome
        elif name.startswith(("l_", "r_")):
            material = white
            if name.endswith(("_coupler", "link0_visual_0", "link7_visual_0")):
                material = shell
            elif name.endswith("_mount_skin"):
                material = dark
            elif "tip_sensor" in name:
                material = pad
        else:
            material = dark
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(material)
        if name.endswith(("_lip", "_coupler", "link7_visual_0")) or name in ("crust", "dial_rim", "shade_dial"):
            # Coarse round parts get shading normals only. Their recorded points stay as captured.
            mesh = UsdGeom.Mesh.Get(original, path)
            faces = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
            normals = crease_normals(np.asarray(mesh.GetPointsAttr().Get()), faces, angle=48.)
            shaded = UsdGeom.Mesh(prim)
            shaded.CreateNormalsAttr(film.vec3(normals.reshape(-1, 3)))
            shaded.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
        if name in ("front", "counter", "crumb", "crust", "end_near", "lever"):
            mesh = UsdGeom.Mesh.Get(original, path)
            vertices = np.asarray(mesh.GetPointsAttr().Get())
            if name == "counter":
                uv = vertices[:, :2] / [1.35, .9] + .5
            else:
                # The compiled slice has local +Z across the loaf and +Y towards its crown.
                axes = {"front": [0, 2], "end_near": [1, 2], "lever": [0, 1]}
                uv = vertices[:, axes.get(name, [2, 1])]
                uv = .001 + .998 * (uv - uv.min(0)) / np.ptp(uv, axis=0)
            interpolation = "vertex"
            if name == "lever":
                faces = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
                top = np.all(vertices[faces, 2] > 0, axis=1)
                corners = vertices[faces] - vertices.min(0)
                facing = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
                # Plain sides sample the unmoulded margin at one scale in both directions.
                side = .004 + 2 * box_uv(corners.reshape(-1, 3), np.repeat(facing, 3, axis=0))
                uv = np.where(np.repeat(top, 3)[:, None], uv[faces].reshape(-1, 2), side)
                interpolation = "faceVarying"
            if name == "crust":
                # A front projection degenerates on the thin crust. Project each edge
                # across the slice thickness using the longer in-plane direction.
                faces = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
                tri = vertices[faces]
                uv = uv[faces]
                side = np.ptp(tri[:, :, 0], axis=1) > .001
                length = np.where((np.ptp(tri[:, :, 1], axis=1) > np.ptp(tri[:, :, 2], axis=1))[:, None],
                                  tri[:, :, 1], tri[:, :, 2])
                uv[side, :, 0] = .5 + length[side] / .116
                uv[side, :, 1] = .5 + tri[side, :, 0] / .096
                uv = uv.reshape(-1, 2)
                interpolation = "faceVarying"
            st = UsdGeom.PrimvarsAPI(prim).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, interpolation)
            st.Set(Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(uv, np.float32)))
    return timber, pearl, dark


def _towel(stage):
    """Folded cotton resting on the counter. Layers share a continuous warp."""
    import trimesh

    cloth = surface(stage, "Cotton", linen)
    angle = -.19
    c, s = np.cos(angle), np.sin(angle)
    box = trimesh.creation.box(extents=(.184, .321, .0036))
    for _ in range(5):
        box = box.subdivide()
    for i in range(3):
        x, y, z = box.vertices.T.copy()
        x += .0019 * i + .003 * np.sin(21 * y + .6 * i)
        y += -.0034 * i + .004 * np.sin(31 * x + .35 * i)
        fold = .43 * np.sin(59 * x + 16 * y) + .25 * np.cos(15 * x - 86 * y)
        fold += .72 * np.exp(-((x - .034 + .27 * y) / .012) ** 2)
        z = (z + .0018 + .0036 * i) * (1. + .36 * fold)
        points = np.c_[.317 + c * x - s * y, .116 + s * x + c * y, z]
        normals = crease_normals(points, box.faces, angle=55.)
        film.write_mesh(stage, f"/Breakfast/Room/Fold{i}", points, box.faces, normals,
                        box.vertices[:, :2] + [.015, .008], cloth, tile=.16)


def _kitchen(stage, timber, pearl, dark):
    def place(name, part, material):
        film.write_mesh(stage, "/Breakfast/Room/" + name, *part, material, tile=(1.35, .9))

    tiles = []
    for row in range(9):
        for col in range(-11, 12):
            x = .176 * (col + .5 * (row % 2))
            tiles.append(rounded_box((.173, .006, .085), (x, .557, .044 + .088 * row), .0018))
    place("Tile", merge(tiles), surface(stage, "Glaze", (.146, .216, .209), .32, coat=.15))
    place("Shelf", rounded_box((1.26, .154, .028), (-.27, .477, .329), .003), timber)
    for k, x in enumerate((-.77, .23)):
        place(f"Bracket{k}", merge([
            rounded_box((.021, .006, .105), (x, .551, .2575)),
            rounded_box((.021, .127, .005), (x, .4905, .3125)),
        ]), dark)

    def bowl(name, x, y, z, material):
        shape = lathe([(0, 0), (.038, 0), (.039, .006), (.049, .009), (.059, .015),
                       (.069, .026), (.076, .043), (.08, .064), (.079, .066),
                       (.076, .065), (.069, .039), (.058, .023), (.046, .015), (0, .012)])
        place(name, shape.moved((x, y, z)), material)

    blue = surface(stage, "Ink", (.044, .091, .126), .24, coat=.38)
    clay = surface(stage, "Clay", (.42, .077, .021), .32, coat=.16)
    bowl("Basin", -.61, .466, .343, blue)
    bowl("Salad", -.395, .468, .343, pearl)
    bowl("Serving", -.687, .214, 0., pearl)

    def crock(i, x, y, h, material):
        profile = [(0, 0), (.046, 0), (.052, .003), (.054, .01), (.054, h - .012),
                   (.052, h - .003), (.049, h), (0, h)]
        place(f"Crock{i}", lathe(profile).moved((x, y, 0)), material)
        cap = lathe([(0, 0), (.048, 0), (.053, .002), (.053, .013), (.051, .015),
                     (.016, .015), (.012, .019), (.012, .025), (.01, .027), (0, .027)])
        cap = cap._replace(uv=cap.v[:, :2] + [x, y])
        place(f"Lid{i}", cap.moved((x, y, h)), timber)

    crock(0, -.768, .443, .158, pearl)
    crock(1, -.632, .439, .136, blue)

    cup = lathe([(0, 0), (.029, 0), (.031, .004), (.036, .008), (.04, .021),
                 (.042, .085), (.041, .088), (.039, .088), (.038, .085),
                 (.036, .023), (.031, .012), (0, .01)])
    t = np.linspace(-np.pi / 2, np.pi / 2, 32)
    handle = tube(np.c_[.039 + .026 * np.cos(t), 0 * t, .049 + .024 * np.sin(t)], .0055)
    _towel(stage)
    tea_position = (-.364, .093, 0.)
    glaze = surface(stage, "Iron", earthenware, coat=.2)
    film.write_mesh(stage, "/Breakfast/Room/Cup", *cup.moved(tea_position), glaze, tile=(.268, .261))
    place("Handle", handle.moved(tea_position), clay)
    tea = lathe([(0, .066), (.037, .066), (.037, .068), (.036, .0674), (0, .0674)])
    place("BlackTea", tea.moved(tea_position), surface(stage, "Brew", (.047, .009, .002), .11))
    place("ShelfCup", merge([cup, handle]).moved((.122, .465, .343)), clay)


def _photography(stage, camera, times):
    area = film.area_light
    area(stage, "/Breakfast/Window", (.97, 1.14), (-.83, -.54, .87), (0, 0, .15), 2560, (1, .945, .88))
    area(stage, "/Breakfast/Return", (.75, .86), (.85, -.4, .7), (0, 0, .12), 1560, (.84, .93, 1))
    area(stage, "/Breakfast/Strip", (.59, .12), (-.04, .375, .63), (0, 0, .14), 3340, (1, .86, .66))
    sky = UsdLux.DomeLight.Define(stage, "/Breakfast/Sky")
    sky.CreateIntensityAttr(148.)
    sun = UsdLux.DistantLight.Define(stage, "/Breakfast/Sun")
    sun.CreateIntensityAttr(920.)
    sun.CreateColorAttr(Gf.Vec3f(1., .901, .798))
    sun.CreateAngleAttr(9.)
    UsdGeom.Xformable(sun).AddRotateXYZOp().Set(Gf.Vec3f(33., -50., 0.))
    area(stage, "/Breakfast/Bounce", (.45, .74), (-.48, -.78, .09), (0, 0, .16), 1200, (.86, .94, 1))
    sky.CreateColorAttr(Gf.Vec3f(.82, .92, 1.))
    if camera:
        s = smoothstep((times[:, None] - .86) / 2.76)
        eyes = [.214, -.789, .432] + s * [.145, .327, -.163]
        targets = [.058, -.019, .177] + s * [-.026, .019, -.070]
        focus = [0, -.064, .25] + s * [.065, .039, -.14]
        push = smoothstep((times[:, None] - 4.27) / 1.26)
        eyes += push * [-.151, .052, .015]
        targets += push * [-.028, -.018, .011]
        focus += push * [-.065, -.009, .066]
        film.film_camera(stage, "/World/" + camera, eyes, targets, focus, 39. + 5.5 * push[:, 0], 5.6)


def dress(source, path, manifest, times, camera):
    original = Usd.Stage.Open(str(source))
    stage = film.new_stage(path, frames=len(times), fps=manifest["fps"])
    _kitchen(stage, *_finishes(stage, original, manifest["objects"]))
    _photography(stage, camera, times)
    stage.GetRootLayer().Save()
