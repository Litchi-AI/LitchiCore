"""Render-only tea counter, window and object-space material bindings."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image
from pxr import Gf, Sdf, UsdGeom, UsdShade, UsdLux, Vt
import trimesh as tm

from litchisim.render.ovrtx.film import area_light, write_mesh
from . import finishes

T = Sdf.ValueTypeNames
PACK = Path(__file__).resolve().parents[3] / "data/runtime/tea"


def finish(stage, name, base, roughness, metal=0., normal=None):
    """Colour maps are sRGB, all scalar and normal channels are linear."""
    root = "/World/Finishes/" + name
    material = UsdShade.Material.Define(stage, root)
    shader = UsdShade.Shader.Define(stage, root + "/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    shader.CreateInput("metallic", T.Float).Set(metal)
    for slot, kind, value in (("diffuseColor", T.Color3f, base), ("roughness", T.Float, roughness),
                              ("normal", T.Normal3f, normal)):
        if value is None:
            continue
        port = shader.CreateInput(slot, kind)
        if not isinstance(value, Path):
            port.Set(value)
            continue
        reader = UsdShade.Shader.Define(stage, root + "/UV")
        reader.CreateIdAttr("UsdPrimvarReader_float2")
        reader.CreateInput("varname", T.Token).Set("st")
        uv = reader.CreateOutput("result", T.Float2)
        tex = UsdShade.Shader.Define(stage, root + "/" + slot)
        tex.CreateIdAttr("UsdUVTexture")
        tex.CreateInput("file", T.Asset).Set(Sdf.AssetPath("./" + value.name))
        tex.CreateInput("sourceColorSpace", T.Token).Set("sRGB" if slot == "diffuseColor" else "raw")
        tex.CreateInput("st", T.Float2).ConnectToSource(uv)
        for axis in ("S", "T"):
            tex.CreateInput("wrap" + axis, T.Token).Set("repeat")
        if slot == "normal":
            tex.CreateInput("scale", T.Float4).Set(Gf.Vec4f(2, 2, 2, 1))
            tex.CreateInput("bias", T.Float4).Set(Gf.Vec4f(-1, -1, -1, 0))
        port.ConnectToSource(tex.CreateOutput("r", T.Float) if slot == "roughness"
                             else tex.CreateOutput("rgb", T.Float3))
    return material


def set_uv(prim, uv):
    st = UsdGeom.PrimvarsAPI(prim).CreatePrimvar("st", T.TexCoord2fArray, "vertex")
    st.Set(Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(uv, np.float32)))


def polish(prim):
    """Average local face normals on rounded CAD parts, retaining hard creases."""
    mesh = UsdGeom.Mesh(prim)
    v = np.asarray(mesh.GetPointsAttr().Get())
    a, b, c = v.reshape(-1, 3, 3).transpose(1, 0, 2)
    face = np.cross(b-a, c-a)
    face /= np.maximum(np.linalg.norm(face, axis=1, keepdims=True), 1e-14)
    n = np.repeat(face, 3, axis=0)
    _, groups = np.unique(v, axis=0, return_inverse=True)
    groups = groups.ravel()
    mean = np.zeros((groups.max()+1, 3), np.float32)
    np.add.at(mean, groups, n)
    mean /= np.maximum(np.linalg.norm(mean, axis=1, keepdims=True), 1e-14)
    rounded = mean[groups]
    mask = (n * rounded).sum(1) > .89
    n[mask] = rounded[mask]
    mesh.CreateNormalsAttr().Set(Vt.Vec3fArray.FromNumpy(n))
    mesh.SetNormalsInterpolation("vertex")


def counter(stage, wood, clay, dark, ivory):
    """Tea storage behind the table. The measured workspace ends at y = 0.684 m."""
    def place(name, model, centre, mat, smooth=False):
        v = model.vertices + centre
        f = np.asarray(model.faces)
        # Box projection keeps the front and top grain aligned along the boards.
        tri = v[f]
        uv = np.stack([tri[..., 0], tri[..., 2]], axis=-1)
        top = abs(model.face_normals[:, 2]) > .8
        uv[top, :, 1] = tri[top, :, 1]
        write_mesh(stage, "/World/Counter/" + name, v, f,
                   model.vertex_normals if smooth else None, uv, mat, tile=.94)

    def board(name, x, y, z, w, d, h, mat=wood):
        place(name, tm.creation.box((w, d, h)), (x, y, z), mat)

    def lathe(name, xyz, rz, mat):
        place(name, tm.creation.revolve(np.array(rz)*.001, sections=48), xyz, mat, True)

    plaster = finish(stage, "Plaster", (.37, .355, .272), .84)
    brass = finish(stage, "Brass", (.39, .223, .095), .33, .87)
    ash = finish(stage, "Ash", (.058, .048, .032), .47)
    teal = finish(stage, "Bottle", (.034, .107, .079), .17)
    linen = finish(stage, "Linen", (.58, .486, .33), .76)
    # Recessed shelves and slatted sliding doors.
    board("Wall", 0, 1.64, .6, 6, .06, 3, plaster)
    board("Cabinet", 0, 1.38, -.37, 4.5, .45, .43, ash)
    board("Worktop", 0, 1.35, -.148, 4.56, .57, .043)
    board("Apron", 0, 1.103, -.18, 4.51, .062, .036, ash)
    for i in range(10):
        x = (i-4.5)*.446
        board(f"Door{i}", x, 1.138, -.383, .435, .024, .372, ash)
        for j in range(12):
            board(f"Slat{i}_{j}", x+(j-5.5)*.034, 1.123, -.388, .024, .013, .329)
        for j, sign in enumerate([-1, 1]):
            board(f"Rail{i}_{j}", x, 1.119, -.388+sign*.176, .44, .023, .025)
            board(f"Stile{i}_{j}", x+sign*.206, 1.119, -.388, .029, .022, .339)
        board(f"Latch{i}", x+.161, 1.112, -.314, .043, .015, .092, ash)
        board(f"Pull{i}", x+.161, 1.094, -.314, .013, .024, .072, brass)
    board("Shelf", 0, 1.47, .216, 4.4, .31, .036)
    board("Ledge", 0, 1.323, .239, 4.4, .01, .014, ash)
    for j, x in enumerate([-1.95, -1.16, -.32, .46, 1.34]):
        board(f"Post{j}", x, 1.56, .41, .047, .13, 1.07)
    for i in range(15):
        board(f"Tile{i}", -.04+(i-7)*.298, 1.596, -.024, .296, .024, .193, ash)
    # A paper screen in the left bay catches the window light.
    board("Screen", -1.63, 1.312, .506, .96, .021, 1.26, linen)
    for i in range(9):
        board(f"Upright{i}", -2.103+i*.119, 1.291, .506, .014, .022, 1.26, ash)
    for i in range(8):
        board(f"Cross{i}", -1.63, 1.29, -.114+i*.164, .973, .022, .014, ash)

    def tin(i, x, y, z, r, h, body):
        pos = (x, y, z)
        lathe(f"Caddy{i}", pos, [(0, 0), (r-6, 0), (r, 4), (r, h-14), (r-4, h-9), (0, h-9)], body)
        for j, t in enumerate((7, h-21)):
            lathe(f"Hoop{i}_{j}", pos, [(r-.3, t), (r+.6, t), (r+.6, t+1.8), (r-.3, t+1.8)], brass)
        lathe(f"Cover{i}", pos, [(r, h-18), (r+1, h-17), (r+1, h-4), (r-2, h),
                                  (r-12, h), (r-14, h-2), (0, h-2)], body)
        if i % 2 == 0:
            lathe(f"Label{i}", pos, [(r+.15, h*.35), (r+.15, h*.67)], linen)

    surface = -.1265
    for i, preset in enumerate([(-1.04, 1.34, surface, 61, 168, dark),
                                (-.878, 1.398, surface, 75, 212, teal),
                                (-.748, 1.291, surface, 57, 136, clay),
                                (.67, 1.28, surface, 69, 175, dark),
                                (-.93, 1.44, .234, 71, 161, clay),
                                (-.76, 1.46, .234, 71, 161, clay),
                                (.100, 1.44, .234, 77, 187, teal)]):
        tin(i, *preset)
    # Nested porcelain tasting cups with unglazed feet on a service tray.
    board("Tray", .265, 1.252, surface+.01, .446, .287, .02, ash)
    for j in range(2):
        board(f"TrayLip{j}", .265, 1.252+(j-.5)*.282, surface+.026, .447, .008, .018)
    for i, (x, y, z, count) in enumerate([(.148, 1.247, surface+.02, 3), (.282, 1.31, surface+.02, 4),
                                          (.382, 1.192, surface+.02, 1), (-.19, 1.445, .234, 3),
                                          (-.043, 1.45, .234, 2)]):
        for j in range(count):
            p = (x+.002*np.sin(j), y, z+.021*j)
            lathe(f"Cup{i}_{j}", p, [(0, 0), (23, 0), (23, 5), (31, 7), (42, 14),
                                      (51, 28), (56, 49), (55, 51), (52, 51), (48, 30),
                                      (40, 18), (23, 10), (0, 10)], ivory)
            lathe(f"Edge{i}_{j}", p, [(55.5, 46), (56.6, 49), (55, 51)], teal)
    # A pot of wooden tea scoops and tongs.
    lathe("Tools", (-.487, 1.35, surface), [(0, 0), (46, 0), (54, 10), (58, 132),
                                          (57, 140), (51, 140), (49, 12), (0, 12)], teal)
    for i in range(9):
        direction = [np.sin(i*2.4), np.cos(i*2.4)]
        base = np.array([-.487, 1.35, surface+.018])
        tip = base + np.array([.081*direction[0], .081*direction[1], .247+.042*np.cos(i*8)])
        place(f"Tong{i}", tm.creation.cylinder(.0055, segment=[base, tip], sections=12),
              (0, 0, 0), linen if i % 3 else wood)
        if i % 3 == 0:
            spoon = tm.creation.icosphere(subdivisions=2).apply_scale([.017, .008, .039])
            place(f"Spoon{i}", spoon, tip, wood, True)


def wrap(v):
    """Cylindrical chart per corner, with the join outside each triangle."""
    centre = (v.min(0) + v.max(0)) * .5
    x, y, z = (v - centre).T
    u = (.5 + np.arctan2(y, x) / (2*np.pi)).reshape(-1, 3)
    seam = np.ptp(u, axis=1) > .5
    u[seam] += u[seam] < .5
    return np.column_stack((u.ravel(), .5 + z / np.ptp(z) * .99))


def inset(prim, finish):
    """Tone the raised manufacturer's lettering to match the surrounding insert."""
    points = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get())
    _, idx = np.unique(points, axis=0, return_inverse=True)
    graph = tm.Trimesh(points, idx.reshape(-1, 3), process=False)
    parts = tm.graph.connected_components(graph.face_adjacency, nodes=np.arange(len(graph.faces)))
    trim = np.concatenate([ids for ids in parts if len(ids) < 100])
    sub = UsdShade.MaterialBindingAPI(prim).CreateMaterialBindSubset("Inlay", trim.tolist())
    UsdShade.MaterialBindingAPI.Apply(sub.GetPrim()).Bind(finish)


def dress(stage, bundle, folder):
    manifest = json.loads((bundle / "manifest.json").read_text())
    source = PACK / "textures/9bf03719631a6b14.png"
    colour, oil, pores = finishes.wood(folder, source)
    wood = finish(stage, "Oak", colour, oil, normal=pores)
    plank = np.asarray(Image.open(source).convert("RGB"), np.float32)
    floor = finish(stage, "Floor", finishes.save(folder/"floor.png", plank*[.52, .5, .455]), .66)
    dark = finish(stage, "Iron", (.056, .064, .068), .35, .7)
    clay = finish(stage, "Clay", (.284, .064, .024), .32)
    colour, rough, bump = finishes.glaze(folder)
    lid = finish(stage, "Celadon", colour, rough, normal=bump)
    enamel = finish(stage, "Teal", (.026, .11, .097), rough, normal=bump)
    muslin, weave = finishes.cotton(folder)
    cotton = finish(stage, "Cotton", muslin, .83, normal=weave)
    kraft, fibre = finishes.packet(folder)
    ivory = finish(stage, "Ivory", (.712, .676, .579), .21)
    porcelain = finish(stage, "Stoneware", finishes.porcelain(folder), .24, normal=bump)
    paper = finish(stage, "Kraft", kraft, .73, normal=fibre)
    steel = finish(stage, "Steel", (.54, .51, .46), .32, .94)
    brushed, roller, paint = finishes.hardware(folder)
    deck = finish(stage, "Hob", (.546, .527, .493), brushed, .95, roller)
    pearl = finish(stage, "Pearl", (.604, .601, .581), paint)
    joint = finish(stage, "Graphite", (.029, .034, .032), .51)
    leaves = []
    for i, tint in enumerate([(89, 70, 39), (62, 52, 26), (94, 69, 35), (65, 61, 29),
                              (108, 86, 43), (69, 54, 29), (74, 73, 40)]):
        colour, veins = finishes.oolong(folder, i, tint)
        leaves.append(finish(stage, f"Leaf{i}", colour, .51, normal=veins))
    with np.load(PACK / "scene.npz") as data:
        xy = data["tea_leaf_vertices"][:, :2]
        leaf_uv = .02 + .96 * (xy - xy.min(0)) / np.ptp(xy, axis=0)
    primary = {"m0_part0": wood, "m1_part0": wood, "m1_part1": steel, "m2_part0": joint,
               "m3_part0": deck, "m3_part1": steel, "m3_part2": dark, "m4_part0": lid,
               "m5_part0": porcelain, "m6_part0": enamel, "m7_part0": paper, "m263_part0": floor}
    for item in manifest["objects"]:
        name = item["name"]
        prim = stage.GetPrimAtPath("/World/envs/env_0/" + item["prim_name"] + "/Geometry")
        if name in ("m4_part0", "m5_part0", "m6_part0", "m7_part0"):
            polish(prim)
        label = item["metadata"].get("material", "")
        if name in primary:
            material = primary[name]
            if material in (wood, floor):
                v = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get())
                if material == floor:
                    set_uv(prim, v[:, :2] / (1.43, 1.78))
                else:
                    set_uv(prim, (v[:, :2] - [-.092, .184] + v[:, 2:3] + .174) / 1.016 + .5)
            elif material == deck:
                v = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get())
                set_uv(prim, v[:, :2]/.32)
            elif material == lid:
                v = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get())
                set_uv(prim, .5 + (v[:, :2] - (v.min(0) + v.max(0))[:2]*.5) / .256)
            elif material in (paper, enamel, porcelain):
                set_uv(prim, wrap(np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get())))
        elif name == "cotton_filter":
            material = cotton
            # Wall rings end at v=.58. Reserve the upper UV space for the flat bottom.
            uv = np.array(UsdGeom.PrimvarsAPI(prim).GetPrimvar("st").Get())
            planar = np.abs(uv[:, 1] * (34 / .58) - np.rint(uv[:, 1] * (34 / .58))) > .0001
            bottom = np.repeat(planar.reshape(-1, 3).any(1), 3)
            uv[bottom, 1] = .801 + (uv[bottom, 1] - .5) * 1.29
            set_uv(prim, uv)
        elif name.startswith("tea_"):
            set_uv(prim, leaf_uv)
            material = leaves[int(name[4:]) % len(leaves)]
        elif label.startswith(("Base White", "材质.")):
            material = pearl
            v = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get())
            set_uv(prim, np.column_stack([v[:, 0] + .37*v[:, 2], v[:, 1] - .4*v[:, 2]])/.11)
        elif label.startswith(("Dungeon_", "Material.", "sy_dark")):
            material = joint
        elif label.startswith(("黄金", "白色金属", "sy_steel", "Metal.")):
            material = steel
        else:
            continue
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(material)
        if name in ("m76_part0", "m77_part0"):
            inset(prim, joint)
    counter(stage, wood, clay, dark, ivory)


def lights(stage):
    for i, y in enumerate([-.05, .293, .636]):
        area_light(stage, f"/World/Window{i}", (.308, 1.56), (-1.18, y, 1.04),
                   (0, y-.293, .1), 8180, (.945, .975, 1.))
    area_light(stage, "/World/ScreenLight", (.65, .76), (-1.53, 1.012, .37),
               (-1.53, 1.31, .37), 612, (1., .932, .765))
    area_light(stage, "/World/Reflector", (1.6, 1.44), (.65, -1.24, .66),
               (0, 0, .08), 1850, (1., .96, .9))
    area_light(stage, "/World/Strip", (1.04, .27), (.44, .94, .94),
               (0, .03, .11), 4710, (1., .768, .49))
    area_light(stage, "/World/Pendant", (.76, .72), (.11, -.135, 1.24),
               (0, 0, 0), 2800, (1., .976, .93))
    sky = UsdLux.DomeLight.Define(stage, "/World/Sky")
    sky.CreateIntensityAttr(235.)
    sky.CreateColorAttr((.77, .85, 1.))
