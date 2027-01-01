"""Presentation-only shading, stationery and window light for the filing desk."""

import numpy as np
from pxr import Sdf, UsdGeom, UsdLux, UsdShade, Vt

from litchisim.render.ovrtx import film, solids

from .surfaces import generate


def _materials(stage, maps):
    def finish(name, color, roughness, metal=0.0, **extra):
        return film.omni_surface(
            stage, "/World/Finishes/" + name, diffuse_reflection_color=color,
            diffuse_reflection_weight=1.0, specular_reflection_roughness=roughness,
            metalness=metal, **extra,
        )

    def stippled(name, color, roughness, strength):
        return finish(name, color, roughness, geometry_normal_image=maps["stipple"],
                      geometry_normal_strength=strength)

    return {
        "carpet": stippled("Carpet", (0.107, 0.108, 0.092), 0.87, 2.6),
        "guide": finish("Brushed", (1, 1, 1), 0.39, 0.66, **maps["deck"]),
        "cover": finish("Leather", (1, 1, 1), 0.63, **maps["cover"]),
        "page_edges": finish("Edges", (0.76, 0.706, 0.57), 0.82),
        "desk": finish("Walnut", (1, 1, 1), 0.43, **maps["desk"]),
        "paint": finish("Enamel", (0.012, 0.115, 0.14), 0.36, 0.19,
                        coat_weight=0.21, coat_roughness=0.28, **maps["paint"]),
        "steel": finish("Nickel", (0.71, 0.72, 0.69), 0.21, 0.93),
        "deck": finish("Gunmetal", (0.16, 0.19, 0.215), 0.39, 0.62),
        "rubber": finish("Rubber", (0.018, 0.021, 0.027), 0.59),
        "paper": finish("Stock", (0.84, 0.81, 0.72), 0.84, diffuse_reflection_roughness=0.55, **maps["paper"]),
        "housing": stippled("Housing", (0.62, 0.65, 0.675), 0.28, 0.37),
        "pad": finish("Pad", (0.095, 0.16, 0.2), 0.6),
        "collar": finish("Anodized", (0.06, 0.19, 0.245), 0.32, 0.62),
        "wall": stippled("Plaster", (0.34, 0.4, 0.36), 0.84, 1.35),
        "linen": finish("Bookcloth", (0.42, 0.16, 0.058), 0.67),
        "brass": finish("Brass", (0.64, 0.36, 0.112), 0.32, 0.83),
        "glaze": finish("Glaze", (0.235, 0.342, 0.298), 0.31, coat_weight=0.32),
        "wood": finish("Cedar", (0.62, 0.35, 0.15), 0.53),
        "lead": finish("Graphite", (0.03, 0.035, 0.04), 0.41, 0.41),
        "manila": finish("Manila", (0.59, 0.42, 0.235), 0.77),
    }


def _surface(name):
    if name == "desk":
        return "desk"
    if name == "deck_front":
        return "guide"
    if name == "notebook_cover":
        return "cover"
    if name == "notebook_pages":
        return "page_edges"
    if name == "press_panel_finish":
        return "paint"
    if name.startswith(("punch_", "lever_")) or name.endswith("_hinge_pin") or name == "paper_guide":
        return "steel"
    if name.startswith(("paper_", "slug_")):
        return "paper"
    if name in ("wall", "side_wall"):
        return "wall"
    if name.startswith("notebook"):
        return "linen"
    if name.endswith("coupler"):
        return "collar"
    if "sensor_frame" in name:
        return "pad"
    if "proximal_abd" in name or name == "tray_finish":
        return "rubber"
    if name.endswith("skin") or ("panda_link" in name and "link7_" not in name and "link0_" not in name):
        return "housing"
    return "deck"


def _project(v, faces):
    tri = v[faces]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    return np.abs(n).argmax(1)


def _coordinates(name, surface, v, faces):
    # MuJoCo centers the two rounded shells and the perforated panel in
    # principal-axis coordinates. The long edge of these meshes is local Z.
    if surface in ("desk", "wall", "housing"):
        axis = _project(v, faces)
        # For the veneer the long grain runs in X. At the cut ends the
        # growth rings continue across Y, with depth replacing length.
        components = np.array([[2, 1], [0, 2], [0, 1]])[axis]
        xy = np.take_along_axis(v[faces], components[:, None, :], axis=2)
        tile = {"desk": (0.86, 0.43), "wall": 0.48, "housing": 0.17}[surface]
        return xy / tile + 0.5
    if name == "deck_front":
        return v[:, :2] / (0.298, 0.066) + 0.5
    if name == "notebook_cover":
        return v[:, :2] / (0.148, 0.19) + 0.5
    if name == "press_panel_finish":
        # Unfold the sides so the orange peel of the enamel keeps its scale.
        tri = v[faces]
        axis = _project(v, faces)
        xy = tri[:, :, [2, 1]] * (1, -1)
        xy[axis == 1, :, 1] = tri[axis == 1, :, 0] - 0.035
        xy[axis == 2, :, 0] = tri[axis == 2, :, 0] + 0.134
        return xy / (0.286, 0.088) + 0.5
    if name == "paper_stock":
        xy = v[:, [2, 1]] * (1, -1) + (0, 0.108 + v[:, 1].min())
    elif name == "paper_tail":
        xy = v[:, :2] + (0, -0.037)
    elif name.startswith("slug_"):
        xy = v[:, :2] + (0.108 * (int(name[-1]) - 1), 0.094)
    else:
        return None
    return xy / (0.28, 0.216) + 0.5


def _shade(mesh, name, materials):
    faces = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
    points = np.asarray(mesh.GetPointsAttr().Get())
    surface = _surface(name)
    uv = _coordinates(name, surface, points, faces)
    if uv is not None:
        mode = "faceVarying" if uv.ndim == 3 else "vertex"
        st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, mode)
        st.Set(Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(uv.reshape(-1, 2), np.float32)))
    normals = solids.crease_normals(points, faces, angle=43)
    mesh.CreateNormalsAttr().Set(film.vec3(normals.reshape(-1, 3)))
    mesh.SetNormalsInterpolation("faceVarying")
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(materials[surface])


def _office(stage, materials):
    def block(name, center, size, finish):
        part = solids.rounded_box(size, center, radius=0.001)
        if finish == "board":
            finish = "desk"
            part = part._replace(uv=part.uv / (0.86, 0.43) + np.asarray(center[:2]))
        film.write_mesh(stage, "/World/Office/" + name, *part, material=materials[finish])

    block("Floor", (0.692, -0.945, -0.75), (3.0, 2.5, 0.02), "carpet")
    for i, x in enumerate((-0.67, 0.67)):
        block(f"DeskEnd{i}", (x, -0.035, -0.384), (0.024, 0.59, 0.712), "board")
    block("Shelf", (0.01, 0.252, 0.141), (0.45, 0.106, 0.014), "board")
    for i, x in enumerate((-0.182, 0.199)):
        block(f"Upright{i}", (x, 0.300, 0.08), (0.019, 0.010, 0.108), "deck")
    for i, color in enumerate(("manila", "paint", "linen", "page_edges", "pad", "manila")):
        x = -0.18 + i * 0.035
        y = 0.246 + 0.003 * np.sin(4 * i)
        block(f"Folder{i}", (x, y, 0.248), (0.032, 0.089, 0.2), color)
        rim = solids.lathe([(0, 0), (0.0062, 0), (0.0062, 0.001), (0, 0.001)], sections=32)
        turn = np.array(((1, 0, 0), (0, 0, -1), (0, 1, 0)))
        rim = rim.moved((x, y - 0.0445, 0.161), turn)
        film.write_mesh(stage, f"/World/Office/Rim{i}", *rim, material=materials["brass"])
        hole = solids.lathe([(0, 0), (0.0047, 0), (0.0047, 0.0002), (0, 0.0002)], sections=32)
        hole = hole.moved((x, y - 0.0455, 0.161), turn)
        film.write_mesh(stage, f"/World/Office/Inset{i}", *hole, material=materials["rubber"])
        block(f"Index{i}", (x, y - 0.0448, 0.201), (0.023, 0.0006, 0.053), "page_edges")
        block(f"Tab{i}", (x, y - 0.0452, 0.221), (0.022, 0.0002, 0.006), "paint" if i < 3 else "linen")
    for i, z in enumerate((0.004, 0.049, 0.094)):
        block(f"Inbox{i}", (-0.245, 0.184, z), (0.198, 0.158, 0.008), "board")
        block(f"Pull{i}", (-0.245, 0.10425, z), (0.046, 0.0015, 0.006), "brass")
        if i < 2:
            for j in range(7):
                block(f"Mail{i}_{j}", (-0.245 + 0.004 * np.cos(j), 0.182 + 0.01 * np.sin(11 * j + i),
                                      z + 0.005 + 0.002 * j), (0.156, 0.138, 0.002),
                      "manila" if (i + j) % 3 == 0 else "page_edges")
            for j, x in enumerate((-0.339, -0.151)):
                block(f"Side{i}_{j}", (x, 0.184, z + 0.0225), (0.010, 0.158, 0.037), "board")
    _pencils(stage, materials)
    block("Rail", (0, 0.30, 0.013), (0.92, 0.01, 0.026), "deck")


def _pencils(stage, materials):
    def piece(name, profile, offset, finish, sections=64, rotation=None):
        part = solids.lathe(profile, sections).moved(offset, rotation)
        film.write_mesh(stage, "/World/Office/" + name, *part, material=materials[finish])

    cup = [(0, 0), (0.031, 0), (0.033, 0.003), (0.034, 0.08),
           (0.033, 0.081), (0.031, 0.081), (0.030, 0.08), (0.029, 0.006), (0, 0.006)]
    piece("Cup", cup, (0.453, 0.15, 0), "glaze")
    for i, color in enumerate(("paint", "linen", "wood", "deck", "linen")):
        c, s = np.cos(i * 1.25), np.sin(i * 1.25)
        a = 0.16 + 0.015 * i
        u, v = np.cos(a), np.sin(a)
        turn = ((u*c, -s, v*c), (u*s, c, v*s), (-v, 0, u))
        radius = 0.026 - 0.075 * np.tan(a)
        pos = (0.453 + radius * c, 0.15 + radius * s, 0.006 + 0.004 * v)
        top = (0.13, 0.155, 0.118, 0.16, 0.14)[i]
        piece(f"Pencil{i}", [(0, 0), (0.004, 0), (0.004, top)], pos, color, 6, turn)
        piece(f"Point{i}", [(0.004, top), (0.001, top + 0.012)], pos, "wood", 6, turn)
        piece(f"Lead{i}", [(0.001, top + 0.012), (0, top + 0.015)], pos, "lead", 6, turn)


def _window(stage):
    film.area_light(stage, "/World/Window", (0.265, 0.43), (-0.62, -0.49, 0.54), (0, 0, 0),
                    13500, (1.0, 0.937, 0.843))
    film.area_light(stage, "/World/Bounce", (0.66, 0.68), (0.65, -0.2, 0.73), (0, 0, 0),
                    1770, (0.73, 0.86, 1.0))
    film.area_light(stage, "/World/Strip", (0.38, 0.12), (0.08, 0.245, 0.38), (0, -0.07, 0),
                    3700, (1, 0.96, 0.88))
    film.area_light(stage, "/World/Casement", (0.19, 0.47), (0.83, 0.108, 0.43), (0, 0, 0.06),
                    4700, (1, 0.91, 0.79))
    dome = UsdLux.DomeLight.Define(stage, "/World/Daylight")
    dome.CreateIntensityAttr(90.0)


def dress(stage, objects, environment, indices):
    materials = _materials(stage, generate(environment.parent))
    for item in objects:
        mesh = UsdGeom.Mesh.Get(stage, f"/World/{item['prim_name']}/Geometry")
        _shade(mesh, item["name"], materials)
    _office(stage, materials)
    lift = solids.smoothstep((indices / stage.GetTimeCodesPerSecond() - 1.90) / 2.16)[:, None]
    eyes = (-0.516, -0.60, 0.223) + lift * (0.062, 0.017, 0.517)
    aims = (0, -0.065, 0.065) + lift * (-0.01, -0.048, -0.032)
    film.film_camera(stage, "/World/ReleaseCamera", eyes, aims, (0, -0.055, 0.039), 49, 7.5)
    lights = film.new_stage(environment, fps=stage.GetTimeCodesPerSecond())
    _window(lights)
    lights.GetRootLayer().Save()
