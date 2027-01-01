"""Render-only rack aisle, work lights and lenses for the loading fixture."""
import numpy as np
from pxr import Gf, Usd, UsdGeom, UsdLux, UsdShade
import trimesh

from litchisim.render.ovrtx import film
from . import finishes
from litchisim.render.ovrtx.workcell_scenery import Furnishings, logistics


def photograph(stage, path, times):
    # Keep the rail ends stationary through launch, magnetic drag and docking.
    shots = [
        (2.56, (.22, -.27, .83), (-.62, .323, .553), (-.64, .386, .52), 48, 5.6),
        (6.08, (-.20, -1.03, .96), (-.62, .096, .478), (-.64, .022, .505), 43, 6.3),
        (9.0, (.301, -.936, .797), (-.539, .088, .498), (-.47, .082, .48), 49, 5.2),
        (np.inf, (.72, -2.31, .791), (.013, 0, .293), (.03, 0, .284), 49, 3.5),
    ]
    views = [next(row[1:] for row in shots if t < row[0]) for t in times]
    film.film_camera(stage, path, *zip(*views))


def lights(stage):
    sky = UsdLux.DomeLight.Define(stage, "/Bay/Sky")
    sun = UsdLux.DistantLight.Define(stage, "/Bay/Clerestory")
    sun.CreateAngleAttr(9)
    sun.CreateIntensityAttr(1450)
    sun.CreateColorAttr((1, .889, .745))
    UsdGeom.Xformable(sun).AddRotateXYZOp().Set(Gf.Vec3f(14, 49, 3))
    sky.CreateIntensityAttr(259)
    sky.CreateColorAttr((.80, .905, 1))
    film.area_light(stage, "/Bay/Window", (1.48, 1.10), (1.38, -.86, 1.85),
                    (-.38, 0, .35), 10000, (1, .904, .78))
    film.area_light(stage, "/Bay/Strip", (2.55, .28), (-.51, .81, 1.5),
                    (-.22, 0, .29), 15200, (.77, .88, 1))
    film.area_light(stage, "/Bay/Bounce", (1.1, 1.4), (-1.54, -1.06, 1.03),
                    (-.35, 0, .35), 2320, (1, .95, .88))


def aisle(parts):
    """Different stock heights and a service bay behind the pickup."""

    def box(p, size, finish):
        parts[finish].append(trimesh.creation.box(extents=size).apply_translation(p))

    # Seamed steel liner and a distribution box with surface-mounted conduit.
    box((0, 2.04, 1.28), (8, .06, 2.56), "wall")
    box((-3.1, .42, 1.28), (.05, 3.18, 2.56), "wall")
    box((0, 1.93, -.025), (8, .66, .05), "slab")
    box((-2.87, 0, -.025), (.54, 3.2, .05), "slab")
    box((0, 1.9925, .08), (6.15, .035, .16), "skirt")
    box((.41, 1.29, 2.19), (6.9, 1.22, .044), "skirt")
    for x in np.arange(-3, 3.1, .6):
        box((x, 2.004, 1.28), (.009, .012, 2.24), "skirt")
    box((-.30, 1.933, .629), (.375, .12, .501), "skirt")
    box((-.30, 1.861, .629), (.362, .023, .489), "cabinet")
    box((-.164, 1.842, .631), (.017, .014, .057), "frame")
    for j in range(6):
        box((-.332, 1.847, .475 + .021 * j), (.184, .005, .007), "skirt")
    for u in [-.353, -.296]:
        parts["steel"].append(trimesh.creation.cylinder(
            radius=.012, segment=[(u, 1.937, .88), (u, 1.937, 2.3)], sections=12))
    for u in [-.548, .057]:
        box((u, 1.984, 1.198), (.044, .047, 2.055), "cabinet")
    rng = np.random.default_rng(129)
    for x in [-2.35, -1.28, .61, 1.68]:
        for dx in [-.508, .508]:
            for y in [1.31, 1.797]:
                box((x + dx, y, 1), (.043, .047, 2), "upright")
                if y < 1.4:
                    box((x + dx, y - .028, 1), (.049, .009, 2), "upright")
                    for slot in np.arange(.045, 1.51, .049):
                        box((x + dx, y - .033, slot), (.012, .001, .023), "rubber")
                    box((x + dx, y - .042, .085), (.048, .016, .17), "rack")
        for z in [.16, .61, 1.03, 1.53]:
            box((x, 1.56, z), (.972, .52, .027), "board")
            box((x, 1.28, z - .018), (.965, .04, .055), "rack")
            box((x, 1.257, z + .005), (.965, .006, .007), "trim")
            for dx in (-.34, .22):
                box((x + dx, 1.258, z - .019), (.094, .004, .03), "paper")
                for k in range(10):
                    box((x + dx - .032 + k * .005, 1.255, z - .019),
                        (.001 + .001 * (k % 3), .002, .015), "frame")
            for i in range(3):
                if rng.random() < .23:
                    continue
                w, h = rng.uniform(.21, .30), rng.uniform(.14, .33)
                u = x + .316 * (i - 1) + rng.uniform(-.014, .014)
                y = rng.uniform(1.327, 1.425)
                finish = rng.choice(["box", "board", "stock"])
                top = z + .0135 + h
                box((u, y + .163, top - h / 2), (w, .326, h), finish)
                if finish == "stock":
                    box((u, y + .163, top + .009), (w + .012, .336, .018), "skirt")
                    box((u, y - .003, top - .041), (.093, .006, .022), "frame")
                    for sign in (-1, 1):
                        box((u + sign * (w / 2 - .018), y - .003, top - h / 2),
                            (.008, .006, h), "skirt")
                else:
                    box((u, y - .001, top - .025), (.042, .002, .05), "tape")
                    box((u, y + .162, top + .0006), (.042, .328, .0012), "tape")
                if rng.random() < .6:
                    u -= .029
                    box((u, y - .001, z + .061), (.083, .002, .054), "paper")
                    for k in range(3):
                        box((u - .013, y - .0025, z + .05 + k * .009),
                            (.041 - .007 * k, .001, .004), "skirt")


def surface(name):
    if name.endswith("_wall"):
        return "mould"
    if name.endswith("_rail"):
        return "rail"
    if name.endswith("_rim") or name == "front_band":
        return "rim"
    if name.startswith("rib_"):
        return "rib"
    if name == "tote_base":
        return "tote"
    if name.endswith("_hub"):
        return "hub"
    if name.endswith("_shoe") or name.startswith(("axle_block", "slide_")):
        return "steel"
    if name in ("shelf", "plate", "upright"):
        return "steel"
    if name.endswith("_pole") or name == "end_plate":
        return "oxide"
    if name == "trigger":
        return "trigger"
    if name == "barrier":
        return "barrier"
    if name == "shelf_lip":
        return "amber"
    if name in ("parcel", "waybill", "parcel_tape", "conductor", "floor"):
        return dict(waybill="routing", parcel_tape="seal", conductor="copper").get(name, name)
    if name.startswith("r_"):
        if "sensor" in name or "abd_skin" in name:
            return "rubber"
        if name in ("r_panda_link0_visual_0", "r_coupler", "r_mount_skin"):
            return "frame"
        return "shell"
    if name.startswith("label_") or name in ("nose", "stop", "grip") or name.endswith("_roller"):
        return "rubber"
    return "frame"


FINISHES = {
    "slab": ((.19, .206, .205), .43, 0),
    "barrier": ((.78, .27, .024), .29, .22),
    "seal": ((.62, .376, .135), .25, 0),
    "trigger": ((.81, .3, .019), .28, .13),
    "rim": ((.02, .21, .25), .25, 0),
    "rib": ((.02, .21, .25), .25, 0),
    "hub": ((.55, .58, .585), .28, .81),
    "mould": ((.012, .17, .191), .265, 0),
    "rail": ((.57, .62, .65), .24, .88),
    "cabinet": ((.31, .36, .366), .44, .16),
    "trim": ((.64, .293, .073), .33, .37),
    "routing": ((.78, .777, .718), .68, 0),
    "steel": ((.57, .62, .65), .24, .88),
    "copper": ((.79, .323, .138), .24, .86),
    "oxide": ((.41, .074, .025), .36, .35),
    "amber": ((.795, .269, .014), .23, .17),
    "rubber": ((.014, .021, .023), .59, 0),
    "frame": ((.038, .068, .083), .32, .35),
    "shell": ((.68, .69, .665), .29, 0),
    "tote": ((.012, .17, .191), .265, 0),
    "floor": ((.26, .266, .255), .44, 0),
    "wall": ((.415, .475, .495), .71, 0),
    "skirt": ((.126, .16, .183), .45, .2),
    "rack": ((.33, .084, .025), .42, .26),
    "upright": ((.03, .085, .166), .39, .28),
    "stock": ((.098, .135, .17), .4, 0),
    "parcel": ((.51, .276, .114), .72, 0),
    "tape": ((.67, .402, .172), .24, 0),
    "paper": ((.78, .777, .718), .68, 0),
    "box": ((.29, .156, .074), .75, 0),
    "board": ((.44, .274, .148), .75, 0),
}


def materials(stage, out):
    rng = np.random.default_rng(71)
    textures = {
        "routing": finishes.label(out),
        "floor": finishes.concrete(out, rng),
        "shell": finishes.enamel(out, rng),
        "mould": finishes.tooling(out, rng),
        "rail": finishes.steel(out, rng),
        "parcel": finishes.cardboard(out, rng),
        "rim": finishes.moulding(out, rng, "rim", (.093, .487, .532), 2048, 112, 10),
        "rib": finishes.moulding(out, rng, "rib", (.098, .46, .498), 64, 960, 10),
        "trigger": finishes.moulding(out, rng, "trigger", (.89, .566, .076), 936, 1024, 34),
        "hub": finishes.bearing(out, rng),
        "barrier": finishes.moulding(out, rng, "barrier", (.91, .572, .087), 2048, 206, 7),
        "seal": finishes.sealing_tape(out, rng),
    }
    return {name: film.omni_surface(stage, "/Looks/" + name,
                                    diffuse_reflection_color=color,
                                    specular_reflection_roughness=roughness, metalness=metal,
                                    **textures.get(name, {}))
            for name, (color, roughness, metal) in FINISHES.items()}, textures.keys()


def scenery(stage, looks):
    # The capture groups shelf and rail hardware by colour. Reuse just the
    # original foreground fasteners and ties when dressing a deeper aisle.
    old = Furnishings()
    logistics(old)
    s = Furnishings()
    for color, pieces in old.parts.items():
        name = "paper" if color[0] > .8 else "steel" if color[0] > .5 else "frame"
        if color in ((.87, .86, .78), (.044, .078, .102), (.54, .61, .64)):
            s.parts[name].extend(p for p in pieces if p.bounds[1, 1] < .6)
    aisle(s.parts)
    for name, parts in s.parts.items():
        piece = trimesh.util.concatenate(parts)
        film.write_mesh(stage, "/Bay/Stock/" + name, piece.vertices, piece.faces, material=looks[name])


def dress(source, path, manifest, camera, times, original_camera):
    stage = film.new_stage(path, frames=len(times), fps=manifest["fps"])
    looks, textured = materials(stage, path.parent)
    original = Usd.Stage.Open(str(source))
    for obj in manifest["objects"]:
        name = obj["name"]
        prim = stage.OverridePrim("/World/" + obj["prim_name"] + "/Geometry")
        if name.startswith("surroundings_"):
            number = int(name.split("_")[-1])
            if number < 12:
                UsdGeom.Imageable(prim).CreateVisibilityAttr("invisible")
                continue
            finish = {12: "copper", 13: "oxide", 14: "amber"}[number]
        else:
            finish = surface(name)
        if finish in textured:
            geom = UsdGeom.Mesh.Get(original, prim.GetPath())
            finishes.coordinates(prim, finishes.project(geom, name))
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(looks[finish])
    scenery(stage, looks)
    lights(stage)
    if not original_camera:
        photograph(stage, "/World/" + camera["prim_name"], times)
    stage.GetRootLayer().Save()
