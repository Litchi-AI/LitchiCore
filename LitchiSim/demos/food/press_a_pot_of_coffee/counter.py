"""Coffee bar optics and dressing, authored only in the OVRTX environment layer."""

from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, UsdGeom, UsdShade, Vt
from scipy.ndimage import map_coordinates

from litchisim.render.finish import normal_map, save_map
from litchisim.render.ovrtx.film import area_light, film_camera, new_stage, omni_surface, vec3, write_mesh
from litchisim.render.ovrtx.solids import box_uv, crease_normals, creased, lathe, merge, rounded_box, smoothstep, tube

_ROOT = "/World/envs/env_0/"
_WEAVE = 2 * np.pi * .03774 / 30      # metres per eight wires, a whole number of tiles round the rim


def _maps(folder, name, **channels):
    maps = {}
    for channel, pixels in channels.items():
        path = Path(f"{name}_{channel}.png")
        save_map(folder / path, pixels)
        maps[channel + "_image"] = path
    return maps


def _timber(folder, name, tint, width):
    """Quarter-sawn stock. Board joints stay straight as the grain wanders."""
    rng = np.random.default_rng(27)
    oak = name == "oak"
    height = width // 2 if oak else width
    y, x = np.indices((height, width), dtype=np.float32)
    y /= height
    x /= width

    def field(h, w):
        noise = rng.standard_normal((h, w), dtype=np.float32)
        return map_coordinates(noise, (h * y, w * x), mode="grid-wrap", order=1)

    marks = 0
    seam = 0
    boards = 0
    if oak:
        joint = y * 4 + .39
        seam = np.exp(-((joint - np.rint(joint)) / .006) ** 2)
        boards = np.array([.05, -.052, .014, -.089], np.float32)[np.floor(joint).astype(int) % 4]
        # A faint broken saucer mark, fixed to the counter, with a rubbed edge.
        radius = np.hypot(.8 * (x - .72), .4 * (y - .39))
        marks = np.exp(-((radius - .032) / .0018) ** 2) * np.clip(.47 + field(27, 44), 0, 1)
        y += boards * .84
    y += .013 * field(5, 3) + .0017 * field(27, 6)
    vessel = np.maximum(0, field(750, 164) - 1.02)
    grain = .043 * field(192, 8) + .052 * field(1110, 110) - .17 * vessel
    wave = .039 * np.sin(2 * np.pi * (y * 83 + field(4, 3)))
    tone = 1 + .078 * field(22, 3) + grain + wave + boards - .38 * seam - .215 * marks
    return _maps(folder, name, diffuse_reflection_color=tone[..., None] * np.array(tint, np.float32),
                 geometry_normal=normal_map(grain - .33 * seam, strength=.8, wrap=True),
                 specular_reflection_roughness=.407 - grain * .39 + marks * .15 + .1 * seam)


def _glaze(folder):
    rng = np.random.default_rng(14)
    y, x = np.indices((1024, 1024), dtype=np.float32) / 1024
    y += .0016 * np.sin(x * 4 * np.pi)
    pigment = (np.abs(y - .139) < .013) | (np.abs(y - .168) < .004)
    color = np.where(pigment[..., None], [.175, .325, .306], [.915, .88, .813])
    flecks = np.maximum(0, rng.standard_normal((512, 512)) - 2.36)
    color *= 1 - .53 * map_coordinates(flecks, (y * 512, x * 512), order=1, mode="grid-wrap")[..., None]
    return _maps(folder, "glaze", diffuse_reflection_color=color,
                 geometry_normal=normal_map(flecks, strength=.072, wrap=True))


def _satin(folder):
    rng = np.random.default_rng(56)
    y, x = np.indices((1024, 1024), dtype=np.float32) / 1024
    brush = map_coordinates(rng.standard_normal((1024, 21)), (y * 1024, x * 21), mode="grid-wrap")
    r = np.hypot((x - .57) * 1.42, y - .48)
    whorl = np.exp(-((r / .122) ** 2)) * (.63 + .37 * np.cos(944 * r))
    return _maps(folder, "satin", specular_reflection_roughness=.245 + brush * .045 + whorl * .114,
                 geometry_normal=normal_map(brush, strength=.026, wrap=True))


def _cloth(folder):
    """Plain-woven steel wire, eight wires to a seamless tile. The openings stay dark."""
    y, x = np.indices((512, 512), dtype=np.float32) / 64 + 1 / 128

    def wires(across, along):
        i = np.floor(across)
        lift = np.sqrt(np.maximum(0, 1 - ((across - i - .5) / .31) ** 2))
        return np.where(lift > 0, .62 * lift + .30 * np.cos(np.pi * (along - .5 + i)) + .32, 0)

    height = np.maximum(wires(x, y), wires(y, x + 1))
    tone = np.where(height > 0, .30 + .56 * height, .035)
    return _maps(folder, "cloth", diffuse_reflection_color=tone[..., None] * np.array([.97, .98, .96]),
                 geometry_normal=normal_map(height, pitch=.31, strength=.30, wrap=True))


def _linen(folder):
    rng = np.random.default_rng(8)
    y, x = np.indices((1024, 1024), dtype=np.float32) / 1024
    slub = map_coordinates(rng.standard_normal((256, 6)), (y * 256, x * 6), order=1, mode="grid-wrap")
    slub = slub + map_coordinates(rng.standard_normal((6, 256)), (y * 6, x * 256), order=1, mode="grid-wrap")
    weave = np.sin(2 * np.pi * 128 * x) * np.sin(2 * np.pi * 128 * y)
    band = (np.abs(y - .17) < .022) | (np.abs(y - .235) < .007) | (np.abs(y - .105) < .007)
    color = np.where(band[..., None], [.17, .25, .24], [.80, .765, .69]) * (1 + .035 * slub + .07 * weave)[..., None]
    return _maps(folder, "linen", diffuse_reflection_color=color,
                 geometry_normal=normal_map(.5 * weave + .22 * slub, strength=.35, wrap=True))


def _looks(stage, folder):
    def coat(name, color, rough, spec=.65, **extra):
        return omni_surface(stage, "/World/Finishes/" + name, diffuse_reflection_weight=1.,
                            diffuse_reflection_color=color, specular_reflection_roughness=rough,
                            specular_reflection_weight=spec, **extra)

    looks = {
        "steel": coat("Steel", (.64, .65, .63), .24, 1., metalness=1.),
        "satin": coat("Satin", (.71, .72, .71), .24, 1., metalness=.93, **_satin(folder)),
        "silver": coat("Filter", (.92, .94, .95), .29, 1., metalness=.36),
        "glaze": coat("Glaze", (1., 1., 1.), .154, .88, **_glaze(folder)),
        "chrome": coat("Chrome", (.78, .77, .74), .18, 1., metalness=.90),
        "brass": coat("Brass", (.59, .33, .105), .26, 1., metalness=.93),
        "ink": coat("Graphite", (.035, .046, .047), .41),
        "ivory": coat("Porcelain", (.69, .63, .535), .21, .87),
        "jade": coat("Jade", (.035, .089, .081), .23, .8),
        "wall": coat("Grout", (.23, .24, .20), .78),
        "tile": coat("Tile", (.249, .31, .299), .28),
        "celadon": coat("Celadon", (.28, .344, .323), .23),
        "sage": coat("Sage", (.227, .294, .267), .27),
        "polymer": coat("Polymer", (.65, .67, .66), .39),
        "grip": coat("Rubber", (.10, .145, .15), .55),
        "cloth": coat("WireCloth", (1., 1., 1.), .30, 1., metalness=.45, **_cloth(folder)),
        "linen": coat("Linen", (1., 1., 1.), .82, .25, **_linen(folder)),
        "kraft": coat("Kraft", (.40, .285, .185), .68, .35),
        "label": coat("Label", (.78, .745, .66), .55, .4),
        "bean": coat("Roast", (.050, .024, .012), .36, .7),
        # One brew for the carafe, stream and cup. Absorption follows the path length:
        # a centimetre is dark red-brown, the full width is nearly black and only thin edges glow.
        "coffee": omni_surface(stage, "/World/Finishes/Brew", diffuse_reflection_weight=0.,
                               specular_reflection_weight=1., specular_reflection_roughness=.03,
                               specular_reflection_ior=1.334, enable_specular_transmission=True,
                               specular_transmission_weight=1., specular_transmission_color=(.32, .105, .022),
                               specular_transmission_scattering_depth=.01,
                               specular_transmission_scattering_color=(.021, .0078, .0029)),
    }
    for key, tint, n in [("oak", (.63, .525, .41), 4096), ("walnut", (.385, .275, .195), 2048)]:
        looks[key] = omni_surface(stage, "/World/Finishes/" + key, diffuse_reflection_weight=1.,
                                  specular_reflection_weight=.62, **_timber(folder, key, tint, n))
    return looks


def _finish(stage, capture, looks):
    """Bind materials on the original geometry and keep all coordinates object-local."""
    materials = dict(table="oak", backsplash="wall", knob="walnut", walnut_handle="walnut", lid="walnut",
                     shaft="chrome", screen_rim="cloth", filter_hub="silver", filter_spring="steel",
                     rim_band="satin", base_band="satin", guide_eye="brass", cross_plate="chrome",
                     foot="ink", lower_band="steel", cup="glaze", saucer="jade", screen="cloth",
                     coffee="coffee", jet="coffee", cup_fill="coffee")
    for name, data in capture.meshes.items():
        kind = materials.get(name)
        if name.startswith(("lug_", "strap_")):
            kind = "steel"
        if name.startswith("pin_"):
            kind = "brass"
        if name.startswith(("l_", "r_")):
            kind = "polymer" if data["color"][0] > .65 else "grip" if "tip_sensor" in name else "ink"
        path = _ROOT + name
        mesh = UsdGeom.Mesh(stage.OverridePrim(path + "/Geometry"))
        if kind:
            UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(looks[kind])
        if name == "glass":
            shader = UsdShade.Shader(stage.OverridePrim(path + "/Looks/Material/Glass"))
            shader.CreateInput("glass_color", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(1.))
            shader.CreateInput("depth", Sdf.ValueTypeNames.Float).Set(0.)
            shader.CreateInput("frosting_roughness", Sdf.ValueTypeNames.Float).Set(.008)
        if not kind or kind == "coffee" or name == "filter_spring":
            continue
        v, f = data["vertices"], data["faces"]
        n = crease_normals(v, f)
        mesh.CreateNormalsAttr().Set(vec3(n.reshape(-1, 3)))
        mesh.SetNormalsInterpolation("faceVarying")
        if kind == "glaze":
            corners = v[f].reshape(-1, 3)
            # The imported cup's local long axis follows its slightly tilted principal axis.
            uv = .5 + np.column_stack((corners[:, 1], corners[:, 0] - .01774 * corners[:, 2])) / .064
        elif kind == "satin":
            corners = v[f].reshape(-1, 3)
            uv = .5 + corners[:, [1, 0]] / .074
        elif name == "screen_rim":
            # The cloth folds over the edge coil, so wrap it round the rim (local x is the axis).
            corners = v[f].reshape(-1, 3)
            turn = np.arctan2(corners[:, 2], corners[:, 1]).reshape(-1, 3)
            turn -= 2 * np.pi * np.rint((turn - turn[:, :1]) / (2 * np.pi))
            r = np.hypot(corners[:, 1], corners[:, 2])
            fold = corners[:, 0] + np.sign(corners[:, 0]) * (r.max() - r)
            uv = np.column_stack((turn.ravel() * 30 / (2 * np.pi), fold / _WEAVE))
        elif kind == "cloth":
            uv = v[f].reshape(-1, 3)[:, :2] / _WEAVE
        elif kind in ("oak", "walnut"):
            corners = v[f].reshape(-1, 3)
            uv = box_uv(corners, n.reshape(-1, 3))
            if name == "walnut_handle":
                uv = uv[:, ::-1]
            uv = .5 + uv / ((.8, .4) if kind == "oak" else .195)
        else:
            continue
        st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, "faceVarying")
        st.Set(Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(uv, np.float32)))


def _bar(stage, looks):
    def add(label, mat, *parts):
        write_mesh(stage, "/World/Bar/" + label, *merge(parts), material=looks[mat], tile=.46)

    def turned(x, y, z, profile):
        return lathe(np.array(profile) * .001, 64).moved((x, y, z))

    tiles = np.random.default_rng(31).choice(["tile", "celadon", "sage"], (41, 7), p=[.62, .25, .13])
    for glaze in ("tile", "celadon", "sage"):
        add("Wall_" + glaze, glaze, *(rounded_box((.067, .008, .136),
            ((i - 20) * .07, -.739, .0695 + j * .139), .0018) for i, j in np.argwhere(tiles == glaze)))
    for i, x in enumerate((-.538, .35)):
        add(f"Bracket{i}", "brass",
            rounded_box((.019, .005, .103), (x, -.7325, .3145), .001),
            rounded_box((.019, .131, .005), (x, -.6645, .3635), .001),
            tube([(x, -.73, .277), (x, -.619, .361)], .003))
    add("Shelf", "oak", rounded_box((1.58, .17, .026), (0., -.65, .379), .004))
    add("Rail", "brass", rounded_box((1.6, .008, .012), (0., -.731, .006)))
    for i, (x, y, h, mat) in enumerate([(-.438, -.555, 153, "jade"), (-.585, -.595, 191, "ivory")]):
        add(f"Jar{i}", mat, turned(x, y, 0,
            [(0, 0), (46, 0), (46, 3), (51, 4), (53, 8), (53, 14), (52, 15), (53, 17),
             (53, h - 26), (52, h - 24), (53, h - 22), (53, h - 11), (49, h - 6), (49, h), (0, h)]))
        add(f"Cap{i}", "oak", turned(x, y, h * .001, [(0, 0), (54, 0), (54, 10), (52, 12), (0, 12)]))
        add(f"Pull{i}", "brass", turned(x, y, h * .001 + .012, [(0, 0), (6, 0), (6, 7), (10, 8), (10, 12), (0, 12)]))
    for i, x in enumerate((-.235, -.075, .34)):
        add(f"Bowl{i}", "ivory", *(turned(x, -.638, .392 + j * .019,
            [(0, 0), (26, 0), (26, 3), (46, 25), (50, 45), (48, 46), (44, 29), (20, 7), (0, 7)])
            for j in range(2 + i % 3)))

    # A hand mill on the back ledge, with its drawer, bell and offset crank.
    x, y = .475, -.598
    add("Mill", "walnut", rounded_box((.138, .13, .116), (x, y, .068), .006),
        *(rounded_box((.154, .147, .010), (x, y, z), .002) for z in (.005, .131)),
        rounded_box((.111, .007, .072), (x, y + .0685, .057), .003))
    add("MillCup", "ink", turned(x, y, .136,
        [(0, 0), (60, 0), (60, 5), (55, 8), (47, 24), (25, 36), (25, 47),
         (62, 99), (63, 103), (60, 103), (23, 48), (0, 45)]))
    add("Hardware", "brass", turned(x, y, .136, [(0, 46), (6, 46), (6, 115), (0, 115)]),
        turned(x, y, .239, [(60, 0), (64, 0), (64, 3), (60, 3), (60, 0)]),
        rounded_box((.119, .013, .006), (x - .046, y, .254)),
        tube([(x, y + .072, .057), (x, y + .087, .057)], .009))
    add("Crank", "ink", turned(x - .094, y, .257,
        [(0, 0), (9, 0), (12, 12), (11, 23), (8, 26), (0, 26)]))

    # Working clutter behind the cup: a folded cloth with the scoop, spilled beans and an open bag.
    def turn(degrees):
        c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])

    cloth = [rounded_box((.205, .135, .0045), (0, 0, .00245), .0021),
             rounded_box((.199, .129, .0045), (.002, -.001, .0070), .0021)]
    write_mesh(stage, "/World/Bar/Towel", *merge(p.moved((-.335, -.225, 0), turn(-14)) for p in cloth),
               material=looks["linen"], tile=.135)
    scoop = [lathe(np.array([(0, 0), (13, 0), (19, 5), (21, 13), (21, 24), (19.6, 24), (19.6, 13), (18, 6), (12, 1.4),
                             (0, 1.4)]) * .001, 48),
             tube([(.020, 0, .021), (.045, 0, .023), (.118, 0, .017)], [.0027, .0024, .0034])]
    add("Scoop", "brass", *(p.moved((-.352, -.215, .0093), turn(24)) for p in scoop))
    rng = np.random.default_rng(12)
    ball = lathe(np.column_stack((np.sin(np.linspace(0, np.pi, 11)), -np.cos(np.linspace(0, np.pi, 11)))), 18)
    beans = []
    for i in range(34):
        heap = i < 17
        a, r = rng.uniform(0, 2 * np.pi), (.0125 if heap else .055) * np.sqrt(rng.random())
        x, y = np.array([-.352, -.215] if heap else [-.262, -.262]) + r * np.array([np.cos(a), 1.0 * np.sin(a)])
        z = .0245 + .004 * rng.random() if heap else .0117 if np.hypot(x + .335, y + .225) < .06 else None
        if z is None:
            u, w = turn(14)[:2, :2] @ (x + .335, y + .225)
            z = .0117 if abs(u) < .095 and abs(w) < .06 else .0027 if abs(u) > .108 or abs(w) > .073 else None
        if z is None:
            continue
        v = ball.v * (.0056, .0040, .0026)
        v[:, 2] -= .0011 * np.exp(-(v[:, 1] / .0006) ** 2) * (v[:, 2] > 0)
        beans.append(creased(v, ball.f, 50).moved((x, y, z), turn(rng.uniform(0, 180))))
    add("Beans", "bean", *beans)
    bag = rounded_box((.108, .066, .150), radius=.007, steps=4)
    pinch = np.clip((bag.v[:, 2] - .012) / .063, 0, 1)
    bag.v[:, 1] *= 1 - .80 * pinch
    bag.v[:, 0] *= 1 - .05 * pinch
    pouch = creased(bag.v + (0, 0, .075), bag.f, 55)
    add("Bag", "kraft", pouch.moved((-.262, -.585, 0), turn(8)),
        rounded_box((.106, .017, .020), (0, .001, .146), .004).moved((-.262, -.585, 0), turn(8)))
    add("Label", "label", rounded_box((.062, .0012, .046), (0, .0336, .043), .0005).moved((-.262, -.585, 0), turn(8)))
    add("TinTie", "brass", rounded_box((.116, .0015, .005), (0, .0100, .146), .0006).moved((-.262, -.585, 0), turn(8)))


def _camera(stage, times):
    def shot(t):
        if t < 1.88:                    # the whole hand comes down on the knob
            move = smoothstep((t - .5) / 1.5)
            return ((.150, .87 - .05 * move, .262 - .012 * move), (-.022, 0, .183 - .010 * move), (0, .021, .16),
                    43 + 2 * move, 5.2)
        if t < 6.32:                    # the wire filter goes down behind the glass, then room for the right hand
            move, back = smoothstep((t - 1.88) / 1.1), smoothstep((t - 3.4) / 1.3)
            near = np.array([.205 - .010 * move, .505 - .045 * move, .268 - .046 * move, -.004, 0, .124 - .039 * move,
                             0, .036, .075 - .015 * move, 41 + 12 * move, 8])
            near += back * ((.223, .533, .23, .025, 0, .114, .063, .012, .105, 37, 6.5) - near)
            return near[:3], near[3:6], near[6:9], near[9], near[10]
        if t < 9.76:
            return ((-.123, .578, .218), (-.026, 0, .109), (-.035, .008, .115), 37, 8)
        return ((.125, .555, .37), (-.030, 0, .091), (-.03, .03, .07), 43, 6.3)

    film_camera(stage, _ROOT + "camera_source", *zip(*(shot(t) for t in times)))


def environment(capture, times, fps):
    from pxr import UsdLux

    folder = capture.out_dir.parent / "counter"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "bar.usdc"
    stage = new_stage(path, frames=len(times), fps=fps)
    looks = _looks(stage, folder)
    _finish(stage, capture, looks)
    _bar(stage, looks)
    _camera(stage, np.rint(np.asarray(times, float) * fps) / fps)
    aim = (0, 0, .1)
    area_light(stage, "/World/Window", (.351, .69), (-.695, -.08, .617), aim, 13000, (1., .95, .85))
    area_light(stage, "/World/Skylight", (.137, .67), (.553, -.198, .32), aim, 9000, (.83, .906, 1.))
    area_light(stage, "/World/Softbox", (.87, .63), (.34, .68, .47), aim, 1610, (1., .96, .888))
    area_light(stage, "/World/WindowEdge", (.076, .52), (-.421, .267, .195), aim, 7150, (.82, .916, 1.))
    UsdLux.DomeLight.Define(stage, "/World/Ambient").CreateIntensityAttr(135.)
    stage.Save()
    return path
