"""Presentation layer for the recorded manual drive. All dimensions in metres."""

from pathlib import Path
import json

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade
import trimesh

from .surfaces import TILES, project, texture
from litchisim.render.ovrtx.film import area_light, film_camera, new_stage, write_mesh


def finish(stage, name, rgb, roughness, metal=0.0):
    path = "/World/Finishes/" + name
    mat = UsdShade.Material.Define(stage, path)
    surface = UsdShade.Shader.Define(stage, path + "/Surface")
    surface.CreateIdAttr("UsdPreviewSurface")
    surface.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
    surface.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
    surface.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metal)
    mat.CreateSurfaceOutput().ConnectToSource(surface.ConnectableAPI(), "surface")
    return mat


def finishes(stage):
    return {
        "zinc": finish(stage, "Zinc", (.58, .55, .48), .28, .94),
        "rim": finish(stage, "Turned", (.55, .54, .53), .25, .95),
        "chrome": finish(stage, "Chrome", (.56, .62, .68), .20, .96),
        "bit": finish(stage, "Oxide", (.16, .176, .19), .31, .94),
        "plate": finish(stage, "Anodized", (.045, .137, .165), .37, .48),
        "brass": finish(stage, "Brass", (.64, .35, .102), .32, .89),
        "cast": finish(stage, "Casting", (.044, .054, .065), .48, .31),
        "grip": finish(stage, "Grip", (.014, .034, .036), .48),
        "pad": finish(stage, "Elastomer", (.022, .025, .026), .6),
        "shell": finish(stage, "Shell", (.68, .669, .622), .31),
        "amber": finish(stage, "Amber", (.91, .173, .009), .36),
        "wood": finish(stage, "Beech", (.35, .176, .065), .47),
        "grey": finish(stage, "Grey", (.42, .44, .427), .60),
        "case": finish(stage, "Case", (.285, .101, .026), .49),
        "lead": finish(stage, "Lead", (.47, .042, .009), .46),
        "card": finish(stage, "Card", (.65, .61, .49), .7),
        "drawer": finish(stage, "Drawer", (.117, .172, .175), .4, .22),
        "pull": finish(stage, "Pull", (.54, .57, .59), .31, .8),
        "shelf": finish(stage, "Shelf", (.40, .219, .084), .47),
    }


def material_for(name):
    if name.startswith("clamp_plate"):
        return "plate"
    if name.startswith(("bench_", "nut_jaw")) or name == "bottom_stop":
        return "cast"
    if name.startswith("nut_seat") or name == "screwdriver_shaft":
        return "chrome"
    if name in ("screwdriver_bit", "screwdriver_taper"):
        return "bit"
    if name in ("driver_index", "witness_mark", "driver_collar", "inlay_0", "inlay_4") or name.startswith("band"):
        return "amber"
    if name.startswith("inlay_") or name == "driver_neck":
        return "cast"
    if "elastomer" in name or name == "geom_34":
        return "pad"
    if name.startswith(("left_", "wrist_", "geom_")):
        return "shell"
    return {"screw": "zinc", "ground": "wood", "fixed_nut": "brass",
            "screwdriver_handle": "grip"}.get(name)


def workbench(stage, mats):
    parts = {}

    def box(key, center, size):
        part = trimesh.creation.box(extents=size)
        part.apply_translation(center)
        parts.setdefault(key, []).append(part)

    def rod(key, a, b, radius, sides=16):
        part = trimesh.creation.cylinder(radius, segment=np.array([a, b]), sections=sides)
        parts.setdefault(key, []).append(part)

    box("grey", (0, .612, .526), (1.62, .038, 1.1))
    box("shelf", (0, .503, .36), (1.60, .173, .028))
    # Parts drawers flank a pale backboard, with small manila label pockets.
    for i in (-5, -4, -3, 2, 3, 4, 5):
        x = .145 * i
        box("cast", (x, .51, .467), (.144, .13, .186))
        for j in range(4):
            z = .397 + .046 * j
            y = .439 - (.014 if (i, j) in ((-3, 1), (2, 2)) else 0)
            box("drawer", (x, y, z), (.136, .012, .041))
            box("pull", (x, y-.01, z+.013), (.107, .009, .004))
            if (i+j) % 4:
                box("card", (x-.014, y-.0063, z-.006), (.052, .001, .013))
                box("cast", (x-.031, y-.007, z-.006), (.009, .001, .006))
    for x in (-.688, -.368, -.048, .272, .592):
        box("cast", (x, .551, .171), (.317, .046, .337))
        for j, z in enumerate((.062, .171, .28)):
            col = "grey" if j == 1 or x < -.1 else "drawer"
            box(col, (x, .523, z), (.31, .016, .102))
            box("pull", (x, .505, z+.032), (.24, .028, .009))

    # Perforated backboard, outlet and hanging insulated lead.
    for x in np.arange(-.34, .21, .025):
        for z in np.arange(.41, .86, .025):
            rod("cast", (x, .593, z), (x, .592, z), .003, 10)
    box("grey", (-.245, .572, .49), (.172, .04, .076))
    for x in (-.293, -.201):
        rod("shell", (x, .549, .49), (x, .553, .49), .030)
        for dx in (-.009, .009):
            rod("pad", (x+dx, .548, .49), (x+dx, .55, .49), .0034)
    for x, color in ((-.097, "lead"), (.027, "pad")):
        rod("pull", (x, .59, .72), (x, .53, .72), .007)
        for turn in range(3):
            t = np.linspace(0, 2*np.pi, 35)
            points = np.stack([x+.05*np.sin(t), .57-.009*turn+.002*np.sin(t),
                               .618+.112*np.cos(t)+.002*turn], axis=1)
            for a, b in zip(points, points[1:]):
                rod(color, a, b, .0046, 10)

    # Chrome sockets and a two-row driver bit index on the shelf.
    box("cast", (-.215, .469, .386), (.217, .061, .024))
    for i in range(9):
        x, h = -.307 + .023*i, .421+.0027*i
        rod("pull", (x,.469,.396), (x,.469,h), .006+.00055*i, 20)
        rod("cast", (x,.469,h), (x,.469,h+.0002), .004+.00035*i, 6)
    box("case", (.121, .469, .394), (.166, .074, .04))
    box("cast", (.121, .469, .416), (.163, .072, .006))
    for x in np.arange(.053, .198, .016):
        for y in (.45, .483):
            z = .459 if y > .46 else .443
            rod("pull", (x,y,.418), (x,y,z), .005, 6)
            rod("cast", (x,y,z), (x,y,z+.011), .0033, 6)
    box("shelf", (.005, .513, .862), (1.6, .157, .025))
    box("grey", (0, .478, .839), (.70, .052, .022))

    for key, pieces in parts.items():
        mesh = trimesh.util.concatenate(pieces)
        write_mesh(stage, "/World/ToolWall/" + key, mesh.vertices, mesh.faces,
                   material=mats[key])


def lights(stage):
    target = (.15, 0, .39)
    area_light(stage, "/BenchLights/Window", (.92, 1.22),
               (-.58, -.77, 1.04), target, 2950, (1., .91, .795))
    area_light(stage, "/BenchLights/Strip", (.78, .092),
               (0., .458, .824), target, 6300, (.78, .91, 1.))
    area_light(stage, "/BenchLights/Bounce", (.36, 1.12),
               (.85, -.15, .56), target, 1750, (1., .94, .85))
    area_light(stage, "/BenchLights/Inspection", (.54, .65),
               (.46, -.66, .31), target, 1670, (.88, .95, 1.))
    area_light(stage, "/BenchLights/WallWash", (1.2, .10),
               (.0, .421, .344), (0., .52, .17), 1650., (1., .775, .51))
    area_light(stage, "/BenchLights/Edge", (.195, .84),
               (-.75, -.28, .53), target, 2550, (1., .93, .84))
    sky = UsdLux.DomeLight.Define(stage, "/BenchLights/Ambient")
    sky.CreateIntensityAttr(254.)
    sky.CreateColorAttr(Gf.Vec3f(.87, .94, 1.))


def compose_camera(stage, source, fps, frames):
    # Position, target, focus point, focal length and f-number.
    macro = ((.265, -.20, .469), (.15, 0, .377), (.15, 0, .381), 94., 21.)
    grip = ((.266, -.402, .575), (.124, .0, .536), (.148, 0, .53), 52., 6.)
    wide = ((.464, -.73, .708), (.083, 0, .487), (.15, 0, .474), 43., 3.8)
    seat = ((.076, -.225, .51), (.15, 0, .368), (.15, 0, .369), 122., 22.)
    flank = ((.286, -.183, .497), (.15, 0, .374), (.15, 0, .374), 109., 22.)
    shots = [(0, macro), (5, grip), (11, wide), (17, macro), (26, grip), (32, flank),
             (41, wide), (47, grip), (53, flank), (59, grip), (62, seat)]
    views = [max((i for i, (s, _) in enumerate(shots) if f >= round(fps*s)))
             for f in range(frames)]
    camera = next(p for p in source.Traverse() if p.GetName() == "camera_overview")
    film_camera(stage, str(camera.GetPath()), *zip(*(shots[i][1] for i in views)))


def build_look(source, output, film=True):
    source = Path(source)
    main = Usd.Stage.Open(str(source))
    frames = int(main.GetEndTimeCode()) + 1
    fps = main.GetTimeCodesPerSecond()
    path = output / "workbench.usdc"
    stage = new_stage(str(path), frames=frames, fps=fps)
    mats = finishes(stage)
    for key in TILES:
        texture(stage, key, mats[key], output)
    for obj in json.loads((source.parent / "manifest.json").read_text())["objects"]:
        key = material_for(obj["name"])
        if key is None:
            continue
        geo = "/World/envs/env_0/" + obj["prim_name"] + "/Geometry"
        prim = stage.OverridePrim(geo)
        if key in TILES:
            project(UsdGeom.Mesh.Get(main, geo), prim, key, mats)
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(mats[key])
    workbench(stage, mats)
    lights(stage)
    if film:
        compose_camera(stage, main, fps, frames)
    stage.GetRootLayer().Save()
    return path
