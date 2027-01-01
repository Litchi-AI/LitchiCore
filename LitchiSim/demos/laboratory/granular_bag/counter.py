"""Photograph an exported bag episode without editing its motion or source camera."""
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade, Vt

from litchisim.render.ovrtx import film
from litchisim.render.ovrtx.solids import box_uv, lathe, merge, rounded_box, smoothstep
from litchisim.render.ovrtx.usd import set_mdl_surface

from . import surfaces


def _camera(stage, frames, fps):
    # Keep the original sample at each cut. No shutter crosses a cut.
    t = np.arange(frames) / fps
    eyes, targets, focus = np.zeros((3, frames, 3))
    lens, stops = np.zeros((2, frames))
    for start, height, elevation, heading, distance, focal, aperture in (
        (0., .163, 36, 18, .83, 65, 6.8),
        (2.7, .205, 53, -19, .58, 70, 13),
        (5.5, .183, 35, 11, .89, 64, 7),
        (8.2, .245, 49, 8.5, .72, 66, 10),
        (11.3, .242, 40, -22, .86, 71, 7),
    ):
        selected = t >= start
        a, b = np.radians([elevation, heading])
        direction = np.array([np.cos(a) * np.sin(b), -np.cos(a) * np.cos(b), np.sin(a)])
        targets[selected] = [0, 0, height]
        eyes[selected] = targets[selected] + distance * direction
        focus[selected] = [0, -.009, height + .01]
        lens[selected], stops[selected] = focal, aperture
    rise = .041 * smoothstep((t - 5.6) / 1.9) * (t < 8.2)
    for points in (eyes, targets, focus):
        points[:, 2] += rise
    # Ease towards the settled surface without tracking individual shakes.
    end = t >= 11.3
    arc = smoothstep((t[end] - 11.3) / 4.7)
    a, b = np.radians([40 + 7 * arc, -22 + 8 * arc])
    direction = np.column_stack((np.cos(a) * np.sin(b), -np.cos(a) * np.cos(b), np.sin(a)))
    eyes[end] = targets[end] + (.86 - .035 * arc[:, None]) * direction
    focus[(t >= 2.7) & (t < 5.5), 2] = .195
    film.film_camera(stage, '/World/ReleaseCamera', eyes, targets, focus, lens, stops)


def _lights(stage):
    # Afternoon side window, task lamp over the bag mouth and a cooler return.
    aim = (0, 0, .19)
    sun = UsdLux.DistantLight.Define(stage, '/Daylight')
    sun.CreateIntensityAttr(720.)
    sun.CreateAngleAttr(8.)
    sun.CreateColorAttr(Gf.Vec3f(1., .94, .83))
    sun.AddTransformOp().Set(film.matrix(film.look_at((-.64, -.33, .88), aim)))
    film.area_light(stage, '/Window', (.55, .65), (-.54, -.28, .59), aim, 5200, (.88, .95, 1.))
    film.area_light(stage, '/Task', (.32, .25), (.03, -.29, .78), aim, 7850, (1., .93, .84))
    film.area_light(stage, '/Right', (.32, .47), (.58, -.16, .44), aim, 1950, (.80, .9, 1.))
    film.area_light(stage, '/Strip', (.51, .12), (.16, .30, .55), aim, 5600, (1., .91, .80))
    UsdLux.DomeLight.Define(stage, '/Room').CreateIntensityAttr(175.)


def _stock(stage, wood, steel):
    """Open back shelf, paper stock bags, enamel tea tin and an empty preserving jar."""
    grout = surfaces.material(stage, 'Grout', (.16, .17, .15), .87)
    tile = surfaces.material(stage, 'Glaze', (.38, .44, .39), .21)
    pine = surfaces.material(stage, 'Pine', (.028, .085, .063), .31)
    brick = surfaces.material(stage, 'Cayenne', (.32, .066, .036), .4)
    ivory = surfaces.material(stage, 'Stoneware', (.65, .58, .43), .31)
    kraft = surfaces.material(stage, 'Kraft', (.42, .235, .106), .8, maps=surfaces.paper)
    glass = UsdShade.Material.Define(stage, '/World/CounterLooks/Glass')
    set_mdl_surface(glass, '/World/CounterLooks/Glass/Shader', 'OmniGlass.mdl', 'OmniGlass',
                    dict(glass_color=(.90, .98, .95), glass_ior=1.50, frost_roughness=.045))

    def place(name, part, finish):
        film.write_mesh(stage, '/World/Stock/' + name, *part, material=finish, tile=(.80, .60))

    place('Wall', rounded_box((2., .026, 1.3), (0, .610, .65)), grout)
    place('Tiles', merge(rounded_box((.148, .007, .073), (j*.15 + .075*(i%2), .5935, .038+i*.075))
                         for i in range(8) for j in range(-5, 6)), tile)
    for i, z in enumerate((.022, .254, .486)):
        place(f'Shelf{i}', rounded_box((1.46, .204, .024), (0, .481, z)), wood)
    for i, x in enumerate((-.74, .74)):
        place(f'Side{i}', rounded_box((.020, .204, .60), (x, .481, .30)), wood)

    def tin(i, xy, z, r, h, paint):
        body = lathe([(0, 0), (r-.003, 0), (r-.001, .001), (r, .003), (r, .006), (r-.001, .007),
                      (r-.001, h-.009), (r, h-.008), (r, h-.006), (r-.002, h-.004), (r-.002, h), (0, h)])
        lid = lathe([(0, 0), (r, 0), (r+.001, .001), (r+.001, .0025), (r, .0035), (r, .009),
                     (r-.002, .011), (r-.006, .011), (r-.008, .0095), (r-.013, .0095),
                     (r-.014, .0105), (0, .0105)])
        place(f'Tin{i}', body.moved((*xy, z)), paint)
        place(f'Lid{i}', lid.moved((*xy, z+h)), steel)

    for i, (x, y, r, h, paint) in enumerate([
        (-.53, .47, .052, .157, ivory), (-.39, .48, .058, .173, pine), (-.24, .484, .058, .168, brick),
        (.233, .49, .048, .136, ivory), (.348, .47, .056, .17, pine), (.52, .474, .063, .16, brick)
    ]):
        tin(i, (x, y), .034, r, h, paint)
    for i, (x, h, angle) in enumerate([(-.104, .143, -.22), (.062, .166, .085)]):
        sack = rounded_box((.109, .078, h), radius=.014, steps=5)
        shoulder = smoothstep((sack.v[:, 2] / h + .12) / .53)
        sack.v[:, 1] *= 1 - .78 * shoulder
        sack.v[:, 0] += .008 * shoulder
        sack.uv[:] = sack.v[:, [0, 2]] * [6., 3.]
        packet = merge([sack, rounded_box((.118, .019, .016), (.008, 0, h/2+.008), radius=.003)])
        rot = Rotation.from_rotvec([0, 0, angle]).as_matrix()
        place(f'Packet{i}', packet.moved((x, .466, .034+h/2), rot), kraft)

    tin(6, (-.275, .046), 0., .056, .135, pine)
    jar = lathe([(0, 0), (.042, 0), (.047, .002), (.05, .007), (.05, .101),
                 (.048, .107), (.043, .11), (.04, .113), (.04, .117), (.042, .119),
                 (.042, .122), (.038, .122), (.037, .113), (.046, .104), (.047, .101),
                 (.047, .009), (.044, .006), (0, .006)])
    place('Jar', jar.moved((.269, .043, 0)), glass)
    cap = lathe([(0, 0), (.043, 0), (.044, .001), (.044, .012), (.043, .013),
                 (.037, .013), (.035, .012), (0, .012)])
    place('Cap', cap.moved((.269, .043, .122)), steel)


def _uv(mesh, uv):
    st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar('st', Sdf.ValueTypeNames.TexCoord2fArray, 'vertex')
    st.Set(Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(uv, np.float32)))


def _finish(stage, objects):
    wood = surfaces.material(stage, 'Beech', (.38, .20, .09), .5, maps=surfaces.boards)
    steel = surfaces.material(stage, 'Steel', (.48, .48, .46), .23, .94, surfaces.brushed)
    cloth = surfaces.material(stage, 'Canvas', (.62, .49, .32), .78, maps=surfaces.canvas)
    finishes = {
        'LS_granular_bag_ClothBag_0': cloth,
        'LS_granular_bag_ClothBag_1': cloth,
        'WC_Backdrop': wood,
        'WC_SatinAluminium': surfaces.material(stage, 'Aluminium', (.68, .68, .66), .33, .85),
        'WC_MachinedSteel': steel,
        'WC_DriveHousing': surfaces.material(stage, 'Housing', (.028, .125, .15), .33, .21, surfaces.powder),
        'WC_SoftGripPads': surfaces.material(stage, 'Pads', (.023, .025, .023), .74),
        'WC_SafetyAmber': surfaces.material(stage, 'Mark', (.84, .27, .034), .35),
    }
    for item in objects:
        name = item['metadata']['material']
        if name not in finishes:
            continue
        mesh = UsdGeom.Mesh.Get(stage, '/World/envs/env_0/' + item['prim_name'] + '/Geometry')
        vertices = np.asarray(mesh.GetPointsAttr().Get())
        if finishes[name] == cloth:
            _uv(mesh, surfaces.cloth_uv(vertices))
        elif name == 'WC_Backdrop':
            _uv(mesh, vertices[:, :2] / [.80, .60] + [.48, .42])
        elif name in ('WC_DriveHousing', 'WC_MachinedSteel'):
            # Source parts have a separate point per triangle corner. Keep UVs local to the tool.
            a, b, c = vertices.reshape(-1, 3, 3).transpose(1, 0, 2)
            normals = np.repeat(np.cross(b - a, c - a), 3, axis=0)
            _uv(mesh, box_uv(vertices, normals) / .1)
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(finishes[name])
    skins = surfaces.material(stage, 'Beans', (.72, .49, .14), .47, maps=surfaces.beans)
    beans = UsdGeom.PointInstancer.Get(stage, '/World/Soybeans')
    for i, path in enumerate(beans.GetPrototypesRel().GetTargets()):
        prototype = stage.GetPrimAtPath(path)
        st = UsdGeom.PrimvarsAPI(prototype).GetPrimvar('st')
        uv = (np.asarray(st.Get()) + [i % 4, (i // 4) % 2]) / [4, 2]
        st.Set(Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(uv, np.float32)))
        UsdShade.MaterialBindingAPI.Apply(prototype).Bind(skins)
    _stock(stage, wood, steel)


def presentation(episode):
    """Compose an appearance layer above the native capture; keep the latter reusable."""
    episode = Path(episode).resolve()
    source = Usd.Stage.Open(str(episode))
    fps = source.GetTimeCodesPerSecond()
    frames = int(source.GetEndTimeCode()) + 1
    directory = episode.parent
    shot, lights = directory / 'packing.usdc', directory / 'lights.usda'
    stage = film.new_stage(shot, frames=frames, fps=fps)
    stage.GetRootLayer().subLayerPaths = ['./' + episode.name]
    _camera(stage, frames, fps)
    _finish(stage, json.loads((directory / 'manifest.json').read_text())['objects'])
    stage.GetRootLayer().Save()
    rig = film.new_stage(lights, fps=fps)
    _lights(rig)
    rig.GetRootLayer().Save()
    return shot, dict(environment=lights, studio_lights=False, denoise=True, texture_streaming=False)
