"""Render-only coffee counter, materials and lenses for the recorded closure."""
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade

from litchisim.render.ovrtx import film, solids
from . import barware, surfaces

HOME = Path('data/runtime/sets/home_rooms').resolve()
ROOT = '/World/envs/env_0/'


def cameras(stage, frames, fps):
    # Framings in metres at the plane of the bottle. Look between the pads
    # for the first loaded turn and from the other side for the final lift.
    eyes, targets, focus, focal, stops = [], [], [], [], []
    for frame in range(frames):
        t = frame / fps
        x = .48
        if t < 2.68:
            u = solids.smoothstep(t / 1.86)
            az, el, width, z, mm, stop = -129, 3, .127-.056*u, .240-.010*u, 95, 35
        elif t < 5.28:
            az, el, width, z, mm, stop = -57, 12, .654, .182, 68, 5.6
            x = .438
        elif t < 8.20:
            az, el, width, z, mm, stop = -102, 1, .156, .229, 85, 14
        elif t < 10.88:
            az, el, width, z, mm, stop = -88, 14, 1.52, .387, 53, 4.0
            x = .232
        elif t < 13.96:
            az, el, width, z, mm, stop = -97, 16, .286, .210, 90, 10
        elif t < 16.84:
            az, el, width, z, mm, stop = -117, 5, .169-.044*solids.smoothstep((t-14)/2.4), .231, 90, 17
        else:
            lift = solids.smoothstep((t-18.08)/1.57)
            az, el, width, z, mm, stop = -55, 11, .19+.048*lift, .236+.026*lift, 85, 15
        a, e = np.deg2rad([az, el])
        direction = np.array([np.cos(a)*np.cos(e), np.sin(a)*np.cos(e), np.sin(e)])
        target = np.array([x, 0, z])
        eyes.append(target + direction * width * mm / 36)
        targets.append(target)
        # Direction points to the lens. Resolve the near bridge anchors at
        # macro distance, then keep the focus between the neck and the lift.
        focus_z = .232 if t < 16.84 else z
        focus.append([.48, 0, focus_z] + direction * (.0143 if t < 2.68 else .010))
        focal.append(mm)
        stops.append(stop)
    film.film_camera(stage, ROOT+'camera_closeup', eyes, targets, focus, focal, stops)


def lights(stage):
    dome = UsdLux.DomeLight.Define(stage, '/World/Daylight')
    dome.CreateTextureFileAttr(Sdf.AssetPath(str(HOME/'hdri/residential_garden_2k.hdr')))
    dome.CreateIntensityAttr(268)
    dome.AddRotateXYZOp().Set(Gf.Vec3f(90, 0, 53))
    film.area_light(stage, '/World/Window', (.48, 1.04), (-.29, -.15, .69), (.46, 0, .2),
                    4150, (1., .971, .926))
    film.area_light(stage, '/World/Return', (.38, .98), (1.14, .28, .71), (.47, 0, .22),
                    2940, (.84, .927, 1.))
    film.area_light(stage, '/World/Bar', (1.62, .10), (.25, .55, .555), (.24, .63, .05),
                    2200, (1., .72, .47))


    sun = UsdLux.DistantLight.Define(stage, '/World/Sun')
    sun.CreateAngleAttr(5.4)
    sun.CreateColorAttr(Gf.Vec3f(1., .852, .672))
    sun.CreateIntensityAttr(1230)
    sun.AddTransformOp().Set(film.matrix(film.look_at((-1.05, -.73, .89), (0, 0, 0))))
    film.area_light(stage, '/World/Bounce', (.24, .78), (.66, -.54, .32), (.48, 0, .22),
                    1820, (.92, .97, 1.))


def finishes(stage, output):
    grain, satin, matte = surfaces.grain(output)
    gloss = dict(specular_reflection_roughness_image=satin, geometry_normal_image=grain)
    soft = dict(specular_reflection_roughness_image=matte, geometry_normal_image=grain)
    mats = {}

    def paint(name, color, rough=.36, metal=0., **params):
        mats[name] = film.omni_surface(stage, '/World/Finishes/'+name, diffuse_reflection_color=color,
                                      diffuse_reflection_weight=1., specular_reflection_roughness=rough,
                                      metalness=metal, **params)

    for name, folder in [('oak', 'oak_veneer_01'), ('walnut', 'walnut_veneer')]:
        base = HOME/'textures'/folder
        paint(name, (1., 1., 1.), diffuse_reflection_color_image=base/(folder+'_diff_2k.jpg'),
              geometry_normal_image=base/(folder+'_nor_gl_2k.jpg'), geometry_normal_strength=.34,
              specular_reflection_roughness_image=base/(folder+'_rough_2k.jpg'))
    paint('shell', (.69, .683, .641), geometry_normal_strength=.6, **gloss)
    paint('glass', (.89, .936, .909), .042, enable_specular_transmission=True,
          specular_transmission_weight=.994, specular_reflection_ior=1.48)
    paint('linen', (1.,1.,1.), diffuse_reflection_color_image=surfaces.linen(output), rough=.77,
          geometry_normal_image=grain, geometry_normal_strength=1.4)
    paint('rubber', (.033, .037, .041), geometry_normal_strength=2.8, **soft)
    paint('steel', (.62, .61, .57), metal=1., geometry_normal_strength=.49, **gloss)
    paint('graphite', (.128, .136, .148), metal=.75, rough=.31, geometry_normal_strength=.27, geometry_normal_image=grain)
    paint('cap', (1., 1., 1.), geometry_normal_strength=.71, **surfaces.closure(output))
    paint('resin', (.02, .19, .63), geometry_normal_strength=.59, **gloss)
    paint('band', (.015, .141, .493), geometry_normal_strength=.83, **gloss)
    paint('ties', (.069, .403, .906), .43)
    paint('pet', (.63, .83, .85), .069, enable_specular_transmission=True, specular_transmission_weight=.974,
          specular_reflection_ior=1.55, specular_transmission_color=(.96, .997, 1.))
    paint('label', (.705, .665, .57), .46)
    paint('paper', (1., 1., 1.), diffuse_reflection_color_image=surfaces.paper(output),
          geometry_normal_strength=.54, **soft)
    for index, tint in enumerate((.91, .96, 1., 1.03, 1.07)):
        paint('glaze'+str(index), np.array([.078, .156, .143])*tint, .18+.017*index)
    paint('grout', (.24, .22, .187), .72)
    paint('porcelain', (.83, .76, .62), .17)
    paint('tea', (.128, .037, .009), .127, coat_weight=.48)
    paint('amber', (.267, .102, .026), .155, coat_weight=.40)
    paint('slate', (.038, .067, .059), .32)
    paint('copper', (.61,.278,.137), .31, .96)
    return mats


def dress(stage, source, mats):
    finishes = dict(table='oak', bottle='pet', bottle_label='paper', label_edges='resin', bottle_clamp='graphite',
                    cap='cap', cap_thread='resin', cap_inner='resin', neck_thread='pet', retaining_bead='pet',
                    tamper_band='band', neck_inner='pet')
    for obj in source.GetPrimAtPath(ROOT[:-1]).GetChildren():
        name = obj.GetName()
        geometry = obj.GetChild('Geometry')
        if not geometry:
            continue
        if name.startswith('panda_'):
            mat = 'rubber' if name.endswith('_pad') else 'shell'
        elif name.startswith('bridge_'):
            mat = 'ties'
        else:
            mat = finishes[name]
        prim = UsdGeom.Mesh.Define(stage, geometry.GetPath()).GetPrim()
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(mats[mat])
        if name.startswith('bridge_'):
            continue
        v = np.asarray(geometry.GetAttribute('points').Get())
        f = np.asarray(geometry.GetAttribute('faceVertexIndices').Get()).reshape(-1, 3)
        if name.startswith('panda_') and name.endswith('_visual_0'):
            surfaces.housing(prim, geometry, mats, v, f)
        elif name in ('table', 'bottle_clamp') or name.endswith('_pad'):
            surfaces.planar_uv(prim, v, f, .83 if name == 'table' else .048)
        elif name == 'cap':
            surfaces.cylinder_uv(prim, v, f, 0., .024)
        elif name == 'bottle_label':
            surfaces.cylinder_uv(prim, v, f, .116, .061)
        elif mat in ('resin', 'band'):
            surfaces.cylinder_uv(prim, v, f, v[:, 2].mean(), .096)


def bar(stage, mats):
    pieces = {name: [] for name in mats}

    def box(name, size, xyz, bevel=.002):
        pieces[name].append(solids.rounded_box(size, xyz, bevel))

    def turned(name, profile, xyz):
        pieces[name].append(solids.lathe(np.array(profile)/1000, sections=56).moved(xyz))

    for y in (-1.56, -.83, -.27, .31):
        box('walnut', (.088, .115, 2.5), (-.96,y,.89))
    for z in (.53, 1.22, 1.96):
        box('walnut', (.088, 2.39, .096), (-.96,-.6,z))
    box('walnut', (1.012, .727, .85), (.22, 0, -.425))
    box('grout', (3.4, .03, 2.6), (.21, .812, .53))
    kiln = np.random.default_rng(21)
    for i in range(28):
        for j in range(10):
            box('glaze'+str(kiln.integers(5)), (.117, .011, .077), (-1.38+.12*i+.06*(j%2), .792, .04+.08*j))
    box('walnut', (3., .39, .038), (.24, .601, .024))
    box('walnut', (3., .36, .93), (.24, .625, -.46))
    box('oak', (2.5, .25, .029), (.23, .66, .58))
    for x, y, count in [(.06,.49,2),(.184,.57,1),(.707,.52,3),(.863,.60,1),(.595,.62,2)]:
        for n in range(count):
            base = (x+.001*n, y, .043+n*.049)
            turned('porcelain', [(0,0),(25,0),(26,3),(28,6),(34,11),(39,25),(42,52),
                                 (42,64),(41,66),(39,66),(38,63),(37,29),(32,16),(22,9),(0,9)], base)
            a = np.linspace(-1.83, 1.84, 24)
            handle = np.column_stack((.043+.017*np.cos(a), a*0, .038+.018*np.sin(a)))
            yaw = x*17 + n*2.9
            c, s = np.cos(yaw), np.sin(yaw)
            pieces['porcelain'].append(solids.tube(handle, .0045).moved(base, [[c,-s,0],[s,c,0],[0,0,1]]))
    for x, y, glass, label in [(.318,.625,'tea','label'), (.402,.58,'amber','slate'),
                               (1.021,.598,'amber','label'), (1.146,.646,'tea','slate')]:
        turned(glass, [(0,0),(30,0),(33,5),(33,151),(31,161),(17,176),(12,181),(12,217),(0,217)], (x,y,.043))
        turned('rubber', [(0,0),(13,0),(13,16),(5,16),(5,42),(0,42)], (x,y,.252))
        box('rubber',(.057,.015,.009),(x-.014,y,.296))
        turned(label, [(33.2,36),(33.2,112)], (x,y,.043))
        for z in (42, 106):
            turned('copper', [(33.4,z),(33.4,z+2)], (x,y,.043))
        for z in (62, 67, 85):
            turned('slate' if label == 'label' else 'label', [(33.4,z),(33.4,z+1)], (x,y,.043))
    # Raised drain rack, boiler case and recessed dark group on the back counter.
    box('steel', (.418, .259, .345), (-.273, .633, .232), .014)
    box('graphite', (.39, .032, .212), (-.273, .493, .181), .006)
    box('steel', (.436, .327, .032), (-.273, .571, .068), .006)
    box('rubber', (.399, .115, .006), (-.273, .474, .087))
    for x in np.arange(-.464, -.077, .011):
        box('steel', (.004, .096, .004), (x, .474, .091))
    box('steel', (.427, .31, .111), (-.273, .559, .341), .012)
    for x in (-.363, -.19):
        turned('graphite', [(0,0),(27,0),(33,6),(33,12),(29,17),(33,22),(33,31),(0,31)], (x,.447,.255))
        turned('steel', [(0,0),(9,0),(11,14),(27,20),(28,28),(0,28)], (x,.447,.234))
        pieces['rubber'].append(solids.tube([[x,.443,.251],[x+.056,.336,.247],[x+.078,.299,.24]],
                                            [.009,.014,.014]))
        for dx in (-.029, -.009, .011, .031):
            box('graphite', (.016,.008,.015), (x+dx,.401,.347))
    for x in (-.62,-.31,-.09,.19,.42,.77,1.11):
        box('graphite', (.022,.161,.04), (x,.696,.547))
    for x, h, material in [(-.62,142,'tea'),(-.512,152,'tea'),(-.16,93,'porcelain'),
                           (-.037,93,'porcelain'),(.571,133,'copper'),(.69,116,'slate'),(.809,98,'slate')]:
        turned(material, [(0,0),(41,0),(45,6),(45,h-5),(41,h),(0,h)], (x,.663,.595))
        turned('walnut', [(0,0),(44,0),(44,13),(0,13)], (x,.663,.595+h*.001))
    barware.counter_tools(pieces)
    barware.machine(pieces)
    for name, parts in pieces.items():
        if parts:
            group = solids.merge(parts)
            if name == 'linen':
                group = group._replace(uv=group.uv+[.102, .07])
            film.write_mesh(stage, '/World/Backbar/'+name, *group, material=mats[name],
                            tile=.204 if name == 'linen' else .8)


def environment(source, output, frames, fps):
    path = output/'counter.usdc'
    stage = film.new_stage(path, fps=fps, frames=frames)
    mats = finishes(stage, output)
    dress(stage, Usd.Stage.Open(str(source)), mats)
    bar(stage, mats)
    lights(stage)
    cameras(stage, frames, fps)
    stage.GetRootLayer().Save()
    return path
