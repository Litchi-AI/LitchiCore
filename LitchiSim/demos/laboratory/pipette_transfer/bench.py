"""Lighting, lenses and surface finishes for the paired station, in metres."""

from __future__ import annotations

import numpy as np
from pxr import Gf, Usd, UsdGeom, UsdLux, UsdShade

from litchisim.render.ovrtx.film import area_light, film_camera, new_stage, omni_surface, vec3
from litchisim.render.ovrtx.usd import set_mdl_surface

from .fittings import furniture
from .surfaces import bore_map, bore_uv, coatings, label_print, mat_print, project


def _shot(t):
    # Eye, aim, focus point, full-frame lens in mm, f-number.
    if t < 3.0:
        return (.664, -.722, .384), (.42, -.038, .151), (.32, .007, .19), 34, 3.4
    if t < 5.72:
        return (.245, -.544, .205), (.333, -.12, .078), (.32, -.12, .055), 49, 5.6
    if t < 8.24:
        return (.63, -.74, .279), (.38, -.12, .161), (.375, -.12, .14), 38, 6
    if t < 10.8:
        return (.398, -.42, .248), (.43, -.12, .103), (.43, -.12, .103), 82, 11
    if t < 13.4:
        return (.595, -.584, .334), (.35, -.029, .193), (.32, .03, .19), 49, 6.3
    if t < 15.92:
        return (.96, -1.15, .64), (.303, .064, .307), (.411, .05, .22), 32, 4.0
    if t < 18.44:
        return (.265, -.609, .381), (.517, -.06, .176), (.54, -.07, .17), 39, 6
    if t < 20.96:
        return (.636, -.532, .196), (.529, -.12, .074), (.54, -.12, .055), 49, 7.1
    if t < 23.48:
        return (.255, -.747, .31), (.49, -.12, .16), (.49, -.12, .14), 38, 6
    if t < 26:
        return (.488, -.489, .226), (.43, -.12, .070), (.43, -.12, .09), 50, 8
    return (.716, -.748, .414), (.436, -.041, .148), (.54, .018, .185), 35, 4.2


def _light(stage):
    target = (.43, -.12, .085)
    area_light(stage, '/Window', (.353, 1.09), (1.215, -.41, .718), target,
               8720, (1., .935, .828))
    area_light(stage, '/Return', (.27, .80), (-.32, -.58, .55), target,
               2950, (.79, .90, 1.))
    area_light(stage, '/Strip', (.082, .75), (-.32, .32, .49), target,
               8950, (.84, .95, 1.))
    area_light(stage, '/WorkLight', (.88, .082), (.54, .46, .671), target,
               5750, (1., .97, .89))
    area_light(stage, '/TaskStrip', (.041, .463), (.656, -.497, .32), target,
               8800, (.88, .94, 1.))
    sun = UsdLux.DistantLight.Define(stage, '/Daylight')
    sun.CreateIntensityAttr(942.)
    sun.CreateColorAttr(Gf.Vec3f(1., .94, .85))
    sun.CreateAngleAttr(11.)
    sun.AddRotateXYZOp().Set(Gf.Vec3f(22., -34., 6.))
    sky = UsdLux.DomeLight.Define(stage, '/Sky')
    sky.CreateIntensityAttr(158.)
    sky.CreateColorAttr(Gf.Vec3f(.79, .88, 1.))


COATINGS = {
    'Shell': ('lacquer', .125), 'Trim': ('satin', .086), 'Base': ('satin', .078),
    'Ink': ('lacquer', 1.), 'Mat': ('rubber', 1.), 'Pad': ('rubber', .072), 'Bench': ('resin', .312),
    'Teal': ('grip', .045), 'Ochre': ('grip', .045),
}


def _materials(stage, output):
    maps = coatings(output)
    mats = {}

    def finish(name, color, roughness, metal=0., **inputs):
        if name in COATINGS:
            inputs.update(maps[COATINGS[name][0]])
        mats[name] = omni_surface(
            stage, '/Finishes/' + name, diffuse_reflection_color=color,
            diffuse_reflection_weight=1., specular_reflection_roughness=roughness,
            metalness=metal, **inputs,
        )

    finish('Shell', (.624, .613, .584), .29, coat_weight=.12)
    finish('Sensor', (.027, .032, .037), .51)
    finish('Joint', (.035, .042, .048), .27, .56)
    finish('Trim', (.44, .47, .48), .29, .91)
    finish('Base', (.043, .067, .079), .32, .56)
    finish('Bench', (.152, .16, .163), .32)
    finish('Clay', (.26, .128, .061), .46)
    finish('Ink', (.023, .036, .041), .38, diffuse_reflection_color_image=label_print(output))
    finish('Paper', (.78, .769, .697), .72)
    finish('Form', (.095, .233, .221), .54)
    finish('Pad', (.038, .05, .055), .61)
    finish('Mat', (.084, .155, .16), .56, diffuse_reflection_color_image=mat_print(output))
    finish('Ivory', (.599, .603, .578), .39)
    finish('Slate', (.112, .161, .181), .38)
    finish('Amber', (.092, .032, .008), .127, coat_weight=.29)
    finish('Porcelain', (.48, .554, .543), .245)
    finish('Teal', (.017, .238, .235), .5)
    finish('Ochre', (.68, .18, .035), .51)
    for name, color in [('Aqua', (.009, .302, .321)), ('Citrus', (.815, .17, .022)),
                        ('Pool', (.19, .24, .062))]:
        finish(name, color, .035, specular_reflection_ior=1.333,
               specular_transmission_weight=.60, specular_transmission_color=color)
    glass = UsdShade.Material.Define(stage, '/Finishes/Glass')
    set_mdl_surface(glass, '/Finishes/Glass/Lens', 'OmniGlass.mdl', 'OmniGlass',
                    dict(glass_color=(.969, .992, .993), glass_ior=1.47,
                         depth=.005, frosting_roughness=.023))
    for name, tint in [('BlueDrop', (.072, .713, .75)), ('GoldDrop', (.98, .331, .049))]:
        location = '/Finishes/' + name
        drop = UsdShade.Material.Define(stage, location)
        set_mdl_surface(drop, location + '/Liquid', 'OmniGlass.mdl', 'OmniGlass',
                        dict(glass_color=tint, glass_ior=1.333, depth=.0024,
                             frosting_roughness=.016))
        mats[name] = drop
    # The recorded column and bore coincide exactly. Treat the thin tube
    # optically as a sheet to avoid refraction through two competing interfaces.
    tube = UsdShade.Material.Define(stage, '/Finishes/Tube')
    set_mdl_surface(tube, '/Finishes/Tube/Lens', 'OmniGlass.mdl', 'OmniGlass',
                    dict(glass_color=(.656, .805, .86), glass_ior=1.47,
                         thin_walled=True, frosting_roughness=.042, enable_opacity=True,
                         cutout_opacity_texture=bore_map(output), opacity_threshold=.5))
    mats['Tube'] = tube
    finish('BlueColumn', (.008, .275, .323), .148, specular_reflection_ior=1.333)
    finish('GoldColumn', (.78, .164, .012), .148, specular_reflection_ior=1.333)
    mats['Glass'] = glass
    return mats


def _finish(name):
    if name.startswith('glass_tube'):
        return 'Tube'
    if name.startswith('liquid_column'):
        return 'BlueColumn' if name.endswith('0') else 'GoldColumn'
    if name.startswith('glass_'):
        return 'Glass'
    if name.startswith('liquid_'):
        if '_drop_' in name:
            return 'BlueDrop' if name.startswith('liquid_0_') else 'GoldDrop'
        if name == 'liquid_mix':
            return 'Pool'
        return 'Aqua' if name.startswith(('liquid_0_', 'liquid_column0', 'liquid_source0')) else 'Citrus'
    if name.startswith('surroundings_'):
        # The paired capture groups laboratory furniture by its original finish.
        return ('Ivory', 'Slate', 'Ink', 'Trim', 'Slate', 'Porcelain', 'Bench', 'Slate',
                'Amber', 'Slate', 'Ivory', 'Porcelain', 'Clay', 'Slate', 'Joint', 'Ivory',
                'Slate', 'Slate', 'Clay', 'Porcelain', 'Amber', 'Mat', 'Porcelain',
                'Porcelain')[int(name[-3:])]
    if name.startswith(('valve_', 'core_', 'grip_')):
        return 'Teal' if name.split('_')[1] == '0' else 'Ochre'
    if name.startswith(('stem_', 'rack', 'collar_', 'r_coupler', 'bench_leg')):
        return 'Trim'
    if name.startswith(('plate_', 'support_', 'lab_reagent_cap')):
        return 'Base'
    if name.endswith('_pad'):
        return 'Pad'
    if name == 'bench_top':
        return 'Bench'
    if 'tip_sensor' in name:
        return 'Sensor'
    if name.startswith(('r_panda_link0', 'r_panda_link7', 'r_wrist', 'r_mount')):
        return 'Joint'
    if name.startswith('r_'):
        return 'Shell'
    if name.startswith('lab_reagent_') and name != 'lab_reagent_rack':
        return 'Amber'
    return 'Ivory'


def _face_normals(mesh, v, f, lathe, time=Usd.TimeCode.Default()):
    # Separate the plane of a lip from the wall. Smooth around the azimuth only.
    tri = v[f].astype(float)
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True).clip(1e-12)
    corners = np.repeat(n[:, None, :], 3, axis=1)
    if lathe:
        xy = tri[:, :, :2] - (v.max(0) + v.min(0))[:2] * .5
        xy /= np.linalg.norm(xy, axis=2, keepdims=True).clip(1e-12)
        radial = np.sum(xy * n[:, None, :2], axis=2, keepdims=True)
        corners[:, :, :2] = xy * radial
    mesh.CreateNormalsAttr().Set(vec3(corners.reshape(-1, 3)), time)
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)


def laboratory_layer(source, output, report, recorded_camera):
    path = output / 'bench.usdc'
    stage = new_stage(path, fps=report['fps'], frames=report['frames'])
    original = Usd.Stage.Open(str(source))
    mats = _materials(stage, output)
    for obj in original.GetDefaultPrim().GetChildren():
        shape = obj.GetChild('Geometry')
        if not shape:
            continue
        name = obj.GetName()
        mesh = UsdGeom.Mesh(stage.OverridePrim(shape.GetPath()))
        finish = _finish(name)
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mats[finish])
        if name.startswith('liquid_source') or name == 'liquid_mix':
            points = shape.GetAttribute('points')
            indices = shape.GetAttribute('faceVertexIndices')
            for frame in points.GetTimeSamples():
                vertices = np.asarray(points.Get(frame))
                triangles = np.asarray(indices.Get(frame)).reshape(-1, 3)
                _face_normals(mesh, vertices, triangles, True, frame)
            continue
        hard = not name.startswith(('liquid_', 'surroundings_', 'r_'))
        if not hard and finish not in COATINGS:
            continue
        v = np.asarray(shape.GetAttribute('points').Get(0))
        f = np.array(shape.GetAttribute('faceVertexIndices').Get(0)).reshape(-1, 3)
        if finish == 'Tube':
            bore_uv(mesh, v, f)
        if hard:
            _face_normals(mesh, v, f, len(v) != 8)
        if finish in COATINGS:
            project(mesh, v, f, COATINGS[finish][1], finish)
    furniture(stage, mats)
    _light(stage)
    if not recorded_camera:
        shots = [_shot(s['time_s']) for s in report['samples']]
        film_camera(stage, '/World/LaboratoryCamera', *zip(*shots))
    stage.GetRootLayer().Save()
    return path
