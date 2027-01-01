"""Presentation layer for the recorded workbench. All distances are metres."""
import json
import os
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade, Vt

from litchisim.render.ovrtx.film import area_light, look_at, new_stage
from litchisim.render.ovrtx.stage import render_usd
from litchisim.render.ovrtx.usd import set_mdl_surface

from . import supplies, surfaces


def _lights(stage):
    for i, x in enumerate((-.73, -.264)):
        area_light(stage, f'/Daylight/Pane{i}', (.36, .91), (x, -.62, 1.05),
                   (x + .5, 0, .15), 5110, (1, .94, .87))
    area_light(stage, '/Daylight/Return', (.84, 1.19), (1.16, -.19, .74),
               (-.26, .28, .26), 1350, (.79, .9, 1))
    area_light(stage, '/Daylight/Transom', (.53, .48), (.46, .53, .84),
               (.16, 0, .24), 4120, (1, .9, .76))
    area_light(stage, '/Daylight/Bench', (.92, .28), (-.32, .665, .34),
               (.04, .04, .04), 1650, (1, .81, .61))
    sun = UsdLux.DistantLight.Define(stage, '/Daylight/LateMorning')
    sun.CreateIntensityAttr(610)
    sun.CreateAngleAttr(9.5)
    sun.CreateColorAttr(Gf.Vec3f(1, .926, .817))
    sun.AddRotateXYZOp().Set(Gf.Vec3f(35, -22, -12))
    UsdLux.DomeLight.Define(stage, '/Daylight/Sky').CreateIntensityAttr(245)


def _focus(stage):
    """Reframe the stock contact shots only. Keep the recorded lens and cut times."""
    from scipy.spatial.transform import Rotation

    camera = UsdGeom.Camera.Get(stage, '/World/BalloonCamera')
    eye = camera.GetPrim().GetAttribute('xformOp:translate')
    rotation = camera.GetPrim().GetAttribute('xformOp:orient')
    # The default 1 mm offset lets shadow rays skip the far wall of the slack
    # balloon and lightens the latex. The press close-up has no balloon and uses
    # a wider offset, which keeps the creased knuckle normals from going black.
    offset = stage.OverridePrim('/Render/Camera').CreateAttribute(
        'omni:rtx:lights:shadowRayOffset', Sdf.ValueTypeNames.Float, custom=False)
    offset.Set(1e-5)
    views = {
        (.92, -1.03, .739): ((.73, -1.14, .758), (-.057, .065, .389), 156, 1e-5),
        (.240, -.295, .415): ((.085, -.287, .43), (-.18, 0, .355), 335, 5e-4),
        (.158, -.815, .377): ((.132, -.825, .465), (.008, .023, .232), 172, 1e-5),
        (.586, -.241, .292): ((.543, -.236, .351), (.221, 0, .213), 372, 1e-5),
    }
    # Read all weaker layer samples before authoring the first override.
    keys = {t: tuple(np.round(eye.Get(t), 6)) for t in eye.GetTimeSamples()}
    if not keys or not set(keys.values()) <= views.keys():
        return
    for time, key in keys.items():
        position, target, stop, bias = views[key]
        pose = look_at(position, target)
        q = Rotation.from_matrix(pose[:3, :3]).as_quat()
        rotation.Set(Gf.Quatf(float(q[3]), Gf.Vec3f(*q[:3].tolist())), time)
        eye.Set(Gf.Vec3d(*position), time)
        camera.CreateFocusDistanceAttr().Set(np.linalg.norm(np.subtract(position, target)).item(), time)
        camera.CreateFStopAttr().Set(stop, time)
        offset.Set(bias, time)


def _shade(stage, name, color, rough, metal=0., coat=0.):
    material = UsdShade.Material.Define(stage, '/BenchFinishes/' + name)
    shader = UsdShade.Shader.Define(stage, material.GetPath().AppendChild('Surface'))
    shader.CreateIdAttr('UsdPreviewSurface')
    shader.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    for param, value in [('roughness', rough), ('metallic', metal),
                         ('clearcoat', coat), ('clearcoatRoughness', .24)]:
        shader.CreateInput(param, Sdf.ValueTypeNames.Float).Set(value)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), 'surface')
    return material


def _flat_faces(prim):
    mesh = UsdGeom.Mesh(prim)
    points = np.asarray(mesh.GetPointsAttr().Get())
    tri = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
    a, b, c = points[tri].transpose(1, 0, 2)
    normals = np.cross(b-a, c-a)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.uniform)
    mesh.CreateNormalsAttr().Set(Vt.Vec3fArray.FromNumpy(normals))


def _surfaces(stage, directory):
    palette = {
        'china': ((.67, .63, .51), .22, 0, .3),
        'flax': ((.59, .47, .325), .72),
        'brick': ((.47, .09, .045), .60),
        'gold': ((.75, .35, .042), .45),
        'barrelBlue': ((.033, .125, .20), .34),
        'paper': ((.64, .51, .352), .73),
        'oak': ((.46, .267, .136), .49),
        'pine': ((.29, .143, .065), .49),
        'case': ((.098, .192, .168), .46),
        'card': ((.29, .162, .085), .82),
        'tape': ((.53, .37, .215), .31),
        'brass': ((.72, .395, .145), .285, .84),
        'satin': ((.55, .565, .53), .29, .88),
        'chrome': ((.73, .76, .79), .175, .95),
        'graphite': ((.024, .029, .035), .49),
        'grip': ((.038, .054, .071), .55),
        'tube': ((.017, .022, .026), .39),
        'barrel': ((.027, .148, .286), .29, .18, .32),
        'latex': ((.64, .022, .064), .23),
        'shell': ((.76, .755, .705), .315, 0, .15),
        'pad': ((.103, .145, .173), .55),
        'pegboard': ((.19, .27, .226), .68),
    }
    finishes = {name: _shade(stage, name, *spec) for name, spec in palette.items()}
    # A scattering membrane with a dielectric outer reflection. The same
    # thin-wall BSDF applies at every point of the recorded deformation.
    (directory / 'rubber.mdl').write_text(_LATEX)
    latex = finishes['latex']
    set_mdl_surface(latex, latex.GetPath().AppendChild('Film'), './rubber.mdl', 'rubber', {})
    parts = {
        'balloon': 'latex', 'pump_hose': 'tube', 'pump_handle': 'grip',
        'pump_base': 'graphite', 'pump_nozzle': 'brass', 'pump_shaft': 'chrome',
        'pump_barrel': 'barrel', 'workcell_table': 'oak', 'hose_stand_liner': 'tube',
        'hose_stand_base': 'graphite',
    }
    # Group order follows workcell_scenery.workshop. The protective skin
    # coincides with the table top, so use the worktop and its ruler marks.
    surroundings = ['paper', 'pine', 'pine', 'oak', 'case', 'paper', 'satin',
                    'graphite', 'card', 'tape', 'paper', 'pegboard', 'brass',
                    'oak', None, 'pine', 'pine']
    for part in stage.GetPrimAtPath('/World').GetChildren():
        name = part.GetName()
        prim = part.GetChild('Geometry') or part
        kind = parts.get(name)
        if name.startswith('surroundings_'):
            kind = surroundings[int(name[-3:])]
            if kind is None:
                UsdGeom.Imageable(part).MakeInvisible()
        elif name.startswith('hose_stand_') and not kind:
            kind = 'satin'
        elif name.startswith('r_panda_'):
            kind = 'graphite' if 'link0_' in name or 'link7_' in name else 'shell'
        elif name.endswith('_skin'):
            kind = 'pad' if 'tip_sensor' in name else 'shell'
        if kind:
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(finishes[kind])
        if name in ('workcell_table', 'pump_handle', 'hose_stand_base', 'hose_stand_crossbar'):
            _flat_faces(prim)
    surfaces.tool(stage, finishes, directory)
    surfaces.oak(finishes['oak'], directory)
    for obj in ('workcell_table', 'surroundings_003'):
        surfaces.wood_coordinates(stage.GetPrimAtPath(f'/World/{obj}/Geometry'))
    surfaces.finish_wear(stage, finishes, directory)
    return finishes


_LATEX = """mdl 1.7;
import ::df::*;
export material rubber() = material(
    thin_walled: true,
    surface: material_surface(
        scattering: df::fresnel_layer(
            ior: 1.5, weight: 1.0,
            layer: df::microfacet_ggx_smith_bsdf(roughness_u: 0.048, roughness_v: 0.048),
            base: df::normalized_mix(components: df::bsdf_component[](
                df::bsdf_component(0.39, df::diffuse_reflection_bsdf(color(0.76, 0.027, 0.082))),
                df::bsdf_component(0.39, df::diffuse_transmission_bsdf(color(0.96, 0.066, 0.14))),
                df::bsdf_component(0.22, df::microfacet_ggx_smith_bsdf(
                    roughness_u: 0.18, roughness_v: 0.18, tint: color(1.0, 0.33, 0.46),
                    mode: df::scatter_transmit))
            ))
        )
    )
);
"""


def _environment(source, path):
    stage = new_stage(path, fps=Usd.Stage.Open(str(source)).GetTimeCodesPerSecond())
    layer = stage.GetRootLayer()
    layer.subLayerPaths = [os.path.relpath(source, path.parent)]
    _focus(stage)
    _lights(stage)
    finishes = _surfaces(stage, path.parent)
    supplies.arrange(stage, finishes)
    # render_usd composes the take under this layer and owns the active camera.
    layer.subLayerPaths = []
    layer.Save()


def render_take(source: Path, output: Path, *, environment: Path | None = None, **options) -> Path:
    """A shot may reuse the look generated for another range of the same take."""
    if environment is None:
        look = output.with_name(output.name + '_look')
        look.mkdir(parents=True)
        environment = look / 'craft.usdc'
        _environment(source, environment)
    video = render_usd(source, output, environment=environment, studio_lights=False,
                       camera_name='BalloonCamera', denoise=options.get('oidn_library') is None,
                       path_tracing_caches=False, texture_streaming=False, **options)
    # Keep the replay stage portable when the take and its render move together.
    layer = Sdf.Layer.FindOrOpen(str(output / 'render.usda'))
    layer.subLayerPaths = [os.path.relpath(p, output) for p in layer.subLayerPaths]
    layer.Save()
    manifest = output / 'manifest.json'
    metadata = json.loads(manifest.read_text())
    metadata['lighting'] = 'Craft bench, split window, sunlight, skylight and bench light'
    manifest.write_text(json.dumps(metadata, indent=2) + '\n')
    return video
