"""Lighting, lens and static tool storage for the native Panda capture."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from pxr import UsdGeom, UsdShade, Vt

from litchisim.render.ovrtx import film, solids

from . import finishes


def bench(stage):
    materials = {}

    def finish(name, color, rough, metal=0.0):
        materials[name] = film.omni_surface(
            stage, '/World/Finishes/'+name, diffuse_reflection_color=color,
            diffuse_reflection_weight=1., specular_reflection_roughness=rough, metalness=metal)

    finish('Wall', (.48, .47, .425), .84)
    finish('Enamel', (.121, .217, .204), .35, .18)
    finish('Pull', (.265, .283, .285), .415, .73)
    finish('Iron', (.065, .082, .091), .35, .58)
    finish('Chrome', (.62, .61, .57), .21, .98)
    finish('Rubber', (.016, .02, .021), .62)
    finish('Oiler', (.255, .066, .024), .38)
    finish('Label', (.39, .355, .26), .65)

    def add(name, part, material):
        film.write_mesh(stage, '/World/Bench/'+name, *part, material=materials[material])

    def box(name, center, size, material, radius=.002):
        add(name, solids.rounded_box(size, center, radius), material)

    box('Back', (.2, .87, .6), (4, .05, 3.5), 'Wall')
    box('Side', (-1.12, 0, .6), (.05, 3, 3.5), 'Wall')
    box('Apron', (.22, 0, -.405), (1.00, .76, .81), 'Iron')
    for i in range(7):
        box(f'Panel{i}', (-.98+.345*i, .838, .75), (.342, .02, 2.15), 'Wall', .004)
    box('Hutch', (.227, .342, .24), (.642, .11, .41), 'Iron', .009)
    for j in range(5):
        for i in range(4):
            x, z = -.011+.158*i, .082+j*.078
            front = .274 - (.016 if (i, j) == (1, 2) else 0)
            box(f'Drawer{i}_{j}', (x, front, z), (.154, .027, .074), 'Enamel', .003)
            offset = .01 if i % 2 else -.008
            x += offset
            box(f'Pull{i}_{j}', (x, front-.031, z+.013), (.081, .012, .009), 'Pull')
            for k in (-1, 1):
                box(f'Stem{i}_{j}_{k+1}', (x+.035*k, front-.02, z+.013), (.009, .02, .009), 'Pull')
            if (3*i+j)%5:
                box(f'Frame{i}_{j}', (x, front-.014, z-.012), (.063, .004, .018), 'Iron')
                box(f'Tab{i}_{j}', (x, front-.016, z-.012), (.058, .001, .013), 'Label')
                for k in range(2):
                    width = .012+.004*((i+2*j+3*k) % 5)
                    box(f'Ink{i}_{j}_{k}', (x-.023+width/2, front-.0166, z-.01-.004*k),
                        (width, .0004, .0011), 'Iron')
    box('Shelf', (.227, .302, .454), (.685, .1822, .018), 'Enamel')
    box('Backstrip', (.227, .269, .439), (.608, .029, .011), 'Chrome')

    # A rack of transfer punches, with the taller tools towards the outside.
    box('PunchRack', (.648, .316, .092), (.164, .107, .114), 'Iron', .007)
    for i in range(6):
        r = .007+.00082*i
        h = .071+.013*i
        profile = [(0, 0), (r, 0), (r, h-.023), (r-.001, h-.022),
                   (r, h-.02), (r, h-.005), (r-.001, h), (0, h)]
        add(f'Drift{i}', solids.lathe(profile, 42).moved((.588+.024*i, .31, .149)), 'Chrome')
    t = np.linspace(0, 2*np.pi, 72, endpoint=False)
    for i in range(3):
        path = np.c_[.119+.099*np.cos(t+i*.13), .134+.059*np.sin(t), .04+.008*i+.002*np.cos(t)]
        add(f'Lead{i}', solids.tube(path, .0042, closed=True), 'Rubber')
    box('Coupler', (.22, .122, .045), (.021, .036, .02), 'Oiler')
    box('StrainRelief', (.22, .148, .045), (.015, .017, .014), 'Rubber')
    box('Sleeve', (.22, .099, .045), (.018, .011, .016), 'Chrome')
    for i in range(5):
        box(f'Rib{i}', (.22, .11+.005*i, .045), (.022, .0015, .021), 'Rubber')

    box('Rail', (.347, .203, .042), (.215, .048, .014), 'Rubber')
    for i in range(7):
        r = .008+i*.0011
        h = .035+i*.003
        add(f'Socket{i}', solids.lathe([(0, 0), (r, 0), (r, .007), (r-.0006, .0075),
                                       (r, .008), (r, h-.001), (r-.001, h), (r*.71, h),
                                       (r*.71, .02), (0, .02)], 48).moved((.25+i*.031, .203, .049)), 'Chrome')
    add('OilCan', solids.lathe([(0, 0), (.032, 0), (.033, .004), (.033, .088),
                               (.032, .095), (.014, .109), (.013, .117), (0, .117)]).moved((.702, .145, .035)), 'Oiler')
    add('OilBand', solids.lathe([(.0331, .022), (.0331, .062)]).moved((.702, .145, .035)), 'Label')
    add('OilLip', solids.lathe([(.032, 0), (.034, .001), (.034, .004), (.032, .005)]).moved((.702, .145, .036)), 'Iron')
    for i in range(3):
        add(f'Ridge{i}', solids.lathe([(.017, 0), (.018, .001), (.017, .002)]).moved(
            (.702, .145, .153+i*.004)), 'Rubber')
    add('OilCap', solids.lathe([(.017, 0), (.017, .018), (.008, .019), (.002, .074),
                               (0, .074)]).moved((.702, .145, .149)), 'Rubber')


def lighting(path, fps):
    stage = film.new_stage(path, fps=fps)
    focus = (.48, 0, .18)
    film.area_light(stage, '/Window', (.63, .93), (-.18, -.4, .69), focus, 4750, (.84, .93, 1.))
    film.area_light(stage, '/WorkLamp', (.34, .08), (.79, .18, .45), focus, 9200, (1., .82, .62))
    film.area_light(stage, '/Bounce', (.36, .72), (1., -.41, .32), focus, 1940, (1., .95, .90))
    film.area_light(stage, '/Strip', (.148, .55), (.29, -.43, .16), focus, 2470, (1., .95, .86))
    film.area_light(stage, '/Overhead', (1.25, .56), (.37, -.16, 1.), (.37, .29, .17), 1870, (1., .94, .86))
    film.area_light(stage, '/UnderShelf', (.52, .03), (.22, .246, .43), (.29, .147, .06),
                    2400, (1., .75, .5))
    film.area_light(stage, '/NorthLight', (.32, .61), (.09, .16, .32), focus, 1230, (.76, .88, 1.))
    stage.GetRootLayer().Save()


def dress(stage, manifest, output, frames):
    bench(stage)
    lighting(output/'lights.usdc', manifest['fps'])
    # Bracket the turns with low macro views. Widen for the first unloaded return.
    times = np.arange(manifest['frames']) if frames is None else np.array(frames)
    shots = np.array([
        # first, bearing, elevation, field width, centre height, focal length, f-number
        (0, 38, .5, .16, .182, 94, 9),
        (77, -32, -3.5, .116, .178, 97, 12),
        (141, 27, 26, .51, .19, 66, 3.2),
        (205, 0, 1, .139, .180, 89, 12),
        (331, 31, -3, .112, .18, 100, 15),
        (427, -37, .5, .153, .179, 94, 12),
        (505, 29, 16, .16, .186, 89, 10),
    ])
    _, az, el, span, z, mm, stop = shots[np.searchsorted(shots[:, 0], times, side='right')-1].T
    middle = (times >= 205) & (times < 331)
    az[middle] = 18.*np.cos(np.pi*np.clip((times[middle]-205)/103, 0, 1))
    az, el = np.radians(az), np.radians(el)
    axis = np.c_[np.sin(az)*np.cos(el), -np.cos(az)*np.cos(el), np.sin(el)]
    target = np.c_[np.full_like(z, .48), np.zeros_like(z), z]
    eyes = target + axis*(span*mm/36)[:, None]
    film.film_camera(stage, '/World/ReleaseCamera', eyes, target,
                     np.array([.48, 0, .18]) - .009*axis, mm, stop)
    specs = {
        'bolt': ((62, 104), (2048, 3456), .93),
        'nut': ((104, 60), (4096, 2368), .89),
        'pad': ((22, 22), (1024, 1024), 0.),
        'table': ((730, 730), (2048, 2048), 0.),
        'finger': ((60, 60), (1536, 1536), .61),
        'fixture': ((120, 120), (1536, 1536), .72),
    }
    materials = {}
    grip = film.omni_surface(stage, '/World/Finishes/Toe', diffuse_reflection_color=(.121, .129, .14),
                             geometry_normal_image=Path('finger_normal.png'),
                             specular_reflection_roughness_image=Path('finger_roughness.png'),
                             metalness=.46)
    for obj in manifest['objects']:
        name = obj['name']
        prim = stage.GetPrimAtPath('/World/'+obj['prim_name']+'/Geometry')
        mesh = UsdGeom.Mesh(prim)
        points = np.array(mesh.GetPointsAttr().Get())
        faces = np.array(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
        normals = solids.crease_normals(points, faces, angle=32.)
        mesh.CreateNormalsAttr().Set(film.vec3(normals.reshape(-1, 3)))
        mesh.SetNormalsInterpolation('faceVarying')
        finish = 'pad' if name.endswith('_pad') else name
        if 'finger_visual' in name:
            finish = 'finger'
        if finish in specs:
            size, resolution, metal = specs[finish]
            finishes.project(mesh, points, faces, normals, finish, size)
            if finish not in materials:
                materials[finish] = finishes.surface(stage, output, finish, size, resolution, metal)
            binding = UsdShade.MaterialBindingAPI(prim)
            binding.Bind(materials[finish])
            if finish == 'finger':
                rgb = np.asarray(mesh.GetDisplayColorPrimvar().Get())
                toe = np.flatnonzero(rgb[faces].mean((1, 2)) < .85).astype('int32')
                subset = binding.CreateMaterialBindSubset('Toe', Vt.IntArray.FromNumpy(toe))
                UsdShade.MaterialBindingAPI.Apply(subset.GetPrim()).Bind(grip)
        else:
            # Keep the captured casing partitions, with a satin finish and darker collars.
            color = mesh.GetDisplayColorPrimvar()
            rgb = np.array(color.Get())
            if name == 'panda_link6_visual_0':
                rgb[points[:, 1] > .060] = (.37, .39, .40)
            color.Set(film.vec3(rgb**1.55 * .82))
            surface = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0].ComputeSurfaceSource()[0]
            surface.GetInput('roughness').Set(.33)
