"""A domestic room, microfiber flat mop and parked manipulator base."""
from __future__ import annotations

import numpy as np
import trimesh


def rounded_box(size, radius=.025):
    sphere = trimesh.creation.icosphere(subdivisions=2)
    r = min(radius, min(size)/2*.95)
    sphere.vertices = np.sign(sphere.vertices)*(np.array(size)/2-r) + sphere.vertices*r
    return sphere


def cylinder(a, b, radius, sections=32):
    a, b = np.asarray(a, float), np.asarray(b, float)
    direction = b-a
    mesh = trimesh.creation.cylinder(radius=radius, height=np.linalg.norm(direction), sections=sections)
    mesh.apply_transform(trimesh.geometry.align_vectors([0, 0, 1], direction/np.linalg.norm(direction)))
    mesh.apply_translation((a+b)/2)
    return mesh


def quad(x, y, z):
    return trimesh.Trimesh([[x[0], y[0], z], [x[1], y[0], z], [x[1], y[1], z], [x[0], y[1], z]],
                           [[0, 1, 2], [0, 2, 3]], process=False)


def floor_texture(size=768):
    y, x = np.mgrid[0:size, 0:size]
    rng = np.random.default_rng(31)
    grout = ((x % (size//8)) < 2) | ((y % (size//8)) < 2)
    noise = rng.normal(0, .006, (size, size))
    variation = .012*np.sin(x*.055)*np.cos(y*.033)+noise
    rgb = np.array([.73, .69, .61])[None, None, :]+variation[..., None]
    rgb[grout] = [.47, .46, .42]
    return np.uint8(np.clip(rgb*255, 0, 255))


def room_meshes(cfg):
    result = {}
    def add(name, mesh, colour, roughness=.55, metallic=0.):
        result[name] = (mesh, colour, dict(roughness=roughness, metallic=metallic))
    def box(name, size, position, colour, rounded=0):
        mesh = rounded_box(size, rounded) if rounded else trimesh.creation.box(size)
        mesh.apply_translation(position); add(name, mesh, colour)
    paint, wood, fabric = (.78, .75, .69), (.47, .29, .16), (.43, .49, .44)
    add('floor', quad([-1.6, 2.3], [-1.4, 2.2], -.0004), (1, 1, 1), .42)
    box('wall_right', [.09, 3.6, 2.6], [2.345, .4, 1.3], paint)
    box('wall_back_right', [2.45, .09, 2.6], [1.075, 2.245, 1.3], paint)
    box('wall_back_left', [.25, .09, 2.6], [-1.475, 2.245, 1.3], paint)
    box('wall_under_window', [1.2, .09, 1.0], [-.75, 2.245, .5], paint)
    box('wall_over_window', [1.2, .09, .5], [-.75, 2.245, 2.35], paint)
    for i, x in enumerate([-1.34, -.76, -.16]):
        box(f'window_vertical_{i}', [.04, .075, 1.14], [x, 2.18, 1.55], (.90, .89, .84))
    for i, z in enumerate([.99, 1.55, 2.11]):
        box(f'window_horizontal_{i}', [1.22, .075, .04], [-.75, 2.18, z], (.90, .89, .84))
    box('window_sky', [1.18, .012, 1.08], [-.75, 2.235, 1.55], (.58, .76, .88))
    box('skirting_back', [3.9, .035, .085], [.35, 2.18, .0425], (.88, .86, .80))
    box('skirting_right', [.035, 3.6, .085], [2.28, .40, .0425], (.88, .86, .80))
    for side, x in enumerate([-1.44, -.055]):
        for fold in range(5):
            add(f'curtain_{side}_{fold}', cylinder([x+fold*.022, 2.10, .93], [x+fold*.022, 2.10, 2.14], .019), (.77, .74, .67))
    box('sofa_base', [1.78, .77, .22], [-.35, 1.40, .25], (.29, .34, .31), .055)
    box('sofa_back', [1.78, .18, .56], [-.35, 1.72, .59], fabric, .06)
    for i, x in enumerate([-.91, -.35, .21]):
        box(f'seat_cushion_{i}', [.54, .61, .17], [x, 1.35, .445], fabric, .048)
        box(f'back_cushion_{i}', [.53, .17, .42], [x, 1.61, .69], (.47, .53, .47), .045)
    for i, x in enumerate([-1.22, .52]):
        box(f'sofa_arm_{i}', [.15, .76, .43], [x, 1.40, .46], fabric, .04)
        for j, y in enumerate([1.13, 1.67]):
            add(f'sofa_leg_{i}_{j}', cylinder([x, y, .02], [x, y, .18], .023), (.17, .15, .12))
    box('rug', [1.85, .82, .006], [-.04, .91, .003], (.61, .53, .41))
    table = trimesh.creation.cylinder(radius=.34, height=.035, sections=64)
    table.apply_translation([.52, .95, .44]); add('coffee_table', table, wood, .35)
    for i, theta in enumerate(np.arange(3)*2*np.pi/3):
        x, y = .52+.24*np.cos(theta), .95+.24*np.sin(theta)
        add(f'coffee_table_leg_{i}', cylinder([x, y, .02], [x, y, .425], .018), (.15, .15, .14), .3, .6)
    box('cabinet_body', [.55, 1.32, .87], [1.94, 1.20, .445], wood, .018)
    box('cabinet_top', [.61, 1.40, .045], [1.92, 1.20, .9025], (.84, .82, .76))
    for i, y in enumerate([.78, 1.20, 1.62]):
        box(f'cabinet_door_{i}', [.023, .40, .74], [1.647, y, .45], (.59, .41, .26), .008)
        add(f'cabinet_handle_{i}', cylinder([1.622, y+.13, .42], [1.622, y+.13, .57], .008), (.17, .17, .15), .25, .7)
    # Framed abstract art, books and a house plant make the setting domestic.
    box('art_frame', [.60, .035, .68], [.83, 2.18, 1.65], (.22, .16, .11))
    box('art_paper', [.55, .008, .63], [.83, 2.155, 1.65], (.86, .81, .68))
    for i, (x, z, r, colour) in enumerate([(.72, 1.76, .11, (.62, .28, .16)), (.92, 1.57, .15, (.28, .39, .32))]):
        disk = trimesh.creation.cylinder(radius=r, height=.005, sections=48)
        disk.apply_transform(trimesh.transformations.rotation_matrix(np.pi/2, [1, 0, 0]))
        disk.apply_translation([x, 2.148, z]); add(f'art_shape_{i}', disk, colour)
    pot = trimesh.creation.conical_frustum(0.12, 0.15, .25, sections=48) if hasattr(trimesh.creation, 'conical_frustum') else trimesh.creation.cylinder(radius=.14, height=.25, sections=48)
    pot.apply_translation([1.45, 1.84, .125]); add('plant_pot', pot, (.58, .32, .20), .7)
    add('plant_stem', cylinder([1.45, 1.84, .20], [1.45, 1.84, 1.05], .011), (.21, .25, .12))
    for i in range(16):
        angle = i*2.4
        z = .40+.043*i
        leaf = trimesh.creation.icosphere(subdivisions=2)
        leaf.vertices *= [.15, .045, .022]
        leaf.apply_transform(trimesh.transformations.rotation_matrix(angle, [0, 0, 1]))
        leaf.apply_translation([1.45+.11*np.cos(angle), 1.84+.11*np.sin(angle), z])
        add(f'plant_leaf_{i}', leaf, (.14+.015*(i%3), .30+.018*(i%4), .12))
    for i in range(3):
        box(f'book_{i}', [.22, .16, .018], [.46+.018*i, .94-.01*i, .47+.019*i],
            [(.57, .31, .19), (.25, .40, .43), (.73, .66, .48)][i])
    # A tipped mug beside the spill, outside the mop's cleaned workspace.
    profile = np.array([[.029, -.045], [.037, -.040], [.038, .045], [.033, .045], [.032, -.036], [0, -.036], [0, -.045]])
    mug = trimesh.creation.revolve(profile, sections=48)
    mug.apply_transform(trimesh.transformations.rotation_matrix(np.pi/2, [0, 1, 0]))
    mug.apply_translation([1.005, .24, .038]); add('tipped_mug', mug, (.72, .43, .25), .25)
    handle = trimesh.creation.torus(major_radius=.023, minor_radius=.005)
    handle.apply_transform(trimesh.transformations.rotation_matrix(np.pi/2, [1, 0, 0]))
    handle.apply_translation([.995, .24, .079]); add('mug_handle', handle, (.72, .43, .25), .25)
    base = np.array(cfg['robot']['base_position'])
    box('mobile_base', [.43, .36, base[2]-.045], [base[0], base[1], (base[2]-.045)/2+.025], (.18, .21, .22), .045)
    box('robot_mount_plate', [.29, .29, .025], [base[0], base[1], base[2]-.0125], (.44, .47, .47), .01)
    for i, x in enumerate([base[0]-.14, base[0]+.14]):
        for j, y in enumerate([base[1]-.17, base[1]+.17]):
            add(f'wheel_{i}_{j}', cylinder([x, y-.025, .070], [x, y+.025, .070], .066), (.065, .07, .07))
    return result


def tool_meshes(cfg):
    p = cfg['mop']
    cloth = rounded_box([p['width_m']+.006, p['length_m']+.008, .012], .005)
    cloth.apply_translation([0, 0, .006])
    backing = rounded_box([p['width_m'], p['length_m'], .015], .007)
    backing.apply_translation([0, 0, .020])
    center = trimesh.creation.icosphere(subdivisions=2, radius=.016)
    center.apply_translation([0, 0, .030])
    return {
        'mop_cloth': (cloth, 'head', (1., 1., 1.), dict(roughness=.92, metallic=0.)),
        'mop_backing': (backing, 'head', (.13, .47, .47), dict(roughness=.40, metallic=0.)),
        'mop_swivel': (center, 'head', (.19, .23, .23), dict(roughness=.30, metallic=.65)),
        'mop_handle': (cylinder([0, 0, -.13], [0, 0, p['shaft_length_m']-.02], .009), 'shaft',
                       (.64, .67, .69), dict(roughness=.25, metallic=.85)),
        'mop_grip': (cylinder([0, 0, -.10], [0, 0, .12], .0117), 'shaft',
                     (.13, .44, .43), dict(roughness=.65, metallic=0.)),
    }
