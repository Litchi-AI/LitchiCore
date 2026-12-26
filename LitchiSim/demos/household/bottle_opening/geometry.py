"""Procedural bottle, hollow cap and visible tamper bridges in metres."""
from __future__ import annotations

import numpy as np
import trimesh


def lathe(profile, sections=96):
    return trimesh.creation.revolve(np.asarray(profile, dtype=float), sections=sections)


def ring(radius, thickness, height, z=0):
    return lathe([(radius-thickness, z-height/2), (radius, z-height/2),
                  (radius, z+height/2), (radius-thickness, z+height/2),
                  (radius-thickness, z-height/2)])


def thread(radius, pitch, turns, z, thickness=0.00045):
    """A swept, visible helix. Its flank contact is represented by the lead constraint."""
    count, sides = max(40, round(120*turns)), 6
    angle = np.linspace(0, 2*np.pi*turns, count)
    phi = np.arange(sides)*2*np.pi/sides
    center = np.column_stack((radius*np.cos(angle), radius*np.sin(angle), z+pitch*angle/(2*np.pi)))
    radial = np.column_stack((np.cos(angle), np.sin(angle), np.zeros(count)))
    points = center[:, None, :] + thickness*(np.cos(phi)[None, :, None]*radial[:, None, :]
                                             + np.sin(phi)[None, :, None]*np.array([0, 0, 1]))
    faces = []
    for i in range(count-1):
        for j in range(sides):
            a, b, c, d = i*sides+j, i*sides+(j+1)%sides, (i+1)*sides+j, (i+1)*sides+(j+1)%sides
            faces.extend(((a, b, d), (a, d, c)))
    return trimesh.Trimesh(points.reshape(-1, 3), faces, process=False)


def meshes(cfg):
    g = cfg['bottle']
    radius, cap_height, center_z = g['cap_radius_m'], g['cap_height_m'], g['cap_center_z_m']
    wall = g.get('cap_wall_m', .0025)
    bottle = lathe([(0, .035), (.026, .035), (.032, .043), (.032, .169),
                    (.029, .179), (.014, .198), (.0135, .222), (.0105, .222),
                    (.0105, .198), (.026, .169), (.027, .045), (0, .045)])
    cap = lathe([(radius, -cap_height/2), (radius, cap_height/2), (0, cap_height/2),
                 (0, cap_height/2-.0025), (radius-.0025, cap_height/2-.0025),
                 (radius-.0025, -cap_height/2), (radius, -cap_height/2)])
    ribs = []
    for angle in np.arange(48)*2*np.pi/48:
        rib = trimesh.creation.box([.0008, .00085, cap_height*.78])
        rib.apply_translation([radius, 0, .0005])
        rib.apply_transform(trimesh.transformations.rotation_matrix(angle, [0, 0, 1]))
        ribs.append(rib)
    cap = trimesh.util.concatenate([cap, *ribs])
    band_z = center_z - cap_height/2 - cfg['bridges']['rest_length_m'] - .002
    band = ring(radius, .0018, .004, band_z)
    bead = ring(.0153, .002, .0025, band_z-.0008)
    neck_thread = thread(.0138, cfg['task']['thread_pitch_m'], 1.35, .205)
    cap_thread = thread(radius-.0024, cfg['task']['thread_pitch_m'], 1.35, -cap_height/2+.004)
    label = ring(.03208, .00015, .052, .111)
    table = trimesh.creation.box([1.05, .8, .035])
    table.apply_translation([.22, 0, .0175])
    fixture = trimesh.creation.box([.084, .084, .014])
    fixture.apply_translation([0, 0, .040])
    result = {
        'table': (table, (.19, .23, .27)),
        'bottle': (bottle, (.77, .86, .88)),
        'bottle_label': (label, (.13, .43, .47)),
        'bottle_clamp': (fixture, (.26, .29, .32)),
        'retaining_bead': (bead, (.65, .78, .80)),
        'neck_thread': (neck_thread, (.69, .80, .82)),
        'tamper_band': (band, (.08, .30, .62)),
        'cap': (cap, (.08, .30, .62)),
        'cap_thread': (cap_thread, (.10, .33, .65)),
    }
    if cfg['assets'].get('bottle'):
        from .asset import load_parts
        external = load_parts(cfg['assets']['bottle'])
        for name, mesh in external.items():
            result[name] = (mesh, (1., 1., 1.))
        # Match the source's 3.2 mm retained band and supply the removed
        # closure's hollow interior rather than leaving a solid blue disk.
        result['tamper_band'] = (ring(.0152, .0011, .0026, .2227), (.02, .25, .55))
        result['retaining_bead'] = (ring(.0144, .0012, .0012, .222), (.75, .86, .90))
        result['neck_thread'] = (thread(.0139, cfg['task']['thread_pitch_m'], 1.2, .221), (.72, .85, .89))
        result['cap_thread'] = (thread(.0143, cfg['task']['thread_pitch_m'], 1.2, -cap_height/2+.002), (.03, .28, .60))
        result['neck_inner'] = (lathe([(.0126, .225), (.0126, .237), (.0138, .237)]), (.72, .85, .89))
        result['cap_inner'] = (lathe([(radius-wall, -cap_height/2),
            (radius-wall, cap_height/2-.001), (0, cap_height/2-.001)]), (.03, .28, .60))
    return result


def bridge_mesh(bottom, top, width=.00065):
    direction = np.asarray(top) - bottom
    length = float(np.linalg.norm(direction))
    result = trimesh.creation.box([width, width, max(length, 1e-8)])
    result.apply_transform(trimesh.geometry.align_vectors([0, 0, 1], direction / max(length, 1e-8)))
    result.apply_translation((np.asarray(bottom) + top)/2)
    return result
