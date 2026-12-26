"""Display meshes of the dual FR3 workcell with the Sharpa Wave hands.

The FR3 visual meshes carry one colour per moulding (white covers, grey rings, dark joints, status lamps). Each colour
becomes its own mesh with crease-angle normals, so covers, seams and joints read as separate parts.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from litchisim.render.ovrtx.solids import Part, creased, unit

CREASE = 38.        # degrees


def look_of(name, colour):
    """The material of a moulding, from its part name and CAD colour."""
    light, spread = np.mean(colour), np.ptp(colour)
    if 'elastomer' in name or (colour[1] > .9 and colour[0] < .3):
        return 'finger_pad'
    if '_sharpa/' in name:
        return 'hand_joint' if 'MCP_VL' in name or '/geom_' in name else 'hand_shell'
    if 'dual_arm_base' in name:
        return 'carrier'
    if spread > .25:
        return 'lamp_blue' if colour[2] > colour[1] else 'lamp_green'
    return 'arm_white' if light > .85 else 'arm_grey' if light > .4 else 'arm_dark'


def refined(part, reach=.008) -> Part:
    """``part`` with shading normals averaged over ``reach`` along its surface, below the crease angle.

    CAD tessellation leaves long uneven triangles whose corner normals show as facets in a glossy reflection. The
    triangles are first bisected to the averaging length; no surface point moves.
    """
    v, f, n, uv = part
    while True:
        edge = np.linalg.norm(v[f[:, [1, 2, 0]]]-v[f], axis=2)
        long = edge.max(1) > reach
        if not long.any():
            break
        k = edge[long].argmax(1)
        row = np.arange(len(k))
        a, b, c = (f[long][row, (k+i) % 3] for i in range(3))
        middle = len(v)+row
        v, uv = (np.concatenate([x, (x[a]+x[b])/2]) for x in (v, uv))
        n = np.concatenate([n, unit(n[a]+n[b])])
        f = np.concatenate([f[~long], np.c_[a, middle, c], np.c_[middle, b, c]])
    area = np.cross(v[f[:, 1]]-v[f[:, 0]], v[f[:, 2]]-v[f[:, 0]])
    d, j = cKDTree(v[f].mean(1)).query(v, k=64, distance_upper_bound=1.5*reach, workers=-1)
    near = np.r_[area, np.zeros((1, 3))][np.minimum(j, len(f))]
    weight = np.maximum(1-(d/(1.5*reach))**2, 0)**2
    weight *= (near*n[:, None]).sum(2) > np.cos(np.radians(CREASE))*np.linalg.norm(near, axis=2)
    flat = np.zeros_like(v)
    flat[f.ravel()] = np.repeat(unit(area), 3, axis=0)
    return Part(v, f, unit((near*weight[..., None]).sum(1)+1e-9*flat), uv)


def robot_meshes(parts):
    """[(part index, mesh name, solid, look)] for every look of every visual part."""
    out, cache = [], {}
    for k, part in enumerate(parts):
        v, f = np.asarray(part.vertices, float), np.asarray(part.faces, int)
        vertex_colour = np.asarray(part.vertex_colors, float)
        face_colour = vertex_colour[f[:, 0], :3] if len(vertex_colour) == len(v) else np.ones((len(f), 3))
        colours, group = np.unique(face_colour, axis=0, return_inverse=True)
        looks = np.array([look_of(part.name, c) for c in colours])[group.ravel()]
        link = part.name.split('/')[-1] if '_fr3/' in part.name else part.name      # both arms share their links
        for look in map(str, np.unique(looks)):
            if (link, look) not in cache:
                solid = creased(v, f[looks == look], CREASE)
                cache[link, look] = refined(solid) if look == 'arm_white' else solid
            out.append((k, f'{part.name.replace("robot/", "").replace("/", "_")}_{look}', cache[link, look], look))
    return out
