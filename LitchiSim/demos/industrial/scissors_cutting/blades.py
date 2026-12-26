"""Machined, contacting blade pair derived from the source scissors outline.

The tracking asset has millimetres of separation between scanned blade faces.
That geometry is unsuitable for thin-sheet shearing. Keep its handles and
rebuild only the steel blades with a finite bevel and a specified face gap.
Generated assets stay in the task output cache; source assets are unchanged.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import ConvexHull
import trimesh

EDGE_X = np.array([.005, .015, .025, .045, .065, .09, .095])
BOTTOM_EDGE = np.array([-.0075, -.007, -.0067, -.0059, -.0046, -.0025, -.0005])
TOP_EDGE = np.array([.009, .008, .007, .005, .0025, -.001, -.003])


def blade_segments(label, shear_plane=.001, face_gap=.00003, thickness=.002):
    if not np.isfinite([shear_plane, face_gap, thickness]).all() or face_gap < 0 or thickness <= 0:
        raise ValueError('blade face gap and thickness must be finite and nonnegative/positive')
    edge = BOTTOM_EDGE if label == 'bottom' else TOP_EDGE
    spine = (np.array([.007, .0068, .0062, .0054, .0044, .002, -.0005]) if label == 'bottom'
             else np.array([-.006, -.0064, -.0067, -.0069, -.0069, -.005, -.003]))
    sign = 1 if label == 'bottom' else -1
    z = shear_plane+sign*face_gap/2
    result = []
    for i in range(len(EDGE_X)-1):
        vertices = np.array([[EDGE_X[k], edge[k], z] for k in (i, i+1)]
                            + [[EDGE_X[k], spine[k], z] for k in (i, i+1)]
                            + [[EDGE_X[k], spine[k], z+sign*thickness] for k in (i, i+1)])
        hull = ConvexHull(vertices)
        mesh = trimesh.Trimesh(vertices, hull.simplices, process=True)
        mesh.fix_normals()
        result.append(mesh)
    return result


def handle_part(mesh, boundary=.005):
    """Clip one original convex collision part at the blade root."""
    vertices = np.asarray(mesh.vertices)
    if vertices[:, 0].max() <= boundary:
        return mesh
    if vertices[:, 0].min() >= boundary:
        return None
    points = vertices[vertices[:, 0] <= boundary].tolist()
    for a, b in np.asarray(mesh.edges_unique):
        va, vb = vertices[a], vertices[b]
        if (va[0] <= boundary) != (vb[0] <= boundary):
            points.append(va+(vb-va)*((boundary-va[0])/(vb[0]-va[0])))
    points = np.asarray(points)
    if len(points) < 4:
        return None
    hull = ConvexHull(points)
    result = trimesh.Trimesh(points, hull.simplices, process=True)
    result.fix_normals()
    return result
