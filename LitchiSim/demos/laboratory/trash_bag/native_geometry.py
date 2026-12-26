"""Procedural bin, contents and placed film for the native Newton demo."""

import numpy as np
import trimesh

from . import shot
from .hem import R_START, SLIDE


def build_geometry():
    """Return closed collision meshes in world coordinates."""
    origin = np.asarray(shot.BIN_C)
    profile = [(0.0, -0.03), (0.107, -0.03), (0.146, 0.408), (0.147, 0.415),
               (0.146, 0.420), (0.138, 0.420), (0.137, 0.415), (0.138, 0.407),
               (0.099, shot.FLOOR - origin[2]), (0.0, shot.FLOOR - origin[2])]
    bin_mesh = trimesh.creation.revolve(profile, sections=96)
    bin_mesh.apply_translation(origin)
    meshes = {"TB_bin": bin_mesh}
    proxy = trimesh.creation.cylinder(radius=0.068, height=0.072, sections=32)
    proxy.apply_translation(origin + [0.0, 0.0, 0.099])
    meshes["TB_contents"] = proxy
    carton = trimesh.creation.box(extents=[0.065, 0.044, 0.080])
    carton.apply_transform(trimesh.transformations.euler_matrix(0.15, -0.18, 0.4))
    carton.apply_translation(origin + [-0.035, 0.012, 0.145])
    meshes["TB_contents_carton"] = carton
    for i, (x, y, z, radius) in enumerate([
        (0.038, -0.030, 0.124, 0.025), (0.025, 0.035, 0.128, 0.029),
        (-0.015, -0.051, 0.128, 0.024), (0.040, 0.008, 0.173, 0.027),
    ], 1):
        paper = trimesh.creation.icosphere(subdivisions=1, radius=radius)
        vertices = np.asarray(paper.vertices)
        paper.vertices = vertices * (1.0 + 0.09 * np.cos(np.arange(len(vertices)) * 1.8))[:, None]
        paper.apply_translation(origin + [x, y, z])
        meshes[f"TB_contents_paper_{i}"] = paper
    return {f"{name}@1:{key}": value for name, mesh in meshes.items()
            for key, value in (("v", np.asarray(mesh.vertices, np.float32)), ("t", np.asarray(mesh.faces, np.int32)))}


def placed_film(s, h):
    """A welded bottom inside the bin and an open hem draped over its rim."""
    angle = np.pi * s / shot.BAG_W
    profile = np.array([
        (0.0, 0.0, 0.086, 0.015),
        (0.09, 0.089, 0.090, 0.020),
        (0.14, 0.097, 0.097, 0.073),
        (0.465, 0.130, 0.130, 0.401),
        (0.492, 0.132, 0.132, 0.429),
        (0.513, 0.150, 0.150, 0.431),
        (0.535, 0.154, 0.154, 0.410),
        (shot.HEM_FROM, R_START, R_START, SLIDE[0][2] - shot.BIN_C[2] + shot.H_STR - shot.HEM_FROM),
        (shot.BAG_H, R_START, R_START, SLIDE[0][2] - shot.BIN_C[2] + shot.H_STR - shot.BAG_H),
    ])
    rx, ry, z = (np.interp(h, profile[:, 0], column) for column in profile[:, 1:].T)
    return np.column_stack((-rx * np.sin(angle), -ry * np.cos(angle), z)) + shot.BIN_C
