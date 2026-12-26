"""Ideal opaque cup/table ray depth for the demo's calibrated pinhole frame.

The analytic frustum omits the collision mesh's numerical SDF backing and tiny
corner rounding. Walls block liquid pixels but do not emit thermal observations.
"""
from __future__ import annotations

import numpy as np

from .task import rotation_xyzw


def _frustum_depth(origin, direction, *, z0, z1, r0, r1):
    slope = (r1-r0)/(z1-z0)
    r_at_origin = r0+slope*(origin[2]-z0)
    a = direction[:, 0]**2+direction[:, 1]**2-(slope*direction[:, 2])**2
    b = 2*(origin[0]*direction[:, 0]+origin[1]*direction[:, 1]-r_at_origin*slope*direction[:, 2])
    c = origin[0]**2+origin[1]**2-r_at_origin**2
    discriminant = b*b-4*a*c
    roots = np.full((2, len(direction)), np.inf)
    quadratic = (np.abs(a) > 1e-12) & (discriminant >= 0)
    sqrt_d = np.sqrt(np.maximum(discriminant[quadratic], 0))
    roots[0, quadratic] = (-b[quadratic]-sqrt_d)/(2*a[quadratic])
    roots[1, quadratic] = (-b[quadratic]+sqrt_d)/(2*a[quadratic])
    linear = (np.abs(a) <= 1e-12) & (np.abs(b) > 1e-12)
    roots[0, linear] = -c/b[linear]
    with np.errstate(invalid="ignore"):
        z = origin[2]+roots*direction[:, 2]
    roots[(roots <= 0) | (z < z0) | (z > z1)] = np.inf
    return roots.min(axis=0)


def _annulus_depth(origin, direction, *, z, inner_radius, outer_radius):
    depth = np.full(len(direction), np.inf)
    nonparallel = np.abs(direction[:, 2]) > 1e-12
    depth[nonparallel] = (z-origin[2])/direction[nonparallel, 2]
    with np.errstate(invalid="ignore"):
        xy = origin[:2]+depth[:, None]*direction[:, :2]
        radius2 = np.sum(xy*xy, axis=1)
    depth[(depth <= 0) | (radius2 < inner_radius**2) | (radius2 > outer_radius**2)] = np.inf
    return depth


def rigid_depth_m(camera_config, world_from_camera, cup_poses, cup_config, table_config):
    """Optical +Z depth; +inf explicitly denotes no rigid intersection."""
    c = camera_config
    rows, cols = np.meshgrid(np.arange(c.height)+.5, np.arange(c.width)+.5, indexing="ij")
    camera_rays = np.column_stack(((cols.ravel()-c.cx)/c.fx,
                                  (rows.ravel()-c.cy)/c.fy, np.ones(rows.size)))
    transform = np.asarray(world_from_camera, dtype=np.float64)
    origin_world = transform[:3, 3]
    direction_world = camera_rays @ transform[:3, :3].T
    depth = np.full(rows.size, np.inf)
    h, bottom = cup_config["height"], cup_config["bottom_thickness"]
    outer_bottom, outer_top = cup_config["radius_bottom"], cup_config["radius_top"]
    inner_bottom, inner_top = cup_config["inner_radius_bottom"], cup_config["inner_radius_top"]
    for pose in cup_poses:
        rotation = rotation_xyzw(pose[3:])
        origin = (origin_world-np.asarray(pose[:3])) @ rotation
        direction = direction_world @ rotation
        candidates = [
            _frustum_depth(origin, direction, z0=0., z1=h, r0=outer_bottom, r1=outer_top),
            _frustum_depth(origin, direction, z0=bottom, z1=h, r0=inner_bottom, r1=inner_top),
            _annulus_depth(origin, direction, z=0., inner_radius=0., outer_radius=outer_bottom),
            _annulus_depth(origin, direction, z=bottom, inner_radius=0., outer_radius=inner_bottom),
            _annulus_depth(origin, direction, z=h, inner_radius=inner_top, outer_radius=outer_top),
        ]
        depth = np.minimum(depth, np.minimum.reduce(candidates))
    if table_config.get("enabled", False):
        center, size = np.asarray(table_config["center"]), np.asarray(table_config["size"])
        low, high = center-size/2, center+size/2
        with np.errstate(divide="ignore", invalid="ignore"):
            near, far = (low-origin_world)/direction_world, (high-origin_world)/direction_world
        parallel = np.abs(direction_world) < 1e-12
        outside = np.any(parallel & ((origin_world < low) | (origin_world > high)), axis=1)
        starts = np.where(parallel, -np.inf, np.minimum(near, far)).max(axis=1)
        ends = np.where(parallel, np.inf, np.maximum(near, far)).min(axis=1)
        table_depth = np.where(starts > 0, starts, ends)
        table_depth[(ends < np.maximum(starts, 0)) | outside] = np.inf
        depth = np.minimum(depth, table_depth)
    return depth.astype(np.float32).reshape(c.height, c.width)
