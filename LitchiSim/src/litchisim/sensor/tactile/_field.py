"""Shared tactile field model and compatibility backends.

The scalar contact sensor and the dense tactile field share the same source:
world-space particle-boundary reaction impulses and application positions.
Dense fields are accumulated entirely on the solver device. A
bilinear taxel splat keeps the field piecewise differentiable with respect to
contact positions and impulses; only selection of the four neighboring taxels
is discrete.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property
import math
from typing import Any, Iterable, Literal, Mapping

import numpy as np
import warp as wp

from ...engine.contact import ParticleBoundaryContactBatch
from .contact_patch import (
    MeshContactPatchConfig, MeshCurvatureTable, ellipsoid_curvature, find_contact_faces, patch_offset,
)
from .spatial_filter import cache_taps, gather_axis


@wp.kernel
def _accumulate_particle_boundary_impulses(
    impulses: wp.array(dtype=wp.vec3),
    boundary_ids: wp.array(dtype=wp.int32),
    boundary_body_index: wp.array(dtype=wp.int32),
    body_to_sensor: wp.array(dtype=wp.int32),
    impulse_sum: wp.array(dtype=wp.vec3),
    contact_count: wp.array(dtype=wp.int32),
):
    tid = wp.tid()
    boundary_id = boundary_ids[tid]
    if boundary_id < 0 or boundary_id >= boundary_body_index.shape[0]:
        return
    body_id = boundary_body_index[boundary_id]
    if body_id < 0 or body_id >= body_to_sensor.shape[0]:
        return
    sensor_id = body_to_sensor[body_id]
    if sensor_id < 0:
        return
    wp.atomic_add(impulse_sum, sensor_id, impulses[tid])
    wp.atomic_add(contact_count, sensor_id, 1)


@wp.kernel
def _impulse_to_force(
    impulse_sum: wp.array(dtype=wp.vec3),
    inv_dt: float,
    total_force: wp.array(dtype=wp.vec3),
):
    sensor_id = wp.tid()
    total_force[sensor_id] = impulse_sum[sensor_id] * inv_dt


@wp.kernel
def _copy_body_transforms(
    sensing_bodies: wp.array(dtype=wp.int32),
    body_q: wp.array(dtype=wp.transform),
    sensing_transforms: wp.array(dtype=wp.transform),
):
    sensor_id = wp.tid()
    sensing_transforms[sensor_id] = body_q[sensing_bodies[sensor_id]]


@wp.kernel
def _splat_tactile_contacts(
    impulses_world: wp.array(dtype=wp.vec3),
    positions_world: wp.array(dtype=wp.vec3),
    boundary_ids: wp.array(dtype=wp.int32),
    boundary_body_index: wp.array(dtype=wp.int32),
    body_to_sensor: wp.array(dtype=wp.int32),
    body_q: wp.array(dtype=wp.transform),
    origins_body: wp.array(dtype=wp.vec3),
    u_axes_body: wp.array(dtype=wp.vec3),
    v_axes_body: wp.array(dtype=wp.vec3),
    normal_axes_body: wp.array(dtype=wp.vec3),
    uv_bounds: wp.array(dtype=wp.vec4),
    width: int,
    height: int,
    normal_tolerances: wp.array(dtype=wp.float32),
    min_impulses: wp.array(dtype=wp.float32),
    bidirectional_flags: wp.array(dtype=wp.int32),
    reference_points: wp.array(dtype=wp.vec3),
    reference_normals: wp.array(dtype=wp.vec3),
    valid_mask: wp.array(dtype=wp.int32),
    impulse_sum_local: wp.array(dtype=wp.vec3),
    normal_impulse_sum: wp.array(dtype=wp.float32),
    contact_weight: wp.array(dtype=wp.float32),
):
    """Bilinearly splat one solver collision node into a sensor taxel grid."""
    contact_id = wp.tid()
    boundary_id = boundary_ids[contact_id]
    if boundary_id < 0 or boundary_id >= boundary_body_index.shape[0]:
        return
    body_id = boundary_body_index[boundary_id]
    if body_id < 0 or body_id >= body_to_sensor.shape[0]:
        return
    sensor_id = body_to_sensor[body_id]
    if sensor_id < 0:
        return

    origin_body = origins_body[sensor_id]
    u_axis_body = u_axes_body[sensor_id]
    v_axis_body = v_axes_body[sensor_id]
    normal_axis_body = normal_axes_body[sensor_id]
    bounds = uv_bounds[sensor_id]
    u_min = bounds[0]
    u_max = bounds[1]
    v_min = bounds[2]
    v_max = bounds[3]
    normal_tolerance = normal_tolerances[sensor_id]
    min_impulse = min_impulses[sensor_id]
    bidirectional = bidirectional_flags[sensor_id]

    impulse_world = impulses_world[contact_id]
    if wp.length(impulse_world) <= min_impulse:
        return

    world_to_body = wp.transform_inverse(body_q[body_id])
    point_body = wp.transform_point(world_to_body, positions_world[contact_id])
    impulse_body = wp.transform_vector(world_to_body, impulse_world)
    relative = point_body - origin_body
    point_sensor = wp.vec3(
        wp.dot(relative, u_axis_body),
        wp.dot(relative, v_axis_body),
        wp.dot(relative, normal_axis_body),
    )
    impulse_sensor = wp.vec3(
        wp.dot(impulse_body, u_axis_body),
        wp.dot(impulse_body, v_axis_body),
        wp.dot(impulse_body, normal_axis_body),
    )

    pixel_u = (point_sensor[0] - u_min) * float(width - 1) / (u_max - u_min)
    pixel_v = (point_sensor[1] - v_min) * float(height - 1) / (v_max - v_min)
    if pixel_u < 0.0 or pixel_u > float(width - 1):
        return
    if pixel_v < 0.0 or pixel_v > float(height - 1):
        return

    u0 = int(wp.floor(pixel_u))
    v0 = int(wp.floor(pixel_v))
    u_fraction = pixel_u - float(u0)
    v_fraction = pixel_v - float(v0)
    taxel_count = width * height

    # Discrete neighbor membership is fixed inside each pixel cell.  The four
    # bilinear weights remain differentiable with respect to point_sensor.
    for dv in range(2):
        row = v0 + dv
        if row >= height:
            row = height - 1
        weight_v = 1.0 - v_fraction
        if dv == 1:
            weight_v = v_fraction
        for du in range(2):
            col = u0 + du
            if col >= width:
                col = width - 1
            weight_u = 1.0 - u_fraction
            if du == 1:
                weight_u = u_fraction
            weight = weight_u * weight_v
            if weight <= 0.0:
                continue

            reference_id = sensor_id * taxel_count + row * width + col
            if valid_mask[reference_id] == 0:
                continue
            normal = reference_normals[reference_id]
            normal_distance = wp.abs(
                wp.dot(point_sensor - reference_points[reference_id], normal)
            )
            if normal_distance > normal_tolerance:
                continue

            normal_impulse = wp.dot(impulse_sensor, normal)
            if bidirectional != 0:
                normal_impulse = wp.abs(normal_impulse)
            else:
                normal_impulse = wp.max(0.0, normal_impulse)

            output_id = reference_id
            wp.atomic_add(
                impulse_sum_local,
                output_id,
                weight * impulse_sensor,
            )
            wp.atomic_add(
                normal_impulse_sum,
                output_id,
                weight * normal_impulse,
            )
            wp.atomic_add(contact_weight, output_id, weight)


@wp.kernel
def _splat_rigid_tactile_contacts(
    num_contacts: wp.array(dtype=wp.int32),
    contact_shape0: wp.array(dtype=wp.int32),
    contact_shape1: wp.array(dtype=wp.int32),
    contact_point0_body: wp.array(dtype=wp.vec3),
    contact_point1_body: wp.array(dtype=wp.vec3),
    contact_force: wp.array(dtype=wp.spatial_vector),
    shape_body: wp.array(dtype=wp.int32),
    body_to_sensor: wp.array(dtype=wp.int32),
    counterpart_body_mask: wp.array(dtype=wp.int32),
    body_q: wp.array(dtype=wp.transform),
    sample_dt: float,
    origins_body: wp.array(dtype=wp.vec3),
    u_axes_body: wp.array(dtype=wp.vec3),
    v_axes_body: wp.array(dtype=wp.vec3),
    normal_axes_body: wp.array(dtype=wp.vec3),
    uv_bounds: wp.array(dtype=wp.vec4),
    width: int,
    height: int,
    normal_tolerances: wp.array(dtype=wp.float32),
    min_impulses: wp.array(dtype=wp.float32),
    bidirectional_flags: wp.array(dtype=wp.int32),
    reference_points: wp.array(dtype=wp.vec3),
    reference_normals: wp.array(dtype=wp.vec3),
    valid_mask: wp.array(dtype=wp.int32),
    shape_type: wp.array(dtype=wp.int32),
    shape_scale: wp.array(dtype=wp.vec3),
    shape_transform: wp.array(dtype=wp.transform),
    primitive_ids: wp.vec4i,
    samples: wp.array(dtype=wp.vec2),
    sample_count: int,
    patch_params: wp.array(dtype=wp.vec3),
    contact_faces: wp.array(dtype=wp.vec2i),
    has_meshes: int,
    curvatures: wp.array(dtype=wp.vec2),
    principal_axes: wp.array(dtype=wp.vec3),
    impulse_sum_world: wp.array(dtype=wp.vec3),
    contact_count: wp.array(dtype=wp.int32),
    impulse_sum_local: wp.array(dtype=wp.vec3),
    normal_impulse_sum: wp.array(dtype=wp.float32),
    contact_weight: wp.array(dtype=wp.float32),
):
    """Project Newton rigid contacts into the same dense tactile field."""
    contact_id, sample_id = wp.tid()
    if contact_id >= num_contacts[0]:
        return

    shape0 = contact_shape0[contact_id]
    shape1 = contact_shape1[contact_id]
    if shape0 < 0 or shape1 < 0:
        return
    body0 = shape_body[shape0]
    body1 = shape_body[shape1]

    sensor_id = -1
    sensor_body = -1
    point_body = wp.vec3(0.0, 0.0, 0.0)
    force_world = wp.spatial_top(contact_force[contact_id])
    other_shape = shape1
    other_side = 1
    other_point = contact_point1_body[contact_id]

    sensor0 = -1
    if body0 >= 0 and body0 < body_to_sensor.shape[0]:
        sensor0 = body_to_sensor[body0]
    sensor1 = -1
    if body1 >= 0 and body1 < body_to_sensor.shape[0]:
        sensor1 = body_to_sensor[body1]

    counterpart1 = 0
    if body1 >= 0 and body1 < counterpart_body_mask.shape[0]:
        counterpart1 = counterpart_body_mask[body1]
    counterpart0 = 0
    if body0 >= 0 and body0 < counterpart_body_mask.shape[0]:
        counterpart0 = counterpart_body_mask[body0]

    if sensor0 >= 0 and counterpart1 != 0:
        sensor_id = sensor0
        sensor_body = body0
        point_body = contact_point0_body[contact_id]
    elif sensor1 >= 0 and counterpart0 != 0:
        sensor_id = sensor1
        sensor_body = body1
        point_body = contact_point1_body[contact_id]
        force_world = -force_world
        other_shape = shape0
        other_side = 0
        other_point = contact_point0_body[contact_id]
    else:
        return

    origin_body = origins_body[sensor_id]
    u_axis_body = u_axes_body[sensor_id]
    v_axis_body = v_axes_body[sensor_id]
    normal_axis_body = normal_axes_body[sensor_id]
    bounds = uv_bounds[sensor_id]
    u_min = bounds[0]
    u_max = bounds[1]
    v_min = bounds[2]
    v_max = bounds[3]
    normal_tolerance = normal_tolerances[sensor_id]
    min_impulse = min_impulses[sensor_id]
    bidirectional = bidirectional_flags[sensor_id]

    impulse_world = sample_dt * force_world
    if sample_id == 0:
        wp.atomic_add(impulse_sum_world, sensor_id, impulse_world)
        wp.atomic_add(contact_count, sensor_id, 1)
    if wp.length(impulse_world) <= min_impulse:
        return

    world_to_body = wp.transform_inverse(body_q[sensor_body])
    force_body = wp.transform_vector(world_to_body, force_world)
    relative = point_body - origin_body
    point_sensor = wp.vec3(
        wp.dot(relative, u_axis_body),
        wp.dot(relative, v_axis_body),
        wp.dot(relative, normal_axis_body),
    )
    force_sensor = wp.vec3(
        wp.dot(force_body, u_axis_body),
        wp.dot(force_body, v_axis_body),
        wp.dot(force_body, normal_axis_body),
    )

    pixel_u = (point_sensor[0] - u_min) * float(width - 1) / (u_max - u_min)
    pixel_v = (point_sensor[1] - v_min) * float(height - 1) / (v_max - v_min)
    taxel_count = width * height
    base = sensor_id * taxel_count
    fraction = float(1.0)
    if sample_count > 1:
        kind = shape_type[other_shape]
        scale = shape_scale[other_shape]
        rel = shape_transform[other_shape]
        shape_point = wp.transform_point(wp.transform_inverse(rel), other_point)
        # A cylinder's end face/rim has different principal curvatures.
        barrel = ((kind == primitive_ids[1] or kind == primitive_ids[2])
                  and wp.abs(shape_point[2]) < scale[1] - 1.0e-6)
        nearest_u = wp.clamp(int(wp.floor(pixel_u + 0.5)), 0, width - 1)
        nearest_v = wp.clamp(int(wp.floor(pixel_v + 0.5)), 0, height - 1)
        normal = reference_normals[base + nearest_v * width + nearest_u]
        load = wp.dot(force_sensor, normal)
        if bidirectional != 0:
            load = wp.abs(load)
        if load > 0.0:
            # Inverse principal radii in 1/m. A flat surface has zero curvature.
            curvature = wp.vec2(0.0, 0.0)
            shape_axis = wp.vec3(0.0, 0.0, 1.0)
            if barrel and scale[0] > 0.0:
                curvature = wp.vec2(0.0, 1.0 / scale[0])
            elif (kind == primitive_ids[0] or kind == primitive_ids[1]) and scale[0] > 0.0:
                curvature = wp.vec2(1.0 / scale[0])
            elif kind == primitive_ids[3] and wp.min(scale[0], wp.min(scale[1], scale[2])) > 0.0:
                curvature, shape_axis = ellipsoid_curvature(shape_point, scale)
            elif has_meshes != 0:
                face = contact_faces[contact_id][other_side]
                if face >= 0:
                    curvature = curvatures[face]
                    shape_axis = principal_axes[face]
            object_pose = wp.transform_multiply(body_q[shape_body[other_shape]], rel)
            axis_body = wp.transform_vector(world_to_body, wp.transform_vector(object_pose, shape_axis))
            axis = wp.vec3(wp.dot(axis_body, u_axis_body), wp.dot(axis_body, v_axis_body),
                           wp.dot(axis_body, normal_axis_body))
            params = patch_params[sensor_id]
            point_sensor += patch_offset(samples[sample_id], normal, axis, curvature, load,
                                         params[0], params[1], params[2])
            pixel_u = (point_sensor[0] - u_min) * float(width - 1) / (u_max - u_min)
            pixel_v = (point_sensor[1] - v_min) * float(height - 1) / (v_max - v_min)
            fraction = 1.0 / float(sample_count)
        elif sample_id != 0:
            return
    if pixel_u < 0.0 or pixel_u > float(width - 1):
        return
    if pixel_v < 0.0 or pixel_v > float(height - 1):
        return

    u0 = int(wp.floor(pixel_u))
    v0 = int(wp.floor(pixel_v))
    u_fraction = pixel_u - float(u0)
    v_fraction = pixel_v - float(v0)

    for dv in range(2):
        row = v0 + dv
        if row >= height:
            row = height - 1
        weight_v = 1.0 - v_fraction
        if dv == 1:
            weight_v = v_fraction
        for du in range(2):
            col = u0 + du
            if col >= width:
                col = width - 1
            weight_u = 1.0 - u_fraction
            if du == 1:
                weight_u = u_fraction
            weight = weight_u * weight_v * fraction
            if weight <= 0.0:
                continue

            reference_id = base + row * width + col
            if valid_mask[reference_id] == 0:
                continue
            normal = reference_normals[reference_id]
            normal_distance = wp.abs(
                wp.dot(point_sensor - reference_points[reference_id], normal)
            )
            if normal_distance > normal_tolerance:
                continue

            normal_force = wp.dot(force_sensor, normal)
            if bidirectional != 0:
                normal_force = wp.abs(normal_force)
            else:
                normal_force = wp.max(0.0, normal_force)

            output_id = reference_id
            wp.atomic_add(
                impulse_sum_local,
                output_id,
                weight * sample_dt * force_sensor,
            )
            wp.atomic_add(
                normal_impulse_sum,
                output_id,
                weight * sample_dt * normal_force,
            )
            wp.atomic_add(contact_weight, output_id, weight)


@wp.kernel
def _sum_rigid_tactile_gaussian_weights(
    num_contacts: wp.array(dtype=wp.int32),
    contact_shape0: wp.array(dtype=wp.int32),
    contact_shape1: wp.array(dtype=wp.int32),
    contact_point0_body: wp.array(dtype=wp.vec3),
    contact_point1_body: wp.array(dtype=wp.vec3),
    contact_force: wp.array(dtype=wp.spatial_vector),
    shape_body: wp.array(dtype=wp.int32),
    body_to_sensor: wp.array(dtype=wp.int32),
    counterpart_body_mask: wp.array(dtype=wp.int32),
    sample_dt: float,
    origin_body: wp.vec3,
    u_axis_body: wp.vec3,
    v_axis_body: wp.vec3,
    u_min: float,
    u_max: float,
    v_min: float,
    v_max: float,
    width: int,
    height: int,
    normal_tolerance: float,
    min_impulse: float,
    spread_sigma: float,
    spread_radius: float,
    spread_u_radius_pixels: int,
    spread_v_radius_pixels: int,
    reference_points: wp.array(dtype=wp.vec3),
    reference_normals: wp.array(dtype=wp.vec3),
    valid_mask: wp.array(dtype=wp.int32),
    weight_sum: wp.array(dtype=wp.float32),
):
    """Accumulate an exact discrete normalization for each contact patch."""
    contact_id, offset_v_index, offset_u_index = wp.tid()
    if contact_id >= num_contacts[0]:
        return

    shape0 = contact_shape0[contact_id]
    shape1 = contact_shape1[contact_id]
    if shape0 < 0 or shape1 < 0:
        return
    body0 = shape_body[shape0]
    body1 = shape_body[shape1]
    sensor0 = -1
    if body0 >= 0 and body0 < body_to_sensor.shape[0]:
        sensor0 = body_to_sensor[body0]
    sensor1 = -1
    if body1 >= 0 and body1 < body_to_sensor.shape[0]:
        sensor1 = body_to_sensor[body1]
    counterpart1 = 0
    if body1 >= 0 and body1 < counterpart_body_mask.shape[0]:
        counterpart1 = counterpart_body_mask[body1]
    counterpart0 = 0
    if body0 >= 0 and body0 < counterpart_body_mask.shape[0]:
        counterpart0 = counterpart_body_mask[body0]

    point_body = wp.vec3(0.0, 0.0, 0.0)
    if sensor0 >= 0 and counterpart1 != 0:
        point_body = contact_point0_body[contact_id]
    elif sensor1 >= 0 and counterpart0 != 0:
        point_body = contact_point1_body[contact_id]
    else:
        return

    impulse_world = sample_dt * wp.spatial_top(contact_force[contact_id])
    if wp.length(impulse_world) <= min_impulse:
        return
    relative = point_body - origin_body
    point_sensor = wp.vec3(
        wp.dot(relative, u_axis_body),
        wp.dot(relative, v_axis_body),
        wp.dot(relative, wp.cross(u_axis_body, v_axis_body)),
    )
    pixel_u = (point_sensor[0] - u_min) * float(width - 1) / (u_max - u_min)
    pixel_v = (point_sensor[1] - v_min) * float(height - 1) / (v_max - v_min)
    center_u = int(wp.floor(pixel_u + 0.5))
    center_v = int(wp.floor(pixel_v + 0.5))
    col = center_u + offset_u_index - spread_u_radius_pixels
    row = center_v + offset_v_index - spread_v_radius_pixels
    if col < 0 or col >= width or row < 0 or row >= height:
        return

    reference_id = row * width + col
    if valid_mask[reference_id] == 0:
        return
    reference_point = reference_points[reference_id]
    normal = reference_normals[reference_id]
    if wp.abs(wp.dot(point_sensor - reference_point, normal)) > normal_tolerance:
        return
    delta_u = point_sensor[0] - reference_point[0]
    delta_v = point_sensor[1] - reference_point[1]
    tangent_distance_sq = delta_u * delta_u + delta_v * delta_v
    if tangent_distance_sq > spread_radius * spread_radius:
        return
    weight = wp.exp(
        -0.5 * tangent_distance_sq / (spread_sigma * spread_sigma)
    )
    wp.atomic_add(weight_sum, contact_id, weight)


@wp.kernel
def _splat_rigid_tactile_gaussian(
    num_contacts: wp.array(dtype=wp.int32),
    contact_shape0: wp.array(dtype=wp.int32),
    contact_shape1: wp.array(dtype=wp.int32),
    contact_point0_body: wp.array(dtype=wp.vec3),
    contact_point1_body: wp.array(dtype=wp.vec3),
    contact_force: wp.array(dtype=wp.spatial_vector),
    shape_body: wp.array(dtype=wp.int32),
    body_to_sensor: wp.array(dtype=wp.int32),
    counterpart_body_mask: wp.array(dtype=wp.int32),
    body_q: wp.array(dtype=wp.transform),
    sample_dt: float,
    origin_body: wp.vec3,
    u_axis_body: wp.vec3,
    v_axis_body: wp.vec3,
    normal_axis_body: wp.vec3,
    u_min: float,
    u_max: float,
    v_min: float,
    v_max: float,
    width: int,
    height: int,
    normal_tolerance: float,
    min_impulse: float,
    bidirectional: int,
    spread_sigma: float,
    spread_radius: float,
    spread_u_radius_pixels: int,
    spread_v_radius_pixels: int,
    reference_points: wp.array(dtype=wp.vec3),
    reference_normals: wp.array(dtype=wp.vec3),
    valid_mask: wp.array(dtype=wp.int32),
    weight_sum: wp.array(dtype=wp.float32),
    impulse_sum_world: wp.array(dtype=wp.vec3),
    contact_count: wp.array(dtype=wp.int32),
    impulse_sum_local: wp.array(dtype=wp.vec3),
    normal_impulse_sum: wp.array(dtype=wp.float32),
    contact_weight: wp.array(dtype=wp.float32),
):
    """Rasterize one differentiable Gaussian taxel contribution per thread."""
    contact_id, offset_v_index, offset_u_index = wp.tid()
    if contact_id >= num_contacts[0]:
        return

    shape0 = contact_shape0[contact_id]
    shape1 = contact_shape1[contact_id]
    if shape0 < 0 or shape1 < 0:
        return
    body0 = shape_body[shape0]
    body1 = shape_body[shape1]
    sensor0 = -1
    if body0 >= 0 and body0 < body_to_sensor.shape[0]:
        sensor0 = body_to_sensor[body0]
    sensor1 = -1
    if body1 >= 0 and body1 < body_to_sensor.shape[0]:
        sensor1 = body_to_sensor[body1]
    counterpart1 = 0
    if body1 >= 0 and body1 < counterpart_body_mask.shape[0]:
        counterpart1 = counterpart_body_mask[body1]
    counterpart0 = 0
    if body0 >= 0 and body0 < counterpart_body_mask.shape[0]:
        counterpart0 = counterpart_body_mask[body0]

    sensor_id = -1
    sensor_body = -1
    point_body = wp.vec3(0.0, 0.0, 0.0)
    force_world = wp.spatial_top(contact_force[contact_id])
    if sensor0 >= 0 and counterpart1 != 0:
        sensor_id = sensor0
        sensor_body = body0
        point_body = contact_point0_body[contact_id]
    elif sensor1 >= 0 and counterpart0 != 0:
        sensor_id = sensor1
        sensor_body = body1
        point_body = contact_point1_body[contact_id]
        force_world = -force_world
    else:
        return

    impulse_world = sample_dt * force_world
    # Exactly one thread per contact maintains the aggregate sensor API.
    if offset_u_index == 0 and offset_v_index == 0:
        wp.atomic_add(impulse_sum_world, sensor_id, impulse_world)
        wp.atomic_add(contact_count, sensor_id, 1)
    if wp.length(impulse_world) <= min_impulse or weight_sum[contact_id] <= 0.0:
        return

    world_to_body = wp.transform_inverse(body_q[sensor_body])
    force_body = wp.transform_vector(world_to_body, force_world)
    relative = point_body - origin_body
    point_sensor = wp.vec3(
        wp.dot(relative, u_axis_body),
        wp.dot(relative, v_axis_body),
        wp.dot(relative, normal_axis_body),
    )
    force_sensor = wp.vec3(
        wp.dot(force_body, u_axis_body),
        wp.dot(force_body, v_axis_body),
        wp.dot(force_body, normal_axis_body),
    )
    pixel_u = (point_sensor[0] - u_min) * float(width - 1) / (u_max - u_min)
    pixel_v = (point_sensor[1] - v_min) * float(height - 1) / (v_max - v_min)
    center_u = int(wp.floor(pixel_u + 0.5))
    center_v = int(wp.floor(pixel_v + 0.5))
    col = center_u + offset_u_index - spread_u_radius_pixels
    row = center_v + offset_v_index - spread_v_radius_pixels
    if col < 0 or col >= width or row < 0 or row >= height:
        return

    reference_id = row * width + col
    if valid_mask[reference_id] == 0:
        return
    reference_point = reference_points[reference_id]
    normal = reference_normals[reference_id]
    if wp.abs(wp.dot(point_sensor - reference_point, normal)) > normal_tolerance:
        return
    delta_u = point_sensor[0] - reference_point[0]
    delta_v = point_sensor[1] - reference_point[1]
    tangent_distance_sq = delta_u * delta_u + delta_v * delta_v
    if tangent_distance_sq > spread_radius * spread_radius:
        return
    weight = wp.exp(
        -0.5 * tangent_distance_sq / (spread_sigma * spread_sigma)
    ) / weight_sum[contact_id]
    normal_force = wp.dot(force_sensor, normal)
    if bidirectional != 0:
        normal_force = wp.abs(normal_force)
    else:
        normal_force = wp.max(0.0, normal_force)

    output_id = sensor_id * width * height + reference_id
    wp.atomic_add(
        impulse_sum_local,
        output_id,
        weight * sample_dt * force_sensor,
    )
    wp.atomic_add(
        normal_impulse_sum,
        output_id,
        weight * sample_dt * normal_force,
    )
    wp.atomic_add(contact_weight, output_id, weight)


@wp.kernel
def _finalize_tactile_traction(
    impulse_sum_local: wp.array(dtype=wp.vec3),
    normal_impulse_sum: wp.array(dtype=wp.float32),
    reference_normals: wp.array(dtype=wp.vec3),
    taxel_area: wp.array(dtype=wp.float32),
    inv_dt: float,
    force_grid: wp.array(dtype=wp.vec3),
    normal_force_grid: wp.array(dtype=wp.float32),
    shear_force_grid: wp.array(dtype=wp.vec3),
    pressure_grid: wp.array(dtype=wp.float32),
):
    output_id = wp.tid()
    normal = reference_normals[output_id]
    force = impulse_sum_local[output_id] * inv_dt
    normal_force = normal_impulse_sum[output_id] * inv_dt
    pressure = normal_force / taxel_area[output_id]

    force_grid[output_id] = force
    normal_force_grid[output_id] = normal_force
    shear_force_grid[output_id] = force - wp.dot(force, normal) * normal
    pressure_grid[output_id] = pressure


@wp.kernel
def _filter_elastomer_u(
    pressure_grid: wp.array(dtype=wp.float32),
    shear_force_grid: wp.array(dtype=wp.vec3),
    taxel_area: wp.array(dtype=wp.float32),
    valid_mask: wp.array(dtype=wp.int32),
    width: int,
    height: int,
    spatial_response_sigma_m: wp.array(dtype=wp.float32),
    u_pixels_per_m: wp.array(dtype=wp.float32),
    radius_u_pixels: wp.array(dtype=wp.int32),
    launch_radius_u_pixels: int,
    pressure_sum_u: wp.array(dtype=wp.float32),
    shear_traction_sum_u: wp.array(dtype=wp.vec3),
    weight_sum_u: wp.array(dtype=wp.float32),
):
    source_id, offset_index = wp.tid()
    taxel_count = width * height
    sensor_id = source_id // taxel_count
    local_id = source_id - sensor_id * taxel_count
    row = local_id // width
    col = local_id - row * width
    radius = radius_u_pixels[sensor_id]
    offset = offset_index - launch_radius_u_pixels
    if wp.abs(offset) > radius or valid_mask[source_id] == 0:
        return
    destination_col = col + offset
    if destination_col < 0 or destination_col >= width:
        return
    destination_id = sensor_id * taxel_count + row * width + destination_col
    if valid_mask[destination_id] == 0:
        return
    weight = float(1.0)
    if radius > 0:
        sigma = spatial_response_sigma_m[sensor_id] * u_pixels_per_m[sensor_id]
        scaled = float(offset) / sigma
        weight = wp.exp(-0.5 * scaled * scaled)
    wp.atomic_add(
        pressure_sum_u,
        destination_id,
        weight * pressure_grid[source_id],
    )
    wp.atomic_add(
        shear_traction_sum_u,
        destination_id,
        weight * shear_force_grid[source_id] / taxel_area[source_id],
    )
    wp.atomic_add(weight_sum_u, destination_id, weight)


@wp.kernel
def _filter_elastomer_v(
    pressure_sum_u: wp.array(dtype=wp.float32),
    shear_traction_sum_u: wp.array(dtype=wp.vec3),
    weight_sum_u: wp.array(dtype=wp.float32),
    valid_mask: wp.array(dtype=wp.int32),
    width: int,
    height: int,
    spatial_response_sigma_m: wp.array(dtype=wp.float32),
    v_pixels_per_m: wp.array(dtype=wp.float32),
    radius_v_pixels: wp.array(dtype=wp.int32),
    launch_radius_v_pixels: int,
    pressure_response_sum: wp.array(dtype=wp.float32),
    shear_traction_response_sum: wp.array(dtype=wp.vec3),
    response_weight_sum: wp.array(dtype=wp.float32),
):
    source_id, offset_index = wp.tid()
    taxel_count = width * height
    sensor_id = source_id // taxel_count
    local_id = source_id - sensor_id * taxel_count
    row = local_id // width
    col = local_id - row * width
    radius = radius_v_pixels[sensor_id]
    offset = offset_index - launch_radius_v_pixels
    if wp.abs(offset) > radius or valid_mask[source_id] == 0:
        return
    destination_row = row + offset
    if destination_row < 0 or destination_row >= height:
        return
    destination_id = sensor_id * taxel_count + destination_row * width + col
    if valid_mask[destination_id] == 0:
        return
    weight = float(1.0)
    if radius > 0:
        sigma = spatial_response_sigma_m[sensor_id] * v_pixels_per_m[sensor_id]
        scaled = float(offset) / sigma
        weight = wp.exp(-0.5 * scaled * scaled)
    wp.atomic_add(
        pressure_response_sum,
        destination_id,
        weight * pressure_sum_u[source_id],
    )
    wp.atomic_add(
        shear_traction_response_sum,
        destination_id,
        weight * shear_traction_sum_u[source_id],
    )
    wp.atomic_add(
        response_weight_sum,
        destination_id,
        weight * weight_sum_u[source_id],
    )


@wp.kernel
def _finalize_elastomer_response(
    pressure_response_sum: wp.array(dtype=wp.float32),
    shear_traction_response_sum: wp.array(dtype=wp.vec3),
    response_weight_sum: wp.array(dtype=wp.float32),
    reference_points: wp.array(dtype=wp.vec3),
    reference_normals: wp.array(dtype=wp.vec3),
    deformation_directions: wp.array(dtype=wp.vec3),
    reference_image: wp.array(dtype=wp.float32),
    valid_mask: wp.array(dtype=wp.int32),
    taxel_count: int,
    normal_stiffness_pa_per_m: wp.array(dtype=wp.float32),
    shear_stiffness_pa_per_m: wp.array(dtype=wp.float32),
    depth_per_level_m: wp.array(dtype=wp.float32),
    readout_gamma: wp.array(dtype=wp.float32),
    max_depth_m: wp.array(dtype=wp.float32),
    deformation_sign: wp.array(dtype=wp.float32),
    contact_depth_grid: wp.array(dtype=wp.float32),
    shear_displacement_grid: wp.array(dtype=wp.vec3),
    marker_displacement_grid: wp.array(dtype=wp.vec3),
    contact_signal_grid: wp.array(dtype=wp.float32),
    raw_signal_grid: wp.array(dtype=wp.float32),
    points_grid: wp.array(dtype=wp.vec3),
):
    output_id = wp.tid()
    sensor_id = output_id // taxel_count
    if valid_mask[output_id] == 0:
        contact_depth_grid[output_id] = 0.0
        shear_displacement_grid[output_id] = wp.vec3(0.0, 0.0, 0.0)
        marker_displacement_grid[output_id] = wp.vec3(0.0, 0.0, 0.0)
        contact_signal_grid[output_id] = 0.0
        raw_signal_grid[output_id] = reference_image[output_id]
        points_grid[output_id] = reference_points[output_id]
        return

    pressure_sum = float(0.0)
    shear_sum = wp.vec3(0.0, 0.0, 0.0)
    weight_sum = response_weight_sum[output_id]
    pressure_sum = pressure_response_sum[output_id]
    shear_sum = shear_traction_response_sum[output_id]

    pressure = float(0.0)
    shear_traction = wp.vec3(0.0, 0.0, 0.0)
    if weight_sum > 0.0:
        pressure = pressure_sum / weight_sum
        shear_traction = shear_sum / weight_sum

    normal = reference_normals[output_id]
    shear_traction = shear_traction - wp.dot(shear_traction, normal) * normal
    depth = pressure / normal_stiffness_pa_per_m[sensor_id]
    depth = wp.min(max_depth_m[sensor_id], wp.max(0.0, depth))
    shear_displacement = (
        shear_traction / shear_stiffness_pa_per_m[sensor_id]
    )
    shear_length = wp.length(shear_displacement)
    if shear_length > max_depth_m[sensor_id]:
        shear_displacement *= max_depth_m[sensor_id] / shear_length

    sign = deformation_sign[sensor_id]
    displacement = sign * (
        depth * deformation_directions[output_id] + shear_displacement
    )
    contact_depth_grid[output_id] = depth
    shear_displacement_grid[output_id] = sign * shear_displacement
    marker_displacement_grid[output_id] = displacement
    linear_signal = wp.max(0.0, depth / depth_per_level_m[sensor_id])
    signal = float(0.0)
    if linear_signal > 0.0:
        normalized_signal = linear_signal / 255.0
        signal = 255.0 * wp.pow(normalized_signal, readout_gamma[sensor_id])
    signal = wp.min(255.0, wp.max(0.0, signal))
    contact_signal_grid[output_id] = signal
    raw_signal_grid[output_id] = wp.min(
        255.0,
        wp.max(0.0, reference_image[output_id] - signal),
    )
    points_grid[output_id] = reference_points[output_id] + displacement


def _pixel_surface_areas(points: np.ndarray) -> np.ndarray:
    """Approximate the surface area represented by every regular-grid point."""
    top_left = points[:-1, :-1]
    top_right = points[:-1, 1:]
    bottom_left = points[1:, :-1]
    bottom_right = points[1:, 1:]
    triangle_a = 0.5 * np.linalg.norm(
        np.cross(top_right - top_left, bottom_left - top_left), axis=-1
    )
    triangle_b = 0.5 * np.linalg.norm(
        np.cross(bottom_right - top_right, bottom_left - top_right), axis=-1
    )
    quad_area = triangle_a + triangle_b
    areas = np.zeros(points.shape[:2], dtype=np.float32)
    share = quad_area.astype(np.float32) / 4.0
    areas[:-1, :-1] += share
    areas[:-1, 1:] += share
    areas[1:, :-1] += share
    areas[1:, 1:] += share
    return areas


def _surface_normals(points: np.ndarray) -> np.ndarray:
    """Estimate consistently oriented normals for a regular reference grid."""
    derivative_u = np.gradient(points, axis=1)
    derivative_v = np.gradient(points, axis=0)
    normals = np.cross(derivative_u, derivative_v)
    lengths = np.linalg.norm(normals, axis=-1, keepdims=True)
    normals = normals / np.maximum(lengths, 1.0e-12)
    if float(np.nanmean(normals[..., 2])) < 0.0:
        normals = -normals
    return normals.astype(np.float32)


@dataclass(frozen=True)
class TactileGridConfig:
    """Geometry and observation model for a regular tactile taxel array.

    The grid lives in a sensor frame rigidly attached to every sensing body.
    ``u_axis_local``/``v_axis_local``/``normal_axis_local`` express that frame
    in body-local coordinates.  Reference points are expressed in the sensor
    frame and indexed ``(height, width, xyz)``.

    Contact traction is kept separate from the elastomer response. The former
    preserves the solver reaction force; the latter applies a separable spatial
    compliance kernel before converting pressure and shear traction into marker
    displacement. Setting both ``spatial_response_*`` values to zero recovers a
    local Winkler foundation. Stiffness values remain calibratable observation
    parameters rather than pretending solver penetration equals elastomer depth.
    For a calibrated optical finger, pass its curved reference points and
    surface normals plus the camera rays as ``deformation_directions_sensor``.
    ``reference_image_gray`` supplies the unloaded optical appearance; the
    default is an ideal uniform-white reference.
    """

    width: int = 320
    height: int = 240
    uv_bounds_m: tuple[float, float, float, float] = (
        -0.0072,
        0.0072,
        -0.0072,
        0.0072,
    )
    origin_local_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    u_axis_local: tuple[float, float, float] = (1.0, 0.0, 0.0)
    v_axis_local: tuple[float, float, float] = (0.0, 1.0, 0.0)
    normal_axis_local: tuple[float, float, float] = (0.0, 0.0, 1.0)
    normal_tolerance_m: float = 0.02
    min_impulse_Ns: float = 0.0
    bidirectional: bool = False
    contact_spread_sigma_m: float = 0.0
    contact_spread_radius_m: float = 0.0
    spatial_response_sigma_m: float = 1.0e-3
    spatial_response_radius_m: float = 3.0e-3
    normal_stiffness_pa_per_m: float = 2.0e8
    shear_stiffness_pa_per_m: float = 8.0e7
    depth_per_level_m: float = 3.0e-5
    readout_gamma: float = 1.0
    latency_s: float = 0.0
    rise_time_constant_s: float = 0.0
    fall_time_constant_s: float = 0.0
    max_depth_m: float = 0.00765
    deformation_sign: float = -1.0
    contact_level: int = 5
    requires_grad: bool = True
    reference_points_sensor_m: np.ndarray | None = field(
        default=None,
        repr=False,
        compare=False,
    )
    reference_normals_sensor: np.ndarray | None = field(
        default=None,
        repr=False,
        compare=False,
    )
    deformation_directions_sensor: np.ndarray | None = field(
        default=None,
        repr=False,
        compare=False,
    )
    reference_image_gray: np.ndarray | None = field(
        default=None,
        repr=False,
        compare=False,
    )
    valid_mask: np.ndarray | None = field(
        default=None,
        repr=False,
        compare=False,
    )

    rigid_contact_model: Literal["auto", "load_curvature", "point"] = "auto"
    contact_patch: MeshContactPatchConfig = field(default_factory=MeshContactPatchConfig)

    def __post_init__(self) -> None:
        if self.rigid_contact_model not in {"auto", "load_curvature", "point"}:
            raise ValueError("unknown rigid_contact_model")
        if self.rigid_contact_model != "auto" and self.contact_spread_sigma_m > 0:
            raise ValueError("explicit point or load_curvature mode requires zero fixed contact spread")
        if isinstance(self.contact_patch, Mapping):
            object.__setattr__(self, "contact_patch", MeshContactPatchConfig(**self.contact_patch))
        if not isinstance(self.contact_patch, MeshContactPatchConfig):
            raise TypeError("contact_patch must contain mesh contact patch parameters")
        if self.width < 2 or self.height < 2:
            raise ValueError("tactile grid width and height must be at least 2")
        values = (
            self.normal_tolerance_m,
            self.normal_stiffness_pa_per_m,
            self.shear_stiffness_pa_per_m,
            self.depth_per_level_m,
            self.readout_gamma,
            self.max_depth_m,
        )
        if not all(
            math.isfinite(float(value)) and float(value) > 0.0
            for value in values
        ):
            raise ValueError("tactile grid metric scales must be positive and finite")
        if not math.isfinite(self.min_impulse_Ns) or self.min_impulse_Ns < 0.0:
            raise ValueError("tactile min_impulse_Ns must be finite and nonnegative")
        for name in (
            "latency_s",
            "rise_time_constant_s",
            "fall_time_constant_s",
        ):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"tactile {name} must be finite and nonnegative")
        spread_sigma = float(self.contact_spread_sigma_m)
        spread_radius = float(self.contact_spread_radius_m)
        if not math.isfinite(spread_sigma) or spread_sigma < 0.0:
            raise ValueError(
                "tactile contact_spread_sigma_m must be finite and nonnegative"
            )
        if not math.isfinite(spread_radius) or spread_radius < 0.0:
            raise ValueError(
                "tactile contact_spread_radius_m must be finite and nonnegative"
            )
        if (spread_sigma == 0.0) != (spread_radius == 0.0):
            raise ValueError(
                "tactile contact spread sigma and radius must both be zero or positive"
            )
        if spread_sigma > 0.0 and spread_radius < spread_sigma:
            raise ValueError(
                "tactile contact_spread_radius_m must be at least the spread sigma"
            )
        response_sigma = float(self.spatial_response_sigma_m)
        response_radius = float(self.spatial_response_radius_m)
        if not math.isfinite(response_sigma) or response_sigma < 0.0:
            raise ValueError(
                "tactile spatial_response_sigma_m must be finite and nonnegative"
            )
        if not math.isfinite(response_radius) or response_radius < 0.0:
            raise ValueError(
                "tactile spatial_response_radius_m must be finite and nonnegative"
            )
        if (response_sigma == 0.0) != (response_radius == 0.0):
            raise ValueError(
                "tactile spatial response sigma and radius must both be zero "
                "or positive"
            )
        if response_sigma > 0.0 and response_radius < response_sigma:
            raise ValueError(
                "tactile spatial_response_radius_m must be at least the sigma"
            )
        if self.deformation_sign not in (-1.0, 1.0):
            raise ValueError("tactile deformation_sign must be -1 or +1")
        if self.contact_level < 0 or self.contact_level > 255:
            raise ValueError("tactile contact_level must lie in [0, 255]")

        u_min, u_max, v_min, v_max = (float(v) for v in self.uv_bounds_m)
        if not all(math.isfinite(v) for v in (u_min, u_max, v_min, v_max)):
            raise ValueError("tactile uv_bounds_m values must be finite")
        if u_max <= u_min or v_max <= v_min:
            raise ValueError("tactile uv_bounds_m maxima must exceed minima")

        axes = []
        for name in ("u_axis_local", "v_axis_local", "normal_axis_local"):
            axis = np.asarray(getattr(self, name), dtype=np.float64).reshape(3)
            length = float(np.linalg.norm(axis))
            if not np.isfinite(axis).all() or length <= 1.0e-12:
                raise ValueError(f"tactile {name} must be finite and nonzero")
            axes.append(axis / length)
        matrix = np.stack(axes)
        if not np.allclose(matrix @ matrix.T, np.eye(3), atol=1.0e-5):
            raise ValueError("tactile local axes must be orthonormal")
        if float(np.dot(np.cross(axes[0], axes[1]), axes[2])) < 0.99999:
            raise ValueError("tactile local axes must form a right-handed frame")
        object.__setattr__(self, "u_axis_local", tuple(float(v) for v in axes[0]))
        object.__setattr__(self, "v_axis_local", tuple(float(v) for v in axes[1]))
        object.__setattr__(
            self,
            "normal_axis_local",
            tuple(float(v) for v in axes[2]),
        )

        origin = np.asarray(self.origin_local_m, dtype=np.float64).reshape(3)
        if not np.isfinite(origin).all():
            raise ValueError("tactile origin_local_m must be finite")

        expected_grid_shape = (self.height, self.width, 3)
        if self.reference_points_sensor_m is not None:
            points = np.asarray(self.reference_points_sensor_m)
            if points.shape != expected_grid_shape or not np.isfinite(points).all():
                raise ValueError(
                    "reference_points_sensor_m must be finite with shape "
                    f"{expected_grid_shape}"
                )
        if self.reference_normals_sensor is not None:
            normals = np.asarray(self.reference_normals_sensor)
            if (
                normals.shape != expected_grid_shape
                or not np.isfinite(normals).all()
            ):
                raise ValueError(
                    "reference_normals_sensor must be finite with shape "
                    f"{expected_grid_shape}"
                )
        if self.deformation_directions_sensor is not None:
            directions = np.asarray(self.deformation_directions_sensor)
            if (
                directions.shape != expected_grid_shape
                or not np.isfinite(directions).all()
            ):
                raise ValueError(
                    "deformation_directions_sensor must be finite with shape "
                    f"{expected_grid_shape}"
                )
        if self.reference_image_gray is not None:
            reference_image = np.asarray(self.reference_image_gray)
            expected_image_shape = (self.height, self.width)
            if (
                reference_image.shape != expected_image_shape
                or not np.isfinite(reference_image).all()
                or np.any(reference_image < 0.0)
                or np.any(reference_image > 255.0)
            ):
                raise ValueError(
                    "reference_image_gray must lie in [0, 255] with shape "
                    f"{expected_image_shape}"
                )
        if self.valid_mask is not None:
            valid = np.asarray(self.valid_mask)
            if valid.shape != (self.height, self.width):
                raise ValueError(
                    "tactile valid_mask must have shape "
                    f"{(self.height, self.width)}"
                )

    def reference_geometry(
        self,
    ) -> tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
    ]:
        """Return static geometry and appearance calibration arrays."""
        if self.reference_points_sensor_m is None:
            u_min, u_max, v_min, v_max = self.uv_bounds_m
            u = np.linspace(u_min, u_max, self.width, dtype=np.float32)
            v = np.linspace(v_min, v_max, self.height, dtype=np.float32)
            grid_u, grid_v = np.meshgrid(u, v)
            points = np.stack(
                (grid_u, grid_v, np.zeros_like(grid_u)),
                axis=-1,
            )
        else:
            points = np.asarray(
                self.reference_points_sensor_m,
                dtype=np.float32,
            ).copy()

        if self.reference_normals_sensor is None:
            normals = _surface_normals(points)
        else:
            normals = np.asarray(
                self.reference_normals_sensor,
                dtype=np.float32,
            ).copy()
            lengths = np.linalg.norm(normals, axis=-1, keepdims=True)
            if np.any(lengths <= 1.0e-12):
                raise ValueError("reference_normals_sensor contains zero normals")
            normals /= lengths

        if self.deformation_directions_sensor is None:
            deformation_directions = normals.copy()
        else:
            deformation_directions = np.asarray(
                self.deformation_directions_sensor,
                dtype=np.float32,
            ).copy()
            lengths = np.linalg.norm(
                deformation_directions,
                axis=-1,
                keepdims=True,
            )
            if np.any(lengths <= 1.0e-12):
                raise ValueError(
                    "deformation_directions_sensor contains zero directions"
                )
            deformation_directions /= lengths

        reference_image = (
            np.full((self.height, self.width), 255.0, dtype=np.float32)
            if self.reference_image_gray is None
            else np.asarray(self.reference_image_gray, dtype=np.float32).copy()
        )

        valid = (
            np.ones((self.height, self.width), dtype=bool)
            if self.valid_mask is None
            else np.asarray(self.valid_mask, dtype=bool).copy()
        )
        areas = _pixel_surface_areas(points)
        positive = areas[areas > 0.0]
        if not positive.size:
            raise ValueError("tactile reference surface has zero area")
        # Invalid or degenerate boundary taxels still need a finite denominator
        # inside the Warp kernel; their valid bit prevents contact splats.
        areas[areas <= 0.0] = float(np.median(positive))
        return (
            points,
            normals,
            deformation_directions,
            reference_image,
            valid,
            areas,
        )


@dataclass(frozen=True)
class TactileFieldDeviceReading:
    """Device-resident dense tactile field suitable for use inside ``wp.Tape``."""

    sensor_names: tuple[str, ...]
    height: int
    width: int
    force_grid_N: wp.array
    normal_force_N: wp.array
    shear_force_N: wp.array
    pressure_Pa: wp.array
    contact_depth_m: wp.array
    shear_displacement_m: wp.array
    marker_displacement_m: wp.array
    contact_signal: wp.array
    raw_signal: wp.array
    points_grid_m: wp.array
    contact_weight: wp.array

    @property
    def shape(self) -> tuple[int, int, int]:
        return (len(self.sensor_names), self.height, self.width)


@dataclass(frozen=True)
class TactileObservationParameters:
    """Continuous elastomer/appearance parameters accepted by ``wp.Tape``.

    The arrays contain one value per sensor. Contact selection, taxel
    membership, support radii, and validity masks remain fixed topology; this
    object deliberately exposes only the positive continuous parameters whose
    gradients are valid inside that topology.
    """

    normal_stiffness_pa_per_m: wp.array
    shear_stiffness_pa_per_m: wp.array
    depth_per_level_m: wp.array
    spatial_response_sigma_m: wp.array | None = None
    readout_gamma: wp.array | None = None
    latency_s: wp.array | None = None
    rise_time_constant_s: wp.array | None = None
    fall_time_constant_s: wp.array | None = None

    def __post_init__(self) -> None:
        temporal = (
            self.latency_s,
            self.rise_time_constant_s,
            self.fall_time_constant_s,
        )
        if any(value is not None for value in temporal) and not all(
            value is not None for value in temporal
        ):
            raise ValueError(
                "latency, rise, and fall tactile parameters must be supplied together"
            )
        optional = (
            self.spatial_response_sigma_m,
            self.readout_gamma,
            *temporal,
        )
        arrays = (
            self.normal_stiffness_pa_per_m,
            self.shear_stiffness_pa_per_m,
            self.depth_per_level_m,
            *(value for value in optional if value is not None),
        )
        if any(array.dtype != wp.float32 or array.ndim != 1 for array in arrays):
            raise ValueError(
                "tactile observation parameters must be one-dimensional float32 "
                "Warp arrays"
            )
        if len({array.shape[0] for array in arrays}) != 1:
            raise ValueError("tactile observation parameter arrays must align")
        if len({str(array.device) for array in arrays}) != 1:
            raise ValueError("tactile observation parameters must share one device")

    @property
    def sensor_count(self) -> int:
        return int(self.normal_stiffness_pa_per_m.shape[0])


@dataclass(frozen=True)
class TactileFieldReading:
    """Host snapshot of a dense tactile field in sensor coordinates."""

    sensor_names: tuple[str, ...]
    force_grid_N: np.ndarray
    normal_force_N: np.ndarray
    shear_force_N: np.ndarray
    pressure_Pa: np.ndarray
    contact_depth_m: np.ndarray
    shear_displacement_m: np.ndarray
    marker_displacement_m: np.ndarray
    contact_signal: np.ndarray
    raw_signal: np.ndarray
    raw_image: np.ndarray
    contact_map: np.ndarray
    contact_mask: np.ndarray
    points_grid_m: np.ndarray
    contact_weight: np.ndarray
    reference_points_m: np.ndarray
    reference_normals: np.ndarray
    deformation_directions: np.ndarray
    reference_image: np.ndarray
    valid_mask: np.ndarray
    taxel_area_m2: np.ndarray
    origin_local_m: np.ndarray
    sensor_axes_local: np.ndarray
    depth_per_level_m: float | np.ndarray
    deformation_sign: float | np.ndarray


@dataclass(frozen=True)
class TactileReading:
    """Host snapshot of one force-backed tactile sample."""

    force_per_effector: dict[str, np.ndarray]
    force_norm_total: float
    n_contact_nodes: int
    field: TactileFieldReading | None = None


@dataclass
class _TactileFieldBuffers:
    impulse_sum_local: wp.array
    normal_impulse_sum: wp.array
    contact_weight: wp.array
    force_grid_N: wp.array
    normal_force_N: wp.array
    shear_force_N: wp.array
    pressure_Pa: wp.array
    pressure_sum_u: wp.array
    shear_traction_sum_u: wp.array
    response_weight_sum_u: wp.array
    pressure_response_sum: wp.array
    shear_traction_response_sum: wp.array
    response_weight_sum: wp.array
    contact_depth_m: wp.array
    shear_displacement_m: wp.array
    marker_displacement_m: wp.array
    contact_signal: wp.array
    raw_signal: wp.array
    points_grid_m: wp.array

    def zero_accumulators(self) -> None:
        self.impulse_sum_local.zero_()
        self.normal_impulse_sum.zero_()
        self.contact_weight.zero_()

    def zero_response_sums(self) -> None:
        self.pressure_sum_u.zero_()
        self.shear_traction_sum_u.zero_()
        self.response_weight_sum_u.zero_()
        self.pressure_response_sum.zero_()
        self.shear_traction_response_sum.zero_()
        self.response_weight_sum.zero_()


class _TactileFieldBackend:
    """Measure aggregate and spatial particle--boundary contact.

    ``total_force`` is a world-frame force in newtons.  When ``grid_config`` is
    provided, each contact node is additionally transformed into the sensing
    body's local sensor frame and splatted into a dense tactile field.

    For a frame containing multiple MPM substeps, call :meth:`begin_frame`,
    :meth:`accumulate` after every solver step, then :meth:`end_frame` with the
    full frame duration.  This computes ``sum(substep impulses) / frame_dt``.

    Runtime methods reuse buffers.  :meth:`evaluate_field` instead allocates
    independent outputs, making it the preferred entry point inside a
    multi-step ``wp.Tape``.  Taxel-neighbor selection and optional contact
    gates are discrete; within a fixed neighborhood the bilinear projection,
    force/pressure conversion, compliance model, and point reconstruction are
    differentiable.
    """

    sensing_type = "body"
    counterpart_type = None
    counterpart_indices: list[list[int]]
    force_matrix = None
    total_force_friction = None
    force_matrix_friction = None
    position_matrix = None

    def __init__(
        self,
        contact_source: Any,
        effectors: Iterable[Any],
        *,
        grid_config: TactileGridConfig
        | Mapping[str, TactileGridConfig]
        | None = None,
    ) -> None:
        self.contact_source = contact_source
        # Keep the original solver visible to existing callers while the hot
        # path consumes the solver-neutral contact source.
        self.solver = getattr(contact_source, "solver", contact_source)
        self.effectors = tuple(effectors)
        self.names = tuple(str(effector.name) for effector in self.effectors)
        self.sensing_indices = [
            int(effector._body_index) for effector in self.effectors
        ]

        if len(set(self.names)) != len(self.names):
            raise ValueError("particle tactile sensor names must be unique")
        if len(set(self.sensing_indices)) != len(self.sensing_indices):
            raise ValueError("particle tactile sensing body indices must be unique")
        if any(index < 0 for index in self.sensing_indices):
            raise ValueError("particle tactile sensing bodies must be bound")

        self.device = contact_source.boundary_body_index.device
        n_sensors = len(self.sensing_indices)
        body_map_size = max(self.sensing_indices, default=-1) + 1
        body_to_sensor = np.full(body_map_size, -1, dtype=np.int32)
        for sensor_id, body_id in enumerate(self.sensing_indices):
            body_to_sensor[body_id] = sensor_id

        self._body_to_sensor = wp.array(
            body_to_sensor, dtype=wp.int32, device=self.device
        )
        self._sensing_bodies = wp.array(
            self.sensing_indices, dtype=wp.int32, device=self.device
        )
        self._impulse_sum = wp.zeros(
            n_sensors, dtype=wp.vec3, device=self.device
        )
        self.contact_count = wp.zeros(
            n_sensors, dtype=wp.int32, device=self.device
        )
        self.total_force = wp.zeros(
            n_sensors, dtype=wp.vec3, device=self.device
        )
        self.sensing_transforms = wp.zeros(
            n_sensors, dtype=wp.transform, device=self.device
        )
        self.counterpart_indices = [[] for _ in range(n_sensors)]

        self._uses_per_sensor_grid = isinstance(grid_config, Mapping)
        self.grid_configs: tuple[TactileGridConfig, ...] | None
        if isinstance(grid_config, Mapping):
            missing = set(self.names) - set(grid_config)
            extra = set(grid_config) - set(self.names)
            if missing or extra:
                raise ValueError(
                    "per-sensor tactile grid keys must match effector names: "
                    f"missing={sorted(missing)}, extra={sorted(extra)}"
                )
            self.grid_configs = tuple(grid_config[name] for name in self.names)
            shapes = {(config.height, config.width) for config in self.grid_configs}
            if len(shapes) != 1:
                raise ValueError(
                    "one tactile sensor batch requires a shared grid resolution; "
                    "use separate batches for surfaces with different resolutions"
                )
            spread_modes = {
                config.contact_spread_sigma_m > 0.0
                for config in self.grid_configs
            }
            if len(spread_modes) > 1:
                raise ValueError(
                    "one tactile sensor batch cannot mix bilinear and Gaussian "
                    "contact spreading; use separate batches for those unit types"
                )
            self.grid_config = self.grid_configs[0] if self.grid_configs else None
        elif grid_config is not None:
            self.grid_config = grid_config
            self.grid_configs = tuple(grid_config for _ in self.names)
        else:
            self.grid_config = None
            self.grid_configs = None
        self._field_buffers: _TactileFieldBuffers | None = None
        self._reference_points_host: np.ndarray | None = None
        self._reference_normals_host: np.ndarray | None = None
        self._deformation_directions_host: np.ndarray | None = None
        self._reference_image_host: np.ndarray | None = None
        self._valid_mask_host: np.ndarray | None = None
        self._taxel_area_host: np.ndarray | None = None
        if self.grid_configs is not None:
            if self._uses_per_sensor_grid:
                geometry = [config.reference_geometry() for config in self.grid_configs]
                stacked = tuple(np.stack([entry[i] for entry in geometry]) for i in range(6))
            else:
                stacked = tuple(np.broadcast_to(value, (len(self.names), *value.shape))
                                for value in self.grid_config.reference_geometry())
            (
                points,
                normals,
                deformation_directions,
                reference_image,
                valid,
                areas,
            ) = stacked
            if self._uses_per_sensor_grid:
                self._reference_points_host = points
                self._reference_normals_host = normals
                self._deformation_directions_host = deformation_directions
                self._reference_image_host = reference_image
                self._valid_mask_host = valid
                self._taxel_area_host = areas
            else:
                self._reference_points_host = points[0]
                self._reference_normals_host = normals[0]
                self._deformation_directions_host = deformation_directions[0]
                self._reference_image_host = reference_image[0]
                self._valid_mask_host = valid[0]
                self._taxel_area_host = areas[0]
            self._reference_points = wp.array(
                points.reshape(-1, 3),
                dtype=wp.vec3,
                device=self.device,
            )
            self._reference_normals = wp.array(
                normals.reshape(-1, 3),
                dtype=wp.vec3,
                device=self.device,
            )
            self._deformation_directions = wp.array(
                deformation_directions.reshape(-1, 3),
                dtype=wp.vec3,
                device=self.device,
            )
            self._reference_image = wp.array(
                reference_image.reshape(-1),
                dtype=wp.float32,
                device=self.device,
            )
            self._valid_mask = wp.array(
                valid.reshape(-1).astype(np.int32),
                dtype=wp.int32,
                device=self.device,
            )
            self._taxel_area = wp.array(
                areas.reshape(-1),
                dtype=wp.float32,
                device=self.device,
            )
            self._field_buffers = self._allocate_field_buffers(
                requires_grad=any(config.requires_grad for config in self.grid_configs)
            )
            self._origins = wp.array(
                np.asarray(
                    [config.origin_local_m for config in self.grid_configs],
                    dtype=np.float32,
                ),
                dtype=wp.vec3,
                device=self.device,
            )
            self._u_axes = wp.array(
                np.asarray(
                    [config.u_axis_local for config in self.grid_configs],
                    dtype=np.float32,
                ),
                dtype=wp.vec3,
                device=self.device,
            )
            self._v_axes = wp.array(
                np.asarray(
                    [config.v_axis_local for config in self.grid_configs],
                    dtype=np.float32,
                ),
                dtype=wp.vec3,
                device=self.device,
            )
            self._normal_axes = wp.array(
                np.asarray(
                    [config.normal_axis_local for config in self.grid_configs],
                    dtype=np.float32,
                ),
                dtype=wp.vec3,
                device=self.device,
            )
            self._uv_bounds = wp.array(
                np.asarray(
                    [config.uv_bounds_m for config in self.grid_configs],
                    dtype=np.float32,
                ),
                dtype=wp.vec4,
                device=self.device,
            )

            def floats(attribute: str) -> wp.array:
                return wp.array(
                    np.asarray(
                        [getattr(config, attribute) for config in self.grid_configs],
                        dtype=np.float32,
                    ),
                    dtype=wp.float32,
                    device=self.device,
                )

            self._normal_tolerances = floats("normal_tolerance_m")
            self._min_impulses = floats("min_impulse_Ns")
            self._normal_stiffness = floats("normal_stiffness_pa_per_m")
            self._shear_stiffness = floats("shear_stiffness_pa_per_m")
            self._depth_per_level = floats("depth_per_level_m")
            self._spatial_response_sigmas = floats("spatial_response_sigma_m")
            self._readout_gammas = floats("readout_gamma")
            self._latencies = floats("latency_s")
            self._rise_time_constants = floats("rise_time_constant_s")
            self._fall_time_constants = floats("fall_time_constant_s")
            self._observation_parameters = TactileObservationParameters(
                normal_stiffness_pa_per_m=self._normal_stiffness,
                shear_stiffness_pa_per_m=self._shear_stiffness,
                depth_per_level_m=self._depth_per_level,
                spatial_response_sigma_m=self._spatial_response_sigmas,
                readout_gamma=self._readout_gammas,
                latency_s=self._latencies,
                rise_time_constant_s=self._rise_time_constants,
                fall_time_constant_s=self._fall_time_constants,
            )
            self._max_depth = floats("max_depth_m")
            self._deformation_signs = floats("deformation_sign")
            self._spread_sigmas = floats("contact_spread_sigma_m")
            self._spread_radii = floats("contact_spread_radius_m")
            response_u_pixels_per_m = []
            response_v_pixels_per_m = []
            response_radius_u_pixels = []
            response_radius_v_pixels = []
            for entry in self.grid_configs:
                u_min, u_max, v_min, v_max = entry.uv_bounds_m
                u_spacing = (u_max - u_min) / float(entry.width - 1)
                v_spacing = (v_max - v_min) / float(entry.height - 1)
                response_u_pixels_per_m.append(1.0 / u_spacing)
                response_v_pixels_per_m.append(1.0 / v_spacing)
                if entry.spatial_response_sigma_m == 0.0:
                    response_radius_u_pixels.append(0)
                    response_radius_v_pixels.append(0)
                else:
                    response_radius_u_pixels.append(
                        int(math.ceil(entry.spatial_response_radius_m / u_spacing))
                    )
                    response_radius_v_pixels.append(
                        int(math.ceil(entry.spatial_response_radius_m / v_spacing))
                    )
            self._response_u_pixels_per_m = wp.array(
                response_u_pixels_per_m,
                dtype=wp.float32,
                device=self.device,
            )
            self._response_v_pixels_per_m = wp.array(
                response_v_pixels_per_m,
                dtype=wp.float32,
                device=self.device,
            )
            self._response_radius_u_pixels = wp.array(
                response_radius_u_pixels,
                dtype=wp.int32,
                device=self.device,
            )
            self._response_radius_v_pixels = wp.array(
                response_radius_v_pixels,
                dtype=wp.int32,
                device=self.device,
            )
            self._max_response_radius_u_pixels = max(
                response_radius_u_pixels, default=0
            )
            self._max_response_radius_v_pixels = max(
                response_radius_v_pixels, default=0
            )
            self._response_taps = []
            if not any(entry.requires_grad for entry in self.grid_configs):
                for maximum, density in (
                    (self._max_response_radius_u_pixels, self._response_u_pixels_per_m),
                    (self._max_response_radius_v_pixels, self._response_v_pixels_per_m),
                ):
                    taps = wp.empty((len(self.names), maximum + 1), dtype=float, device=self.device)
                    wp.launch(cache_taps, dim=taps.shape, inputs=[self._spatial_response_sigmas, density],
                              outputs=[taps], device=self.device)
                    self._response_taps.append(taps)
            self._bidirectional_flags = wp.array(
                np.asarray(
                    [int(config.bidirectional) for config in self.grid_configs],
                    dtype=np.int32,
                ),
                dtype=wp.int32,
                device=self.device,
            )
            self._contact_levels_host = np.asarray(
                [config.contact_level for config in self.grid_configs],
                dtype=np.uint8,
            )

    @property
    def sensing_obj_idx(self) -> list[int]:
        """Compatibility alias for Newton <=1.2 naming."""
        return self.sensing_indices

    @property
    def sensing_obj_type(self) -> str:
        """Compatibility alias for Newton <=1.2 naming."""
        return self.sensing_type

    @property
    def sensing_obj_transforms(self):
        """Compatibility alias for Newton <=1.2 naming."""
        return self.sensing_transforms

    @property
    def has_field(self) -> bool:
        return self.grid_configs is not None

    def make_observation_parameters(
        self,
        *,
        requires_grad: bool = False,
    ) -> TactileObservationParameters:
        """Create independent per-sensor observation parameters.

        Passing the returned object to :meth:`evaluate_field` keeps the values
        on the sensor device and makes them differentiable when requested.
        Runtime sampling continues to use the immutable values from
        :class:`TactileGridConfig`.
        """

        if self.grid_configs is None:
            raise RuntimeError("dense tactile field is not configured")

        def values(attribute: str) -> wp.array:
            return wp.array(
                np.asarray(
                    [getattr(config, attribute) for config in self.grid_configs],
                    dtype=np.float32,
                ),
                dtype=wp.float32,
                device=self.device,
                requires_grad=requires_grad,
            )

        return TactileObservationParameters(
            normal_stiffness_pa_per_m=values("normal_stiffness_pa_per_m"),
            shear_stiffness_pa_per_m=values("shear_stiffness_pa_per_m"),
            depth_per_level_m=values("depth_per_level_m"),
            spatial_response_sigma_m=values("spatial_response_sigma_m"),
            readout_gamma=values("readout_gamma"),
            latency_s=values("latency_s"),
            rise_time_constant_s=values("rise_time_constant_s"),
            fall_time_constant_s=values("fall_time_constant_s"),
        )

    def _allocate_field_buffers(self, *, requires_grad: bool) -> _TactileFieldBuffers:
        config = self.grid_config
        if config is None:
            raise RuntimeError("dense tactile field is not configured")
        size = len(self.names) * config.height * config.width

        def vectors() -> wp.array:
            return wp.zeros(
                size,
                dtype=wp.vec3,
                device=self.device,
                requires_grad=requires_grad,
            )

        def scalars() -> wp.array:
            return wp.zeros(
                size,
                dtype=wp.float32,
                device=self.device,
                requires_grad=requires_grad,
            )

        return _TactileFieldBuffers(
            impulse_sum_local=vectors(),
            normal_impulse_sum=scalars(),
            contact_weight=scalars(),
            force_grid_N=vectors(),
            normal_force_N=scalars(),
            shear_force_N=vectors(),
            pressure_Pa=scalars(),
            pressure_sum_u=scalars(),
            shear_traction_sum_u=vectors(),
            response_weight_sum_u=scalars(),
            pressure_response_sum=scalars(),
            shear_traction_response_sum=vectors(),
            response_weight_sum=scalars(),
            contact_depth_m=scalars(),
            shear_displacement_m=vectors(),
            marker_displacement_m=vectors(),
            contact_signal=scalars(),
            raw_signal=scalars(),
            points_grid_m=vectors(),
        )

    def begin_frame(self) -> None:
        """Clear accumulated impulses and reusable device outputs."""
        self._impulse_sum.zero_()
        self.contact_count.zero_()
        self.total_force.zero_()
        if self._field_buffers is not None:
            self._field_buffers.zero_accumulators()

    def _launch_field_splat(
        self,
        contacts: ParticleBoundaryContactBatch,
        body_q: wp.array,
        buffers: _TactileFieldBuffers,
    ) -> None:
        config = self.grid_config
        if config is None or contacts.capacity == 0:
            return
        wp.launch(
            _splat_tactile_contacts,
            dim=contacts.capacity,
            inputs=[
                contacts.impulse_world_ns,
                contacts.position_world_m,
                contacts.boundary_ids,
                contacts.boundary_body_index,
                self._body_to_sensor,
                body_q,
                self._origins,
                self._u_axes,
                self._v_axes,
                self._normal_axes,
                self._uv_bounds,
                config.width,
                config.height,
                self._normal_tolerances,
                self._min_impulses,
                self._bidirectional_flags,
                self._reference_points,
                self._reference_normals,
                self._valid_mask,
            ],
            outputs=[
                buffers.impulse_sum_local,
                buffers.normal_impulse_sum,
                buffers.contact_weight,
            ],
            device=self.device,
        )

    def _launch_field_finalize(
        self,
        dt: float,
        buffers: _TactileFieldBuffers,
        observation_parameters: TactileObservationParameters | None = None,
    ) -> None:
        config = self.grid_config
        if config is None:
            return
        parameters = observation_parameters or self._observation_parameters
        if parameters.sensor_count != len(self.names):
            raise ValueError(
                "tactile observation parameter count must match sensor count"
            )
        if str(parameters.normal_stiffness_pa_per_m.device) != str(self.device):
            raise ValueError("tactile observation parameters must be on sensor device")
        response_sigmas = (
            parameters.spatial_response_sigma_m
            if parameters.spatial_response_sigma_m is not None
            else self._spatial_response_sigmas
        )
        readout_gammas = (
            parameters.readout_gamma
            if parameters.readout_gamma is not None
            else self._readout_gammas
        )
        taxel_count = config.height * config.width
        wp.launch(
            _finalize_tactile_traction,
            dim=len(self.names) * taxel_count,
            inputs=[
                buffers.impulse_sum_local,
                buffers.normal_impulse_sum,
                self._reference_normals,
                self._taxel_area,
                1.0 / float(dt),
            ],
            outputs=[
                buffers.force_grid_N,
                buffers.normal_force_N,
                buffers.shear_force_N,
                buffers.pressure_Pa,
            ],
            device=self.device,
        )
        if self._response_taps and observation_parameters is None and buffers is self._field_buffers:
            wp.launch(
                gather_axis, dim=len(self.names) * taxel_count,
                inputs=[buffers.pressure_Pa, buffers.shear_force_N, None, self._taxel_area,
                        self._valid_mask, self._response_taps[0], self._response_radius_u_pixels,
                        config.width, config.height, True],
                outputs=[buffers.pressure_sum_u, buffers.shear_traction_sum_u, buffers.response_weight_sum_u],
                device=self.device,
            )
            wp.launch(
                gather_axis, dim=len(self.names) * taxel_count,
                inputs=[buffers.pressure_sum_u, buffers.shear_traction_sum_u, buffers.response_weight_sum_u,
                        self._taxel_area, self._valid_mask, self._response_taps[1], self._response_radius_v_pixels,
                        config.width, config.height, False],
                outputs=[buffers.pressure_response_sum, buffers.shear_traction_response_sum, buffers.response_weight_sum],
                device=self.device,
            )
        else:
            buffers.zero_response_sums()
            wp.launch(
                _filter_elastomer_u,
                dim=(
                    len(self.names) * taxel_count,
                    2 * self._max_response_radius_u_pixels + 1,
                ),
                inputs=[
                    buffers.pressure_Pa,
                    buffers.shear_force_N,
                    self._taxel_area,
                    self._valid_mask,
                    config.width,
                    config.height,
                    response_sigmas,
                    self._response_u_pixels_per_m,
                    self._response_radius_u_pixels,
                    self._max_response_radius_u_pixels,
                ],
                outputs=[
                    buffers.pressure_sum_u,
                    buffers.shear_traction_sum_u,
                    buffers.response_weight_sum_u,
                ],
                device=self.device,
            )
            wp.launch(
                _filter_elastomer_v,
                dim=(
                    len(self.names) * taxel_count,
                    2 * self._max_response_radius_v_pixels + 1,
                ),
                inputs=[
                    buffers.pressure_sum_u,
                    buffers.shear_traction_sum_u,
                    buffers.response_weight_sum_u,
                    self._valid_mask,
                    config.width,
                    config.height,
                    response_sigmas,
                    self._response_v_pixels_per_m,
                    self._response_radius_v_pixels,
                    self._max_response_radius_v_pixels,
                ],
                outputs=[
                    buffers.pressure_response_sum,
                    buffers.shear_traction_response_sum,
                    buffers.response_weight_sum,
                ],
                device=self.device,
            )
        wp.launch(
            _finalize_elastomer_response,
            dim=len(self.names) * taxel_count,
            inputs=[
                buffers.pressure_response_sum,
                buffers.shear_traction_response_sum,
                buffers.response_weight_sum,
                self._reference_points,
                self._reference_normals,
                self._deformation_directions,
                self._reference_image,
                self._valid_mask,
                taxel_count,
                parameters.normal_stiffness_pa_per_m,
                parameters.shear_stiffness_pa_per_m,
                parameters.depth_per_level_m,
                readout_gammas,
                self._max_depth,
                self._deformation_signs,
            ],
            outputs=[
                buffers.contact_depth_m,
                buffers.shear_displacement_m,
                buffers.marker_displacement_m,
                buffers.contact_signal,
                buffers.raw_signal,
                buffers.points_grid_m,
            ],
            device=self.device,
        )

    def accumulate_contacts(
        self,
        contacts: ParticleBoundaryContactBatch,
        state: Any,
    ) -> None:
        """Accumulate one normalized particle-boundary contact batch."""
        if contacts.device != self.device:
            raise ValueError("particle tactile inputs must be on the sensor device")
        if not self.sensing_indices or contacts.capacity == 0:
            return
        wp.launch(
            _accumulate_particle_boundary_impulses,
            dim=contacts.capacity,
            inputs=[
                contacts.impulse_world_ns,
                contacts.boundary_ids,
                contacts.boundary_body_index,
                self._body_to_sensor,
            ],
            outputs=[self._impulse_sum, self.contact_count],
            device=self.device,
        )
        if self._field_buffers is not None:
            body_q = getattr(state, "body_q", None)
            if body_q is None:
                raise ValueError(
                    "dense particle tactile sensing requires state.body_q"
                )
            self._launch_field_splat(
                contacts,
                body_q,
                self._field_buffers,
            )

    def accumulate(self, state: Any) -> None:
        """Collect and accumulate the current particle-solver contact sample."""
        contacts = self.contact_source.collect_boundary_contacts(state)
        self.accumulate_contacts(contacts, state)

    def end_frame(self, dt: float, state: Any | None = None) -> None:
        """Convert accumulated impulses to frame-average tactile observations."""
        if not np.isfinite(dt) or dt <= 0.0:
            raise ValueError("tactile sample dt must be positive and finite")
        if self.sensing_indices:
            wp.launch(
                _impulse_to_force,
                dim=len(self.sensing_indices),
                inputs=[self._impulse_sum, 1.0 / float(dt)],
                outputs=[self.total_force],
                device=self.device,
            )
        if self._field_buffers is not None:
            self._launch_field_finalize(dt, self._field_buffers)
        if (
            state is not None
            and getattr(state, "body_q", None) is not None
            and self.sensing_indices
        ):
            wp.launch(
                _copy_body_transforms,
                dim=len(self.sensing_indices),
                inputs=[self._sensing_bodies, state.body_q],
                outputs=[self.sensing_transforms],
                device=self.device,
            )

    def update(self, state: Any, dt: float) -> None:
        """Update a single-step reading, matching Newton sensor style."""
        self.begin_frame()
        self.accumulate(state)
        self.end_frame(dt, state)

    def evaluate_field(
        self,
        impulses: wp.array,
        positions: wp.array,
        collider_ids: wp.array,
        body_q: wp.array,
        dt: float,
        *,
        observation_parameters: TactileObservationParameters | None = None,
    ) -> TactileFieldDeviceReading:
        """Project one contact batch into fresh differentiable field buffers.

        This method does not mutate the runtime field.  Use it inside
        ``wp.Tape`` when gradients or multiple retained timesteps are needed.
        """
        if self.grid_config is None:
            raise RuntimeError("evaluate_field requires a grid_config")
        if not np.isfinite(dt) or dt <= 0.0:
            raise ValueError("tactile sample dt must be positive and finite")
        arrays = (impulses, positions, collider_ids, body_q)
        if any(array.device != self.device for array in arrays):
            raise ValueError("dense tactile inputs must be on the sensor device")
        if (
            impulses.shape[0] != positions.shape[0]
            or impulses.shape[0] != collider_ids.shape[0]
        ):
            raise ValueError("tactile impulses, positions and collider_ids must align")

        contacts = ParticleBoundaryContactBatch(
            impulse_world_ns=impulses,
            position_world_m=positions,
            boundary_ids=collider_ids,
            boundary_body_index=self.contact_source.boundary_body_index,
        )
        return self.evaluate_contact_batch(
            contacts,
            body_q,
            dt,
            observation_parameters=observation_parameters,
        )

    def evaluate_contact_batch(
        self,
        contacts: ParticleBoundaryContactBatch,
        body_q: wp.array,
        dt: float,
        *,
        observation_parameters: TactileObservationParameters | None = None,
    ) -> TactileFieldDeviceReading:
        """Project a normalized contact batch into fresh differentiable outputs."""
        if self.grid_config is None:
            raise RuntimeError("evaluate_contact_batch requires a grid_config")
        if not np.isfinite(dt) or dt <= 0.0:
            raise ValueError("tactile sample dt must be positive and finite")
        if contacts.device != self.device or body_q.device != self.device:
            raise ValueError("dense tactile inputs must be on the sensor device")

        buffers = self._allocate_field_buffers(requires_grad=True)
        self._launch_field_splat(contacts, body_q, buffers)
        self._launch_field_finalize(
            dt,
            buffers,
            observation_parameters=observation_parameters,
        )
        return self._device_reading(buffers)

    def _device_reading(
        self,
        buffers: _TactileFieldBuffers,
    ) -> TactileFieldDeviceReading:
        config = self.grid_config
        if config is None:
            raise RuntimeError("dense tactile field is not configured")
        return TactileFieldDeviceReading(
            sensor_names=self.names,
            height=config.height,
            width=config.width,
            force_grid_N=buffers.force_grid_N,
            normal_force_N=buffers.normal_force_N,
            shear_force_N=buffers.shear_force_N,
            pressure_Pa=buffers.pressure_Pa,
            contact_depth_m=buffers.contact_depth_m,
            shear_displacement_m=buffers.shear_displacement_m,
            marker_displacement_m=buffers.marker_displacement_m,
            contact_signal=buffers.contact_signal,
            raw_signal=buffers.raw_signal,
            points_grid_m=buffers.points_grid_m,
            contact_weight=buffers.contact_weight,
        )

    def field_device_reading(self) -> TactileFieldDeviceReading:
        """Return the reusable runtime field without copying it to the host."""
        if self._field_buffers is None:
            raise RuntimeError("dense tactile field is not configured")
        return self._device_reading(self._field_buffers)

    def field_torch_reading(self) -> dict[str, Any]:
        """Return persistent, zero-copy Torch views in ``[S, C, H, W]`` form.

        ``tactile`` is the three-channel marker displacement field. Contact is
        the continuous optical signal rather than a thresholded host-side mask;
        an Environment may normalize or threshold that view without requiring
        the simulator to copy observations through NumPy.
        """

        device_reading = self.field_device_reading()
        sensor_count, height, width = device_reading.shape

        def vector(array: wp.array):
            return (
                wp.to_torch(array)
                .reshape(sensor_count, height, width, 3)
                .permute(0, 3, 1, 2)
            )

        def scalar(array: wp.array):
            return wp.to_torch(array).reshape(
                sensor_count, 1, height, width
            )

        return {
            "tactile": vector(device_reading.marker_displacement_m),
            "tactile_force": vector(device_reading.force_grid_N),
            "tactile_pressure": scalar(device_reading.pressure_Pa),
            "tactile_contact": scalar(device_reading.contact_signal),
        }

    def field_reading(self) -> TactileFieldReading:
        """Copy the current dense field into structured NumPy arrays."""
        device_reading = self.field_device_reading()
        config = self.grid_config
        assert config is not None
        scalar_shape = device_reading.shape
        vector_shape = (*scalar_shape, 3)
        signal = np.asarray(
            device_reading.contact_signal.numpy(), dtype=np.float32
        ).reshape(scalar_shape).copy()
        raw_signal = np.asarray(
            device_reading.raw_signal.numpy(), dtype=np.float32
        ).reshape(scalar_shape).copy()
        contact_map = np.clip(np.rint(signal), 0, 255).astype(np.uint8)
        reference_image = np.clip(
            np.rint(self._reference_image_host),
            0,
            255,
        ).astype(np.uint8)
        reference_image_per_sensor = (
            reference_image
            if self._uses_per_sensor_grid
            else reference_image[None, ...]
        )
        raw_image = np.clip(
            reference_image_per_sensor.astype(np.int16)
            - contact_map.astype(np.int16),
            0,
            255,
        ).astype(np.uint8)
        assert self.grid_configs is not None
        axes_per_sensor = np.asarray(
            [
                (
                    entry.u_axis_local,
                    entry.v_axis_local,
                    entry.normal_axis_local,
                )
                for entry in self.grid_configs
            ],
            dtype=np.float32,
        )
        origins_per_sensor = np.asarray(
            [entry.origin_local_m for entry in self.grid_configs],
            dtype=np.float32,
        )
        contact_levels = self._contact_levels_host[:, None, None]
        return TactileFieldReading(
            sensor_names=self.names,
            force_grid_N=np.asarray(
                device_reading.force_grid_N.numpy(), dtype=np.float32
            ).reshape(vector_shape).copy(),
            normal_force_N=np.asarray(
                device_reading.normal_force_N.numpy(), dtype=np.float32
            ).reshape(scalar_shape).copy(),
            shear_force_N=np.asarray(
                device_reading.shear_force_N.numpy(), dtype=np.float32
            ).reshape(vector_shape).copy(),
            pressure_Pa=np.asarray(
                device_reading.pressure_Pa.numpy(), dtype=np.float32
            ).reshape(scalar_shape).copy(),
            contact_depth_m=np.asarray(
                device_reading.contact_depth_m.numpy(), dtype=np.float32
            ).reshape(scalar_shape).copy(),
            shear_displacement_m=np.asarray(
                device_reading.shear_displacement_m.numpy(), dtype=np.float32
            ).reshape(vector_shape).copy(),
            marker_displacement_m=np.asarray(
                device_reading.marker_displacement_m.numpy(), dtype=np.float32
            ).reshape(vector_shape).copy(),
            contact_signal=signal,
            raw_signal=raw_signal,
            raw_image=raw_image,
            contact_map=contact_map,
            contact_mask=contact_map >= contact_levels,
            points_grid_m=np.asarray(
                device_reading.points_grid_m.numpy(), dtype=np.float32
            ).reshape(vector_shape).copy(),
            contact_weight=np.asarray(
                device_reading.contact_weight.numpy(), dtype=np.float32
            ).reshape(scalar_shape).copy(),
            reference_points_m=np.asarray(
                self._reference_points_host, dtype=np.float32
            ).copy(),
            reference_normals=np.asarray(
                self._reference_normals_host, dtype=np.float32
            ).copy(),
            deformation_directions=np.asarray(
                self._deformation_directions_host,
                dtype=np.float32,
            ).copy(),
            reference_image=np.asarray(
                reference_image,
                dtype=np.uint8,
            ).copy(),
            valid_mask=np.asarray(self._valid_mask_host, dtype=bool).copy(),
            taxel_area_m2=np.asarray(
                self._taxel_area_host, dtype=np.float32
            ).copy(),
            origin_local_m=(
                origins_per_sensor
                if self._uses_per_sensor_grid
                else origins_per_sensor[0]
            ),
            sensor_axes_local=(
                axes_per_sensor
                if self._uses_per_sensor_grid
                else axes_per_sensor[0]
            ),
            depth_per_level_m=(
                np.asarray(
                    [entry.depth_per_level_m for entry in self.grid_configs],
                    dtype=np.float32,
                )
                if self._uses_per_sensor_grid
                else config.depth_per_level_m
            ),
            deformation_sign=(
                np.asarray(
                    [entry.deformation_sign for entry in self.grid_configs],
                    dtype=np.float32,
                )
                if self._uses_per_sensor_grid
                else config.deformation_sign
            ),
        )

    def reading(self, *, include_field: bool = False) -> TactileReading:
        """Copy current outputs into a host-friendly snapshot."""
        forces = np.asarray(self.total_force.numpy(), dtype=np.float32)
        counts = np.asarray(self.contact_count.numpy(), dtype=np.int32)
        force_per_effector = {
            name: forces[index].copy() for index, name in enumerate(self.names)
        }
        total = forces.sum(axis=0) if len(forces) else np.zeros(3, dtype=np.float32)
        return TactileReading(
            force_per_effector=force_per_effector,
            force_norm_total=float(np.linalg.norm(total)),
            n_contact_nodes=int(counts.sum()),
            field=self.field_reading() if include_field and self.has_field else None,
        )

    def measure(
        self,
        state: Any,
        dt: float,
        *,
        include_field: bool = False,
    ) -> TactileReading:
        """Backward-compatible single-step update plus host snapshot."""
        self.update(state, dt)
        return self.reading(include_field=include_field)


@dataclass(frozen=True)
class _RigidTactileBody:
    name: str
    _body_index: int


class _RigidTactileDeviceAdapter:
    def __init__(self, device: Any) -> None:
        # The common field allocation only needs this array's
        # device. Rigid contact projection uses the model's shape/body arrays.
        self.boundary_body_index = wp.empty(0, dtype=wp.int32, device=device)


class _MeshTactileFieldBackend:
    """Dense tactile appearance from Newton rigid contact points and forces.

    Newton reports each rigid contact point in the corresponding body's local
    frame and the solved contact force in world coordinates. This adapter
    filters contacts by sensing/counterpart bodies and projects them through
    the shared Warp field model. On CUDA each compressive constraint forms
    a load- and curvature-dependent footprint. A fixed Gaussian or a point
    projection can also supply traction to the same field model.
    """

    sensing_type = "body"
    counterpart_type = "body"

    def __init__(
        self,
        model: Any,
        *,
        sensing_body_indices: Iterable[int],
        sensor_names: Iterable[str],
        counterpart_body_indices: Iterable[int],
        grid_config: TactileGridConfig | Mapping[str, TactileGridConfig],
        contact_patch: MeshContactPatchConfig | None | Literal["from_grid"] = "from_grid",
    ) -> None:
        sensing_indices = tuple(int(value) for value in sensing_body_indices)
        names = tuple(str(value) for value in sensor_names)
        counterparts = tuple(
            int(value) for value in counterpart_body_indices
        )
        if len(sensing_indices) != len(names):
            raise ValueError(
                "rigid tactile sensing_body_indices and sensor_names must align"
            )
        if not sensing_indices:
            raise ValueError("rigid tactile sensing bodies must not be empty")
        if not counterparts:
            raise ValueError("rigid tactile counterpart bodies must not be empty")

        body_count = len(model.body_label)
        all_indices = (*sensing_indices, *counterparts)
        if any(index < 0 or index >= body_count for index in all_indices):
            raise IndexError("rigid tactile body index is outside the model")

        self.model = model
        self.names = names
        self.sensing_indices = list(sensing_indices)
        self._counterparts = counterparts
        self.device = model.device
        self._device_adapter = _RigidTactileDeviceAdapter(self.device)
        self._dense = _TactileFieldBackend(
            self._device_adapter,
            (
                _RigidTactileBody(name, body_index)
                for name, body_index in zip(names, sensing_indices, strict=True)
            ),
            grid_config=grid_config,
        )

        self.grid_config = self._dense.grid_config
        self.grid_configs = self._dense.grid_configs
        grids = self.grid_configs
        if isinstance(grid_config, Mapping) and self.grid_config.contact_spread_sigma_m > 0.0:
            raise ValueError("fixed Gaussian rigid spread requires a shared grid")
        has_geometry = all(getattr(model, attr, None) is not None
                           for attr in ("shape_type", "shape_scale", "shape_transform"))
        patches = []
        for grid in grids:
            patch = contact_patch
            if patch == "from_grid":
                enabled = grid.rigid_contact_model == "load_curvature" or (
                    grid.rigid_contact_model == "auto" and wp.get_device(self.device).is_cuda
                    and has_geometry and grid.contact_spread_sigma_m == 0.0)
                patch = grid.contact_patch if enabled else None
            if patch is not None:
                if not wp.get_device(self.device).is_cuda:
                    raise ValueError("curvature-dependent tactile patches require a CUDA model")
                if not has_geometry or grid.contact_spread_sigma_m > 0.0:
                    raise ValueError("load_curvature requires Newton shape geometry and zero fixed contact spread")
            patches.append(patch)
        counts = {1 if p is None else 2 * p.sample_pairs for p in patches}
        if len(counts) != 1:
            raise ValueError("one rigid batch requires a shared projection mode and sample count")
        self._patch_sample_count = counts.pop()
        self._primitive_ids = wp.vec4i()
        self._patch_samples = self._patch_params = None
        self._mesh_curvature = None
        self._contact_faces = None
        self.contact_model = "gaussian" if self.grid_config.contact_spread_sigma_m > 0.0 else "point"
        if patches[0] is not None:
            from newton import GeoType

            self.contact_model = "load_curvature"
            self._primitive_ids = wp.vec4i(int(GeoType.SPHERE), int(GeoType.CAPSULE),
                                           int(GeoType.CYLINDER), int(GeoType.ELLIPSOID))
            self._patch_params = wp.array(
                [(p.pad_radius_m, p.effective_modulus_pa, p.max_semiaxis_m) for p in patches],
                dtype=wp.vec3, device=self.device,
            )
            self._patch_samples = wp.array(patches[0].disk_samples(), dtype=wp.vec2, device=self.device)
            self._mesh_curvature = MeshCurvatureTable(model, counterparts)

        counterpart_mask = np.zeros(body_count, dtype=np.int32)
        counterpart_mask[list(counterparts)] = 1
        self._counterpart_body_mask = wp.array(
            counterpart_mask,
            dtype=wp.int32,
            device=self.device,
        )

        # Preserve the common Newton contact-sensor surface API.
        self.total_force = self._dense.total_force
        self.contact_count = self._dense.contact_count
        self.sensing_transforms = self._dense.sensing_transforms
        self.force_matrix = None
        self.total_force_friction = None
        self.force_matrix_friction = None
        self.position_matrix = None
        self._spread_weight_sum: wp.array | None = None

    @cached_property
    def counterpart_indices(self) -> list[list[int]]:
        # Newton compatibility metadata can grow quadratically in a replicated
        # scene. Sampling needs only the linear device mask built at setup.
        return [list(self._counterparts) for _ in self.names]

    @property
    def has_field(self) -> bool:
        return True

    def _contact_forces(self, contacts: Any, observables: Any | None):
        if observables is None:
            return contacts.force
        if observables.model is not self.model or observables.contacts is not contacts:
            raise ValueError("tactile observables must use the sensor model and contacts")
        return observables.contact_f

    def _contact_capacity(self, state: Any, contacts: Any, dt: float, contact_forces: Any) -> int:
        if not np.isfinite(dt) or dt <= 0.0:
            raise ValueError("tactile sample dt must be positive and finite")
        if contacts.device != self.device:
            raise ValueError("rigid contacts must be on the sensor device")
        if contact_forces is None:
            raise ValueError("rigid tactile sensing requires contact force observables")
        if getattr(state, "body_q", None) is None:
            raise ValueError("rigid tactile sensing requires state.body_q")
        # Kernels gate every slot against the live device count. Reading that
        # count here synchronizes CUDA and freezes the count during capture.
        # Launch the fixed allocation capacity so replay observes new contacts.
        return int(contacts.rigid_contact_max)

    def _launch_contacts(
        self,
        state: Any,
        contacts: Any,
        dt: float,
        *,
        active_contact_count: int,
        contact_forces: Any,
        buffers: _TactileFieldBuffers,
        impulse_sum: wp.array,
        contact_count: wp.array,
        spread_weight_sum: wp.array | None,
        tape_owned: bool = False,
    ) -> None:
        """Project a fixed explicit contact set into caller-owned buffers."""

        if active_contact_count == 0:
            return
        config = self.grid_config
        u_min, u_max, v_min, v_max = config.uv_bounds_m
        u_spacing = (u_max - u_min) / float(config.width - 1)
        v_spacing = (v_max - v_min) / float(config.height - 1)
        spread_u_radius_pixels = int(
            math.ceil(config.contact_spread_radius_m / u_spacing)
        )
        spread_v_radius_pixels = int(
            math.ceil(config.contact_spread_radius_m / v_spacing)
        )
        if config.contact_spread_sigma_m <= 0.0:
            table = self._mesh_curvature
            faces = None
            if table is not None and table.meshes:
                if tape_owned:
                    faces = wp.empty(active_contact_count, dtype=wp.vec2i, device=self.device)
                else:
                    if self._contact_faces is None or self._contact_faces.shape[0] != active_contact_count:
                        self._contact_faces = wp.empty(active_contact_count, dtype=wp.vec2i, device=self.device)
                    faces = self._contact_faces
                # Face selection is discrete. Resolve it once per constraint for all quadrature samples.
                wp.launch(find_contact_faces, dim=active_contact_count, inputs=[
                    contacts.rigid_contact_count, contacts.rigid_contact_shape0, contacts.rigid_contact_shape1,
                    contacts.rigid_contact_point0, contacts.rigid_contact_point1, self.model.shape_transform,
                    table.ids, table.offsets,
                ], outputs=[faces], device=self.device, record_tape=False)
            wp.launch(
                _splat_rigid_tactile_contacts,
                dim=(active_contact_count, self._patch_sample_count),
                inputs=[
                    contacts.rigid_contact_count,
                    contacts.rigid_contact_shape0,
                    contacts.rigid_contact_shape1,
                    contacts.rigid_contact_point0,
                    contacts.rigid_contact_point1,
                    contact_forces,
                    self.model.shape_body,
                    self._dense._body_to_sensor,
                    self._counterpart_body_mask,
                    state.body_q,
                    float(dt),
                    self._dense._origins,
                    self._dense._u_axes,
                    self._dense._v_axes,
                    self._dense._normal_axes,
                    self._dense._uv_bounds,
                    config.width,
                    config.height,
                    self._dense._normal_tolerances,
                    self._dense._min_impulses,
                    self._dense._bidirectional_flags,
                    self._dense._reference_points,
                    self._dense._reference_normals,
                    self._dense._valid_mask,
                    getattr(self.model, "shape_type", None),
                    getattr(self.model, "shape_scale", None),
                    getattr(self.model, "shape_transform", None),
                    self._primitive_ids,
                    self._patch_samples,
                    self._patch_sample_count,
                    self._patch_params,
                    faces, int(faces is not None),
                    table.curvatures if table else None,
                    table.axes if table else None,
                ],
                outputs=[
                    impulse_sum,
                    contact_count,
                    buffers.impulse_sum_local,
                    buffers.normal_impulse_sum,
                    buffers.contact_weight,
                ],
                device=self.device,
            )
        else:
            assert spread_weight_sum is not None
            spread_dim = (
                active_contact_count,
                2 * spread_v_radius_pixels + 1,
                2 * spread_u_radius_pixels + 1,
            )
            wp.launch(
                _sum_rigid_tactile_gaussian_weights,
                dim=spread_dim,
                inputs=[
                    contacts.rigid_contact_count,
                    contacts.rigid_contact_shape0,
                    contacts.rigid_contact_shape1,
                    contacts.rigid_contact_point0,
                    contacts.rigid_contact_point1,
                    contact_forces,
                    self.model.shape_body,
                    self._dense._body_to_sensor,
                    self._counterpart_body_mask,
                    float(dt),
                    wp.vec3(*config.origin_local_m),
                    wp.vec3(*config.u_axis_local),
                    wp.vec3(*config.v_axis_local),
                    float(u_min),
                    float(u_max),
                    float(v_min),
                    float(v_max),
                    config.width,
                    config.height,
                    config.normal_tolerance_m,
                    config.min_impulse_Ns,
                    config.contact_spread_sigma_m,
                    config.contact_spread_radius_m,
                    spread_u_radius_pixels,
                    spread_v_radius_pixels,
                    self._dense._reference_points,
                    self._dense._reference_normals,
                    self._dense._valid_mask,
                ],
                outputs=[spread_weight_sum],
                device=self.device,
            )
            wp.launch(
                _splat_rigid_tactile_gaussian,
                dim=spread_dim,
                inputs=[
                    contacts.rigid_contact_count,
                    contacts.rigid_contact_shape0,
                    contacts.rigid_contact_shape1,
                    contacts.rigid_contact_point0,
                    contacts.rigid_contact_point1,
                    contact_forces,
                    self.model.shape_body,
                    self._dense._body_to_sensor,
                    self._counterpart_body_mask,
                    state.body_q,
                    float(dt),
                    wp.vec3(*config.origin_local_m),
                    wp.vec3(*config.u_axis_local),
                    wp.vec3(*config.v_axis_local),
                    wp.vec3(*config.normal_axis_local),
                    float(u_min),
                    float(u_max),
                    float(v_min),
                    float(v_max),
                    config.width,
                    config.height,
                    config.normal_tolerance_m,
                    config.min_impulse_Ns,
                    int(config.bidirectional),
                    config.contact_spread_sigma_m,
                    config.contact_spread_radius_m,
                    spread_u_radius_pixels,
                    spread_v_radius_pixels,
                    self._dense._reference_points,
                    self._dense._reference_normals,
                    self._dense._valid_mask,
                    spread_weight_sum,
                ],
                outputs=[
                    impulse_sum,
                    contact_count,
                    buffers.impulse_sum_local,
                    buffers.normal_impulse_sum,
                    buffers.contact_weight,
                ],
                device=self.device,
            )

    def update(self, state: Any, contacts: Any, dt: float, *, observables: Any | None = None) -> None:
        """Refresh aggregate force and dense appearance from current contacts."""

        contact_forces = self._contact_forces(contacts, observables)
        active_contact_count = self._contact_capacity(state, contacts, dt, contact_forces)
        self._dense.begin_frame()
        buffers = self._dense._field_buffers
        assert buffers is not None
        spread_weight_sum = None
        if self.grid_config.contact_spread_sigma_m > 0.0:
            if (
                self._spread_weight_sum is None
                or self._spread_weight_sum.shape[0]
                != int(contacts.rigid_contact_max)
            ):
                self._spread_weight_sum = wp.zeros(
                    int(contacts.rigid_contact_max),
                    dtype=wp.float32,
                    device=self.device,
                    requires_grad=self.grid_config.requires_grad,
                )
            else:
                self._spread_weight_sum.zero_()
            spread_weight_sum = self._spread_weight_sum
        self._launch_contacts(
            state,
            contacts,
            dt,
            active_contact_count=active_contact_count,
            contact_forces=contact_forces,
            buffers=buffers,
            impulse_sum=self._dense._impulse_sum,
            contact_count=self._dense.contact_count,
            spread_weight_sum=spread_weight_sum,
        )
        self._dense.end_frame(dt, state)

    def evaluate_field(
        self,
        state: Any,
        contacts: Any,
        dt: float,
        *,
        observation_parameters: TactileObservationParameters | None = None,
        observables: Any | None = None,
    ) -> TactileFieldDeviceReading:
        """Evaluate fixed rigid contacts into independent Tape-owned outputs."""

        contact_forces = self._contact_forces(contacts, observables)
        active_contact_count = self._contact_capacity(state, contacts, dt, contact_forces)
        buffers = self._dense._allocate_field_buffers(requires_grad=True)
        impulse_sum = wp.zeros(
            len(self.names),
            dtype=wp.vec3,
            device=self.device,
            requires_grad=True,
        )
        contact_count = wp.zeros(
            len(self.names),
            dtype=wp.int32,
            device=self.device,
        )
        spread_weight_sum = None
        if self.grid_config.contact_spread_sigma_m > 0.0:
            spread_weight_sum = wp.zeros(
                int(contacts.rigid_contact_max),
                dtype=wp.float32,
                device=self.device,
                requires_grad=True,
            )
        self._launch_contacts(
            state,
            contacts,
            dt,
            active_contact_count=active_contact_count,
            contact_forces=contact_forces,
            buffers=buffers,
            impulse_sum=impulse_sum,
            contact_count=contact_count,
            spread_weight_sum=spread_weight_sum,
            tape_owned=True,
        )
        self._dense._launch_field_finalize(
            dt,
            buffers,
            observation_parameters=observation_parameters,
        )
        return self._dense._device_reading(buffers)

    def field_device_reading(self) -> TactileFieldDeviceReading:
        return self._dense.field_device_reading()

    def make_observation_parameters(
        self,
        *,
        requires_grad: bool = False,
    ) -> TactileObservationParameters:
        """Create trainable parameters for the shared dense response model."""

        return self._dense.make_observation_parameters(requires_grad=requires_grad)

    def field_torch_reading(self) -> dict[str, Any]:
        return self._dense.field_torch_reading()

    def field_reading(self) -> TactileFieldReading:
        return self._dense.field_reading()

    def reading(self, *, include_field: bool = False) -> TactileReading:
        return self._dense.reading(include_field=include_field)

    def measure(
        self,
        state: Any,
        contacts: Any,
        dt: float,
        *,
        include_field: bool = False,
    ) -> TactileReading:
        self.update(state, contacts, dt)
        return self.reading(include_field=include_field)
