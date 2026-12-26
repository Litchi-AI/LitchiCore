# SPDX-License-Identifier: Apache-2.0
# Adapted from LitChiMimic newton_engine.py; see NOTICE.md and LICENSE.
"""Solver-substep operations; no task targets or policy logic."""

import warp as wp


@wp.kernel
def apply_se3_impedance(
    body_q: wp.array(dtype=wp.transform),
    body_qd: wp.array(dtype=wp.spatial_vector),
    body_com: wp.array(dtype=wp.vec3),
    body_f: wp.array(dtype=wp.spatial_vector),
    body_indices: wp.array(dtype=int),
    target_position: wp.array(dtype=wp.vec3),
    target_rotation: wp.array(dtype=wp.quat),
    position_stiffness: float,
    position_damping: float,
    rotation_stiffness: float,
    rotation_damping: float,
):
    row = wp.tid()
    body = body_indices[row]
    transform = body_q[body]
    velocity = body_qd[body]
    rotation = wp.transform_get_rotation(transform)
    omega = wp.vec3(velocity[3], velocity[4], velocity[5])
    offset = wp.quat_rotate(rotation, body_com[body])
    origin_velocity = wp.vec3(velocity[0], velocity[1], velocity[2]) - wp.cross(omega, offset)
    force = position_stiffness * (target_position[row] - wp.transform_get_translation(transform))
    force -= position_damping * origin_velocity
    relative = target_rotation[row] * wp.quat_inverse(rotation)
    if relative[3] < 0.0:
        relative = -relative
    axis, angle = wp.quat_to_axis_angle(relative)
    torque = rotation_stiffness * axis * angle - rotation_damping * omega
    torque -= wp.cross(offset, force)
    body_f[body] = body_f[body] + wp.spatial_vector(force, torque)


@wp.kernel
def limit_position_target_rate(
    target: wp.array(dtype=float), previous: wp.array(dtype=float),
    indices: wp.array(dtype=int), maximum_delta: float,
):
    row = wp.tid()
    index = indices[row]
    value = previous[row] + wp.clamp(target[index] - previous[row], -maximum_delta, maximum_delta)
    target[index] = value
    previous[row] = value
