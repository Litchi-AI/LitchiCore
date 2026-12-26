"""Tactile adapter for Newton's wrapped implicit MPM solver."""

from __future__ import annotations

import math
from typing import Any, Iterable

import warp as wp

from ...engine.contact import ParticleBoundaryContactBatch
from ._field import _TactileFieldBackend, _TactileFieldBuffers
from .base import TactileSensorBase, TactileSensorInput


class _MPMBoundaryContactSource:
    """Normalize Newton MPM's native collider tuple without copying arrays."""

    def __init__(self, solver: Any) -> None:
        self.solver = solver
        self.boundary_body_index = solver.collider_body_index

    def collect_boundary_contacts(self, state: Any) -> ParticleBoundaryContactBatch:
        impulses, positions, collider_ids = self.solver.collect_collider_impulses(
            state
        )
        return ParticleBoundaryContactBatch(
            impulse_world_ns=impulses,
            position_world_m=positions,
            boundary_ids=collider_ids,
            boundary_body_index=self.boundary_body_index,
        )


@wp.kernel
def _sum_particle_gaussian_weights(
    impulses_world: wp.array(dtype=wp.vec3),
    positions_world: wp.array(dtype=wp.vec3),
    collider_ids: wp.array(dtype=wp.int32),
    collider_body_index: wp.array(dtype=wp.int32),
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
    spread_sigmas: wp.array(dtype=wp.float32),
    spread_radii: wp.array(dtype=wp.float32),
    spread_u_radius_pixels: wp.array(dtype=wp.int32),
    spread_v_radius_pixels: wp.array(dtype=wp.int32),
    launch_u_radius_pixels: int,
    launch_v_radius_pixels: int,
    reference_points: wp.array(dtype=wp.vec3),
    reference_normals: wp.array(dtype=wp.vec3),
    valid_mask: wp.array(dtype=wp.int32),
    weight_sum: wp.array(dtype=wp.float32),
):
    """Normalize a compact Gaussian patch for every particle contact."""

    contact_id, offset_v_index, offset_u_index = wp.tid()
    collider_id = collider_ids[contact_id]
    if collider_id < 0 or collider_id >= collider_body_index.shape[0]:
        return
    body_id = collider_body_index[collider_id]
    if body_id < 0 or body_id >= body_to_sensor.shape[0]:
        return
    sensor_id = body_to_sensor[body_id]
    if sensor_id < 0:
        return
    if wp.length(impulses_world[contact_id]) <= min_impulses[sensor_id]:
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
    world_to_body = wp.transform_inverse(body_q[body_id])
    point_body = wp.transform_point(world_to_body, positions_world[contact_id])
    relative = point_body - origin_body
    point_sensor = wp.vec3(
        wp.dot(relative, u_axis_body),
        wp.dot(relative, v_axis_body),
        wp.dot(relative, normal_axis_body),
    )
    pixel_u = (point_sensor[0] - u_min) * float(width - 1) / (u_max - u_min)
    pixel_v = (point_sensor[1] - v_min) * float(height - 1) / (v_max - v_min)
    center_u = int(wp.floor(pixel_u + 0.5))
    center_v = int(wp.floor(pixel_v + 0.5))
    offset_u = offset_u_index - launch_u_radius_pixels
    offset_v = offset_v_index - launch_v_radius_pixels
    if (
        wp.abs(offset_u) > spread_u_radius_pixels[sensor_id]
        or wp.abs(offset_v) > spread_v_radius_pixels[sensor_id]
    ):
        return
    col = center_u + offset_u
    row = center_v + offset_v
    if col < 0 or col >= width or row < 0 or row >= height:
        return

    reference_id = sensor_id * width * height + row * width + col
    if valid_mask[reference_id] == 0:
        return
    reference_point = reference_points[reference_id]
    normal = reference_normals[reference_id]
    if (
        wp.abs(wp.dot(point_sensor - reference_point, normal))
        > normal_tolerances[sensor_id]
    ):
        return
    delta_u = point_sensor[0] - reference_point[0]
    delta_v = point_sensor[1] - reference_point[1]
    tangent_distance_sq = delta_u * delta_u + delta_v * delta_v
    spread_radius = spread_radii[sensor_id]
    if tangent_distance_sq > spread_radius * spread_radius:
        return
    spread_sigma = spread_sigmas[sensor_id]
    weight = wp.exp(
        -0.5 * tangent_distance_sq / (spread_sigma * spread_sigma)
    )
    wp.atomic_add(weight_sum, contact_id, weight)


@wp.kernel
def _splat_particle_gaussian(
    impulses_world: wp.array(dtype=wp.vec3),
    positions_world: wp.array(dtype=wp.vec3),
    collider_ids: wp.array(dtype=wp.int32),
    collider_body_index: wp.array(dtype=wp.int32),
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
    spread_sigmas: wp.array(dtype=wp.float32),
    spread_radii: wp.array(dtype=wp.float32),
    spread_u_radius_pixels: wp.array(dtype=wp.int32),
    spread_v_radius_pixels: wp.array(dtype=wp.int32),
    launch_u_radius_pixels: int,
    launch_v_radius_pixels: int,
    reference_points: wp.array(dtype=wp.vec3),
    reference_normals: wp.array(dtype=wp.vec3),
    valid_mask: wp.array(dtype=wp.int32),
    weight_sum: wp.array(dtype=wp.float32),
    impulse_sum_local: wp.array(dtype=wp.vec3),
    normal_impulse_sum: wp.array(dtype=wp.float32),
    contact_weight: wp.array(dtype=wp.float32),
):
    """Spread one particle impulse over a force-conserving traction patch."""

    contact_id, offset_v_index, offset_u_index = wp.tid()
    collider_id = collider_ids[contact_id]
    if collider_id < 0 or collider_id >= collider_body_index.shape[0]:
        return
    body_id = collider_body_index[collider_id]
    if body_id < 0 or body_id >= body_to_sensor.shape[0]:
        return
    sensor_id = body_to_sensor[body_id]
    if sensor_id < 0:
        return

    impulse_world = impulses_world[contact_id]
    if (
        wp.length(impulse_world) <= min_impulses[sensor_id]
        or weight_sum[contact_id] <= 0.0
    ):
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
    center_u = int(wp.floor(pixel_u + 0.5))
    center_v = int(wp.floor(pixel_v + 0.5))
    offset_u = offset_u_index - launch_u_radius_pixels
    offset_v = offset_v_index - launch_v_radius_pixels
    if (
        wp.abs(offset_u) > spread_u_radius_pixels[sensor_id]
        or wp.abs(offset_v) > spread_v_radius_pixels[sensor_id]
    ):
        return
    col = center_u + offset_u
    row = center_v + offset_v
    if col < 0 or col >= width or row < 0 or row >= height:
        return

    reference_id = sensor_id * width * height + row * width + col
    if valid_mask[reference_id] == 0:
        return
    reference_point = reference_points[reference_id]
    normal = reference_normals[reference_id]
    if (
        wp.abs(wp.dot(point_sensor - reference_point, normal))
        > normal_tolerances[sensor_id]
    ):
        return
    delta_u = point_sensor[0] - reference_point[0]
    delta_v = point_sensor[1] - reference_point[1]
    tangent_distance_sq = delta_u * delta_u + delta_v * delta_v
    spread_radius = spread_radii[sensor_id]
    if tangent_distance_sq > spread_radius * spread_radius:
        return
    spread_sigma = spread_sigmas[sensor_id]
    weight = wp.exp(
        -0.5 * tangent_distance_sq / (spread_sigma * spread_sigma)
    ) / weight_sum[contact_id]

    normal_impulse = wp.dot(impulse_sensor, normal)
    if bidirectional_flags[sensor_id] != 0:
        normal_impulse = wp.abs(normal_impulse)
    else:
        normal_impulse = wp.max(0.0, normal_impulse)
    output_id = reference_id
    wp.atomic_add(impulse_sum_local, output_id, weight * impulse_sensor)
    wp.atomic_add(normal_impulse_sum, output_id, weight * normal_impulse)
    wp.atomic_add(contact_weight, output_id, weight)


@wp.kernel
def _splat_particle_gaussian_patch(
    impulses_world: wp.array(dtype=wp.vec3),
    positions_world: wp.array(dtype=wp.vec3),
    collider_ids: wp.array(dtype=wp.int32),
    collider_body_index: wp.array(dtype=wp.int32),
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
    spread_sigmas: wp.array(dtype=wp.float32),
    spread_radii: wp.array(dtype=wp.float32),
    spread_u_radius_pixels: wp.array(dtype=wp.int32),
    spread_v_radius_pixels: wp.array(dtype=wp.int32),
    reference_points: wp.array(dtype=wp.vec3),
    reference_normals: wp.array(dtype=wp.vec3),
    valid_mask: wp.array(dtype=wp.int32),
    impulse_sum_local: wp.array(dtype=wp.vec3),
    normal_impulse_sum: wp.array(dtype=wp.float32),
    contact_weight: wp.array(dtype=wp.float32),
):
    """Process active particle contacts without an expanded sparse launch."""

    contact_id = wp.tid()
    collider_id = collider_ids[contact_id]
    if collider_id < 0 or collider_id >= collider_body_index.shape[0]:
        return
    body_id = collider_body_index[collider_id]
    if body_id < 0 or body_id >= body_to_sensor.shape[0]:
        return
    sensor_id = body_to_sensor[body_id]
    if sensor_id < 0:
        return
    impulse_world = impulses_world[contact_id]
    if wp.length(impulse_world) <= min_impulses[sensor_id]:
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
    center_u = int(wp.floor(pixel_u + 0.5))
    center_v = int(wp.floor(pixel_v + 0.5))

    u_radius = spread_u_radius_pixels[sensor_id]
    v_radius = spread_v_radius_pixels[sensor_id]
    spread_sigma = spread_sigmas[sensor_id]
    spread_radius = spread_radii[sensor_id]
    normal_tolerance = normal_tolerances[sensor_id]
    weight_sum = float(0.0)
    for offset_v in range(-v_radius, v_radius + 1):
        row = center_v + offset_v
        if row >= 0 and row < height:
            for offset_u in range(
                -u_radius,
                u_radius + 1,
            ):
                col = center_u + offset_u
                if col >= 0 and col < width:
                    reference_id = sensor_id * width * height + row * width + col
                    if valid_mask[reference_id] != 0:
                        reference_point = reference_points[reference_id]
                        normal = reference_normals[reference_id]
                        normal_distance = wp.abs(
                            wp.dot(point_sensor - reference_point, normal)
                        )
                        delta_u = point_sensor[0] - reference_point[0]
                        delta_v = point_sensor[1] - reference_point[1]
                        tangent_distance_sq = delta_u * delta_u + delta_v * delta_v
                        if (
                            normal_distance <= normal_tolerance
                            and tangent_distance_sq <= spread_radius * spread_radius
                        ):
                            weight_sum += wp.exp(
                                -0.5
                                * tangent_distance_sq
                                / (spread_sigma * spread_sigma)
                            )
    if weight_sum <= 0.0:
        return

    for offset_v in range(-v_radius, v_radius + 1):
        row = center_v + offset_v
        if row >= 0 and row < height:
            for offset_u in range(
                -u_radius,
                u_radius + 1,
            ):
                col = center_u + offset_u
                if col >= 0 and col < width:
                    reference_id = sensor_id * width * height + row * width + col
                    if valid_mask[reference_id] != 0:
                        reference_point = reference_points[reference_id]
                        normal = reference_normals[reference_id]
                        normal_distance = wp.abs(
                            wp.dot(point_sensor - reference_point, normal)
                        )
                        delta_u = point_sensor[0] - reference_point[0]
                        delta_v = point_sensor[1] - reference_point[1]
                        tangent_distance_sq = delta_u * delta_u + delta_v * delta_v
                        if (
                            normal_distance <= normal_tolerance
                            and tangent_distance_sq <= spread_radius * spread_radius
                        ):
                            weight = wp.exp(
                                -0.5
                                * tangent_distance_sq
                                / (spread_sigma * spread_sigma)
                            ) / weight_sum
                            normal_impulse = wp.dot(impulse_sensor, normal)
                            if bidirectional_flags[sensor_id] != 0:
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


class MPMTactileSensor(_TactileFieldBackend, TactileSensorBase):
    """Tactile sensor for wrapped MPM collider impulses and positions.

    The adapter consumes ``SolverImplicitMPM.collect_collider_impulses`` and
    preserves its native impulse units. Configured traction spreading is
    applied with exact discrete normalization before the shared reduced-skin
    response, so total projected force remains independent of visual realism.
    """

    solver_kind = "mpm"

    def __init__(
        self,
        solver: Any,
        effectors: Iterable[Any],
        *,
        grid_config=None,
    ) -> None:
        if callable(getattr(solver, "collect_boundary_contacts", None)):
            if not hasattr(solver, "boundary_body_index"):
                raise TypeError(
                    "particle tactile contact source must expose "
                    "boundary_body_index"
                )
            contact_source = solver
        else:
            if not hasattr(solver, "collider_body_index"):
                raise TypeError("MPM tactile solver must expose collider_body_index")
            if not callable(getattr(solver, "collect_collider_impulses", None)):
                raise TypeError(
                    "MPM tactile solver must implement "
                    "collect_collider_impulses(state)"
                )
            contact_source = _MPMBoundaryContactSource(solver)
        super().__init__(contact_source, effectors, grid_config=grid_config)
        self._differentiable_weight_sum: wp.array | None = None
        self._has_gaussian_spread = bool(
            self.grid_configs
            and self.grid_configs[0].contact_spread_sigma_m > 0.0
        )
        self._max_spread_u_radius_pixels = 0
        self._max_spread_v_radius_pixels = 0
        if self._has_gaussian_spread:
            assert self.grid_configs is not None
            u_radii = []
            v_radii = []
            for config in self.grid_configs:
                u_min, u_max, v_min, v_max = config.uv_bounds_m
                u_spacing = (u_max - u_min) / float(config.width - 1)
                v_spacing = (v_max - v_min) / float(config.height - 1)
                u_radii.append(
                    int(math.ceil(config.contact_spread_radius_m / u_spacing))
                )
                v_radii.append(
                    int(math.ceil(config.contact_spread_radius_m / v_spacing))
                )
            self._max_spread_u_radius_pixels = max(u_radii)
            self._max_spread_v_radius_pixels = max(v_radii)
            self._spread_u_radius_pixels = wp.array(
                u_radii, dtype=wp.int32, device=self.device
            )
            self._spread_v_radius_pixels = wp.array(
                v_radii, dtype=wp.int32, device=self.device
            )

    @property
    def input_fields(self) -> tuple[str, ...]:
        return (
            "state.body_q",
            "solver.collider_body_index",
            "solver.collect_collider_impulses(state)",
        )

    @property
    def supports_window_accumulation(self) -> bool:
        return True

    def update_sample(self, sample: TactileSensorInput) -> None:
        if sample.contacts is not None:
            raise ValueError("MPM tactile input obtains contacts from its solver")
        self.update(sample.state, sample.dt)

    def _launch_field_splat(
        self,
        contacts: ParticleBoundaryContactBatch,
        body_q: wp.array,
        buffers: _TactileFieldBuffers,
    ) -> None:
        config = self.grid_config
        if config is None or contacts.capacity == 0:
            return
        if not self._has_gaussian_spread:
            return super()._launch_field_splat(
                contacts,
                body_q,
                buffers,
            )

        spread_u_radius_pixels = self._max_spread_u_radius_pixels
        spread_v_radius_pixels = self._max_spread_v_radius_pixels
        common_inputs = [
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
        ]
        # Runtime uses the sparse-node kernel even when reusable buffers retain
        # gradients. evaluate_field() allocates a distinct buffer set and uses
        # the fully parallel form whose normalization remains on the tape.
        if (
            buffers is not self._field_buffers
            and buffers.impulse_sum_local.requires_grad
        ):
            if (
                self._differentiable_weight_sum is None
                or self._differentiable_weight_sum.shape[0] != contacts.capacity
            ):
                self._differentiable_weight_sum = wp.zeros(
                    contacts.capacity,
                    dtype=wp.float32,
                    device=self.device,
                    requires_grad=True,
                )
            else:
                self._differentiable_weight_sum.zero_()
            spread_dim = (
                contacts.capacity,
                2 * spread_v_radius_pixels + 1,
                2 * spread_u_radius_pixels + 1,
            )
            wp.launch(
                _sum_particle_gaussian_weights,
                dim=spread_dim,
                inputs=[
                    *common_inputs,
                    self._spread_sigmas,
                    self._spread_radii,
                    self._spread_u_radius_pixels,
                    self._spread_v_radius_pixels,
                    self._max_spread_u_radius_pixels,
                    self._max_spread_v_radius_pixels,
                    self._reference_points,
                    self._reference_normals,
                    self._valid_mask,
                ],
                outputs=[self._differentiable_weight_sum],
                device=self.device,
            )
            wp.launch(
                _splat_particle_gaussian,
                dim=spread_dim,
                inputs=[
                    *common_inputs,
                    self._bidirectional_flags,
                    self._spread_sigmas,
                    self._spread_radii,
                    self._spread_u_radius_pixels,
                    self._spread_v_radius_pixels,
                    self._max_spread_u_radius_pixels,
                    self._max_spread_v_radius_pixels,
                    self._reference_points,
                    self._reference_normals,
                    self._valid_mask,
                    self._differentiable_weight_sum,
                ],
                outputs=[
                    buffers.impulse_sum_local,
                    buffers.normal_impulse_sum,
                    buffers.contact_weight,
                ],
                device=self.device,
            )
            return

        wp.launch(
            _splat_particle_gaussian_patch,
            dim=contacts.capacity,
            inputs=[
                *common_inputs,
                self._bidirectional_flags,
                self._spread_sigmas,
                self._spread_radii,
                self._spread_u_radius_pixels,
                self._spread_v_radius_pixels,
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


__all__ = ["MPMTactileSensor"]
