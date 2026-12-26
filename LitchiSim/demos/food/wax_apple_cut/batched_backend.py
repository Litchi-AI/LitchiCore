"""Device-batched topology backend for wax-apple RL training.

The visual demo keeps one changing Marching-Cubes mesh and one articulated
robot.  Training does not need to rebuild that surface after every action.  It
shares the immutable signed fruit field across environments, gives every world
an independent cut mask, and updates all masks and connectivity labels in
batched Warp launches.  Cartesian knife actions remain fully interactive.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import torch
import warp as wp

from .scene import WaxAppleTrainingTemplate


@wp.func
def _point_segment_distance_sq(point: wp.vec3, a: wp.vec3, b: wp.vec3):
    edge = b - a
    denominator = wp.dot(edge, edge)
    alpha = float(0.0)
    if denominator > 1.0e-16:
        alpha = wp.clamp(wp.dot(point - a, edge) / denominator, 0.0, 1.0)
    delta = point - (a + alpha * edge)
    return wp.dot(delta, delta)


@wp.kernel
def _accumulate_batched_blade_sweep(
    body_field: wp.array(dtype=float),
    cut_field: wp.array(dtype=float),
    previous_edges: wp.array(dtype=wp.vec3),
    current_edges: wp.array(dtype=wp.vec3),
    separated: wp.array(dtype=wp.int32),
    cell_count: int,
    origin: wp.vec3,
    spacing: float,
    ny: int,
    nz: int,
    radius: float,
    sweep_samples: int,
    changed: wp.array(dtype=wp.int32),
    removed_count: wp.array(dtype=wp.int32),
):
    tid = wp.tid()
    env_id = tid // cell_count
    cell_id = tid - env_id * cell_count
    if (
        separated[env_id] != 0
        or body_field[cell_id] <= 0.0
        or cut_field[tid] >= 1.0
    ):
        return
    plane = ny * nz
    i = cell_id // plane
    remainder = cell_id - i * plane
    j = remainder // nz
    k = remainder - j * nz
    point = origin + spacing * wp.vec3(float(i), float(j), float(k))
    previous_a = previous_edges[2 * env_id]
    previous_b = previous_edges[2 * env_id + 1]
    current_a = current_edges[2 * env_id]
    current_b = current_edges[2 * env_id + 1]
    minimum_distance_sq = float(1.0e20)
    denominator = float(wp.max(sweep_samples - 1, 1))
    for sample in range(sweep_samples):
        alpha = float(sample) / denominator
        a = previous_a + alpha * (current_a - previous_a)
        b = previous_b + alpha * (current_b - previous_b)
        minimum_distance_sq = wp.min(
            minimum_distance_sq,
            _point_segment_distance_sq(point, a, b),
        )
    if minimum_distance_sq <= radius * radius:
        cut_field[tid] = 1.0
        wp.atomic_add(changed, env_id, 1)
        wp.atomic_add(removed_count, env_id, 1)


@wp.kernel
def _init_batched_component_labels(
    body_field: wp.array(dtype=float),
    cut_field: wp.array(dtype=float),
    active: wp.array(dtype=wp.int32),
    cell_count: int,
    labels: wp.array(dtype=wp.int32),
):
    tid = wp.tid()
    env_id = tid // cell_count
    cell_id = tid - env_id * cell_count
    if (
        active[env_id] != 0
        and body_field[cell_id] > 0.0
        and cut_field[tid] < 0.5
    ):
        labels[tid] = tid
    else:
        labels[tid] = -1


@wp.kernel
def _propagate_batched_component_labels(
    labels: wp.array(dtype=wp.int32),
    next_labels: wp.array(dtype=wp.int32),
    cell_count: int,
    nx: int,
    ny: int,
    nz: int,
    changed: wp.array(dtype=wp.int32),
):
    tid = wp.tid()
    current = labels[tid]
    if current < 0:
        next_labels[tid] = -1
        return
    env_id = tid // cell_count
    cell_id = tid - env_id * cell_count
    plane = ny * nz
    i = cell_id // plane
    remainder = cell_id - i * plane
    j = remainder // nz
    k = remainder - j * nz
    smallest = current
    if i > 0:
        neighbor = labels[tid - plane]
        if neighbor >= 0:
            smallest = wp.min(smallest, neighbor)
    if i + 1 < nx:
        neighbor = labels[tid + plane]
        if neighbor >= 0:
            smallest = wp.min(smallest, neighbor)
    if j > 0:
        neighbor = labels[tid - nz]
        if neighbor >= 0:
            smallest = wp.min(smallest, neighbor)
    if j + 1 < ny:
        neighbor = labels[tid + nz]
        if neighbor >= 0:
            smallest = wp.min(smallest, neighbor)
    if k > 0:
        neighbor = labels[tid - 1]
        if neighbor >= 0:
            smallest = wp.min(smallest, neighbor)
    if k + 1 < nz:
        neighbor = labels[tid + 1]
        if neighbor >= 0:
            smallest = wp.min(smallest, neighbor)

    # Pointer jumping makes label propagation logarithmic on the long, thin
    # paths left by a nearly complete cut instead of advancing one voxel per
    # launch as the visualization-oriented implementation does.
    ancestor = labels[smallest]
    if ancestor >= 0:
        smallest = wp.min(smallest, ancestor)
        grandparent = labels[ancestor]
        if grandparent >= 0:
            smallest = wp.min(smallest, grandparent)
    next_labels[tid] = smallest
    if smallest != current:
        wp.atomic_add(changed, env_id, 1)


@wp.kernel
def _count_batched_component_voxels(
    labels: wp.array(dtype=wp.int32),
    component_counts: wp.array(dtype=wp.int32),
):
    tid = wp.tid()
    label = labels[tid]
    if label >= 0:
        wp.atomic_add(component_counts, label, 1)


@wp.kernel
def _count_batched_large_components(
    labels: wp.array(dtype=wp.int32),
    component_counts: wp.array(dtype=wp.int32),
    cell_count: int,
    min_voxels: int,
    large_component_count: wp.array(dtype=wp.int32),
):
    tid = wp.tid()
    label = labels[tid]
    if label == tid and component_counts[tid] >= min_voxels:
        wp.atomic_add(large_component_count, tid // cell_count, 1)


class BatchedWaxAppleCutBackend:
    """One shared voxel topology template with independent device worlds."""

    accepts_torch = True
    supports_snapshot_reset = True

    def __init__(
        self,
        template: WaxAppleTrainingTemplate,
        *,
        num_envs: int,
        device: str,
    ) -> None:
        if num_envs <= 0:
            raise ValueError("wax-apple num_envs must be positive")
        self.template = template
        self.num_envs = int(num_envs)
        self.device = wp.get_device(device)
        self.torch_device = torch.device(str(self.device))
        self.physics_dt = float(template.physics_dt)
        self.dimensions = tuple(int(value) for value in template.dimensions)
        self.cell_count = int(np.prod(self.dimensions, dtype=np.int64))
        self.total_cell_count = self.num_envs * self.cell_count
        if template.body_field.shape != (self.cell_count,):
            raise ValueError("wax-apple template body field shape is inconsistent")

        self._body_field = wp.array(
            template.body_field, dtype=float, device=self.device
        )
        self._cut_field = wp.zeros(
            self.total_cell_count, dtype=float, device=self.device
        )
        self.cut_field_torch = wp.to_torch(self._cut_field).reshape(
            self.num_envs, self.cell_count
        )
        self._labels = wp.empty(
            self.total_cell_count, dtype=wp.int32, device=self.device
        )
        self._next_labels = wp.empty(
            self.total_cell_count, dtype=wp.int32, device=self.device
        )
        self._component_counts = wp.zeros(
            self.total_cell_count, dtype=wp.int32, device=self.device
        )

        self.knife_velocity_torch = torch.zeros(
            (self.num_envs, 3), dtype=torch.float32, device=self.torch_device
        )
        initial_position = torch.as_tensor(
            template.initial_knife_position,
            dtype=torch.float32,
            device=self.torch_device,
        )
        self._initial_knife_position = initial_position
        self.knife_position_torch = initial_position.repeat(self.num_envs, 1)
        edge_offsets = torch.as_tensor(
            template.cutting_edge_offsets,
            dtype=torch.float32,
            device=self.torch_device,
        )
        self._edge_offsets = edge_offsets
        self.previous_edges_torch = (
            self.knife_position_torch[:, None, :] + edge_offsets[None, :, :]
        ).contiguous()
        self.current_edges_torch = self.previous_edges_torch.clone()
        self._previous_edges = wp.from_torch(
            self.previous_edges_torch.reshape(-1, 3), dtype=wp.vec3
        )
        self._current_edges = wp.from_torch(
            self.current_edges_torch.reshape(-1, 3), dtype=wp.vec3
        )

        def _int_buffer() -> tuple[wp.array, torch.Tensor]:
            value = wp.zeros(self.num_envs, dtype=wp.int32, device=self.device)
            return value, wp.to_torch(value)

        self._changed, self.changed_torch = _int_buffer()
        self._removed_count, self.removed_count_torch = _int_buffer()
        self._separated, self.separated_torch = _int_buffer()
        self._active, self.active_torch = _int_buffer()
        self._connectivity_changed, self.connectivity_changed_torch = _int_buffer()
        self._large_component_count, self.large_component_count_torch = _int_buffer()
        self.frame_torch = torch.zeros(
            self.num_envs, dtype=torch.int32, device=self.torch_device
        )
        self.damage_frames_torch = torch.zeros_like(self.frame_torch)
        self.blade_hand_collision_count_torch = torch.zeros_like(self.frame_torch)

        self._workspace_lower = torch.as_tensor(
            template.workspace_lower,
            dtype=torch.float32,
            device=self.torch_device,
        )
        self._workspace_upper = torch.as_tensor(
            template.workspace_upper,
            dtype=torch.float32,
            device=self.torch_device,
        )
        self._hand_box_positions = torch.as_tensor(
            template.hand_box_positions,
            dtype=torch.float32,
            device=self.torch_device,
        )
        self._hand_box_rotations = torch.as_tensor(
            template.hand_box_rotations,
            dtype=torch.float32,
            device=self.torch_device,
        )
        self._hand_box_lower = torch.as_tensor(
            template.hand_box_lower,
            dtype=torch.float32,
            device=self.torch_device,
        )
        self._hand_box_upper = torch.as_tensor(
            template.hand_box_upper,
            dtype=torch.float32,
            device=self.torch_device,
        )
        edge_length = float(
            np.linalg.norm(
                template.cutting_edge_offsets[1]
                - template.cutting_edge_offsets[0]
            )
        )
        sample_count = max(
            2,
            int(np.ceil(edge_length / template.hand_collision_spacing)) + 1,
        )
        self._edge_alphas = torch.linspace(
            0.0,
            1.0,
            sample_count,
            dtype=torch.float32,
            device=self.torch_device,
        )
        self._blade_hand_clearance = torch.full(
            (self.num_envs,),
            float(template.initial_hand_clearance),
            device=self.torch_device,
        )
        self._minimum_blade_hand_clearance = self._blade_hand_clearance.clone()
        self._blade_hand_collision_window = torch.zeros_like(
            self._blade_hand_clearance
        )
        self._blade_hand_penetration_window = torch.zeros_like(
            self._blade_hand_clearance
        )
        self._global_frame = 0

    def set_knife_velocity(self, velocity: torch.Tensor | np.ndarray) -> None:
        value = torch.as_tensor(
            velocity, dtype=torch.float32, device=self.torch_device
        ).reshape(self.num_envs, 3)
        if not bool(torch.isfinite(value).all().item()):
            raise ValueError("knife velocity must be finite")
        self.knife_velocity_torch.copy_(value)

    def _support_blade_metrics(self) -> tuple[torch.Tensor, torch.Tensor]:
        def _sample(edges: torch.Tensor) -> torch.Tensor:
            return edges[:, :1, :] + self._edge_alphas[None, :, None] * (
                edges[:, 1:2, :] - edges[:, :1, :]
            )

        points = torch.cat(
            (_sample(self.previous_edges_torch), _sample(self.current_edges_torch)),
            dim=1,
        )
        delta = points[:, None, :, :] - self._hand_box_positions[None, :, None, :]
        local = torch.einsum("ebni,bij->ebnj", delta, self._hand_box_rotations)
        lower_gap = local - self._hand_box_lower[None, :, None, :]
        upper_gap = self._hand_box_upper[None, :, None, :] - local
        outside = torch.maximum(
            torch.maximum(-lower_gap, -upper_gap), torch.zeros_like(local)
        )
        outside_distance = torch.linalg.vector_norm(outside, dim=-1)
        inside = ((lower_gap >= 0.0) & (upper_gap >= 0.0)).all(dim=-1)
        inside_depth = torch.minimum(lower_gap, upper_gap).amin(dim=-1)
        signed_distance = torch.where(inside, -inside_depth, outside_distance)
        clearance = signed_distance.amin(dim=(1, 2)) - float(
            self.template.kerf_radius
        )
        penetration = torch.clamp(-clearance, min=0.0)
        return clearance, penetration

    def _run_connectivity(self, active: torch.Tensor) -> None:
        self.active_torch.copy_(active.to(torch.int32))
        wp.launch(
            _init_batched_component_labels,
            dim=self.total_cell_count,
            inputs=[
                self._body_field,
                self._cut_field,
                self._active,
                self.cell_count,
                self._labels,
            ],
            device=self.device,
        )
        for _ in range(sum(self.dimensions)):
            self._connectivity_changed.zero_()
            wp.launch(
                _propagate_batched_component_labels,
                dim=self.total_cell_count,
                inputs=[
                    self._labels,
                    self._next_labels,
                    self.cell_count,
                    self.dimensions[0],
                    self.dimensions[1],
                    self.dimensions[2],
                    self._connectivity_changed,
                ],
                device=self.device,
            )
            self._labels, self._next_labels = self._next_labels, self._labels
            if not bool(torch.any(self.connectivity_changed_torch).item()):
                break
        self._component_counts.zero_()
        self._large_component_count.zero_()
        wp.launch(
            _count_batched_component_voxels,
            dim=self.total_cell_count,
            inputs=[self._labels, self._component_counts],
            device=self.device,
        )
        wp.launch(
            _count_batched_large_components,
            dim=self.total_cell_count,
            inputs=[
                self._labels,
                self._component_counts,
                self.cell_count,
                int(self.template.min_component_voxels),
                self._large_component_count,
            ],
            device=self.device,
        )
        newly_separated = active & (self.large_component_count_torch >= 2)
        self.separated_torch.copy_(
            torch.maximum(self.separated_torch, newly_separated.to(torch.int32))
        )

    def step(self) -> None:
        self.previous_edges_torch.copy_(self.current_edges_torch)
        self.knife_position_torch.add_(self.knife_velocity_torch * self.physics_dt)
        self.knife_position_torch.copy_(
            torch.maximum(
                torch.minimum(self.knife_position_torch, self._workspace_upper),
                self._workspace_lower,
            )
        )
        self.current_edges_torch.copy_(
            self.knife_position_torch[:, None, :] + self._edge_offsets[None, :, :]
        )
        self._changed.zero_()
        wp.launch(
            _accumulate_batched_blade_sweep,
            dim=self.total_cell_count,
            inputs=[
                self._body_field,
                self._cut_field,
                self._previous_edges,
                self._current_edges,
                self._separated,
                self.cell_count,
                wp.vec3(*[float(value) for value in self.template.bounds_lower]),
                float(self.template.voxel_size),
                self.dimensions[1],
                self.dimensions[2],
                float(self.template.kerf_radius),
                int(self.template.sweep_samples),
                self._changed,
                self._removed_count,
            ],
            device=self.device,
        )
        clearance, penetration = self._support_blade_metrics()
        collision = penetration > 0.0
        self._blade_hand_clearance.copy_(clearance)
        self._minimum_blade_hand_clearance.copy_(
            torch.minimum(self._minimum_blade_hand_clearance, clearance)
        )
        self._blade_hand_collision_window.copy_(
            torch.maximum(
                self._blade_hand_collision_window, collision.to(torch.float32)
            )
        )
        self._blade_hand_penetration_window.copy_(
            torch.maximum(self._blade_hand_penetration_window, penetration)
        )
        self.blade_hand_collision_count_torch.add_(collision.to(torch.int32))
        self.damage_frames_torch.add_((self.changed_torch > 0).to(torch.int32))
        self.frame_torch.add_(1)
        self._global_frame += 1

        if self._global_frame % int(self.template.connectivity_every) == 0:
            candidates = (
                (self.damage_frames_torch > 0) & (self.separated_torch == 0)
            )
            if bool(torch.any(candidates).item()):
                self._run_connectivity(candidates)

    def read_signals(self) -> Mapping[str, torch.Tensor]:
        damage = self.removed_count_torch.to(torch.float32) / float(
            self.template.initial_inside_voxel_count
        )
        travel = max(
            float(self.template.initial_knife_position[2])
            - float(self.template.finish_knife_z),
            1.0e-6,
        )
        depth = torch.clamp(
            (
                float(self.template.initial_knife_position[2])
                - self.knife_position_torch[:, 2]
            )
            / travel,
            min=0.0,
            max=1.0,
        )
        separated = self.separated_torch.to(torch.float32)
        separation = separated * max(
            2.0 * float(self.template.split_speed) * self.physics_dt,
            1.0e-6,
        )
        zeros = torch.zeros(self.num_envs, device=self.torch_device)
        ones = torch.ones(self.num_envs, device=self.torch_device)
        collision = self._blade_hand_collision_window.clone()
        penetration = self._blade_hand_penetration_window.clone()
        signals = {
            "knife_pos": self.knife_position_torch,
            "knife_velocity": self.knife_velocity_torch,
            "tactile_force": torch.zeros(
                (self.num_envs, 3), device=self.torch_device
            ),
            "contact_count": torch.full(
                (self.num_envs,),
                float(self.template.contact_count),
                device=self.torch_device,
            ),
            "damage_fraction": damage,
            "severed_fraction": separated,
            "cut_depth_fraction": depth,
            "cut_span_fraction": (depth > 0.0).to(torch.float32),
            "cut_coverage": depth,
            "cut_plane_rmse": zeros,
            "cut_plane_alignment": torch.full(
                (self.num_envs,),
                float(self.template.knife_front_parallel),
                device=self.torch_device,
            ),
            "cut_planarity": torch.full(
                (self.num_envs,),
                float(self.template.knife_front_parallel),
                device=self.torch_device,
            ),
            "cut_separation": separation,
            "separation_x": separation,
            "tilt_outward": zeros,
            "separated": separated,
            "blade_hand_clearance": self._blade_hand_clearance,
            "blade_hand_penetration": penetration,
            "blade_hand_collision": collision,
            "blade_support_hand_collision": collision,
            "blade_support_hand_penetration": penetration,
            "blade_hand_collision_count": self.blade_hand_collision_count_torch.to(
                torch.float32
            ),
            "minimum_blade_hand_clearance": self._minimum_blade_hand_clearance,
            # Headless training executes the fixed-orientation Cartesian TCP
            # target directly.  The original visual backend retains true IK
            # and is used for checkpoint cross-validation.
            "ik_failure": zeros,
            "volume_aabb": zeros,
            "kinetic_energy": zeros,
            "potential_energy": zeros,
            "Jp_mean": ones,
            "Jp_std": zeros,
        }
        self._blade_hand_collision_window.zero_()
        self._blade_hand_penetration_window.zero_()
        return signals

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.torch_device)
        ids = torch.as_tensor(
            env_ids, dtype=torch.long, device=self.torch_device
        ).reshape(-1)
        self.cut_field_torch[ids] = 0.0
        self.knife_velocity_torch[ids] = 0.0
        self.knife_position_torch[ids] = self._initial_knife_position
        initial_edges = (
            self._initial_knife_position[None, :] + self._edge_offsets
        )
        self.previous_edges_torch[ids] = initial_edges
        self.current_edges_torch[ids] = initial_edges
        for value in (
            self.changed_torch,
            self.removed_count_torch,
            self.separated_torch,
            self.active_torch,
            self.connectivity_changed_torch,
            self.large_component_count_torch,
            self.frame_torch,
            self.damage_frames_torch,
            self.blade_hand_collision_count_torch,
        ):
            value[ids] = 0
        self._blade_hand_clearance[ids] = float(
            self.template.initial_hand_clearance
        )
        self._minimum_blade_hand_clearance[ids] = float(
            self.template.initial_hand_clearance
        )
        self._blade_hand_collision_window[ids] = 0.0
        self._blade_hand_penetration_window[ids] = 0.0

    def close(self) -> None:
        return None


__all__ = ["BatchedWaxAppleCutBackend"]
