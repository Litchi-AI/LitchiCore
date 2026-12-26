"""Replicated Newton backend for the full dual-arm basket task."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import trimesh
import warp as wp

import newton

from .assets import PlaceObjectBasketAssets, TargetModel, mesh
from .spec import (
    BASKET_MASS_KG,
    BASKET_MODEL_IDS,
    BASKET_QUAT_XYZW,
    CONTROLLED_FRICTION,
    CONTROLLED_RESTITUTION,
    TABLE_TOP_Z,
)

ROBOT_COORDS = 38
ROBOT_DOFS = 38
OBJECT_COORDS = 7
OBJECT_DOFS = 6
NUM_BASKETS = 2
NUM_TARGETS = 3
COORDS_PER_WORLD = ROBOT_COORDS + (NUM_BASKETS + NUM_TARGETS) * OBJECT_COORDS
DOFS_PER_WORLD = ROBOT_DOFS + (NUM_BASKETS + NUM_TARGETS) * OBJECT_DOFS

LEFT_ARM_Q = tuple(range(10, 16))
LEFT_GRIPPER_Q = (16, 17)
RIGHT_ARM_Q = tuple(range(18, 24))
RIGHT_GRIPPER_Q = (24, 25)
CONTROLLED_Q = LEFT_ARM_Q + (LEFT_GRIPPER_Q[0],) + RIGHT_ARM_Q + (RIGHT_GRIPPER_Q[0],)
ROBOT_JOINT_NAMES = (
    *(f"fl_joint{i}" for i in range(1, 7)), "fl_joint7",
    *(f"fr_joint{i}" for i in range(1, 7)), "fr_joint7",
)


def _newton_mesh(value: trimesh.Trimesh, *, solid: bool) -> newton.Mesh:
    return newton.Mesh(
        np.asarray(value.vertices, dtype=np.float32),
        np.asarray(value.faces, dtype=np.int32).reshape(-1),
        compute_inertia=solid,
        is_solid=solid,
    )


def _add_visual(
    builder: newton.ModelBuilder,
    body: int,
    visual: trimesh.Trimesh,
    *,
    scale: tuple[float, float, float],
    color: tuple[float, float, float],
    label: str,
) -> None:
    builder.add_shape_mesh(
        body=body,
        mesh=_newton_mesh(visual, solid=False),
        scale=scale,
        cfg=newton.ModelBuilder.ShapeConfig(
            density=0.0,
            has_shape_collision=False,
            has_particle_collision=False,
            is_visible=True,
        ),
        color=color,
        label=label,
    )


def _add_rigid(
    builder: newton.ModelBuilder,
    *,
    label: str,
    visual: trimesh.Trimesh,
    collision_parts: tuple[trimesh.Trimesh, ...],
    scale: tuple[float, float, float],
    mass_kg: float,
    position: tuple[float, float, float],
    color: tuple[float, float, float],
) -> int:
    if mass_kg <= 0.0:
        raise ValueError(f"{label} mass must be positive")
    scaled_volume = sum(abs(float(part.volume)) for part in collision_parts) * float(
        np.prod(scale)
    )
    if not np.isfinite(scaled_volume) or scaled_volume <= 0.0:
        raise ValueError(f"{label} collision geometry has non-positive volume")
    body = int(builder.add_body(xform=wp.transform(position, wp.quat_identity()), label=label))
    _add_visual(
        builder, body, visual, scale=scale, color=color, label=f"{label}_visual"
    )
    density = mass_kg / scaled_volume
    for index, part in enumerate(collision_parts):
        builder.add_shape_convex_hull(
            body=body,
            mesh=_newton_mesh(part, solid=True),
            scale=scale,
            cfg=newton.ModelBuilder.ShapeConfig(
                density=density,
                mu=CONTROLLED_FRICTION,
                restitution=CONTROLLED_RESTITUTION,
                is_visible=False,
            ),
            color=color,
            label=f"{label}_collision_{index}",
        )
    return body


def _rotated_min_z(
    value: trimesh.Trimesh,
    scale: tuple[float, float, float],
    quaternion_xyzw: tuple[float, float, float, float],
) -> float:
    x, y, z, w = quaternion_xyzw
    rotation = np.asarray(
        (
            (1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)),
            (2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)),
            (2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)),
        ),
        dtype=np.float64,
    )
    vertices = np.asarray(value.vertices, dtype=np.float64) * np.asarray(scale)
    return float(np.min(vertices @ rotation.T, axis=0)[2])


class PlaceObjectBasketPhysics:
    """Aloha, both basket variants, and the frozen three-object cohort."""

    accepts_torch = True

    def __init__(
        self,
        *,
        assets: PlaceObjectBasketAssets,
        num_envs: int,
        device: str = "cuda:0",
        physics_dt: float = 1.0 / 250.0,
        use_cuda_graph: bool = True,
        nconmax: int = 10_000,
    ) -> None:
        if num_envs <= 0:
            raise ValueError("num_envs must be positive")
        self.assets = assets.validate()
        self.num_envs = int(num_envs)
        self.device = wp.get_device(device)
        self.torch_device = torch.device(str(self.device))
        self.physics_dt = float(physics_dt)

        env = newton.ModelBuilder(up_axis=newton.Axis.Z)
        env.add_urdf(
            self.assets.collision_only_robot_urdf(),
            joint_damping_mode="drive",
            xform=wp.transform(
                (0.0, -0.65, 0.0),
                (0.0, 0.0, 0.7071067811865476, 0.7071067811865476),
            ),
            floating=False,
            collapse_fixed_joints=True,
            enable_self_collisions=False,
            hide_visuals=True,
            force_show_colliders=False,
            force_position_velocity_actuation=True,
        )
        if env.joint_coord_count != ROBOT_COORDS or env.joint_dof_count != ROBOT_DOFS:
            raise RuntimeError(
                "Official Aloha articulation changed: "
                f"coords={env.joint_coord_count}, dofs={env.joint_dof_count}"
            )

        basket_bodies: list[int] = []
        basket_spawn_z: list[float] = []
        for model_id in BASKET_MODEL_IDS:
            metadata = json.loads(
                self.assets.basket_model_data(model_id).read_text(encoding="utf-8")
            )
            scale = tuple(float(value) for value in metadata["scale"])
            visual = mesh(self.assets.basket_visual(model_id))
            collision_scene = trimesh.load(
                self.assets.basket_collision(model_id), force="scene", process=False
            )
            parts = tuple(part.convex_hull for part in collision_scene.geometry.values())
            if not parts:
                raise ValueError(f"110_basket model {model_id} has no collision parts")
            basket_spawn_z.append(TABLE_TOP_Z - _rotated_min_z(visual, scale, BASKET_QUAT_XYZW))
            basket_bodies.append(
                _add_rigid(
                    env,
                    label=f"basket_{model_id}",
                    visual=visual,
                    collision_parts=parts,
                    scale=scale,
                    mass_kg=BASKET_MASS_KG,
                    position=(1.2 + 0.2 * model_id, 0.0, 0.15),
                    color=(0.55, 0.38, 0.16),
                )
            )

        target_bodies: list[int] = []
        for index, target in enumerate(self.assets.targets):
            target_bodies.append(
                _add_rigid(
                    env,
                    label=target.target_id,
                    visual=mesh(target.visual),
                    collision_parts=tuple(mesh(path) for path in target.collision_parts),
                    scale=(1.0, 1.0, 1.0),
                    mass_kg=target.mass_kg,
                    position=(1.6 + 0.2 * index, 0.0, 0.15),
                    color=target.color,
                )
            )

        table_visual_body = env.add_link(
            xform=wp.transform((0.0, 0.0, TABLE_TOP_Z - 0.025), wp.quat_identity()),
            label="tabletop_visual_body",
        )
        table_joint = env.add_joint_fixed(
            parent=-1,
            child=table_visual_body,
            parent_xform=wp.transform((0.0, 0.0, TABLE_TOP_Z - 0.025), wp.quat_identity()),
            child_xform=wp.transform_identity(),
            label="tabletop_fixed",
        )
        env.add_articulation([table_joint], label="tabletop_articulation")
        env.add_shape_box(
            body=table_visual_body,
            hx=0.6, hy=0.35, hz=0.025,
            cfg=newton.ModelBuilder.ShapeConfig(
                density=0.0, has_shape_collision=False,
                has_particle_collision=False, is_visible=True,
            ),
            color=(0.34, 0.22, 0.13),
            label="tabletop_visual",
        )
        env.add_shape_box(
            body=-1,
            xform=wp.transform((0.0, 0.0, TABLE_TOP_Z - 0.025), wp.quat_identity()),
            hx=0.6, hy=0.35, hz=0.025,
            cfg=newton.ModelBuilder.ShapeConfig(
                mu=CONTROLLED_FRICTION,
                restitution=CONTROLLED_RESTITUTION,
                is_visible=False,
            ),
            label="tabletop_collision",
        )
        env.add_ground_plane()

        self._bodies_per_world = env.body_count
        self._basket_body_local = tuple(basket_bodies)
        self._target_body_local = tuple(target_bodies)
        self.basket_spawn_z = tuple(basket_spawn_z)
        if env.joint_coord_count != COORDS_PER_WORLD or env.joint_dof_count != DOFS_PER_WORLD:
            raise RuntimeError(
                "Unexpected Aloha+baskets+targets layout: "
                f"coords={env.joint_coord_count}, dofs={env.joint_dof_count}"
            )
        joint_labels = tuple(label.split("/")[-1] for label in env.joint_label)
        moving_names = tuple(joint_labels[index] for index in CONTROLLED_Q)
        if moving_names != ROBOT_JOINT_NAMES:
            raise RuntimeError(f"Aloha controlled-joint order changed: {moving_names}")

        main = newton.ModelBuilder(up_axis=newton.Axis.Z)
        main.replicate(env, world_count=self.num_envs, spacing=(0.0, 0.0, 0.0))
        self.model = main.finalize(device=self.device)

        ke = self.model.joint_target_ke.numpy().reshape(self.num_envs, DOFS_PER_WORLD)
        kd = self.model.joint_target_kd.numpy().reshape(self.num_envs, DOFS_PER_WORLD)
        ke[:, :ROBOT_DOFS] = 1000.0
        kd[:, :ROBOT_DOFS] = 200.0
        self.model.joint_target_ke.assign(ke.reshape(-1))
        self.model.joint_target_kd.assign(kd.reshape(-1))

        self.state_0 = self.model.state()
        self.state_1 = self.model.state()
        self.control = self.model.control()
        self.solver = newton.solvers.SolverMuJoCo(
            self.model, njmax=512, nconmax=int(nconmax)
        )
        pair_count = int(self.solver.mjw_model.nxn_geom_pair_filtered.shape[0])
        pair_count_per_world = (pair_count + self.num_envs - 1) // self.num_envs
        capacity = self.solver.mjw_data.naconmax // self.solver.mjw_data.nworld
        if pair_count_per_world > capacity:
            raise RuntimeError(
                "MJWarp broadphase capacity too small per world: "
                f"{capacity} < {pair_count_per_world}"
            )
        newton.eval_fk(self.model, self.model.joint_q, self.model.joint_qd, self.state_0)

        mapping_device = wp.to_torch(self.solver.mjc_geom_to_newton_shape)[0].long()
        mapping = mapping_device.cpu()
        labels = self.model.shape_label
        table_geoms = [
            geom for geom, shape in enumerate(mapping.tolist())
            if shape >= 0 and labels[shape].split("/")[-1] == "tabletop_collision"
        ]
        if len(table_geoms) != 1:
            raise RuntimeError(f"Expected one tabletop collision geom, got {table_geoms}")
        self._table_geom = int(table_geoms[0])
        shape_body = wp.to_torch(self.model.shape_body).long()
        self._geom_body = torch.full_like(mapping_device, -1)
        mapped = mapping_device >= 0
        self._geom_body[mapped] = shape_body[mapping_device[mapped]]

        self._reset_world_mask = wp.zeros(
            self.num_envs + 1, dtype=wp.bool, device=self.device
        )
        self._reset_world_mask_torch = wp.to_torch(self._reset_world_mask)
        self._graphs = None
        self._graph_flip = 0
        if use_cuda_graph and self.device.is_cuda:
            self.solver.step(self.state_0, self.state_1, self.control, None, self.physics_dt)
            self.solver.step(self.state_1, self.state_0, self.control, None, self.physics_dt)
            wp.synchronize_device(self.device)
            with wp.ScopedCapture(self.device) as capture_a:
                self.solver.step(self.state_0, self.state_1, self.control, None, self.physics_dt)
            with wp.ScopedCapture(self.device) as capture_b:
                self.solver.step(self.state_1, self.state_0, self.control, None, self.physics_dt)
            self._graphs = (capture_a.graph, capture_b.graph)
            self.state_0.joint_q.assign(self.model.joint_q)
            self.state_0.joint_qd.assign(self.model.joint_qd)
            newton.eval_fk(self.model, self.state_0.joint_q, self.state_0.joint_qd, self.state_0)

        self._joint_q = wp.to_torch(self.state_0.joint_q).view(self.num_envs, COORDS_PER_WORLD)
        self._joint_qd = wp.to_torch(self.state_0.joint_qd).view(self.num_envs, DOFS_PER_WORLD)
        self._joint_q_1 = wp.to_torch(self.state_1.joint_q).view(self.num_envs, COORDS_PER_WORLD)
        self._joint_qd_1 = wp.to_torch(self.state_1.joint_qd).view(self.num_envs, DOFS_PER_WORLD)
        self._target_q = wp.to_torch(self.control.joint_target_q).view(self.num_envs, COORDS_PER_WORLD)
        self._target_q.copy_(self._joint_q)

        body_labels = tuple(
            label.split("/")[-1] for label in self.model.body_label[: self._bodies_per_world]
        )
        self._left_ee_body = body_labels.index("fl_link6")
        self._right_ee_body = body_labels.index("fr_link6")
        self._body_labels = body_labels
        self._joint_labels = joint_labels
        self._physical_action = torch.zeros(
            self.num_envs, 14, dtype=torch.float32, device=self.torch_device
        )
        self._physical_action[:, 6] = 0.04
        self._physical_action[:, 13] = 0.04
        self._generation = 0

    def set_action_targets(self, action: torch.Tensor) -> None:
        action = torch.as_tensor(action, dtype=torch.float32, device=self.torch_device)
        if tuple(action.shape) != (self.num_envs, 14):
            raise ValueError(f"Expected physical action {(self.num_envs, 14)}, got {tuple(action.shape)}")
        if not torch.isfinite(action).all():
            raise ValueError("Physical actions must be finite")
        self._physical_action.copy_(action)
        self._target_q[:, LEFT_ARM_Q] = action[:, :6]
        self._target_q[:, LEFT_GRIPPER_Q] = action[:, 6:7]
        self._target_q[:, RIGHT_ARM_Q] = action[:, 7:13]
        self._target_q[:, RIGHT_GRIPPER_Q] = action[:, 13:14]

    def step(self) -> None:
        self.state_0.clear_forces()
        if self._graphs is not None:
            wp.capture_launch(self._graphs[self._graph_flip])
            self._graph_flip = 1 - self._graph_flip
        else:
            self.solver.step(self.state_0, self.state_1, self.control, None, self.physics_dt)
        self.state_0, self.state_1 = self.state_1, self.state_0
        self._joint_q, self._joint_q_1 = self._joint_q_1, self._joint_q
        self._joint_qd, self._joint_qd_1 = self._joint_qd_1, self._joint_qd
        self._generation += 1

    @staticmethod
    def _coord_start(choice: int, *, target: bool) -> int:
        object_index = NUM_BASKETS + choice if target else choice
        return ROBOT_COORDS + object_index * OBJECT_COORDS

    @staticmethod
    def _dof_start(choice: int, *, target: bool) -> int:
        object_index = NUM_BASKETS + choice if target else choice
        return ROBOT_DOFS + object_index * OBJECT_DOFS

    def reset_envs(
        self,
        env_ids: torch.Tensor,
        *,
        basket_choice: torch.Tensor,
        target_choice: torch.Tensor,
        basket_pose: torch.Tensor,
        target_pose: torch.Tensor,
    ) -> None:
        env_ids = torch.as_tensor(env_ids, dtype=torch.long, device=self.torch_device)
        count = env_ids.numel()
        for value in (basket_choice, target_choice, basket_pose, target_pose):
            if value.shape[0] != count:
                raise ValueError("Reset tensors must have one row per env id")
        q, qd = self._joint_q, self._joint_qd
        q[env_ids, :ROBOT_COORDS] = 0.0
        gripper_q = torch.as_tensor(
            LEFT_GRIPPER_Q + RIGHT_GRIPPER_Q, device=self.torch_device
        )
        q[env_ids[:, None], gripper_q] = 0.04
        qd[env_ids] = 0.0
        identity = q.new_tensor((0.0, 0.0, 0.0, 1.0))
        for choice in range(NUM_BASKETS):
            start = self._coord_start(choice, target=False)
            q[env_ids, start : start + 3] = q.new_tensor((1.2 + 0.2 * choice, 0.0, 0.15))
            q[env_ids, start + 3 : start + 7] = identity
            selected = basket_choice.to(self.torch_device).long() == choice
            ids = env_ids[selected]
            if ids.numel():
                q[ids, start : start + 7] = basket_pose[selected]
        for choice in range(NUM_TARGETS):
            start = self._coord_start(choice, target=True)
            q[env_ids, start : start + 3] = q.new_tensor((1.6 + 0.2 * choice, 0.0, 0.15))
            q[env_ids, start + 3 : start + 7] = identity
            selected = target_choice.to(self.torch_device).long() == choice
            ids = env_ids[selected]
            if ids.numel():
                q[ids, start : start + 7] = target_pose[selected]
        self._target_q[env_ids, :ROBOT_COORDS] = q[env_ids, :ROBOT_COORDS]
        self._physical_action[env_ids] = 0.0
        self._physical_action[env_ids, 6] = 0.04
        self._physical_action[env_ids, 13] = 0.04
        self._reset_world_mask_torch.zero_()
        self._reset_world_mask_torch[env_ids] = True
        self.solver.reset(self.state_0, world_mask=self._reset_world_mask, flags=0)
        newton.eval_fk(self.model, self.state_0.joint_q, self.state_0.joint_qd, self.state_0)
        self._generation += 1

    def _variant_state(self, *, target: bool) -> tuple[torch.Tensor, torch.Tensor]:
        count = NUM_TARGETS if target else NUM_BASKETS
        poses, twists = [], []
        for choice in range(count):
            q_start = self._coord_start(choice, target=target)
            qd_start = self._dof_start(choice, target=target)
            poses.append(self._joint_q[:, q_start : q_start + OBJECT_COORDS])
            twists.append(self._joint_qd[:, qd_start : qd_start + OBJECT_DOFS])
        return torch.stack(poses, dim=1), torch.stack(twists, dim=1)

    def read_contacts(
        self, target_choice: torch.Tensor, basket_choice: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        table = torch.zeros(self.num_envs, dtype=torch.bool, device=self.torch_device)
        basket = torch.zeros_like(table)
        max_penetration = torch.zeros(self.num_envs, dtype=torch.float32, device=self.torch_device)
        nacon = int(wp.to_torch(self.solver.mjw_data.nacon)[0].item())
        nacon = min(nacon, int(self.solver.mjw_data.naconmax))
        if nacon <= 0:
            return table, basket, max_penetration
        contact = self.solver.mjw_data.contact
        geoms = wp.to_torch(contact.geom)[:nacon].long()
        worlds = wp.to_torch(contact.worldid)[:nacon].long()
        distances = wp.to_torch(contact.dist)[:nacon]
        types = wp.to_torch(contact.type)[:nacon].long()
        valid = (
            (worlds >= 0) & (worlds < self.num_envs)
            & (geoms >= 0).all(dim=-1) & (distances <= 0.0)
            & ((types & 1) != 0)
        )
        if not valid.any():
            return table, basket, max_penetration
        geoms, worlds, distances = geoms[valid], worlds[valid], distances[valid]
        bodies = self._geom_body[geoms]
        target_ids = torch.as_tensor(
            self._target_body_local, device=self.torch_device
        )[target_choice[worlds].long()]
        basket_ids = torch.as_tensor(
            self._basket_body_local, device=self.torch_device
        )[basket_choice[worlds].long()]
        target_side0 = bodies[:, 0] == target_ids
        target_side1 = bodies[:, 1] == target_ids
        table_hit = (target_side0 & (geoms[:, 1] == self._table_geom)) | (
            target_side1 & (geoms[:, 0] == self._table_geom)
        )
        basket_hit = (target_side0 & (bodies[:, 1] == basket_ids)) | (
            target_side1 & (bodies[:, 0] == basket_ids)
        )
        if table_hit.any():
            table[worlds[table_hit]] = True
        if basket_hit.any():
            basket[worlds[basket_hit]] = True
        penetration = torch.clamp(-distances, min=0.0)
        max_penetration.scatter_reduce_(
            0, worlds, penetration, reduce="amax", include_self=True
        )
        return table, basket, max_penetration

    def read_state(self) -> dict[str, torch.Tensor]:
        basket_pose, basket_twist = self._variant_state(target=False)
        target_pose, target_twist = self._variant_state(target=True)
        body_q = wp.to_torch(self.state_0.body_q).view(
            self.num_envs, self._bodies_per_world, 7
        )
        q, qd = self._joint_q, self._joint_qd
        controlled_q = torch.cat((
            q[:, LEFT_ARM_Q], q[:, LEFT_GRIPPER_Q].mean(-1, keepdim=True),
            q[:, RIGHT_ARM_Q], q[:, RIGHT_GRIPPER_Q].mean(-1, keepdim=True),
        ), dim=-1)
        controlled_qd = torch.cat((
            qd[:, LEFT_ARM_Q], qd[:, LEFT_GRIPPER_Q].mean(-1, keepdim=True),
            qd[:, RIGHT_ARM_Q], qd[:, RIGHT_GRIPPER_Q].mean(-1, keepdim=True),
        ), dim=-1)
        return {
            "controlled_qpos": controlled_q,
            "controlled_qvel": controlled_qd,
            "physical_action": self._physical_action,
            "left_ee_pose": body_q[:, self._left_ee_body],
            "right_ee_pose": body_q[:, self._right_ee_body],
            "basket_pose_variants": basket_pose,
            "basket_twist_variants": basket_twist,
            "target_pose_variants": target_pose,
            "target_twist_variants": target_twist,
        }

    def anchor_selected_objects(
        self,
        env_ids: torch.Tensor,
        choices: torch.Tensor,
        pose: torch.Tensor,
        *,
        target: bool,
    ) -> None:
        """Write grasp-stabilized rigid poses into Newton-owned state buffers.

        This mirrors the established adjust-bottle migration mechanism. The
        runtime separately records acquisition/release and never uses this
        helper to alter the official task-success predicate.
        """

        env_ids = torch.as_tensor(env_ids, dtype=torch.long, device=self.torch_device)
        choices = torch.as_tensor(choices, dtype=torch.long, device=self.torch_device)
        pose = torch.as_tensor(pose, dtype=torch.float32, device=self.torch_device)
        count = NUM_TARGETS if target else NUM_BASKETS
        if choices.shape != (env_ids.numel(),):
            raise ValueError("choices must contain one value per env id")
        if pose.shape != (env_ids.numel(), 7):
            raise ValueError("pose must contain one xyzw rigid pose per env id")
        if ((choices < 0) | (choices >= count)).any():
            raise ValueError("object choices are outside the active variant range")
        if not torch.isfinite(pose).all():
            raise ValueError("anchored object poses must be finite")
        for choice in range(count):
            selected = choices == choice
            selected_ids = env_ids[selected]
            if selected_ids.numel() == 0:
                continue
            q_start = self._coord_start(choice, target=target)
            qd_start = self._dof_start(choice, target=target)
            self._joint_q[selected_ids, q_start : q_start + OBJECT_COORDS] = pose[selected]
            self._joint_qd[selected_ids, qd_start : qd_start + OBJECT_DOFS] = 0.0
        newton.eval_fk(
            self.model,
            self.state_0.joint_q,
            self.state_0.joint_qd,
            self.state_0,
        )
        self._generation += 1

    @property
    def generation(self) -> int:
        return self._generation

    def describe_physics(self) -> dict[str, object]:
        return {
            "num_envs": self.num_envs,
            "device": str(self.device),
            "physics_dt": self.physics_dt,
            "quaternion_order": "xyzw",
            "coords_per_world": COORDS_PER_WORLD,
            "dofs_per_world": DOFS_PER_WORLD,
            "action": "14 absolute qpos: left arm6/gripper1/right arm6/gripper1",
            "contacts": "MJWarp manifold; constraint contacts with dist <= 0",
            "joint_names": self._joint_labels,
            "body_names": self._body_labels,
        }

    def close(self) -> None:
        return None
