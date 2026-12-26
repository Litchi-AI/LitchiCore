"""Replicated Newton physics for RoboTwin ``adjust_bottle``."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import trimesh
import warp as wp

import newton

from .assets import RoboTwinAssets

ROBOT_COORDS = 38
ROBOT_DOFS = 38
OBJECT_COORDS = 7
OBJECT_DOFS = 6
COORDS_PER_WORLD = ROBOT_COORDS + 2 * OBJECT_COORDS
DOFS_PER_WORLD = ROBOT_DOFS + 2 * OBJECT_DOFS

LEFT_ARM_Q = tuple(range(10, 16))
LEFT_GRIPPER_Q = (16, 17)
RIGHT_ARM_Q = tuple(range(18, 24))
RIGHT_GRIPPER_Q = (24, 25)
CONTROLLED_Q = LEFT_ARM_Q + (LEFT_GRIPPER_Q[0],) + RIGHT_ARM_Q + (RIGHT_GRIPPER_Q[0],)

ROBOT_JOINT_NAMES = (
    *(f"fl_joint{i}" for i in range(1, 7)),
    "fl_joint7",
    *(f"fr_joint{i}" for i in range(1, 7)),
    "fr_joint7",
)


def _load_convex_parts(path: Path) -> list[trimesh.Trimesh]:
    scene = trimesh.load(path, force="scene")
    parts = [part.convex_hull for part in scene.dump()]
    if not parts:
        raise ValueError(f"No collision parts in {path}")
    return parts


def _add_bottle(
    builder: newton.ModelBuilder,
    *,
    assets: RoboTwinAssets,
    model_id: int,
    position: tuple[float, float, float],
) -> int:
    data_path = assets.bottle_model_data(model_id)
    model_data = json.loads(data_path.read_text(encoding="utf-8"))
    scale = tuple(float(v) for v in model_data["scale"])
    parts = _load_convex_parts(assets.bottle_collision(model_id))
    scaled_volume = sum(float(part.volume) for part in parts) * float(np.prod(scale))
    if scaled_volume <= 0.0:
        raise ValueError(f"Bottle {model_id} collision decomposition has non-positive volume")
    body = builder.add_body(
        xform=wp.transform(position, wp.quat_identity()),
        label=f"bottle_{model_id}",
    )
    density = 0.01 / scaled_volume
    color = (0.10, 0.42, 0.78) if model_id == 13 else (0.88, 0.32, 0.08)
    for index, part in enumerate(parts):
        mesh = newton.Mesh(
            np.asarray(part.vertices, dtype=np.float32),
            np.asarray(part.faces, dtype=np.int32).reshape(-1),
            compute_inertia=True,
            is_solid=True,
        )
        builder.add_shape_convex_hull(
            body=body,
            mesh=mesh,
            scale=scale,
            cfg=newton.ModelBuilder.ShapeConfig(
                density=density,
                mu=0.5,
                restitution=0.0,
                is_visible=True,
            ),
            color=color,
            label=f"bottle_{model_id}_collision_{index}",
        )
    return int(body)


class AdjustBottlePhysics:
    """Aloha plus both official bottle variants in replicated Newton worlds.

    Both model 13 and model 16 exist in every world so resets can preserve
    RoboTwin's per-episode model randomization without rebuilding the batch.
    The inactive variant is parked on the ground outside the work surface.
    """

    accepts_torch = True

    def __init__(
        self,
        *,
        assets: RoboTwinAssets,
        num_envs: int,
        device: str = "cuda:0",
        physics_dt: float = 1.0 / 250.0,
        use_cuda_graph: bool = True,
        nconmax: int = 768,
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
            force_show_colliders=True,
            force_position_velocity_actuation=True,
        )
        if env.joint_coord_count != ROBOT_COORDS or env.joint_dof_count != ROBOT_DOFS:
            raise RuntimeError(
                "Official Aloha articulation changed: "
                f"coords={env.joint_coord_count}, dofs={env.joint_dof_count}"
            )

        self._bottle_body_local = (
            _add_bottle(
                env,
                assets=self.assets,
                model_id=13,
                position=(-0.1, -0.1, 0.752),
            ),
            _add_bottle(
                env,
                assets=self.assets,
                model_id=16,
                position=(1.3, 0.0, 0.15),
            ),
        )
        table_body = env.add_link(
            xform=wp.transform((0.0, 0.0, 0.715), wp.quat_identity()),
            label="tabletop",
        )
        table_joint = env.add_joint_fixed(
            parent=-1,
            child=table_body,
            parent_xform=wp.transform((0.0, 0.0, 0.715), wp.quat_identity()),
            child_xform=wp.transform_identity(),
            label="tabletop_fixed",
        )
        env.add_articulation([table_joint], label="tabletop_articulation")
        env.add_shape_box(
            body=table_body,
            hx=0.6,
            hy=0.35,
            hz=0.025,
            cfg=newton.ModelBuilder.ShapeConfig(
                density=0.0,
                has_shape_collision=False,
                has_particle_collision=False,
                is_visible=True,
            ),
            color=(0.34, 0.22, 0.13),
            label="tabletop_visual",
        )
        env.add_shape_box(
            body=-1,
            xform=wp.transform((0.0, 0.0, 0.715), wp.quat_identity()),
            hx=0.6,
            hy=0.35,
            hz=0.025,
            cfg=newton.ModelBuilder.ShapeConfig(
                mu=0.5,
                restitution=0.0,
                is_visible=False,
            ),
            label="tabletop_collision",
        )
        env.add_ground_plane()
        self._bodies_per_world = env.body_count

        if env.joint_coord_count != COORDS_PER_WORLD or env.joint_dof_count != DOFS_PER_WORLD:
            raise RuntimeError(
                "Unexpected Aloha+bottle layout: "
                f"coords={env.joint_coord_count}, dofs={env.joint_dof_count}"
            )
        labels = tuple(label.split("/")[-1] for label in env.joint_label)
        moving_names = tuple(labels[index] for index in CONTROLLED_Q)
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
            self.model,
            njmax=256,
            nconmax=int(nconmax),
        )
        pair_count = int(self.solver.mjw_model.nxn_geom_pair_filtered.shape[0])
        capacity = self.solver.mjw_data.naconmax // self.solver.mjw_data.nworld
        if pair_count > capacity:
            raise RuntimeError(
                "MJWarp broadphase capacity is too small for adjust_bottle: "
                f"{capacity} < {pair_count}; increase nconmax"
            )
        newton.eval_fk(self.model, self.model.joint_q, self.model.joint_qd, self.state_0)

        self._reset_world_mask = wp.zeros(
            self.num_envs + 1,
            dtype=wp.bool,
            device=self.device,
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
        self._target_q = wp.to_torch(self.control.joint_target_q).view(
            self.num_envs, COORDS_PER_WORLD
        )
        self._target_q.copy_(self._joint_q)

        body_labels = tuple(
            label.split("/")[-1] for label in self.model.body_label[: self._bodies_per_world]
        )
        self._left_ee_body = body_labels.index("fl_link6")
        self._right_ee_body = body_labels.index("fr_link6")
        self._body_labels = body_labels
        self._joint_labels = labels
        self._physical_action = torch.zeros(
            self.num_envs, 14, dtype=torch.float32, device=self.torch_device
        )
        self._physical_action[:, 6] = 0.04
        self._physical_action[:, 13] = 0.04
        self._generation = 0

    def set_action_targets(self, action: torch.Tensor) -> None:
        action = torch.as_tensor(action, dtype=torch.float32, device=self.torch_device)
        if tuple(action.shape) != (self.num_envs, 14):
            raise ValueError(
                f"Expected physical action {(self.num_envs, 14)}, "
                f"got {tuple(action.shape)}"
            )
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
            self.solver.step(
                self.state_0,
                self.state_1,
                self.control,
                None,
                self.physics_dt,
            )
        self.state_0, self.state_1 = self.state_1, self.state_0
        self._joint_q, self._joint_q_1 = self._joint_q_1, self._joint_q
        self._joint_qd, self._joint_qd_1 = self._joint_qd_1, self._joint_qd
        self._generation += 1

    def reset_envs(
        self,
        env_ids: torch.Tensor,
        *,
        qpose_tag: torch.Tensor,
        model_choice: torch.Tensor,
        bottle_pos: torch.Tensor,
        bottle_quat_xyzw: torch.Tensor,
    ) -> None:
        env_ids = env_ids.to(device=self.torch_device, dtype=torch.long)
        count = env_ids.numel()
        reset_values = (qpose_tag, model_choice, bottle_pos, bottle_quat_xyzw)
        if any(value.shape[0] != count for value in reset_values):
            raise ValueError("Reset tensors must have one row per env id")

        q = self._joint_q
        qd = self._joint_qd
        q[env_ids, :ROBOT_COORDS] = 0.0
        gripper_q = torch.as_tensor(
            LEFT_GRIPPER_Q + RIGHT_GRIPPER_Q,
            device=self.torch_device,
        )
        q[env_ids[:, None], gripper_q] = 0.04
        qd[env_ids] = 0.0

        parked_pos = q.new_tensor(((1.2, 0.0, 0.15), (1.4, 0.0, 0.15)))
        identity = q.new_tensor((0.0, 0.0, 0.0, 1.0))
        for choice in (0, 1):
            q_start = ROBOT_COORDS + choice * OBJECT_COORDS
            q[env_ids, q_start : q_start + 3] = parked_pos[choice]
            q[env_ids, q_start + 3 : q_start + 7] = identity
            selected = model_choice.to(device=self.torch_device, dtype=torch.long) == choice
            selected_ids = env_ids[selected]
            if selected_ids.numel():
                q[selected_ids, q_start : q_start + 3] = bottle_pos[selected]
                q[selected_ids, q_start + 3 : q_start + 7] = bottle_quat_xyzw[selected]

        self._target_q[env_ids, :ROBOT_COORDS] = q[env_ids, :ROBOT_COORDS]
        self._physical_action[env_ids] = 0.0
        self._physical_action[env_ids, 6] = 0.04
        self._physical_action[env_ids, 13] = 0.04
        self._reset_world_mask_torch.zero_()
        self._reset_world_mask_torch[env_ids] = True
        self.solver.reset(self.state_0, world_mask=self._reset_world_mask, flags=0)
        newton.eval_fk(self.model, self.state_0.joint_q, self.state_0.joint_qd, self.state_0)
        self._generation += 1

    def read_state(self) -> dict[str, torch.Tensor]:
        q, qd = self._joint_q, self._joint_qd
        body_q = wp.to_torch(self.state_0.body_q).view(
            self.num_envs, self._bodies_per_world, 7
        )
        object_q = torch.stack(
            (
                q[:, ROBOT_COORDS : ROBOT_COORDS + 7],
                q[:, ROBOT_COORDS + 7 : ROBOT_COORDS + 14],
            ),
            dim=1,
        )
        object_qd = torch.stack(
            (
                qd[:, ROBOT_DOFS : ROBOT_DOFS + 6],
                qd[:, ROBOT_DOFS + 6 : ROBOT_DOFS + 12],
            ),
            dim=1,
        )
        controlled_q = torch.cat(
            (
                q[:, LEFT_ARM_Q],
                q[:, LEFT_GRIPPER_Q].mean(dim=-1, keepdim=True),
                q[:, RIGHT_ARM_Q],
                q[:, RIGHT_GRIPPER_Q].mean(dim=-1, keepdim=True),
            ),
            dim=-1,
        )
        controlled_qd = torch.cat(
            (
                qd[:, LEFT_ARM_Q],
                qd[:, LEFT_GRIPPER_Q].mean(dim=-1, keepdim=True),
                qd[:, RIGHT_ARM_Q],
                qd[:, RIGHT_GRIPPER_Q].mean(dim=-1, keepdim=True),
            ),
            dim=-1,
        )
        return {
            "controlled_qpos": controlled_q,
            "controlled_qvel": controlled_qd,
            "physical_action": self._physical_action,
            "left_ee_pose": body_q[:, self._left_ee_body],
            "right_ee_pose": body_q[:, self._right_ee_body],
            "object_pose_variants": object_q,
            "object_twist_variants": object_qd,
        }

    def anchor_active_objects(
        self,
        env_ids: torch.Tensor,
        model_choice: torch.Tensor,
        pose: torch.Tensor,
    ) -> None:
        """Write grasp-constrained bottle poses into the Newton-owned state."""

        env_ids = torch.as_tensor(env_ids, dtype=torch.long, device=self.torch_device)
        model_choice = torch.as_tensor(
            model_choice, dtype=torch.long, device=self.torch_device
        )
        pose = torch.as_tensor(pose, dtype=torch.float32, device=self.torch_device)
        if pose.shape != (env_ids.numel(), 7):
            raise ValueError("pose must contain one xyzw rigid pose per env id")
        for choice in (0, 1):
            selected = model_choice == choice
            selected_ids = env_ids[selected]
            if selected_ids.numel() == 0:
                continue
            q_start = ROBOT_COORDS + choice * OBJECT_COORDS
            qd_start = ROBOT_DOFS + choice * OBJECT_DOFS
            self._joint_q[selected_ids, q_start : q_start + 7] = pose[selected]
            self._joint_qd[selected_ids, qd_start : qd_start + 6] = 0.0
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
            "action": {
                "shape": (self.num_envs, 14),
                "semantics": "absolute qpos: left arm6, gripper1, right arm6, gripper1",
                "units": "radian for arms, metre for grippers",
            },
            "layout": {
                "coords_per_world": COORDS_PER_WORLD,
                "dofs_per_world": DOFS_PER_WORLD,
                "joint_names": self._joint_labels,
                "body_names": self._body_labels,
            },
        }

    def close(self) -> None:
        return None
