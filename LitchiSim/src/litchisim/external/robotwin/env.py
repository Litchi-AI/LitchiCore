"""Torch-batched RoboTwin clean-state migration over litchisim.physical/v1.

This is a new fixed-cadence MDP, not the source demonstration/planner API.
Source task semantics and explicit migration differences are in NOTICE.md.
"""

from __future__ import annotations

from collections import OrderedDict
import hashlib
import json
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

from litchisim.engine.physical import ArticulationSpec, BackendConfig

from .._poses import offset, physical_pose
from .assets import DEFAULT_ASSET_DIR, DATASET_REVISION, SOURCE_REVISION
from . import scene, tasks


class RoboTwinEnv(gym.Env):
    """Full ALOHA-AgileX robot, primitive tasks and no automatic episode reset.

    All public numeric arrays are batch-first float32 Torch tensors. Geometry
    changes invalidate physical views and increment ``generation``. RGB full
    resets resample size; selected resets keep the built world's geometry.
    """

    metadata = {"render_modes": []}

    def __init__(self, task="StackBlocksTwo", *, num_envs=1, device="cpu", asset_dir=None,
                 obs_mode="state", reward_mode="sparse", controller_id="pd_joint_pos", render_mode=None):
        if task not in tasks.TASKS:
            raise ValueError(f"Unsupported RoboTwin task: {task}")
        if not isinstance(num_envs, int) or isinstance(num_envs, bool) or num_envs < 1:
            raise ValueError("num_envs must be a positive integer")
        if obs_mode not in {"state", "state_dict"} or reward_mode not in {"none", "sparse"}:
            raise ValueError("Use state/state_dict observations and none/sparse rewards")
        if controller_id != "pd_joint_pos" or render_mode is not None:
            raise ValueError("This profile supports state-only pd_joint_pos control")
        self.task, self.profile = task, tasks.TASKS[task]
        self.num_envs, self.device = num_envs, torch.device(device)
        self.obs_mode, self.reward_mode, self.controller_id = obs_mode, reward_mode, controller_id
        self.asset_dir = Path(asset_dir) if asset_dir is not None else DEFAULT_ASSET_DIR
        self._verify_assets()
        self.robot_config = json.loads((self.asset_dir / "robot.json").read_text())
        self.dof_names = tuple(self.robot_config["dof_names"])
        self.object_names = self.profile["actors"]
        self.single_action_space = self._action_space(None)
        self.action_space = self._action_space(num_envs)
        self.single_observation_space = self._observation_space(None)
        self.observation_space = self._observation_space(num_envs)
        self._action_low = torch.as_tensor(self.single_action_space.low, device=self.device)
        self._action_high = torch.as_tensor(self.single_action_space.high, device=self.device)
        self.backend = None
        self.generation = 0
        self._rng = np.random.default_rng()
        self.gripper_command = torch.ones((num_envs, 2), device=self.device)

    def _verify_assets(self):
        manifest_file = self.asset_dir / "manifest.json"
        if not manifest_file.is_file():
            raise FileNotFoundError(f"Prepare the official RoboTwin asset closure first: {manifest_file}")
        manifest = json.loads(manifest_file.read_text())
        if manifest["source_revision"] != SOURCE_REVISION or manifest["dataset_revision"] != DATASET_REVISION:
            raise ValueError("Asset manifest does not match this source profile")
        if {entry["path"] for entry in manifest["generated"]} != {"robot.json", "aloha_agilex.xml"}:
            raise ValueError("Asset manifest must identify robot.json and aloha_agilex.xml")
        for entry in manifest["files"] + manifest["generated"]:
            path = self.asset_dir / entry["path"]
            with path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            if path.stat().st_size != entry["bytes"] or digest != entry["sha256"]:
                raise ValueError(f"Asset does not match manifest: {entry['path']}")

    @staticmethod
    def _action_space(count):
        low = np.array([-10.] * 6 + [0.] + [-10.] * 6 + [0.], dtype=np.float32)
        high = np.array([10.] * 6 + [1.] + [10.] * 6 + [1.], dtype=np.float32)
        if count is not None:
            low, high = np.tile(low, (count, 1)), np.tile(high, (count, 1))
        return gym.spaces.Box(low, high, dtype=np.float32)

    def _observation_space(self, count):
        def box(*shape):
            return gym.spaces.Box(-np.inf, np.inf, shape=(() if count is None else (count,)) + shape, dtype=np.float32)
        dofs, objects = len(self.dof_names), len(self.object_names)
        if self.obs_mode == "state":
            return box(2 * dofs + 16 + 13 * objects)
        return gym.spaces.Dict(OrderedDict(
            agent=gym.spaces.Dict(OrderedDict(qpos=box(dofs), qvel=box(dofs), gripper_command=box(2))),
            extra=gym.spaces.Dict(OrderedDict(left_tcp_pose=box(7), right_tcp_pose=box(7),
                                             object_pose=box(objects, 7), half_size=box(objects, 3), color=box(objects, 3)))))

    def _indices(self, env_idx):
        if env_idx is None:
            return torch.arange(self.num_envs, device=self.device)
        rows = torch.as_tensor(env_idx, device=self.device)
        if rows.ndim != 1 or rows.dtype not in (torch.int32, torch.int64):
            raise ValueError("env_idx must be a one-dimensional integer array")
        if not len(rows) or (rows < 0).any() or (rows >= self.num_envs).any() or rows.unique().numel() != len(rows):
            raise ValueError("env_idx must contain nonempty unique indices inside the batch")
        return rows.to(torch.long)

    def _build(self, samples):
        from litchisim.engine.physical import PhysicalBackend

        if self.backend is not None:
            self.backend.close()
        # 250 Hz physics is source-aligned. The 15-substep fixed hold is this
        # migration's policy cadence, not source take_action's variable TOPP.
        self.backend = PhysicalBackend(BackendConfig(timestep=15 / 250, substeps=15, ground_friction=.5,
                                                     njmax=2000, nconmax=600), self.device)
        pose = np.array(self.robot_config["robot_pose"][0], dtype=np.float64)
        pose[3:] /= np.linalg.norm(pose[3:])
        self._robot_pose = torch.as_tensor(pose, dtype=torch.float32, device=self.device)
        for index, sample in enumerate(samples):
            world = self.backend.scene.add_world()
            table = self.backend.scene.add_rigid(world, scene.table())
            wall = self.backend.scene.add_rigid(world, scene.wall())
            objects = tuple(self.backend.scene.add_rigid(world, spec) for spec in scene.objects(self.task, self.object_names, sample))
            robot = self.backend.scene.add_articulation(world, ArticulationSpec(
                "aloha_agilex", str(self.asset_dir / "aloha_agilex.xml"), root_mode="fixed",
                position=tuple(pose[:3]), rotation_xyzw=tuple((*pose[4:], pose[3]))))
        self.actor_handles, self.robot_handle = (table, wall, *objects), robot
        self.backend.finalize()
        metadata = self.backend.metadata(robot)
        if set(metadata.dof_names) != set(self.dof_names):
            raise ValueError("Imported robot DoFs differ from the pinned asset manifest")
        self._dof_indices = torch.tensor([metadata.dof_names.index(name) for name in self.dof_names], device=self.device)
        self._arm_indices = tuple(torch.tensor([metadata.dof_names.index(name) for name in arm], device=self.device)
                                  for arm in self.robot_config["arm_joints_name"])
        self._grippers = []
        for group in self.robot_config["gripper_name"]:
            joints = [(group["base"], 1., 0.), *group["mimic"]]
            self._grippers.append(tuple((metadata.dof_names.index(name), float(scale), float(bias)) for name, scale, bias in joints))
        self._tcp_indices = tuple(metadata.body_names.index(name) for name in self.robot_config["move_group"])
        self.half_sizes = torch.as_tensor(np.stack([sample["half_sizes"] for sample in samples]), device=self.device)
        self.colors = torch.as_tensor(np.stack([sample["colors"] for sample in samples]), device=self.device)
        self.generation += 1

    @staticmethod
    def _write_pose(state, rows, pose):
        state.root_position[rows] = pose[..., :3]
        state.root_rotation[rows] = torch.cat((pose[..., 4:], pose[..., 3:4]), -1)
        state.root_linear_velocity[rows] = 0
        state.root_angular_velocity[rows] = 0

    def _set_gripper_targets(self, rows):
        low, high = self.robot_config["gripper_scale"]
        commands = self.backend.commands(self.robot_handle)
        for arm, joints in enumerate(self._grippers):
            value = low + (high - low) * self.gripper_command[rows, arm]
            for index, scale, bias in joints:
                commands[rows, index] = scale * value + bias

    def reset(self, *, seed=None, options=None):
        options = {} if options is None else options
        if set(options) - {"env_idx", "reconfigure"}:
            raise ValueError("Supported reset options are env_idx and reconfigure")
        if "reconfigure" in options and not isinstance(options["reconfigure"], bool):
            raise ValueError("reconfigure must be boolean")
        rows = self._indices(options.get("env_idx"))
        full = len(rows) == self.num_envs
        rebuild = self.backend is None or options.get("reconfigure", full and self.task == "BlocksRankingRGB")
        if rebuild and not full:
            raise ValueError("Partial scene reconfiguration is unsupported")
        if seed is not None:
            if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
                raise ValueError("seed must be a nonnegative integer")
            self._rng = np.random.default_rng(seed)
        samples = [tasks.sample(self.task, self._rng) for _ in range(len(rows))]
        if rebuild:
            # A complete index permutation still maps sample geometry to the
            # corresponding physical world, rather than silently reordering it.
            world_samples = [None] * self.num_envs
            for index, sample in zip(rows.cpu().tolist(), samples):
                world_samples[index] = sample
            self._build(world_samples)
        for handle, pose in zip(self.actor_handles[:2], ((0., 0., .74, 1., 0., 0., 0.), (0., 1., 1.5, 1., 0., 0., 0.))):
            self._write_pose(self.backend.state(handle), rows, torch.tensor(pose, device=self.device))
        sampled_poses = torch.as_tensor(np.stack([sample["poses"] for sample in samples]), device=self.device)
        for index, handle in enumerate(self.actor_handles[2:]):
            self._write_pose(self.backend.state(handle), rows, sampled_poses[:, index])
        robot = self.backend.state(self.robot_handle)
        self._write_pose(robot, rows, self._robot_pose)
        robot.dof_position[rows] = 0
        robot.dof_velocity[rows] = 0
        commands = self.backend.commands(self.robot_handle)
        commands[rows] = 0
        for arm, indices in enumerate(self._arm_indices):
            values = torch.tensor(self.robot_config["homestate"][arm], dtype=torch.float32, device=self.device)
            robot.dof_position[rows[:, None], indices] = values
            commands[rows[:, None], indices] = values
        self.gripper_command[rows] = 1
        self._set_gripper_targets(rows)
        for joints in self._grippers:
            for index, _, _ in joints:
                robot.dof_position[rows, index] = commands[rows, index]
        self.backend.commit_selected_reset(rows)
        return self._observation(), self.evaluate()

    def _require_reset(self):
        if self.backend is None:
            raise RuntimeError("Call reset() before accessing simulation state")

    def _object_poses(self):
        return torch.stack([physical_pose(state.root_position, state.root_rotation)
                            for state in (self.backend.state(handle) for handle in self.actor_handles[2:])], 1)

    def evaluate(self):
        self._require_reset()
        return tasks.evaluate(self.task, self._object_poses(), self.gripper_command, self.half_sizes)

    def _observation(self):
        robot = self.backend.state(self.robot_handle)
        tcp = []
        for index in self._tcp_indices:
            pose = physical_pose(robot.body_position[:, index], robot.body_rotation[:, index])
            # Source global_trans_matrix is an X half-turn; delta_matrix is identity.
            # Its TCP adds gripper_bias along local +X.
            tcp.append(offset(pose, (self.robot_config["gripper_bias"], 0., 0.), quaternion=(0., 1., 0., 0.)))
        obs = dict(agent=dict(qpos=robot.dof_position[:, self._dof_indices], qvel=robot.dof_velocity[:, self._dof_indices],
                              gripper_command=self.gripper_command.clone()),
                   extra=dict(left_tcp_pose=tcp[0], right_tcp_pose=tcp[1], object_pose=self._object_poses(),
                              half_size=self.half_sizes.clone(), color=self.colors.clone()))
        if self.obs_mode == "state_dict":
            return obs
        return torch.cat([value.reshape(self.num_envs, -1) for group in obs.values() for value in group.values()], -1)

    def step(self, action):
        self._require_reset()
        action = torch.as_tensor(action, dtype=torch.float32, device=self.device)
        if action.shape != (self.num_envs, 14) or not torch.isfinite(action).all():
            raise ValueError("Action must be finite float32[num_envs,14]")
        action = action.clamp(self._action_low, self._action_high)
        commands = self.backend.commands(self.robot_handle)
        for arm, indices in enumerate(self._arm_indices):
            commands[:, indices] = action[:, arm * 7:arm * 7 + 6]
        self.gripper_command[:] = action[:, (6, 13)]
        rows = torch.arange(self.num_envs, device=self.device)
        self._set_gripper_targets(rows)
        # Source adds gravity + Coriolis passive-force compensation. This
        # profile implements gravity only; dynamic compensation is deferred.
        masses = self.backend.properties(self.robot_handle).mass
        force = torch.zeros((*masses.shape, 3), device=self.device)
        force[:, :, 2] = masses * 9.81
        for body in range(masses.shape[1]):
            self.backend.set_body_forces(None, self.robot_handle, body, force[:, body])
        self.backend.step()
        info = self.evaluate()
        reward = info["success"].to(torch.float32) if self.reward_mode == "sparse" else torch.zeros(self.num_envs, device=self.device)
        return self._observation(), reward, info["success"], torch.zeros_like(info["success"]), info

    def get_state_dict(self):
        """Same-configuration physical + controller snapshot, excluding RNG/time."""
        self._require_reset()
        actors = {}
        for handle in self.actor_handles:
            value = self.backend.state(handle)
            actors[handle.name] = torch.cat((physical_pose(value.root_position, value.root_rotation),
                                             value.root_linear_velocity, value.root_angular_velocity), -1)
        robot = self.backend.state(self.robot_handle)
        articulation = torch.cat((physical_pose(robot.root_position, robot.root_rotation), robot.root_linear_velocity,
                                   robot.root_angular_velocity, robot.dof_position[:, self._dof_indices],
                                   robot.dof_velocity[:, self._dof_indices]), -1)
        return dict(actors=actors, articulations=dict(aloha_agilex=articulation),
                    controller=dict(joint_target=self.backend.commands(self.robot_handle)[:, self._dof_indices],
                                    gripper_command=self.gripper_command.clone()))

    def set_state_dict(self, state, env_idx=None):
        self._require_reset()
        rows = self._indices(env_idx)
        dofs = len(self.dof_names)
        widths = dict(actors={handle.name: 13 for handle in self.actor_handles},
                      articulations=dict(aloha_agilex=13 + 2 * dofs),
                      controller=dict(joint_target=dofs, gripper_command=2))
        if set(state) != set(widths) or any(set(state[group]) != set(entries) for group, entries in widths.items()):
            raise ValueError("Snapshot keys must match this task's physical/controller schema")
        prepared = {}
        for group, entries in widths.items():
            prepared[group] = {}
            for name, width in entries.items():
                value = torch.as_tensor(state[group][name], dtype=torch.float32, device=self.device)
                if value.shape == (self.num_envs, width):
                    value = value[rows]
                elif value.shape != (len(rows), width):
                    raise ValueError(f"Invalid snapshot shape: {group}/{name}")
                if not torch.isfinite(value).all():
                    raise ValueError("Snapshot values must be finite")
                if group != "controller" and not torch.allclose(torch.linalg.vector_norm(value[:, 3:7], dim=-1),
                                                                torch.ones(len(rows), device=self.device), atol=1e-4):
                    raise ValueError("Snapshot quaternions must have unit length")
                prepared[group][name] = value
        grip = prepared["controller"]["gripper_command"]
        if (grip < 0).any() or (grip > 1).any():
            raise ValueError("Snapshot gripper commands must be within [0,1]")
        for handle in (*self.actor_handles, self.robot_handle):
            group = "articulations" if handle == self.robot_handle else "actors"
            value = prepared[group][handle.name]
            target = self.backend.state(handle)
            self._write_pose(target, rows, value[:, :7])
            target.root_linear_velocity[rows] = value[:, 7:10]
            target.root_angular_velocity[rows] = value[:, 10:13]
            if handle == self.robot_handle:
                target.dof_position[rows[:, None], self._dof_indices] = value[:, 13:13 + dofs]
                target.dof_velocity[rows[:, None], self._dof_indices] = value[:, 13 + dofs:]
        self.backend.commands(self.robot_handle)[rows[:, None], self._dof_indices] = prepared["controller"]["joint_target"]
        self.gripper_command[rows] = grip
        self.backend.commit_selected_reset(rows)

    def close(self):
        if self.backend is not None:
            self.backend.close()
            self.backend = None
