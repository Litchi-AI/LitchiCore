"""Independent Torch-batched Gymnasium host over the physical facade.

Task semantics are adapted from pinned ManiSkill; see NOTICE.md. This module
has no dependency on ManiSkill, LitChiMimic, or litchisim.rl.
"""

from __future__ import annotations

from collections import OrderedDict
import hashlib
import json
import math
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

from litchisim.engine.physical import ArticulationSpec, BackendConfig, ContactQuery, RigidSpec

from .assets import ASSET_PATHS, DEFAULT_ASSET_DIR, SOURCE_REVISION
from .controller import JOINT_NAMES, PandaController, action_space
from .._poses import offset, physical_pose, rotate
from . import scene, tasks


class ManiSkillEnv(gym.Env):
    """Raw environment: device-native batches, no autoreset or time limit.

    Physics is constructed on first reset. ``asset_dir`` is a prepared pinned
    closure (see ``python -m litchisim.external.maniskill.assets --help``).
    Scene reconfiguration replaces ``backend`` and invalidates all old views;
    ``generation`` counts successful scene builds across those replacements.
    """

    metadata = {"render_modes": []}

    def __init__(self, task="StackCube", *, num_envs=1, device="cpu", asset_dir=None,
                 obs_mode="state", reward_mode=None, controller_id="pd_joint_delta_pos",
                 robot_uids="panda_wristcam", robot_init_qpos_noise=.02,
                 reconfiguration_freq=None, render_mode=None):
        if task not in tasks.TASKS:
            raise ValueError(f"Unsupported task: {task}")
        if not isinstance(num_envs, int) or isinstance(num_envs, bool) or num_envs < 1:
            raise ValueError("num_envs must be a positive integer")
        if obs_mode not in {"state", "state_dict"}:
            raise ValueError("Only state and state_dict observations are supported")
        if robot_uids != "panda_wristcam" or render_mode is not None:
            raise ValueError("Only state-only panda_wristcam is supported")
        if not math.isfinite(robot_init_qpos_noise) or robot_init_qpos_noise < 0:
            raise ValueError("robot_init_qpos_noise must be finite and nonnegative")
        self.task, self.profile = task, tasks.TASKS[task]
        self.num_envs, self.device = num_envs, torch.device(device)
        self.obs_mode, self.controller_id = obs_mode, controller_id
        self.reward_mode = self.profile["default_reward"] if reward_mode is None else reward_mode
        supported = {"none", "sparse"} if task == "PlugCharger" else {"none", "sparse", "dense", "normalized_dense"}
        if self.reward_mode not in supported:
            raise ValueError(f"Unsupported {task} reward_mode: {self.reward_mode}")
        default_reconfigure = 1 if task == "PegInsertionSide" and num_envs == 1 else 0
        self.reconfiguration_freq = default_reconfigure if reconfiguration_freq is None else reconfiguration_freq
        if self.reconfiguration_freq not in (0, 1):
            raise ValueError("Only reconfiguration_freq=0 or 1 is supported")
        self.robot_init_qpos_noise = robot_init_qpos_noise
        self.asset_dir = Path(asset_dir) if asset_dir is not None else DEFAULT_ASSET_DIR
        self._verify_assets()
        self.single_action_space = action_space(controller_id)
        self.action_space = action_space(controller_id, num_envs)
        self.single_observation_space = self._observation_space(None)
        self.observation_space = self._observation_space(num_envs)
        self.backend = None
        self.generation = 0
        self._rng = torch.Generator(device="cpu")
        self._rng.seed()
        self._geometry = {}
        self._goal = None

    def _observation_space(self, count):
        def box(width):
            shape = (() if count is None else (count,)) + (() if width is None else (width,))
            return gym.spaces.Box(-np.inf, np.inf, shape=shape, dtype=np.float32)
        if self.obs_mode == "state":
            return box(self.profile["size"])
        return gym.spaces.Dict(OrderedDict(
            agent=gym.spaces.Dict(OrderedDict(qpos=box(9), qvel=box(9))),
            extra=gym.spaces.Dict(OrderedDict((key, box(width)) for key, width in self.profile["extra"]))))

    def _verify_assets(self):
        manifest_path = self.asset_dir / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Prepare the pinned ManiSkill assets first: {manifest_path}")
        manifest = json.loads(manifest_path.read_text())
        if manifest["source_revision"] != SOURCE_REVISION:
            raise ValueError("Asset revision does not match this task profile")
        if {item["source_path"] for item in manifest["files"]} != set(ASSET_PATHS):
            raise ValueError("Asset manifest does not contain the exact source whitelist")
        entries = [(entry["source_path"], entry) for entry in manifest["files"]]
        entries += [(entry["path"], entry) for entry in manifest["generated"]]
        if [entry["path"] for entry in manifest["generated"]] != ["panda_wristcam.xml"]:
            raise ValueError("Asset manifest must identify the generated Panda MJCF")
        for relative, entry in entries:
            data = (self.asset_dir / relative).read_bytes()
            if len(data) != entry["bytes"] or hashlib.sha256(data).hexdigest() != entry["sha256"]:
                raise ValueError(f"Asset content does not match manifest: {relative}")

    def _uniform(self, low, high, shape):
        low, high = torch.as_tensor(low), torch.as_tensor(high)
        return low + (high - low) * torch.rand(shape, generator=self._rng)

    def _build(self):
        from litchisim.engine.physical import PhysicalBackend

        if self.backend is not None:
            self.backend.close()
        geometry = {}
        if self.task == "PegInsertionSide":
            length = self._uniform(.085, .125, (self.num_envs,))
            radius = self._uniform(.015, .025, (self.num_envs,))
            geometry = dict(half_size=torch.stack((length, radius, radius), -1),
                            centers=.5 * (length - radius)[:, None] * self._uniform(-1., 1., (self.num_envs, 2)),
                            radius=radius + .003)
        self._geometry = {key: value.to(self.device) for key, value in geometry.items()}
        # The source table top is z=0; the floor is below it. A facade ground
        # plane at z=0 would intersect the task, so model the floor explicitly.
        backend = PhysicalBackend(BackendConfig(timestep=.05, substeps=5, ground_plane=False), self.device)
        self.backend = backend
        for index in range(self.num_envs):
            world = backend.scene.add_world()
            table = backend.scene.add_rigid(world, scene.table())
            a_spec, b_spec = scene.task_objects(self.task, geometry, index)
            a = backend.scene.add_rigid(world, a_spec)
            b = backend.scene.add_rigid(world, b_spec)
            robot = backend.scene.add_articulation(world, ArticulationSpec(
                "panda_wristcam", str(self.asset_dir / "panda_wristcam.xml"), root_mode="fixed",
                position=(-.615, 0., 0.)))
            backend.scene.set_pd_gains(world, robot, JOINT_NAMES, 1000., 100., 100.)
            backend.scene.add_rigid(world, RigidSpec(
                "ground", kinematic=True, position=(0., 0., -scene.TABLE_HEIGHT - .05),
                colliders=(scene.box((50., 50., .05)),)))
        self.handles = (table, a, b, robot)
        self._contact_handles = tuple(backend.register_contact(ContactQuery(
            f"grasp_{finger}", sensing_bodies=finger,
            counterpart_bodies=self.profile["actors"][0], history_length=1))
            for finger in ("panda_leftfinger", "panda_rightfinger"))
        backend.finalize()
        self.controller = PandaController(self.controller_id, backend, robot)
        names = backend.metadata(robot).body_names
        self._tcp_index = names.index("panda_hand_tcp")
        self._finger_indices = (names.index("panda_leftfinger"), names.index("panda_rightfinger"))
        self.generation += 1
        self._goal = torch.zeros((self.num_envs, 7), device=self.device)
        self._goal[:, 3] = 1

    def _indices(self, env_idx):
        if env_idx is None:
            return torch.arange(self.num_envs, device=self.device)
        rows = torch.as_tensor(env_idx, device=self.device)
        if rows.ndim != 1 or rows.dtype not in (torch.int32, torch.int64):
            raise ValueError("env_idx must be a one-dimensional integer index array")
        if rows.numel() == 0 or (rows < 0).any() or (rows >= self.num_envs).any() or rows.unique().numel() != rows.numel():
            raise ValueError("env_idx must contain unique, nonempty indices inside the batch")
        return rows.to(torch.long)

    def _set_pose(self, state, rows, position, yaw):
        state.root_position[rows] = position.to(self.device)
        quat = torch.zeros((len(rows), 4), device=self.device)
        quat[:, 2] = torch.sin(yaw / 2).to(self.device)
        quat[:, 3] = torch.cos(yaw / 2).to(self.device)
        state.root_rotation[rows] = quat
        state.root_linear_velocity[rows] = 0
        state.root_angular_velocity[rows] = 0

    def reset(self, *, seed=None, options=None):
        options = {} if options is None else options
        unknown = set(options) - {"env_idx", "reconfigure"}
        if unknown:
            raise ValueError(f"Unsupported reset options: {sorted(unknown)}")
        if "reconfigure" in options and not isinstance(options["reconfigure"], bool):
            raise ValueError("reconfigure must be boolean")
        rows = self._indices(options.get("env_idx"))
        full = len(rows) == self.num_envs
        rebuild = self.backend is None or options.get("reconfigure", bool(self.reconfiguration_freq))
        if rebuild and not full:
            raise ValueError("Partial scene reconfiguration is unsupported; use reconfigure=False for selected reset")
        if seed is not None:
            if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
                raise ValueError("seed must be a nonnegative integer")
            self._rng.manual_seed(seed)
        if rebuild:
            self._build()
        table, a, b, robot = (self.backend.state(handle) for handle in self.handles)
        count = len(rows)
        self._set_pose(table, rows, torch.tensor(scene.TABLE_POSITION).expand(count, -1), torch.full((count,), math.pi / 2))
        qpos = torch.tensor([0., math.pi / 8, 0., -5 * math.pi / 8, 0., 3 * math.pi / 4,
                             math.pi / 4 if self.task == "PlugCharger" else -math.pi / 4, .04, .04])
        qpos = qpos + self.robot_init_qpos_noise * torch.randn((count, 9), generator=self._rng)
        qpos[:, -2:] = .04
        columns = self.controller.indices
        robot.dof_position[rows[:, None], columns] = qpos.to(self.device)
        robot.dof_velocity[rows] = 0
        self._set_pose(robot, rows, torch.tensor([-.615, 0., 0.]).expand(count, -1), torch.zeros(count))
        if self.task == "StackCube":
            shift = self._uniform(-.1, .1, (count, 2))
            a_xy = self._uniform([-.1, -.2], [.1, .2], (count, 2))
            b_xy = torch.zeros_like(a_xy)
            passed = torch.zeros(count, dtype=torch.bool)
            for _ in range(100):
                candidate = self._uniform([-.1, -.2], [.1, .2], (count, 2))
                valid = torch.linalg.vector_norm(candidate - a_xy, dim=-1) > 2 * (math.sqrt(2) * .02 + .001)
                b_xy[valid] = candidate[valid]
                passed |= valid
                if passed.all():
                    break
            if not passed.all():
                raise RuntimeError("Cube placement exceeded the source 100-trial budget")
            positions = [torch.cat((xy + shift, torch.full((count, 1), .02)), -1) for xy in (a_xy, b_xy)]
            angles = [self._uniform(0., 2 * math.pi, (count,)) for _ in range(2)]
        elif self.task == "PegInsertionSide":
            sizes = self._geometry["half_size"][rows].cpu()
            positions = [torch.cat((self._uniform([-.1, -.3], [.1, 0.], (count, 2)), sizes[:, 2:3]), -1),
                         torch.cat((self._uniform([-.05, .2], [.05, .4], (count, 2)), sizes[:, :1]), -1)]
            angles = [self._uniform(math.pi / 2 - spread, math.pi / 2 + spread, (count,))
                      for spread in (math.pi / 3, math.pi / 8)]
        else:
            positions = [torch.cat((self._uniform([-.1, -.2], [-.026, .2], (count, 2)), torch.full((count, 1), .012)), -1),
                         torch.cat((self._uniform([.01, -.1], [.1, .1], (count, 2)), torch.full((count, 1), .1)), -1)]
            angles = [self._uniform(-math.pi / 3, math.pi / 3, (count,)),
                      self._uniform(math.pi - math.pi / 8, math.pi + math.pi / 8, (count,))]
        for state, position, angle in zip((a, b), positions, angles):
            self._set_pose(state, rows, position, angle)
        self.backend.commands(self.handles[-1])[rows] = robot.dof_position[rows]
        self.backend.commit_selected_reset(rows)
        if self.task == "PlugCharger":
            self._goal[rows] = offset(physical_pose(b.root_position[rows], b.root_rotation[rows]), quaternion=(0., 0., 0., 1.))
        info = self.evaluate()
        return self._observation(), info

    def _require_reset(self):
        if self.backend is None:
            raise RuntimeError("Call reset() before accessing simulation state")

    def _task_state(self):
        _, a, b, robot = (self.backend.state(handle) for handle in self.handles)
        tcp = physical_pose(robot.body_position[:, self._tcp_index], robot.body_rotation[:, self._tcp_index])
        return (tcp, physical_pose(a.root_position, a.root_rotation),
                physical_pose(b.root_position, b.root_rotation), a, robot)

    def _grasped(self, robot):
        flags = []
        max_angle = 20 if self.task == "PegInsertionSide" else 85
        for handle, index, sign in zip(self._contact_handles, self._finger_indices, (1., -1.)):
            force = self.backend.contacts(handle).current[:, 0]
            norm = torch.linalg.vector_norm(force, dim=-1)
            rotation = robot.body_rotation[:, index]
            quaternion = torch.cat((rotation[:, 3:], rotation[:, :3]), -1)
            direction = rotate(quaternion, force.new_tensor([0., sign, 0.]).expand_as(force))
            cosine = (direction * force).sum(-1) / norm.clamp_min(1e-12)
            flags.append((norm >= .5) & (cosine >= math.cos(math.radians(max_angle))))
        return flags[0] & flags[1]

    def evaluate(self):
        self._require_reset()
        _, a, b, state, robot = self._task_state()
        return tasks.evaluate(self.task, a, b, state.root_linear_velocity, state.root_angular_velocity,
                              self._grasped(robot), self._geometry, self._goal)

    def _observation(self):
        tcp, a, b, _, robot = self._task_state()
        obs = dict(agent=dict(qpos=robot.dof_position[:, self.controller.indices],
                              qvel=robot.dof_velocity[:, self.controller.indices]),
                   extra=tasks.observation_extra(self.task, tcp, a, b, self._geometry, self._goal))
        if self.obs_mode == "state_dict":
            return obs
        return torch.cat([value.reshape(self.num_envs, -1) for group in obs.values() for value in group.values()], -1)

    def step(self, action):
        self._require_reset()
        self.controller.apply(action)
        # Source Panda disables link gravity. Apply the equivalent COM force
        # every control interval; the facade holds it through all substeps.
        robot_handle = self.handles[-1]
        mass = self.backend.properties(robot_handle).mass
        forces = torch.zeros((*mass.shape, 3), device=self.device)
        forces[:, :, 2] = mass * 9.81
        for body in range(mass.shape[1]):
            self.backend.set_body_forces(None, robot_handle, body, forces[:, body])
        self.backend.step()
        tcp, a, b, state, robot = self._task_state()
        grasped = self._grasped(robot)
        info = tasks.evaluate(self.task, a, b, state.root_linear_velocity, state.root_angular_velocity,
                              grasped, self._geometry, self._goal)
        reward = tasks.reward(self.task, self.reward_mode, tcp, a, b,
                              robot.dof_position[:, self.controller.indices], state.root_linear_velocity,
                              state.root_angular_velocity, grasped, self._geometry, info)
        return self._observation(), reward, info["success"], torch.zeros_like(info["success"]), info

    def get_state_dict(self):
        self._require_reset()
        actors = {}
        for handle in self.handles[:3]:
            state = self.backend.state(handle)
            actors[handle.name] = torch.cat((physical_pose(state.root_position, state.root_rotation),
                                             state.root_linear_velocity, state.root_angular_velocity), -1)
        robot = self.backend.state(self.handles[-1])
        row = torch.cat((physical_pose(robot.root_position, robot.root_rotation),
                         robot.root_linear_velocity, robot.root_angular_velocity,
                         robot.dof_position[:, self.controller.indices], robot.dof_velocity[:, self.controller.indices]), -1)
        return dict(actors=actors, articulations=dict(panda_wristcam=row))

    def get_state(self):
        return torch.cat([row for group in self.get_state_dict().values() for row in group.values()], -1)

    def set_state_dict(self, state, env_idx=None):
        self._require_reset()
        rows = self._indices(env_idx)
        expected_actors = [handle.name for handle in self.handles[:3]]
        if (set(state) != {"actors", "articulations"} or set(state["actors"]) != set(expected_actors)
                or set(state["articulations"]) != {"panda_wristcam"}):
            raise ValueError("Snapshot must contain exactly the documented actors and Panda articulation")
        values = [state["actors"][name] for name in expected_actors] + [state["articulations"]["panda_wristcam"]]
        prepared = []
        for value, width in zip(values, (13, 13, 13, 31)):
            tensor = torch.as_tensor(value, dtype=torch.float32, device=self.device)
            if tensor.shape == (self.num_envs, width):
                tensor = tensor[rows]
            elif tensor.shape != (len(rows), width):
                raise ValueError(f"Snapshot rows must have shape [N,{width}] or [selected,{width}]")
            if not torch.isfinite(tensor).all() or not torch.allclose(torch.linalg.vector_norm(tensor[:, 3:7], dim=-1),
                                                                    torch.ones(len(rows), device=self.device), atol=1e-4):
                raise ValueError("Snapshot values must be finite and quaternions unit length")
            prepared.append(tensor)
        for handle, value in zip(self.handles, prepared):
            target = self.backend.state(handle)
            target.root_position[rows] = value[:, :3]
            target.root_rotation[rows] = torch.cat((value[:, 4:7], value[:, 3:4]), -1)
            target.root_linear_velocity[rows] = value[:, 7:10]
            target.root_angular_velocity[rows] = value[:, 10:13]
            if handle == self.handles[-1]:
                columns = self.controller.indices
                target.dof_position[rows[:, None], columns] = value[:, 13:22]
                target.dof_velocity[rows[:, None], columns] = value[:, 22:31]
                self.backend.commands(handle)[rows] = target.dof_position[rows]
        self.backend.commit_selected_reset(rows)

    def set_state(self, state, env_idx=None):
        self._require_reset()
        tensor = torch.as_tensor(state, dtype=torch.float32, device=self.device)
        if tensor.ndim != 2 or tensor.shape[1] != 70:
            raise ValueError("Flat simulator state must have shape [batch,70]")
        actors = {handle.name: tensor[:, index * 13:(index + 1) * 13] for index, handle in enumerate(self.handles[:3])}
        self.set_state_dict(dict(actors=actors, articulations=dict(panda_wristcam=tensor[:, 39:])), env_idx)

    def close(self):
        if self.backend is not None:
            self.backend.close()
            self.backend = None
