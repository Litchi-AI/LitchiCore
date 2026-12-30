"""Register CUDA policy batches with the shared LitchiSim environment and PPO runner."""

from __future__ import annotations

from contextlib import contextmanager
from importlib import import_module

import torch
import warp as wp

from litchisim.rl import (
    ActionTermCfg, LitchiSimOnPolicyRunner, ObservationGroupCfg, ObservationTermCfg,
    RewardTermCfg, RLEnvironmentCfg, RLTask, RLTaskContext, RslRlOnPolicyRunnerCfg,
    RuntimeCfg, TerminationTermCfg, ZeroInitModelCfg, register_task,
)


class TrainingRuntime:
    """Device tensors stay on the policy stream between observation boundaries."""

    def __init__(self, package, context, action_dim, reference_scale):
        self.reference_scale = reference_scale
        self.device = torch.device(context.device)
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        if self.device.type != "cuda":
            raise ValueError("These physical batches require CUDA")
        self.num_envs = n = context.num_envs
        self.action = torch.zeros((n, action_dim), device=self.device)
        wp.init()
        factory = import_module(package).TrainingBatch
        if getattr(factory, "use_warp_stream", False):
            # Newton's FEM setup allocates on the device's Warp stream.
            self.stream = wp.get_stream(str(self.device))
            self.physics = wp.stream_to_torch(self.stream)
        else:
            self.physics = torch.cuda.Stream(device=self.device)
            self.stream = wp.stream_from_torch(self.physics)
        with self._physics_stream():
            self.backend = batch = factory(n, str(self.device), seed=context.seed or 0)
        if int(batch.action_dim) != action_dim or batch.dt <= 0 or int(batch.horizon) <= 0:
            batch.close()
            raise ValueError(f"Inconsistent action width or timing in {package}")
        self.physics_dt = float(batch.dt)
        self.horizon = int(batch.horizon)
        self.success = torch.zeros(n, device=self.device, dtype=torch.bool)
        self.failure = torch.zeros_like(self.success)
        self.reward = torch.zeros(n, device=self.device)
        self.input_error = torch.zeros_like(self.success)
        self.ticks = torch.zeros(n, device=self.device, dtype=torch.long)
        self._valid_obs = torch.ones_like(self.success)

    @contextmanager
    def _physics_stream(self):
        # CUDA graphs cannot capture on the legacy default stream. Both
        # frameworks enqueue on one dedicated stream, with device-side fences.
        policy = torch.cuda.current_stream(self.device)
        self.physics.wait_stream(policy)
        with torch.cuda.stream(self.physics), wp.ScopedStream(self.stream):
            yield
        policy.wait_stream(self.physics)

    def reset(self, env_ids=None):
        mask = torch.full_like(self.failure, env_ids is None)
        if env_ids is not None:
            mask.index_fill_(0, env_ids, True)
        self.reset_mask(mask)

    def reset_mask(self, mask):
        with self._physics_stream():
            self.backend.reset(mask)
        self.action.masked_fill_(mask[:, None], 0.)
        for buf in (self.ticks, self.reward, self.success, self.failure, self.input_error):
            buf.masked_fill_(mask, 0)

    def step(self):
        with self._physics_stream():
            command = self.action
            if self.reference_scale:
                command = (self.reference + self.reference_scale * command).clamp(-1., 1.)
            reward, success, failure = self.backend.step(command)
        for v, dest in ((reward, self.reward), (success, self.success), (failure, self.failure)):
            if v.shape != dest.shape or v.device != dest.device or v.dtype != dest.dtype:
                raise ValueError(f"Invalid policy signal {v.shape}, {v.device}, {v.dtype}")
            dest.copy_(v)
        self.ticks.add_(1)
        self.failure.logical_or_(self.input_error | ~torch.isfinite(self.reward))
        self.success.logical_and_(~self.failure)

    def refresh(self):
        with self._physics_stream():
            obs = self.backend.observe()
            if self.reference_scale:
                self.reference = self.backend.nominal_actions().clone()
        if (obs.shape != (self.num_envs, self.backend.obs_dim)
                or obs.device != self.action.device or obs.dtype != torch.float32):
            raise ValueError("Invalid observation shape, dtype or device")
        if self.reference_scale:
            if self.reference.shape != self.action.shape or self.reference.device != self.action.device:
                raise ValueError("Invalid reference command")
            obs = torch.cat((obs, self.reference), dim=1)
        self._valid_obs = torch.isfinite(obs).all(dim=1)
        self.failure.logical_or_(~self._valid_obs)
        self.success.logical_and_(~self.failure)
        self.reward.masked_fill_(self.failure & (
            ~self._valid_obs | self.input_error | ~torch.isfinite(self.reward)), -1.)
        self.observation = torch.where(self._valid_obs[:, None], obs, 0.)

    def render(self, mode=None):
        return None

    def state_dict(self):
        # The runner saves weights, normalization and optimizer state. Physics
        # is rebuilt from the scene, without partial contact or sensor history.
        return {"restart_episodes": True, "reference_scale": self.reference_scale}

    def load_state_dict(self, state):
        if state.get("reference_scale", 0.) != self.reference_scale:
            raise ValueError("Checkpoint requires the same residual_scale")
        # The environment performs the actual reset with the manager buffers.

    def close(self):
        with self._physics_stream():
            self.backend.close()


def _input(env, action):
    r = env.runtime
    r.input_error.copy_(~torch.isfinite(env.action_manager.action).all(dim=1))
    r.action.copy_(torch.where(r.input_error[:, None], 0., action))


def _observation(env):
    return env.runtime.observation


def _reward(env):
    return env.runtime.reward


def _success(env):
    return env.runtime.success.clone()


def _failure(env):
    return env.runtime.failure.clone()


def _timeout(env):
    r = env.runtime
    return ((r.ticks >= r.horizon) | (env.episode_length_buf >= env.max_episode_length)) & ~(r.success | r.failure)


def register_batch(name: str, module: str, action_dim: int, *, residual=False) -> None:
    """The owning demo supplies physics and a bounded normalized action contract."""
    task_id = f"LitchiSim-{name}-v0"

    def scale(context):
        value = float(context.option("residual_scale", 0.))
        if not 0. <= value <= 2. or (residual and value):
            raise ValueError("Expected residual_scale in [0, 2] on a direct control task")
        return value

    def environment(context: RLTaskContext):
        if context.config_path is not None or set(context.options) - {"residual_scale"}:
            raise ValueError(f"{task_id} uses its owning demo's fixed physics configuration")
        return RLEnvironmentCfg(
            runtime=RuntimeCfg(factory=TrainingRuntime, kwargs={
                "package": module, "context": context, "action_dim": action_dim,
                "reference_scale": scale(context),
            }),
            observations={group: ObservationGroupCfg(
                terms={"state": ObservationTermCfg(func=_observation)}
            ) for group in ("actor", "critic")},
            actions={"control": ActionTermCfg(func=_input, action_dim=action_dim)},
            rewards={"physical": RewardTermCfg(func=_reward)},
            terminations={"success": TerminationTermCfg(func=_success),
                          "failure": TerminationTermCfg(func=_failure),
                          "horizon": TerminationTermCfg(func=_timeout, time_out=True)},
            scale_rewards_by_dt=False, device_reset_mask=True, is_finite_horizon=True,
            seed=context.seed,
        )

    def trainer(context: RLTaskContext):
        cfg = RslRlOnPolicyRunnerCfg(experiment_name=name, clip_actions=1.)
        cfg.actor.hidden_dims = cfg.critic.hidden_dims = (128, 128)
        cfg.critic.obs_normalization = True
        if residual or scale(context):
            # Residual commands add to the torque controller's goal. Start at
            # zero mean. Early static observations give misleading variances
            # for a force sensor whose first contacts occur later in the trial.
            cfg.actor = ZeroInitModelCfg(hidden_dims=(128, 128), distribution_cfg={
                "class_name": "GaussianDistribution", "std_type": "scalar", "init_std": .1,
            })
            cfg.algorithm.learning_rate = .0003
        else:
            cfg.actor.obs_normalization = True
            cfg.actor.distribution_cfg["init_std"] = .18
        cfg.num_steps_per_env = 32
        return cfg

    register_task(RLTask(task_id, environment, trainer, LitchiSimOnPolicyRunner))
