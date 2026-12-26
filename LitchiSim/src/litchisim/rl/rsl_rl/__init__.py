"""Optional RSL-RL configuration, training runner and environment adapter."""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any, Literal

import torch

from ..environment import Box, RLEnvironment, RLEnvironmentCfg, batch_space
from ..managers import config_to_dict, strip_none


@dataclass
class RslRlModelCfg:
    hidden_dims: tuple[int, ...] = (128, 128, 128)
    activation: str = "elu"
    obs_normalization: bool = False
    cnn_cfg: dict[str, Any] | None = None
    distribution_cfg: dict[str, Any] | None = None
    rnn_type: str | None = None
    rnn_hidden_dim: int = 256
    rnn_num_layers: int = 1
    class_name: str = "MLPModel"


@dataclass
class ZeroInitModelCfg(RslRlModelCfg):
    """Model cfg for :class:`.models.ZeroInitMLPModel` (zero-init action mean)."""

    zero_init_last_layer: bool = True
    class_name: str = "litchisim.rl.rsl_rl.models:ZeroInitMLPModel"


@dataclass
class RslRlPpoAlgorithmCfg:
    num_learning_epochs: int = 5
    num_mini_batches: int = 4
    learning_rate: float = 1.0e-3
    schedule: Literal["adaptive", "fixed"] = "adaptive"
    gamma: float = 0.99
    lam: float = 0.95
    entropy_coef: float = 0.005
    desired_kl: float = 0.01
    max_grad_norm: float = 1.0
    value_loss_coef: float = 1.0
    use_clipped_value_loss: bool = True
    clip_param: float = 0.2
    normalize_advantage_per_mini_batch: bool = False
    optimizer: Literal["adam", "adamw", "sgd", "rmsprop"] = "adam"
    share_cnn_encoders: bool = False
    class_name: str = "PPO"


@dataclass
class RslRlBaseRunnerCfg:
    seed: int = 42
    num_steps_per_env: int = 24
    max_iterations: int = 300
    obs_groups: dict[str, tuple[str, ...]] = field(
        default_factory=lambda: {"actor": ("actor",), "critic": ("critic",)}
    )
    save_interval: int = 50
    experiment_name: str = "litchisim"
    run_name: str = ""
    logger: Literal["wandb", "tensorboard"] = "tensorboard"
    wandb_project: str = "litchisim"
    wandb_tags: tuple[str, ...] = ()
    resume: bool = False
    load_run: str = ".*"
    load_checkpoint: str = "model_.*.pt"
    clip_actions: float | None = None
    upload_model: bool = False

    def to_dict(self, *, drop_none: bool = True) -> dict[str, Any]:
        value = config_to_dict(self)
        assert isinstance(value, dict)
        return strip_none(value) if drop_none else value


@dataclass
class RslRlOnPolicyRunnerCfg(RslRlBaseRunnerCfg):
    class_name: str = "OnPolicyRunner"
    actor: RslRlModelCfg = field(
        default_factory=lambda: RslRlModelCfg(
            distribution_cfg={
                "class_name": "GaussianDistribution",
                "init_std": 1.0,
                "std_type": "scalar",
            }
        )
    )
    critic: RslRlModelCfg = field(default_factory=RslRlModelCfg)
    algorithm: RslRlPpoAlgorithmCfg = field(default_factory=RslRlPpoAlgorithmCfg)


try:  # Optional dependency.
    from rsl_rl.runners import OnPolicyRunner as _OnPolicyRunner
except ImportError:  # pragma: no cover
    _OnPolicyRunner = object  # type: ignore[assignment,misc]


class LitchiSimOnPolicyRunner(_OnPolicyRunner):  # type: ignore[misc]
    """On-policy runner that stores manager/runtime counters in checkpoint infos."""

    def __init__(
        self,
        env: Any,
        train_cfg: dict[str, Any],
        log_dir: str | None = None,
        device: str = "cpu",
    ) -> None:
        if _OnPolicyRunner is object:
            raise ImportError(
                "LitchiSimOnPolicyRunner requires the optional package 'rsl-rl-lib'."
            )
        # RSL-RL model constructors do not accept absent optional features as
        # explicit None values in all releases.
        for key in ("actor", "critic"):
            model_cfg = train_cfg.get(key)
            if not isinstance(model_cfg, dict):
                continue
            for optional in ("cnn_cfg", "distribution_cfg"):
                if model_cfg.get(optional) is None:
                    model_cfg.pop(optional, None)
            if model_cfg.get("rnn_type") is None:
                for optional in ("rnn_type", "rnn_hidden_dim", "rnn_num_layers"):
                    model_cfg.pop(optional, None)
        super().__init__(env, train_cfg, log_dir, device)

    def save(self, path: str, infos: dict[str, Any] | None = None) -> None:
        env_state = self.env.unwrapped.state_dict()
        merged = {**(infos or {}), "litchisim_env_state": env_state}
        try:
            super().save(path, infos=merged)
        except TypeError:
            # Compatibility fallback for RSL-RL releases with positional infos.
            super().save(path, merged)

    def load(self, path: str, *args: Any, **kwargs: Any) -> dict[str, Any]:
        infos = super().load(path, *args, **kwargs)
        if infos and "litchisim_env_state" in infos:
            env_state = infos["litchisim_env_state"]
            saved_episode_lengths = env_state.get("episode_length_buf")
            saved_num_envs = (
                int(torch.as_tensor(saved_episode_lengths).numel())
                if saved_episode_lengths is not None
                else self.env.num_envs
            )
            if saved_num_envs == self.env.num_envs:
                self.env.unwrapped.load_state_dict(env_state)
            else:
                # Evaluation commonly loads a many-environment training
                # checkpoint into one visual environment and immediately
                # resets it.  Model, optimizer and normalization state remain
                # valid; only the simulator counters/runtime snapshot have an
                # incompatible leading dimension.
                warnings.warn(
                    "Skipping LitchiSim environment state from checkpoint: "
                    f"saved num_envs={saved_num_envs}, current "
                    f"num_envs={self.env.num_envs}",
                    RuntimeWarning,
                    stacklevel=2,
                )
        return infos


try:  # Optional dependency: keep core environment imports usable without RSL-RL.
    from rsl_rl.env import VecEnv as _VecEnv
except ImportError:  # pragma: no cover - exercised only when optional dep is absent.
    _VecEnv = object  # type: ignore[assignment,misc]


class RslRlVecEnvWrapper(_VecEnv):  # type: ignore[misc]
    def __init__(
        self,
        env: RLEnvironment,
        clip_actions: float | None = None,
    ) -> None:
        try:
            from tensordict import TensorDict
        except ImportError as exc:
            raise ImportError(
                "RslRlVecEnvWrapper requires the optional dependencies "
                "'rsl-rl-lib' and 'tensordict'."
            ) from exc
        try:
            import rsl_rl  # noqa: F401
        except ImportError as exc:
            raise ImportError(
                "RslRlVecEnvWrapper requires the optional package 'rsl-rl-lib'."
            ) from exc

        self._TensorDict = TensorDict
        self.env = env
        self.clip_actions = clip_actions
        self.num_envs = self.unwrapped.num_envs
        self.device = torch.device(self.unwrapped.device)
        self.max_episode_length = self.unwrapped.max_episode_length
        self.num_actions = self.unwrapped.action_manager.total_action_dim
        self._modify_action_space()

        # RSL-RL does not own the initial environment reset.
        self.env.reset()

    @property
    def cfg(self) -> RLEnvironmentCfg:
        return self.unwrapped.cfg

    @property
    def render_mode(self) -> str | None:
        return self.env.render_mode

    @property
    def observation_space(self) -> Any:
        return self.env.observation_space

    @property
    def action_space(self) -> Any:
        return self.env.action_space

    @classmethod
    def class_name(cls) -> str:
        return cls.__name__

    @property
    def unwrapped(self) -> RLEnvironment:
        return self.env.unwrapped

    @property
    def episode_length_buf(self) -> torch.Tensor:
        return self.unwrapped.episode_length_buf

    @episode_length_buf.setter
    def episode_length_buf(self, value: torch.Tensor) -> None:
        self.unwrapped.episode_length_buf = value

    def seed(self, seed: int = -1) -> int:
        return self.unwrapped.seed(seed)

    def _to_tensordict(self, observations: dict[str, Any]) -> Any:
        return self._TensorDict(observations, batch_size=[self.num_envs])

    def get_observations(self) -> Any:
        obs_dict = self.unwrapped.observation_manager.compute(update_history=False)
        return self._to_tensordict(obs_dict)

    def reset(self) -> tuple[Any, dict[str, Any]]:
        obs_dict, extras = self.env.reset()
        return self._to_tensordict(obs_dict), extras

    def step(
        self, actions: torch.Tensor
    ) -> tuple[Any, torch.Tensor, torch.Tensor, dict[str, Any]]:
        if self.clip_actions is not None:
            actions = torch.clamp(actions, -self.clip_actions, self.clip_actions)
        obs_dict, rewards, terminated, truncated, extras = self.env.step(actions)
        dones = (terminated | truncated).to(dtype=torch.long)
        if not self.cfg.is_finite_horizon:
            extras["time_outs"] = truncated
        return self._to_tensordict(obs_dict), rewards, dones, extras

    def close(self) -> None:
        self.env.close()

    def _modify_action_space(self) -> None:
        if self.clip_actions is None:
            return
        self.unwrapped.single_action_space = Box(
            shape=(self.num_actions,),
            low=-float(self.clip_actions),
            high=float(self.clip_actions),
        )
        self.unwrapped.action_space = batch_space(
            self.unwrapped.single_action_space, self.num_envs
        )


__all__ = [
    "LitchiSimOnPolicyRunner",
    "RslRlBaseRunnerCfg",
    "RslRlModelCfg",
    "RslRlOnPolicyRunnerCfg",
    "RslRlPpoAlgorithmCfg",
    "RslRlVecEnvWrapper",
    "ZeroInitModelCfg",
]
