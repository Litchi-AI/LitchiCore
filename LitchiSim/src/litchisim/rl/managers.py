"""Composable terms and managers for vectorized environments."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, is_dataclass
from typing import Any, Callable, Literal, Mapping, Sequence

import torch


def to_tensor(
    value: Any,
    *,
    device: torch.device | str,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        return value.to(device=device, dtype=dtype)
    return torch.as_tensor(value, device=device, dtype=dtype)


def batched_tensor(
    value: Any,
    *,
    num_envs: int,
    device: torch.device | str,
    dtype: torch.dtype = torch.float32,
    scalar_as_column: bool = True,
) -> torch.Tensor:
    tensor = to_tensor(value, device=device, dtype=dtype)
    if tensor.ndim == 0:
        tensor = tensor.expand(num_envs)
    if tensor.shape[0] != num_envs:
        if num_envs == 1:
            tensor = tensor.unsqueeze(0)
        else:
            raise ValueError(
                f"Expected first dimension num_envs={num_envs}, got {tuple(tensor.shape)}"
            )
    if scalar_as_column and tensor.ndim == 1:
        tensor = tensor.unsqueeze(-1)
    return tensor


def batched_scalar(
    value: Any,
    *,
    num_envs: int,
    device: torch.device | str,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    tensor = batched_tensor(
        value,
        num_envs=num_envs,
        device=device,
        dtype=dtype,
        scalar_as_column=False,
    )
    if tensor.ndim > 1:
        if tensor.numel() != num_envs:
            raise ValueError(
                f"Expected one scalar per environment, got shape {tuple(tensor.shape)}"
            )
        tensor = tensor.reshape(num_envs)
    return tensor


def parameter_tensor(
    value: float | int | Sequence[float] | torch.Tensor,
    *,
    device: torch.device | str,
    width: int,
) -> torch.Tensor:
    tensor = to_tensor(value, device=device).flatten()
    if tensor.numel() == 1:
        tensor = tensor.expand(width)
    if tensor.numel() != width:
        raise ValueError(f"Expected parameter width {width}, got {tensor.numel()}")
    return tensor


def config_to_dict(value: Any) -> Any:
    if is_dataclass(value):
        return {key: config_to_dict(val) for key, val in asdict(value).items()}
    if isinstance(value, Mapping):
        return {key: config_to_dict(val) for key, val in value.items()}
    if isinstance(value, tuple):
        return tuple(config_to_dict(val) for val in value)
    if isinstance(value, list):
        return [config_to_dict(val) for val in value]
    return value


def strip_none(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: strip_none(val) for key, val in value.items() if val is not None}
    if isinstance(value, list):
        return [strip_none(val) for val in value]
    if isinstance(value, tuple):
        return tuple(strip_none(val) for val in value)
    return value


ActionApplyFn = Callable[..., None]


@dataclass(kw_only=True)
class ActionTermCfg:
    func: ActionApplyFn
    action_dim: int
    scale: float | Sequence[float] | torch.Tensor = 1.0
    offset: float | Sequence[float] | torch.Tensor = 0.0
    clip: tuple[float, float] | None = (-1.0, 1.0)
    params: dict[str, Any] = field(default_factory=dict)


class ActionManager:
    def __init__(self, cfg: dict[str, ActionTermCfg], env: Any) -> None:
        if not cfg:
            raise ValueError("At least one action term is required")
        self.cfg = cfg
        self.env = env
        self.active_terms = list(cfg)
        self.action_term_dim = [int(cfg[name].action_dim) for name in self.active_terms]
        if any(dim <= 0 for dim in self.action_term_dim):
            raise ValueError("Every action term must have action_dim > 0")
        self.total_action_dim = sum(self.action_term_dim)

        self._slices: dict[str, slice] = {}
        cursor = 0
        for name, dim in zip(self.active_terms, self.action_term_dim, strict=True):
            self._slices[name] = slice(cursor, cursor + dim)
            cursor += dim

        shape = (env.num_envs, self.total_action_dim)
        self.action = torch.zeros(shape, device=env.device)
        self.prev_action = torch.zeros_like(self.action)
        self.processed_actions: dict[str, torch.Tensor] = {
            name: torch.zeros((env.num_envs, cfg[name].action_dim), device=env.device)
            for name in self.active_terms
        }

    def process_action(self, action: torch.Tensor) -> None:
        action = torch.as_tensor(action, device=self.env.device, dtype=torch.float32)
        if action.ndim == 1 and self.env.num_envs == 1:
            action = action.unsqueeze(0)
        expected = (self.env.num_envs, self.total_action_dim)
        if tuple(action.shape) != expected:
            raise ValueError(f"Expected actions with shape {expected}, got {tuple(action.shape)}")

        self.prev_action.copy_(self.action)
        self.action.copy_(action)
        for name in self.active_terms:
            term_cfg = self.cfg[name]
            value = action[:, self._slices[name]]
            if term_cfg.clip is not None:
                value = torch.clamp(value, float(term_cfg.clip[0]), float(term_cfg.clip[1]))
            if (isinstance(term_cfg.scale, (float, int)) and term_cfg.scale == 1
                    and isinstance(term_cfg.offset, (float, int)) and term_cfg.offset == 0):
                self.processed_actions[name].copy_(value)
                continue
            scale = parameter_tensor(
                term_cfg.scale, device=self.env.device, width=term_cfg.action_dim
            )
            offset = parameter_tensor(
                term_cfg.offset, device=self.env.device, width=term_cfg.action_dim
            )
            # Keep the preallocated mutable buffer. RSL-RL collects rollouts
            # under torch.inference_mode(); rebinding to the expression result
            # would make a later ordinary reset unable to clear the tensor.
            self.processed_actions[name].copy_(value * scale + offset)

    def apply_action(self) -> None:
        for name in self.active_terms:
            term_cfg = self.cfg[name]
            term_cfg.func(
                self.env,
                self.processed_actions[name],
                **term_cfg.params,
            )

    def get_term(self, name: str) -> torch.Tensor:
        return self.processed_actions[name]

    def reset(self, env_ids: torch.Tensor) -> dict[str, float]:
        self.action[env_ids] = 0.0
        self.prev_action[env_ids] = 0.0
        for value in self.processed_actions.values():
            value[env_ids] = 0.0
        return {}


CommandFn = Callable[..., Any]


@dataclass(kw_only=True)
class CommandTermCfg:
    func: CommandFn
    params: dict[str, Any] = field(default_factory=dict)
    resampling_time_range_s: tuple[float, float] = (1.0, 1.0)


class CommandManager:
    def __init__(self, cfg: dict[str, CommandTermCfg], env: Any) -> None:
        self.cfg = cfg
        self.env = env
        self.active_terms = list(cfg)
        self.commands: dict[str, torch.Tensor] = {}
        self._time_left = {
            name: torch.zeros(env.num_envs, device=env.device) for name in cfg
        }

    def _sample_duration(self, name: str, count: int) -> torch.Tensor:
        low, high = self.cfg[name].resampling_time_range_s
        if low <= 0.0 or high < low:
            raise ValueError(
                f"Invalid resampling_time_range_s for command {name!r}: {(low, high)}"
            )
        if high == low:
            return torch.full((count,), float(low), device=self.env.device)
        return torch.empty(count, device=self.env.device).uniform_(float(low), float(high))

    def _resample(self, name: str, env_ids: torch.Tensor) -> None:
        term_cfg = self.cfg[name]
        value = batched_tensor(
            term_cfg.func(self.env, env_ids=env_ids, **term_cfg.params),
            num_envs=len(env_ids),
            device=self.env.device,
        )
        current = self.commands.get(name)
        if current is None:
            current = torch.zeros(
                (self.env.num_envs, *value.shape[1:]), device=self.env.device
            )
            self.commands[name] = current
        if tuple(current.shape[1:]) != tuple(value.shape[1:]):
            raise ValueError(f"Command {name!r} changed shape across resamples")
        current[env_ids] = value
        self._time_left[name][env_ids] = self._sample_duration(name, len(env_ids))

    def compute(self, *, dt: float) -> None:
        for name in self.active_terms:
            self._time_left[name] -= float(dt)
            ids = (self._time_left[name] <= 0.0).nonzero(as_tuple=False).squeeze(-1)
            if len(ids) > 0:
                self._resample(name, ids)

    def get_command(self, name: str) -> torch.Tensor:
        return self.commands[name]

    def reset(self, env_ids: torch.Tensor) -> dict[str, float]:
        for name in self.active_terms:
            self._resample(name, env_ids)
        return {}


class NullCommandManager:
    active_terms: list[str] = []

    def compute(self, *, dt: float) -> None:
        del dt

    def reset(self, env_ids: torch.Tensor) -> dict[str, float]:
        del env_ids
        return {}

    def get_command(self, name: str) -> torch.Tensor:
        raise KeyError(f"No command terms are configured; requested {name!r}")


CurriculumFn = Callable[..., Any]


@dataclass(kw_only=True)
class CurriculumTermCfg:
    func: CurriculumFn
    params: dict[str, Any] = field(default_factory=dict)


class CurriculumManager:
    def __init__(self, cfg: dict[str, CurriculumTermCfg], env: Any) -> None:
        self.cfg = cfg
        self.env = env
        self.active_terms = list(cfg)
        self._latest: dict[str, Any] = {}

    def compute(self, *, env_ids: torch.Tensor) -> None:
        for name, term_cfg in self.cfg.items():
            self._latest[name] = term_cfg.func(
                self.env, env_ids=env_ids, **term_cfg.params
            )

    def reset(self, env_ids: torch.Tensor) -> dict[str, float]:
        del env_ids
        logs: dict[str, float] = {}
        for name, value in self._latest.items():
            if isinstance(value, torch.Tensor) and value.numel() > 0:
                logs[f"Curriculum/{name}"] = float(value.float().mean().item())
            elif isinstance(value, (int, float)):
                logs[f"Curriculum/{name}"] = float(value)
        return logs


class NullCurriculumManager:
    active_terms: list[str] = []

    def compute(self, *, env_ids: torch.Tensor) -> None:
        del env_ids

    def reset(self, env_ids: torch.Tensor) -> dict[str, float]:
        del env_ids
        return {}


EventMode = Literal["startup", "reset", "step", "interval"]
EventFn = Callable[..., None]


@dataclass(kw_only=True)
class EventTermCfg:
    func: EventFn
    mode: EventMode
    params: dict[str, Any] = field(default_factory=dict)
    interval_steps: int | None = None


class EventManager:
    def __init__(self, cfg: dict[str, EventTermCfg], env: Any) -> None:
        self.cfg = cfg
        self.env = env
        self.active_terms = list(cfg)
        self.available_modes = {term.mode for term in cfg.values()}
        for name, term in cfg.items():
            if term.mode == "interval" and (
                term.interval_steps is None or term.interval_steps <= 0
            ):
                raise ValueError(
                    f"Interval event {name!r} requires interval_steps > 0"
                )

    def apply(
        self,
        *,
        mode: EventMode,
        env_ids: torch.Tensor | None = None,
        global_env_step_count: int | None = None,
    ) -> None:
        for term_cfg in self.cfg.values():
            if term_cfg.mode != mode:
                continue
            if mode == "interval":
                assert term_cfg.interval_steps is not None
                if global_env_step_count is None:
                    raise ValueError("interval events require global_env_step_count")
                if global_env_step_count % term_cfg.interval_steps != 0:
                    continue
            term_cfg.func(self.env, env_ids=env_ids, **term_cfg.params)

    def reset(self, env_ids: torch.Tensor) -> dict[str, float]:
        return {}


MetricFn = Callable[..., Any]


@dataclass(kw_only=True)
class MetricsTermCfg:
    func: MetricFn
    params: dict[str, Any] = field(default_factory=dict)
    per_substep: bool = False


class MetricsManager:
    def __init__(self, cfg: dict[str, MetricsTermCfg], env: Any) -> None:
        self.cfg = cfg
        self.env = env
        self.active_terms = list(cfg)
        self.sums = {
            name: torch.zeros(env.num_envs, device=env.device) for name in cfg
        }
        self.counts = {
            name: torch.zeros(env.num_envs, device=env.device) for name in cfg
        }

    def _compute_filtered(self, *, per_substep: bool) -> None:
        for name, term_cfg in self.cfg.items():
            if term_cfg.per_substep != per_substep:
                continue
            value = batched_scalar(
                term_cfg.func(self.env, **term_cfg.params),
                num_envs=self.env.num_envs,
                device=self.env.device,
            )
            self.sums[name] += value
            self.counts[name] += 1.0

    def compute_substep(self) -> None:
        self._compute_filtered(per_substep=True)

    def compute(self) -> None:
        self._compute_filtered(per_substep=False)

    def reset(self, env_ids: torch.Tensor) -> dict[str, float]:
        logs: dict[str, float] = {}
        for name in self.active_terms:
            denominator = torch.clamp(self.counts[name][env_ids], min=1.0)
            value = self.sums[name][env_ids] / denominator
            if len(env_ids) > 0:
                logs[f"Episode/Metric/{name}"] = float(value.mean().item())
            self.sums[name][env_ids] = 0.0
            self.counts[name][env_ids] = 0.0
        return logs


class NullMetricsManager:
    active_terms: list[str] = []

    def compute_substep(self) -> None:
        return None

    def compute(self) -> None:
        return None

    def reset(self, env_ids: torch.Tensor) -> dict[str, float]:
        del env_ids
        return {}


ObservationFn = Callable[..., Any]
NoiseFn = Callable[[torch.Tensor], torch.Tensor]


@dataclass(kw_only=True)
class ObservationTermCfg:
    func: ObservationFn
    params: dict[str, Any] = field(default_factory=dict)
    scale: float | Sequence[float] | torch.Tensor = 1.0
    clip: tuple[float, float] | None = None
    noise: NoiseFn | None = None
    history_length: int = 1
    flatten_history_dim: bool = True


@dataclass(kw_only=True)
class ObservationGroupCfg:
    terms: dict[str, ObservationTermCfg] = field(default_factory=dict)
    concatenate_terms: bool = True
    preserve_single_term_shape: bool = False
    enable_corruption: bool = False


class ObservationManager:
    def __init__(self, cfg: dict[str, ObservationGroupCfg], env: Any) -> None:
        if not cfg:
            raise ValueError("At least one observation group is required")
        self.cfg = cfg
        self.env = env
        self.active_terms = {name: list(group.terms) for name, group in cfg.items()}
        self.group_obs_concatenate = {
            name: group.concatenate_terms for name, group in cfg.items()
        }
        self.group_obs_dim: dict[str, tuple[int, ...] | list[tuple[int, ...]]] = {}
        self._history: dict[tuple[str, str], torch.Tensor] = {}
        self._history_needs_fill: dict[tuple[str, str], torch.Tensor] = {}

        for group_name, group in cfg.items():
            if not group.terms:
                raise ValueError(f"Observation group {group_name!r} has no terms")
            if group.preserve_single_term_shape and len(group.terms) != 1:
                raise ValueError(
                    f"{group_name}: preserve_single_term_shape requires exactly one term"
                )
            for term_name, term in group.terms.items():
                if term.history_length <= 0:
                    raise ValueError(
                        f"{group_name}.{term_name}: history_length must be positive"
                    )
                self._history_needs_fill[(group_name, term_name)] = torch.ones(
                    env.num_envs, dtype=torch.bool, device=env.device
                )

    def _compute_term(
        self,
        group_name: str,
        term_name: str,
        *,
        update_history: bool,
    ) -> torch.Tensor:
        group_cfg = self.cfg[group_name]
        term_cfg = group_cfg.terms[term_name]
        value = batched_tensor(
            term_cfg.func(self.env, **term_cfg.params),
            num_envs=self.env.num_envs,
            device=self.env.device,
        )

        flat_width = int(value[0].numel())
        if not isinstance(term_cfg.scale, (float, int)) or term_cfg.scale != 1:
            scale = parameter_tensor(term_cfg.scale, device=self.env.device, width=flat_width)
            value = (value.reshape(self.env.num_envs, flat_width) * scale).reshape_as(value)
        if term_cfg.clip is not None:
            value = torch.clamp(value, float(term_cfg.clip[0]), float(term_cfg.clip[1]))
        if group_cfg.enable_corruption and term_cfg.noise is not None:
            value = term_cfg.noise(value)

        if term_cfg.history_length == 1:
            return value

        key = (group_name, term_name)
        expected_shape = (self.env.num_envs, term_cfg.history_length, *value.shape[1:])
        history = self._history.get(key)
        if history is None or tuple(history.shape) != expected_shape:
            history = value.unsqueeze(1).expand(expected_shape).clone()
            self._history[key] = history
            self._history_needs_fill[key].fill_(False)
        elif update_history:
            history.copy_(torch.roll(history, shifts=-1, dims=1))
            history[:, -1] = value
            fill_ids = self._history_needs_fill[key]
            if fill_ids.any():
                history[fill_ids] = value[fill_ids].unsqueeze(1)
                self._history_needs_fill[key][fill_ids] = False

        if term_cfg.flatten_history_dim:
            return history.flatten(start_dim=1)
        return history

    def compute(self, *, update_history: bool = True) -> dict[str, Any]:
        observations: dict[str, Any] = {}
        for group_name, group_cfg in self.cfg.items():
            term_values = {
                term_name: self._compute_term(
                    group_name, term_name, update_history=update_history
                )
                for term_name in group_cfg.terms
            }
            if group_cfg.preserve_single_term_shape:
                group_value = next(iter(term_values.values()))
                observations[group_name] = group_value
                self.group_obs_dim[group_name] = tuple(group_value.shape[1:])
            elif group_cfg.concatenate_terms:
                flattened = [
                    value.reshape(self.env.num_envs, -1) for value in term_values.values()
                ]
                group_value = torch.cat(flattened, dim=-1)
                observations[group_name] = group_value
                self.group_obs_dim[group_name] = tuple(group_value.shape[1:])
            else:
                observations[group_name] = term_values
                self.group_obs_dim[group_name] = [
                    tuple(value.shape[1:]) for value in term_values.values()
                ]
        return observations

    def reset(self, env_ids: torch.Tensor) -> dict[str, float]:
        for flag in self._history_needs_fill.values():
            flag[env_ids] = True
        return {}


RecorderFn = Callable[..., None]


@dataclass(kw_only=True)
class RecorderTermCfg:
    func: RecorderFn
    params: dict[str, Any] = field(default_factory=dict)


class RecorderManager:
    def __init__(self, cfg: dict[str, RecorderTermCfg], env: Any) -> None:
        self.cfg = cfg
        self.env = env
        self.active_terms = list(cfg)

    def _record(self, event: str, env_ids: torch.Tensor | None = None) -> None:
        for term_cfg in self.cfg.values():
            term_cfg.func(
                self.env,
                event=event,
                env_ids=env_ids,
                **term_cfg.params,
            )

    def record_pre_step(self) -> None:
        self._record("pre_step")

    def record_post_step(self) -> None:
        self._record("post_step")

    def record_pre_reset(self, env_ids: torch.Tensor) -> None:
        self._record("pre_reset", env_ids)

    def record_post_reset(self, env_ids: torch.Tensor) -> None:
        self._record("post_reset", env_ids)

    def reset(self, env_ids: torch.Tensor) -> dict[str, float]:
        del env_ids
        return {}

    def close(self) -> None:
        self._record("close")


class NullRecorderManager:
    active_terms: list[str] = []

    def record_pre_step(self) -> None:
        return None

    def record_post_step(self) -> None:
        return None

    def record_pre_reset(self, env_ids: torch.Tensor) -> None:
        del env_ids

    def record_post_reset(self, env_ids: torch.Tensor) -> None:
        del env_ids

    def reset(self, env_ids: torch.Tensor) -> dict[str, float]:
        del env_ids
        return {}

    def close(self) -> None:
        return None


RewardFn = Callable[..., Any]


@dataclass(kw_only=True)
class RewardTermCfg:
    func: RewardFn
    weight: float = 1.0
    params: dict[str, Any] = field(default_factory=dict)


class RewardManager:
    def __init__(
        self,
        cfg: dict[str, RewardTermCfg],
        env: Any,
        *,
        scale_by_dt: bool = True,
    ) -> None:
        self.cfg = cfg
        self.env = env
        self.scale_by_dt = bool(scale_by_dt)
        self.active_terms = list(cfg)
        self.term_values = {
            name: torch.zeros(env.num_envs, device=env.device) for name in cfg
        }
        self.episode_sums = {
            name: torch.zeros(env.num_envs, device=env.device) for name in cfg
        }

    def compute(self, *, dt: float) -> torch.Tensor:
        reward = torch.zeros(self.env.num_envs, device=self.env.device)
        time_scale = float(dt) if self.scale_by_dt else 1.0
        for name, term_cfg in self.cfg.items():
            raw = batched_scalar(
                term_cfg.func(self.env, **term_cfg.params),
                num_envs=self.env.num_envs,
                device=self.env.device,
            )
            weighted = raw * float(term_cfg.weight) * time_scale
            self.term_values[name] = weighted
            self.episode_sums[name] += weighted
            reward += weighted
        return reward

    def reset(self, env_ids: torch.Tensor) -> dict[str, float]:
        logs: dict[str, float] = {}
        if len(env_ids) > 0:
            for name, total in self.episode_sums.items():
                logs[f"Episode/Reward/{name}"] = float(total[env_ids].mean().item())
                total[env_ids] = 0.0
                func = self.cfg[name].func
                reset_fn = getattr(func, "reset", None)
                if callable(reset_fn):
                    reset_fn(self.env, env_ids)
        return logs


TerminationFn = Callable[..., Any]


@dataclass(kw_only=True)
class TerminationTermCfg:
    func: TerminationFn
    time_out: bool = False
    params: dict[str, Any] = field(default_factory=dict)


class TerminationManager:
    def __init__(self, cfg: dict[str, TerminationTermCfg], env: Any) -> None:
        self.cfg = cfg
        self.env = env
        self.active_terms = list(cfg)
        self.terminated = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        self.time_outs = torch.zeros_like(self.terminated)
        self.term_dones = {
            name: torch.zeros_like(self.terminated) for name in self.active_terms
        }
        self.term_counts = {
            name: torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
            for name in self.active_terms
        }

    def compute(self) -> torch.Tensor:
        self.terminated.zero_()
        self.time_outs.zero_()
        for name, term_cfg in self.cfg.items():
            value = batched_scalar(
                term_cfg.func(self.env, **term_cfg.params),
                num_envs=self.env.num_envs,
                device=self.env.device,
                dtype=torch.bool,
            ).to(torch.bool)
            self.term_dones[name] = value
            self.term_counts[name] += value.to(torch.long)
            if term_cfg.time_out:
                self.time_outs |= value
            else:
                self.terminated |= value
        return self.terminated | self.time_outs

    def reset(self, env_ids: torch.Tensor) -> dict[str, float]:
        logs: dict[str, float] = {}
        if len(env_ids) > 0:
            for name, counts in self.term_counts.items():
                logs[f"Episode/Termination/{name}"] = float(
                    counts[env_ids].to(torch.float32).mean().item()
                )
                counts[env_ids] = 0
        return logs


__all__ = [
    "ActionManager",
    "ActionTermCfg",
    "CommandManager",
    "CommandTermCfg",
    "NullCommandManager",
    "CurriculumManager",
    "CurriculumTermCfg",
    "NullCurriculumManager",
    "EventManager",
    "EventTermCfg",
    "MetricsManager",
    "MetricsTermCfg",
    "NullMetricsManager",
    "ObservationGroupCfg",
    "ObservationManager",
    "ObservationTermCfg",
    "RecorderManager",
    "RecorderTermCfg",
    "NullRecorderManager",
    "RewardManager",
    "RewardTermCfg",
    "TerminationManager",
    "TerminationTermCfg",
]
