"""Shared MDP terms and PPO defaults for velocity-controlled cutting tasks."""

from __future__ import annotations

from typing import Any

import torch

from litchisim.rl.rsl_rl import (
    RslRlModelCfg,
    RslRlOnPolicyRunnerCfg,
    RslRlPpoAlgorithmCfg,
)


def signal(env: Any, name: str) -> torch.Tensor:
    return env.runtime.signal(name)


# ---------------------------- observations ------------------------------- #

def knife_position(env: Any) -> torch.Tensor:
    return signal(env, "knife_pos")


def knife_velocity(env: Any) -> torch.Tensor:
    return signal(env, "knife_velocity")


def damage_fraction(env: Any) -> torch.Tensor:
    return signal(env, "damage_fraction")


def cut_coverage(env: Any) -> torch.Tensor:
    return signal(env, "cut_coverage")


def cut_separation(env: Any) -> torch.Tensor:
    return signal(env, "cut_separation")


def last_action(env: Any) -> torch.Tensor:
    return env.action_manager.action


# -------------------------------- rewards -------------------------------- #

def damage_progress(env: Any) -> torch.Tensor:
    return signal(env, "damage_delta").reshape(env.num_envs)


def action_l2(env: Any) -> torch.Tensor:
    return env.action_manager.action.square().sum(dim=-1)


def action_rate_l2(env: Any) -> torch.Tensor:
    delta = env.action_manager.action - env.action_manager.prev_action
    return delta.square().sum(dim=-1)


def alive(env: Any) -> torch.Tensor:
    return torch.ones(env.num_envs, device=env.device)


# ------------------------------ terminations ----------------------------- #

def time_out(env: Any) -> torch.Tensor:
    return env.episode_length_buf >= env.max_episode_length


def knife_out_of_bounds(
    env: Any,
    lower: tuple[float, float, float] = (0.0, -0.05, 0.0),
    upper: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> torch.Tensor:
    position = signal(env, "knife_pos")
    lo = torch.tensor(lower, device=position.device)
    hi = torch.tensor(upper, device=position.device)
    return ((position < lo) | (position > hi)).any(dim=-1)


def make_cutting_ppo_cfg(
    *,
    experiment_name: str = "cutting",
    run_name: str = "mpm_velocity",
) -> RslRlOnPolicyRunnerCfg:
    """Return reusable PPO defaults for a velocity-controlled cutting task."""

    return RslRlOnPolicyRunnerCfg(
        seed=42,
        num_steps_per_env=128,
        max_iterations=2_000,
        save_interval=100,
        experiment_name=experiment_name,
        run_name=run_name,
        logger="tensorboard",
        clip_actions=1.0,
        actor=RslRlModelCfg(
            hidden_dims=(256, 256, 128),
            activation="elu",
            obs_normalization=True,
            distribution_cfg={
                "class_name": "GaussianDistribution",
                "init_std": 0.6,
                "std_type": "scalar",
            },
        ),
        critic=RslRlModelCfg(
            hidden_dims=(256, 256, 128),
            activation="elu",
            obs_normalization=True,
        ),
        algorithm=RslRlPpoAlgorithmCfg(
            num_learning_epochs=5,
            num_mini_batches=4,
            learning_rate=3.0e-4,
            gamma=0.99,
            lam=0.95,
            entropy_coef=0.005,
            desired_kl=0.01,
        ),
    )
