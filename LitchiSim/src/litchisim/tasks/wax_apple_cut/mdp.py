"""MDP terms for safe velocity-controlled rigid-mesh fruit cutting."""

from __future__ import annotations

from typing import Any

import torch

from litchisim.tasks import cutting as shared_mdp


def signal(env: Any, name: str) -> torch.Tensor:
    return env.runtime.signal(name)


def fruit_offset(env: Any) -> torch.Tensor:
    return signal(env, "fruit_pos") - signal(env, "knife_pos")


def set_knife_velocity(env: Any, action: torch.Tensor) -> None:
    """Map policy coordinates ``(X, down, Y)`` to world ``(X, Y, Z)``."""

    world_velocity = torch.stack(
        (action[:, 0], action[:, 2], action[:, 1]), dim=-1
    )
    env.runtime.set_command("knife_velocity", world_velocity)


def blade_hand_clearance(env: Any) -> torch.Tensor:
    return signal(env, "blade_hand_clearance")


def blade_hand_penetration(env: Any) -> torch.Tensor:
    return signal(env, "blade_hand_penetration")


def blade_hand_collision(env: Any) -> torch.Tensor:
    return signal(env, "blade_hand_collision")


def minimum_blade_hand_clearance(env: Any) -> torch.Tensor:
    return signal(env, "minimum_blade_hand_clearance")


def separated(env: Any) -> torch.Tensor:
    return signal(env, "separated")


def downward_velocity_reward(
    env: Any,
    target_speed: float = 0.10,
) -> torch.Tensor:
    velocity_z = signal(env, "knife_velocity")[:, 2]
    grasp = signal(env, "support_loaded") * signal(env, "knife_loaded")
    return grasp * torch.clamp(
        -velocity_z / max(float(target_speed), 1.0e-6), min=0.0, max=1.0
    )


def separation_bonus(env: Any) -> torch.Tensor:
    return signal(env, "success").reshape(env.num_envs)


def hand_cut_penalty(
    env: Any,
    penetration_scale: float = 0.005,
) -> torch.Tensor:
    """Return at least one penalty unit when the blade enters the other hand.

    The binary component makes even a shallow crossing conspicuous. Additional
    penetration depth increases the penalty so a policy cannot treat a deep
    pass through a finger as equivalent to grazing the safety boundary.
    """

    collision = blade_hand_collision(env).reshape(env.num_envs)
    penetration = blade_hand_penetration(env).reshape(env.num_envs)
    depth = torch.clamp(
        penetration / max(float(penetration_scale), 1.0e-6), min=0.0, max=4.0
    )
    return collision * (1.0 + depth)


def success(env: Any) -> torch.Tensor:
    return separation_bonus(env) >= 0.5


def unsafe_split(env: Any) -> torch.Tensor:
    return (separated(env).reshape(env.num_envs) >= 0.5) & ~success(env)


def invalid_physics(env: Any) -> torch.Tensor:
    return signal(env, "invalid_physics").reshape(env.num_envs) >= 0.5


def hand_cut(env: Any) -> torch.Tensor:
    return blade_hand_collision(env).reshape(env.num_envs) >= 0.5


def ik_failure(env: Any) -> torch.Tensor:
    return signal(env, "ik_failure").reshape(env.num_envs) >= 0.5


# Reuse task-agnostic terms from the repository's established lemon-cut MDP.
knife_position = shared_mdp.knife_position
knife_velocity = shared_mdp.knife_velocity
damage_fraction = shared_mdp.damage_fraction
damage_progress = shared_mdp.damage_progress
cut_coverage = shared_mdp.cut_coverage
cut_separation = shared_mdp.cut_separation
last_action = shared_mdp.last_action
action_l2 = shared_mdp.action_l2
action_rate_l2 = shared_mdp.action_rate_l2
alive = shared_mdp.alive
time_out = shared_mdp.time_out
knife_out_of_bounds = shared_mdp.knife_out_of_bounds
