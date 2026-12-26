"""Manager-based RL terms for place_object_basket."""

from __future__ import annotations

import torch

_ACTION_SCALE = torch.tensor(
    (*(10.0 for _ in range(6)), 0.023825, *(10.0 for _ in range(6)), 0.023825)
)
_ACTION_OFFSET = torch.tensor(
    (*((0.0,) * 6), 0.023825, *((0.0,) * 6), 0.023825)
)
_RESIDUAL_SCALE = torch.tensor(
    (*((0.05,) * 6), 0.10, *((0.05,) * 6), 0.10)
)


def _sig(env, name: str) -> torch.Tensor:
    return env.runtime.signal(name)


def absolute_joint_targets(env, action: torch.Tensor) -> None:
    env.runtime.set_action_targets(
        action.clamp(-1.0, 1.0) * _ACTION_SCALE.to(action.device)
        + _ACTION_OFFSET.to(action.device)
    )


def reference_residual_joint_targets(env, action: torch.Tensor) -> None:
    if env.runtime.has_reference_actions:
        normalized = env.runtime.reference_action(env.episode_length_buf) + action * _RESIDUAL_SCALE.to(action.device)
    else:
        normalized = action
    env.runtime.set_action_targets(
        normalized.clamp(-1.0, 1.0) * _ACTION_SCALE.to(action.device)
        + _ACTION_OFFSET.to(action.device)
    )


def controlled_qpos(env): return _sig(env, "controlled_qpos")
def controlled_qvel(env): return _sig(env, "controlled_qvel")
def basket_pose(env): return _sig(env, "basket_pose")
def basket_twist(env): return _sig(env, "basket_twist")
def target_pose(env): return _sig(env, "target_pose")
def target_twist(env): return _sig(env, "target_twist")
def arm_assignment(env): return _sig(env, "target_arm_one_hot")
def target_identity(env): return _sig(env, "target_one_hot")
def basket_identity(env): return _sig(env, "basket_one_hot")
def initial_scene_state(env):
    return torch.cat((_sig(env, "target_initial_pose"), _sig(env, "basket_initial_pose")), dim=-1)
def tactile(env): return _sig(env, "tactile")
def tactile_valid(env): return _sig(env, "tactile_valid")
def rgb(env): return _sig(env, "rgb")
def success_clauses(env): return _sig(env, "success_clauses").float()


def end_effectors(env) -> torch.Tensor:
    return torch.cat((_sig(env, "left_ee_pose"), _sig(env, "right_ee_pose")), dim=-1)


def reference_action(env) -> torch.Tensor:
    return env.runtime.reference_action(env.episode_length_buf)


def episode_phase(env) -> torch.Tensor:
    denominator = max(env.max_episode_length - 1, 1)
    return (env.episode_length_buf.float() / denominator).unsqueeze(-1)


def last_action(env) -> torch.Tensor:
    return env.action_manager.action


def success_reward(env) -> torch.Tensor:
    return _sig(env, "official_success").float()


def official_success_termination(env) -> torch.Tensor:
    return _sig(env, "official_success")


def time_out(env) -> torch.Tensor:
    return env.episode_length_buf >= env.max_episode_length - 1


def physics_diverged(env) -> torch.Tensor:
    return _sig(env, "diverged")
