"""RL terms for the RoboTwin ``adjust_bottle`` port."""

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


def reference_residual_joint_targets(env, action: torch.Tensor) -> None:
    """Apply normalized absolute actions or residuals around an installed demo.

    Before a reference is installed, this preserves RoboTwin's normalized
    absolute-action adapter and is used to execute the task-local expert.  Once
    installed, the RL action is a small residual around that exact trajectory,
    matching the reference-motion controller pattern used by Sharpa scissors.
    """

    if env.runtime.has_reference_actions:
        base = env.runtime.reference_action(env.episode_length_buf)
        residual_scale = _RESIDUAL_SCALE.to(device=action.device)
        normalized = base + action * residual_scale
    else:
        normalized = action
    scale = _ACTION_SCALE.to(device=action.device)
    offset = _ACTION_OFFSET.to(device=action.device)
    env.runtime.set_action_targets(normalized.clamp(-1.0, 1.0) * scale + offset)


def controlled_qpos(env) -> torch.Tensor:
    return _sig(env, "controlled_qpos")


def controlled_qvel(env) -> torch.Tensor:
    return _sig(env, "controlled_qvel")


def bottle_pose(env) -> torch.Tensor:
    return _sig(env, "bottle_pose")


def bottle_twist(env) -> torch.Tensor:
    return _sig(env, "bottle_twist")


def functional_point_obs(env) -> torch.Tensor:
    return _sig(env, "functional_point")


def target_functional_point_obs(env) -> torch.Tensor:
    return _sig(env, "target_functional_point")


def correct_arm(env) -> torch.Tensor:
    return _sig(env, "correct_arm_one_hot")


def reference_action(env) -> torch.Tensor:
    return env.runtime.reference_action(env.episode_length_buf)


def episode_phase(env) -> torch.Tensor:
    denominator = max(env.max_episode_length - 1, 1)
    return (env.episode_length_buf.float() / denominator).unsqueeze(-1)


def model_id(env) -> torch.Tensor:
    return _sig(env, "model_one_hot")


def ovrtx_rgb(env) -> torch.Tensor:
    """CUDA-resident OVRTX RGB in the policy-native ``NCHW`` layout."""

    return _sig(env, "rgb")


def end_effector_poses(env) -> torch.Tensor:
    return torch.cat((_sig(env, "left_ee_pose"), _sig(env, "right_ee_pose")), dim=-1)


def last_action(env) -> torch.Tensor:
    return env.action_manager.action


def success_reward(env) -> torch.Tensor:
    return _sig(env, "official_success").to(dtype=torch.float32)


def official_success_termination(env) -> torch.Tensor:
    return _sig(env, "official_success")


def time_out(env) -> torch.Tensor:
    return env.episode_length_buf >= env.max_episode_length - 1


def physics_diverged(env) -> torch.Tensor:
    return _sig(env, "diverged")
