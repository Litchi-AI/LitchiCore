"""Environment configuration for the scissors manipulation motion-tracking task."""

from __future__ import annotations

import os
from pathlib import Path

from litchisim.rl import (
    ActionTermCfg,
    CurriculumTermCfg,
    EventTermCfg,
    ObservationGroupCfg,
    ObservationTermCfg,
    RLEnvironmentCfg,
    RewardTermCfg,
    RuntimeCfg,
    TerminationTermCfg,
)

from . import mdp
from .physics import HAND_NUM_JOINTS
from .runtime import ScissorsManipulationRuntime

_DEFAULT_ASSET_DIR = Path(__file__).resolve().parents[4] / "data/runtime/sharpa_scissors"

PHYSICS_DT = 1.0 / 120.0
DECIMATION = 4  # 30 Hz policy, matching regrind
_STEP_DT = PHYSICS_DT * DECIMATION
EPISODE_LENGTH_S = 9.0


def make_scissors_manipulation_env_cfg(
    *,
    device: str = "cuda:0",
    num_envs: int | None = None,
    training: bool = True,
    asset_dir: str | Path | None = None,
    adaptive_rsi: bool = False,
) -> RLEnvironmentCfg:
    if num_envs is None:
        num_envs = int(os.environ.get("LITCHISIM_NUM_ENVS", "4"))
    asset_dir = Path(asset_dir or os.environ.get("LITCHISIM_SCISSORS_ASSETS", _DEFAULT_ASSET_DIR))

    runtime = RuntimeCfg(
        factory=ScissorsManipulationRuntime,
        kwargs={
            "asset_dir": asset_dir,
            "num_envs": num_envs,
            "device": device,
            "physics_dt": PHYSICS_DT,
            "decimation": DECIMATION,
            "rsi_enabled": training,
            "traj_aug_enabled": training,
            "adaptive_rsi": adaptive_rsi and training,
            "episode_length_s": EPISODE_LENGTH_S,
        },
    )

    # Regrind's observation sets: the actor sees delayed+noised state, its last action,
    # the demo phase, and the delta-action controllers' base values; the critic sees the
    # undelayed state plus privileged fingertip positions and joint velocities.
    delayed = {"delayed": training, "noise": training}
    actor_terms = {
        "object_pos": ObservationTermCfg(func=mdp.object_pos_obs, params=dict(delayed)),
        "object_ori": ObservationTermCfg(func=mdp.object_ori_obs, params=dict(delayed)),
        "object_joint": ObservationTermCfg(func=mdp.object_joint_obs, params=dict(delayed)),
        "hand_wrist_pos": ObservationTermCfg(func=mdp.hand_wrist_pos_obs, params=dict(delayed), history_length=2),
        "hand_wrist_rot6d": ObservationTermCfg(func=mdp.hand_wrist_rot6d_obs, params=dict(delayed), history_length=2),
        "hand_joint_pos": ObservationTermCfg(
            func=mdp.hand_joint_pos_obs,
            params={**delayed, "relative_to_default": True},
            history_length=2,
        ),
        "actions": ObservationTermCfg(func=mdp.last_action),
        "command": ObservationTermCfg(func=mdp.demo_phase),
        "action_base_wrist": ObservationTermCfg(func=mdp.action_base_wrist_pos_and_rot6d),
        "action_base_joints": ObservationTermCfg(func=mdp.action_base_hand_joint_pos),
    }
    critic_terms = {
        "object_pos": ObservationTermCfg(func=mdp.object_pos_obs),
        "object_ori": ObservationTermCfg(func=mdp.object_ori_obs),
        "object_joint": ObservationTermCfg(func=mdp.object_joint_obs),
        "hand_wrist_pos": ObservationTermCfg(func=mdp.hand_wrist_pos_obs, history_length=2),
        "hand_wrist_rot6d": ObservationTermCfg(func=mdp.hand_wrist_rot6d_obs, history_length=2),
        # Regrind's critic sees ABSOLUTE joint positions (no default offset).
        "hand_joint_pos": ObservationTermCfg(func=mdp.hand_joint_pos_obs, history_length=2),
        "actions": ObservationTermCfg(func=mdp.last_action),
        "command": ObservationTermCfg(func=mdp.demo_phase),
        "action_base_wrist": ObservationTermCfg(func=mdp.action_base_wrist_pos_and_rot6d),
        "action_base_joints": ObservationTermCfg(func=mdp.action_base_hand_joint_pos),
        "fingertips_pos": ObservationTermCfg(func=mdp.fingertip_positions),
        "hand_joint_vel": ObservationTermCfg(func=mdp.hand_joint_vel),
    }

    return RLEnvironmentCfg(
        runtime=runtime,
        decimation=DECIMATION,
        episode_length_s=EPISODE_LENGTH_S,
        observations={
            "actor": ObservationGroupCfg(terms=actor_terms, concatenate_terms=True),
            "critic": ObservationGroupCfg(terms=critic_terms, concatenate_terms=True),
        },
        actions={
            # Residual finger targets: scale = regrind RELATIVE_ACTION_SCALE * step_dt.
            "finger_pos": ActionTermCfg(
                func=mdp.relative_finger_position,
                action_dim=HAND_NUM_JOINTS,
                scale=3.2 * _STEP_DT,
                clip=(-1.0, 1.0),
            ),
            # SE(3) impedance deltas on the floating base (pos then axis-angle).
            "base_pose": ActionTermCfg(
                func=mdp.se3_impedance_base,
                action_dim=6,
                scale=(1.0 * _STEP_DT,) * 3 + (3.2 * _STEP_DT,) * 3,
                clip=(-1.0, 1.0),
            ),
        },
        # Regrind's DexterousEnvCfg reward set (same weights/stds).
        rewards={
            "object_keypoints_pos_error_exp": RewardTermCfg(
                func=mdp.object_keypoints_pos_error_exp, weight=1.5, params={"std": 0.02}
            ),
            "object_lin_vel_error_exp": RewardTermCfg(func=mdp.object_lin_vel_error_exp, weight=1.0),
            "object_ang_vel_error_exp": RewardTermCfg(
                func=mdp.object_ang_vel_error_exp, weight=1.0, params={"std": 3.14}
            ),
            "hand_wrist_pos_error_exp": RewardTermCfg(func=mdp.hand_wrist_pos_error_exp, weight=0.05),
            "hand_wrist_rot_error_exp": RewardTermCfg(func=mdp.hand_wrist_rot_error_exp, weight=0.05),
            "action_rate_l2_exp": RewardTermCfg(func=mdp.action_rate_l2_exp, weight=1.0),
            "action_out_of_bounds_exp": RewardTermCfg(func=mdp.action_out_of_bounds_exp, weight=1.0),
            "early_termination": RewardTermCfg(func=mdp.early_termination_penalty, weight=-10.0),
        },
        curriculum=(
            {"adaptive_rsi_failure_rate": CurriculumTermCfg(func=mdp.adaptive_rsi_record)}
            if adaptive_rsi and training
            else {}
        ),
        events=(
            {
                # Gravity curriculum (regrind: staged ramp 0 -> 9.81 over 130k policy
                # steps, gravity resampled within the stage range on reset events).
                "curriculum_gravity": EventTermCfg(func=mdp.curriculum_gravity, mode="reset"),
                # Random pushes on hand and object roots (stages unlock at 130k+).
                # Polled every step; per-env U(1,5) s timers live inside the func.
                "curriculum_random_push": EventTermCfg(
                    func=mdp.curriculum_random_push, mode="interval", interval_steps=1
                ),
            }
            if training
            else {}
        ),
        terminations={
            "time_out": TerminationTermCfg(func=mdp.time_out, time_out=True),
            # Regrind marks demo_end as a plain termination (no value bootstrap).
            "demo_end": TerminationTermCfg(func=mdp.demo_end_reached, time_out=False),
            "object_deviation": TerminationTermCfg(
                func=mdp.object_deviation, params={"threshold": 0.15 if training else 1.0}
            ),
            "hand_far": TerminationTermCfg(func=mdp.hand_far_from_object, params={"threshold": 0.5}),
            "object_out_of_bounds": TerminationTermCfg(func=mdp.object_out_of_bounds),
        },
    )
