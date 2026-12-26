"""RL environment configuration for RoboTwin ``adjust_bottle``."""

from __future__ import annotations

import os
from pathlib import Path

from litchisim.rl import (
    ActionTermCfg,
    ObservationGroupCfg,
    ObservationTermCfg,
    RLEnvironmentCfg,
    RewardTermCfg,
    RuntimeCfg,
    TerminationTermCfg,
)

from . import mdp
from .runtime import AdjustBottleRuntime
from .spec import OFFICIAL_EVAL_STEP_LIMIT, OFFICIAL_PHYSICS_DT

DECIMATION = 10
POLICY_DT = OFFICIAL_PHYSICS_DT * DECIMATION
EPISODE_LENGTH_S = OFFICIAL_EVAL_STEP_LIMIT * POLICY_DT


def make_adjust_bottle_env_cfg(
    *,
    device: str = "cuda:0",
    num_envs: int | None = None,
    training: bool = True,
    dataset_root: str | Path | None = None,
    embodiment_dir: str | Path | None = None,
    object_dir: str | Path | None = None,
    use_cuda_graph: bool = True,
    visual_backend: str = "ovrtx",
    visual_decimation: int = 5,
    camera_width: int = 96,
    camera_height: int = 72,
    render_width: int | None = None,
    render_height: int | None = None,
    render_decimation: int | None = None,
    stabilize_grasp: bool = True,
    grasp_capture_distance: float = 0.11,
) -> RLEnvironmentCfg:
    """Build the OVRTX visual training gate for the migrated task.

    The backend consumes official absolute qpos actions. Before a task-local
    reference is installed, normalized policy values map to the URDF arm limits
    and gripper range. During the visual training gate the same action term uses
    bounded residuals around the expert reference. The actor receives RGB,
    proprioception, instruction, reference/phase, and its previous residual;
    object pose remains privileged critic-only information.
    """

    if num_envs is None:
        num_envs = int(os.environ.get("LITCHISIM_NUM_ENVS", "4"))
    runtime = RuntimeCfg(
        factory=AdjustBottleRuntime,
        kwargs={
            "num_envs": num_envs,
            "device": device,
            "physics_dt": OFFICIAL_PHYSICS_DT,
            "dataset_root": dataset_root,
            "embodiment_dir": embodiment_dir,
            "object_dir": object_dir,
            "use_cuda_graph": use_cuda_graph,
            "visual_backend": visual_backend,
            "visual_decimation": visual_decimation,
            "camera_width": camera_width,
            "camera_height": camera_height,
            "render_width": render_width,
            "render_height": render_height,
            "render_decimation": render_decimation,
            "stabilize_grasp": stabilize_grasp,
            "grasp_capture_distance": grasp_capture_distance,
        },
    )
    actor_terms = {
        "joint_pos": ObservationTermCfg(func=mdp.controlled_qpos),
        "joint_vel": ObservationTermCfg(func=mdp.controlled_qvel, scale=0.1),
        "correct_arm": ObservationTermCfg(func=mdp.correct_arm),
        "reference_action": ObservationTermCfg(func=mdp.reference_action),
        "episode_phase": ObservationTermCfg(func=mdp.episode_phase),
        "last_action": ObservationTermCfg(func=mdp.last_action),
    }
    critic_terms = {
        **actor_terms,
        "bottle_pose": ObservationTermCfg(func=mdp.bottle_pose),
        "functional_point": ObservationTermCfg(func=mdp.functional_point_obs),
        "target": ObservationTermCfg(func=mdp.target_functional_point_obs),
        "bottle_twist": ObservationTermCfg(func=mdp.bottle_twist),
        "end_effectors": ObservationTermCfg(func=mdp.end_effector_poses),
        "model_id": ObservationTermCfg(func=mdp.model_id),
    }
    return RLEnvironmentCfg(
        runtime=runtime,
        decimation=DECIMATION,
        episode_length_s=EPISODE_LENGTH_S,
        seed=0,
        observations={
            "actor": ObservationGroupCfg(terms=actor_terms, concatenate_terms=True),
            "visual": ObservationGroupCfg(
                terms={"rgb": ObservationTermCfg(func=mdp.ovrtx_rgb)},
                concatenate_terms=False,
                preserve_single_term_shape=True,
            ),
            "critic": ObservationGroupCfg(terms=critic_terms, concatenate_terms=True),
        },
        actions={
            "joint_targets": ActionTermCfg(
                func=mdp.reference_residual_joint_targets,
                action_dim=14,
                scale=1.0,
                offset=0.0,
                clip=(-1.0, 1.0),
            )
        },
        rewards={
            # RoboTwin defines only check_success(), not a dense reward.  The
            # exact port is therefore the corresponding sparse 0/1 signal.
            "official_success": RewardTermCfg(func=mdp.success_reward, weight=1.0),
        },
        terminations={
            "official_success": TerminationTermCfg(func=mdp.official_success_termination),
            "time_out": TerminationTermCfg(func=mdp.time_out, time_out=True),
            "physics_diverged": TerminationTermCfg(func=mdp.physics_diverged),
        },
        scale_rewards_by_dt=False,
    )
