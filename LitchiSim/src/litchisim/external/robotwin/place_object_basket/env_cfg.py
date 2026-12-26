"""RL environment configuration for place_object_basket."""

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
from .runtime import PlaceObjectBasketRuntime
from .spec import OFFICIAL_EVAL_STEP_LIMIT, OFFICIAL_PHYSICS_DT

DECIMATION = 10
POLICY_DT = OFFICIAL_PHYSICS_DT * DECIMATION
EPISODE_LENGTH_S = OFFICIAL_EVAL_STEP_LIMIT * POLICY_DT


def make_place_object_basket_env_cfg(
    *,
    device: str = "cuda:0",
    num_envs: int | None = None,
    training: bool = True,
    asset_root: str | Path | None = None,
    embodiment_dir: str | Path | None = None,
    basket_dir: str | Path | None = None,
    target_roots: dict[str, str | Path] | None = None,
    validate_geometry: bool = True,
    condition: str = "A",
    refinement_manifest: str | Path | None = None,
    tactile_profile: str | Path | None = None,
    require_real_refinement: bool = False,
    use_cuda_graph: bool = True,
    visual_backend: str | None = None,
    camera_width: int = 96,
    camera_height: int = 72,
) -> RLEnvironmentCfg:
    """Build one matched-interface A/B/C environment.

    Privileged object poses, contact clauses, and penetration diagnostics are
    critic-only. A/B expose zero tactile values plus a false validity mask; C
    is rejected during intake unless calibrated hardware evidence exists.
    """

    if num_envs is None:
        num_envs = int(os.environ.get("LITCHISIM_NUM_ENVS", "128" if training else "1"))
    if visual_backend is None:
        visual_backend = "ovrtx" if training else "none"
    runtime = RuntimeCfg(
        factory=PlaceObjectBasketRuntime,
        kwargs={
            "num_envs": num_envs,
            "device": device,
            "physics_dt": OFFICIAL_PHYSICS_DT,
            "asset_root": asset_root,
            "embodiment_dir": embodiment_dir,
            "basket_dir": basket_dir,
            "target_roots": target_roots,
            "validate_geometry": validate_geometry,
            "condition": condition,
            "refinement_manifest": refinement_manifest,
            "tactile_profile": tactile_profile,
            "require_real_refinement": require_real_refinement,
            "use_cuda_graph": use_cuda_graph,
            "visual_backend": visual_backend,
            "camera_width": camera_width,
            "camera_height": camera_height,
        },
    )
    actor_terms = {
        "joint_pos": ObservationTermCfg(func=mdp.controlled_qpos),
        "joint_vel": ObservationTermCfg(func=mdp.controlled_qvel, scale=0.1),
        "end_effectors": ObservationTermCfg(func=mdp.end_effectors),
        "arm_assignment": ObservationTermCfg(func=mdp.arm_assignment),
        "target_identity": ObservationTermCfg(func=mdp.target_identity),
        "basket_identity": ObservationTermCfg(func=mdp.basket_identity),
        "initial_scene_state": ObservationTermCfg(func=mdp.initial_scene_state),
        "episode_phase": ObservationTermCfg(func=mdp.episode_phase),
        "last_action": ObservationTermCfg(func=mdp.last_action),
        "tactile": ObservationTermCfg(func=mdp.tactile),
        "tactile_valid": ObservationTermCfg(func=mdp.tactile_valid),
    }
    critic_terms = {
        **actor_terms,
        "basket_pose": ObservationTermCfg(func=mdp.basket_pose),
        "basket_twist": ObservationTermCfg(func=mdp.basket_twist),
        "target_pose": ObservationTermCfg(func=mdp.target_pose),
        "target_twist": ObservationTermCfg(func=mdp.target_twist),
        "success_clauses": ObservationTermCfg(func=mdp.success_clauses),
    }
    return RLEnvironmentCfg(
        runtime=runtime,
        decimation=DECIMATION,
        episode_length_s=EPISODE_LENGTH_S,
        seed=0,
        observations={
            "actor": ObservationGroupCfg(terms=actor_terms, concatenate_terms=True),
            "visual": ObservationGroupCfg(
                terms={"rgb": ObservationTermCfg(func=mdp.rgb)},
                concatenate_terms=False,
                preserve_single_term_shape=True,
            ),
            "critic": ObservationGroupCfg(terms=critic_terms, concatenate_terms=True),
        },
        actions={
            "joint_targets": ActionTermCfg(
                func=mdp.absolute_joint_targets,
                action_dim=14,
                scale=1.0,
                offset=0.0,
                clip=(-1.0, 1.0),
            )
        },
        rewards={
            "official_success": RewardTermCfg(func=mdp.success_reward, weight=1.0),
        },
        terminations={
            "official_success": TerminationTermCfg(func=mdp.official_success_termination),
            "time_out": TerminationTermCfg(func=mdp.time_out, time_out=True),
            "physics_diverged": TerminationTermCfg(func=mdp.physics_diverged),
        },
        scale_rewards_by_dt=False,
    )
