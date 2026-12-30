"""RL environment configuration for wax-apple cutting."""

from __future__ import annotations

from collections.abc import Callable

from litchisim.rl import (
    ActionTermCfg,
    MetricsTermCfg,
    ObservationGroupCfg,
    ObservationTermCfg,
    RLEnvironmentCfg,
    RewardTermCfg,
    RuntimeCfg,
    SignalBackend,
    SignalCommandCfg,
    SignalRuntime,
    TerminationTermCfg,
)

from . import mdp


def make_wax_apple_cut_env_cfg(
    backend_factory: Callable[[], SignalBackend],
    *,
    device: str = "cuda:0",
    training: bool = True,
    hand_collision_penalty_weight: float = 25.0,
    hand_penetration_scale: float = 0.005,
) -> RLEnvironmentCfg:
    runtime = RuntimeCfg(
        factory=SignalRuntime,
        kwargs={
            "backend_factory": backend_factory,
            "device": device,
            "commands": {
                "knife_velocity": SignalCommandCfg(
                    backend_method="set_knife_velocity", shape=(3,)
                )
            },
            "required_signals": (
                "knife_pos",
                "knife_velocity",
                "fruit_pos",
                "support_forces",
                "knife_forces",
                "support_loaded",
                "knife_loaded",
                "success",
                "invalid_physics",
                "damage_fraction",
                "cut_coverage",
                "cut_separation",
                "blade_hand_clearance",
                "blade_hand_penetration",
                "blade_hand_collision",
                "minimum_blade_hand_clearance",
                "separated",
                "ik_failure",
            ),
            "deltas": {"damage_delta": "damage_fraction"},
            "rebuild_on_reset": False,
            "reuse_initial_state_on_first_reset": True,
        },
    )
    actor_terms = {
        "knife_pos": ObservationTermCfg(func=mdp.knife_position, scale=5.0),
        "knife_vel": ObservationTermCfg(func=mdp.knife_velocity, scale=8.0),
        "fruit_offset": ObservationTermCfg(func=mdp.fruit_offset, scale=10.0),
        "support_forces": ObservationTermCfg(func=mdp.signal, params={"name": "support_forces"}),
        "knife_forces": ObservationTermCfg(func=mdp.signal, params={"name": "knife_forces"}, scale=.1),
        "support_loaded": ObservationTermCfg(func=mdp.signal, params={"name": "support_loaded"}),
        "knife_loaded": ObservationTermCfg(func=mdp.signal, params={"name": "knife_loaded"}),
        "damage": ObservationTermCfg(func=mdp.damage_fraction),
        "coverage": ObservationTermCfg(func=mdp.cut_coverage),
        "separated": ObservationTermCfg(func=mdp.separated),
        "hand_clearance": ObservationTermCfg(
            func=mdp.blade_hand_clearance, scale=100.0, clip=(-2.0, 2.0)
        ),
        "hand_penetration": ObservationTermCfg(
            func=mdp.blade_hand_penetration, scale=200.0, clip=(0.0, 4.0)
        ),
        "hand_collision": ObservationTermCfg(func=mdp.blade_hand_collision),
        "last_action": ObservationTermCfg(func=mdp.last_action),
    }
    return RLEnvironmentCfg(
        runtime=runtime,
        decimation=4,
        episode_length_s=1.25,
        observations={
            "actor": ObservationGroupCfg(
                terms=actor_terms,
                concatenate_terms=True,
                enable_corruption=training,
            ),
            "critic": ObservationGroupCfg(
                terms={
                    **actor_terms,
                    "min_hand_clearance": ObservationTermCfg(
                        func=mdp.minimum_blade_hand_clearance,
                        scale=100.0,
                        clip=(-2.0, 2.0),
                    ),
                },
                concatenate_terms=True,
                enable_corruption=False,
            ),
        },
        actions={
            "knife_velocity": ActionTermCfg(
                func=mdp.set_knife_velocity,
                action_dim=3,
                # Policy order is X, down, Y. A small downward prior prevents
                # the initial policy from spending the full episode stationary.
                scale=(0.04, 0.08, 0.04),
                offset=(0.0, -0.035, 0.0),
                clip=(-1.0, 1.0),
            )
        },
        rewards={
            "damage_progress": RewardTermCfg(
                func=mdp.damage_progress, weight=12.0
            ),
            "downward_velocity": RewardTermCfg(
                func=mdp.downward_velocity_reward, weight=0.08
            ),
            "separation": RewardTermCfg(func=mdp.separation_bonus, weight=30.0),
            # A crossing costs at least -25 in one policy step and grows to
            # -125 for deep penetration. This dominates shaping rewards.
            "hand_cut": RewardTermCfg(
                func=mdp.hand_cut_penalty,
                weight=-abs(float(hand_collision_penalty_weight)),
                params={"penetration_scale": float(hand_penetration_scale)},
            ),
            "action_l2": RewardTermCfg(func=mdp.action_l2, weight=-0.002),
            "action_rate": RewardTermCfg(
                func=mdp.action_rate_l2, weight=-0.006
            ),
            "alive": RewardTermCfg(func=mdp.alive, weight=-0.001),
        },
        terminations={
            "time_out": TerminationTermCfg(func=mdp.time_out, time_out=True),
            "success": TerminationTermCfg(func=mdp.success),
            "unsafe_split": TerminationTermCfg(func=mdp.unsafe_split),
            "invalid_physics": TerminationTermCfg(func=mdp.invalid_physics),
            "hand_cut": TerminationTermCfg(func=mdp.hand_cut),
            "ik_failure": TerminationTermCfg(func=mdp.ik_failure),
            "knife_out_of_bounds": TerminationTermCfg(
                func=mdp.knife_out_of_bounds,
                params={
                    "lower": (0.30, -0.050, 0.055),
                    "upper": (0.50, 0.020, 0.180),
                },
            ),
        },
        metrics={
            "success": MetricsTermCfg(func=mdp.separation_bonus),
            "support_loaded": MetricsTermCfg(func=mdp.signal, params={"name": "support_loaded"}),
            "knife_loaded": MetricsTermCfg(func=mdp.signal, params={"name": "knife_loaded"}),
            "damage_fraction": MetricsTermCfg(func=mdp.damage_fraction),
            "cut_separation": MetricsTermCfg(func=mdp.cut_separation),
            "blade_hand_clearance": MetricsTermCfg(
                func=mdp.blade_hand_clearance
            ),
            "blade_hand_penetration": MetricsTermCfg(
                func=mdp.blade_hand_penetration
            ),
            "blade_hand_collision": MetricsTermCfg(
                func=mdp.blade_hand_collision
            ),
        },
        seed=42,
        is_finite_horizon=False,
        auto_reset=True,
        scale_rewards_by_dt=False,
    )
