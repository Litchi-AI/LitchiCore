"""Registration helper for the Warp wax-apple cutting RL task."""

from __future__ import annotations

from collections.abc import Callable

from litchisim.rl import (
    LitchiSimOnPolicyRunner,
    SignalBackend,
    register_litchisim_task,
)

from .env_cfg import make_wax_apple_cut_env_cfg
from .rl_cfg import make_wax_apple_cut_ppo_cfg

TASK_ID = "LitchiSim-WaxAppleCut-v0"


def register_wax_apple_cut_task(
    backend_factory: Callable[[], SignalBackend],
    *,
    device: str = "cuda:0",
    task_id: str = TASK_ID,
    hand_collision_penalty_weight: float = 25.0,
    hand_penetration_scale: float = 0.005,
) -> None:
    register_litchisim_task(
        task_id=task_id,
        env_cfg=make_wax_apple_cut_env_cfg(
            backend_factory,
            device=device,
            training=True,
            hand_collision_penalty_weight=hand_collision_penalty_weight,
            hand_penetration_scale=hand_penetration_scale,
        ),
        play_env_cfg=make_wax_apple_cut_env_cfg(
            backend_factory,
            device=device,
            training=False,
            hand_collision_penalty_weight=hand_collision_penalty_weight,
            hand_penetration_scale=hand_penetration_scale,
        ),
        rl_cfg=make_wax_apple_cut_ppo_cfg(),
        runner_cls=LitchiSimOnPolicyRunner,
    )
