"""Register the Warp wax-apple cutting task with LitchiSim RL."""

from __future__ import annotations

import os

from litchisim.rl import list_tasks
from litchisim.tasks.wax_apple_cut import (
    TASK_ID,
    register_wax_apple_cut_task,
)

from .rl_backend import load_wax_apple_cut_rl_config, make_wax_apple_cut_backend


def register() -> None:
    if TASK_ID in list_tasks():
        return
    cfg = load_wax_apple_cut_rl_config()
    rl_cfg = cfg.get("rl", {}) or {}
    register_wax_apple_cut_task(
        make_wax_apple_cut_backend,
        device=os.environ.get("LITCHISIM_RL_DEVICE", "cpu"),
        hand_collision_penalty_weight=float(
            rl_cfg.get("hand_collision_penalty_weight", 25.0)
        ),
        hand_penetration_scale=float(rl_cfg.get("hand_penetration_scale", 0.005)),
    )


register()
