"""Task registration for the scissors manipulation motion-tracking task.

Importing this module registers ``LitchiSim-ScissorsManipulation-v0``; it is the
``--registration-module`` for ``litchisim rl train`` / ``litchisim rl eval``:

    uv run --extra rl litchisim rl train \
        --registration-module litchisim.tasks.scissors_manipulation.register \
        --task LitchiSim-ScissorsManipulation-v0 --num-envs 256 --device cuda:0
"""

from __future__ import annotations

import os

from litchisim.rl import (
    LitchiSimOnPolicyRunner,
    list_tasks,
    register_litchisim_task,
)

from .env_cfg import make_scissors_manipulation_env_cfg
from .rl_cfg import make_scissors_manipulation_ppo_cfg

TASK_ID = "LitchiSim-ScissorsManipulation-v0"

_device = os.environ.get("LITCHISIM_RL_DEVICE", "cuda:0")
# Opt-in failure-focused RSI sampling (see mdp.adaptive_rsi_record).
_adaptive = os.environ.get("LITCHISIM_SCISSORS_ADAPTIVE_RSI", "0") == "1"


def register_scissors_manipulation_task() -> None:
    """Idempotent registration, using the shared task registry."""
    if TASK_ID in list_tasks():
        return
    register_litchisim_task(
        TASK_ID,
        env_cfg=make_scissors_manipulation_env_cfg(device=_device, training=True, adaptive_rsi=_adaptive),
        play_env_cfg=make_scissors_manipulation_env_cfg(device=_device, training=False),
        rl_cfg=make_scissors_manipulation_ppo_cfg(),
        runner_cls=LitchiSimOnPolicyRunner,
    )


register_scissors_manipulation_task()
