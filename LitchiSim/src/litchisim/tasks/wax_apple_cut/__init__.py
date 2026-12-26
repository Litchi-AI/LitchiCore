"""Manager-based RL task for the Warp wax-apple cutting scene."""

from .env_cfg import make_wax_apple_cut_env_cfg
from .register import TASK_ID, register_wax_apple_cut_task
from .rl_cfg import make_wax_apple_cut_ppo_cfg

__all__ = [
    "TASK_ID",
    "make_wax_apple_cut_env_cfg",
    "make_wax_apple_cut_ppo_cfg",
    "register_wax_apple_cut_task",
]
