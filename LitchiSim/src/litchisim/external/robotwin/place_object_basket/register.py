"""Register the formal LitchiSim RL task."""

from __future__ import annotations

import os

from litchisim.rl import LitchiSimOnPolicyRunner, list_tasks, register_litchisim_task

from .env_cfg import make_place_object_basket_env_cfg
from .rl_cfg import make_place_object_basket_ppo_cfg

TASK_ID = "LitchiSim-RoboTwin-PlaceObjectBasket-v0"


def register_place_object_basket_task() -> None:
    if TASK_ID in list_tasks():
        return
    device = os.environ.get("LITCHISIM_RL_DEVICE", "cuda:0")
    register_litchisim_task(
        TASK_ID,
        env_cfg=make_place_object_basket_env_cfg(device=device, training=True),
        play_env_cfg=make_place_object_basket_env_cfg(device=device, training=False),
        rl_cfg=make_place_object_basket_ppo_cfg(),
        runner_cls=LitchiSimOnPolicyRunner,
    )


register_place_object_basket_task()
