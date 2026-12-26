"""Explicit registration of LitchiSim's RoboTwin migration IDs."""

import gymnasium as gym

from .._torch_wrappers import TimeLimit
from .tasks import TASKS

ENTRY_POINT = "litchisim.external.robotwin.env:RoboTwinEnv"


def register_environments():
    for task, profile in TASKS.items():
        env_id = f"LitchiSim-RoboTwin-{task}-v1"
        existing = gym.registry.get(env_id)
        wrappers = (TimeLimit.wrapper_spec(max_episode_steps=profile["horizon"]),)
        if existing is not None and (
            existing.entry_point != ENTRY_POINT or existing.kwargs != {"task": task}
            or existing.additional_wrappers != wrappers or existing.max_episode_steps is not None
            or not existing.disable_env_checker or existing.order_enforce
        ):
            raise ValueError(f"Gymnasium registry collision: {env_id}")
    for task, profile in TASKS.items():
        env_id = f"LitchiSim-RoboTwin-{task}-v1"
        if env_id not in gym.registry:
            gym.register(env_id, entry_point=ENTRY_POINT, kwargs={"task": task},
                         additional_wrappers=(TimeLimit.wrapper_spec(max_episode_steps=profile["horizon"]),),
                         disable_env_checker=True, order_enforce=False)
