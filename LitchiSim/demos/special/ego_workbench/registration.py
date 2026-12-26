"""Opt-in registration for the framework-neutral LitchiSim RL managers."""
from functools import partial

from litchisim.rl.environment import RLEnvironmentCfg
from litchisim.rl.managers import (
    ActionTermCfg, ObservationGroupCfg, ObservationTermCfg,
    RewardTermCfg, TerminationTermCfg,
)
from litchisim.rl.runtime import RuntimeCfg
from litchisim.rl.task import RLTask, register_task

from .runtime import Runtime, TASKS


def _apply(env, action):
    env.runtime.action.copy_(action)


def _config(task, context):
    _, width, horizon = TASKS[task]
    return RLEnvironmentCfg(
        runtime=RuntimeCfg(factory=Runtime, kwargs=dict(
            task=task, num_envs=context.num_envs, device=context.device,
            seed=context.seed if context.seed is not None else 1,
            spread=float(context.option("spread", 1.0)))),
        seed=context.seed, episode_length_s=horizon * Runtime.physics_dt,
        actions={"tool": ActionTermCfg(func=_apply, action_dim=width)},
        observations={"actor": ObservationGroupCfg(terms={
            "state": ObservationTermCfg(func=lambda e: e.runtime.obs)})},
        rewards={"progress": RewardTermCfg(func=lambda e: e.runtime.reward)},
        scale_rewards_by_dt=False,
        terminations={
            "success": TerminationTermCfg(func=lambda e: e.runtime.success),
            "failure": TerminationTermCfg(func=lambda e: e.runtime.failure),
            "horizon": TerminationTermCfg(func=lambda e: e.runtime.timeout, time_out=True),
        },
    )


for _task in TASKS:
    register_task(RLTask(task_id=f"Ego-{_task}", environment_cfg=partial(_config, _task)))
