"""Register the Warp wax-apple cutting task with LitchiSim RL."""

from functools import partial

from litchisim.rl import (
    LitchiSimOnPolicyRunner,
    RLTask,
    RLTaskContext,
    list_tasks,
    register_task,
)
from litchisim.tasks.wax_apple_cut import (
    TASK_ID,
    make_wax_apple_cut_env_cfg,
    make_wax_apple_cut_ppo_cfg,
)

from .rl_backend import load_wax_apple_cut_rl_config, make_wax_apple_cut_backend


def _environment(context: RLTaskContext):
    cfg = load_wax_apple_cut_rl_config(context.config_path)
    # A default load_env_cfg() has no accelerator or batch selection. Keep the
    # legacy launcher environment in this case. Explicit CUDA contexts bind
    # their own values even if another task was previously loaded.
    default = context == RLTaskContext(training=context.training)
    device = cfg["sim"]["device"] if default else context.device
    if device == "cuda":
        device = "cuda:0"
    rl = cfg["rl"]
    backend = partial(
        make_wax_apple_cut_backend, context.config_path, device=device,
        num_envs=None if default else context.num_envs,
        visualize=None if default else context.visualize,
    )
    env = make_wax_apple_cut_env_cfg(
        backend,
        training=context.training,
        device=device,
        hand_collision_penalty_weight=float(rl.get("hand_collision_penalty_weight", 25.0)),
        hand_penetration_scale=float(rl.get("hand_penetration_scale", 0.005)),
    )
    if context.seed is not None:
        env.seed = context.seed
    return env


def register() -> None:
    if TASK_ID not in list_tasks():
        register_task(RLTask(
            task_id=TASK_ID,
            environment_cfg=_environment,
            trainer_cfg=lambda context: make_wax_apple_cut_ppo_cfg(),
            runner_cls=LitchiSimOnPolicyRunner,
        ))


register()
