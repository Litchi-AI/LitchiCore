"""RSL-RL PPO defaults for wax-apple cutting."""

from __future__ import annotations

from litchisim.tasks.cutting import make_cutting_ppo_cfg


def make_wax_apple_cut_ppo_cfg():
    cfg = make_cutting_ppo_cfg(
        experiment_name="wax_apple_cut", run_name="warp_safe_velocity"
    )
    cfg.num_steps_per_env = 64
    # At 32 worlds this budgets 614,400 policy transitions.
    cfg.max_iterations = 300
    cfg.save_interval = 25
    return cfg
