"""RSL-RL PPO defaults for wax-apple cutting."""

from __future__ import annotations

from litchisim.tasks.cutting import make_cutting_ppo_cfg


def make_wax_apple_cut_ppo_cfg():
    cfg = make_cutting_ppo_cfg(
        experiment_name="wax_apple_cut", run_name="warp_safe_velocity"
    )
    cfg.num_steps_per_env = 64
    # With 32 batched worlds this is 614,400 transitions.  The deterministic
    # reference scene reaches >95% stochastic success in roughly 20 updates;
    # 300 leaves ample budget for seed variance without inheriting lemon MPM's
    # multi-day 2,000-update default.
    cfg.max_iterations = 300
    cfg.save_interval = 25
    return cfg
