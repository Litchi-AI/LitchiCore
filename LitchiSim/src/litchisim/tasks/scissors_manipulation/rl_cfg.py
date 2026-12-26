"""PPO configuration for the scissors manipulation task — regrind's recipe on rsl-rl 5.x."""

from __future__ import annotations

from litchisim.rl import (
    RslRlModelCfg,
    RslRlOnPolicyRunnerCfg,
    RslRlPpoAlgorithmCfg,
    ZeroInitModelCfg,
)


def make_scissors_manipulation_ppo_cfg() -> RslRlOnPolicyRunnerCfg:
    return RslRlOnPolicyRunnerCfg(
        seed=0,
        num_steps_per_env=24,
        max_iterations=20_000,
        save_interval=500,
        experiment_name="scissors_manipulation",
        logger="tensorboard",
        clip_actions=None,
        actor=ZeroInitModelCfg(
            hidden_dims=(1024, 512, 256, 128),
            activation="elu",
            obs_normalization=True,
            distribution_cfg={
                "class_name": "GaussianDistribution",
                "init_std": 0.5,
                "std_type": "scalar",
            },
        ),
        critic=RslRlModelCfg(
            hidden_dims=(1024, 512, 256, 128),
            activation="elu",
            obs_normalization=True,
        ),
        algorithm=RslRlPpoAlgorithmCfg(
            value_loss_coef=1.0,
            use_clipped_value_loss=True,
            clip_param=0.2,
            entropy_coef=0.002,
            num_learning_epochs=5,
            num_mini_batches=4,
            learning_rate=1.0e-3,
            schedule="adaptive",
            gamma=0.998,
            lam=0.95,
            desired_kl=0.01,
            max_grad_norm=1.0,
        ),
    )
