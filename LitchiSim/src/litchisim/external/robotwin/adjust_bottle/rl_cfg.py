"""PPO configuration for the first adjust_bottle training gate."""

from __future__ import annotations

from litchisim.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg


def make_adjust_bottle_ppo_cfg() -> RslRlOnPolicyRunnerCfg:
    return RslRlOnPolicyRunnerCfg(
        seed=0,
        num_steps_per_env=24,
        max_iterations=5_000,
        save_interval=250,
        experiment_name="robotwin_adjust_bottle",
        logger="tensorboard",
        clip_actions=None,
        obs_groups={
            "actor": ("actor", "visual"),
            "critic": ("critic",),
        },
        actor=RslRlModelCfg(
            hidden_dims=(256, 256, 128),
            activation="elu",
            obs_normalization=False,
            cnn_cfg={
                "output_channels": (16, 32, 32),
                "kernel_size": (5, 3, 3),
                "stride": (2, 2, 2),
                "padding": "zeros",
                "global_pool": "none",
                "flatten": True,
            },
            distribution_cfg={
                "class_name": "GaussianDistribution",
                "init_std": 0.002,
                "std_type": "scalar",
                "learn_std": False,
            },
            class_name=(
                "litchisim.external.robotwin.adjust_bottle.visual_model:"
                "AdjustBottleVisualActor"
            ),
        ),
        critic=RslRlModelCfg(
            hidden_dims=(256, 256, 128),
            activation="elu",
            obs_normalization=True,
        ),
        algorithm=RslRlPpoAlgorithmCfg(
            value_loss_coef=1.0,
            use_clipped_value_loss=True,
            clip_param=0.2,
            entropy_coef=0.01,
            num_learning_epochs=5,
            num_mini_batches=4,
            learning_rate=3.0e-4,
            schedule="adaptive",
            gamma=0.99,
            lam=0.95,
            desired_kl=0.01,
            max_grad_norm=1.0,
        ),
    )
