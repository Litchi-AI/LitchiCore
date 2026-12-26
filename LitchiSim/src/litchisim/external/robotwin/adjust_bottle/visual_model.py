"""Compact RGB + proprioception actor used by the migration training gate."""

from __future__ import annotations

import copy
from typing import Any

import torch

try:
    from rsl_rl.models import MLPModel
    from rsl_rl.modules import CNN, HiddenState
except ImportError:  # pragma: no cover - RSL-RL is an optional dependency.
    MLPModel = torch.nn.Module  # type: ignore[assignment,misc]
    CNN = None  # type: ignore[assignment]
    HiddenState = Any  # type: ignore[assignment]


class AdjustBottleVisualActor(MLPModel):  # type: ignore[misc]
    """Encode OVRTX RGB with a small CNN and fuse it with actor state.

    RSL-RL's stock CNN model expects each image at the TensorDict root, so this
    thin adapter reads ``visual`` and otherwise retains the stock distribution,
    normalization, PPO, and checkpoint behavior. The
    environment exposes the single image term directly as the top-level
    ``visual`` tensor so RSL-RL rollout storage can batch it without nesting.
    """

    def __init__(
        self,
        obs,
        obs_groups: dict[str, list[str]],
        obs_set: str,
        output_dim: int,
        hidden_dims: tuple[int, ...] | list[int] = (256, 256, 128),
        activation: str = "elu",
        obs_normalization: bool = True,
        distribution_cfg: dict | None = None,
        cnn_cfg: dict[str, Any] | None = None,
        zero_init_last_layer: bool = True,
    ) -> None:
        if CNN is None:
            raise ImportError("AdjustBottleVisualActor requires rsl-rl-lib")
        if obs_set != "actor":
            raise ValueError("AdjustBottleVisualActor is only valid for the actor")
        rgb = obs["visual"]
        if rgb.ndim != 4 or rgb.shape[1] != 3:
            raise ValueError(
                f"visual must have shape [N, 3, H, W], got {tuple(rgb.shape)}"
            )
        config = {
            "output_channels": (16, 32, 32),
            "kernel_size": (5, 3, 3),
            "stride": (2, 2, 2),
            "padding": "zeros",
            "activation": activation,
            # Preserve the bottle's image-plane location.  Global pooling made
            # the original gate insensitive to where an object appeared.
            "global_pool": "none",
            "flatten": True,
        }
        config.update(cnn_cfg or {})
        input_dim = tuple(int(value) for value in rgb.shape[-2:])
        probe = CNN(
            input_dim=input_dim,
            input_channels=3,
            **config,
        )
        self.cnn_latent_dim = int(probe.output_dim)
        state_groups = copy.deepcopy(obs_groups)
        state_groups[obs_set] = ["actor"]
        super().__init__(
            obs,
            state_groups,
            obs_set,
            output_dim,
            hidden_dims,
            activation,
            obs_normalization,
            distribution_cfg,
        )
        self.rgb_encoder = CNN(input_dim=input_dim, input_channels=3, **config)
        if zero_init_last_layer:
            linears = [
                module for module in self.mlp.modules() if isinstance(module, torch.nn.Linear)
            ]
            if not linears:
                raise ValueError("visual actor MLP has no linear output layer")
            torch.nn.init.zeros_(linears[-1].weight)
            torch.nn.init.zeros_(linears[-1].bias)

    def _get_latent_dim(self) -> int:
        return self.obs_dim + self.cnn_latent_dim

    def get_latent(
        self,
        obs,
        masks: torch.Tensor | None = None,
        hidden_state: HiddenState = None,
    ) -> torch.Tensor:
        state = super().get_latent(obs, masks, hidden_state)
        rgb = torch.nan_to_num(
            obs["visual"], nan=0.0, posinf=1.0, neginf=0.0
        ).clamp_(0.0, 1.0)
        return torch.cat((state, self.rgb_encoder(rgb)), dim=-1)

    def as_jit(self) -> torch.nn.Module:
        raise NotImplementedError(
            "The task-local OVRTX gate is evaluated from its native TensorDict policy"
        )

    def as_onnx(self, verbose: bool = False) -> torch.nn.Module:
        del verbose
        raise NotImplementedError(
            "The task-local OVRTX gate is evaluated from its native TensorDict policy"
        )
