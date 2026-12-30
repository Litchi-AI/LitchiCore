"""Factory exposing the Warp wax-apple cutting scene as an RL backend."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import warp as wp
import yaml

from .batched_backend import BatchedWaxAppleCutBackend
from .scene import build

_REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
_DEFAULT_CONFIG = _REPOSITORY_ROOT / "configs" / "wax_apple_cut.yaml"


def _resolve_config_path(config_path: str | Path | None = None) -> Path:
    if config_path is None:
        config_path = os.environ.get(
            "LITCHISIM_TASK_CONFIG",
            os.environ.get("LITCHISIM_LEMON_CUT_CONFIG"),
        )
    path = Path(config_path) if config_path else _DEFAULT_CONFIG
    if not path.is_absolute() and not path.is_file():
        path = _REPOSITORY_ROOT / path
    return path.resolve()


def load_wax_apple_cut_rl_config(
    config_path: str | Path | None = None,
) -> dict[str, Any]:
    path = _resolve_config_path(config_path)
    with path.open() as stream:
        cfg = yaml.safe_load(stream)
    if not isinstance(cfg, dict):
        raise ValueError(f"Wax-apple cut config must be a YAML mapping: {path}")
    device = os.environ.get("LITCHISIM_RL_DEVICE", "cuda:0")
    cfg.setdefault("sim", {})["device"] = "cuda:0" if device == "cuda" else device
    cfg.setdefault("diagnostics", {})["every"] = 0
    cfg.setdefault("rl", {})["enabled"] = True
    return cfg


def make_wax_apple_cut_backend(
    config_path: str | Path | None = None,
    *,
    num_envs: int | None = None,
    device: str | None = None,
    visualize: bool | None = None,
) -> BatchedWaxAppleCutBackend:
    if num_envs is None:
        num_envs = int(os.environ.get("LITCHISIM_NUM_ENVS", "1"))
    if visualize is None:
        visualize = os.environ.get("LITCHISIM_VISUALIZE", "0") == "1"
    if visualize and num_envs != 1:
        raise ValueError("wax-apple visualization supports exactly one environment")
    path = _resolve_config_path(config_path)
    cfg = load_wax_apple_cut_rl_config(path)
    cfg["rl"]["num_envs"] = num_envs
    if device is not None:
        cfg["sim"]["device"] = "cuda:0" if device == "cuda" else device
    device = cfg["sim"]["device"]
    if not device.startswith("cuda") or num_envs < 1:
        raise ValueError("wax-apple training needs CUDA and at least one world")
    wp.init()
    with wp.ScopedDevice(device):
        backend = build(cfg, path).runtime_backend
    if not isinstance(backend, BatchedWaxAppleCutBackend):
        raise TypeError("wax-apple cut scene did not expose its RL backend")
    return backend
