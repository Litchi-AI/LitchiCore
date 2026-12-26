"""Factory exposing the Warp wax-apple cutting scene as an RL backend."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import warp as wp
import yaml

from .batched_backend import BatchedWaxAppleCutBackend
from .scene import WaxAppleCutSceneBackend, build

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
    cfg.setdefault("sim", {})["device"] = os.environ.get(
        "LITCHISIM_RL_DEVICE", "cpu"
    )
    cfg.setdefault("diagnostics", {})["every"] = 0
    cfg.setdefault("rl", {})["enabled"] = True
    return cfg


def make_wax_apple_cut_backend(
    config_path: str | Path | None = None,
) -> WaxAppleCutSceneBackend | BatchedWaxAppleCutBackend:
    num_envs = int(
        os.environ.get(
            "LITCHISIM_NUM_ENVS",
            os.environ.get("LITCHISIM_LEMON_CUT_NUM_ENVS", "1"),
        )
    )
    visualize = os.environ.get(
        "LITCHISIM_VISUALIZE",
        os.environ.get("LITCHISIM_LEMON_CUT_VISUALIZE", "0"),
    ) == "1"
    if visualize and num_envs != 1:
        raise ValueError("wax-apple visualization supports exactly one environment")
    path = _resolve_config_path(config_path)
    cfg = load_wax_apple_cut_rl_config(path)
    wp.init()
    setup = build(cfg, path)
    backend = setup.runtime_backend
    if not isinstance(backend, WaxAppleCutSceneBackend):
        raise TypeError("wax-apple cut scene did not expose its RL backend")
    if visualize:
        return backend
    return BatchedWaxAppleCutBackend(
        backend.training_template,
        num_envs=num_envs,
        device=os.environ.get("LITCHISIM_RL_DEVICE", "cpu"),
    )
