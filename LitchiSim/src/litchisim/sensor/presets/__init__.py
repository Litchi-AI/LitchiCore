"""Physical-device presets composed from independently configured sensors."""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np

from ..group import SensorGroup
from ..tactile._field import TactileGridConfig
from ..tactile.group import TactileSurfaceGeometry
from .sharpa_wave import (
    SHARPA_WAVE_TACTILE_ZONES,
    create_sharpa_wave_sensor_group,
)
from .wuji_hand_v1 import (
    WUJI_HAND_V1_READOUT,
    WUJI_TACTILE_COLS,
    WUJI_TACTILE_MAX_PRESSURE_PA,
    WUJI_TACTILE_MAX_SAMPLE_HZ,
    WUJI_TACTILE_ROWS,
    WUJI_TACTILE_ZONES,
    WujiHandTactileEncoder,
    WujiHandTactileFrame,
    WujiHandTactileLayout,
    create_wuji_hand_v1_sensor_group,
)


SENSOR_GROUP_PRESETS = ("sharpa_wave", "wuji_hand_v1")
# Compatibility name for callers written before presets moved above a family.
TACTILE_SENSOR_PRESETS = SENSOR_GROUP_PRESETS


def create_sensor_group(
    preset_name: str,
    unit_names: Sequence[str],
    template: TactileGridConfig | None = None,
    *,
    sample_hz: float,
    surfaces: Mapping[str, TactileSurfaceGeometry] | None = None,
    hardware_valid_mask: np.ndarray | None = None,
    unit_overrides: Mapping[str, Mapping[str, object]] | None = None,
) -> SensorGroup:
    """Instantiate a physical-device preset from per-unit parameters.

    The built-in hand presets currently contain tactile units. The returned
    base type is deliberately heterogeneous so future device presets can add
    cameras, IMUs, contact switches, or other sensor families without changing
    the composition API.
    """

    if preset_name == "sharpa_wave":
        return create_sharpa_wave_sensor_group(
            unit_names,
            template,
            sample_hz=sample_hz,
            unit_overrides=unit_overrides,
        )
    if preset_name == "wuji_hand_v1":
        if template is None:
            raise ValueError("the Wuji preset requires an explicit tactile grid template")
        return create_wuji_hand_v1_sensor_group(
            unit_names,
            template,
            surfaces=surfaces or {},
            sample_hz=sample_hz,
            hardware_valid_mask=hardware_valid_mask,
            unit_overrides=unit_overrides,
        )
    raise ValueError(
        f"unknown sensor group preset {preset_name!r}; "
        f"expected one of {SENSOR_GROUP_PRESETS}"
    )


def create_tactile_sensor_group(
    preset_name: str,
    unit_names: Sequence[str],
    template: TactileGridConfig | None = None,
    *,
    sample_hz: float,
    surfaces: Mapping[str, TactileSurfaceGeometry] | None = None,
    hardware_valid_mask: np.ndarray | None = None,
    unit_overrides: Mapping[str, Mapping[str, object]] | None = None,
) -> SensorGroup:
    """Compatibility wrapper for :func:`create_sensor_group`."""

    return create_sensor_group(
        preset_name,
        unit_names,
        template,
        sample_hz=sample_hz,
        surfaces=surfaces,
        hardware_valid_mask=hardware_valid_mask,
        unit_overrides=unit_overrides,
    )


__all__ = [
    "SENSOR_GROUP_PRESETS",
    "SHARPA_WAVE_TACTILE_ZONES",
    "TACTILE_SENSOR_PRESETS",
    "WUJI_HAND_V1_READOUT",
    "WUJI_TACTILE_COLS",
    "WUJI_TACTILE_MAX_PRESSURE_PA",
    "WUJI_TACTILE_MAX_SAMPLE_HZ",
    "WUJI_TACTILE_ROWS",
    "WUJI_TACTILE_ZONES",
    "WujiHandTactileEncoder",
    "WujiHandTactileFrame",
    "WujiHandTactileLayout",
    "create_sensor_group",
    "create_sharpa_wave_sensor_group",
    "create_tactile_sensor_group",
    "create_wuji_hand_v1_sensor_group",
]
