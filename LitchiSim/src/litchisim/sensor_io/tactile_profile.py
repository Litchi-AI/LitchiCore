"""Versioned tactile calibration profiles for simulation and RL reuse."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from types import MappingProxyType

import numpy as np


TACTILE_CALIBRATION_PROFILE_SCHEMA = "litchisim.tactile-calibration-profile/v1"
TACTILE_PROFILE_PARAMETER_NAMES = (
    "normal_stiffness_pa_per_m",
    "shear_stiffness_pa_per_m",
    "depth_per_level_m",
    "spatial_response_sigma_m",
    "readout_gamma",
    "latency_s",
    "rise_time_constant_s",
    "fall_time_constant_s",
)
_DEFAULT_TACTILE_PROFILE_SCOPE = (
    "per-sensor tactile observation response with fixed contact and taxel topology"
)


@dataclass(frozen=True)
class TactileCalibrationProfile:
    """One named value per sensor with provenance and validation status."""

    sensor_names: tuple[str, ...]
    parameters: Mapping[str, np.ndarray]
    source: str
    validated: bool = False
    validation_metrics: Mapping[str, float] = field(default_factory=dict)
    scope: str = _DEFAULT_TACTILE_PROFILE_SCOPE
    schema_version: str = field(
        default=TACTILE_CALIBRATION_PROFILE_SCHEMA,
        init=False,
    )

    def __post_init__(self) -> None:
        names = tuple(str(name) for name in self.sensor_names)
        if not names or any(not name.strip() for name in names):
            raise ValueError("tactile calibration profile needs sensor names")
        if len(set(names)) != len(names):
            raise ValueError("tactile calibration profile sensor names must be unique")
        source = str(self.source).strip()
        if not source:
            raise ValueError("tactile calibration profile source is required")
        unknown = set(self.parameters) - set(TACTILE_PROFILE_PARAMETER_NAMES)
        if unknown:
            raise ValueError(
                "unknown tactile calibration parameters: "
                + ", ".join(sorted(unknown))
            )
        if not self.parameters:
            raise ValueError("tactile calibration profile needs parameters")
        normalized: dict[str, np.ndarray] = {}
        for parameter, raw in self.parameters.items():
            values = np.asarray(raw, dtype=np.float32)
            if values.shape != (len(names),) or not np.isfinite(values).all():
                raise ValueError(
                    f"tactile profile parameter {parameter} must align with sensors"
                )
            if parameter in {
                "spatial_response_sigma_m",
                "latency_s",
                "rise_time_constant_s",
                "fall_time_constant_s",
            }:
                if np.any(values < 0.0):
                    raise ValueError(
                        f"tactile profile parameter {parameter} "
                        "must be nonnegative"
                    )
            elif np.any(values <= 0.0):
                raise ValueError(
                    f"tactile profile parameter {parameter} must be positive"
                )
            normalized[parameter] = values.copy()
        metrics: dict[str, float] = {}
        for name, raw in self.validation_metrics.items():
            value = float(raw)
            if not str(name).strip() or not math.isfinite(value):
                raise ValueError("tactile profile validation metrics must be finite")
            metrics[str(name)] = value
        if self.validated and not metrics:
            raise ValueError(
                "validated tactile calibration profile needs held-out metrics"
            )
        object.__setattr__(self, "sensor_names", names)
        object.__setattr__(self, "parameters", MappingProxyType(normalized))
        object.__setattr__(self, "validation_metrics", MappingProxyType(metrics))
        object.__setattr__(self, "source", source)


def load_tactile_calibration_profile(
    path: str | Path,
    *,
    require_validated: bool = True,
) -> TactileCalibrationProfile:
    source = Path(path)
    payload = json.loads(source.read_text(encoding="utf-8"))
    if payload.get("schema_version") != TACTILE_CALIBRATION_PROFILE_SCHEMA:
        raise ValueError("unsupported tactile calibration profile schema")
    profile = TactileCalibrationProfile(
        sensor_names=tuple(payload.get("sensor_names", ())),
        parameters=payload.get("parameters", {}),
        source=str(payload.get("source", "")),
        validated=bool(payload.get("validated", False)),
        validation_metrics=payload.get("validation_metrics", {}),
        scope=str(payload.get("scope", "")),
    )
    if require_validated and not profile.validated:
        raise ValueError(
            "refusing unvalidated tactile calibration profile for simulation/RL"
        )
    return profile


__all__ = [
    "TACTILE_CALIBRATION_PROFILE_SCHEMA",
    "TACTILE_PROFILE_PARAMETER_NAMES",
    "TactileCalibrationProfile",
    "load_tactile_calibration_profile",
]
