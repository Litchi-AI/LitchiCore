"""Measured-profile adapter for ideal thermal-camera observations.

The profile is produced from a real episode by LitchiHarness. It describes the
hardware-shaped numeric interface and measured timing/noise, not intrinsics,
extrinsics, emissivity, absolute accuracy, or task completion.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping

import numpy as np


PROFILE_SCHEMA = "litchi.thermal_sensor_profile/v1"


@dataclass(frozen=True)
class ThermalSensorProfile:
    """Validated immutable subset of a real thermal episode profile."""

    path: Path
    sha256: str
    raw_width: int
    raw_height: int
    policy_width: int
    policy_height: int
    sample_period_s: float
    transport_latency_s: float
    measurement_noise_std_c: float
    episode_background_temperature_c: float
    source: Mapping[str, Any]
    calibration_scope: Mapping[str, Any]
    background_coefficients_c: tuple[float, ...] | None = None
    sample_hold: bool = False

    @classmethod
    def load(cls, path: str | Path) -> "ThermalSensorProfile":
        source_path = Path(path).expanduser().resolve()
        if not source_path.is_file():
            raise FileNotFoundError(source_path)
        raw = json.loads(source_path.read_text())
        if raw.get("schema") != PROFILE_SCHEMA:
            raise ValueError(
                f"expected thermal profile schema {PROFILE_SCHEMA}, "
                f"got {raw.get('schema')!r}"
            )
        stream = raw.get("thermal_stream")
        adapter = raw.get("simulation_adapter")
        radiometry = raw.get("radiometry")
        validity = raw.get("validity")
        scope = raw.get("calibration_scope")
        source = raw.get("source")
        if not all(isinstance(value, dict) for value in (
            stream, adapter, radiometry, validity, scope, source
        )):
            raise ValueError("thermal profile sections must be mappings")
        if stream.get("topic") != "/thermal0/temperature/image_raw":
            raise ValueError("thermal profile names an unsupported source topic")
        if stream.get("encoding") != "32FC1":
            raise ValueError("thermal profile must describe numeric 32FC1 samples")
        if radiometry.get("unit") != "degree_Celsius":
            raise ValueError("thermal profile unit must be degree_Celsius")
        if validity.get("meaning") != "finite 32FC1 Celsius sample":
            raise ValueError("thermal profile has an unsupported validity convention")

        integer_fields = {
            "raw_width": stream.get("width"),
            "raw_height": stream.get("height"),
            "policy_width": adapter.get("policy_width"),
            "policy_height": adapter.get("policy_height"),
        }
        for name, value in integer_fields.items():
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"thermal profile {name} must be a positive integer")
        if not adapter.get("full_frame_aspect_preserved"):
            raise ValueError("thermal profile policy preprocessing must preserve aspect ratio")
        if adapter.get("method") != "finite-aware area mean":
            raise ValueError("unsupported thermal profile preprocessing method")

        numeric_fields = {
            "sample_period_s": adapter.get("sample_period_s"),
            "transport_latency_s": adapter.get("latency_s"),
            "measurement_noise_std_c": adapter.get("measurement_noise_std_c"),
            "episode_background_temperature_c": adapter.get(
                "episode_background_temperature_c"
            ),
        }
        response = adapter.get("fixed_view_response")
        coefficients = None
        if response is not None:
            if (not isinstance(response, dict) or response.get("model") != "fixed_view_quadratic_v1"
                    or response.get("sample_hold") is not True):
                raise ValueError("unsupported fixed-view thermal response")
            values = response.get("background_coefficients_c")
            if (not isinstance(values, list) or len(values) != 6
                    or any(type(v) not in (int, float) or not math.isfinite(v) for v in values)):
                raise ValueError("fixed-view background needs six finite Celsius coefficients")
            coefficients = tuple(map(float, values))
            numeric_fields["sample_period_s"] = response.get("sample_period_s")
            numeric_fields["measurement_noise_std_c"] = response.get("policy_noise_std_c")
            numeric_fields["episode_background_temperature_c"] = response.get("uniform_control_c")
        for name, value in numeric_fields.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"thermal profile {name} must be numeric")
            if not math.isfinite(value):
                raise ValueError(f"thermal profile {name} must be finite")
        if numeric_fields["sample_period_s"] <= 0:
            raise ValueError("thermal profile sample period must be positive")
        if numeric_fields["transport_latency_s"] < 0:
            raise ValueError("thermal profile transport latency must be nonnegative")
        if numeric_fields["measurement_noise_std_c"] < 0:
            raise ValueError("thermal profile noise must be nonnegative")
        if adapter.get("measurement_bias_c") is not None:
            raise ValueError(
                "absolute measurement bias must remain unresolved without a reference"
            )

        checksum = hashlib.sha256(source_path.read_bytes()).hexdigest()
        return cls(
            path=source_path,
            sha256=checksum,
            source=dict(source),
            calibration_scope=dict(scope),
            background_coefficients_c=coefficients,
            sample_hold=response is not None,
            **integer_fields,
            **numeric_fields,
        )

    def metadata(self) -> dict:
        return {
            "schema": PROFILE_SCHEMA,
            "path": str(self.path),
            "sha256": self.sha256,
            "raw_resolution": [self.raw_height, self.raw_width],
            "policy_resolution": [self.policy_height, self.policy_width],
            "fixed_view_response": self.background_coefficients_c is not None,
            "sample_hold": self.sample_hold,
            "sample_period_s": self.sample_period_s,
            "transport_latency_s": self.transport_latency_s,
            "measurement_noise_std_c": self.measurement_noise_std_c,
            "episode_background_temperature_c": (
                self.episode_background_temperature_c
            ),
            "source": dict(self.source),
            "calibration_scope": dict(self.calibration_scope),
        }


class ExposureClock:
    """Choose the first available physics state in each fixed sensor period."""

    def __init__(self, period_s=None):
        self.period_s = period_s
        self.query_time = None
        self.sample_time = None
        self.slot = None

    def _slot_at(self, time_s):
        if not math.isfinite(time_s) or time_s < 0:
            raise ValueError("thermal observation time must be finite and nonnegative")
        if self.query_time is not None and time_s < self.query_time:
            raise ValueError("thermal observation times must not go backwards")
        return time_s if self.period_s is None else math.floor(time_s / self.period_s + 1e-10)

    def due(self, time_s):
        return self._slot_at(time_s) != self.slot

    def poll(self, time_s):
        slot = self._slot_at(time_s)
        same_time = time_s == self.query_time
        reused = slot == self.slot
        self.query_time = time_s
        if not reused:
            self.slot = slot
            self.sample_time = time_s
        return reused, same_time


class ThermalObservationModel:
    """Map ideal liquid pixels to the measured hardware-shaped actor interface.

    Real 32FC1 frames are finite across the full image and do not provide the
    simulator's perfect liquid segmentation. Non-liquid or rigidly occluded
    pixels therefore receive a declared episode-derived background prior.
    The original liquid mask remains a separate diagnostic owned by the task.
    """

    def __init__(
        self,
        profile: ThermalSensorProfile,
        *,
        apply_episode_noise: bool = True,
        fill_non_liquid: bool = True,
        background_temperature_c: float | None = None,
        seed: int = 0,
    ) -> None:
        if not isinstance(profile, ThermalSensorProfile):
            raise TypeError("profile must be a ThermalSensorProfile")
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ValueError("thermal observation seed must be an integer")
        background = (
            profile.episode_background_temperature_c
            if background_temperature_c is None
            else float(background_temperature_c)
        )
        if not math.isfinite(background):
            raise ValueError("thermal background temperature must be finite")
        self.profile = profile
        self.apply_episode_noise = bool(apply_episode_noise)
        self.fill_non_liquid = bool(fill_non_liquid)
        self.background_temperature_c = background
        shape = (profile.policy_height, profile.policy_width)
        self.background_field_c = np.full(shape, background, dtype=np.float32)
        self.spatial_background = profile.background_coefficients_c is not None and background_temperature_c is None
        if self.spatial_background:
            y, x = np.indices(shape, dtype=np.float64)
            x = (x + 0.5) * (2 / shape[1]) - 1
            y = (y + 0.5) * (2 / shape[0]) - 1
            a, b, c, d, e, f = profile.background_coefficients_c
            self.background_field_c = (a + b*x + c*y + d*x*x + e*x*y + f*y*y).astype(np.float32)
        self.clock = ExposureClock(profile.sample_period_s if profile.sample_hold else None)
        self._rng = np.random.default_rng(seed)
        self._device_seed = seed
        self._last_temperature = None
        self._last_valid = None

    def observe(
        self,
        ideal_temperature_c: np.ndarray,
        liquid_surface_valid: np.ndarray,
        *,
        time_s: float,
    ) -> tuple[np.ndarray, np.ndarray, dict]:
        time_s = float(time_s)
        if not math.isfinite(time_s) or time_s < 0:
            raise ValueError("thermal observation time must be finite and nonnegative")
        temperature = np.asarray(ideal_temperature_c, dtype=np.float32)
        liquid_valid = np.asarray(liquid_surface_valid, dtype=bool)
        expected = (self.profile.policy_height, self.profile.policy_width)
        if temperature.shape != expected or liquid_valid.shape != expected:
            raise ValueError(
                f"thermal profile expects policy image {expected}, got "
                f"{temperature.shape} and {liquid_valid.shape}"
            )
        if not np.isfinite(temperature[liquid_valid]).all():
            raise ValueError("ideal thermal image contains a nonfinite liquid pixel")
        reused, same_time = self.clock.poll(time_s)
        if reused:
            return (self._last_temperature.copy(), self._last_valid.copy(),
                    self._metadata(self.clock, reused=True, same_time=same_time))

        if self.fill_non_liquid:
            output = np.where(
                liquid_valid, temperature, self.background_field_c
            ).astype(np.float32)
            sensor_valid = np.ones(expected, dtype=bool)
        else:
            output = np.where(liquid_valid, temperature, 0.0).astype(np.float32)
            sensor_valid = liquid_valid.copy()
        if self.apply_episode_noise and self.profile.measurement_noise_std_c > 0:
            noise = self._rng.normal(
                0.0, self.profile.measurement_noise_std_c, expected
            ).astype(np.float32)
            output[sensor_valid] += noise[sensor_valid]
        output[~sensor_valid] = 0.0
        self._last_temperature = output.copy()
        self._last_valid = sensor_valid.copy()
        return output, sensor_valid, self._metadata(self.clock, reused=False, same_time=False)

    def device_sample_due(self, time_s):
        device_model = getattr(self, '_device_observation', None)
        return device_model is None or device_model.clock.due(time_s)

    def observe_device(self, ideal_temperature_c, liquid_surface_valid, *, time_s: float):
        """Apply the profile on-device and return persistent Warp arrays.

        Noise has the same Gaussian distribution as the NumPy path; its
        seeded device sequence does not depend on NumPy's RNG implementation.
        """
        from .profile_device import DeviceThermalObservation
        if not hasattr(self, '_device_observation'):
            self._device_observation = DeviceThermalObservation(self, ideal_temperature_c.device)
        return self._device_observation.observe(ideal_temperature_c, liquid_surface_valid, time_s)

    def _metadata(self, clock: ExposureClock, *, reused: bool, same_time: bool) -> dict:
        return {
            "profile_schema": PROFILE_SCHEMA,
            "profile_sha256": self.profile.sha256,
            "sample_time_s": clock.sample_time,
            "frame_age_s": clock.query_time - clock.sample_time,
            "sample_reused": reused,
            "same_time_read_reused": same_time,
            "spatial_background": self.spatial_background and self.fill_non_liquid,
            "apply_episode_noise": self.apply_episode_noise,
            "measurement_noise_std_c": (
                self.profile.measurement_noise_std_c
                if self.apply_episode_noise else 0.0
            ),
            "fill_non_liquid": self.fill_non_liquid,
            "background_temperature_c": (
                self.background_temperature_c if self.fill_non_liquid else None
            ),
            "transport_latency_s": self.profile.transport_latency_s,
            "transport_latency_applied": False,
            "transport_latency_reason": (
                "recording transport is measured; deployment/exposure latency "
                "is unresolved and is not imposed on control"
            ),
            "actor_validity": (
                "finite hardware-shaped pixels; not liquid segmentation"
                if self.fill_non_liquid
                else "ideal liquid-surface visibility"
            ),
        }


__all__ = [
    "PROFILE_SCHEMA",
    "ThermalObservationModel",
    "ThermalSensorProfile",
]
