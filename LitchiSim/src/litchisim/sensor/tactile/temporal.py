"""Temporal response models for dense tactile pressure fields.

The Warp path is used by System ID and keeps gradients connected to both the
instantaneous contact signal and per-sensor latency/rise/fall parameters.  The
Torch filter implements the same delayed first-order response for stateful RL
sampling, where autograd through the environment is neither required nor
claimed.
"""

from __future__ import annotations

from collections.abc import Sequence
import math
from typing import Any

import numpy as np
import warp as wp


@wp.kernel
def _fractional_delay_frame(
    current: wp.array(dtype=wp.float32),
    previous: wp.array(dtype=wp.float32),
    dt: float,
    taxel_count: int,
    latency_s: wp.array(dtype=wp.float32),
    delayed: wp.array(dtype=wp.float32),
):
    element_id = wp.tid()
    sensor_id = element_id // taxel_count
    fraction = wp.min(1.0, wp.max(0.0, latency_s[sensor_id] / dt))
    delayed[element_id] = (
        (1.0 - fraction) * current[element_id]
        + fraction * previous[element_id]
    )


@wp.kernel
def _first_order_tactile_response_frame(
    delayed: wp.array(dtype=wp.float32),
    previous: wp.array(dtype=wp.float32),
    dt: float,
    taxel_count: int,
    rise_time_constant_s: wp.array(dtype=wp.float32),
    fall_time_constant_s: wp.array(dtype=wp.float32),
    filtered: wp.array(dtype=wp.float32),
):
    element_id = wp.tid()
    sensor_id = element_id // taxel_count
    delayed_signal = delayed[element_id]
    previous_signal = previous[element_id]
    time_constant = fall_time_constant_s[sensor_id]
    if delayed_signal >= previous_signal:
        time_constant = rise_time_constant_s[sensor_id]
    alpha = 1.0 - wp.exp(-dt / time_constant)
    filtered[element_id] = (
        previous_signal + alpha * (delayed_signal - previous_signal)
    )


def apply_differentiable_tactile_temporal_response(
    contact_signals: Sequence[wp.array],
    timestamps_s: Sequence[float] | np.ndarray,
    *,
    sensor_count: int,
    taxel_count: int,
    latency_s: wp.array,
    rise_time_constant_s: wp.array,
    fall_time_constant_s: wp.array,
) -> tuple[wp.array, ...]:
    """Return differentiably delayed/filtered views of aligned signal frames."""

    signals = tuple(contact_signals)
    if not signals:
        raise ValueError("temporal tactile response requires at least one frame")
    if sensor_count <= 0 or taxel_count <= 0:
        raise ValueError("temporal tactile dimensions must be positive")
    element_count = sensor_count * taxel_count
    device = signals[0].device
    for signal in signals:
        if (
            signal.dtype != wp.float32
            or signal.ndim != 1
            or signal.shape[0] != element_count
            or str(signal.device) != str(device)
        ):
            raise ValueError(
                "temporal tactile signal frames must be aligned one-dimensional "
                "float32 Warp arrays"
            )
    for name, parameter in (
        ("latency_s", latency_s),
        ("rise_time_constant_s", rise_time_constant_s),
        ("fall_time_constant_s", fall_time_constant_s),
    ):
        if (
            parameter.dtype != wp.float32
            or parameter.ndim != 1
            or parameter.shape[0] != sensor_count
            or str(parameter.device) != str(device)
        ):
            raise ValueError(f"{name} must contain one float32 value per sensor")

    timestamps = np.asarray(timestamps_s, dtype=np.float32)
    if timestamps.shape != (len(signals),) or not np.isfinite(timestamps).all():
        raise ValueError("temporal tactile timestamps must align with signal frames")
    if len(timestamps) > 1:
        gaps = np.diff(timestamps)
        if np.any(gaps <= 0.0):
            raise ValueError("temporal tactile timestamps must be strictly increasing")
        interpolation_width = float(np.median(gaps))
    else:
        raise ValueError("temporal tactile response requires at least two frames")
    if not math.isfinite(interpolation_width) or interpolation_width <= 0.0:
        raise ValueError("temporal tactile interpolation width must be positive")

    latency_values = np.asarray(latency_s.numpy(), dtype=np.float32)
    if (
        not np.isfinite(latency_values).all()
        or np.any(latency_values < 0.0)
        or np.any(latency_values > float(np.min(gaps)) + 1.0e-7)
    ):
        raise ValueError(
            "differentiable tactile latency must lie within one sample period; "
            "align integer-sample delay before optimization"
        )

    previous_instantaneous = wp.zeros(
        element_count,
        dtype=wp.float32,
        device=device,
        requires_grad=True,
    )
    previous_filtered = wp.zeros(
        element_count,
        dtype=wp.float32,
        device=device,
        requires_grad=True,
    )
    frames: list[wp.array] = []
    for frame_index, instantaneous in enumerate(signals):
        dt = interpolation_width
        if frame_index > 0:
            dt = float(timestamps[frame_index] - timestamps[frame_index - 1])
        delayed = wp.zeros(
            element_count,
            dtype=wp.float32,
            device=device,
            requires_grad=True,
        )
        wp.launch(
            _fractional_delay_frame,
            dim=element_count,
            inputs=[
                instantaneous,
                previous_instantaneous,
                dt,
                taxel_count,
                latency_s,
            ],
            outputs=[delayed],
            device=device,
        )
        current = wp.zeros(
            element_count,
            dtype=wp.float32,
            device=device,
            requires_grad=True,
        )
        wp.launch(
            _first_order_tactile_response_frame,
            dim=element_count,
            inputs=[
                delayed,
                previous_filtered,
                dt,
                taxel_count,
                rise_time_constant_s,
                fall_time_constant_s,
            ],
            outputs=[current],
            device=device,
        )
        frames.append(current)
        previous_instantaneous = instantaneous
        previous_filtered = current
    return tuple(frames)


class TactileTemporalFilter:
    """Stateful Torch implementation used by sampled RL observations.

    Inputs and outputs have shape ``[batch, sensor, height, width]``.  Pure
    latency uses fractional sample interpolation; the following state update
    uses per-sensor rise and release constants.  Resetting selected batch rows
    clears both delayed history and the response state.
    """

    def __init__(
        self,
        *,
        batch_size: int,
        height: int,
        width: int,
        sample_period_s: float,
        latency_s: Sequence[float],
        rise_time_constant_s: Sequence[float],
        fall_time_constant_s: Sequence[float],
        device: Any,
    ) -> None:
        import torch

        if batch_size <= 0 or height <= 0 or width <= 0:
            raise ValueError("tactile temporal filter dimensions must be positive")
        if not math.isfinite(sample_period_s) or sample_period_s <= 0.0:
            raise ValueError("tactile temporal sample period must be positive")
        latency = np.asarray(latency_s, dtype=np.float64)
        rise = np.asarray(rise_time_constant_s, dtype=np.float64)
        fall = np.asarray(fall_time_constant_s, dtype=np.float64)
        if not latency.ndim == rise.ndim == fall.ndim == 1:
            raise ValueError("tactile temporal parameters must be vectors")
        if not latency.shape == rise.shape == fall.shape or latency.size == 0:
            raise ValueError("tactile temporal parameter vectors must align")
        if (
            not np.isfinite(latency).all()
            or not np.isfinite(rise).all()
            or not np.isfinite(fall).all()
            or np.any(latency < 0.0)
            or np.any(rise < 0.0)
            or np.any(fall < 0.0)
        ):
            raise ValueError("tactile temporal parameters must be finite and nonnegative")

        self.batch_size = int(batch_size)
        self.sensor_count = int(latency.size)
        self.height = int(height)
        self.width = int(width)
        self.sample_period_s = float(sample_period_s)
        self._latency = latency
        self._rise = torch.as_tensor(rise, dtype=torch.float32, device=device)
        self._fall = torch.as_tensor(fall, dtype=torch.float32, device=device)
        history_length = int(math.ceil(float(np.max(latency)) / sample_period_s)) + 2
        self._history = torch.zeros(
            (history_length, batch_size, self.sensor_count, height, width),
            dtype=torch.float32,
            device=device,
        )
        self._state = torch.zeros(
            (batch_size, self.sensor_count, height, width),
            dtype=torch.float32,
            device=device,
        )
        self._write_index = -1

    def update(self, instantaneous: Any):
        import torch

        expected = (
            self.batch_size,
            self.sensor_count,
            self.height,
            self.width,
        )
        if tuple(instantaneous.shape) != expected:
            raise ValueError(
                f"tactile temporal input must have shape {expected}, got "
                f"{tuple(instantaneous.shape)}"
            )
        if instantaneous.dtype != torch.float32:
            raise ValueError("tactile temporal input must use torch.float32")
        with torch.no_grad():
            self._write_index = (self._write_index + 1) % self._history.shape[0]
            self._history[self._write_index].copy_(instantaneous)
            delayed = torch.empty_like(instantaneous)
            for sensor_id, latency in enumerate(self._latency.tolist()):
                lag = latency / self.sample_period_s
                recent_steps = int(math.floor(lag))
                fraction = float(lag - recent_steps)
                recent_index = (
                    self._write_index - recent_steps
                ) % self._history.shape[0]
                older_index = (recent_index - 1) % self._history.shape[0]
                delayed[:, sensor_id].copy_(
                    (1.0 - fraction) * self._history[recent_index, :, sensor_id]
                    + fraction * self._history[older_index, :, sensor_id]
                )

            rise = self._rise[None, :, None, None]
            fall = self._fall[None, :, None, None]
            time_constant = torch.where(delayed >= self._state, rise, fall)
            alpha = torch.where(
                time_constant > 0.0,
                -torch.expm1(
                    -self.sample_period_s
                    / torch.clamp(time_constant, min=1.0e-12)
                ),
                torch.ones_like(time_constant),
            )
            self._state.add_(alpha * (delayed - self._state))
            return self._state

    def reset(self, batch_indices: Any | None = None) -> None:
        import torch

        with torch.no_grad():
            if batch_indices is None:
                self._history.zero_()
                self._state.zero_()
                self._write_index = -1
                return
            indices = torch.as_tensor(
                batch_indices,
                dtype=torch.long,
                device=self._state.device,
            )
            self._history[:, indices] = 0.0
            self._state[indices] = 0.0


__all__ = [
    "TactileTemporalFilter",
    "apply_differentiable_tactile_temporal_response",
]
