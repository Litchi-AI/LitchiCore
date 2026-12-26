"""Stable-point-state IMU adapter."""

from __future__ import annotations

from ..base import SensorSpec
from ._warp import IMUReading
from ._warp import PointIMUSensor as _WarpPointIMUSensor
from .base import IMUSensorBase


class PointIMUSensor(_WarpPointIMUSensor, IMUSensorBase):
    @property
    def spec(self) -> SensorSpec:
        return SensorSpec(
            sensor_type="imu",
            adapter="stable_point_state_history",
            input_fields=(
                "positions",
                "velocities or position history",
                "dt",
            ),
            output_fields=(
                "position",
                "linear_velocity",
                "linear_acceleration",
                "specific_force",
            ),
            differentiable=True,
        )


__all__ = ["IMUReading", "PointIMUSensor"]
