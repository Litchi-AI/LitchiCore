"""Rigid-body-state IMU adapter."""

from __future__ import annotations

from ..base import SensorSpec
from ._warp import RigidBodyIMUReading
from ._warp import RigidBodyIMUSensor as _WarpRigidBodyIMUSensor
from .base import IMUSensorBase


class RigidBodyIMUSensor(_WarpRigidBodyIMUSensor, IMUSensorBase):
    @property
    def spec(self) -> SensorSpec:
        return SensorSpec(
            sensor_type="imu",
            adapter="rigid_body_state_history",
            input_fields=(
                "model.body_com/body_world/gravity",
                "state.body_q/body_qd",
                "previous_state.body_q/body_qd",
                "dt",
            ),
            output_fields=(
                "position",
                "orientation_xyzw",
                "linear_velocity",
                "angular_velocity",
                "linear_acceleration",
                "specific_force",
            ),
            differentiable=True,
        )


__all__ = ["RigidBodyIMUReading", "RigidBodyIMUSensor"]
