"""Shared Warp implementations for rigid-body and point IMU adapters."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np
import warp as wp


@wp.kernel
def _sample_rigid_body_imu_from_velocities(
    body_indices: wp.array(dtype=wp.int32),
    sensor_positions_body: wp.array(dtype=wp.vec3),
    sensor_orientations_body: wp.array(dtype=wp.quat),
    body_com: wp.array(dtype=wp.vec3),
    body_world: wp.array(dtype=wp.int32),
    gravity: wp.array(dtype=wp.vec3),
    body_q: wp.array(dtype=wp.transform),
    body_qd: wp.array(dtype=wp.spatial_vector),
    previous_body_q: wp.array(dtype=wp.transform),
    previous_body_qd: wp.array(dtype=wp.spatial_vector),
    inv_dt: float,
    out_position: wp.array(dtype=wp.vec3),
    out_orientation_xyzw: wp.array(dtype=wp.vec4),
    out_linear_velocity: wp.array(dtype=wp.vec3),
    out_angular_velocity: wp.array(dtype=wp.vec3),
    out_linear_acceleration: wp.array(dtype=wp.vec3),
    out_specific_force: wp.array(dtype=wp.vec3),
):
    sensor_id = wp.tid()
    body_id = body_indices[sensor_id]

    pose = body_q[body_id]
    body_rotation = wp.transform_get_rotation(pose)
    sensor_position_body = sensor_positions_body[sensor_id]
    sensor_rotation = body_rotation * sensor_orientations_body[sensor_id]

    # Newton stores body_q at the body-frame origin but the linear component
    # of body_qd at the center of mass.  Account for an eccentric IMU mount.
    mount_from_com_world = wp.quat_rotate(
        body_rotation, sensor_position_body - body_com[body_id]
    )
    velocity = wp.spatial_top(body_qd[body_id]) + wp.cross(
        wp.spatial_bottom(body_qd[body_id]), mount_from_com_world
    )

    previous_pose = previous_body_q[body_id]
    previous_body_rotation = wp.transform_get_rotation(previous_pose)
    previous_mount_from_com_world = wp.quat_rotate(
        previous_body_rotation, sensor_position_body - body_com[body_id]
    )
    previous_velocity = wp.spatial_top(previous_body_qd[body_id]) + wp.cross(
        wp.spatial_bottom(previous_body_qd[body_id]),
        previous_mount_from_com_world,
    )

    acceleration_world = (velocity - previous_velocity) * inv_dt
    angular_velocity_world = wp.spatial_bottom(body_qd[body_id])
    world_id = wp.max(body_world[body_id], 0)

    out_position[sensor_id] = wp.transform_point(pose, sensor_position_body)
    out_orientation_xyzw[sensor_id] = wp.vec4(
        sensor_rotation[0],
        sensor_rotation[1],
        sensor_rotation[2],
        sensor_rotation[3],
    )
    out_linear_velocity[sensor_id] = wp.quat_rotate_inv(sensor_rotation, velocity)
    out_angular_velocity[sensor_id] = wp.quat_rotate_inv(
        sensor_rotation, angular_velocity_world
    )

    # linear_acceleration is the gravity-compensated (kinematic) signal: it is
    # zero for a stationary supported body.  specific_force is the ideal raw
    # accelerometer signal and is non-zero in that case.
    out_linear_acceleration[sensor_id] = wp.quat_rotate_inv(
        sensor_rotation, acceleration_world
    )
    out_specific_force[sensor_id] = wp.quat_rotate_inv(
        sensor_rotation, acceleration_world - gravity[world_id]
    )


@dataclass(frozen=True)
class RigidBodyIMUReading:
    """Device-resident IMU observation for rigid mesh bodies.

    ``position`` is in world coordinates and ``orientation_xyzw`` uses
    ``xyzw`` order.  All velocity and acceleration vectors are expressed in
    the sensor's local frame.  ``accelerometer`` selects the gravity-
    compensated signal by default; ``specific_force`` always exposes the
    ideal uncompensated accelerometer signal.
    """

    position: wp.array
    orientation_xyzw: wp.array
    linear_velocity: wp.array
    angular_velocity: wp.array
    linear_acceleration: wp.array
    specific_force: wp.array
    gravity_compensated: bool = True

    @property
    def orientation(self) -> wp.array:
        """Compatibility alias for :attr:`orientation_xyzw`."""

        return self.orientation_xyzw

    @property
    def accelerometer(self) -> wp.array:
        """Configured accelerometer output, resident on the Warp device."""
        if self.gravity_compensated:
            return self.linear_acceleration
        return self.specific_force


class RigidBodyIMUSensor:
    """Attach IMUs to Newton rigid bodies using fixed local sensor frames.

    A rigid mesh is identified by its physics body index, not by a visual or
    collision vertex.  Each body index can have a body-local installation
    position and orientation.  The model supplies center-of-mass offsets,
    world membership, and gravity without any host-side state conversion.

    :meth:`update` reuses output buffers for efficient runtime sampling.
    :meth:`evaluate` creates independent output arrays and should be used
    inside differentiable multi-step :class:`warp.Tape` rollouts.
    """

    def __init__(
        self,
        model,
        body_indices: int | Sequence[int] | np.ndarray,
        *,
        sensor_positions: Sequence[float] | Sequence[Sequence[float]] = (
            0.0,
            0.0,
            0.0,
        ),
        sensor_orientations_xyzw: Sequence[float]
        | Sequence[Sequence[float]] = (0.0, 0.0, 0.0, 1.0),
        gravity_compensation: bool = True,
    ) -> None:
        indices = np.asarray(
            [body_indices] if np.isscalar(body_indices) else body_indices,
            dtype=np.int32,
        ).reshape(-1)
        if indices.size == 0:
            raise ValueError("RigidBodyIMUSensor requires at least one body index")
        if np.any(indices < 0):
            raise ValueError("RigidBodyIMUSensor body indices must be nonnegative")

        required_model_arrays = ("body_com", "body_world", "gravity")
        for name in required_model_arrays:
            if not isinstance(getattr(model, name, None), wp.array):
                raise TypeError(
                    f"RigidBodyIMUSensor model.{name} must be a Warp array"
                )
        body_count = int(model.body_com.shape[0])
        if int(indices.max()) >= body_count:
            raise IndexError(
                f"RigidBodyIMUSensor body index {int(indices.max())} is out of "
                f"bounds for a model with {body_count} bodies"
            )

        self.device = wp.get_device(model.device)
        for name in required_model_arrays:
            array = getattr(model, name)
            if array.device != self.device:
                raise ValueError(
                    f"RigidBodyIMUSensor model.{name} device {array.device} "
                    f"does not match model device {self.device}"
                )

        positions = self._broadcast_rows(
            sensor_positions, indices.size, 3, "sensor_positions"
        )
        orientations_xyzw = self._broadcast_rows(
            sensor_orientations_xyzw,
            indices.size,
            4,
            "sensor_orientations_xyzw",
        )
        orientation_norms = np.linalg.norm(orientations_xyzw, axis=1)
        if np.any(orientation_norms <= 1.0e-8):
            raise ValueError(
                "RigidBodyIMUSensor sensor orientations must be nonzero quaternions"
            )
        orientations_xyzw = orientations_xyzw / orientation_norms[:, None]

        self.body_indices_host = indices.copy()
        self.body_indices = wp.array(indices, dtype=wp.int32, device=self.device)
        self.sensor_positions = wp.array(
            positions, dtype=wp.vec3, device=self.device
        )
        self.sensor_orientations = wp.array(
            orientations_xyzw, dtype=wp.quat, device=self.device
        )
        self.body_com = model.body_com
        self.body_world = model.body_world
        self.gravity = model.gravity
        self.gravity_compensation = bool(gravity_compensation)
        self._reading = self._allocate_reading()

    @staticmethod
    def _broadcast_rows(
        values: Sequence[float] | Sequence[Sequence[float]],
        row_count: int,
        width: int,
        name: str,
    ) -> np.ndarray:
        array = np.asarray(values, dtype=np.float32)
        if array.shape == (width,):
            array = np.broadcast_to(array, (row_count, width)).copy()
        elif array.shape != (row_count, width):
            raise ValueError(
                f"RigidBodyIMUSensor {name} must have shape ({width},) or "
                f"({row_count}, {width}), got {array.shape}"
            )
        if not np.isfinite(array).all():
            raise ValueError(f"RigidBodyIMUSensor {name} must contain finite values")
        return array

    @property
    def sensor_count(self) -> int:
        return int(self.body_indices.shape[0])

    def _allocate_reading(self) -> RigidBodyIMUReading:
        def vec3_output():
            return wp.empty(
                self.sensor_count,
                dtype=wp.vec3,
                device=self.device,
                requires_grad=True,
            )

        return RigidBodyIMUReading(
            position=vec3_output(),
            orientation_xyzw=wp.empty(
                self.sensor_count,
                dtype=wp.vec4,
                device=self.device,
                requires_grad=True,
            ),
            linear_velocity=vec3_output(),
            angular_velocity=vec3_output(),
            linear_acceleration=vec3_output(),
            specific_force=vec3_output(),
            gravity_compensated=self.gravity_compensation,
        )

    def _validate_state(self, state, label: str) -> None:
        arrays_and_dtypes = (
            ("body_q", wp.transform),
            ("body_qd", wp.spatial_vector),
        )
        max_index = int(self.body_indices_host.max())
        for name, dtype in arrays_and_dtypes:
            array = getattr(state, name, None)
            if not isinstance(array, wp.array) or array.dtype != dtype:
                raise TypeError(
                    f"RigidBodyIMUSensor {label}.{name} must be a one-dimensional "
                    f"wp.array(dtype={dtype})"
                )
            if array.ndim != 1:
                raise ValueError(
                    f"RigidBodyIMUSensor {label}.{name} must be one-dimensional"
                )
            if array.device != self.device:
                raise ValueError(
                    f"RigidBodyIMUSensor {label}.{name} device {array.device} "
                    f"does not match {self.device}"
                )
            if array.shape[0] <= max_index:
                raise IndexError(
                    f"RigidBodyIMUSensor body index {max_index} is out of bounds "
                    f"for {label}.{name} of length {array.shape[0]}"
                )

    @staticmethod
    def _inverse_dt(dt: float) -> float:
        value = float(dt)
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError("RigidBodyIMUSensor dt must be positive and finite")
        return 1.0 / value

    def _launch(
        self,
        state,
        previous_state,
        dt: float,
        reading: RigidBodyIMUReading,
    ) -> RigidBodyIMUReading:
        self._validate_state(state, "state")
        self._validate_state(previous_state, "previous_state")
        wp.launch(
            _sample_rigid_body_imu_from_velocities,
            dim=self.sensor_count,
            inputs=[
                self.body_indices,
                self.sensor_positions,
                self.sensor_orientations,
                self.body_com,
                self.body_world,
                self.gravity,
                state.body_q,
                state.body_qd,
                previous_state.body_q,
                previous_state.body_qd,
                self._inverse_dt(dt),
            ],
            outputs=[
                reading.position,
                reading.orientation_xyzw,
                reading.linear_velocity,
                reading.angular_velocity,
                reading.linear_acceleration,
                reading.specific_force,
            ],
            device=self.device,
        )
        return reading

    def update(self, state, previous_state, dt: float) -> RigidBodyIMUReading:
        """Sample current and previous Newton states into reusable buffers."""
        return self._launch(state, previous_state, dt, self._reading)

    def evaluate(self, state, previous_state, dt: float) -> RigidBodyIMUReading:
        """Sample into fresh arrays suitable for a differentiable rollout."""
        return self._launch(state, previous_state, dt, self._allocate_reading())

    def reading(self) -> RigidBodyIMUReading:
        """Return the internal device-resident runtime reading."""
        return self._reading


@wp.kernel
def _sample_point_imu_from_velocities(
    point_indices: wp.array(dtype=wp.int32),
    positions: wp.array(dtype=wp.vec3),
    velocities: wp.array(dtype=wp.vec3),
    previous_velocities: wp.array(dtype=wp.vec3),
    inv_dt: float,
    gravity: wp.vec3,
    out_position: wp.array(dtype=wp.vec3),
    out_velocity: wp.array(dtype=wp.vec3),
    out_acceleration: wp.array(dtype=wp.vec3),
    out_specific_force: wp.array(dtype=wp.vec3),
):
    sensor_id = wp.tid()
    point_id = point_indices[sensor_id]
    position = positions[point_id]
    velocity = velocities[point_id]
    acceleration = (velocity - previous_velocities[point_id]) * inv_dt

    out_position[sensor_id] = position
    out_velocity[sensor_id] = velocity
    out_acceleration[sensor_id] = acceleration
    # An ideal accelerometer measures proper acceleration rather than gravity.
    out_specific_force[sensor_id] = acceleration - gravity


@wp.kernel
def _sample_point_imu_from_positions(
    point_indices: wp.array(dtype=wp.int32),
    positions: wp.array(dtype=wp.vec3),
    previous_positions: wp.array(dtype=wp.vec3),
    previous_previous_positions: wp.array(dtype=wp.vec3),
    inv_dt: float,
    gravity: wp.vec3,
    out_position: wp.array(dtype=wp.vec3),
    out_velocity: wp.array(dtype=wp.vec3),
    out_acceleration: wp.array(dtype=wp.vec3),
    out_specific_force: wp.array(dtype=wp.vec3),
):
    sensor_id = wp.tid()
    point_id = point_indices[sensor_id]
    position = positions[point_id]
    previous = previous_positions[point_id]
    previous_previous = previous_previous_positions[point_id]
    velocity = (position - previous) * inv_dt
    acceleration = (position - 2.0 * previous + previous_previous) * (
        inv_dt * inv_dt
    )

    out_position[sensor_id] = position
    out_velocity[sensor_id] = velocity
    out_acceleration[sensor_id] = acceleration
    out_specific_force[sensor_id] = acceleration - gravity


@dataclass(frozen=True)
class IMUReading:
    """Device-resident point kinematics in the world frame.

    A single particle or vertex has no orientation, so angular velocity is not
    part of this point-IMU contract.  ``specific_force`` is the ideal
    accelerometer value ``linear_acceleration - gravity``.
    """

    position: wp.array
    linear_velocity: wp.array
    linear_acceleration: wp.array
    specific_force: wp.array


class PointIMUSensor:
    """Attach differentiable IMU samples to particle or mesh-vertex indices.

    The input arrays may be Newton particle state, a deformable mesh's vertex
    arrays, or any other ``wp.array(dtype=wp.vec3)`` with stable point indices.

    :meth:`update` reuses output buffers and is intended for ordinary runtime
    sampling. :meth:`evaluate` allocates a fresh reading and is safe to call
    repeatedly in one :class:`warp.Tape` rollout.
    """

    def __init__(
        self,
        point_indices: int | Sequence[int] | np.ndarray,
        *,
        device: str | wp.context.Device | None = None,
        gravity: Sequence[float] = (0.0, 0.0, -9.81),
    ) -> None:
        indices = np.asarray(
            [point_indices] if np.isscalar(point_indices) else point_indices,
            dtype=np.int32,
        ).reshape(-1)
        if indices.size == 0:
            raise ValueError("PointIMUSensor requires at least one point index")
        if np.any(indices < 0):
            raise ValueError("PointIMUSensor point indices must be nonnegative")

        gravity_array = np.asarray(gravity, dtype=np.float32).reshape(-1)
        if gravity_array.shape != (3,) or not np.isfinite(gravity_array).all():
            raise ValueError("PointIMUSensor gravity must contain three finite values")

        self.device = wp.get_device(device)
        self.point_indices_host = indices.copy()
        self.point_indices = wp.array(
            indices, dtype=wp.int32, device=self.device
        )
        self.gravity = wp.vec3(
            float(gravity_array[0]),
            float(gravity_array[1]),
            float(gravity_array[2]),
        )
        self._reading = self._allocate_reading()

    @property
    def sensor_count(self) -> int:
        return int(self.point_indices.shape[0])

    def _allocate_reading(self) -> IMUReading:
        def output():
            return wp.empty(
                self.sensor_count,
                dtype=wp.vec3,
                device=self.device,
                requires_grad=True,
            )

        return IMUReading(
            position=output(),
            linear_velocity=output(),
            linear_acceleration=output(),
            specific_force=output(),
        )

    def _validate_point_arrays(self, *arrays: wp.array) -> None:
        max_index = int(self.point_indices_host.max())
        for array in arrays:
            if not isinstance(array, wp.array) or array.dtype != wp.vec3:
                raise TypeError("PointIMUSensor inputs must be wp.array(dtype=wp.vec3)")
            if array.ndim != 1:
                raise ValueError("PointIMUSensor inputs must be one-dimensional")
            if array.device != self.device:
                raise ValueError(
                    f"PointIMUSensor input device {array.device} does not match {self.device}"
                )
            if array.shape[0] <= max_index:
                raise IndexError(
                    f"PointIMUSensor point index {max_index} is out of bounds for "
                    f"an input of length {array.shape[0]}"
                )

    @staticmethod
    def _inverse_dt(dt: float) -> float:
        value = float(dt)
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError("PointIMUSensor dt must be positive and finite")
        return 1.0 / value

    def _launch_from_velocities(
        self,
        positions: wp.array,
        velocities: wp.array,
        previous_velocities: wp.array,
        dt: float,
        reading: IMUReading,
    ) -> IMUReading:
        self._validate_point_arrays(positions, velocities, previous_velocities)
        wp.launch(
            _sample_point_imu_from_velocities,
            dim=self.sensor_count,
            inputs=[
                self.point_indices,
                positions,
                velocities,
                previous_velocities,
                self._inverse_dt(dt),
                self.gravity,
            ],
            outputs=[
                reading.position,
                reading.linear_velocity,
                reading.linear_acceleration,
                reading.specific_force,
            ],
            device=self.device,
        )
        return reading

    def update(
        self,
        positions: wp.array,
        velocities: wp.array,
        previous_velocities: wp.array,
        dt: float,
    ) -> IMUReading:
        """Sample using supplied point velocities and reuse internal outputs."""
        return self._launch_from_velocities(
            positions, velocities, previous_velocities, dt, self._reading
        )

    def evaluate(
        self,
        positions: wp.array,
        velocities: wp.array,
        previous_velocities: wp.array,
        dt: float,
    ) -> IMUReading:
        """Sample into fresh arrays for a differentiable multi-step rollout."""
        return self._launch_from_velocities(
            positions,
            velocities,
            previous_velocities,
            dt,
            self._allocate_reading(),
        )

    def _launch_from_positions(
        self,
        positions: wp.array,
        previous_positions: wp.array,
        previous_previous_positions: wp.array,
        dt: float,
        reading: IMUReading,
    ) -> IMUReading:
        self._validate_point_arrays(
            positions, previous_positions, previous_previous_positions
        )
        wp.launch(
            _sample_point_imu_from_positions,
            dim=self.sensor_count,
            inputs=[
                self.point_indices,
                positions,
                previous_positions,
                previous_previous_positions,
                self._inverse_dt(dt),
                self.gravity,
            ],
            outputs=[
                reading.position,
                reading.linear_velocity,
                reading.linear_acceleration,
                reading.specific_force,
            ],
            device=self.device,
        )
        return reading

    def update_from_positions(
        self,
        positions: wp.array,
        previous_positions: wp.array,
        previous_previous_positions: wp.array,
        dt: float,
    ) -> IMUReading:
        """Estimate velocity and acceleration from three position samples."""
        return self._launch_from_positions(
            positions,
            previous_positions,
            previous_previous_positions,
            dt,
            self._reading,
        )

    def evaluate_from_positions(
        self,
        positions: wp.array,
        previous_positions: wp.array,
        previous_previous_positions: wp.array,
        dt: float,
    ) -> IMUReading:
        """Position-only sampling into fresh differentiable output arrays."""
        return self._launch_from_positions(
            positions,
            previous_positions,
            previous_previous_positions,
            dt,
            self._allocate_reading(),
        )

    def reading(self) -> IMUReading:
        """Return the internal device-resident runtime reading."""
        return self._reading
