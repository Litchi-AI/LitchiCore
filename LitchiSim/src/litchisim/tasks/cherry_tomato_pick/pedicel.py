"""Pedicel response shared by the harvest demo and the offline MuJoCo reference."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class AttachmentParams:
    anchor: np.ndarray
    local_point: np.ndarray
    break_direction_world: np.ndarray
    axial_stiffness: float
    lateral_stiffness: float
    axial_damping: float
    lateral_damping: float
    bending_stiffness: float
    torsional_stiffness: float
    bending_damping: float
    torsional_damping: float
    break_force_N: float
    break_torque_Nm: float
    rest_quaternion_xyzw: np.ndarray | None = None


@dataclass
class _AttachmentFailureState:
    """Filtered, persistent overload state for one breakable pedicel."""

    dt: float
    ema_time_constant_s: float
    minimum_overload_s: float
    filtered_load: float = 0.0
    overload_duration_s: float = 0.0

    def __post_init__(self) -> None:
        if not np.isfinite(self.dt) or self.dt <= 0.0:
            raise ValueError("attachment failure dt must be positive")
        if not np.isfinite(self.ema_time_constant_s) or self.ema_time_constant_s <= 0.0:
            raise ValueError("attachment EMA time constant must be positive")
        if not np.isfinite(self.minimum_overload_s) or self.minimum_overload_s <= 0.0:
            raise ValueError("attachment overload duration must be positive")

    def update(self, raw_load: float, *, armed: bool) -> bool:
        alpha = 1.0 - np.exp(-self.dt / self.ema_time_constant_s)
        self.filtered_load += float(alpha) * (
            max(0.0, float(raw_load)) - self.filtered_load
        )
        if armed and self.filtered_load >= 1.0:
            self.overload_duration_s += self.dt
        else:
            self.overload_duration_s = 0.0
        return self.overload_duration_s + 1.0e-12 >= self.minimum_overload_s


def _quat_rotate_xyzw(quaternion: np.ndarray, vector: np.ndarray) -> np.ndarray:
    xyz = np.asarray(quaternion[:3], dtype=np.float64)
    w = float(quaternion[3])
    value = np.asarray(vector, dtype=np.float64)
    cross = 2.0 * np.cross(xyz, value)
    return value + w * cross + np.cross(xyz, cross)


def spring_response(
    params: AttachmentParams,
    *,
    position: np.ndarray,
    quaternion_xyzw: np.ndarray,
    linear_velocity: np.ndarray,
    angular_velocity: np.ndarray,
    anchor_velocity: np.ndarray | None = None,
    parent_angular_velocity: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Return force, moment arm torque, angular spring torque and tensile load."""
    offset = _quat_rotate_xyzw(quaternion_xyzw, params.local_point)
    point = np.asarray(position, dtype=np.float64) + offset
    point_velocity = np.asarray(linear_velocity, dtype=np.float64) + np.cross(
        np.asarray(angular_velocity, dtype=np.float64), offset
    )
    if anchor_velocity is not None:
        point_velocity -= anchor_velocity
    if parent_angular_velocity is not None:
        angular_velocity = np.asarray(angular_velocity) - parent_angular_velocity
    break_direction = np.asarray(params.break_direction_world, dtype=np.float64)
    break_direction_norm = float(np.linalg.norm(break_direction))
    if (
        break_direction.shape != (3,)
        or not np.isfinite(break_direction_norm)
        or break_direction_norm <= 0.0
    ):
        raise ValueError("break_direction_world must be a nonzero XYZ vector")
    break_direction = break_direction / break_direction_norm
    if not params.break_force_N > 0:
        raise ValueError("break_force_N must be positive")

    translation_error = params.anchor - point
    axial_error = float(np.dot(translation_error, break_direction))
    lateral_error = translation_error - axial_error * break_direction
    axial_velocity = float(np.dot(point_velocity, break_direction))
    lateral_velocity = point_velocity - axial_velocity * break_direction
    force = (
        params.axial_stiffness * axial_error * break_direction
        + params.lateral_stiffness * lateral_error
        - params.axial_damping * axial_velocity * break_direction
        - params.lateral_damping * lateral_velocity
    )
    rest_quaternion = (
        np.asarray((0.0, 0.0, 0.0, 1.0), dtype=np.float64)
        if params.rest_quaternion_xyzw is None
        else np.asarray(params.rest_quaternion_xyzw, dtype=np.float64)
    )
    rotation_error = (
        Rotation.from_quat(quaternion_xyzw) * Rotation.from_quat(rest_quaternion).inv()
    ).as_rotvec()
    angular_velocity = np.asarray(angular_velocity, dtype=np.float64)
    twist_error = float(np.dot(rotation_error, break_direction))
    bending_error = rotation_error - twist_error * break_direction
    twist_velocity = float(np.dot(angular_velocity, break_direction))
    bending_velocity = angular_velocity - twist_velocity * break_direction
    angular_torque = (
        -params.bending_stiffness * bending_error
        - params.torsional_stiffness * twist_error * break_direction
        - params.bending_damping * bending_velocity
        - params.torsional_damping * twist_velocity * break_direction
    )
    tension = max(0.0, -float(np.dot(force, break_direction)))
    return (
        force,
        np.cross(offset, force),
        angular_torque,
        float(tension / params.break_force_N),
    )
