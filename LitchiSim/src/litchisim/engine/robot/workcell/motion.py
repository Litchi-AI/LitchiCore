"""Source-compatible target generation and minimum-jerk task scheduling."""

from __future__ import annotations

import math

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


REFERENCE_LEMON_POSITION = np.asarray((0.390, 0.200, 0.0421), dtype=np.float64)
GRASP_QUATERNION_XYZW = np.asarray(
    (0.06604787, 0.85608789, -0.10019883, 0.50270409), dtype=np.float64
)
SOURCE_POSES = {
    "staging": np.asarray((0.400, 0.360, 0.320, *GRASP_QUATERNION_XYZW)),
    "pregrasp": np.asarray((0.370, 0.240, 0.280, *GRASP_QUATERNION_XYZW)),
    "clearance": np.asarray((0.370, 0.240, 0.210, *GRASP_QUATERNION_XYZW)),
    "closure": np.asarray((0.370, 0.240, 0.180, *GRASP_QUATERNION_XYZW)),
    "grasp": np.asarray((0.370, 0.240, 0.170, *GRASP_QUATERNION_XYZW)),
    "lift": np.asarray((0.370, 0.240, 0.290, *GRASP_QUATERNION_XYZW)),
}


def _xyzw_to_rotation(quaternion: np.ndarray) -> Rotation:
    return Rotation.from_quat(np.asarray(quaternion))


def _rotation_to_xyzw(rotation: Rotation) -> np.ndarray:
    return rotation.as_quat()


def minimum_jerk(amount: float) -> float:
    """Fifth-order minimum-jerk curve used by the Isaac implementation."""

    value = float(np.clip(amount, 0.0, 1.0))
    return value**3 * (10.0 + value * (-15.0 + 6.0 * value))


def minimum_jerk_duration(
    start_pose: np.ndarray,
    target_pose: np.ndarray,
    peak_linear_speed: float,
    *,
    peak_angular_speed: float = 0.50,
) -> float:
    """Size a segment from the original curve's 1.875 peak derivative."""

    if peak_linear_speed <= 0.0 or peak_angular_speed <= 0.0:
        raise ValueError("minimum-jerk speed limits must be positive")
    start = np.asarray(start_pose, dtype=np.float64)
    target = np.asarray(target_pose, dtype=np.float64)
    distance = float(np.linalg.norm(target[:3] - start[:3]))
    angle = float(
        (_xyzw_to_rotation(target[3:]) * _xyzw_to_rotation(start[3:]).inv())
        .magnitude()
    )
    return max(
        0.25,
        1.875 * distance / peak_linear_speed,
        1.875 * angle / peak_angular_speed,
    )


def interpolate_pose(
    start_pose: np.ndarray, target_pose: np.ndarray, amount: float
) -> np.ndarray:
    """Interpolate XYZ and XYZW orientation by a minimum-jerk amount."""

    start = np.asarray(start_pose, dtype=np.float64)
    target = np.asarray(target_pose, dtype=np.float64)
    smooth = minimum_jerk(amount)
    result = np.empty(7, dtype=np.float64)
    result[:3] = start[:3] + smooth * (target[:3] - start[:3])
    rotations = Rotation.from_quat(
        np.stack((start[3:], target[3:]))
    )
    result[3:] = _rotation_to_xyzw(Slerp((0.0, 1.0), rotations)(smooth))
    return result


def validate_lemon_position(
    lemon_position: np.ndarray,
    *,
    board_center: tuple[float, float, float],
    board_size: tuple[float, float, float],
    lemon_radius: float,
    lemon_height: float,
    tolerance: float = 1.0e-5,
) -> None:
    """Apply the source demo's board containment and surface checks."""

    position = np.asarray(lemon_position, dtype=np.float64)
    if position.shape != (3,) or not np.isfinite(position).all():
        raise ValueError(f"lemon position must be a finite XYZ vector: {position}")
    center = np.asarray(board_center, dtype=np.float64)
    size = np.asarray(board_size, dtype=np.float64)
    low = center[:2] - 0.5 * size[:2] + lemon_radius
    high = center[:2] + 0.5 * size[:2] - lemon_radius
    if np.any(position[:2] < low - tolerance) or np.any(
        position[:2] > high + tolerance
    ):
        raise ValueError(
            "lemon slice must be fully inside the cutting board: "
            f"position={position[:2].tolist()}, low={low.tolist()}, "
            f"high={high.tolist()}"
        )
    board_top = center[2] + 0.5 * size[2]
    surface_gap = position[2] - 0.5 * lemon_height - board_top
    if not -0.001 <= surface_gap <= 0.003:
        raise ValueError(
            "lemon slice is not resting at the configured board height: "
            f"gap={surface_gap:.6f} m"
        )


def generate_target_poses(
    lemon_position: np.ndarray,
    arm_base_position: np.ndarray,
    *,
    global_translation_threshold: float = 0.11,
) -> tuple[dict[str, np.ndarray], float]:
    """Transform the calibrated plan to the measured lemon XY position.

    This is the same target-relative translation and world-Z bearing rotation
    used by ``RosLemonSlicePickTask.configure_poses_for_lemon``.  For distant
    targets, the source's global-IK staging concept is represented by a safe
    target-aligned pose above the generated pregrasp.
    """

    lemon = np.asarray(lemon_position, dtype=np.float64)
    base = np.asarray(arm_base_position, dtype=np.float64)
    reference_bearing = math.atan2(
        REFERENCE_LEMON_POSITION[1] - base[1],
        REFERENCE_LEMON_POSITION[0] - base[0],
    )
    target_bearing = math.atan2(lemon[1] - base[1], lemon[0] - base[0])
    bearing = math.atan2(
        math.sin(target_bearing - reference_bearing),
        math.cos(target_bearing - reference_bearing),
    )
    rotation_z = Rotation.from_rotvec((0.0, 0.0, bearing))

    generated: dict[str, np.ndarray] = {}
    for name in ("pregrasp", "clearance", "closure", "grasp", "lift"):
        source = SOURCE_POSES[name]
        offset = np.r_[source[:2] - REFERENCE_LEMON_POSITION[:2], 0.0]
        pose = source.copy()
        pose[:2] = lemon[:2] + rotation_z.apply(offset)[:2]
        pose[3:] = _rotation_to_xyzw(
            rotation_z * _xyzw_to_rotation(source[3:])
        )
        generated[name] = pose

    shift = float(
        np.linalg.norm(generated["pregrasp"][:2] - SOURCE_POSES["pregrasp"][:2])
    )
    if shift < global_translation_threshold:
        staging = SOURCE_POSES["staging"].copy()
    else:
        staging = generated["pregrasp"].copy()
        staging[2] = max(SOURCE_POSES["staging"][2], staging[2] + 0.06)
    generated["staging"] = staging
    return generated, bearing


def segment_amount(time_s: float, start: float, end: float) -> float:
    if end <= start:
        return 1.0
    return minimum_jerk((time_s - start) / (end - start))
