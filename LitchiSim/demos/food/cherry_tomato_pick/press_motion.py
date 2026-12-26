"""Cartesian waypoints shared by the GPU controller and host reference."""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from .robot import interpolate_pose
from .wuji2 import DualWuji2PickRobot

PHASES = (
    "approach",
    "press",
    "reach",
    "close",
    "settle",
    "pull_twist",
    "carry",
    "complete",
)


def _smoothstep(value: float) -> float:
    amount = float(np.clip(value, 0.0, 1.0))
    return amount * amount * (3.0 - 2.0 * amount)


def _harvest_pose(
    robot: DualWuji2PickRobot,
    displacement: np.ndarray,
    yaw: float,
) -> np.ndarray:
    """Move/twist about the loaded finger centre rather than the wrist TCP."""

    base = robot.left_grasp_tcp
    delta_rotation = Rotation.from_rotvec((0.0, 0.0, float(yaw)))
    result = base.copy()
    result[3:] = (delta_rotation * Rotation.from_quat(base[3:])).as_quat()
    center_offset = robot.left_grasp_center - base[:3]
    desired_center = robot.left_grasp_center + np.asarray(
        displacement, dtype=np.float64
    )
    result[:3] = desired_center - delta_rotation.apply(center_offset)
    return result


def _scripted_state(
    time_s: float,
    cfg: dict,
    robot: DualWuji2PickRobot,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """Return left/right TCP poses, hand closures, and the named phase."""

    script = cfg["script"]
    approach_end = float(script["approach_end_s"])
    press_end = float(script["press_end_s"])
    reach_end = float(script["reach_end_s"])
    close_end = float(script["close_end_s"])
    settle_end = float(script["settle_end_s"])
    pull_end = float(script["pull_end_s"])
    carry_end = float(script["carry_end_s"])

    left_grasp = robot.left_grasp_tcp
    right_grasp = robot.right_grasp_tcp
    if time_s < approach_end:
        amount = time_s / approach_end
        return (
            interpolate_pose(robot.default_left_tcp, robot.left_pregrasp_tcp, amount),
            interpolate_pose(robot.default_right_tcp, robot.right_pregrasp_tcp, amount),
            np.zeros(2, dtype=np.float32),
            "approach",
        )
    if time_s < press_end:
        amount = (time_s - approach_end) / (press_end - approach_end)
        return (
            robot.left_pregrasp_tcp.copy(),
            interpolate_pose(robot.right_pregrasp_tcp, right_grasp, amount),
            np.asarray((0.0, _smoothstep(amount)), dtype=np.float32),
            "press",
        )
    if time_s < reach_end:
        amount = (time_s - press_end) / (reach_end - press_end)
        return (
            interpolate_pose(robot.left_pregrasp_tcp, left_grasp, amount),
            right_grasp.copy(),
            np.asarray((0.0, 1.0), dtype=np.float32),
            "reach",
        )
    if time_s < close_end:
        amount = _smoothstep((time_s - reach_end) / (close_end - reach_end))
        return (
            left_grasp.copy(),
            right_grasp.copy(),
            np.asarray((amount, 1.0), dtype=np.float32),
            "close",
        )
    if time_s < settle_end:
        return left_grasp.copy(), right_grasp.copy(), np.ones(2), "settle"

    pull_offset = np.asarray(script["pull_offset_m"], dtype=np.float64)
    pulled = _harvest_pose(robot, pull_offset, float(script["twist_rad"]))
    if time_s < pull_end:
        amount = (time_s - settle_end) / (pull_end - settle_end)
        return (
            interpolate_pose(left_grasp, pulled, amount),
            right_grasp.copy(),
            np.ones(2),
            "pull_twist",
        )

    carry_offset = np.asarray(script["carry_offset_m"], dtype=np.float64)
    carried = _harvest_pose(
        robot,
        pull_offset + carry_offset,
        float(script["twist_rad"]),
    )
    if time_s < carry_end:
        amount = (time_s - pull_end) / (carry_end - pull_end)
        return (
            interpolate_pose(pulled, carried, amount),
            right_grasp.copy(),
            np.ones(2),
            "carry",
        )
    return carried, right_grasp.copy(), np.ones(2), "complete"
