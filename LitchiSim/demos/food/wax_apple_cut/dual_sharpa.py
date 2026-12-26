"""Dual-FR3 kinematics with one independent Sharpa Wave on each wrist."""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from litchisim.engine.backend import host_mjcf as mjcf
from litchisim.engine.robot.workcell.kinematics import (
    Fr3SharpaKinematics,
    TACTILE_FINGERS,
    VisualPart,
)


_QZ_PI = Rotation.from_rotvec((0.0, 0.0, np.pi))
_TCP_FROM_FLANGE = np.asarray((0.0, 0.0, 0.0695), dtype=np.float64)


def _rotation_to_xyzw(rotation: Rotation) -> np.ndarray:
    return rotation.as_quat()


def _xyzw_to_rotation(quaternion: np.ndarray) -> Rotation:
    return Rotation.from_quat(np.asarray(quaternion))


class DualFr3SharpaKinematics(Fr3SharpaKinematics):
    """Extend the lemon demo's carrier with a second complete Wave hand."""

    def __init__(self, cfg: dict):
        super().__init__(cfg)
        self.right_link8_id = self._body_id(self.carrier, "right_fr3v2_link8")
        self._right_dadr = self.carrier.jnt_dofadr[self._right_joints].astype(int)

        hand_path = Path(str(cfg["sharpa_mjcf"])).expanduser().resolve()
        self.right_hand = mujoco.MjModel.from_xml_path(str(hand_path))
        self.right_hand_data = mujoco.MjData(self.right_hand)
        self._right_hand_qadr = {
            mujoco.mj_id2name(
                self.right_hand, mujoco.mjtObj.mjOBJ_JOINT, joint_id
            ): int(self.right_hand.jnt_qposadr[joint_id])
            for joint_id in range(self.right_hand.njnt)
        }
        self._right_hand_root_pos = np.zeros(3, dtype=np.float64)
        self._right_hand_root_rotation = Rotation.identity()
        self.right_visual_parts = tuple(
            VisualPart(
                name=part.name.replace("robot/left_sharpa/", "robot/right_sharpa/"),
                vertices=part.vertices,
                faces=part.faces,
                vertex_colors=part.vertex_colors,
                source="right_hand_geom",
                source_id=part.source_id,
            )
            for part in self.visual_parts
            if part.source == "hand_geom"
        )
        self.all_visual_parts = tuple(self.visual_parts) + self.right_visual_parts
        self.set_right_hand_q(self.profile_q("OPEN"))
        self.sync_hands_to_arms()

    def set_right_hand_q(self, q: np.ndarray) -> None:
        values = np.asarray(q, dtype=np.float64)
        if values.shape != (self.right_hand.nq,):
            raise ValueError(
                f"right Sharpa q must have shape {(self.right_hand.nq,)}"
            )
        self.right_hand_data.qpos[:] = values
        mjcf.kinematics(self.right_hand, self.right_hand_data)

    def set_dual_hand_q(self, left_q: np.ndarray, right_q: np.ndarray) -> None:
        self.set_hand_q(left_q)
        self.set_right_hand_q(right_q)

    def sync_hands_to_arms(self) -> None:
        self.sync_hand_to_arm()
        rotation = Rotation.from_matrix(
            self.carrier_data.xmat[self.right_link8_id].reshape(3, 3)
        )
        self._right_hand_root_pos = self.carrier_data.xpos[
            self.right_link8_id
        ].copy()
        self._right_hand_root_rotation = rotation * _QZ_PI

    def set_dual_arm_q(self, left_q: np.ndarray, right_q: np.ndarray) -> None:
        self.set_arm_q(left_q, right_q)
        self.sync_hands_to_arms()

    def right_tcp_pose(self) -> np.ndarray:
        pose = np.empty(7, dtype=np.float64)
        pose[:3] = self._right_hand_root_pos + self._right_hand_root_rotation.apply(
            _TCP_FROM_FLANGE
        )
        pose[3:] = _rotation_to_xyzw(self._right_hand_root_rotation)
        return pose

    def solve_right_tcp(
        self,
        tcp_pose: np.ndarray,
        seed_q: np.ndarray,
        *,
        max_iterations: int = 900,
        position_tolerance: float = 2.0e-5,
        orientation_tolerance: float = 2.0e-4,
    ) -> np.ndarray:
        """Damped-least-squares IK for the source-mounted right FR3."""

        pose = np.asarray(tcp_pose, dtype=np.float64)
        hand_rotation = _xyzw_to_rotation(pose[3:])
        target_position = pose[:3] - hand_rotation.apply(_TCP_FROM_FLANGE)
        target_rotation = hand_rotation * _QZ_PI
        self.carrier_data.qpos[self._right_qadr] = np.clip(
            np.asarray(seed_q, dtype=np.float64), self._right_lo, self._right_hi
        )
        position_error = np.full(3, np.inf)
        rotation_error = np.full(3, np.inf)
        for _ in range(max_iterations):
            mjcf.kinematics(self.carrier, self.carrier_data)
            current_rotation = Rotation.from_matrix(
                self.carrier_data.xmat[self.right_link8_id].reshape(3, 3)
            )
            position_error = (
                target_position - self.carrier_data.xpos[self.right_link8_id]
            )
            rotation_error = (target_rotation * current_rotation.inv()).as_rotvec()
            if (
                np.linalg.norm(position_error) <= position_tolerance
                and np.linalg.norm(rotation_error) <= orientation_tolerance
            ):
                break
            jacobian_pos = np.zeros((3, self.carrier.nv), dtype=np.float64)
            jacobian_rot = np.zeros((3, self.carrier.nv), dtype=np.float64)
            mujoco.mj_jacBody(
                self.carrier,
                self.carrier_data,
                jacobian_pos,
                jacobian_rot,
                self.right_link8_id,
            )
            jacobian = np.concatenate(
                (
                    jacobian_pos[:, self._right_dadr],
                    jacobian_rot[:, self._right_dadr],
                ),
                axis=0,
            )
            error = np.concatenate((position_error, rotation_error))
            damping = 0.006
            delta = jacobian.T @ np.linalg.solve(
                jacobian @ jacobian.T + damping**2 * np.eye(6), error
            )
            maximum = float(np.max(np.abs(delta)))
            if maximum > 0.05:
                delta *= 0.05 / maximum
            self.carrier_data.qpos[self._right_qadr] = np.clip(
                self.carrier_data.qpos[self._right_qadr] + 0.55 * delta,
                self._right_lo + 0.002,
                self._right_hi - 0.002,
            )
        if np.linalg.norm(position_error) > 0.015 or np.linalg.norm(
            rotation_error
        ) > 0.08:
            raise RuntimeError(
                "right FR3 IK did not reach the source tolerance: "
                f"position_error={np.linalg.norm(position_error):.5f}, "
                f"orientation_error={np.linalg.norm(rotation_error):.5f}"
            )
        return self.carrier_data.qpos[self._right_qadr].copy()

    def right_tactile_poses(self) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        return {
            finger: self._right_hand_geom_pose(part.source_id)
            for finger, part in self.tactile_parts.items()
        }

    def right_tactile_centers(self) -> dict[str, np.ndarray]:
        return {
            finger: position
            + _xyzw_to_rotation(quaternion).apply(self._tactile_centers[finger])
            for finger, (position, quaternion) in self.right_tactile_poses().items()
        }

    def _right_hand_geom_pose(self, geom_id: int) -> tuple[np.ndarray, np.ndarray]:
        local_rotation = Rotation.from_matrix(
            self.right_hand_data.geom_xmat[geom_id].reshape(3, 3)
        )
        position = self._right_hand_root_pos + self._right_hand_root_rotation.apply(
            self.right_hand_data.geom_xpos[geom_id]
        )
        rotation = self._right_hand_root_rotation * local_rotation
        return np.asarray(position), _rotation_to_xyzw(rotation)

    def visual_pose(self, part: VisualPart) -> tuple[np.ndarray, np.ndarray]:
        if part.source != "right_hand_geom":
            return super().visual_pose(part)
        position, quaternion = self._right_hand_geom_pose(part.source_id)
        return position.astype(np.float32), quaternion.astype(np.float32)


__all__ = ["DualFr3SharpaKinematics", "TACTILE_FINGERS"]
