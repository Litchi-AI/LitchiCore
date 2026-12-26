"""Task-local Aloha expert used to initialize the sparse visual policy."""

from __future__ import annotations

from pathlib import Path
import tempfile

import newton
import newton.ik as nik
import numpy as np
from scipy.spatial.transform import Rotation
import torch
import warp as wp

from .assets import RoboTwinAssets


_ROBOT_XFORM = wp.transform(
    (0.0, -0.65, 0.0),
    (0.0, 0.0, 0.7071067811865476, 0.7071067811865476),
)
_LEFT_ARM_Q = slice(10, 16)
_RIGHT_ARM_Q = slice(18, 24)


class AlohaArmIK:
    """CPU multi-seed IK whose output is unwrapped into a continuous arm path."""

    def __init__(self, assets: RoboTwinAssets, *, right_arm: bool) -> None:
        self._temporary = tempfile.TemporaryDirectory(
            prefix="litchisim-adjust-bottle-ik-"
        )
        urdf = Path(self._temporary.name) / "aloha_collision.urdf"
        urdf.write_text(assets.collision_only_robot_urdf(), encoding="utf-8")
        self.right_arm = bool(right_arm)
        self.arm_slice = _RIGHT_ARM_Q if right_arm else _LEFT_ARM_Q
        with wp.ScopedDevice("cpu"):
            builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
            builder.add_urdf(
                str(urdf),
                joint_damping_mode="drive",
                xform=_ROBOT_XFORM,
                floating=False,
                enable_self_collisions=False,
            )
            self.model = builder.finalize(device="cpu")
            link_name = "fr_link6" if right_arm else "fl_link6"
            leaves = [str(label).rsplit("/", 1)[-1] for label in self.model.body_label]
            self.ee_index = leaves.index(link_name)
            state = self.model.state()
            newton.eval_fk(
                self.model, self.model.joint_q, self.model.joint_qd, state
            )
            pose = state.body_q.numpy()[self.ee_index]
            self._position = nik.IKObjectivePosition(
                link_index=self.ee_index,
                link_offset=wp.vec3(0.0, 0.0, 0.0),
                target_positions=wp.array([wp.vec3(*pose[:3])], dtype=wp.vec3),
                weight=1.0,
            )
            self._rotation = nik.IKObjectiveRotation(
                link_index=self.ee_index,
                link_offset_rotation=wp.quat_identity(),
                target_rotations=wp.array([wp.vec4(*pose[3:])], dtype=wp.vec4),
                weight=0.5,
            )
            limits = nik.IKObjectiveJointLimit(
                joint_limit_lower=self.model.joint_limit_lower,
                joint_limit_upper=self.model.joint_limit_upper,
                weight=0.5,
            )
            self._solver = nik.IKSolver(
                model=self.model,
                n_problems=1,
                objectives=[self._position, self._rotation, limits],
                jacobian_mode=nik.IKJacobianType.ANALYTIC,
                sampler=nik.IKSampler.ROBERTS,
                n_seeds=4,
            )
        self._previous_arm = np.zeros(6, dtype=np.float32)

    def solve(self, position: np.ndarray, quaternion_xyzw: np.ndarray) -> np.ndarray:
        position = np.asarray(position, dtype=np.float32).reshape(3)
        quaternion = np.asarray(quaternion_xyzw, dtype=np.float32).reshape(4)
        with wp.ScopedDevice("cpu"):
            self._position.set_target_position(0, wp.vec3(*position))
            self._rotation.set_target_rotation(0, wp.vec4(*quaternion))
            initial = wp.array(
                np.zeros((1, int(self.model.joint_coord_count)), dtype=np.float32),
                dtype=wp.float32,
                device="cpu",
            )
            result = wp.empty_like(initial)
            self._solver.step(initial, result, iterations=150)
            coordinates = result.numpy()[0]
            state = self.model.state()
            newton.eval_fk(
                self.model,
                wp.array(coordinates, dtype=wp.float32, device="cpu"),
                self.model.joint_qd,
                state,
            )
            actual = state.body_q.numpy()[self.ee_index, :3]
        error = float(np.linalg.norm(actual - position))
        if not np.isfinite(error) or error > 2.0e-3:
            raise RuntimeError(f"Aloha expert IK failed: position error={error:.6f} m")
        raw_arm = coordinates[self.arm_slice]
        arm = np.empty_like(raw_arm)
        for index, raw_value in enumerate(raw_arm):
            candidates = raw_value + 2.0 * np.pi * np.arange(-3, 4)
            candidates = candidates[np.abs(candidates) <= 10.0]
            if candidates.size == 0:
                raise RuntimeError(
                    f"Aloha expert IK exceeded official limits: {raw_arm}"
                )
            arm[index] = candidates[
                np.argmin(np.abs(candidates - self._previous_arm[index]))
            ]
        self._previous_arm = arm.astype(np.float32, copy=True)
        return self._previous_arm.copy()

    def close(self) -> None:
        self._temporary.cleanup()


def _policy_action(arm: np.ndarray, gripper: float, right_arm: bool) -> np.ndarray:
    action = np.zeros(14, dtype=np.float32)
    open_action = (0.04 - 0.023825) / 0.023825
    action[6] = open_action
    action[13] = open_action
    if right_arm:
        action[7:13] = np.asarray(arm, dtype=np.float32) / 10.0
        action[13] = (float(gripper) - 0.023825) / 0.023825
    else:
        action[:6] = np.asarray(arm, dtype=np.float32) / 10.0
        action[6] = (float(gripper) - 0.023825) / 0.023825
    return action


def _interpolate(start: np.ndarray, end: np.ndarray, steps: int) -> list[np.ndarray]:
    return [
        start + (end - start) * np.float32((index + 1) / steps)
        for index in range(steps)
    ]


def plan_expert_actions(runtime, assets: RoboTwinAssets) -> torch.Tensor:
    """Plan the post-settle task trajectory for a one-environment runtime."""

    if runtime.num_envs != 1:
        raise ValueError("The task-local expert currently plans one environment")
    tag = int(runtime.signal("qpose_tag")[0].item())
    right_arm = tag == 1
    ik = AlohaArmIK(assets, right_arm=right_arm)
    try:
        functional = runtime.signal("functional_point")[0].detach().cpu().numpy()
        root = runtime.signal("bottle_pose")[0, :3].detach().cpu().numpy()
        target = (
            runtime.signal("target_functional_point")[0].detach().cpu().numpy()
        )
        bottle_axis = functional - root
        bottle_axis[2] = 0.0
        bottle_axis /= np.linalg.norm(bottle_axis)
        jaw_axis = np.array(
            [-bottle_axis[1], bottle_axis[0], 0.0], dtype=np.float32
        )
        if jaw_axis[1] < 0.0:
            jaw_axis *= -1.0
        approach_axis = np.array([0.0, 0.0, -1.0], dtype=np.float32)
        lateral_axis = np.cross(approach_axis, jaw_axis)
        orientation = Rotation.from_matrix(
            np.column_stack((approach_axis, jaw_axis, lateral_axis))
        ).as_quat().astype(np.float32)

        current = _policy_action(np.zeros(6, dtype=np.float32), 0.04, right_arm)
        actions: list[np.ndarray] = []

        pregrasp = functional + np.array([0.0, 0.0, 0.22], dtype=np.float32)
        grasp = functional + np.array([0.0, 0.0, 0.12], dtype=np.float32)
        for position, gripper, steps in (
            (pregrasp, 0.04, 60),
            (grasp, 0.04, 40),
        ):
            goal = _policy_action(
                ik.solve(position, orientation), gripper, right_arm
            )
            actions.extend(_interpolate(current, goal, steps))
            current = goal

        closed = _policy_action(ik._previous_arm, 0.0, right_arm)
        actions.extend(_interpolate(current, closed, 30))
        current = closed

        for index in range(1, 7):
            position = grasp + np.array([0.0, 0.0, 0.03 * index])
            goal = _policy_action(
                ik.solve(position, orientation), 0.0, right_arm
            )
            actions.extend(_interpolate(current, goal, 8))
            current = goal

        side_start = grasp + np.array([0.0, 0.0, 0.18], dtype=np.float32)
        side_end = target + np.array([0.0, 0.0, 0.12], dtype=np.float32)
        for index in range(1, 11):
            position = side_start + (side_end - side_start) * (index / 10.0)
            goal = _policy_action(
                ik.solve(position, orientation), 0.0, right_arm
            )
            actions.extend(_interpolate(current, goal, 8))
            current = goal
        return torch.from_numpy(np.stack(actions))
    finally:
        ik.close()


def settle_actions(*, device: str = "cuda:0") -> torch.Tensor:
    home = _policy_action(np.zeros(6, dtype=np.float32), 0.04, False)
    return torch.as_tensor(home, device=device).repeat(8, 1)


__all__ = ["AlohaArmIK", "plan_expert_actions", "settle_actions"]
