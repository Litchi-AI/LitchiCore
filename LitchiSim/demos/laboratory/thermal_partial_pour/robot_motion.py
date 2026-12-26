"""Preplanned joint-space motion with tools rigidly attached to supplied robot FK."""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from .config import PourMotionConfig, checked_transform


def optical_pose(position, target):
    position, target = np.asarray(position, dtype=float), np.asarray(target, dtype=float)
    if position.shape != (3,) or target.shape != (3,) or not np.isfinite([position,target]).all():
        raise ValueError("camera position and target must be finite xyz vectors")
    forward = target-position
    if np.linalg.norm(forward) < 1e-9:
        raise ValueError("camera position and target cannot coincide")
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0.,0.,1.])
    if np.linalg.norm(right) < 1e-9:
        raise ValueError("camera optical axis cannot be parallel to world up")
    right /= np.linalg.norm(right)
    transform = np.eye(4)
    transform[:3,:3] = np.column_stack((right, np.cross(forward,right), forward))
    transform[:3,3] = position
    return transform


class RobotPourMotion:
    """Legacy Y-up motion interface backed by actual left-flange forward kinematics."""

    def __init__(self, robot, cfg):
        self.robot = robot
        self.cfg = cfg
        robot_cfg = cfg["robot"]
        self.control = PourMotionConfig(**robot_cfg["pour"])
        for side, q in robot_cfg.get("hand_preshape_rad", {}).items():
            robot.set_hand_q(side, q)
        self.flange_from_cup = checked_transform(
            robot_cfg["attachments"]["left_flange_from_cup"], "left cup attachment"
        )
        camera = cfg["sensors"]["thermal_camera"]
        self.camera_mount = camera.get("mount", "right_hand")
        if self.camera_mount == "right_hand":
            self.flange_from_camera = checked_transform(
                robot_cfg["attachments"]["right_flange_from_camera"],
                "right camera attachment",
            )
            self.fixed_camera_pose = None
        elif self.camera_mount == "fixed_robot_body":
            from .camera_rig import FixedCameraRig
            self.flange_from_camera = None
            self.fixed_camera_pose = FixedCameraRig(
                camera.get("fixed_rig"), world_from_body=robot.world_from_root
            ).world_from_camera("thermal")
        else:
            raise ValueError(
                "supplied robot requires thermal camera mount right_hand or fixed_robot_body"
            )
        self.camera_start = np.asarray(camera["position"], dtype=float)
        self.camera_target = np.asarray(camera["look_target"], dtype=float)
        self.camera_scan = np.asarray(
            robot_cfg.get("camera_scan_offset_m", [0., 0., 0.]), dtype=float
        )
        if self.camera_scan.shape != (3,) or not np.isfinite(self.camera_scan).all():
            raise ValueError("robot.camera_scan_offset_m must be a finite xyz vector")
        if self.camera_mount == "fixed_robot_body" and np.any(self.camera_scan != 0.0):
            raise ValueError("fixed body-mounted camera cannot use a hand scan offset")
        duration = max(float(cfg["sim"]["duration"]), self.control.completion_time_s)
        knot_dt = float(robot_cfg.get("ik_knot_dt_s", .1))
        if not .02 <= knot_dt <= .2:
            raise ValueError("robot.ik_knot_dt_s must lie in [.02,.2]")
        # Merge floating-point duplicates before IK can choose distinct joint
        # solutions for numerically identical physical times.
        self.times = np.unique(np.round(np.r_[np.arange(0., duration, knot_dt), duration,
            self.control.tilt_start_s, self.control.tilt_start_s+self.control.tilt_duration_s,
            self.control.tilt_start_s+self.control.tilt_duration_s+self.control.hold_s,
            self.control.completion_time_s], 12))
        self.joint_knots = {"left": [], "right": []}
        self.ik_evidence = []
        seeds = {side: robot_cfg.get("arm_seed", {}).get(side) for side in ("left","right")}
        if self.camera_mount == "fixed_robot_body":
            right_hold = robot.arm.validate_q(
                robot.arm_q("right") if seeds["right"] is None else seeds["right"]
            )
        for time_s in self.times:
            left_target = self.control.pose(time_s)
            solution = robot.solve_ik(
                "left", left_target, self.flange_from_cup, seed=seeds["left"]
            )
            if not solution.success:
                raise ValueError(
                    f"left tool IK failed at {time_s:.3f}s: "
                    f"position={solution.position_error_m:.6f}m, "
                    f"rotation={solution.rotation_error_rad:.6f}rad"
                )
            seeds["left"] = np.asarray(solution.joint_positions)
            self.joint_knots["left"].append(seeds["left"].copy())
            self.ik_evidence.append({
                "side": "left",
                "time_s": float(time_s),
                "position_error_m": float(solution.position_error_m),
                "rotation_error_rad": float(solution.rotation_error_rad),
            })
            if self.camera_mount == "right_hand":
                right_target = self.camera_target_pose(time_s)
                solution = robot.solve_ik(
                    "right", right_target, self.flange_from_camera, seed=seeds["right"]
                )
                if not solution.success:
                    raise ValueError(
                        f"right tool IK failed at {time_s:.3f}s: "
                        f"position={solution.position_error_m:.6f}m, "
                        f"rotation={solution.rotation_error_rad:.6f}rad"
                    )
                seeds["right"] = np.asarray(solution.joint_positions)
                self.joint_knots["right"].append(seeds["right"].copy())
                self.ik_evidence.append({
                    "side": "right",
                    "time_s": float(time_s),
                    "position_error_m": float(solution.position_error_m),
                    "rotation_error_rad": float(solution.rotation_error_rad),
                })
            else:
                self.joint_knots["right"].append(right_hold.copy())
        self.joint_knots = {side: np.asarray(values) for side, values in self.joint_knots.items()}
        self.arm_q = {}
        self.time_s = 0.
        self.set_time(0.)

    def camera_target_pose(self, time_s):
        fraction = self.control.fraction(time_s)
        return optical_pose(self.camera_start+fraction*self.camera_scan, self.camera_target)

    def _arm_at(self, side, time_s):
        return np.array([np.interp(time_s, self.times, self.joint_knots[side][:, i]) for i in range(7)])

    def set_time(self, time_s):
        self.time_s = float(time_s)
        for side in ("left","right"):
            q = self._arm_at(side, time_s)
            self.robot.set_arm_q(side,q)
            self.arm_q[side] = q

    def cup_pose(self):
        return self.robot.flange_pose("left") @ self.flange_from_cup

    def camera_pose(self):
        if self.camera_mount == "fixed_robot_body":
            return self.fixed_camera_pose.copy()
        return self.robot.flange_pose("right") @ self.flange_from_camera

    def sample(self, time_s):
        self.set_time(time_s)
        return self._as_y_up(self.cup_pose())

    def prescribed_sample(self, time_s):
        """Supply immutable substep targets to the MPM builder at setup."""
        flange = self.robot.flange_at("left", self._arm_at("left", time_s))
        return self._as_y_up(flange @ self.flange_from_cup)

    @staticmethod
    def _as_y_up(transform):
        # Existing pouring builder consumes Y-up poses, including orientation basis.
        basis = Rotation.from_euler("x", 90., degrees=True).as_matrix()
        position_yup = basis.T @ transform[:3,3]
        rotation_yup = basis.T @ transform[:3,:3] @ basis
        return position_yup.astype(np.float32), Rotation.from_matrix(rotation_yup).as_quat().astype(np.float32)

    def evidence(self):
        return {"controller": "preplanned_supplied_robot_fk_with_rigid_tool_attachments",
                "initial_grasp": "prescribed attachment and visual hand preshape; force closure and grasp acquisition unvalidated",
                "motion_completion_time_s": self.control.completion_time_s,
                "ik_knot_count": len(self.times),
                "max_ik_position_error_m": max(v["position_error_m"] for v in self.ik_evidence),
                "max_ik_rotation_error_rad": max(v["rotation_error_rad"] for v in self.ik_evidence),
                "camera_mount": self.camera_mount,
                "hand_roles": {
                    "left": "source_cup",
                    "right": (
                        "thermal_gun_camera"
                        if self.camera_mount == "right_hand" else "held_idle"
                    ),
                }}
