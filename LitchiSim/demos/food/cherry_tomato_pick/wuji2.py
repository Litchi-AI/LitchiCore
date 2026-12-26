"""Dual-FR3 / Wuji Hand 2 Beta2 adapter for cherry-tomato picking.

The official left and right ``with_mount`` models are attached directly to the
two FR3 ``link8`` frames.  MuJoCo supplies deterministic FK/IK and authored
mesh poses. Newton uses fingertip pads, distal links and, when configured,
the remaining finger links.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from .kinematics import TACTILE_FINGERS, VisualPart, _Fr3WujiKinematics
from .robot import RobotCollisionPart, interpolate_pose


class Wuji2IKError(RuntimeError):
    """The requested hand-root pose failed the existing IK tolerances."""


@dataclass(frozen=True)
class _HandMeshPart:
    name: str
    vertices: np.ndarray
    faces: np.ndarray
    source_id: int
    normal_local: np.ndarray


def _distal_first_amount(joint_name: str, closure: float) -> float:
    """Curl the tip before bringing the finger base into the bunch.

    Continuous at both endpoints; retain the controller's small overclosure.
    This reshapes the contact-controlled motion, never overrides its stopping.
    """
    if joint_name.endswith(("_pip", "_dip")) or joint_name in ("thumb_mcp", "thumb_ip"):
        return min(2.0 * closure, 1.0) + max(closure - 1.0, 0.0)
    return max((closure - 0.25) / 0.75, 0.0)


def _resolve_robot_paths(
    cfg: dict[str, Any], repository_root: Path
) -> dict[str, Any]:
    result = dict(cfg)
    for key in (
        "carrier_mjcf",
        "wuji_left_mjcf",
        "wuji_right_mjcf",
        "fr3_visual_mesh_dir",
    ):
        if key not in result:
            raise ValueError(f"robot.{key} is required for Wuji2")
        path = Path(str(result[key])).expanduser()
        result[key] = str(path if path.is_absolute() else repository_root / path)
    return result


def _finger_body_name(side: str, finger: str, suffix: str) -> str:
    prefix = side[0]
    stem = "thumb" if finger == "thumb" else (
        "pinky" if finger == "pinky" else f"{finger}_finger"
    )
    return f"{prefix}_{stem}_{suffix}"


class _Fr3Wuji2Kinematics(_Fr3WujiKinematics):
    """One Wuji2 Beta2 ``with_mount`` model on one source-scene FR3."""

    def __init__(self, cfg: dict[str, Any], side: str) -> None:
        mount_position = cfg.get(
            f"{side}_mount_offset_m", cfg.get("mount_offset_m", (0.0, 0.0, 0.0))
        )
        mount_quaternion = cfg.get(
            f"{side}_mount_quat_xyzw",
            cfg.get("mount_quat_xyzw", (0.0, 0.0, 1.0, 0.0)),
        )
        self._mount_position = np.asarray(mount_position, dtype=np.float64)
        if self._mount_position.shape != (3,):
            raise ValueError(f"robot.{side}_mount_offset_m must contain XYZ")
        quaternion = np.asarray(mount_quaternion, dtype=np.float64)
        if quaternion.shape != (4,) or np.linalg.norm(quaternion) <= 1.0e-12:
            raise ValueError(
                f"robot.{side}_mount_quat_xyzw must contain a nonzero xyzw quaternion"
            )
        self._mount_rotation = Rotation.from_quat(quaternion / np.linalg.norm(quaternion))
        super().__init__(cfg, side)
        prefix = f"{side[0]}_"
        self.canonical_qadr = {
            str(mujoco.mj_id2name(self.hand, mujoco.mjtObj.mjOBJ_JOINT, joint_id))[
                len(prefix) :
            ]: int(self.hand.jnt_qposadr[joint_id])
            for joint_id in range(self.hand.njnt)
        }
        if self.hand.nq != 20 or len(self.canonical_qadr) != 20:
            raise ValueError(
                f"official Wuji2 {side} model must expose 20 scalar joints"
            )

    def _mesh_part_for_body(
        self, body_name: str, *, group: int, name: str
    ) -> _HandMeshPart:
        body_id = self._body_id(self.hand, body_name)
        for geom_id in range(self.hand.ngeom):
            if (
                int(self.hand.geom_bodyid[geom_id]) == body_id
                and int(self.hand.geom_type[geom_id])
                == int(mujoco.mjtGeom.mjGEOM_MESH)
                and int(self.hand.geom_group[geom_id]) == group
            ):
                vertices, faces = self._compiled_mesh(
                    self.hand, int(self.hand.geom_dataid[geom_id])
                )
                return _HandMeshPart(
                    name=name,
                    vertices=vertices,
                    faces=faces,
                    source_id=int(geom_id),
                    normal_local=np.asarray((0.0, 0.0, -1.0), dtype=np.float32),
                )
        raise ValueError(
            f"official Wuji2 model has no group-{group} mesh on {body_name!r}"
        )

    def _make_skin_parts(self) -> dict[str, _HandMeshPart]:
        return {
            finger: self._mesh_part_for_body(
                _finger_body_name(self.side, finger, "tip_sensor_frame"),
                group=2,
                name=f"{finger}_tip_sensor_frame",
            )
            for finger in TACTILE_FINGERS
        }

    def finger_links(self, segment: str) -> dict[str, _HandMeshPart]:
        return {
            finger: self._mesh_part_for_body(
                _finger_body_name(self.side, finger, segment),
                group=2,
                name=f"{finger}_{segment}",
            )
            for finger in TACTILE_FINGERS
        }

    def tip_positions(self) -> dict[str, np.ndarray]:
        """Return the five authored fingertip query sites in world coordinates."""

        result: dict[str, np.ndarray] = {}
        prefix = self.side[0]
        for finger in TACTILE_FINGERS:
            stem = "thumb" if finger == "thumb" else (
                "pinky" if finger == "pinky" else f"{finger}_finger"
            )
            site_name = f"{prefix}_{stem}_tip"
            site_id = mujoco.mj_name2id(
                self.hand, mujoco.mjtObj.mjOBJ_SITE, site_name
            )
            if site_id < 0:
                raise ValueError(f"official Wuji2 model is missing site {site_name!r}")
            result[finger] = self._root_position + self._root_rotation.apply(
                self.hand_data.site_xpos[site_id]
            )
        return result

    def _make_visual_parts(self, visual_dir: Path) -> list[VisualPart]:
        return [
            replace(
                part,
                name=part.name.replace(
                    f"robot/{self.side}_wuji/", f"robot/{self.side}_wuji2/"
                ),
            )
            for part in super()._make_visual_parts(visual_dir)
        ]

    def sync_hand_to_arm(self) -> None:
        link_id = self.left_link8_id if self.side == "left" else self.right_link8_id
        link_rotation = Rotation.from_matrix(
            self.carrier_data.xmat[link_id].reshape(3, 3)
        )
        self._root_position = self.carrier_data.xpos[link_id] + link_rotation.apply(
            self._mount_position
        )
        self._root_rotation = link_rotation * self._mount_rotation
        self._hand_geom_poses = None

    def root_pose(self) -> np.ndarray:
        return np.r_[self._root_position, self._root_rotation.as_quat()]

    def set_hand_root_from_tcp(self, pose: np.ndarray) -> None:
        target = np.asarray(pose, dtype=np.float64)
        if target.shape != (7,):
            raise ValueError("Wuji2 TCP pose must have shape (7,)")
        self.set_hand_root_pose(target[:3], target[3:])

    def solve_root_pose(
        self,
        position: np.ndarray,
        quaternion_xyzw: np.ndarray,
        seed_q: np.ndarray,
        *,
        max_iterations: int = 900,
    ) -> np.ndarray:
        target_root_position = np.asarray(position, dtype=np.float64)
        target_root_rotation = Rotation.from_quat(
            np.asarray(quaternion_xyzw, dtype=np.float64)
        )
        target_link_rotation = target_root_rotation * self._mount_rotation.inv()
        target_link_position = target_root_position - target_link_rotation.apply(
            self._mount_position
        )
        if self.side == "left":
            body_id, qadrs, dadrs = self.left_link8_id, self._left_qadr, self._left_dadr
            lower, upper = self._left_lo, self._left_hi
        else:
            body_id, qadrs, dadrs = self.right_link8_id, self._right_qadr, self._right_dadr
            lower, upper = self._right_lo, self._right_hi
        command = np.asarray(seed_q, dtype=np.float64)
        if command.shape != (7,):
            raise ValueError(f"{self.side} FR3 seed must contain seven positions")
        self.carrier_data.qpos[qadrs] = np.clip(command, lower, upper)
        position_error = np.full(3, np.inf)
        rotation_error = np.full(3, np.inf)
        for _ in range(max_iterations):
            mujoco.mj_kinematics(self.carrier, self.carrier_data)
            mujoco.mj_comPos(self.carrier, self.carrier_data)
            current_rotation = Rotation.from_matrix(
                self.carrier_data.xmat[body_id].reshape(3, 3)
            )
            position_error = target_link_position - self.carrier_data.xpos[body_id]
            rotation_error = (
                target_link_rotation * current_rotation.inv()
            ).as_rotvec()
            if (
                np.linalg.norm(position_error) <= 2.0e-5
                and np.linalg.norm(rotation_error) <= 2.0e-4
            ):
                break
            jacp = np.zeros((3, self.carrier.nv), dtype=np.float64)
            jacr = np.zeros((3, self.carrier.nv), dtype=np.float64)
            mujoco.mj_jacBody(
                self.carrier, self.carrier_data, jacp, jacr, body_id
            )
            jacobian = np.concatenate((jacp[:, dadrs], jacr[:, dadrs]), axis=0)
            error = np.concatenate((position_error, rotation_error))
            damping = 0.006
            delta = jacobian.T @ np.linalg.solve(
                jacobian @ jacobian.T + damping**2 * np.eye(6), error
            )
            maximum = float(np.max(np.abs(delta)))
            if maximum > 0.05:
                delta *= 0.05 / maximum
            self.carrier_data.qpos[qadrs] = np.clip(
                self.carrier_data.qpos[qadrs] + 0.55 * delta,
                lower + 0.002,
                upper - 0.002,
            )
        if np.linalg.norm(position_error) > 0.015 or np.linalg.norm(
            rotation_error
        ) > 0.08:
            raise Wuji2IKError(
                f"{self.side} FR3 IK failed for Wuji2 root: "
                f"position_error={np.linalg.norm(position_error):.5f}, "
                f"orientation_error={np.linalg.norm(rotation_error):.5f}"
            )
        return self.carrier_data.qpos[qadrs].copy()


class DualWuji2PickRobot:
    """Two FR3 arms carrying official left/right Wuji2 Beta2 hands."""

    tactile_fingers = TACTILE_FINGERS

    def __init__(
        self,
        cfg: dict[str, Any],
        *,
        repository_root: Path,
        tomato_position: np.ndarray,
        support_position: np.ndarray,
        harvest_validation_offset: np.ndarray | None = None,
    ) -> None:
        harvest_offset = np.asarray(
            (0., 0., 0.) if harvest_validation_offset is None else harvest_validation_offset,
            dtype=float,
        )
        if harvest_offset.shape != (3,) or not np.isfinite(harvest_offset).all():
            raise ValueError('harvest_validation_offset must contain finite XYZ')
        self.cfg = _resolve_robot_paths(cfg, repository_root)
        self.left = _Fr3Wuji2Kinematics(self.cfg, "left")
        self.right = _Fr3Wuji2Kinematics(self.cfg, "right")
        self.left_open_q = np.zeros(self.left.hand.nq, dtype=np.float64)
        if self.cfg.get("left_pregrasp_hand"):
            self.left_open_q = self._configured_hand_q("left_pregrasp_hand", self.left)
        self.right_open_q = np.zeros(self.right.hand.nq, dtype=np.float64)
        self.left_closed_q = self._configured_hand_q("left_harvest_hand", self.left)
        self.left_retention_q = self._retention_hand_q()
        self.right_closed_q = self._configured_hand_q(
            ("right_cluster_grasp_hand" if self.cfg.get("right_cluster_grasp_hand")
             else "right_support_hand"), self.right
        )
        if self.cfg.get("right_pregrasp_hand"):
            self.right_open_q = self._configured_hand_q("right_pregrasp_hand", self.right)
        elif self.cfg.get("right_pregrasp_joint_offsets_rad"):
            self.right_open_q = self.right_closed_q.copy()
            for name, offset in self.cfg["right_pregrasp_joint_offsets_rad"].items():
                self.right_open_q[self.right.canonical_qadr[name]] += float(offset)
        self.left_grip = 0.0
        self.right_grip = 0.0
        self.right_contact_preload = np.zeros(3)
        self.right_force_fingers = tuple(
            self.cfg.get("right_force_fingers", ("thumb", "index", "middle"))
        )
        if (
            len(self.right_force_fingers) < 2
            or self.right_force_fingers[0] != "thumb"
            or len(set(self.right_force_fingers)) != len(self.right_force_fingers)
            or any(f not in self.tactile_fingers for f in self.right_force_fingers)
        ):
            raise ValueError("right_force_fingers must start with thumb and list distinct fingers")
        self.right_force_closure = None
        # Startup stays open. The scripted controller may form a separate
        # collision-calibrated reach aperture while parked away from the bunch.
        self.right_reach_q = (self._configured_hand_q("right_reach_hand", self.right)
                              if self.cfg.get("right_reach_hand") else None)
        self.right_preshape_amount = 0.0
        self.left_force_closure = None
        self.right_distal_first_fingers = tuple(self.cfg.get("right_distal_first_fingers", ()))
        if (len(set(self.right_distal_first_fingers)) != len(self.right_distal_first_fingers)
                or any(f not in self.right_force_fingers for f in self.right_distal_first_fingers)):
            raise ValueError("right_distal_first_fingers must select distinct right_force_fingers")
        self.ik_failed = False
        self._right_joint_waypoint = None
        self.joint_demonstration = None
        demonstration_cfg = self.cfg.get('joint_demonstration', {})
        if demonstration_cfg.get('enabled', False) and self.cfg.get('joint_policy_control', False):
            raise ValueError('Joint demonstration planning must not run inside policy deployment')

        reset = None
        if demonstration_cfg.get('enabled', False):
            from .joint_control import load_reset_pose
            reset, self.demonstration_reset = load_reset_pose(demonstration_cfg.get('reset_episode'))
        if self.cfg.get('joint_policy_control', False):
            reset = np.asarray(self.cfg.get('joint_reset_q'), dtype=float)
            lo, hi = self.joint_limits()
            if (reset.shape != (54,) or not np.isfinite(reset).all()
                    or np.any(reset < lo - 1e-6) or np.any(reset > hi + 1e-6)):
                raise ValueError('Joint policy requires a finite, in-range 54D joint_reset_q from its demonstration')
            reset = np.clip(reset, lo, hi)
        initial = ((self.left.default_left_q, self.right.default_right_q, self.left_open_q, self.right_open_q)
                   if reset is None else (reset[:7], reset[27:34], reset[7:27], reset[34:]))
        self._set_kinematic_state(*initial)
        self.default_left_tcp = self.left.root_pose()
        self.default_right_tcp = self.right.root_pose()

        self.left_grasp_tcp = self._calibrate_left_harvest(
            np.asarray(tomato_position, dtype=np.float64)
        )
        self.left_grasp_center = np.asarray(tomato_position, dtype=np.float64).copy()
        right_calibration = (self._calibrate_right_cluster_grasp
                             if self.cfg.get("right_cluster_grasp_hand")
                             else self._calibrate_right_support)
        self.right_grasp_tcp = right_calibration(
            np.asarray(support_position, dtype=np.float64)
        )
        self.right_grasp_center = np.asarray(support_position, dtype=np.float64) + np.asarray(
            self.cfg.get(
                ("right_cluster_grasp_center_bias_m" if self.cfg.get("right_cluster_grasp_hand")
                 else "right_support_center_bias_m"), (0.0, 0.0, 0.0)
            ),
            dtype=np.float64,
        )
        self._left_grasp_center_local = Rotation.from_quat(
            self.left_grasp_tcp[3:]
        ).inv().apply(self.left_grasp_center - self.left_grasp_tcp[:3])
        self._right_grasp_center_local = Rotation.from_quat(
            self.right_grasp_tcp[3:]
        ).inv().apply(self.right_grasp_center - self.right_grasp_tcp[:3])
        self.left_pregrasp_tcp = self.left_grasp_tcp.copy()
        self.left_pregrasp_tcp[:3] += np.asarray(
            self.cfg.get("left_pregrasp_offset_m", (0.0, -0.02, 0.11)),
            dtype=np.float64,
        )
        self.right_pregrasp_tcp = self.right_grasp_tcp.copy()
        self.right_pregrasp_tcp[:3] += np.asarray(
            self.cfg.get("right_pregrasp_offset_m", (0.0, 0.0, 0.09)),
            dtype=np.float64,
        )
        self.right_insert_tcp = None
        if self.cfg.get('right_stem_insert_offset_m') is not None:
            self.right_insert_tcp = self.right_grasp_tcp.copy()
            offset = np.asarray(self.cfg['right_stem_insert_offset_m'], dtype=float)
            if offset.shape != (3,) or not np.isfinite(offset).all():
                raise ValueError('right_stem_insert_offset_m must contain finite XYZ')
            self.right_insert_tcp[:3] += offset

        self._left_q = self.left.default_left_q.copy()
        self._right_q = self.right.default_right_q.copy()
        left_seed = self._left_q.copy()
        right_seed = self._right_q.copy()
        self.right_approach_q = None
        if self.cfg.get('right_approach_ik_seed_q') is not None:
            right_seed = np.asarray(self.cfg['right_approach_ik_seed_q'], dtype=float)
            if (right_seed.shape != (7,) or not np.isfinite(right_seed).all()
                    or np.any(right_seed < self.right._right_lo) or np.any(right_seed > self.right._right_hi)):
                raise ValueError('right_approach_ik_seed_q must be seven joints within limits')
        # Joint-policy initialization restores recorded demonstration joints;
        # scripted Cartesian waypoint IK validation is irrelevant to that path.
        for pose in (() if self.cfg.get('joint_policy_control', False)
                     else (self.left_pregrasp_tcp, self.left_grasp_tcp)):
            # Main-stem harvesting occurs after the bunch lift. Check that
            # actual planned height without translating the stored calibration
            # (the script adds the lift later, exactly once).
            left_seed = self.left.solve_root_pose(pose[:3] + harvest_offset, pose[3:], left_seed)
        right_waypoints = [self.right_pregrasp_tcp]
        if self.right_insert_tcp is not None:
            right_waypoints.append(self.right_insert_tcp)
        previous_pose = self.default_right_tcp
        for waypoint_index, pose in enumerate(() if self.cfg.get('joint_policy_control', False)
                                               else (*right_waypoints, self.right_grasp_tcp)):
            # Follow the same Cartesian route as execution. A large one-shot
            # orientation jump can trap local IK in a different elbow branch.
            joint_approach = waypoint_index == 0 and self.cfg.get('right_approach_ik_seed_q') is not None
            samples = (np.linspace(0., 1., 25)[1:] if self.cfg.get('right_validate_approach_path', False) and not joint_approach
                       else (1.,))
            for amount in samples:
                waypoint = interpolate_pose(previous_pose, pose, float(amount))
                right_seed = self.right.solve_root_pose(waypoint[:3], waypoint[3:], right_seed)
            if joint_approach:
                self.right_approach_q = right_seed.copy()
            previous_pose = pose
        self._set_kinematic_state(*initial)

        self.collision_parts = self._make_collision_parts()
        self._left_visual_parts = tuple(self.left.visual_parts)
        self._right_visual_parts = tuple(
            part for part in self.right.visual_parts if part.source == "hand_geom"
        )
        self.visual_parts = self._left_visual_parts + self._right_visual_parts
        self.minimum_hand_clearance = float(self.cfg.get("minimum_interhand_distance_m", 0.0))
        if not np.isfinite(self.minimum_hand_clearance) or self.minimum_hand_clearance < 0.0:
            raise ValueError("minimum_interhand_distance_m must be finite and non-negative")
        self.hand_collision_blocked = False
        self.left_tableware = None
        self.minimum_left_tableware_clearance = 0.
        self.left_tableware_blocked = False
        self.left_tableware_clearance = float('inf')
        self.interhand_distance = 0.05 if self.minimum_hand_clearance > 0.0 else float("nan")
        self.minimum_observed_interhand_distance = self.interhand_distance
        self.hand_clearance = None
        if self.minimum_hand_clearance > 0.0:
            from .hand_clearance import HandClearance
            self.hand_clearance = HandClearance(self.visual_parts)
        # Convex-hull vertices preserve the mesh extrema used by the table
        # envelope exactly, while avoiding full visual tessellation per step.
        meshes = (zip(self.hand_clearance.parts, self.hand_clearance.hull_vertices, strict=True)
                  if self.hand_clearance is not None
                  else ((p, p.vertices) for p in self._left_visual_parts))
        self.left_tableware_meshes = tuple((p, v) for p, v in meshes
                                          if p.source == 'hand_geom' and '/left_wuji2/' in p.name)
        if demonstration_cfg.get('enabled', False):
            from .joint_demonstration import JointDemonstration
            lo, hi = self.joint_limits()
            initial_q = np.r_[self._left_q, self.left.hand_data.qpos, self._right_q, self.right.hand_data.qpos]
            self.joint_demonstration = JointDemonstration(initial_q, lo, hi, demonstration_cfg)

    @classmethod
    def from_scene_config(cls, cfg, *, repository_root):
        """Use identical initial poses for candidate screening and the backend."""
        scene = cfg['scene']
        target = np.asarray(scene['tomato_position'], dtype=np.float32)
        rotation = Rotation.from_quat(Rotation.from_quat(
            scene.get('cluster_quaternion_xyzw', (0., 0., 0., 1.))
        ).as_quat().astype(np.float32))
        main_stem = scene.get('support_mode', 'fruit') in {'main_stem', 'stem_and_fruit'}
        support = (target + rotation.apply(np.asarray(
            scene.get('stem_grasp_offset_m', scene['branch_collision_center_offset_m']), dtype=float))
            if main_stem else target + np.asarray(scene['support_tomato_offset_m'], dtype=np.float32))
        return cls(cfg['robot'], repository_root=repository_root,
                   tomato_position=target, support_position=support,
                   harvest_validation_offset=(cfg['script']['support_lift_offset_m'] if main_stem else None))

    @staticmethod
    def tactile_body_name(side: str, finger: str) -> str:
        return f"{side}_wuji2_{finger}_patch"

    def _configured_hand_q(
        self, key: str, kin: _Fr3Wuji2Kinematics
    ) -> np.ndarray:
        entry = self.cfg.get(key)
        if not entry:
            raise ValueError(f"robot.{key} is required for Wuji2")
        names = tuple(str(name) for name in entry.get("joint_order", ()))
        positions = np.asarray(entry.get("positions", ()), dtype=np.float64)
        expected = set(kin.canonical_qadr)
        if (
            len(names) != 20
            or len(set(names)) != 20
            or set(names) != expected
            or positions.shape != (20,)
        ):
            missing = sorted(expected - set(names))
            unknown = sorted(set(names) - expected)
            raise ValueError(
                f"robot.{key} must name all 20 Wuji2 joints exactly once; "
                f"missing={missing}, unknown={unknown}"
            )
        values = np.zeros(kin.hand.nq, dtype=np.float64)
        for name, value in zip(names, positions, strict=True):
            values[kin.canonical_qadr[name]] = value
        kin.set_hand_q(values)
        return kin.hand_data.qpos.copy()

    def _retention_hand_q(self) -> np.ndarray:
        values = self.left_closed_q.copy()
        offsets = self.cfg.get("left_retention_joint_offsets_rad", {}) or {}
        unknown = sorted(set(offsets) - set(self.left.canonical_qadr))
        if unknown:
            raise ValueError(
                "robot.left_retention_joint_offsets_rad contains unknown "
                f"joints: {unknown}"
            )
        for name, offset in offsets.items():
            value = float(offset)
            if not np.isfinite(value):
                raise ValueError(
                    "robot.left_retention_joint_offsets_rad values must be finite"
                )
            values[self.left.canonical_qadr[name]] += value
        self.left.set_hand_q(values)
        return self.left.hand_data.qpos.copy()

    def _calibrate_left_harvest(self, target: np.ndarray) -> np.ndarray:
        quaternion = np.asarray(self.cfg["left_harvest_quat_xyzw"], dtype=np.float64)
        quaternion /= np.linalg.norm(quaternion)
        pose = np.r_[target, quaternion]
        self.left.set_hand_q(self.left_closed_q)
        self.left.set_hand_root_from_tcp(pose)
        centers = self.left.tip_positions()
        midpoint = 0.5 * (
            centers["thumb"]
            + np.mean([centers["index"], centers["middle"]], axis=0)
        )
        pose[:3] += target - midpoint
        depth = float(self.cfg.get("left_harvest_depth_m", 0.0))
        if depth < 0.0:
            raise ValueError("robot.left_harvest_depth_m must be non-negative")
        palm_direction = target - pose[:3]
        palm_distance = float(np.linalg.norm(palm_direction))
        if depth > 0.0:
            if palm_distance <= depth:
                raise ValueError(
                    "robot.left_harvest_depth_m must be shorter than the "
                    "wrist-to-fruit distance"
                )
            pose[:3] += depth * palm_direction / palm_distance
        return pose

    def _calibrate_right_support(self, target: np.ndarray) -> np.ndarray:
        quaternion = np.asarray(self.cfg["right_support_quat_xyzw"], dtype=np.float64)
        quaternion /= np.linalg.norm(quaternion)
        pose = np.r_[target, quaternion]
        self.right.set_hand_q(self.right_closed_q)
        self.right.set_hand_root_from_tcp(pose)
        press_point = self.right.tactile_centers()["index"]
        desired = target + np.asarray(
            self.cfg.get("right_support_contact_offset_m", (0.0, 0.0, 0.0)),
            dtype=np.float64,
        )
        pose[:3] += desired - press_point
        pose[:3] += np.asarray(
            self.cfg.get("right_support_center_bias_m", (0.0, 0.0, 0.0)),
            dtype=np.float64,
        )
        return pose


    def _calibrate_right_cluster_grasp(self, target: np.ndarray) -> np.ndarray:
        quaternion = np.asarray(
            self.cfg["right_cluster_grasp_quat_xyzw"], dtype=np.float64
        )
        quaternion /= np.linalg.norm(quaternion)
        pose = np.r_[target, quaternion]
        self.right.set_hand_q(self.right_closed_q)
        self.right.set_hand_root_from_tcp(pose)
        centers = self.right.tip_positions()
        opposed = self.cfg.get("right_grasp_opposing_fingers", ["index", "middle"])
        midpoint = 0.5 * (
            centers["thumb"]
            + np.mean([centers[finger] for finger in opposed], axis=0)
        )
        pose[:3] += target - midpoint
        pose[:3] += np.asarray(
            self.cfg.get(
                "right_cluster_grasp_center_bias_m", (0.0, 0.0, 0.0)
            ),
            dtype=np.float64,
        )
        return pose

    def right_approach_pose(self, amount: float) -> np.ndarray:
        """FK of a bounded joint-space approach, preserving live robot state."""
        self._right_joint_waypoint = None
        if self.right_approach_q is None:
            return interpolate_pose(self.default_right_tcp, self.right_pregrasp_tcp, amount)
        try:
            self.right_approach_q = self.right.solve_root_pose(
                self.right_pregrasp_tcp[:3], self.right_pregrasp_tcp[3:], self.right_approach_q)
            u = float(np.clip(amount, 0., 1.)); u = u*u*(3.-2.*u)
            q = self.right.default_right_q + u * (self.right_approach_q - self.right.default_right_q)
            self.right.set_arm_q(self._left_q, q)
            self.right.sync_hand_to_arm()
            pose = self.right.root_pose()
            self._right_joint_waypoint = (pose.copy(), q.copy())
            return pose
        finally:
            self.right.set_arm_q(self._left_q, self._right_q)
            self.right.sync_hand_to_arm()

    def _make_collision_parts(self) -> tuple[RobotCollisionPart, ...]:
        parts: list[RobotCollisionPart] = []
        for side, kin in (("left", self.left), ("right", self.right)):
            for finger, source in kin.tactile_parts.items():
                parts.append(
                    RobotCollisionPart(
                        name=self.tactile_body_name(side, finger),
                        vertices=np.asarray(source.vertices, dtype=np.float32),
                        faces=np.asarray(source.faces, dtype=np.int32),
                        side=side,
                        finger=finger,
                        source_id=source.source_id,
                    )
                )
            segments = ("distal",)
            if self.cfg.get("finger_link_contacts", False):
                segments += ("middle", "proximal_abd", "proximal")
            for segment in segments:
                for source in kin.finger_links(segment).values():
                    parts.append(
                        RobotCollisionPart(
                            name=f"{side}_wuji2_{source.name}",
                            vertices=np.asarray(source.vertices, dtype=np.float32),
                            faces=np.asarray(source.faces, dtype=np.int32),
                            side=side,
                            finger=None,
                            source_id=source.source_id,
                        )
                    )
        return tuple(parts)

    def _set_kinematic_state(
        self,
        left_q: np.ndarray,
        right_q: np.ndarray,
        left_hand_q: np.ndarray,
        right_hand_q: np.ndarray,
    ) -> None:
        self._left_q = np.asarray(left_q, dtype=np.float64).copy()
        self._right_q = np.asarray(right_q, dtype=np.float64).copy()
        self.left.set_arm_q(self._left_q, self._right_q)
        self.left.set_hand_q(left_hand_q)
        self.left.sync_hand_to_arm()
        self.right.set_arm_q(self._left_q, self._right_q)
        self.right.set_hand_q(right_hand_q)
        self.right.sync_hand_to_arm()

    def set_targets(
        self,
        left_tcp: np.ndarray,
        right_tcp: np.ndarray,
        left_grip: float,
        right_grip: float,
        left_retention: float = 0.0,
    ) -> None:
        joint_waypoint = self._right_joint_waypoint
        self._right_joint_waypoint = None  # One-shot; never reuse for policy/other TCP commands.
        if self.hand_collision_blocked or self.left_tableware_blocked:
            return
        left_pose = np.asarray(left_tcp, dtype=np.float64)
        right_pose = np.asarray(right_tcp, dtype=np.float64)
        if left_pose.shape != (7,) or right_pose.shape != (7,):
            raise ValueError("dual FR3 TCP targets must each have shape (7,)")
        self.left_grip = float(np.clip(left_grip, 0.0, 1.0))
        self.right_grip = float(np.clip(right_grip, 0.0, 1.0))
        retention = float(np.clip(left_retention, 0.0, 1.0))
        try:
            # Continue the IK planner from its previous planned configuration,
            # independently of the rate-limited executor's lagging position.
            seed = self.joint_demonstration.goal if self.joint_demonstration is not None else None
            def solve_arm(kin, pose, arm_seed):
                def solve():
                    return kin.solve_root_pose(pose[:3], pose[3:], arm_seed, max_iterations=180)
                if self.joint_demonstration is None:
                    return solve()
                return self.joint_demonstration.plan_arm(kin.side, pose, solve)
            left_q = solve_arm(self.left, left_pose, self._left_q if seed is None else seed[:7])
            if joint_waypoint is not None and np.allclose(right_pose, joint_waypoint[0], atol=1e-6, rtol=0.):
                # This TCP was produced by FK of an already limit-checked
                # joint waypoint. Re-solving IK can switch redundant elbow
                # branches or fail at a singularity on the intended path.
                right_q = joint_waypoint[1]
            else:
                right_q = solve_arm(self.right, right_pose, self._right_q if seed is None else seed[27:34])
            self.ik_failed = False
        except RuntimeError:
            left_q = self._left_q
            right_q = self._right_q
            self.ik_failed = True
            if self.joint_demonstration is not None:
                self.joint_demonstration.ik_failure_ticks += 1
        left_hand_q = self.left_open_q + self.left_grip * (
            self.left_closed_q - self.left_open_q
        )
        left_hand_q += self.left_grip * retention * (
            self.left_retention_q - self.left_closed_q
        )
        if self.left_force_closure is not None:
            for finger_index, finger in enumerate(("thumb", "index", "middle")):
                for name, address in self.left.canonical_qadr.items():
                    if name.startswith(finger):
                        left_hand_q[address] = (
                            self.left_open_q[address]
                            + self.left_force_closure[finger_index]
                            * (self.left_closed_q[address] - self.left_open_q[address])
                            + self.left_grip * retention
                            * (self.left_retention_q[address] - self.left_closed_q[address])
                        )
        right_aperture_q = self.right_open_q
        if self.right_reach_q is not None:
            right_aperture_q = self.right_open_q + self.right_preshape_amount * (
                self.right_reach_q - self.right_open_q)
        right_hand_q = right_aperture_q + self.right_grip * (
            self.right_closed_q - right_aperture_q
        )
        if self.right_force_closure is not None:
            for finger_index, finger in enumerate(self.right_force_fingers):
                for name, address in self.right.canonical_qadr.items():
                    if name.startswith(finger):
                        amount = self.right_force_closure[finger_index]
                        if finger in self.right_distal_first_fingers:
                            amount = _distal_first_amount(name, float(amount))
                        right_hand_q[address] = (
                            right_aperture_q[address]
                            + amount
                            * (self.right_closed_q[address] - right_aperture_q[address])
                        )
        for name, offset in self.cfg.get("right_stem_preload_joint_offsets_rad", {}).items():
            finger_index = 0 if name.startswith("thumb") else 1 if name.startswith("index") else 2
            right_hand_q[self.right.canonical_qadr[name]] += (
                self.right_grip * self.right_contact_preload[finger_index] * float(offset)
            )
        if self.joint_demonstration is not None:
            q = self.joint_demonstration.advance(np.r_[left_q, left_hand_q, right_q, right_hand_q])
            left_q, left_hand_q, right_q, right_hand_q = q[:7], q[7:27], q[27:34], q[34:]
        self._apply_checked_state(left_q, right_q, left_hand_q, right_hand_q)
        if self.joint_demonstration is not None and (self.hand_collision_blocked or self.left_tableware_blocked):
            self.joint_demonstration.motion.emergency_hold(self.joint_q())

    def _apply_checked_state(self, left_q, right_q, left_hand_q, right_hand_q):
        """Shared collision rollback for Cartesian and direct-joint commands."""
        previous = (self._left_q.copy(), self._right_q.copy(),
                    self.left.hand_data.qpos.copy(), self.right.hand_data.qpos.copy())
        self._set_kinematic_state(left_q, right_q, left_hand_q, right_hand_q)
        if self.left_tableware is not None and (
                not np.isfinite(self.left_tableware_clearance)
                or not np.array_equal(previous[0], left_q)
                or not np.array_equal(previous[2], left_hand_q)):
            from .stem_pinch import plate_clearance
            candidate = (left_q, right_q, left_hand_q, right_hand_q)
            for amount in (.5, 1.):
                self._set_kinematic_state(*[
                    old + amount * (new - old)
                    for old, new in zip(previous, candidate, strict=True)])
                gap = float('inf')
                for part, vertices in self.left_tableware_meshes:
                    pos, quat = self.visual_pose(part)
                    gap = min(gap, plate_clearance(
                        Rotation.from_quat(quat).apply(vertices) + pos, self.left_tableware))
                if gap < self.minimum_left_tableware_clearance:
                    self._set_kinematic_state(*previous)
                    self.left_tableware_blocked = True
                    return
                self.left_tableware_clearance = min(self.left_tableware_clearance, gap)
        if self.hand_clearance is not None:
            candidate = (left_q, right_q, left_hand_q, right_hand_q)
            distances = []
            # Sample the joint-space midpoint as well as the commanded endpoint.
            # This is not a continuous-collision or full-arm safety certificate.
            for amount in (0.5, 1.0):
                self._set_kinematic_state(*[
                    old + amount * (new - old)
                    for old, new in zip(previous, candidate, strict=True)
                ])
                distance = self.hand_clearance.distance(self.visual_pose)
                if distance < self.minimum_hand_clearance:
                    self._set_kinematic_state(*previous)
                    self.hand_collision_blocked = True
                    return
                distances.append(distance)
            self.interhand_distance = distances[-1]
            self.minimum_observed_interhand_distance = min(
                self.minimum_observed_interhand_distance, *distances
            )

    def joint_limits(self):
        bounds = []
        for kin in (self.left, self.right):
            hand = np.empty((20, 2), dtype=float)
            for joint_id in range(kin.hand.njnt):
                if not kin.hand.jnt_limited[joint_id]:
                    raise ValueError('Joint policy requires authored finite limits for every hand joint')
                hand[int(kin.hand.jnt_qposadr[joint_id])] = kin.hand.jnt_range[joint_id]
            arm = (np.stack((kin._left_lo, kin._left_hi), axis=1) if kin.side == 'left'
                   else np.stack((kin._right_lo, kin._right_hi), axis=1))
            bounds.extend((arm, hand))
        limits = np.concatenate(bounds)
        return limits[:, 0], limits[:, 1]

    def set_joint_targets(self, positions):
        """Absolute 54-joint positions via FK only, including individual fingers."""
        from .joint_space import JOINT_NAMES
        if self.joint_names() != JOINT_NAMES:
            raise ValueError('Runtime joint order differs from the 54D policy contract')
        values = np.asarray(positions, dtype=float)
        lo, hi = self.joint_limits()
        if values.shape != (54,) or not np.isfinite(values).all():
            raise ValueError('Joint target must be a finite 54-vector')
        if np.any(values < lo - 1e-6) or np.any(values > hi + 1e-6):
            raise ValueError('Joint target exceeds authored joint limits')
        if self.hand_collision_blocked or self.left_tableware_blocked:
            return
        values = np.clip(values, lo, hi)
        self._apply_checked_state(values[:7], values[27:34], values[7:27], values[34:])
        # Read-only closure estimates keep existing task/contact evidence usable.
        # They never generate or modify a finger target in joint policy mode.
        for side in ('left', 'right'):
            kin = getattr(self, side)
            q = kin.hand_data.qpos
            opened, closed = getattr(self, side + '_open_q'), getattr(self, side + '_closed_q')
            delta = closed - opened
            grip = np.dot(q - opened, delta) / max(float(np.dot(delta, delta)), 1e-12)
            setattr(self, side + '_grip', float(np.clip(grip, 0., 1.)))
            fingers = self.right_force_fingers if side == 'right' else ('thumb', 'index', 'middle')
            amounts = []
            for finger in fingers:
                indices = [index for name, index in kin.canonical_qadr.items() if name.startswith(finger)]
                d = delta[indices]
                amount = np.dot(q[indices] - opened[indices], d) / max(float(np.dot(d, d)), 1e-12)
                amounts.append(float(np.clip(amount, 0., 1.15)))
            setattr(self, side + '_force_closure', np.asarray(amounts))

    def collision_poses(self) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        return {
            part.name: (
                self.left if part.side == "left" else self.right
            ).hand_geom_pose(part.source_id)
            for part in self.collision_parts
        }

    def tactile_centers(self, side: str) -> dict[str, np.ndarray]:
        if side == "left":
            return self.left.tactile_centers()
        if side == "right":
            return self.right.tactile_centers()
        raise ValueError("side must be 'left' or 'right'")

    def grasp_center(self, side: str) -> np.ndarray:
        centers = self.tactile_centers(side)
        return 0.5 * (
            centers["thumb"]
            + np.mean([centers[finger] for finger in ("index", "middle")], axis=0)
        )

    def nominal_grasp_center(self, side: str) -> np.ndarray:
        left_tcp, right_tcp = self.tcp_poses()
        if side == "left":
            return left_tcp[:3] + Rotation.from_quat(left_tcp[3:]).apply(
                self._left_grasp_center_local
            )
        if side == "right":
            return right_tcp[:3] + Rotation.from_quat(right_tcp[3:]).apply(
                self._right_grasp_center_local
            )
        raise ValueError("side must be 'left' or 'right'")

    def tcp_poses(self) -> tuple[np.ndarray, np.ndarray]:
        return self.left.root_pose(), self.right.root_pose()

    def arm_q(self) -> tuple[np.ndarray, np.ndarray]:
        return self._left_q.copy(), self._right_q.copy()

    def joint_names(self) -> tuple[str, ...]:
        """Return the dataset order for both FR3 arms and Wuji2 hands."""

        left_hand_names = tuple(
            name
            for name, _qadr in sorted(
                self.left.canonical_qadr.items(), key=lambda item: item[1]
            )
        )
        right_hand_names = tuple(
            name
            for name, _qadr in sorted(
                self.right.canonical_qadr.items(), key=lambda item: item[1]
            )
        )
        return (
            *(f"left_fr3/{name}" for name in self.left.left_joint_names),
            *(f"left_wuji2/{name}" for name in left_hand_names),
            *(f"right_fr3/{name}" for name in self.right.right_joint_names),
            *(f"right_wuji2/{name}" for name in right_hand_names),
        )

    def joint_q(self) -> np.ndarray:
        """Return 54 positions in :meth:`joint_names` order."""

        return np.concatenate(
            (
                self._left_q,
                np.asarray(self.left.hand_data.qpos, dtype=np.float64),
                self._right_q,
                np.asarray(self.right.hand_data.qpos, dtype=np.float64),
            )
        ).astype(np.float32)

    def visual_pose(self, part: VisualPart) -> tuple[np.ndarray, np.ndarray]:
        kin = self.right if part.name.startswith("robot/right_wuji2/") else self.left
        position, quaternion = kin.visual_pose(part)
        return position.astype(np.float32), quaternion.astype(np.float32)


__all__ = ["DualWuji2PickRobot"]
