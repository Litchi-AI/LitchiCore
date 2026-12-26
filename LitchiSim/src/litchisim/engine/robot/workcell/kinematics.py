"""Source workcell joint profiles, kinematics and collision geometry."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

from litchisim.engine.backend import host_mjcf as mjcf

LEFT_ARM_ROS_NAMES = tuple(f"left_fr3_joint{index}" for index in range(1, 8))
RIGHT_ARM_ROS_NAMES = tuple(f"right_fr3_joint{index}" for index in range(1, 8))
PERSPECTIVE_CAMERA_PATH = "/OmniverseKit_Persp"
ROBOT_CAMERA_PATH = (
    "/World/left_fr3/fr3/fr3_link0/camera_color_optical_frame/color_camera"
)

SHARPA_JOINT_SUFFIXES = (
    "index_MCP_FE",
    "middle_MCP_FE",
    "pinky_CMC",
    "ring_MCP_FE",
    "thumb_CMC_FE",
    "index_MCP_AA",
    "middle_MCP_AA",
    "pinky_MCP_FE",
    "ring_MCP_AA",
    "thumb_CMC_AA",
    "index_PIP",
    "middle_PIP",
    "pinky_MCP_AA",
    "ring_PIP",
    "thumb_MCP_FE",
    "index_DIP",
    "middle_DIP",
    "pinky_PIP",
    "ring_DIP",
    "thumb_MCP_AA",
    "pinky_DIP",
    "thumb_IP",
)
SHARPA_JOINT_NAMES = tuple(f"left_{name}" for name in SHARPA_JOINT_SUFFIXES)

SHARPA_SDK_ORDER = (
    "left_thumb_CMC_FE",
    "left_thumb_CMC_AA",
    "left_thumb_MCP_FE",
    "left_thumb_MCP_AA",
    "left_thumb_IP",
    "left_index_MCP_AA",
    "left_index_MCP_FE",
    "left_index_PIP",
    "left_index_DIP",
    "left_middle_MCP_AA",
    "left_middle_MCP_FE",
    "left_middle_PIP",
    "left_middle_DIP",
    "left_ring_MCP_AA",
    "left_ring_MCP_FE",
    "left_ring_PIP",
    "left_ring_DIP",
    "left_pinky_CMC",
    "left_pinky_MCP_AA",
    "left_pinky_MCP_FE",
    "left_pinky_PIP",
    "left_pinky_DIP",
)

_OPEN = {name: 0.0 for name in SHARPA_JOINT_SUFFIXES}
_OPEN["thumb_CMC_FE"] = 0.20

_SLICE_READY = dict(_OPEN)
_SLICE_READY.update(
    {
        "index_MCP_FE": 0.30,
        "index_PIP": 0.20,
        "index_DIP": 0.10,
        "middle_MCP_FE": 0.15,
        "middle_PIP": 0.22,
        "middle_DIP": 0.12,
        "pinky_CMC": 0.08,
        "pinky_MCP_FE": 0.30,
        "pinky_PIP": 0.40,
        "pinky_DIP": 0.25,
        "ring_MCP_FE": 0.30,
        "ring_PIP": 0.40,
        "ring_DIP": 0.25,
        "thumb_CMC_FE": 1.50,
        "thumb_CMC_AA": -0.30,
        "thumb_MCP_FE": 0.50,
        "thumb_MCP_AA": 0.00,
        "thumb_IP": 0.20,
    }
)

_SLICE_GRASP = dict(_SLICE_READY)
_SLICE_GRASP.update(
    {
        "index_MCP_FE": 0.80,
        "index_PIP": 0.50,
        "index_DIP": 0.28,
        "middle_MCP_FE": 0.70,
        "middle_PIP": 0.65,
        "middle_DIP": 0.40,
        "ring_MCP_FE": 0.65,
        "ring_PIP": 0.70,
        "ring_DIP": 0.45,
        "pinky_CMC": 0.15,
        "pinky_MCP_FE": 0.60,
        "pinky_PIP": 0.75,
        "pinky_DIP": 0.50,
    }
)


def _tuple(profile: dict[str, float]) -> tuple[float, ...]:
    return tuple(profile[name] for name in SHARPA_JOINT_SUFFIXES)


SHARPA_OPEN = _tuple(_OPEN)
SHARPA_SLICE_READY = _tuple(_SLICE_READY)
SHARPA_SLICE_GRASP = _tuple(_SLICE_GRASP)
SHARPA_SLICE_HALF = tuple(
    0.5 * (opened + closed)
    for opened, closed in zip(
        SHARPA_SLICE_READY, SHARPA_SLICE_GRASP, strict=True
    )
)

SHARPA_PROFILES = {
    "OPEN": SHARPA_OPEN,
    "PREGRASP": SHARPA_OPEN,
    "SLICE_PREGRASP": SHARPA_SLICE_READY,
    "SLICE_READY": SHARPA_SLICE_READY,
    "SLICE_HALF": SHARPA_SLICE_HALF,
    "SLICE_GRASP": SHARPA_SLICE_GRASP,
    "SLICE_HOLD": SHARPA_SLICE_GRASP,
    "RELEASE": SHARPA_OPEN,
}


def profile_by_joint_name(profile: str) -> dict[str, float]:
    """Return one profile keyed by the official Sharpa joint names."""

    values = SHARPA_PROFILES[profile.strip().upper()]
    return dict(zip(SHARPA_JOINT_NAMES, values, strict=True))


_QZ_PI = Rotation.from_rotvec((0.0, 0.0, np.pi))
_C_MC_OFFSET = np.asarray((0.0, 0.0, 0.0295), dtype=np.float64)
_TCP_OFFSET = np.asarray((0.0, 0.0, 0.04), dtype=np.float64)
TACTILE_FINGERS = ("thumb", "index", "middle", "ring", "pinky")


def _rotation_to_xyzw(rotation: Rotation) -> np.ndarray:
    return rotation.as_quat()


def _xyzw_to_rotation(quaternion: np.ndarray) -> Rotation:
    return Rotation.from_quat(np.asarray(quaternion))


def _color3(value: Any) -> np.ndarray:
    color = np.asarray(value, dtype=np.float32).reshape(-1)
    if color.size < 3:
        color = np.asarray((0.72, 0.74, 0.78), dtype=np.float32)
    color = color[:3]
    if float(np.max(color)) > 1.0:
        color = color / 255.0
    return color


@dataclass(frozen=True)
class VisualPart:
    name: str
    vertices: np.ndarray
    faces: np.ndarray
    vertex_colors: np.ndarray
    source: str
    source_id: int


@dataclass(frozen=True)
class HandCollisionPart:
    """One authored Sharpa collision geom in its own moving frame."""

    name: str
    vertices: np.ndarray
    faces: np.ndarray
    source_id: int


class Fr3SharpaKinematics:
    """Source-scene dual-FR3 FK plus the separately mounted Sharpa hand."""

    def __init__(self, cfg: dict):
        carrier_path = Path(str(cfg["carrier_mjcf"])).expanduser().resolve()
        hand_path = Path(str(cfg["sharpa_mjcf"])).expanduser().resolve()
        self.carrier_path = carrier_path
        self.hand_path = hand_path
        self.carrier = mujoco.MjModel.from_xml_path(str(carrier_path))
        self.carrier_data = mujoco.MjData(self.carrier)
        self.hand = mujoco.MjModel.from_xml_path(str(hand_path))
        self.hand_data = mujoco.MjData(self.hand)

        self._configure_source_mounts(cfg)
        self.left_joint_names = tuple(
            f"left_fr3v2_joint{index}" for index in range(1, 8)
        )
        self.right_joint_names = tuple(
            f"right_fr3v2_joint{index}" for index in range(1, 8)
        )
        self._left_joints = self._joint_ids(self.carrier, self.left_joint_names)
        self._right_joints = self._joint_ids(self.carrier, self.right_joint_names)
        self._left_qadr = self.carrier.jnt_qposadr[self._left_joints].astype(int)
        self._right_qadr = self.carrier.jnt_qposadr[self._right_joints].astype(int)
        self._left_dadr = self.carrier.jnt_dofadr[self._left_joints].astype(int)
        self._right_dadr = self.carrier.jnt_dofadr[self._right_joints].astype(int)
        self._left_lo = self.carrier.jnt_range[self._left_joints, 0].copy()
        self._left_hi = self.carrier.jnt_range[self._left_joints, 1].copy()
        self._right_lo = self.carrier.jnt_range[self._right_joints, 0].copy()
        self._right_hi = self.carrier.jnt_range[self._right_joints, 1].copy()
        self.left_link8_id = self._body_id(self.carrier, "left_fr3v2_link8")
        self.right_link8_id = self._body_id(self.carrier, "right_fr3v2_link8")

        default = np.asarray(
            cfg.get("default_arm_q", (0.0, -0.48, 0.0, -2.55, 0.0, 2.75, 0.78)),
            dtype=np.float64,
        )
        if default.shape != (7,):
            raise ValueError("robot.default_arm_q must contain seven positions")
        self.default_left_q = np.clip(default, self._left_lo, self._left_hi)
        self.default_right_q = np.clip(default, self._right_lo, self._right_hi)

        self._hand_qadr = {
            mujoco.mj_id2name(self.hand, mujoco.mjtObj.mjOBJ_JOINT, joint_id): int(
                self.hand.jnt_qposadr[joint_id]
            )
            for joint_id in range(self.hand.njnt)
        }
        self._hand_root_pos = np.zeros(3, dtype=np.float64)
        self._hand_root_rotation = Rotation.identity()
        self._source_camera_cfg = dict(cfg.get("source_camera", {}) or {})

        # Use the authored MJCF collision geoms themselves.  The standalone
        # tactileSensor_*.obj assets use a different local-axis convention and
        # cannot be attached at the elastomer geom poses without producing a
        # centimetre-scale visual/contact mismatch.
        self.tactile_parts = self._make_tactile_collision_parts()
        self._tactile_centers = {
            finger: np.asarray(part.vertices, dtype=np.float64).mean(axis=0)
            for finger, part in self.tactile_parts.items()
        }
        self.set_arm_q(self.default_left_q, self.default_right_q)
        self.set_hand_profile("OPEN")
        self.sync_hand_to_arm()

        visual_dir = Path(str(cfg["fr3_visual_mesh_dir"])).expanduser().resolve()
        self.collision_parts = self._make_hand_collision_parts()
        self.visual_parts = self._make_visual_parts(visual_dir)

    @staticmethod
    def _joint_ids(model, names: tuple[str, ...]) -> np.ndarray:
        ids = np.asarray(
            [
                mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
                for name in names
            ],
            dtype=int,
        )
        missing = [name for name, value in zip(names, ids, strict=True) if value < 0]
        if missing:
            raise ValueError(f"kinematic model is missing joints: {missing}")
        return ids

    @staticmethod
    def _body_id(model, name: str) -> int:
        body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        if body_id < 0:
            raise ValueError(f"kinematic model is missing body {name!r}")
        return int(body_id)

    def _configure_source_mounts(self, cfg: dict) -> None:
        mounts = cfg.get("source_mounts", {}) or {}
        for name in ("base_link", "left_base", "right_base"):
            entry = mounts.get(name)
            if entry is None:
                continue
            body_id = self._body_id(self.carrier, name)
            self.carrier.body_pos[body_id] = np.asarray(entry["pos"], dtype=np.float64)
            quaternion = np.asarray(
                entry.get("quat_xyzw", (0.0, 0.0, 0.0, 1.0)), dtype=np.float64
            )
            quaternion /= np.linalg.norm(quaternion)
            self.carrier.body_quat[body_id] = quaternion[[3, 0, 1, 2]]

    def profile_q(self, profile: str) -> np.ndarray:
        values = profile_by_joint_name(profile)
        q = np.zeros(self.hand.nq, dtype=np.float64)
        for name, value in values.items():
            try:
                q[self._hand_qadr[name]] = value
            except KeyError as exc:
                raise ValueError(f"official Sharpa model is missing {name!r}") from exc
        for joint_id in range(self.hand.njnt):
            qadr = int(self.hand.jnt_qposadr[joint_id])
            if self.hand.jnt_limited[joint_id]:
                q[qadr] = np.clip(
                    q[qadr],
                    self.hand.jnt_range[joint_id, 0],
                    self.hand.jnt_range[joint_id, 1],
                )
        return q

    def set_hand_profile(self, profile: str) -> None:
        self.set_hand_q(self.profile_q(profile))

    def set_hand_q(self, q: np.ndarray) -> None:
        values = np.asarray(q, dtype=np.float64)
        if values.shape != (self.hand.nq,):
            raise ValueError(f"Sharpa q must have shape {(self.hand.nq,)}, got {values.shape}")
        self.hand_data.qpos[:] = values
        mjcf.kinematics(self.hand, self.hand_data)

    def hand_q(self) -> np.ndarray:
        return np.asarray(self.hand_data.qpos, dtype=np.float64).copy()

    def set_arm_q(self, left_q: np.ndarray, right_q: np.ndarray) -> None:
        left = np.clip(np.asarray(left_q, dtype=np.float64), self._left_lo, self._left_hi)
        right = np.clip(
            np.asarray(right_q, dtype=np.float64), self._right_lo, self._right_hi
        )
        if left.shape != (7,) or right.shape != (7,):
            raise ValueError("FR3 arm commands must each have seven positions")
        self.carrier_data.qpos[self._left_qadr] = left
        self.carrier_data.qpos[self._right_qadr] = right
        mjcf.kinematics(self.carrier, self.carrier_data)

    def left_q(self) -> np.ndarray:
        return self.carrier_data.qpos[self._left_qadr].copy()

    def right_q(self) -> np.ndarray:
        return self.carrier_data.qpos[self._right_qadr].copy()

    def source_robot_camera_pose(self) -> tuple[np.ndarray, np.ndarray]:
        """Return the authored Gemini color-camera world pose.

        The source camera is fixed to left FR3 link0 rather than an arm link,
        but composing it through carrier FK keeps the calibration valid if the
        source mount is changed.
        """

        cfg = self._source_camera_cfg
        if not cfg:
            raise ValueError("robot.source_camera is required")
        parent_id = self._body_id(
            self.carrier, str(cfg.get("parent_body", "left_fr3v2_link0"))
        )
        parent_rotation = Rotation.from_matrix(
            self.carrier_data.xmat[parent_id].reshape(3, 3)
        )
        frame_rotation = _xyzw_to_rotation(
            np.asarray(cfg["frame_quat_xyzw"], dtype=np.float64)
        )
        optical_rotation = _xyzw_to_rotation(
            np.asarray(cfg["optical_quat_xyzw"], dtype=np.float64)
        )
        position = self.carrier_data.xpos[parent_id] + parent_rotation.apply(
            np.asarray(cfg["frame_pos"], dtype=np.float64)
        )
        rotation = parent_rotation * frame_rotation * optical_rotation
        return position, _rotation_to_xyzw(rotation)

    def clipped_right_q(self, values: np.ndarray) -> np.ndarray:
        """Clamp one source-compatible right-arm command to its joint limits."""

        command = np.asarray(values, dtype=np.float64)
        if command.shape != (7,):
            raise ValueError("right FR3 command must contain seven positions")
        return np.clip(command, self._right_lo, self._right_hi)

    def sync_hand_to_arm(self) -> None:
        link_rotation = Rotation.from_matrix(
            self.carrier_data.xmat[self.left_link8_id].reshape(3, 3)
        )
        self._hand_root_pos = self.carrier_data.xpos[self.left_link8_id].copy()
        self._hand_root_rotation = link_rotation * _QZ_PI

    def sync_hand_to_right_arm(self) -> None:
        """Attach this hand model to the source carrier's right FR3 flange.

        The vendored official asset is the left Wave model.  Lemon-cutting
        uses a second instance on the right flange because Sharpa's matching
        right-hand MJCF is not present in the local asset bundle; geometry,
        joint limits, elastomers, and tactile frames remain the official Wave
        definitions.
        """

        link_rotation = Rotation.from_matrix(
            self.carrier_data.xmat[self.right_link8_id].reshape(3, 3)
        )
        self._hand_root_pos = self.carrier_data.xpos[self.right_link8_id].copy()
        self._hand_root_rotation = link_rotation * _QZ_PI

    def left_tcp_pose(self) -> np.ndarray:
        pose = np.empty(7, dtype=np.float64)
        pose[:3] = self._hand_root_pos + self._hand_root_rotation.apply(
            _C_MC_OFFSET + _TCP_OFFSET
        )
        pose[3:] = _rotation_to_xyzw(self._hand_root_rotation)
        return pose

    def right_tcp_pose(self) -> np.ndarray:
        """Return the TCP pose for a hand synced to the right FR3 flange."""

        return self.left_tcp_pose()

    def solve_left_tcp(
        self,
        tcp_pose: np.ndarray,
        seed_q: np.ndarray,
        *,
        max_iterations: int = 900,
        position_tolerance: float = 2.0e-5,
        orientation_tolerance: float = 2.0e-4,
    ) -> np.ndarray:
        """Damped-least-squares IK for the source-scene left FR3 mount."""

        return self._solve_tcp(
            tcp_pose, seed_q, self._left_qadr, self._left_dadr, self._left_lo,
            self._left_hi, self.left_link8_id, max_iterations, position_tolerance,
            orientation_tolerance, "left",
        )

    def solve_right_tcp(
        self,
        tcp_pose: np.ndarray,
        seed_q: np.ndarray,
        *,
        max_iterations: int = 900,
        position_tolerance: float = 2.0e-5,
        orientation_tolerance: float = 2.0e-4,
    ) -> np.ndarray:
        """Damped-least-squares IK for the source-scene right FR3 mount."""

        return self._solve_tcp(
            tcp_pose, seed_q, self._right_qadr, self._right_dadr, self._right_lo,
            self._right_hi, self.right_link8_id, max_iterations, position_tolerance,
            orientation_tolerance, "right",
        )

    def _solve_tcp(
        self, tcp_pose, seed_q, qadr, dadr, lo, hi, link8_id,
        max_iterations, position_tolerance, orientation_tolerance, side,
    ) -> np.ndarray:
        pose = np.asarray(tcp_pose, dtype=np.float64)
        hand_rotation = _xyzw_to_rotation(pose[3:])
        # The source fixed joint connects FR3 link8 to the Sharpa flange.  Its
        # controlled C_MC body is 29.5 mm above that flange and the exposed
        # TCP is another 40 mm above C_MC.  The official hand MJCF keeps its
        # root at the flange even though that root body is named C_MC.
        target_position = pose[:3] - hand_rotation.apply(
            _C_MC_OFFSET + _TCP_OFFSET
        )
        target_rotation = hand_rotation * _QZ_PI
        self.carrier_data.qpos[qadr] = np.clip(
            np.asarray(seed_q, dtype=np.float64), lo, hi
        )

        position_error = np.full(3, np.inf)
        rotation_error = np.full(3, np.inf)
        for _ in range(max_iterations):
            mjcf.kinematics(self.carrier, self.carrier_data)
            current_rotation = Rotation.from_matrix(
                self.carrier_data.xmat[link8_id].reshape(3, 3)
            )
            position_error = (
                target_position - self.carrier_data.xpos[link8_id]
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
                link8_id,
            )
            jacobian = np.concatenate(
                (
                    jacobian_pos[:, dadr],
                    jacobian_rot[:, dadr],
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
            self.carrier_data.qpos[qadr] = np.clip(
                self.carrier_data.qpos[qadr] + 0.55 * delta,
                lo + 0.002,
                hi - 0.002,
            )

        if np.linalg.norm(position_error) > 0.015 or np.linalg.norm(rotation_error) > 0.08:
            raise RuntimeError(
                f"{side} FR3 IK did not reach the source tolerance: "
                f"position_error={np.linalg.norm(position_error):.5f}, "
                f"orientation_error={np.linalg.norm(rotation_error):.5f}"
            )
        return self.carrier_data.qpos[qadr].copy()

    def set_hand_root_from_tcp(self, tcp_pose: np.ndarray) -> None:
        pose = np.asarray(tcp_pose, dtype=np.float64)
        self._hand_root_rotation = _xyzw_to_rotation(pose[3:])
        self._hand_root_pos = pose[:3] - self._hand_root_rotation.apply(
            _C_MC_OFFSET + _TCP_OFFSET
        )

    def closed_pinch_correction(
        self,
        tcp_pose: np.ndarray,
        lemon_position: np.ndarray,
        *,
        hand_q: np.ndarray | None = None,
    ) -> np.ndarray:
        """Align the Newton tactile meshes' thumb-index midpoint to the slice."""

        saved_q = self.hand_q()
        saved_position = self._hand_root_pos.copy()
        saved_rotation = self._hand_root_rotation
        self.set_hand_root_from_tcp(tcp_pose)
        if hand_q is None:
            self.set_hand_profile("SLICE_GRASP")
        else:
            self.set_hand_q(hand_q)
        centers = self.tactile_centers()
        midpoint = 0.5 * (centers["thumb"] + centers["index"])
        correction = np.asarray(lemon_position, dtype=np.float64) - midpoint
        self._hand_root_pos = saved_position
        self._hand_root_rotation = saved_rotation
        self.set_hand_q(saved_q)
        return correction

    def tactile_poses(self) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        return {
            finger: self._hand_geom_pose(part.source_id)
            for finger, part in self.tactile_parts.items()
        }

    def tactile_centers(self) -> dict[str, np.ndarray]:
        return {
            finger: position
            + _xyzw_to_rotation(quaternion).apply(self._tactile_centers[finger])
            for finger, (position, quaternion) in self.tactile_poses().items()
        }

    def _hand_geom_pose(self, geom_id: int) -> tuple[np.ndarray, np.ndarray]:
        return self.hand_geom_pose(geom_id)

    def hand_geom_pose(
        self,
        geom_id: int,
        *,
        mirror_y: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return one hand geom pose, optionally mirrored into right chirality."""

        local_position = np.asarray(self.hand_data.geom_xpos[geom_id], dtype=np.float64)
        local_matrix = self.hand_data.geom_xmat[geom_id].reshape(3, 3)
        if mirror_y:
            reflection = np.diag((1.0, -1.0, 1.0))
            local_position = reflection @ local_position
            local_matrix = reflection @ local_matrix @ reflection
        local_rotation = Rotation.from_matrix(
            local_matrix
        )
        position = self._hand_root_pos + self._hand_root_rotation.apply(
            local_position
        )
        rotation = self._hand_root_rotation * local_rotation
        return np.asarray(position, dtype=np.float64), _rotation_to_xyzw(rotation)

    def hand_collision_poses(self) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        return {
            part.name: self._hand_geom_pose(part.source_id)
            for part in self.collision_parts
        }

    @staticmethod
    def _compiled_mesh(model, mesh_id: int) -> tuple[np.ndarray, np.ndarray]:
        vertex_start = int(model.mesh_vertadr[mesh_id])
        vertex_count = int(model.mesh_vertnum[mesh_id])
        face_start = int(model.mesh_faceadr[mesh_id])
        face_count = int(model.mesh_facenum[mesh_id])
        return (
            np.asarray(
                model.mesh_vert[vertex_start : vertex_start + vertex_count],
                dtype=np.float32,
            ).copy(),
            np.asarray(
                model.mesh_face[face_start : face_start + face_count],
                dtype=np.int32,
            ).copy(),
        )

    @staticmethod
    def _dae_link_mesh(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        scene = trimesh.load(path, force="scene", process=False)
        vertices: list[np.ndarray] = []
        faces: list[np.ndarray] = []
        colors: list[np.ndarray] = []
        offset = 0
        for node_name in scene.graph.nodes_geometry:
            transform, geometry_name = scene.graph[node_name]
            geometry = scene.geometry[geometry_name]
            local = (
                np.asarray(geometry.vertices, dtype=np.float64)
                @ np.asarray(transform[:3, :3], dtype=np.float64).T
                + np.asarray(transform[:3, 3], dtype=np.float64)
            ).astype(np.float32)
            face = np.asarray(geometry.faces, dtype=np.int32)
            material = getattr(geometry.visual, "material", None)
            color = _color3(getattr(material, "main_color", (184, 189, 198, 255)))
            vertices.append(local)
            faces.append(face + offset)
            colors.append(np.repeat(color[None, :], len(local), axis=0))
            offset += len(local)
        return np.concatenate(vertices), np.concatenate(faces), np.concatenate(colors)

    def _make_visual_parts(self, visual_dir: Path) -> list[VisualPart]:
        parts: list[VisualPart] = []

        # The complete pedestal/hood comes from the repository's source carrier.
        for geom_id in range(self.carrier.ngeom):
            body_id = int(self.carrier.geom_bodyid[geom_id])
            body_name = mujoco.mj_id2name(
                self.carrier, mujoco.mjtObj.mjOBJ_BODY, body_id
            )
            if body_name != "base_link":
                continue
            if int(self.carrier.geom_type[geom_id]) != int(mujoco.mjtGeom.mjGEOM_MESH):
                continue
            vertices, faces = self._compiled_mesh(
                self.carrier, int(self.carrier.geom_dataid[geom_id])
            )
            color = _color3(self.carrier.geom_rgba[geom_id, :3])
            parts.append(
                VisualPart(
                    name="robot/dual_arm_base",
                    vertices=vertices,
                    faces=faces,
                    vertex_colors=np.repeat(color[None, :], len(vertices), axis=0),
                    source="carrier_geom",
                    source_id=geom_id,
                )
            )
            break

        for side in ("left", "right"):
            for link_index in range(8):
                body_name = f"{side}_fr3v2_link{link_index}"
                body_id = self._body_id(self.carrier, body_name)
                vertices, faces, colors = self._dae_link_mesh(
                    visual_dir / f"link{link_index}.dae"
                )
                parts.append(
                    VisualPart(
                        name=f"robot/{side}_fr3/link{link_index}",
                        vertices=vertices,
                        faces=faces,
                        vertex_colors=colors,
                        source="carrier_body",
                        source_id=body_id,
                    )
                )

        for geom_id in range(self.hand.ngeom):
            if (
                int(self.hand.geom_group[geom_id]) >= 3
                or float(self.hand.geom_rgba[geom_id, 3]) <= 0.0
                or int(self.hand.geom_type[geom_id]) != int(mujoco.mjtGeom.mjGEOM_MESH)
            ):
                continue
            vertices, faces = self._compiled_mesh(
                self.hand, int(self.hand.geom_dataid[geom_id])
            )
            color = _color3(self.hand.geom_rgba[geom_id, :3])
            geom_name = mujoco.mj_id2name(
                self.hand, mujoco.mjtObj.mjOBJ_GEOM, geom_id
            ) or f"geom_{geom_id:03d}"
            parts.append(
                VisualPart(
                    name=f"robot/left_sharpa/{geom_name}_{geom_id:03d}",
                    vertices=vertices,
                    faces=faces,
                    vertex_colors=np.repeat(color[None, :], len(vertices), axis=0),
                    source="hand_geom",
                    source_id=geom_id,
                )
            )
        return parts

    def _make_hand_collision_parts(self) -> list[HandCollisionPart]:
        parts: list[HandCollisionPart] = []
        tactile_names = {f"left_{finger}_elastomer" for finger in TACTILE_FINGERS}
        for geom_id in range(self.hand.ngeom):
            if (
                int(self.hand.geom_group[geom_id]) < 3
                or int(self.hand.geom_type[geom_id])
                != int(mujoco.mjtGeom.mjGEOM_MESH)
            ):
                continue
            geom_name = mujoco.mj_id2name(
                self.hand, mujoco.mjtObj.mjOBJ_GEOM, geom_id
            ) or f"geom_{geom_id:03d}"
            # Tactile patches are separate bodies with contact sensors; avoid
            # adding their identical official mesh a second time here.
            if geom_name in tactile_names:
                continue
            # The slice can only reach the five distal phalanges in this
            # calibrated approach.  Proximal/palm colliders remain visible but
            # are omitted from the solve so kinematic free bodies that can
            # never contact do not inflate MuJoCo's dense system.
            if not geom_name.endswith("_DP"):
                continue
            vertices, faces = self._compiled_mesh(
                self.hand, int(self.hand.geom_dataid[geom_id])
            )
            parts.append(
                HandCollisionPart(
                    name=f"sharpa_collision_{geom_name}_{geom_id:03d}",
                    vertices=vertices,
                    faces=faces,
                    source_id=geom_id,
                )
            )
        return parts

    def _make_tactile_collision_parts(self) -> dict[str, HandCollisionPart]:
        """Load the exact authored collision mesh for each visible elastomer."""

        parts: dict[str, HandCollisionPart] = {}
        for finger in TACTILE_FINGERS:
            geom_name = f"left_{finger}_elastomer"
            geom_id = mujoco.mj_name2id(
                self.hand, mujoco.mjtObj.mjOBJ_GEOM, geom_name
            )
            if geom_id < 0:
                raise ValueError(f"official Sharpa model is missing {geom_name!r}")
            if int(self.hand.geom_type[geom_id]) != int(mujoco.mjtGeom.mjGEOM_MESH):
                raise ValueError(f"official Sharpa {geom_name!r} is not a mesh")
            vertices, faces = self._compiled_mesh(
                self.hand, int(self.hand.geom_dataid[geom_id])
            )
            parts[finger] = HandCollisionPart(
                name=f"sharpa_{finger}_patch",
                vertices=vertices,
                faces=faces,
                source_id=int(geom_id),
            )
        return parts

    def visual_pose(self, part: VisualPart) -> tuple[np.ndarray, np.ndarray]:
        if part.source == "carrier_body":
            position = self.carrier_data.xpos[part.source_id]
            rotation = Rotation.from_matrix(
                self.carrier_data.xmat[part.source_id].reshape(3, 3)
            )
        elif part.source == "carrier_geom":
            position = self.carrier_data.geom_xpos[part.source_id]
            rotation = Rotation.from_matrix(
                self.carrier_data.geom_xmat[part.source_id].reshape(3, 3)
            )
        elif part.source == "hand_geom":
            position = self._hand_root_pos + self._hand_root_rotation.apply(
                self.hand_data.geom_xpos[part.source_id]
            )
            rotation = self._hand_root_rotation * Rotation.from_matrix(
                self.hand_data.geom_xmat[part.source_id].reshape(3, 3)
            )
        else:  # pragma: no cover - VisualPart is only built internally.
            raise ValueError(f"unknown visual source {part.source!r}")
        return np.asarray(position, dtype=np.float32), _rotation_to_xyzw(rotation).astype(
            np.float32
        )
