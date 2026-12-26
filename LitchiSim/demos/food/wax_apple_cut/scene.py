"""Dual-FR3, dual-Sharpa cooperative wax-apple cutting."""

from __future__ import annotations

from dataclasses import dataclass
import math
import mujoco
from pathlib import Path
from typing import Any, Callable, Mapping

from loguru import logger
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
import trimesh

from litchisim.engine.robot.workcell.kinematics import TACTILE_FINGERS
from litchisim.engine.robot.workcell.motion import generate_target_poses, minimum_jerk
from litchisim.engine.runner import DemoSetup
from litchisim.engine.backend.custom.voxel_cut import WarpRigidCut, watertight_voxel_remesh
from litchisim.sensor import (
    MeshProximityTactileInput,
    MeshProximityTactileSensor,
)

from .dual_sharpa import DualFr3SharpaKinematics
from .contact import FruitContactWorld
from .device_control import Controller
from .device_observe import HandGeometry


_REPO_ROOT = Path(__file__).resolve().parents[3]


@dataclass(frozen=True)
class _CutAssets:
    closed_mesh: trimesh.Trimesh
    texture_points_local: np.ndarray | None
    texture_colors: np.ndarray | None


@dataclass(frozen=True)
class _BoardVisual:
    vertices: np.ndarray
    faces: np.ndarray
    normals: np.ndarray
    uvs: np.ndarray
    texture: np.ndarray


@dataclass(frozen=True)
class _DualArmMotion:
    default_left_q: np.ndarray
    default_right_q: np.ndarray
    support_left_q: np.ndarray
    support_overhead_q: np.ndarray
    support_pose: np.ndarray
    support_target: np.ndarray
    knife_approach_q: np.ndarray
    knife_overhead_q: np.ndarray
    knife_ready_q: np.ndarray
    knife_finish_q: np.ndarray
    open_hand_q: np.ndarray
    support_hand_q: np.ndarray
    knife_open_hand_q: np.ndarray
    knife_hand_q: np.ndarray
    knife_from_tcp: np.ndarray
    knife_handle_point_local: np.ndarray
    knife_tcp_quaternion_xyzw: np.ndarray
    knife_staging_center: np.ndarray
    knife_overhead_center: np.ndarray
    knife_ready_center: np.ndarray
    knife_finish_center: np.ndarray
    support_start: float
    support_reach: float
    support_close: float
    knife_start: float
    knife_staging: float
    knife_overhead: float
    knife_ready: float
    cut_start: float
    cut_finish: float
    clear_board: float

    @staticmethod
    def _blend(start: np.ndarray, end: np.ndarray, amount: float) -> np.ndarray:
        smooth = minimum_jerk(amount)
        return start + smooth * (end - start)

    @staticmethod
    def _amount(time_s: float, start: float, finish: float) -> float:
        if finish <= start:
            return 1.0
        return float(np.clip((time_s - start) / (finish - start), 0.0, 1.0))

    def sample(
        self, time_s: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, str]:
        left_q = self._blend(
            self.default_left_q,
            self.support_left_q,
            self._amount(time_s, self.support_start, self.support_reach),
        )
        overhead_time = self.support_reach - 0.45
        if time_s < overhead_time:
            left_q = self._blend(self.default_left_q, self.support_overhead_q,
                                 self._amount(time_s, self.support_start, overhead_time))
        else:
            left_q = self._blend(self.support_overhead_q, self.support_left_q,
                                 self._amount(time_s, overhead_time, self.support_reach))
        left_hand_q = self._blend(
            self.open_hand_q,
            self.support_hand_q,
            self._amount(time_s, self.support_reach, self.support_close),
        )
        right_hand_q = self._blend(
            self.open_hand_q,
            self.knife_hand_q,
            self._amount(time_s, 0.0, self.knife_start),
        )
        if time_s < self.knife_staging:
            right_q = self._blend(
                self.default_right_q,
                self.knife_approach_q,
                self._amount(time_s, self.knife_start, self.knife_staging),
            )
        elif time_s < self.knife_overhead:
            right_q = self._blend(
                self.knife_approach_q,
                self.knife_overhead_q,
                self._amount(time_s, self.knife_staging, self.knife_overhead),
            )
        elif time_s < self.knife_ready:
            right_q = self._blend(
                self.knife_overhead_q,
                self.knife_ready_q,
                self._amount(time_s, self.knife_overhead, self.knife_ready),
            )
        elif time_s < self.cut_start:
            right_q = self.knife_ready_q.copy()
        else:
            right_q = self._blend(
                self.knife_ready_q,
                self.knife_finish_q,
                self._amount(time_s, self.cut_start, self.cut_finish),
            )

        if time_s < self.support_start:
            phase = "open"
        elif time_s < self.support_reach:
            phase = "support_approach"
        elif time_s < self.support_close:
            phase = "support_close"
        elif time_s < self.cut_start:
            phase = "knife_approach"
        elif time_s < self.cut_finish:
            phase = "cooperative_cut"
        else:
            phase = "hold"
        return left_q, right_q, left_hand_q, right_hand_q, phase

    def tcp_pose_for_knife_center(self, knife_center: np.ndarray) -> np.ndarray:
        rotation = Rotation.from_quat(self.knife_tcp_quaternion_xyzw)
        tcp_position = np.asarray(knife_center, dtype=np.float64) - rotation.apply(
            self.knife_from_tcp[:3, 3]
        )
        return np.r_[tcp_position, self.knife_tcp_quaternion_xyzw]

    def scripted_knife_center(self, time_s: float) -> np.ndarray:
        lift_start = self.knife_staging - 0.70
        clear_time = self.knife_staging + 0.55
        lifted = self.knife_staging_center + np.array([0., 0., 0.070])
        outside = np.r_[self.knife_overhead_center[:2], lifted[2]]
        if time_s < lift_start:
            return self.knife_staging_center.copy()
        if time_s < self.knife_staging:
            return self._blend(self.knife_staging_center, lifted, self._amount(time_s, lift_start, self.knife_staging))
        if time_s < clear_time:
            return self._blend(lifted, outside,self._amount(time_s,self.knife_staging,clear_time))
        if time_s < self.knife_overhead:
            return self._blend(
                outside,
                self.knife_overhead_center,
                self._amount(time_s, clear_time, self.knife_overhead),
            )
        # Clear the inner-table cradle along Y before bringing the long
        # handle back across its X position. A diagonal transfer hit its guide.
        y_ready_time = self.knife_ready - 0.50
        y_ready = np.r_[self.knife_overhead_center[0], self.knife_ready_center[1:]]
        if time_s < y_ready_time:
            return self._blend(self.knife_overhead_center, y_ready,
                self._amount(time_s, self.knife_overhead, y_ready_time))
        if time_s < self.knife_ready:
            return self._blend(y_ready, self.knife_ready_center,
                self._amount(time_s, y_ready_time, self.knife_ready))
        if time_s < self.cut_start:
            return self.knife_ready_center.copy()
        if self.clear_board > self.cut_finish and time_s > self.cut_finish:
            # Withdraw along the slot before moving sideways. This commands
            # the wrist controller, never the pose or velocity of either body.
            target = self.knife_ready_center + np.array([.053, 0., .014])
            lift = self._blend(self.knife_finish_center, self.knife_ready_center,
                               self._amount(time_s, self.cut_finish, self.clear_board))
            return self._blend(lift, target,
                               self._amount(time_s, self.clear_board, self.clear_board + .65))
        return self._blend(
            self.knife_ready_center,
            self.knife_finish_center,
            self._amount(time_s, self.cut_start, self.cut_finish),
        )


@dataclass(frozen=True)
class _BladeHandProximity:
    clearance: float
    penetration: float
    collision: bool
    part_name: str | None


@dataclass(frozen=True)
class WaxAppleTrainingTemplate:
    """Immutable geometry shared by every headless wax-apple RL world."""

    physics_dt: float
    body_field: np.ndarray
    dimensions: tuple[int, int, int]
    bounds_lower: np.ndarray
    voxel_size: float
    initial_inside_voxel_count: int
    initial_knife_position: np.ndarray
    finish_knife_z: float
    cutting_edge_offsets: np.ndarray
    workspace_lower: np.ndarray
    workspace_upper: np.ndarray
    kerf_radius: float
    sweep_samples: int
    connectivity_every: int
    min_component_voxels: int
    split_speed: float
    knife_front_parallel: float
    contact_count: float
    hand_box_positions: np.ndarray
    hand_box_rotations: np.ndarray
    hand_box_lower: np.ndarray
    hand_box_upper: np.ndarray
    hand_collision_spacing: float
    initial_hand_clearance: float


def _points_aabb_signed_distance(
    points: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
) -> np.ndarray:
    """Signed point distance to an AABB; negative values are inside."""

    points = np.asarray(points, dtype=np.float64)
    lower = np.asarray(lower, dtype=np.float64)
    upper = np.asarray(upper, dtype=np.float64)
    outside = np.maximum(np.maximum(lower - points, points - upper), 0.0)
    distance = np.linalg.norm(outside, axis=-1)
    inside = np.all((points >= lower) & (points <= upper), axis=-1)
    if np.any(inside):
        distance[inside] = -np.min(
            np.minimum(points[inside] - lower, upper - points[inside]), axis=-1
        )
    return distance


def _blade_left_hand_proximity(
    kin: DualFr3SharpaKinematics,
    previous_edge: np.ndarray,
    current_edge: np.ndarray,
    *,
    edge_radius: float,
    sample_spacing: float = 0.001,
) -> _BladeHandProximity:
    """Measure a swept blade capsule against every left-hand visual link.

    Each hand mesh is represented by its local oriented bounding box. This is
    deliberately conservative: an RL policy is penalized before a visible
    finger, joint, or palm mesh can be crossed, rather than only when one of the
    five tactile-center markers happens to touch the knife plane.
    """

    previous = np.asarray(previous_edge, dtype=np.float64)
    current = np.asarray(current_edge, dtype=np.float64)
    if previous.shape != (2, 3) or current.shape != (2, 3):
        raise ValueError("blade edges must have shape (2, 3)")
    edge_radius = float(edge_radius)
    sample_spacing = float(sample_spacing)
    if edge_radius < 0.0 or sample_spacing <= 0.0:
        raise ValueError("edge_radius must be non-negative and spacing positive")

    edge_length = max(
        float(np.linalg.norm(previous[1] - previous[0])),
        float(np.linalg.norm(current[1] - current[0])),
    )
    travel = max(
        float(np.linalg.norm(current[0] - previous[0])),
        float(np.linalg.norm(current[1] - previous[1])),
    )
    along_count = max(2, int(math.ceil(edge_length / sample_spacing)) + 1)
    sweep_count = max(2, int(math.ceil(travel / sample_spacing)) + 1)
    along = np.linspace(0.0, 1.0, along_count)[:, None]
    clouds = []
    for alpha in np.linspace(0.0, 1.0, sweep_count):
        edge = previous + alpha * (current - previous)
        clouds.append(edge[0] + along * (edge[1] - edge[0]))
    swept_points = np.concatenate(clouds, axis=0)

    minimum = math.inf
    nearest_name: str | None = None
    for part in kin.all_visual_parts:
        if "robot/left_sharpa/" not in part.name:
            continue
        position, quaternion = kin.visual_pose(part)
        transform = _pose_matrix(position, quaternion)
        local_points = trimesh.transform_points(
            swept_points, np.linalg.inv(transform)
        )
        vertices = np.asarray(part.vertices, dtype=np.float64)
        signed = _points_aabb_signed_distance(
            local_points, vertices.min(axis=0), vertices.max(axis=0)
        )
        candidate = float(np.min(signed)) - edge_radius
        if candidate < minimum:
            minimum = candidate
            nearest_name = part.name
    if not np.isfinite(minimum):
        raise RuntimeError("left Sharpa visual collision geometry is missing")
    return _BladeHandProximity(
        clearance=minimum,
        penetration=max(0.0, -minimum),
        collision=minimum <= 0.0,
        part_name=nearest_name,
    )


class WaxAppleCutSceneBackend:
    """Expose this exact Warp rigid-cut scene through the unified RL API."""

    num_envs = 1
    view_up = "z"

    def __init__(
        self,
        setup: DemoSetup,
        read_signals: Callable[[], Mapping[str, Any]],
        *,
        initial_velocity: np.ndarray,
        training_template: WaxAppleTrainingTemplate,
        device: str = "cpu",
    ) -> None:
        self.physics_dt = float(setup.dt)
        self.device = str(device)
        self._setup = setup
        self._read_signals = read_signals
        self._knife_velocity = np.asarray(
            initial_velocity, dtype=np.float32
        ).reshape(3).copy()
        self.training_template = training_template
        self._time = 0.0

    def set_knife_velocity(self, velocity: np.ndarray) -> None:
        value = np.asarray(velocity, dtype=np.float32)
        if value.shape != (3,) or not np.isfinite(value).all():
            raise ValueError("knife velocity must be a finite XYZ vector")
        self._knife_velocity[:] = value

    def step(self) -> None:
        self._setup.step(self._time, {"knife_v": self._knife_velocity.copy()})
        self._time += self.physics_dt

    def read_signals(self) -> Mapping[str, Any]:
        signals = {
            name: np.asarray(value).copy()
            for name, value in self._read_signals().items()
        }
        signals["knife_velocity"] = self._knife_velocity.copy()
        return signals

    def render(self, mode: str | None = None) -> None:
        del mode
        return None

    def register_frontend(self, frontend: Any) -> None:
        self._setup.register(frontend)

    def snapshot_frontend(self, frontend: Any, time_s: float) -> None:
        self._setup.snapshot(frontend, time_s)

    def verify(self) -> None:
        self._setup.verify()

    def close(self) -> None:
        return None


def _resolve(raw: str | Path, config_path: Path | None = None) -> Path:
    path = Path(raw).expanduser()
    if path.is_absolute():
        return path
    roots = [Path.cwd(), _REPO_ROOT]
    if config_path is not None:
        roots.insert(0, config_path.resolve().parent)
    for root in roots:
        candidate = (root / path).resolve()
        if candidate.exists():
            return candidate
    return (Path.cwd() / path).resolve()


def _scene_mesh(path: Path) -> trimesh.Trimesh:
    loaded = trimesh.load(path, process=False)
    mesh = loaded.to_mesh() if isinstance(loaded, trimesh.Scene) else loaded
    if not isinstance(mesh, trimesh.Trimesh) or len(mesh.faces) == 0:
        raise ValueError(f"asset contains no triangle mesh: {path}")
    return mesh


def _texture_rgba(mesh: trimesh.Trimesh, maximum: int) -> np.ndarray | None:
    material = getattr(mesh.visual, "material", None)
    image = getattr(material, "baseColorTexture", None)
    if image is None:
        image = getattr(material, "image", None)
    if image is None:
        return None
    image = image.convert("RGBA")
    maximum = max(2, int(maximum))
    if max(image.size) > maximum:
        scale = maximum / float(max(image.size))
        size = tuple(max(2, int(round(value * scale))) for value in image.size)
        image = image.resize(size, Image.Resampling.LANCZOS)
    return np.asarray(image, dtype=np.uint8).copy()


def _bake_texture_at_vertices(
    mesh: trimesh.Trimesh, maximum: int
) -> np.ndarray | None:
    uvs = getattr(mesh.visual, "uv", None)
    texture = _texture_rgba(mesh, maximum)
    if uvs is None or texture is None or len(uvs) != len(mesh.vertices):
        return None
    uv = np.asarray(uvs, dtype=np.float64)
    height, width = texture.shape[:2]
    x = np.clip(uv[:, 0], 0.0, 1.0) * (width - 1)
    y = (1.0 - np.clip(uv[:, 1], 0.0, 1.0)) * (height - 1)
    x0 = np.floor(x).astype(np.int32)
    y0 = np.floor(y).astype(np.int32)
    x1 = np.minimum(x0 + 1, width - 1)
    y1 = np.minimum(y0 + 1, height - 1)
    tx = (x - x0)[:, None]
    ty = (y - y0)[:, None]
    image = texture[..., :3].astype(np.float32) / 255.0
    top = (1.0 - tx) * image[y0, x0] + tx * image[y0, x1]
    bottom = (1.0 - tx) * image[y1, x0] + tx * image[y1, x1]
    return ((1.0 - ty) * top + ty * bottom).astype(np.float32)


def _prepare_cut_assets(cfg: dict, config_path: Path | None) -> _CutAssets:
    asset_cfg = cfg.get("assets", {}) or {}
    fruit_cfg = cfg.get("fruit", {}) or {}
    source = _scene_mesh(_resolve(asset_cfg["wax_apple"], config_path))
    source_center = np.asarray(source.bounds.mean(axis=0), dtype=np.float64)
    texture_colors = _bake_texture_at_vertices(
        source, int(asset_cfg.get("texture_maximum", 1024))
    )
    local_source = source.copy()
    local_source.apply_translation(-source_center)
    # The scan's broad calyx is +Z; stand the fruit on that end. Transform the
    # texture samples together with the surface so the skin stays registered.
    local_source.apply_transform(
        trimesh.transformations.euler_matrix(
            *np.radians(fruit_cfg.get("mesh_rotation_xyz_deg", (0, 0, 0)))
        )
    )
    closed = watertight_voxel_remesh(
        local_source,
        pitch=float(fruit_cfg.get("voxel_pitch", 0.0015)),
    )
    logger.info(
        "wax_apple_cut: source={} faces, closed={} faces",
        len(source.faces),
        len(closed.faces),
    )
    return _CutAssets(
        closed_mesh=closed,
        texture_points_local=(
            np.asarray(local_source.vertices, dtype=np.float32)
            if texture_colors is not None
            else None
        ),
        texture_colors=texture_colors,
    )


def _load_board_visual(mesh_path: Path, texture_path: Path) -> _BoardVisual:
    with np.load(mesh_path, allow_pickle=False) as data:
        vertices = np.ascontiguousarray(data["vertices"], dtype=np.float32)
        faces = np.ascontiguousarray(data["faces"], dtype=np.int32)
        normals = np.ascontiguousarray(data["normals"], dtype=np.float32)
        uvs = np.ascontiguousarray(data["uvs"], dtype=np.float32)
    with Image.open(texture_path) as image:
        texture = np.asarray(image.convert("RGBA"), dtype=np.uint8).copy()
    return _BoardVisual(vertices, faces, normals, uvs, texture)


def _local_visual_mesh(
    mesh: trimesh.Trimesh,
    *,
    scale: tuple[float, float, float],
    rotation_xyz_deg: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> trimesh.Trimesh:
    vertices = np.asarray(mesh.vertices, dtype=np.float64) * np.asarray(scale)
    vertices = Rotation.from_euler("xyz", rotation_xyz_deg, degrees=True).apply(vertices)
    vertices -= 0.5 * (vertices.min(axis=0) + vertices.max(axis=0))
    return trimesh.Trimesh(vertices=vertices, faces=mesh.faces, process=False)


def _ergonomic_knife_handle(mesh: trimesh.Trimesh, options: dict) -> trimesh.Trimesh:
    """Add a rounded grip to the thin source handle, shared by render/contact.

    The blade vertices and sharpened edge retain their authored coordinates.
    The sleeve runs across the four-finger row and tapers at both ends.
    """
    grip = options.get("grip_sleeve")
    if grip is None:
        return mesh
    radius = float(grip["radius"])
    center_z = float(grip["center_z"])
    sections = np.asarray(grip["sections_y_radius"], dtype=float)
    if radius <= 0 or sections.ndim != 2 or sections.shape[1] != 2:
        raise ValueError("knife grip sleeve requires a positive radius and Y/radius sections")
    if np.any(np.diff(sections[:, 0]) <= 0) or np.any(sections[:, 1] <= 0):
        raise ValueError("knife grip sections must increase along Y with positive radii")
    mesh = mesh.copy()
    source_vertices = np.asarray(mesh.vertices).copy()
    handle = source_vertices[:, 1] < -0.025
    radial = source_vertices[handle][:, [0, 2]] - [0., center_z]
    limit = radius * np.interp(source_vertices[handle, 1], sections[:, 0], sections[:, 1]) * 0.95
    radial *= np.minimum(1., limit / np.maximum(np.linalg.norm(radial, axis=1), 1.e-9))[:, None]
    source_vertices[handle, 0] = radial[:, 0]
    source_vertices[handle, 2] = radial[:, 1] + center_z
    mesh.vertices = source_vertices
    theta = np.arange(32) * (2 * np.pi / 32)
    vertices = np.concatenate([np.column_stack((radius * scale * np.cos(theta),
        np.full(32, y), center_z + radius * scale * np.sin(theta))) for y, scale in sections])
    faces = []
    for ring in range(len(sections) - 1):
        for i in range(32):
            a, b = ring * 32 + i, ring * 32 + (i + 1) % 32
            faces.extend([(a, b, b + 32), (a, b + 32, a + 32)])
    vertices = np.vstack((vertices, [0, sections[0, 0], center_z], [0, sections[-1, 0], center_z]))
    for i in range(32):
        faces.extend([(len(vertices)-2, (i+1)%32, i),
            (len(vertices)-1, (len(sections)-1)*32+i, (len(sections)-1)*32+(i+1)%32)])
    sleeve = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    sleeve.fix_normals()
    result = trimesh.util.concatenate([mesh, sleeve])
    colors = np.tile([179, 186, 194, 255], (len(result.vertices), 1)).astype(np.uint8)
    colors[:len(mesh.vertices)][mesh.vertices[:, 1] < -0.025] = [48, 42, 36, 255]
    colors[len(mesh.vertices):] = [48, 42, 36, 255]
    result.visual.vertex_colors = colors
    return result


def _pose_matrix(position: np.ndarray, quaternion_xyzw: np.ndarray) -> np.ndarray:
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = Rotation.from_quat(
        np.asarray(quaternion_xyzw)
    ).as_matrix()
    transform[:3, 3] = position
    return transform


def _matrix_to_xyzw(transform: np.ndarray) -> np.ndarray:
    return Rotation.from_matrix(transform[:3, :3]).as_quat().astype(np.float32)


def _visible_blade_gap(
    knife: trimesh.Trimesh,
    edge_local: np.ndarray,
    knife_transform: np.ndarray,
    surface_world: np.ndarray,
) -> float:
    """Measure first contact against triangles, independently of the cut proxy.

    Only test the nearest surface vertices around the active edge. The bounded
    triangle query needs no optional spatial-index dependency.
    """
    points = (surface_world - knife_transform[:3, 3]) @ knife_transform[:3, :3]
    edge = edge_local[1] - edge_local[0]
    alpha = np.clip((points - edge_local[0]) @ edge / np.dot(edge, edge), 0, 1)
    distance = np.linalg.norm(points - (edge_local[0] + alpha[:, None] * edge), axis=1)
    nearest = np.argsort(distance)[:32]
    _, triangle_distance, _ = trimesh.proximity.closest_point_naive(knife, points[nearest])
    return float(triangle_distance.min())


def _build_motion(
    cfg: dict,
    kin: DualFr3SharpaKinematics,
    fruit_position: np.ndarray,
) -> _DualArmMotion:
    task_cfg = cfg.get("task", {}) or {}
    robot_cfg = cfg.get("robot", {}) or {}
    left_base = np.asarray(
        robot_cfg["source_mounts"]["left_base"]["pos"], dtype=np.float64
    )
    poses, _ = generate_target_poses(fruit_position, left_base)
    support_hand_q = kin.profile_q(
        str(task_cfg.get("support_hand_profile", "SLICE_GRASP"))
    )
    closure = float(task_cfg.get("support_closure", 1.0))
    support_hand_q = kin.profile_q("OPEN") + closure * (
        support_hand_q - kin.profile_q("OPEN")
    )
    active_fingers = task_cfg.get("support_active_fingers", list(TACTILE_FINGERS))
    for joint in range(kin.hand.njnt):
        name = mujoco.mj_id2name(kin.hand, mujoco.mjtObj.mjOBJ_JOINT, joint)
        if not any(finger in name for finger in active_fingers):
            index = int(kin.hand.jnt_qposadr[joint])
            support_hand_q[index] = kin.profile_q("OPEN")[index]
    for joint in range(kin.hand.njnt):
        name = mujoco.mj_id2name(kin.hand,mujoco.mjtObj.mjOBJ_JOINT,joint)
        if name in task_cfg.get('support_joint_positions',{}):
            support_hand_q[int(kin.hand.jnt_qposadr[joint])] = task_cfg['support_joint_positions'][name]
    support_target = fruit_position + np.asarray(
        task_cfg.get("support_target_offset", (-0.016, 0.0, 0.0)),
        dtype=np.float64,
    )
    support_pose = poses["grasp"].copy()
    support_pose[3:] = (
        Rotation.from_euler("xyz", task_cfg.get("support_world_rotation_xyz_deg",
            [0., 0., float(task_cfg.get("support_world_yaw_adjust_deg", 0))]), degrees=True)
        * Rotation.from_quat(support_pose[3:])
    ).as_quat()
    support_pose[:3] += kin.closed_pinch_correction(
        support_pose, support_target, hand_q=support_hand_q
    )
    support_left_q = kin.solve_left_tcp(support_pose, np.asarray(task_cfg.get("support_ik_seed",kin.default_left_q),dtype=float))
    pre_hand_q = kin.profile_q("OPEN") + 0.8 * (support_hand_q - kin.profile_q("OPEN"))
    overhead_pose = support_pose.copy()
    overhead_pose[:3] += kin.closed_pinch_correction(overhead_pose, support_target, hand_q=pre_hand_q)
    overhead_pose[2] += 0.10
    support_overhead_q = kin.solve_left_tcp(overhead_pose, support_left_q)

    knife_hand_q = kin.profile_q(
        str(task_cfg.get("knife_hand_profile", "SLICE_GRASP"))
    )
    right_quaternion = np.asarray(
        task_cfg.get("knife_hand_quat_xyzw", (1.0, 0.0, 0.0, 0.0)),
        dtype=np.float64,
    )
    right_quaternion /= np.linalg.norm(right_quaternion)
    right_rotation = Rotation.from_quat(right_quaternion)

    # Calibrate an unloaded wrist target from the official tactile frames:
    # the authored handle point coincides with the nominal thumb-index
    # midpoint, rather than merely placing the knife near the wrist TCP.
    kin.set_dual_arm_q(support_left_q, kin.default_right_q)
    kin.set_right_hand_q(knife_hand_q)
    right_tcp = kin.right_tcp_pose()
    tcp_matrix = _pose_matrix(right_tcp[:3], right_tcp[3:])
    right_centers = kin.right_tactile_centers()
    pinch_world = 0.5 * (right_centers["thumb"] + right_centers["index"])
    pinch_tcp = trimesh.transform_points(
        pinch_world[None, :], np.linalg.inv(tcp_matrix)
    )[0]
    knife_from_tcp = np.eye(4, dtype=np.float64)
    # This transform seeds the arm controller, not a tool attachment. The
    # knife itself is a free Newton body supported by hand contacts.
    knife_world_rotation = Rotation.from_euler(
        "z",
        float(task_cfg.get("knife_world_yaw_deg", -90.0)),
        degrees=True,
    )
    knife_from_tcp[:3, :3] = (
        right_rotation.inv().as_matrix() @ knife_world_rotation.as_matrix()
    )
    knife_handle_point = np.asarray(
        task_cfg.get("knife_handle_point_local", (0.0, -0.065, 0.0)),
        dtype=np.float64,
    )
    knife_from_tcp[:3, 3] = (
        pinch_tcp - knife_from_tcp[:3, :3] @ knife_handle_point
    )

    for joint in range(kin.right_hand.njnt):
        name = mujoco.mj_id2name(kin.right_hand, mujoco.mjtObj.mjOBJ_JOINT, joint)
        if name in task_cfg.get('knife_joint_positions', {}):
            knife_hand_q[int(kin.right_hand.jnt_qposadr[joint])] = task_cfg['knife_joint_positions'][name]

    if 'knife_tcp_position_in_knife' in task_cfg:
        knife_from_tcp[:3,3] = -knife_from_tcp[:3,:3] @ np.asarray(task_cfg['knife_tcp_position_in_knife'],dtype=float)
    knife_open_hand_q = knife_hand_q.copy()
    for joint in range(kin.right_hand.njnt):
        name = mujoco.mj_id2name(kin.right_hand,mujoco.mjtObj.mjOBJ_JOINT,joint)
        index = int(kin.right_hand.jnt_qposadr[joint])
        if 'thumb_CMC_FE' in name: knife_open_hand_q[index] += 0.15
        if 'index_MCP_FE' in name: knife_open_hand_q[index] -= 0.15
        if name in task_cfg.get('knife_open_joint_positions',{}):
            knife_open_hand_q[index] = task_cfg['knife_open_joint_positions'][name]
    knife_center_xy = fruit_position[:2] + np.asarray(
        task_cfg.get("knife_center_xy_offset", (0.0, -0.04)),
        dtype=np.float64,
    )
    knife_staging_xy = fruit_position[:2] + np.asarray(
        task_cfg.get("knife_staging_xy_offset", (0.0, -0.08)),
        dtype=np.float64,
    )
    heights = np.asarray(
        task_cfg.get("knife_center_heights", (0.20, 0.16, 0.075)),
        dtype=np.float64,
    )
    if heights.shape != (3,) or not np.all(np.diff(heights) < 0.0):
        raise ValueError(
            "task.knife_center_heights must contain three descending values"
        )
    knife_centers = (
        np.r_[knife_staging_xy, heights[0]],
        # Descend outside the support hand, then approach laterally beneath
        # the thumb's upper phalanx before starting the cutting stroke.
        np.r_[knife_staging_xy + np.asarray(task_cfg.get("knife_outside_xy_offset", [0.060,0.])), heights[1]],
        np.r_[knife_center_xy, heights[1]],
        np.r_[knife_center_xy, heights[2]],
    )
    right_targets: list[np.ndarray] = []
    for knife_center in knife_centers:
        tcp_position = knife_center - right_rotation.apply(
            knife_from_tcp[:3, 3]
        )
        right_targets.append(np.r_[tcp_position, right_quaternion])
    right_q: list[np.ndarray] = []
    seed = np.asarray(task_cfg.get("knife_ik_seed",kin.default_right_q),dtype=float)
    for pose in right_targets:
        seed = kin.solve_right_tcp(pose, seed)
        right_q.append(seed)

    times = task_cfg.get("times", {}) or {}
    motion = _DualArmMotion(
        default_left_q=kin.default_left_q.copy(),
        default_right_q=kin.default_right_q.copy(),
        support_left_q=support_left_q,
        support_overhead_q=support_overhead_q,
        support_pose=support_pose.copy(),
        support_target=support_target.copy(),
        knife_approach_q=right_q[0],
        knife_overhead_q=right_q[1],
        knife_ready_q=right_q[2],
        knife_finish_q=right_q[3],
        open_hand_q=kin.profile_q("OPEN"),
        support_hand_q=support_hand_q,
        knife_hand_q=knife_hand_q,
        knife_open_hand_q=knife_open_hand_q,
        knife_from_tcp=knife_from_tcp,
        knife_handle_point_local=knife_handle_point,
        knife_tcp_quaternion_xyzw=right_quaternion.copy(),
        knife_staging_center=knife_centers[0].copy(),
        knife_overhead_center=knife_centers[1].copy(),
        knife_ready_center=knife_centers[2].copy(),
        knife_finish_center=knife_centers[3].copy(),
        support_start=float(times.get("support_start", 0.20)),
        support_reach=float(times.get("support_reach", 1.35)),
        support_close=float(times.get("support_close", 1.75)),
        knife_start=float(times.get("knife_start", 0.35)),
        knife_staging=float(times.get("knife_staging", 1.45)),
        knife_overhead=float(times.get("knife_overhead", 1.80)),
        knife_ready=float(times.get("knife_ready", 2.20)),
        cut_start=float(times.get("cut_start", 2.30)),
        cut_finish=float(times.get("cut_finish", 3.30)),
        clear_board=float(times.get("clear_board", 0.)),
    )
    if not (
        motion.support_start
        < motion.support_reach
        < motion.support_close
        < motion.cut_start
        < motion.cut_finish
        and motion.knife_start
        < motion.knife_staging
        < motion.knife_overhead
        < motion.knife_ready
        < motion.cut_start
    ):
        raise ValueError("support must close before the knife starts cutting")
    return motion


def _camera_frustum(
    position: np.ndarray,
    quaternion_xyzw: np.ndarray,
    camera_cfg: dict,
    length: float = 0.08,
) -> np.ndarray:
    half_width = length * float(camera_cfg["horizontal_aperture"]) / (
        2.0 * float(camera_cfg["focal_length"])
    )
    half_height = length * float(camera_cfg["vertical_aperture"]) / (
        2.0 * float(camera_cfg["focal_length"])
    )
    corners = np.asarray(
        (
            (-half_width, -half_height, -length),
            (half_width, -half_height, -length),
            (half_width, half_height, -length),
            (-half_width, half_height, -length),
        )
    )
    strips = [[np.zeros(3), corner] for corner in corners]
    strips.extend(
        [[corners[index], corners[(index + 1) % 4]] for index in range(4)]
    )
    rotation = Rotation.from_quat(np.asarray(quaternion_xyzw))
    local = np.asarray(strips).reshape(-1, 3)
    return rotation.apply(local).reshape(8, 2, 3) + position


def build(cfg: dict, config_path: Path | None = None) -> DemoSetup:
    sim_cfg = cfg.get("sim", {}) or {}
    rl_cfg = cfg.get("rl", {}) or {}
    rl_enabled = bool(rl_cfg.get("enabled", False))
    if rl_enabled:
        raise NotImplementedError(
            "The contact-coupled wax-apple task currently supports scripted execution; "
            "the batched voxel RL backend does not solve hand-fruit contact."
        )
    scene_cfg = cfg.get("scene", {}) or {}
    fruit_cfg = cfg.get("fruit", {}) or {}
    asset_cfg = cfg.get("assets", {}) or {}
    render_cfg = cfg.get("render", {}) or {}
    dt = float(sim_cfg.get("dt", 0.005))
    duration = float(sim_cfg.get("duration", 3.7))
    substeps = int(sim_cfg.get("substeps", 4))
    if dt <= 0.0 or duration <= 0.0 or substeps <= 0:
        raise ValueError("sim dt, duration, and substeps must be positive")

    assets = _prepare_cut_assets(cfg, config_path)
    board_visual = _load_board_visual(
        _resolve(asset_cfg["cutting_board_visual"], config_path),
        _resolve(asset_cfg["cutting_board_texture"], config_path),
    )
    knife_source = _scene_mesh(_resolve(asset_cfg["knife"], config_path))
    knife_local = _local_visual_mesh(
        knife_source,
        rotation_xyz_deg=tuple(
            (cfg.get("knife", {}) or {}).get("mesh_rotation_xyz_deg", (0, 0, 0))
        ),
        scale=tuple(
            float(value)
            for value in (cfg.get("knife", {}) or {}).get(
                "mesh_scale", (0.45, 0.85, 0.55)
            )
        ),
    )
    knife_local.apply_scale((cfg.get("knife",{}) or {}).get("aligned_mesh_scale",(1.,1.,1.)))
    knife_local = _ergonomic_knife_handle(knife_local, cfg.get("knife", {}) or {})
    table_size = np.asarray(
        scene_cfg.get("table_size", (1.0, 1.15, 0.10)), dtype=np.float64
    )
    table_mesh = trimesh.creation.box(extents=table_size)
    table_center = np.asarray(
        scene_cfg.get("table_center", (0.0025, 0.031, -0.05)),
        dtype=np.float32,
    )
    board_center = np.asarray(
        scene_cfg.get("board_center", (0.4026, 0.0, 0.0175)),
        dtype=np.float32,
    )
    fruit_position = np.asarray(
        fruit_cfg.get("position", (0.4, 0.0, 0.074)), dtype=np.float64
    )

    robot_cfg = dict(cfg.get("robot", {}) or {})
    for key in ("carrier_mjcf", "sharpa_mjcf", "fr3_visual_mesh_dir"):
        robot_cfg[key] = str(_resolve(robot_cfg[key], config_path))
    kin = DualFr3SharpaKinematics(robot_cfg)
    motion = _build_motion(cfg, kin, fruit_position)
    initial_motion_time = motion.cut_start if rl_enabled else 0.0
    left_q, right_q, left_hand_q, right_hand_q, phase = motion.sample(
        initial_motion_time
    )
    if rl_enabled:
        phase = "rl_cut"
    right_q = motion.knife_approach_q.copy()
    right_hand_q = motion.knife_open_hand_q.copy()
    kin.set_dual_arm_q(left_q, right_q)
    kin.set_dual_hand_q(left_hand_q, right_hand_q)

    outside_color = tuple(
        float(value)
        for value in render_cfg.get("fruit_color", (0.72, 0.055, 0.085))
    )
    cut_color = tuple(
        float(value)
        for value in render_cfg.get("flesh_color", (1.0, 0.94, 0.68))
    )
    fruit_world = assets.closed_mesh.copy()
    fruit_world.apply_translation(fruit_position)
    texture_points_world = (
        assets.texture_points_local + fruit_position
        if assets.texture_points_local is not None
        else None
    )
    cuttable = WarpRigidCut(
        fruit_world,
        voxel_size=float(
            fruit_cfg.get(
                "runtime_voxel_size", fruit_cfg.get("voxel_pitch", 0.0015)
            )
        ),
        padding_cells=int(fruit_cfg.get("padding_cells", 3)),
        peel_color=outside_color,
        flesh_color=cut_color,
        outer_color_points=texture_points_world,
        outer_point_colors=assets.texture_colors,
        device=sim_cfg.get("device"),
    )
    tactile_cfg = dict(cfg.get("tactile_sensor", {}) or {})
    proximity_cfg = dict(tactile_cfg.get("proximity_map", {}) or {})
    proximity_sensor: MeshProximityTactileSensor | None = None
    if bool(proximity_cfg.get("enabled", False)):
        proximity_sensor = MeshProximityTactileSensor(
            {
                finger: np.asarray(part.vertices, dtype=np.float64)
                for finger, part in kin.tactile_parts.items()
            },
            width=int(proximity_cfg.get("width", 80)),
            height=int(proximity_cfg.get("height", 60)),
            uv_bounds_m=tuple(
                float(value)
                for value in proximity_cfg.get(
                    "uv_bounds_m", (-0.0085, 0.0085, -0.0130, 0.0115)
                )
            ),
            activation_distance_m=float(
                proximity_cfg.get("activation_distance_m", 0.003)
            ),
            contact_level=int(proximity_cfg.get("contact_level", 5)),
            smoothing_sigma_px=float(
                proximity_cfg.get("smoothing_sigma_px", 1.0)
            ),
        )

    knife_cfg = cfg.get("knife", {}) or {}
    edge_local = np.asarray(
        knife_cfg.get(
            "cutting_edge_local",
            (
                (0.0, float(knife_local.bounds[0, 1]), float(knife_local.bounds[0, 2])),
                (0.0, float(knife_local.bounds[1, 1]), float(knife_local.bounds[0, 2])),
            ),
        ),
        dtype=np.float32,
    )
    if edge_local.shape != (2, 3):
        raise ValueError("knife.cutting_edge_local must have shape (2, 3)")

    def knife_transform() -> np.ndarray:
        tcp = kin.right_tcp_pose()
        return _pose_matrix(tcp[:3], tcp[3:]) @ motion.knife_from_tcp

    cut_edge_local = np.asarray(knife_cfg.get('cutting_edge_polyline_local',edge_local),dtype=np.float32)
    if cut_edge_local.ndim != 2 or cut_edge_local.shape[1] != 3 or len(cut_edge_local)<2 or not np.isfinite(cut_edge_local).all():
        raise ValueError('knife.cutting_edge_polyline_local must be a finite Nx3 edge, N >= 2')

    def world_edge(transform: np.ndarray) -> np.ndarray:
        return trimesh.transform_points(edge_local, transform).astype(np.float32)

    current_knife = knife_transform()
    contact_world = FruitContactWorld(cuttable, kin, cfg, knife_local, current_knife, cut_edge_local)
    controller = Controller(contact_world, motion)
    state = {
        "frame": 0,
        "phase": phase,
        "previous_knife": current_knife.copy(),
        "damage_frames": 0,
        "first_damage_time": None,
        "first_damage_visible_gap": None,
        "separated_time": None,
        "component_count": 1,
        "support_ready_time": None,
        "support_current": False,
        "support_contact_duration": 0.0,
        "support_force_at_first_damage": None,
        "support_lost_during_cut": False,
        "knife_grip_seen": False,
        "knife_fingers_seen": {f: False for f in TACTILE_FINGERS if f != "thumb"},
        "support_min_distance": math.inf,
        "support_distances": {finger: math.inf for finger in TACTILE_FINGERS},
        "knife_grip_error": math.inf,
        "knife_distances": {finger: math.inf for finger in TACTILE_FINGERS},
        "knife_front_parallel": 0.0,
        "support_blade_clearance": math.inf,
        "minimum_support_blade_clearance": math.inf,
        "blade_hand_clearance": math.inf,
        "minimum_blade_hand_clearance": math.inf,
        "blade_hand_penetration": 0.0,
        "blade_hand_collision": False,
        "blade_hand_collision_latched": False,
        "blade_hand_max_penetration_latched": 0.0,
        "blade_hand_collision_count": 0,
        "blade_hand_nearest_part": None,
        "rl_ik_failure": False,
        "tactile_proximity": None,
    }
    split_speed = float(fruit_cfg.get("split_speed", 0.025))
    kerf_radius = float(fruit_cfg.get("kerf_radius", 0.0018))
    connectivity_every = max(1, int(fruit_cfg.get("connectivity_every", 6)))
    min_component_voxels = max(1, int(fruit_cfg.get("min_component_voxels", 64)))
    min_component_voxels = max(min_component_voxels, int(
        cuttable.initial_inside_voxel_count * float(fruit_cfg.get("minimum_fragment_fraction", 0.1))
    ))
    sweep_samples = max(2, int(fruit_cfg.get("sweep_samples", 8)))
    workspace_lower = np.asarray(
        rl_cfg.get("knife_workspace_lower", (0.30, -0.05, 0.055)),
        dtype=np.float32,
    )
    workspace_upper = np.asarray(
        rl_cfg.get("knife_workspace_upper", (0.50, 0.02, 0.18)),
        dtype=np.float32,
    )
    hand_collision_spacing = float(
        rl_cfg.get("hand_collision_spacing", 0.001)
    )
    diagnostics_every = int((cfg.get("diagnostics", {}) or {}).get("every", 0))

    camera_cfg = robot_cfg.get("source_camera", {}) or {}
    camera_position, camera_quaternion = kin.source_robot_camera_pose()
    camera_frustum = _camera_frustum(
        camera_position, camera_quaternion, camera_cfg
    )

    from .device_visibility import SurfaceContact
    visibility = SurfaceContact(contact_world, controller.nodes, edge_local)
    diagnostic = HandGeometry(contact_world, controller, edge_local, world_edge(current_knife),
                              hand_collision_spacing, kerf_radius)
    expected_axis = Rotation.from_euler(
        "z", float((cfg.get("task", {}) or {}).get("knife_world_yaw_deg", -90.)), degrees=True
    ).apply((0., 1., 0.))

    def observe(time_s, current, sample):
        state["visible_edge_distance"] = float(sample["edge_gap"])
        controller.loaded = bool(sample["loaded"])
        state["support_current"] = bool(sample["held"])
        state["support_contact_duration"] = float(sample["duration"])
        state["support_distances"] = dict(zip(TACTILE_FINGERS, sample["left"].tolist(), strict=True))
        state["knife_distances"] = dict(zip(TACTILE_FINGERS, sample["right"].tolist(), strict=True))
        minimum = min(state["support_distances"].values())
        state["support_min_distance"] = min(state["support_min_distance"], minimum)
        if state["support_current"] and state["support_ready_time"] is None:
            state["support_ready_time"] = float(time_s)
            logger.info("opposing contacts established at t={:.3f}s, distance={:.4f}m", time_s, minimum)
        state["knife_grip_seen"] |= controller.loaded
        for finger in state["knife_fingers_seen"]:
            state["knife_fingers_seen"][finger] |= contact_world.knife_forces[finger] > .1
        state["knife_grip_error"] = float(sample["handle"])
        state["knife_front_parallel"] = float(abs(np.dot(current[:3, 1], expected_axis)))
        clearance = float(sample["support"])
        state["support_blade_clearance"] = clearance
        if motion.cut_start <= time_s <= motion.cut_finish:
            state["minimum_support_blade_clearance"] = min(state["minimum_support_blade_clearance"], clearance)
        gap = float(sample["gap"])
        return _BladeHandProximity(gap, max(0., -gap), gap <= 0., diagnostic.names[sample["nearest"]])

    observe(initial_motion_time, current_knife, diagnostic.measure(contact_world))
    initial_proximity = _blade_left_hand_proximity(
        kin,
        world_edge(current_knife),
        world_edge(current_knife),
        edge_radius=kerf_radius,
        sample_spacing=hand_collision_spacing,
    )
    state["blade_hand_clearance"] = initial_proximity.clearance
    state["minimum_blade_hand_clearance"] = initial_proximity.clearance
    state["blade_hand_penetration"] = initial_proximity.penetration
    state["blade_hand_collision"] = initial_proximity.collision
    state["blade_hand_nearest_part"] = initial_proximity.part_name

    hand_box_positions: list[np.ndarray] = []
    hand_box_rotations: list[np.ndarray] = []
    hand_box_lower: list[np.ndarray] = []
    hand_box_upper: list[np.ndarray] = []
    for part in kin.all_visual_parts:
        if "robot/left_sharpa/" not in part.name:
            continue
        position, quaternion = kin.visual_pose(part)
        rotation = Rotation.from_quat(
            np.asarray(quaternion, dtype=np.float64)
        ).as_matrix()
        vertices = np.asarray(part.vertices, dtype=np.float32)
        hand_box_positions.append(np.asarray(position, dtype=np.float32))
        hand_box_rotations.append(rotation.astype(np.float32))
        hand_box_lower.append(vertices.min(axis=0))
        hand_box_upper.append(vertices.max(axis=0))
    if not hand_box_positions:
        raise RuntimeError("left Sharpa visual collision geometry is missing")

    contact_threshold = float(
        (cfg.get("tactile_sensor", {}) or {}).get("contact_threshold_m", 0.006)
    )
    training_template = WaxAppleTrainingTemplate(
        physics_dt=dt,
        body_field=cuttable.initial_body_field,
        dimensions=cuttable.dimensions,
        bounds_lower=cuttable.bounds_lower.copy(),
        voxel_size=cuttable.voxel_size,
        initial_inside_voxel_count=cuttable.initial_inside_voxel_count,
        initial_knife_position=current_knife[:3, 3].astype(np.float32, copy=True),
        finish_knife_z=float(
            (cfg.get("task", {}) or {}).get(
                "knife_center_heights", (0.20, 0.16, 0.075)
            )[2]
        ),
        cutting_edge_offsets=(
            world_edge(current_knife) - current_knife[:3, 3][None, :]
        ).astype(np.float32),
        workspace_lower=workspace_lower,
        workspace_upper=workspace_upper,
        kerf_radius=kerf_radius,
        sweep_samples=sweep_samples,
        connectivity_every=connectivity_every,
        min_component_voxels=min_component_voxels,
        split_speed=split_speed,
        knife_front_parallel=float(state["knife_front_parallel"]),
        contact_count=float(
            sum(
                distance <= contact_threshold
                for distance in state["support_distances"].values()
            )
        ),
        hand_box_positions=np.stack(hand_box_positions),
        hand_box_rotations=np.stack(hand_box_rotations),
        hand_box_lower=np.stack(hand_box_lower),
        hand_box_upper=np.stack(hand_box_upper),
        hand_collision_spacing=hand_collision_spacing,
        initial_hand_clearance=initial_proximity.clearance,
    )

    def register(frontend) -> None:
        for i,(size,center) in enumerate(contact_world.rack_parts):
            rack = trimesh.creation.box(extents=size)
            frontend.add_mesh(f'knife_rack_{i}',np.asarray(rack.vertices,dtype=np.float32),np.asarray(rack.faces,dtype=np.int32),color=(0.28,0.29,0.31))
            frontend.update_pose(f'knife_rack_{i}',center,np.array([0.,0.,0.,1.]))
        frontend.add_mesh(
            "table_support",
            np.asarray(table_mesh.vertices, dtype=np.float32),
            np.asarray(table_mesh.faces, dtype=np.int32),
            color=tuple(
                render_cfg.get("body_colors", {}).get(
                    "table_support", (0.16, 0.18, 0.20)
                )
            ),
            solid=True,
        )
        frontend.add_mesh(
            "cutting_board",
            board_visual.vertices,
            board_visual.faces,
            color=(1.0, 1.0, 1.0),
            solid=True,
            normals=board_visual.normals,
            texcoords=board_visual.uvs,
            albedo_texture=board_visual.texture,
        )
        frontend.add_mesh(
            "knife",
            np.asarray(knife_local.vertices, dtype=np.float32),
            np.asarray(knife_local.faces, dtype=np.int32),
            color=(0.70, 0.73, 0.76),
            vertex_colors=np.asarray(knife_local.visual.vertex_colors[:, :3], dtype=np.float32) / 255.,
            solid=True,
            normals=np.asarray(knife_local.vertex_normals, dtype=np.float32),
        )
        frontend.add_deformable_mesh(
            "wax_apple/dynamic",
            cuttable.vertices,
            cuttable.faces,
            color=outside_color,
            solid=True,
            vertex_colors=cuttable.vertex_colors,
        )
        for part in kin.all_visual_parts:
            frontend.add_mesh(
                part.name,
                part.vertices,
                part.faces,
                color=(1.0, 1.0, 1.0),
                solid=True,
                vertex_colors=part.vertex_colors,
            )
        frontend.add_particles(
            "sensors/sharpa_tactile_centers",
            2 * len(TACTILE_FINGERS),
            radius=0.0024,
            color=(1.0, 0.35, 0.12),
        )
        frontend.add_lines(
            "cameras/source_robot_color/frustum",
            n_strips=8,
            points_per_strip=2,
            color=(0.20, 0.72, 1.0),
            radius=0.0007,
        )
        for name in (
            "task/phase_index",
            "task/support_ready",
            "task/support_contact_duration_s",
            "task/fruit_displacement_m",
            "task/support_min_distance_m",
            "task/knife_grip_error_m",
            "task/knife_front_parallel",
            "task/support_blade_clearance_m",
            "task/blade_hand_clearance_m",
            "task/blade_hand_penetration_m",
            "task/blade_hand_collision",
            "cut/damaged_voxels",
            "cut/first_damage_visible_gap_m",
            "cut/progress",
            "cut/component_count",
            "cut/separated",
            "cut/surface_faces",
            "cut/piece_separation_m",
        ):
            frontend.add_scalar(name)
        frontend.add_scalar("sensors/right_sharpa/fruit_contact_force_N")
        for finger in TACTILE_FINGERS:
            frontend.add_scalar(f"sensors/left_sharpa/{finger}_contact_force_N")
            frontend.add_scalar(f"sensors/left_sharpa/{finger}_distance_m")
            frontend.add_scalar(f"sensors/right_sharpa/{finger}_knife_distance_m")
            frontend.add_scalar(f"sensors/right_sharpa/{finger}_knife_force_N")
            if proximity_sensor is not None:
                frontend.add_image(
                    f"sensors/left_sharpa/{finger}_proximity_map",
                    kind="color",
                )
                frontend.add_image(
                    f"sensors/left_sharpa/{finger}_proximity_raw",
                    kind="color",
                )

    phases = (
        "open",
        "support_approach",
        "support_close",
        "knife_approach",
        "cooperative_cut",
        "rl_cut",
        "hold",
    )

    def step(time_s: float, inputs: dict) -> None:
        support_translation = np.asarray((inputs or {}).get("support_translation", (0., 0., 0.)), dtype=float)
        if support_translation.shape != (3,) or not np.isfinite(support_translation).all():
            raise ValueError("support_translation must be a finite XYZ vector")
        if np.linalg.norm(support_translation) > 0.05:
            raise ValueError("support_translation must stay within 5 cm of the grasp target")
        commands = dict(inputs or {})
        if motion.clear_board > motion.cut_finish and time_s >= motion.clear_board:
            commands.setdefault("release_support", True)
        phase_name = controller.prepare(contact_world, time_s, support_translation, commands)
        sample = contact_world.step(controller, diagnostic)
        current = contact_world.knife_pose.copy()
        proximity = observe(time_s, current, sample)
        state["blade_hand_clearance"] = proximity.clearance
        state["minimum_blade_hand_clearance"] = min(
            state["minimum_blade_hand_clearance"], proximity.clearance
        )
        state["blade_hand_penetration"] = proximity.penetration
        state["blade_hand_collision"] = proximity.collision
        state["blade_hand_nearest_part"] = proximity.part_name
        if proximity.collision:
            state["blade_hand_collision_latched"] = True
            state["blade_hand_max_penetration_latched"] = max(
                state["blade_hand_max_penetration_latched"],
                proximity.penetration,
            )
            state["blade_hand_collision_count"] += 1

        can_cut = (inputs or {}).get("cut_enabled", True) and not contact_world.separated and state["support_current"] and controller.loaded
        if can_cut and state["first_damage_time"] is None:
            can_cut = state["visible_edge_distance"] <= kerf_radius + cuttable.voxel_size
            if can_cut:
                visible_gap = visibility.distance(contact_world)
                can_cut = visible_gap <= 0.5 * cuttable.voxel_size
        if can_cut:
            changed = contact_world.apply_blade_sweep(
                radius=kerf_radius,
                sweep_samples=sweep_samples,
            )
            if changed > 0:
                state["damage_frames"] += 1
                if state["first_damage_time"] is None:
                    state["first_damage_time"] = float(time_s)
                    state["support_force_at_first_damage"] = contact_world.hand_forces.copy()
                    state["first_damage_visible_gap"] = visible_gap
                    logger.info(
                        "right Sharpa knife first changed the mesh at t={:.3f}s; "
                        "visible blade gap={:.6f}m",
                        time_s,
                        state["first_damage_visible_gap"],
                    )
            if (
                state["first_damage_time"] is not None
                and state["frame"] % connectivity_every == 0
            ):
                components = cuttable.components(min_voxels=min_component_voxels)
                state["component_count"] = len(components)
                if len(components) >= 2 and contact_world.split():
                    state["separated_time"] = float(time_s)
                    logger.info(
                        "Warp connectivity split the wax apple at t={:.3f}s after {} updates",
                        time_s,
                        state["damage_frames"],
                    )
        if state["first_damage_time"] is not None and not contact_world.separated and not state["support_current"]:
            state["support_lost_during_cut"] = True
        state["previous_knife"] = current
        state["phase"] = phase_name
        if diagnostics_every > 0 and state["frame"] % diagnostics_every == 0:
            logger.info(
                "t={:.2f} phase={} support={:.4f}m damage={} components={} separated={}",
                time_s,
                phase_name,
                min(state["support_distances"].values()),
                cuttable.removed_voxel_count,
                state["component_count"],
                contact_world.separated,
            )
        state["frame"] += 1

    def snapshot(frontend, _time_s: float) -> None:
        controller.snapshot(kin)
        if proximity_sensor is not None:
            state["tactile_proximity"] = proximity_sensor.sample(
                MeshProximityTactileInput(
                    target_points_world=contact_world.vertices,
                    sensor_poses_xyzw=kin.tactile_poses(),
                )
            )
        frontend.update_pose(
            "table_support",
            table_center,
            np.asarray((0.0, 0.0, 0.0, 1.0), dtype=np.float32),
        )
        frontend.update_pose(
            "cutting_board",
            board_center,
            np.asarray((0.0, 0.0, 0.0, 1.0), dtype=np.float32),
        )
        current = state["previous_knife"]
        frontend.update_pose("knife", current[:3, 3], _matrix_to_xyzw(current))
        frontend.update_dynamic_mesh(
            "wax_apple/dynamic",
            contact_world.vertices,
            cuttable.faces,
            vertex_colors=cuttable.vertex_colors,
        )
        for part in kin.all_visual_parts:
            position, quaternion = kin.visual_pose(part)
            frontend.update_pose(part.name, position, quaternion)
        tactile_centers = np.stack(
            (
                *kin.tactile_centers().values(),
                *kin.right_tactile_centers().values(),
            )
        ).astype(np.float32)
        frontend.update_particles("sensors/sharpa_tactile_centers", tactile_centers)
        frontend.update_lines("cameras/source_robot_color/frustum", camera_frustum)
        removed = cuttable.removed_voxel_count
        frontend.update_scalar("task/phase_index", float(phases.index(state["phase"])))
        frontend.update_scalar(
            "task/support_ready", float(state["support_current"])
        )
        frontend.update_scalar("task/support_contact_duration_s", state["support_contact_duration"])
        frontend.update_scalar("task/knife_power_grasp_loaded", float(controller.loaded))
        frontend.update_scalar("sensors/right_sharpa/palm_knife_force_N", contact_world.knife_palm_force)
        frontend.update_scalar("task/fruit_displacement_m", float(np.linalg.norm(
            contact_world.solver.body_pose(contact_world.fruit_indices[0])[0] - fruit_position
        )))
        frontend.update_scalar(
            "task/support_min_distance_m", float(state["support_min_distance"])
        )
        frontend.update_scalar(
            "task/knife_grip_error_m", float(state["knife_grip_error"])
        )
        frontend.update_scalar(
            "task/knife_front_parallel", float(state["knife_front_parallel"])
        )
        frontend.update_scalar(
            "task/support_blade_clearance_m",
            float(state["support_blade_clearance"]),
        )
        frontend.update_scalar(
            "task/blade_hand_clearance_m", float(state["blade_hand_clearance"])
        )
        frontend.update_scalar(
            "task/blade_hand_penetration_m",
            float(state["blade_hand_penetration"]),
        )
        frontend.update_scalar(
            "task/blade_hand_collision", float(state["blade_hand_collision"])
        )
        frontend.update_scalar("cut/damaged_voxels", float(removed))
        frontend.update_scalar(
            "cut/first_damage_visible_gap_m",
            float(state["first_damage_visible_gap"] or 0.0),
        )
        frontend.update_scalar(
            "cut/progress", float(removed) / max(cuttable.initial_inside_voxel_count, 1)
        )
        frontend.update_scalar("cut/component_count", float(state["component_count"]))
        frontend.update_scalar("cut/separated", float(contact_world.separated))
        frontend.update_scalar("cut/surface_faces", float(len(cuttable.faces)))
        frontend.update_scalar("cut/piece_separation_m", contact_world.piece_separation)
        frontend.update_scalar("sensors/right_sharpa/fruit_contact_force_N",contact_world.right_fruit_force)
        for finger, distance in state["support_distances"].items():
            frontend.update_scalar(f"sensors/left_sharpa/{finger}_contact_force_N", contact_world.hand_forces[finger])
            frontend.update_scalar(
                f"sensors/left_sharpa/{finger}_distance_m", float(distance)
            )
        for finger, distance in state["knife_distances"].items():
            frontend.update_scalar(f'sensors/right_sharpa/{finger}_knife_force_N',contact_world.knife_forces[finger])
            frontend.update_scalar(
                f"sensors/right_sharpa/{finger}_knife_distance_m",
                float(distance),
            )
        tactile_proximity = state["tactile_proximity"]
        if tactile_proximity is not None:
            for finger_index, finger in enumerate(TACTILE_FINGERS):
                frontend.update_image(
                    f"sensors/left_sharpa/{finger}_proximity_map",
                    tactile_proximity.proximity_map[finger_index],
                )
                frontend.update_image(
                    f"sensors/left_sharpa/{finger}_proximity_raw",
                    tactile_proximity.raw_image[finger_index],
                )

    def verify() -> None:
        if contact_world.max_right_fruit_force > 0.05:
            raise AssertionError("knife-hand links pushed the fruit")
        if len(kin.right_visual_parts) == 0:
            raise AssertionError("right Sharpa Wave visual model is missing")
        if state["support_ready_time"] is None:
            raise AssertionError("left Sharpa never reached tactile support distance")
        if state["first_damage_time"] is None:
            raise AssertionError("right-hand knife never changed the wax-apple mesh")
        contact_tolerance = 0.5 * cuttable.voxel_size
        if state["first_damage_visible_gap"] > contact_tolerance:
            raise AssertionError(
                "fruit was cut before visible knife contact: "
                f"gap={state['first_damage_visible_gap']:.6f}m"
            )
        if state["support_ready_time"] >= state["first_damage_time"]:
            raise AssertionError("knife contacted the fruit before the support hand")
        if state["support_lost_during_cut"]:
            raise AssertionError("opposing physical support was lost during cutting")
        if not state['knife_grip_seen']:
            raise AssertionError('knife never acquired an opposing multi-finger power grasp')
        if not all(state["knife_fingers_seen"].values()):
            raise AssertionError("all four wrapping fingers must contact the knife")
        if state["knife_grip_error"] > 0.012:
            raise AssertionError("knife handle drifted away from the right multi-finger grip")
        if state["knife_front_parallel"] < 0.995:
            raise AssertionError("knife is not aligned with the configured cutting direction")
        required_clearance = float(
            (cfg.get("task", {}) or {}).get("minimum_blade_hand_clearance", 0.003)
        )
        if state["minimum_support_blade_clearance"] < required_clearance:
            raise AssertionError(
                "knife passed too close to the supporting hand: "
                f"{state['minimum_support_blade_clearance']:.4f}m"
            )
        if state["minimum_blade_hand_clearance"] < required_clearance:
            raise AssertionError(
                "blade capsule passed too close to the complete supporting hand: "
                f"{state['minimum_blade_hand_clearance']:.4f}m near "
                f"{state['blade_hand_nearest_part']}"
            )
        if state["damage_frames"] < 2:
            raise AssertionError("mesh cut was not progressive")
        if not contact_world.separated:
            raise AssertionError("knife path did not disconnect the wax-apple volume")
        if not np.isfinite(contact_world.vertices).all():
            raise AssertionError("dynamic wax-apple mesh became non-finite")
        logger.info(
            "dual-Sharpa cut verified: support t={:.3f}s, damage t={:.3f}s, "
            "split t={:.3f}s, blade-hand clearance={:.4f}m",
            state["support_ready_time"],
            state["first_damage_time"],
            state["separated_time"],
            state["minimum_blade_hand_clearance"],
        )

    rl_start_z = float(current_knife[2, 3])
    rl_finish_z = float(
        (cfg.get("task", {}) or {}).get("knife_center_heights", (0.20, 0.16, 0.075))[2]
    )

    def read_rl_signals() -> Mapping[str, Any]:
        removed = cuttable.removed_voxel_count
        damage_fraction = float(
            removed / max(cuttable.initial_inside_voxel_count, 1)
        )
        knife_center = np.asarray(state["previous_knife"][:3, 3], dtype=np.float32)
        travel = max(rl_start_z - rl_finish_z, 1.0e-6)
        depth_fraction = float(
            np.clip((rl_start_z - float(knife_center[2])) / travel, 0.0, 1.0)
        )
        contact_threshold = float(
            (cfg.get("tactile_sensor", {}) or {}).get("contact_threshold_m", 0.006)
        )
        contact_count = float(
            sum(
                distance <= contact_threshold
                for distance in state["support_distances"].values()
            )
        )
        collision = bool(
            state["blade_hand_collision_latched"]
            or state["blade_hand_collision"]
        )
        penetration = max(
            float(state["blade_hand_max_penetration_latched"]),
            float(state["blade_hand_penetration"]),
        )
        separated = float(cuttable.separated)
        signals = {
            "knife_pos": knife_center,
            "tactile_force": np.zeros(3, dtype=np.float32),
            "contact_count": contact_count,
            "damage_fraction": damage_fraction,
            "severed_fraction": separated,
            "cut_depth_fraction": depth_fraction,
            "cut_span_fraction": float(depth_fraction > 0.0),
            "cut_coverage": depth_fraction,
            "cut_plane_rmse": 0.0,
            "cut_plane_alignment": float(state["knife_front_parallel"]),
            "cut_planarity": float(state["knife_front_parallel"]),
            "cut_separation": cuttable.piece_separation,
            "separation_x": cuttable.piece_separation,
            "tilt_outward": 0.0,
            "separated": separated,
            "blade_hand_clearance": float(state["blade_hand_clearance"]),
            "blade_hand_penetration": penetration,
            "blade_hand_collision": float(collision),
            # Shared lemon-cut runtime names retained so this backend plugs
            # into the repository-wide protocol without special casing.
            "blade_support_hand_collision": float(collision),
            "blade_support_hand_penetration": penetration,
            "blade_hand_collision_count": float(
                state["blade_hand_collision_count"]
            ),
            "minimum_blade_hand_clearance": float(
                state["minimum_blade_hand_clearance"]
            ),
            "ik_failure": float(state["rl_ik_failure"]),
            # Keep the shared privileged-observation contract available even
            # though this rigid Warp backend has no MPM constitutive state.
            "volume_aabb": 0.0,
            "kinetic_energy": 0.0,
            "potential_energy": 0.0,
            "Jp_mean": 1.0,
            "Jp_std": 0.0,
        }
        state["blade_hand_collision_latched"] = False
        state["blade_hand_max_penetration_latched"] = 0.0
        return signals

    setup = DemoSetup(
        dt=dt,
        duration=duration,
        every=int(render_cfg.get("every", 2)),
        step=step,
        register=register,
        snapshot=snapshot,
        verify=verify,
    )
    setup.contact_world = contact_world
    if rl_enabled:
        setup.runtime_backend = WaxAppleCutSceneBackend(
            setup,
            read_rl_signals,
            initial_velocity=np.asarray(
                rl_cfg.get("initial_knife_velocity", (0.0, 0.0, 0.0)),
                dtype=np.float32,
            ),
            training_template=training_template,
            device=str(cuttable.device),
        )
    return setup
