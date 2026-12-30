"""Newton rigid-contact backend for dual-arm cherry-tomato harvesting.

Each fruit in the interactive bunch has a free body and its own breakable bond.
The latest upstream workflow is preserved: the right FR3/Wuji2 presses the
opposite branch endpoint while the left FR3/Wuji2 grasps and lifts the target.
The Beta2 pad and link hulls interact with the scanned fruit hulls.
All public quaternions are ``xyzw``.
"""

from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import trimesh
import warp as wp
from PIL import Image
from scipy.spatial.transform import Rotation

from litchisim.engine.backend.newton_rigid import (
    NewtonRigidSolver,
    RigidBodySpec,
    RigidContactConfig,
    RigidContactSensorSpec,
    RigidVisualSpec,
)
from litchisim.tasks.cherry_tomato_pick.pedicel import (
    AttachmentParams,
    _AttachmentFailureState,
    _quat_rotate_xyzw,
    spring_response,
)

from .camera import Gemini305WristCameras, Gemini435LeCamera
from .indoor_environment import kitchen_visuals
from .tableware import Tableware
from .wuji2 import DualWuji2PickRobot


@dataclass(frozen=True)
class VisualMeshAsset:
    vertices: np.ndarray
    faces: np.ndarray
    normals: np.ndarray
    uvs: np.ndarray
    texture: np.ndarray
    texture_path: Path
    body_name: str
    local_position: tuple[float, float, float] = (0.0, 0.0, 0.0)


def attachment_wrench(
    params: AttachmentParams,
    *,
    position: np.ndarray,
    quaternion_xyzw: np.ndarray,
    linear_velocity: np.ndarray,
    angular_velocity: np.ndarray,
    torsion_enabled: bool = True,
    anchor_velocity: np.ndarray | None = None,
    parent_angular_velocity: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Return stem force, torque, force load, and torque load.

    The point spring models the compliant pedicel before failure. Axial and
    lateral translation, plus bending and twist rotation, have independent
    stiffness and damping. Loads are normalized by the upstream prototype's
    break thresholds. Only tensile force along the configured pedicel axis
    contributes to the force break load; compression and lateral contact still
    affect the constraint wrench but cannot fracture the attachment.
    """

    force, moment, angular_torque, force_load = spring_response(
        params,
        position=position,
        quaternion_xyzw=quaternion_xyzw,
        linear_velocity=linear_velocity,
        angular_velocity=angular_velocity,
        anchor_velocity=anchor_velocity,
        parent_angular_velocity=parent_angular_velocity,
    )
    # The legacy switch controls only the normalized diagnostic.
    torque = moment + angular_torque
    torque_load = (
        float(np.linalg.norm(angular_torque) / params.break_torque_Nm)
        if torsion_enabled
        else 0.0
    )
    return force.astype(np.float32), torque.astype(np.float32), force_load, torque_load


def _export_mesh_once(path: Path, mesh: trimesh.Trimesh) -> None:
    if path.is_file():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(path)


def ensure_procedural_assets(cache_dir: Path, cfg: dict[str, Any]) -> dict[str, Path]:
    """Create compact object collision geometry and a visual fallback."""

    scene = cfg["scene"]
    radius = float(scene["tomato_radius_m"])
    branch_length = float(scene["branch_length_m"])
    branch_radius = float(scene["branch_radius_m"])
    branch = trimesh.creation.cylinder(
        radius=branch_radius, height=branch_length, sections=24
    )
    configured_axis = scene.get("branch_collision_axis")
    if configured_axis is None:
        branch.apply_translation(
            (
                0.0,
                0.0,
                float(scene["stem_anchor"][2])
                + float(scene.get("branch_collision_clearance_m", 0.0))
                + 0.5 * branch_length
                - float(scene["tomato_position"][2]),
            )
        )
    else:
        axis = np.asarray(configured_axis, dtype=np.float64)
        norm = float(np.linalg.norm(axis))
        if norm <= 0.0:
            raise ValueError("scene.branch_collision_axis must be non-zero")
        branch.apply_transform(
            trimesh.geometry.align_vectors((0.0, 0.0, 1.0), axis / norm)
        )
        branch.apply_translation(
            np.asarray(scene["branch_collision_center_offset_m"], dtype=np.float64)
        )
    meshes = {
        "tomato": trimesh.creation.icosphere(subdivisions=3, radius=radius),
        "branch": branch,
    }
    paths: dict[str, Path] = {}
    for name, mesh in meshes.items():
        path = cache_dir / f"{name}_collision_v3.obj"
        _export_mesh_once(path, mesh)
        paths[name] = path
    return paths


def _fruit_hull_path(
    repository_root: Path,
    cache_dir: Path,
    cfg: dict[str, Any],
    visual: VisualMeshAsset | None,
    name: str,
) -> Path:
    """Build the same convex fruit hull with or without RGB visuals."""
    if visual is not None:
        vertices, faces = visual.vertices, visual.faces
    else:
        # RL requires the geometry even when RGB rendering is disabled.
        assets = cfg["assets"]
        if assets.get("fruit_visual_dir") and name:
            source = Path(assets["fruit_visual_dir"]).expanduser() / f"{name}_visual.npz"
        elif name == cfg["scene"].get("target_name") and assets.get("target_visual_npz"):
            source = Path(assets["target_visual_npz"]).expanduser()
        else:
            raise ValueError(f"scene.use_fruit_hull requires a mesh for {name!r}")
        with np.load(repository_root / source, allow_pickle=False) as payload:
            vertices = np.asarray(payload["vertices"], dtype=np.float32)
            faces = np.asarray(payload["faces"], dtype=np.int32)
    digest = hashlib.sha256(vertices.tobytes()).hexdigest()[:16]
    path = cache_dir / "harvest_collision" / f"fruit_{digest}.obj"
    if not path.is_file():
        mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
        _export_mesh_once(path, mesh.convex_hull)
    return path


def _load_visual_mesh(
    path: Path,
    texture: np.ndarray,
    texture_path: Path,
    *,
    body_name: str,
    local_position: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> VisualMeshAsset:
    with np.load(path) as payload:
        vertices = np.asarray(payload["vertices"], dtype=np.float32)
        faces = np.asarray(payload["faces"], dtype=np.int32)
        normals = np.asarray(payload["normals"], dtype=np.float32)
        uvs = np.asarray(payload["uvs"], dtype=np.float32)
    if vertices.ndim != 2 or vertices.shape[1] != 3:
        raise ValueError(f"visual vertices must have shape (N,3): {path}")
    if faces.ndim != 2 or faces.shape[1] != 3:
        raise ValueError(f"visual faces must have shape (F,3): {path}")
    if normals.shape != vertices.shape or uvs.shape != (len(vertices), 2):
        raise ValueError(f"visual normals/UVs do not match vertices: {path}")
    return VisualMeshAsset(
        vertices=vertices,
        faces=faces,
        normals=normals,
        uvs=uvs,
        texture=texture,
        texture_path=texture_path,
        body_name=body_name,
        local_position=local_position,
    )


def _visual_submesh(
    asset: VisualMeshAsset,
    face_indices: np.ndarray,
    *,
    body_name: str,
) -> VisualMeshAsset:
    """Return one indexed visual subset while preserving normals and UV seams."""

    faces = np.asarray(asset.faces[face_indices], dtype=np.int32)
    used_vertices = np.unique(faces.reshape(-1))
    remap = np.full(len(asset.vertices), -1, dtype=np.int32)
    remap[used_vertices] = np.arange(len(used_vertices), dtype=np.int32)
    return VisualMeshAsset(
        vertices=np.asarray(asset.vertices[used_vertices], dtype=np.float32),
        faces=remap[faces],
        normals=np.asarray(asset.normals[used_vertices], dtype=np.float32),
        uvs=np.asarray(asset.uvs[used_vertices], dtype=np.float32),
        texture=asset.texture,
        texture_path=asset.texture_path,
        body_name=body_name,
    )


def _split_target_pedicel_visual(
    stem: VisualMeshAsset,
    attachment_local_point: np.ndarray,
) -> tuple[VisualMeshAsset, VisualMeshAsset | None]:
    """Isolate the green calyx for stem-tip deformation, keeping it stem-owned.

    The breakable interface is between the green calyx and the red fruit.
    The calyx must never inherit the harvested fruit body's transform.
    """

    faces = np.asarray(stem.faces, dtype=np.int32)
    edges = np.concatenate(
        (faces[:, (0, 1)], faces[:, (1, 2)], faces[:, (2, 0)]), axis=0
    )
    components = trimesh.graph.connected_components(
        edges,
        nodes=np.arange(len(stem.vertices)),
        min_len=1,
    )
    attachment = np.asarray(attachment_local_point, dtype=np.float64)
    selected_components: list[np.ndarray] = []
    for component in components:
        vertices = np.asarray(stem.vertices[component], dtype=np.float64)
        nearest = float(np.linalg.norm(vertices - attachment, axis=1).min())
        diagonal = float(np.linalg.norm(np.ptp(vertices, axis=0)))
        # The purchased asset stores the two target calyx surfaces as compact
        # disconnected components. The main branch also approaches the joint,
        # but its 20 cm extent keeps it out of this selection.
        if nearest <= 0.002 and diagonal <= 0.060:
            selected_components.append(np.asarray(component, dtype=np.int32))
    if not selected_components:
        return stem, None

    selected_components.sort(key=lambda values: int(values.min()))
    component_ids = np.full(len(stem.vertices), -1, dtype=np.int32)
    for index, component in enumerate(selected_components):
        component_ids[component] = index
    selected_faces = component_ids[faces[:, 0]]
    branch_face_indices = np.flatnonzero(selected_faces < 0)
    if len(branch_face_indices) == 0:
        raise ValueError("target pedicel split cannot consume the entire stem mesh")
    branch = _visual_submesh(
        stem,
        branch_face_indices,
        body_name="branch",
    )
    pedicel = _visual_submesh(
        stem,
        np.flatnonzero(selected_faces >= 0),
        body_name="branch",
    )
    return branch, pedicel


def load_optional_visual_assets(
    repository_root: Path, cfg: dict[str, Any]
) -> dict[str, VisualMeshAsset]:
    asset_cfg = cfg.get("assets", {})

    def resolve(value: str) -> Path:
        path = Path(value).expanduser()
        return path if path.is_absolute() else repository_root / path

    all_fruit_keys = (
        "fruit_visual_dir",
        "stem_visual_npz",
        "fruit_albedo_texture",
        "visual_metadata",
        "albedo_texture",
    )
    if all(asset_cfg.get(key) for key in all_fruit_keys):
        visual_dir = resolve(str(asset_cfg["fruit_visual_dir"]))
        stem_path = resolve(str(asset_cfg["stem_visual_npz"]))
        fruit_texture_path = resolve(str(asset_cfg["fruit_albedo_texture"]))
        stem_texture_path = resolve(str(asset_cfg["albedo_texture"]))
        metadata_path = resolve(str(asset_cfg["visual_metadata"]))
        required_paths = (
            visual_dir,
            stem_path,
            fruit_texture_path,
            stem_texture_path,
            metadata_path,
        )
        if not all(path.exists() for path in required_paths):
            return {}
        metadata = json.loads(metadata_path.read_text())
        fruit_names = tuple(str(name) for name in metadata["fruit_names"])
        target_name = str(
            cfg.get("scene", {}).get("target_name", metadata["target_name"])
        )
        support_name = str(
            cfg.get("scene", {}).get("support_name", metadata["support_name"])
        )
        if target_name == support_name or not {target_name, support_name} <= set(
            fruit_names
        ):
            raise ValueError(
                "visual target/support must be distinct names in metadata fruit_names"
            )
        fruit_paths = {
            name: visual_dir / f"{name}_visual.npz" for name in fruit_names
        }
        if not all(path.is_file() for path in fruit_paths.values()):
            return {}
        centres = metadata["part_centers_relative_to_target_m"]
        with Image.open(stem_texture_path) as image:
            stem_texture = np.asarray(image.convert("RGBA"), dtype=np.uint8).copy()
        with Image.open(fruit_texture_path) as image:
            fruit_texture = np.asarray(image.convert("RGBA"), dtype=np.uint8).copy()

        stem = _load_visual_mesh(
            stem_path,
            stem_texture,
            stem_texture_path,
            body_name="branch",
        )
        attachment_local_point = np.asarray(
            cfg.get("attachment", {}).get(
                "tomato_local_point", (0.0, 0.0, 0.0)
            ),
            dtype=np.float64,
        )
        branch, target_pedicel = _split_target_pedicel_visual(
            stem,
            attachment_local_point,
        )
        visuals = {"branch": branch}
        if target_pedicel is not None:
            visuals["target_pedicel"] = target_pedicel
        for fruit_name, path in fruit_paths.items():
            if fruit_name == target_name:
                visual_name, body_name, offset = (
                    "tomato",
                    "tomato",
                    (0.0, 0.0, 0.0),
                )
            elif fruit_name == support_name:
                visual_name, body_name, offset = (
                    "support_tomato",
                    "support_tomato",
                    (0.0, 0.0, 0.0),
                )
            else:
                visual_name, body_name = f"cluster_{fruit_name}", "branch"
                raw_offset = np.asarray(centres[fruit_name], dtype=np.float64)
                if raw_offset.shape != (3,) or not np.isfinite(raw_offset).all():
                    raise ValueError(f"invalid visual centre for {fruit_name!r}")
                offset = tuple(float(value) for value in raw_offset)
            visuals[visual_name] = _load_visual_mesh(
                path,
                fruit_texture,
                fruit_texture_path,
                body_name=body_name,
                local_position=offset,
            )
        return visuals

    names = {
        "tomato": asset_cfg.get("target_visual_npz"),
        "branch": asset_cfg.get("cluster_visual_npz"),
    }
    support_value = asset_cfg.get("support_visual_npz")
    if support_value:
        names["support_tomato"] = support_value
    texture_value = asset_cfg.get("albedo_texture")
    if not all(names.values()) or not texture_value:
        return {}

    paths = {name: resolve(str(value)) for name, value in names.items()}
    texture_path = resolve(str(texture_value))
    if not texture_path.is_file() or not all(path.is_file() for path in paths.values()):
        return {}
    with Image.open(texture_path) as image:
        texture = np.asarray(image.convert("RGBA"), dtype=np.uint8).copy()
    return {
        name: _load_visual_mesh(
            path,
            texture,
            texture_path,
            body_name=name,
        )
        for name, path in paths.items()
    }


def _sensor_force_N(sensor: Any) -> float:
    values = np.asarray(sensor.total_force.numpy(), dtype=np.float32).reshape(-1, 3)
    return float(np.linalg.norm(values, axis=1).sum())


def _counterpart_force_N(sensor: Any) -> float:
    """Read only specified counterparts; total_force includes OTHER contacts."""
    if sensor.force_matrix is None:
        raise ValueError('filtered contact evidence requires per-counterpart contact forces')
    values = np.asarray(sensor.force_matrix.numpy(), dtype=np.float32).reshape(-1, 3)
    return float(np.linalg.norm(values, axis=1).sum())


def _make_tactile_sensor(config, solver, robot, worlds=1):
    from litchisim.sensor import (
        MeshTactileSensor,
        TactileGridConfig,
        fit_tactile_surface_grid,
    )

    if not config.get("enabled", False):
        return None
    template = TactileGridConfig(
        requires_grad=False, bidirectional=True,
        **{key: value for key, value in config.items() if key != "enabled"},
    )
    # These are the model's body IDs, not indices in the controller's part list.
    body_ids = {solver.body_label(i): solver._body_indices[i] for i in range(solver.n_bodies)}
    grids = {}
    for side, hand in (("left", robot.left), ("right", robot.right)):
        for finger in robot.tactile_fingers:
            name = robot.tactile_body_name(side, finger)
            pad = hand.tactile_parts[finger]
            grids[name] = fit_tactile_surface_grid(pad.vertices, pad.normal_local, template)
    robot_bodies = {part.name for part in robot.collision_parts}
    sensing = np.array([body_ids[name] for name in grids])
    counterparts = np.array([i for name, i in body_ids.items() if name not in robot_bodies])
    offsets = np.arange(worlds)[:, None] * solver.n_bodies
    if worlds > 1:
        # Share the ten calibrated grids. Each pad has its own output field.
        grids = {f"{world}/{name}": grid for world in range(worlds) for name, grid in grids.items()}
    return MeshTactileSensor(
        solver.model, sensor_names=tuple(grids),
        sensing_body_indices=(offsets + sensing).ravel(),
        counterpart_body_indices=(offsets + counterparts).ravel(),
        grid_config=grids,
    )


class _TomatoScene:
    def __init__(
        self,
        cfg: dict[str, Any],
        assets: dict[str, Path],
        visual_meshes: dict[str, VisualMeshAsset],
        *,
        device: str,
        repository_root: Path,
        cache_dir: Path,
        batch_worlds: int | None = None,
    ) -> None:
        self.worlds = batch_worlds or 1
        self.cfg = cfg
        self.scene_cfg = cfg["scene"]
        self.task_cfg = cfg["task"]
        self.update_newton_visuals = bool(cfg.get("render", {}).get("update_newton_visuals", True))
        if not self.update_newton_visuals and any(
            cfg.get(key, {}).get("sensor", {}).get("enabled", False)
            for key in ("camera", "wrist_cameras")
        ):
            raise ValueError("Newton RGB-D sensors require render.update_newton_visuals")
        self.device = str(device)
        visual_meshes = dict(visual_meshes)
        self.visual_meshes = visual_meshes
        from .target_pedicel import TargetPedicel
        self.flexible_pedicel = TargetPedicel.from_config(cfg, repository_root)
        if self.flexible_pedicel is not None and visual_meshes:
            self.flexible_pedicel.prepare_visual(visual_meshes)
        from .multi_harvest import prepare_fruits
        self.cluster = None
        self.controller = None
        self._pending_observation = False
        self._move_support = 0
        self.elapsed_s = 0.0
        device_control = cfg["robot"].get("device_control", False)
        if self.scene_cfg.get("interactive_cluster", False):
            from .cluster import SupportedCluster
            self.cluster = SupportedCluster(cfg, repository_root, visual_meshes, self.flexible_pedicel)
            extra_fruits = self.cluster.extras
        else:
            extra_fruits = prepare_fruits(cfg, visual_meshes, repository_root)
        self.harvest_sequence = None
        scene = self.scene_cfg
        sim = cfg["sim"]
        attachment = cfg["attachment"]
        solver_cfg = cfg["solver"]
        contact_cfg = cfg["contact"]

        self.tomato_start = np.asarray(scene["tomato_position"], dtype=np.float32)
        self.anchor = np.asarray(scene["stem_anchor"], dtype=np.float32)
        self.anchor_start = self.anchor.copy()
        cluster_quaternion = np.asarray(
            scene.get("cluster_quaternion_xyzw", (0.0, 0.0, 0.0, 1.0)),
            dtype=np.float64,
        )
        if cluster_quaternion.shape != (4,) or not np.isfinite(
            cluster_quaternion
        ).all():
            raise ValueError(
                "scene.cluster_quaternion_xyzw must be a finite XYZW quaternion"
            )
        try:
            self.cluster_quaternion_xyzw = Rotation.from_quat(
                cluster_quaternion
            ).as_quat().astype(np.float32)
        except ValueError as exc:
            raise ValueError(
                "scene.cluster_quaternion_xyzw must be nonzero"
            ) from exc
        self.support_position = self.tomato_start + np.asarray(
            scene["support_tomato_offset_m"], dtype=np.float32
        )
        self.support_position_start = self.support_position.copy()
        if scene.get("support_mode", "fruit") not in {"fruit", "main_stem", "stem_and_fruit"}:
            raise ValueError("scene.support_mode must be fruit, main_stem, or stem_and_fruit")
        self.main_stem_grasp = scene.get("support_mode", "fruit") in {"main_stem", "stem_and_fruit"}
        self.stem_and_fruit = scene.get("support_mode") == "stem_and_fruit"
        self.bunch_wrap_control = bool(cfg['task'].get('bunch_wrap_control', False))
        self.stem_pinch_control = bool(cfg["task"].get("stem_pinch_control", False))
        self.stem_grasp_local = np.asarray(
            scene.get("stem_grasp_offset_m", scene["branch_collision_center_offset_m"]),
            dtype=np.float64,
        )
        self.stem_grasp_position = self.tomato_start + Rotation.from_quat(
            self.cluster_quaternion_xyzw
        ).apply(self.stem_grasp_local)
        self.cluster_offset = np.zeros(3, dtype=np.float32)
        self.previous_cluster_offset = self.cluster_offset.copy()
        self.robot = DualWuji2PickRobot.from_scene_config(cfg, repository_root=repository_root)
        self.camera = Gemini435LeCamera(dict(cfg.get("camera", {}) or {}))
        self.wrist_cameras = Gemini305WristCameras(
            dict(cfg.get("wrist_cameras", {}) or {})
        )
        self.camera_sensor_enabled = bool(
            self.camera.sensor_cfg.get("enabled", True)
        )
        self.wrist_camera_sensor_enabled = bool(
            self.wrist_cameras.sensor_cfg.get("enabled", False)
        )
        self.left_tcp = self.robot.default_left_tcp.copy()
        self.right_tcp = self.robot.default_right_tcp.copy()
        self.left_grip = 0.0
        self.right_grip = 0.0
        self.joint_control = bool(cfg['robot'].get('joint_policy_control', False))
        self.joint_target = self.robot.joint_q().astype(float)
        self.joint_motion = None
        if self.joint_control:
            from .joint_control import JointMotionLimiter, JointMotionLimits
            lo, hi = self.robot.joint_limits()
            self.joint_motion = JointMotionLimiter(self.joint_target, lo, hi,
                JointMotionLimits(**cfg['robot']['joint_motion_limits']),
                jump_stop_enabled=cfg['robot'].get('joint_jump_stop_enabled', True))
        self.command = np.zeros(10, dtype=np.float32)
        self.detached = False
        self.max_attachment_load = 0.0
        self.max_harvest_distance = 0.0
        self.left_contact_force_N = np.zeros(5, dtype=np.float32)
        self.left_target_contact_force_N = np.zeros(5, dtype=np.float32)
        self.right_contact_force_N = np.zeros(5, dtype=np.float32)
        self.right_stem_contact_force_N = np.zeros(5, dtype=np.float32)
        self.support_force_indices = [
            self.robot.tactile_fingers.index(finger)
            for finger in self.robot.right_force_fingers
        ]
        self.wrap_contact_targets = None
        if self.bunch_wrap_control:
            from .bunch_wrap import contact_targets
            self.wrap_contact_targets = contact_targets(self.task_cfg, self.robot.right_force_fingers)
        contact_fingers = self.task_cfg.get("minimum_support_contact_fingers", 2)
        if (isinstance(contact_fingers, bool)
                or not isinstance(contact_fingers, int)
                or not 2 <= contact_fingers <= len(self.support_force_indices)):
            raise ValueError("minimum_support_contact_fingers must be an integer between 2 and the support finger count")
        for key, default in (("minimum_support_finger_contact_N", 0.5),
                             ("support_contact_gain_s_N", 0.03),
                             ("support_free_closure_rate_s", 0.5),
                             ("harvest_retention_contact_target_N",
                              self.task_cfg.get("harvest_contact_target_N", 3.0))):
            value = float(self.task_cfg.get(key, default))
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(f"{key} must be finite and positive")
        minimum_wrap = float(self.task_cfg.get("minimum_support_wrap_closure", 0.0))
        if (not np.isfinite(minimum_wrap) or minimum_wrap < 0.0
                or minimum_wrap > float(self.task_cfg.get("support_maximum_closure", 1.15))):
            raise ValueError("minimum_support_wrap_closure must be between zero and support_maximum_closure")
        if minimum_wrap > 0.0 and not any(
            f in ("middle", "ring", "pinky") for f in self.robot.right_force_fingers
        ):
            raise ValueError("minimum_support_wrap_closure requires a supporting middle, ring, or pinky finger")
        self.right_grasp_force_ema = np.zeros(len(self.support_force_indices))
        self.right_support_fruit_force_ema = np.zeros(len(self.support_force_indices))
        self.left_grasp_force_ema = np.zeros(3)
        self.peak_contact_force_N = 0.0
        self.attachment_force_N = 0.0
        self.attachment_torque_Nm = 0.0
        self.attachment_raw_load = 0.0
        self.attachment_load = 0.0
        self.grasp_hold_steps = 0
        self.retention_steps = 0
        self.support_engaged = False
        self.support_lost = False
        self.support_contact_steps = 0
        self.branch_reaction_force = np.zeros(3)
        self.branch_reaction_torque = np.zeros(3)
        self.grasp_confirmed = False
        self.left_retention = 0.0
        self.success_achieved = False

        collision_assets: dict[str, Path] = {}
        for part in self.robot.collision_parts:
            path = cache_dir / "wuji2_collision" / f"{part.name}.obj"
            _export_mesh_once(
                path,
                trimesh.Trimesh(
                    vertices=part.vertices, faces=part.faces, process=False
                ),
            )
            collision_assets[part.name] = path

        initial_poses = self.robot.collision_poses()
        branch_colliders = [assets["branch"]]
        fruit_shape_names = {scene['support_name']: 'support_tomato_collision_000'}
        if self.main_stem_grasp:
            # Separate convex shapes preserve gaps around the stem. The ten
            # non-selected fruits contribute both weight and distributed inertia.
            for name, visual in visual_meshes.items():
                if not name.startswith("cluster_") or visual.body_name != "branch":
                    continue
                mesh = trimesh.Trimesh(
                    vertices=visual.vertices, faces=visual.faces, process=False
                ).convex_hull
                mesh.apply_translation(visual.local_position)
                path = cache_dir / "bunch_collision" / f"{name}.obj"
                _export_mesh_once(path, mesh)
                fruit_shape_names[name.removeprefix('cluster_')] = f'branch_collision_{len(branch_colliders):03d}'
                branch_colliders.append(path)
            if len(branch_colliders) != 11 - len(extra_fruits):
                raise ValueError("main_stem mode requires all ten remaining fruit assets")
        bodies = [
            RigidBodySpec(
                name="branch",
                mesh_path=assets["branch"],
                init_pos=tuple(float(value) for value in self.tomato_start),
                init_quat_xyzw=tuple(
                    float(value) for value in self.cluster_quaternion_xyzw
                ),
                kinematic=not self.main_stem_grasp,
                center_origin=False,
                collision_mesh_paths=tuple(branch_colliders),
                collision_geometry_kinds=("convex_hull",) * len(branch_colliders),
                mass_kg=(float(scene.get("branch_mass_kg", 0.01))
                         + (10 - len(extra_fruits)) * float(scene["tomato_mass_kg"])),
                collision_mass_fractions=((float(scene.get("branch_mass_kg", 0.01)),)
                                         + (float(scene["tomato_mass_kg"]),) * (10 - len(extra_fruits))
                                         if self.main_stem_grasp else None),
                friction=(tuple(float(v) for v in scene["hand_friction"])
                          if self.main_stem_grasp else (0.8, 0.01, 0.001)),
                color=(0.16, 0.48, 0.12),
                render_collision="branch" not in visual_meshes,
            ),
            # The right hand presses this fruit. In the interactive cluster
            # it can also separate under a qualifying pinch and overload.
            RigidBodySpec(
                name="support_tomato",
                mesh_path=assets.get("support_hull", assets["tomato"]),
                center_origin=self.cluster is None,
                init_pos=tuple(float(value) for value in self.support_position),
                init_quat_xyzw=tuple(
                    float(value) for value in self.cluster_quaternion_xyzw
                ),
                kinematic=False,
                collision_geometry_kinds=("convex_hull",),
                mass_kg=float(scene["tomato_mass_kg"]),
                friction=tuple(float(value) for value in scene["tomato_friction"]),
                color=(0.76, 0.045, 0.035),
                render_collision="support_tomato" not in visual_meshes,
            ),
            RigidBodySpec(
                name="tomato",
                mesh_path=assets["target_tomato"],
                init_pos=tuple(float(value) for value in self.tomato_start),
                init_quat_xyzw=tuple(
                    float(value) for value in self.cluster_quaternion_xyzw
                ),
                kinematic=False,
                center_origin=False,
                collision_geometry_kinds=("convex_hull",),
                mass_kg=float(scene["tomato_mass_kg"]),
                friction=tuple(float(value) for value in scene["tomato_friction"]),
                color=(0.88, 0.035, 0.025),
                render_collision="tomato" not in visual_meshes,
            ),
        ]
        extra_positions = {}
        for name, extra in extra_fruits.items():
            collision_path = _fruit_hull_path(
                repository_root, cache_dir, cfg, visual_meshes.get(f"cluster_{name}"), name
            )
            position = self.tomato_start + Rotation.from_quat(self.cluster_quaternion_xyzw).apply(extra['offset'])
            extra_positions[extra['body']] = position
            bodies.append(RigidBodySpec(
                name=extra['body'], mesh_path=collision_path, init_pos=tuple(position),
                init_quat_xyzw=tuple(self.cluster_quaternion_xyzw), kinematic=False,
                center_origin=False, collision_geometry_kinds=('convex_hull',),
                mass_kg=float(scene['tomato_mass_kg']),
                friction=tuple(scene['tomato_friction']), render_collision=False,
            ))
        for part in self.robot.collision_parts:
            position, quaternion = initial_poses[part.name]
            bodies.append(
                RigidBodySpec(
                    name=part.name,
                    mesh_path=collision_assets[part.name],
                    init_pos=tuple(float(value) for value in position),
                    init_quat_xyzw=tuple(float(value) for value in quaternion),
                    kinematic=True,
                    center_origin=False,
                    collision_geometry_kinds=("convex_hull",),
                    friction=tuple(float(value) for value in scene["hand_friction"]),
                    color=(0.94, 0.48, 0.30),
                    render_collision=False,
                )
            )
        self.tableware = None
        if cfg.get("tableware", {}).get("enabled", False):
            self.tableware = Tableware(cfg["tableware"])
            if (cfg["tableware"].get("tabletop", {}).get("enabled", False)
                    and not np.isclose(self.tableware.floor-self.tableware.wall,
                                       float(solver_cfg.get("ground_z", 0.)), atol=1e-7, rtol=0.)):
                raise ValueError("tabletop reuses ground contact: ground_z must equal floor_top_z_m - wall_thickness_m")
            fixture_paths = self.tableware.export(cache_dir)
            self.tableware.apply_tabletop_gain(
                cfg.get("collection_appearance", {}).get("tabletop_gain", 1.)
            )
            for fixture in self.tableware.fixtures:
                visual_path, hulls = fixture_paths[fixture.name]
                if hulls:
                    bodies.append(RigidBodySpec(
                        name=f"tableware/{fixture.name}", mesh_path=visual_path,
                        kinematic=True, center_origin=False,
                        collision_mesh_paths=hulls,
                        collision_geometry_kinds=("convex_hull",) * len(hulls),
                        friction=tuple(solver_cfg.get("ground_friction", (1., 0., 0.))),
                        render_collision=False,
                    ))
        initial_visual_positions = {
            **extra_positions,
            "branch": self.tomato_start,
            "tomato": self.tomato_start,
            "support_tomato": self.support_position,
        }
        cluster_rotation = Rotation.from_quat(self.cluster_quaternion_xyzw)
        from .collection import fruit_tint
        visuals = [
            RigidVisualSpec(
                name=f"{name}_detailed_visual",
                color=fruit_tint(name, self.cfg),
                vertices=visual.vertices,
                indices=visual.faces,
                normals=(None if name.startswith("flexible_") else visual.normals),
                uvs=visual.uvs,
                texture=visual.texture_path,
                init_pos=tuple(
                    float(value)
                    for value in (
                        initial_visual_positions[visual.body_name]
                        + cluster_rotation.apply(
                            np.asarray(visual.local_position, dtype=np.float32)
                        )
                    )
                ),
                init_quat_xyzw=tuple(
                    float(value) for value in self.cluster_quaternion_xyzw
                ),
            )
            for name, visual in visual_meshes.items()
        ]
        self.indoor_visuals = kitchen_visuals(cfg)
        visuals.extend(self.indoor_visuals)
        if self.tableware is not None:
            visuals.extend(RigidVisualSpec(
                name=f"tableware/{f.name}_visual", vertices=f.mesh.vertices,
                indices=f.mesh.faces, color=f.color,
            ) for f in self.tableware.fixtures)
        visuals.extend(
            RigidVisualSpec(
                name=part.name,
                vertices=part.vertices,
                indices=part.faces,
                color=part.color,
                init_pos=tuple(float(value) for value in part.position),
                init_quat_xyzw=tuple(
                    float(value) for value in part.quaternion_xyzw
                ),
            )
            for part in self.camera.visual_parts
        )
        wrist_poses = self.robot.tcp_poses()
        self.camera_wrist_visual_names = tuple(
            part.name for part in self.wrist_cameras.visual_parts
        )
        for part in self.wrist_cameras.visual_parts:
            position, quaternion = self.wrist_cameras.visual_pose(
                part, wrist_poses
            )
            visuals.append(
                RigidVisualSpec(
                    name=part.name,
                    vertices=part.vertices,
                    indices=part.faces,
                    color=part.color,
                    init_pos=tuple(float(value) for value in position),
                    init_quat_xyzw=tuple(
                        float(value) for value in quaternion
                    ),
                )
            )
        self.camera_robot_visual_names: tuple[str, ...] = ()
        if self.camera_sensor_enabled or self.wrist_camera_sensor_enabled:
            self.camera_robot_visual_names = tuple(
                f"camera_scene/{part.name}" for part in self.robot.visual_parts
            )
            for name, part in zip(
                self.camera_robot_visual_names,
                self.robot.visual_parts,
                strict=True,
            ):
                position, quaternion = self.robot.visual_pose(part)
                # Each visual part has one material. Averaging a whole link
                # blended white shells with red markings and dark connectors.
                color = part.vertex_colors[0]
                visuals.append(
                    RigidVisualSpec(
                        name=name,
                        vertices=part.vertices,
                        indices=part.faces,
                        color=tuple(float(value) for value in color),
                        init_pos=tuple(float(value) for value in position),
                        init_quat_xyzw=tuple(
                            float(value) for value in quaternion
                        ),
                    )
                )
        contact = RigidContactConfig(
            mu=float(contact_cfg["mu"]),
            ke=float(contact_cfg["ke"]),
            kd=float(contact_cfg["kd"]),
            kh=float(contact_cfg.get("kh", 1.0e6)),
            gap=float(contact_cfg["gap"]),
            margin=float(contact_cfg.get("margin", 0.0)),
            is_hydroelastic=bool(contact_cfg.get("is_hydroelastic", False)),
        )
        wrap_shapes = None
        if self.bunch_wrap_control:
            from .bunch_wrap import support_shapes
            wrap_shapes = support_shapes(fruit_shape_names, scene['support_fruit_names'], scene['target_name'])
        sensors = []
        # The cluster sensor supplies all pad/link totals and fruit pairs in
        # one matrix. The older presets still need their separate sensors.
        pairs = (("left", "tomato"), ("right", "support_tomato"))
        for side, counterpart in (() if device_control else pairs):
            for finger in self.robot.tactile_fingers:
                body_name = self.robot.tactile_body_name(side, finger)
                sensors.append(
                    RigidContactSensorSpec(
                        name=f"{body_name}_contact",
                        sensing_bodies=([body_name, f"{side}_wuji2_{finger}_distal"]
                                        if side == "left" or (side == "right" and (self.stem_and_fruit or self.stem_pinch_control))
                                        else body_name),
                        counterpart_bodies=(None if side == 'right' and self.bunch_wrap_control
                                            else ["branch", "support_tomato"] if side == "right" and self.stem_and_fruit
                                            else None if side == "right" and self.main_stem_grasp
                                            else counterpart),
                        counterpart_shapes=(wrap_shapes if side == 'right' and self.bunch_wrap_control
                                            else "branch_collision_000"
                                            if side == "right" and self.main_stem_grasp and not self.stem_and_fruit
                                            else None),
                        measure_total=True,
                    )
                )
                if side == "right" and self.main_stem_grasp:
                    sensors.append(RigidContactSensorSpec(
                        name=f"{body_name}_stem_contact",
                        sensing_bodies=[body_name, f"right_wuji2_{finger}_distal"],
                        counterpart_shapes="branch_collision_000", measure_total=True,
                    ))
                if side == "right" and (self.stem_pinch_control or self.bunch_wrap_control):
                    sensors.append(RigidContactSensorSpec(
                        name=f"{body_name}_bunch_contact",
                        sensing_bodies=[body_name, f"right_wuji2_{finger}_distal"],
                        counterpart_bodies=["branch", "tomato", "support_tomato"],
                        measure_total=True,
                    ))
                if side == 'right' and self.bunch_wrap_control:
                    sensors.append(RigidContactSensorSpec(
                        name=f'{body_name}_support_fruit_contact',
                        sensing_bodies=[body_name, f'right_wuji2_{finger}_distal'],
                        counterpart_shapes=wrap_shapes[1:], measure_total=True))
        if self.cluster is not None:
            sensors.append(self.cluster.contact_spec(self.robot))
        for name, extra in (() if self.cluster is not None else extra_fruits.items()):
            for finger in self.robot.tactile_fingers:
                body = self.robot.tactile_body_name('left', finger)
                sensors.append(RigidContactSensorSpec(
                    name=f'{body}_{name}_contact',
                    sensing_bodies=[body, f'left_wuji2_{finger}_distal'],
                    counterpart_bodies=extra['body'], measure_total=True,
                ))
        if batch_worlds is not None:
            from .cluster_dynamics import ClusterDynamics

            (pinches,) = sensors
            with wp.ScopedDevice(self.device):
                self.solver = ClusterDynamics(cfg, bodies, contact, pinches, self.worlds)
        else:
            with wp.ScopedDevice(self.device):
                self.solver = NewtonRigidSolver(
                    bodies,
                    visuals=visuals,
                    dt=float(sim["dt"]),
                    substeps=int(sim["substeps"]),
                    gravity=tuple(float(value) for value in sim["gravity"]),
                    contact=contact,
                    contact_sensors=sensors,
                    ground_z=float(solver_cfg.get("ground_z", 0.0)),
                    # Hide the infinite tabletop support before render BVHs are
                    # built, so the kitchen floor and legs remain camera-visible.
                    ground_visible=not (
                        self.indoor_visuals and self.tableware is not None
                        and cfg["tableware"].get("tabletop", {}).get("enabled", False)
                    ),
                    ground_friction=tuple(
                        float(value)
                        for value in solver_cfg.get("ground_friction", (1.0, 0.0, 0.0))
                    ),
                    solver_kind=str(solver_cfg["backend"]),
                    xpbd_iterations=int(solver_cfg.get("xpbd_iterations", 12)),
                    mujoco_iterations=int(solver_cfg.get("mujoco_iterations", 15)),
                    mujoco_ls_iterations=int(solver_cfg.get("mujoco_ls_iterations", 40)),
                    rigid_contact_max=int(solver_cfg.get("rigid_contact_max", 512)),
                    broad_phase=str(solver_cfg.get("broad_phase", "sap")),
                    use_capture=bool(solver_cfg.get("use_capture", False)),
                )
        self.indices = {
            self.solver.body_label(index): index for index in range(self.solver.n_bodies)
        }
        self.tactile_sensor = _make_tactile_sensor(cfg.get("tactile_field", {}), self.solver, self.robot, self.worlds)
        self.tomato_index = self.indices["tomato"]
        self.support_index = self.indices["support_tomato"]
        self.branch_index = self.indices["branch"]
        self.branch_com_local = self.solver.model.body_com.numpy()[
            self.solver._body_indices[self.branch_index]
        ].copy()
        self.branch_fruit_vertices = np.concatenate([
            v.vertices + np.asarray(v.local_position)
            for name, v in visual_meshes.items() if name.startswith("cluster_") and v.body_name == "branch"
        ]) if self.main_stem_grasp else np.empty((0, 3))
        self.driven_names = tuple(part.name for part in self.robot.collision_parts)
        self.driven_indices = tuple(self.indices[name] for name in self.driven_names)
        self.left_sensors = () if device_control else tuple(
            self.solver.contact_sensors[
                f"{self.robot.tactile_body_name('left', finger)}_contact"
            ]
            for finger in self.robot.tactile_fingers
        )
        self.right_sensors = () if device_control else tuple(
            self.solver.contact_sensors[
                f"{self.robot.tactile_body_name('right', finger)}_contact"
            ]
            for finger in self.robot.tactile_fingers
        )
        self.right_stem_sensors = tuple(
            self.solver.contact_sensors[f"{self.robot.tactile_body_name('right', finger)}_stem_contact"]
            for finger in self.robot.tactile_fingers
        ) if self.main_stem_grasp else ()
        self.right_bunch_sensors = tuple(
            self.solver.contact_sensors[f"{self.robot.tactile_body_name('right', finger)}_bunch_contact"]
            for finger in self.robot.tactile_fingers
        ) if self.stem_pinch_control or self.bunch_wrap_control else ()
        self.right_support_fruit_sensors = tuple(
            self.solver.contact_sensors[f'{self.robot.tactile_body_name("right", finger)}_support_fruit_contact']
            for finger in self.robot.tactile_fingers
        ) if self.bunch_wrap_control else ()
        self.params = AttachmentParams(
            anchor=self.anchor.astype(np.float64),
            local_point=np.asarray(attachment["tomato_local_point"], dtype=np.float64),
            break_direction_world=np.asarray(
                attachment["break_direction_world"], dtype=np.float64
            ),
            axial_stiffness=float(attachment["axial_stiffness_N_m"]),
            lateral_stiffness=float(attachment["lateral_stiffness_N_m"]),
            axial_damping=float(attachment["axial_damping_N_s_m"]),
            lateral_damping=float(attachment["lateral_damping_N_s_m"]),
            bending_stiffness=float(attachment["bending_stiffness_Nm_rad"]),
            torsional_stiffness=float(attachment["torsional_stiffness_Nm_rad"]),
            bending_damping=float(attachment["bending_damping_Nm_s_rad"]),
            torsional_damping=float(attachment["torsional_damping_Nm_s_rad"]),
            break_force_N=float(attachment["break_force_N"]),
            break_torque_Nm=float(attachment["break_torque_Nm"]),
            rest_quaternion_xyzw=np.asarray(
                attachment.get("rest_quaternion_xyzw", (0.0, 0.0, 0.0, 1.0)),
                dtype=np.float64,
            ),
        )
        self.attachment_failure = _AttachmentFailureState(
            dt=float(sim["dt"]),
            ema_time_constant_s=float(attachment["break_ema_time_constant_s"]),
            minimum_overload_s=float(attachment["minimum_break_overload_s"]),
        )
        support_attachment = cfg["support_attachment"]
        self.support_params = AttachmentParams(
            anchor=self.support_position.astype(np.float64),
            local_point=np.zeros(3, dtype=np.float64),
            break_direction_world=np.asarray((0.0, 0.0, 1.0), dtype=np.float64),
            axial_stiffness=float(support_attachment["linear_stiffness_N_m"]),
            lateral_stiffness=float(support_attachment["linear_stiffness_N_m"]),
            axial_damping=float(support_attachment["linear_damping_N_s_m"]),
            lateral_damping=float(support_attachment["linear_damping_N_s_m"]),
            bending_stiffness=float(
                support_attachment["torsional_stiffness_Nm_rad"]
            ),
            torsional_stiffness=float(
                support_attachment["torsional_stiffness_Nm_rad"]
            ),
            bending_damping=float(
                support_attachment["torsional_damping_Nm_s_rad"]
            ),
            torsional_damping=float(
                support_attachment["torsional_damping_Nm_s_rad"]
            ),
            break_force_N=float("inf"),
            break_torque_Nm=float("inf"),
            rest_quaternion_xyzw=self.cluster_quaternion_xyzw.astype(np.float64),
        )
        initial_rotation = Rotation.from_quat(self.cluster_quaternion_xyzw)
        self.anchor_local = initial_rotation.inv().apply(self.anchor_start - self.tomato_start)
        self.support_local = initial_rotation.inv().apply(self.support_position_start - self.tomato_start)
        self.break_axis_local = initial_rotation.inv().apply(self.params.break_direction_world)
        self.previous_positions = np.stack(
            [initial_poses[name][0] for name in self.driven_names]
        ).astype(np.float32)
        self.previous_quaternions = np.stack(
            [initial_poses[name][1] for name in self.driven_names]
        ).astype(np.float32)
        if self.cluster is not None:
            self.cluster.bind(self)
        elif extra_fruits:
            from .multi_harvest import HarvestSequence
            self.harvest_sequence = HarvestSequence(self, extra_fruits)
        self._signals: dict[str, np.ndarray | float] = {}
        if batch_worlds is None:
            if self.cluster is not None:
                self.cluster.observe(self)
            else:
                self._update_pedicel_geometry()
            self.refresh()
        if device_control:
            if self.cluster is None:
                raise ValueError("robot.device_control requires scene.interactive_cluster")
            from .device_control import DeviceControl
            from .device_feedback import Observations

            self.controller = DeviceControl(self)
            self.observations = Observations(self)
            if batch_worlds is None:
                self.observations.update(self, 0.0)

    @property
    def physics_dt(self) -> float:
        return self.solver.dt

    @staticmethod
    def _rotate_world_z(quaternion: np.ndarray, angle: float) -> np.ndarray:
        rotation = Rotation.from_rotvec((0.0, 0.0, float(angle))) * Rotation.from_quat(
            quaternion
        )
        return rotation.as_quat()

    def set_robot_state(
        self,
        left_tcp: np.ndarray,
        right_tcp: np.ndarray,
        left_grip: float,
        right_grip: float,
    ) -> None:
        self.left_tcp = np.asarray(left_tcp, dtype=np.float64).copy()
        self.right_tcp = np.asarray(right_tcp, dtype=np.float64).copy()
        self.left_grip = float(np.clip(left_grip, 0.0, 1.0))
        self.right_grip = float(np.clip(right_grip, 0.0, 1.0))
        self.command.fill(0.0)
        if self.controller is not None:
            self.controller.set_goals(self.left_tcp, self.right_tcp, (self.left_grip, self.right_grip))

    def set_cluster_offset(self, offset: np.ndarray) -> None:
        value = np.asarray(offset, dtype=np.float32)
        if value.shape != (3,) or not np.isfinite(value).all():
            raise ValueError("cluster carrier offset must be a finite XYZ vector")
        if self.main_stem_grasp:
            raise ValueError("main_stem bunch is dynamic; command the right wrist instead")
        self.cluster_offset = value.copy()
        # One change of velocity followed by a stationary boundary.
        self._move_support = 2

    def set_left_retention(self, amount: float) -> None:
        if not np.isfinite(amount):
            raise ValueError("left-hand retention command must be finite")
        self.left_retention = float(np.clip(amount, 0.0, 1.0))

    def _drive_cluster(self) -> None:
        """Move the supported bunch and both attachment anchors together."""

        if self.main_stem_grasp:
            position, quaternion = self.solver.body_pose(self.branch_index)
            rotation = Rotation.from_quat(quaternion)
            self.cluster_offset = position - self.tomato_start
            self.anchor = position + rotation.apply(self.anchor_local)
            self.support_position = position + rotation.apply(self.support_local)
            self.stem_grasp_position = position + rotation.apply(self.stem_grasp_local)
            self.params.anchor[:] = self.anchor
            self.params.break_direction_world[:] = rotation.apply(self.break_axis_local)
            self.params.rest_quaternion_xyzw[:] = quaternion
            self.support_params.anchor[:] = self.support_position
            self.support_params.rest_quaternion_xyzw[:] = quaternion
            return

        position = self.tomato_start + self.cluster_offset
        linear_velocity = (
            self.cluster_offset - self.previous_cluster_offset
        ) / self.physics_dt
        self.solver.set_kinematic_poses(
            (self.branch_index,),
            position[None, :],
            self.cluster_quaternion_xyzw[None, :],
            linear_velocities=linear_velocity[None, :],
            angular_velocities=np.zeros((1, 3), dtype=np.float32),
        )
        self.anchor = self.anchor_start + self.cluster_offset
        self.support_position = self.support_position_start + self.cluster_offset
        self.params.anchor[:] = self.anchor
        self.support_params.anchor[:] = self.support_position
        self.previous_cluster_offset = self.cluster_offset.copy()

    def _integrate_command(self) -> None:
        robot_cfg = self.cfg["robot"]
        left_min = np.asarray(robot_cfg["left_workspace_min"], dtype=np.float64)
        left_max = np.asarray(robot_cfg["left_workspace_max"], dtype=np.float64)
        right_min = np.asarray(robot_cfg["right_workspace_min"], dtype=np.float64)
        right_max = np.asarray(robot_cfg["right_workspace_max"], dtype=np.float64)
        self.left_tcp[:3] = np.clip(
            self.left_tcp[:3] + self.command[:3] * self.physics_dt,
            left_min,
            left_max,
        )
        self.left_tcp[3:] = self._rotate_world_z(
            self.left_tcp[3:], float(self.command[3]) * self.physics_dt
        )
        self.left_grip = float(
            np.clip(self.left_grip + self.command[4] * self.physics_dt, 0.0, 1.0)
        )
        self.right_tcp[:3] = np.clip(
            self.right_tcp[:3] + self.command[5:8] * self.physics_dt,
            right_min,
            right_max,
        )
        self.right_tcp[3:] = self._rotate_world_z(
            self.right_tcp[3:], float(self.command[8]) * self.physics_dt
        )
        self.right_grip = float(
            np.clip(self.right_grip + self.command[9] * self.physics_dt, 0.0, 1.0)
        )

    def _drive_harvest_fingers(self) -> None:
        if (self.task_cfg.get("harvest_contact_control", False) and not self.support_lost
                and not getattr(self.robot, "hand_collision_blocked", False)):
            if self.robot.left_force_closure is None:
                self.robot.left_force_closure = np.zeros(3)
            alpha = 1.0 - np.exp(-self.physics_dt / 0.03)
            self.left_grasp_force_ema += alpha * (
                self.left_contact_force_N[:3] - self.left_grasp_force_ema
            )
            # Stop each finger independently at contact while the other two
            # finish enclosing the fruit. Do not push it with a timed closure.
            target = float(self.task_cfg.get("harvest_contact_target_N", 3.0))
            if self.detached:
                target = float(self.task_cfg.get("harvest_retention_contact_target_N", target))
            error = target - self.left_grasp_force_ema
            rate = np.where(self.left_grasp_force_ema < 0.1, 0.5,
                            np.clip(0.015 * error, -0.5, 0.5))
            self.robot.left_force_closure[:] = np.clip(
                self.robot.left_force_closure + self.physics_dt * rate,
                0.0, 1.15 * self.left_grip,
            )

    def _drive_tcp_targets(self) -> None:
        previous_left_closure = (None if self.robot.left_force_closure is None
                                 else self.robot.left_force_closure.copy())
        previous_right_closure = (None if self.robot.right_force_closure is None
                                  else self.robot.right_force_closure.copy())
        self._drive_harvest_fingers()
        if (self.stem_and_fruit or self.stem_pinch_control) and not self.support_lost and not self.robot.hand_collision_blocked:
            if self.robot.right_force_closure is None:
                self.robot.right_force_closure = np.zeros(len(self.support_force_indices))
            alpha = 1.0 - np.exp(-self.physics_dt / 0.03)
            self.right_grasp_force_ema += alpha * (
                self.support_contact_forces() - self.right_grasp_force_ema
            )
            feedback_force = self.right_grasp_force_ema
            if self.bunch_wrap_control:
                from .bunch_wrap import closure_feedback
                self.right_support_fruit_force_ema += alpha * (
                    np.asarray([_counterpart_force_N(s) for s in self.right_support_fruit_sensors])
                    - self.right_support_fruit_force_ema)
                # Rejected fruit/table contacts must still stop that finger.
                # Do not feed this unfiltered signal into grasp confirmation.
                feedback_force = closure_feedback(
                    feedback_force, self.right_obstacle_contact_forces()[self.support_force_indices])
            error = (
                float(self.task_cfg.get("support_contact_target_N", 3.0))
                - feedback_force
            )
            rate = np.where(
                feedback_force < 0.1,
                float(self.task_cfg.get("support_free_closure_rate_s", 0.5)),
                np.clip(float(self.task_cfg.get("support_contact_gain_s_N", 0.03)) * error, -0.5, 0.5),
            )
            if self.bunch_wrap_control:
                from .bunch_wrap import closure_rates
                rate = closure_rates(feedback_force, self.wrap_contact_targets,
                    free_rate=float(self.task_cfg.get('support_free_closure_rate_s', .5)),
                    gain=float(self.task_cfg.get('support_contact_gain_s_N', .03)))
            self.robot.right_force_closure[:] = np.clip(
                self.robot.right_force_closure + self.physics_dt * rate,
                0.0,
                float(self.task_cfg.get("support_maximum_closure", 1.15))
                * self.right_grip,
            )
        elif self.main_stem_grasp and not self.stem_and_fruit and not self.stem_pinch_control:
            if self.right_grip >= 0.95:
                error = 3.0 - self.right_contact_force_N[:3]
                self.robot.right_contact_preload[:] = np.clip(
                    self.robot.right_contact_preload + self.physics_dt * np.clip(error, -2., 2.), 0., 1.
                )
            else:
                self.robot.right_contact_preload.fill(0.0)
        self.robot.set_targets(
            self.left_tcp,
            self.right_tcp,
            self.left_grip,
            self.right_grip,
            self.left_retention,
        )
        if self.robot.hand_collision_blocked:
            self.robot.left_force_closure = previous_left_closure
            self.robot.right_force_closure = previous_right_closure

    def _drive_robot(self) -> None:
        if self.joint_control:
            self.robot.set_joint_targets(self.joint_motion.advance(self.physics_dt))
            if self.robot.hand_collision_blocked or self.robot.left_tableware_blocked:
                # Collision rollback takes precedence over acceleration smoothness.
                self.joint_motion.emergency_hold(self.robot.joint_q())
                self.joint_target = self.robot.joint_q().astype(float)
            self.left_tcp, self.right_tcp = self.robot.tcp_poses()
            self.left_grip, self.right_grip = self.robot.left_grip, self.robot.right_grip
            # Maintain measured contact evidence without running either hand's
            # closure/force-command generator over the model's finger targets.
            alpha = 1. - np.exp(-self.physics_dt / .03)
            self.right_grasp_force_ema += alpha * (self.support_contact_forces() - self.right_grasp_force_ema)
        else:
            self._drive_tcp_targets()
        poses = self.robot.collision_poses()
        positions = np.stack([poses[name][0] for name in self.driven_names]).astype(
            np.float32
        )
        quaternions = np.stack(
            [poses[name][1] for name in self.driven_names]
        ).astype(np.float32)
        linear = (positions - self.previous_positions) / self.physics_dt
        angular = np.stack(
            [
                (
                    Rotation.from_quat(quaternions[index])
                    * Rotation.from_quat(self.previous_quaternions[index]).inv()
                ).as_rotvec()
                / self.physics_dt
                for index in range(len(self.driven_names))
            ]
        ).astype(np.float32)
        self.solver.set_kinematic_poses(
            self.driven_indices,
            positions,
            quaternions,
            linear_velocities=linear,
            angular_velocities=angular,
        )
        self.solver.sync_kinematics()
        self.previous_positions = positions
        self.previous_quaternions = quaternions
        self._update_robot_visuals()

    def _update_robot_visuals(self):
        if self.update_newton_visuals and self.camera_robot_visual_names:
            visual_poses = [
                self.robot.visual_pose(part) for part in self.robot.visual_parts
            ]
            self.solver.set_visual_poses(
                self.camera_robot_visual_names,
                np.stack([pose[0] for pose in visual_poses]),
                np.stack([pose[1] for pose in visual_poses]),
            )
        if self.update_newton_visuals:
            wrist_poses = self.robot.tcp_poses()
            wrist_visual_poses = [
                self.wrist_cameras.visual_pose(part, wrist_poses)
                for part in self.wrist_cameras.visual_parts
            ]
            self.solver.set_visual_poses(
                self.camera_wrist_visual_names,
                np.stack([pose[0] for pose in wrist_visual_poses]),
                np.stack([pose[1] for pose in wrist_visual_poses]),
            )

    @staticmethod
    def _opposed_contact(force: np.ndarray) -> float:
        # TACTILE_FINGERS order is thumb, index, middle, ring, pinky.
        return min(float(force[0]), float(np.max(force[1:])))

    def support_contact_forces(self) -> np.ndarray:
        """Thumb first, followed by the configured opposing support fingers."""
        return self.right_contact_force_N[self.support_force_indices]

    def right_obstacle_contact_forces(self) -> np.ndarray:
        """Unfiltered forces for motion feedback, never grasp qualification."""
        return np.asarray([_sensor_force_N(sensor) for sensor in self.right_bunch_sensors])

    def support_confirmation_forces(self) -> np.ndarray:
        """Use the controller's 30 ms EMA for sustained grasp confirmation.

        Raw contact remains available to the independent support-loss guard.
        """
        return (self.right_grasp_force_ema if self.stem_and_fruit or getattr(self, "stem_pinch_control", False)
                else self.support_contact_forces())

    def support_contacts_ready(self) -> bool:
        """Do not lift a bundle on an incidental two-finger touch."""
        if getattr(self, 'bunch_wrap_control', False) and not self.wrap_contacts_ready():
            return False
        if getattr(self, "stem_pinch_control", False) and not self.stem_pinch_opposed():
            return False
        minimum_wrap = float(self.task_cfg.get("minimum_support_wrap_closure", 0.0))
        if minimum_wrap > 0.0:
            wrap_indices = [i for i, finger in enumerate(self.robot.right_force_fingers)
                            if finger in ("middle", "ring", "pinky")]
            closure = self.robot.right_force_closure
            if closure is None or np.any(closure[wrap_indices] < minimum_wrap):
                return False
        force = self.support_confirmation_forces()
        return bool(
            self._opposed_contact(force)
            >= float(self.task_cfg["minimum_support_bilateral_contact_N"])
            and np.count_nonzero(force >= float(
                self.task_cfg.get("minimum_support_finger_contact_N", 0.5)
            )) >= int(self.task_cfg.get("minimum_support_contact_fingers", 2))
        )

    def wrap_contacts_ready(self, *, retention=False) -> bool:
        from .bunch_wrap import wrap_ready
        pos, quat = self.solver.body_pose(self.branch_index)
        center = pos + Rotation.from_quat(quat).apply(self.branch_com_local)
        threshold = self.task_cfg['minimum_support_retention_contact_N' if retention
                                  else 'minimum_support_finger_contact_N']
        confirmation = {} if retention else {
            "confirmation_forces": self.right_grasp_force_ema,
            "fruit_confirmation_forces": self.right_support_fruit_force_ema,
            "contact_floor": self.task_cfg["minimum_support_retention_contact_N"],
        }
        return wrap_ready(self.right_sensors, self.right_support_fruit_sensors, center,
                          self.robot.right_force_fingers, threshold,
                          self.task_cfg['minimum_support_contact_fingers'], **confirmation)

    def stem_pinch_opposed(self) -> bool:
        from .stem_pinch import opposed_stem_tips
        # Each finger groups its pad and distal link against one stem. Use measured
        # contact positions and normal forces, not offset query-site geometry.
        tips, normals = [], []
        for index in self.support_force_indices:
            sensor = self.right_sensors[index]
            force = np.asarray(sensor.force_matrix.numpy()).reshape(-1, 3)
            friction = np.asarray(sensor.force_matrix_friction.numpy()).reshape(-1, 3)
            position = np.asarray(sensor.position_matrix.numpy()).reshape(-1, 3)
            if (force.shape not in ((1, 3), (2, 3)) or friction.shape != force.shape
                    or position.shape != force.shape
                    or not all(np.isfinite(v).all() for v in (force, friction, position))):
                return False
            weights = np.linalg.norm(force, axis=1)
            if weights.sum() < .1:
                return False
            tips.append(np.average(position, weights=weights, axis=0))
            normals.append((force - friction).sum(axis=0))
        _, quat = self.solver.body_pose(self.branch_index)
        axis = Rotation.from_quat(quat).apply(self.cfg["scene"]["branch_collision_axis"])
        # Radial normal-force magnitudes must be nonzero on all three pads.
        normals = np.asarray(normals)
        normals -= np.outer(normals @ axis, axis)
        norms = np.linalg.norm(normals, axis=1)
        if not np.isfinite(norms).all() or np.any(norms < .1):
            return False
        normals /= norms[:, None]
        return bool(opposed_stem_tips(tips, self.stem_grasp_position, axis)
                    and np.all(normals[1:] @ normals[0] <= -.25))

    def _grasp_centers(self) -> tuple[np.ndarray, np.ndarray]:
        return self.robot.grasp_center("left"), self.robot.grasp_center("right")

    def _grasp_state(self, tomato_position: np.ndarray) -> tuple[bool, bool, float]:
        support_position, _support_quaternion = self.solver.body_pose(
            self.support_index
        )
        left_center = self.robot.nominal_grasp_center("left")
        right_center = self.robot.nominal_grasp_center("right")
        left_distance = float(np.linalg.norm(tomato_position - left_center))
        if self.main_stem_grasp:
            support_position = self.stem_grasp_position
        support_distance = float(np.linalg.norm(support_position - right_center))
        contact_ready = (self.support_contacts_ready() if self.main_stem_grasp else
                         float(np.max(self.right_contact_force_N)) >= float(
                             self.task_cfg["minimum_support_contact_N"]))
        raw_support = bool(
            self.right_grip >= float(self.task_cfg["minimum_support_grip"])
            and support_distance
            <= float(self.task_cfg["maximum_support_distance_m"])
            and contact_ready
        )
        if self.main_stem_grasp:
            # Advance the contact-duration counter once per physics step, not
            # on every read of task state.
            self.support_engaged = raw_support and self.support_contact_steps * self.physics_dt >= float(
                self.task_cfg.get("minimum_support_hold_s", 0.08)
            )
        elif raw_support:
            self.support_engaged = True
        elif (
            self.right_grip < float(self.task_cfg["minimum_support_grip"])
            or np.linalg.norm(self.support_position - right_center)
            > 2.0 * float(self.task_cfg["maximum_support_distance_m"])
        ):
            self.support_engaged = False
        raw_grasp = bool(
            self.left_grip >= float(self.task_cfg["minimum_grip"])
            and left_distance <= float(self.task_cfg["maximum_grasp_distance_m"])
            and self._opposed_contact(self.left_target_contact_force_N)
            >= float(self.task_cfg["minimum_bilateral_contact_N"])
        )
        if raw_grasp:
            self.grasp_confirmed = True
        grasped = (
            bool(
                self.grasp_confirmed
                and left_distance <= float(self.task_cfg["maximum_hold_distance_m"])
                and self._opposed_contact(self.left_target_contact_force_N)
                >= float(
                    self.task_cfg.get(
                        "minimum_retention_bilateral_contact_N",
                        self.task_cfg.get("minimum_retention_contact_N", 0.0),
                    )
                )
            )
            if self.detached
            else raw_grasp
        )
        return self.support_engaged, grasped, left_distance

    def _parent_motion(self, anchor: np.ndarray) -> dict:
        if not self.main_stem_grasp:
            return {}
        linear, angular = self.solver.body_velocities((self.branch_index,))
        position, quaternion = self.solver.body_pose(self.branch_index)
        com = position + Rotation.from_quat(quaternion).apply(self.branch_com_local)
        return {"anchor_velocity": linear[0] + np.cross(angular[0], anchor - com),
                "parent_angular_velocity": angular[0]}

    def _react_on_branch(self, position: np.ndarray, force: np.ndarray, torque: np.ndarray) -> None:
        if not self.main_stem_grasp:
            return
        origin, quaternion = self.solver.body_pose(self.branch_index)
        com = origin + Rotation.from_quat(quaternion).apply(self.branch_com_local)
        self.branch_reaction_force -= force
        self.branch_reaction_torque -= torque + np.cross(position - com, force)

    def _apply_support_attachment(self) -> None:
        position, quaternion = self.solver.body_pose(self.support_index)
        linear, angular = self.solver.body_velocities((self.support_index,))
        force, torque, _force_load, _torque_load = attachment_wrench(
            self.support_params,
            position=position,
            quaternion_xyzw=quaternion,
            linear_velocity=linear[0],
            angular_velocity=angular[0],
            torsion_enabled=False,
            **self._parent_motion(self.support_params.anchor),
        )
        self._react_on_branch(position, force, torque)
        self.solver.set_body_wrench(
            self.support_index,
            tuple(float(value) for value in force),
            tuple(float(value) for value in torque),
        )

    def _pedicel_wrench(self):
        position, quaternion = self.solver.body_pose(self.tomato_index)
        linear, angular = self.solver.body_velocities((self.tomato_index,))
        branch_position, branch_quaternion = self.solver.body_pose(self.branch_index)
        anchor = branch_position + Rotation.from_quat(branch_quaternion).apply(self.flexible_pedicel.tip_local)
        return self.flexible_pedicel.evaluate(
            params=self.params, position=position, quaternion=quaternion,
            linear=linear[0], angular=angular[0], branch_position=branch_position,
            branch_quaternion=branch_quaternion, parent_motion=self._parent_motion(anchor),
            detached=self.detached,
        )

    def _update_pedicel_geometry(self):
        if self.flexible_pedicel is not None:
            self._pedicel_wrench()
            if self.flexible_pedicel.mesh_vertices is not None:
                self.flexible_pedicel.update_visual(self.solver, update_native=self.update_newton_visuals)

    def _apply_attachment(self) -> None:
        if self.detached:
            self.solver.set_body_wrench(
                self.tomato_index, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)
            )
            self.attachment_force_N = 0.0
            self.attachment_torque_Nm = 0.0
            self.attachment_raw_load = 0.0
            self.attachment_load = 0.0
            return
        position, quaternion = self.solver.body_pose(self.tomato_index)
        linear, angular = self.solver.body_velocities((self.tomato_index,))
        _support_ready, grasped, _distance = self._grasp_state(position)
        self.grasp_hold_steps = self.grasp_hold_steps + 1 if grasped else 0
        required_hold_steps = max(
            1,
            round(
                float(self.task_cfg.get("minimum_grasp_hold_s", 0.0))
                / self.physics_dt
            ),
        )
        reference_tcp = (
            getattr(self, "harvest_reference_tcp", self.robot.left_grasp_tcp)
            if self.main_stem_grasp else self.robot.left_grasp_tcp
        )
        position_command = float(np.linalg.norm(self.left_tcp[:3] - reference_tcp[:3]))
        rotation_command = float(
            (
                Rotation.from_quat(self.left_tcp[3:])
                * Rotation.from_quat(self.robot.left_grasp_tcp[3:]).inv()
            ).magnitude()
        )
        deliberate_motion = bool(
            position_command
            >= float(self.task_cfg["minimum_harvest_command_motion_m"])
            or rotation_command
            >= float(self.task_cfg["minimum_harvest_command_rotation_rad"])
        )
        harvest_armed = (
            self.grasp_hold_steps >= required_hold_steps and deliberate_motion
        )
        if self.flexible_pedicel is not None:
            force, torque, force_load, _torque_load = self._pedicel_wrench()
        else:
            force, torque, force_load, _torque_load = attachment_wrench(
                self.params,
                position=position,
                quaternion_xyzw=quaternion,
                linear_velocity=linear[0],
                angular_velocity=angular[0],
                torsion_enabled=False,
                **self._parent_motion(self.params.anchor),
            )
        self.attachment_force_N = float(np.linalg.norm(force))
        self.attachment_torque_Nm = float(np.linalg.norm(torque))
        self.attachment_raw_load = force_load
        should_break = self.attachment_failure.update(
            force_load, armed=harvest_armed
        )
        self.attachment_load = self.attachment_failure.filtered_load
        self.max_attachment_load = max(self.max_attachment_load, self.attachment_load)
        if should_break:
            self.detached = True
            force.fill(0.0)
            torque.fill(0.0)
        self._react_on_branch(position, force, torque)
        self.solver.set_body_wrench(
            self.tomato_index,
            tuple(float(value) for value in force),
            tuple(float(value) for value in torque),
        )

    def _damp_selected_fruits(self):
        self.solver.damp_body_velocity(
            self.tomato_index,
            linear_damping=float(self.scene_cfg.get("tomato_linear_damping", 1.0)),
            angular_damping=float(self.scene_cfg.get("tomato_angular_damping", 1.0)),
            max_linear_velocity=float(self.scene_cfg.get("max_linear_velocity_m_s", 2.0)),
            max_angular_velocity=float(self.scene_cfg.get("max_angular_velocity_rad_s", 30.0)),
        )
        self.solver.damp_body_velocity(
            self.support_index,
            linear_damping=float(
                self.scene_cfg.get("support_linear_damping", 5.0)
            ),
            angular_damping=float(
                self.scene_cfg.get("support_angular_damping", 3.0)
            ),
            max_linear_velocity=float(
                self.scene_cfg.get("max_linear_velocity_m_s", 2.0)
            ),
            max_angular_velocity=float(
                self.scene_cfg.get("max_angular_velocity_rad_s", 30.0)
            ),
        )
        if self.harvest_sequence is not None:
            for fruit in self.harvest_sequence.fruits:
                if fruit.index != self.tomato_index:
                    self.solver.damp_body_velocity(
                        fruit.index,
                        linear_damping=float(self.scene_cfg.get('tomato_linear_damping', 1.)),
                        angular_damping=float(self.scene_cfg.get('tomato_angular_damping', 1.)),
                        max_linear_velocity=float(self.scene_cfg.get('max_linear_velocity_m_s', 2.)),
                        max_angular_velocity=float(self.scene_cfg.get('max_angular_velocity_rad_s', 30.)),
                    )

    def step(self, script_time=None) -> None:
        if self.controller is not None:
            if self._move_support:
                self._drive_cluster()
                self._move_support -= 1
            self.controller.drive(self, -1.0 if script_time is None else script_time)
        else:
            self._drive_host_commands()
            self.branch_reaction_force.fill(0.0)
            self.branch_reaction_torque.fill(0.0)
        self._advance_physics()
        if self.controller is not None:
            self.observations.update(self, self.elapsed_s if script_time is None else script_time)
            self.elapsed_s += self.physics_dt
            self._pending_observation = True
        else:
            self._read_host_contacts()

    def _drive_host_commands(self):
        if not self.joint_control:
            self._integrate_command()
        elif np.any(self.command):
            raise ValueError('Cartesian commands are disabled in joint policy mode')
        self._drive_cluster()
        self._drive_robot()

    def _advance_physics(self):
        if self.cluster is not None:
            self.cluster.apply(self.solver)
        else:
            self._apply_support_attachment()
            if self.harvest_sequence is not None:
                self.harvest_sequence.apply_other_attachments()
            self._apply_attachment()
        if self.main_stem_grasp:
            self.solver.set_body_wrench(self.branch_index, self.branch_reaction_force,
                                        self.branch_reaction_torque)
        with wp.ScopedDevice(self.device):
            self.solver.step()
            if self.cluster is not None:
                self.cluster.damp(self.solver)
            else:
                self._damp_selected_fruits()
            self.solver.update_contact_sensors()
            if self.tactile_sensor is not None:
                self.tactile_sensor.update(self.solver.state_0, self.solver.contacts,
                                          self.physics_dt, observables=self.solver.observables)

    def _read_host_contacts(self):
        if self.cluster is not None:
            self.cluster.observe(self)
        else:
            self._update_pedicel_geometry()
        if self.harvest_sequence is not None:
            self.harvest_sequence.update_other_visuals()
        self._update_fruit_visuals()
        self.left_contact_force_N = np.asarray(
            [_sensor_force_N(sensor) for sensor in self.left_sensors],
            dtype=np.float32,
        )
        # Total contact still limits closure and contributes to the peak-force
        # guard. Only contacts on the harvest target may confirm/retain a grasp.
        self.left_target_contact_force_N = np.asarray(
            [_counterpart_force_N(sensor) for sensor in self.left_sensors],
            dtype=np.float32,
        )
        self.right_contact_force_N = np.asarray(
            [(_counterpart_force_N(sensor) if self.cluster is not None or self.stem_pinch_control or self.bunch_wrap_control else _sensor_force_N(sensor))
             for sensor in self.right_sensors],
            dtype=np.float32,
        )
        self.right_stem_contact_force_N = np.asarray(
            [(_counterpart_force_N(sensor) if self.stem_pinch_control or self.bunch_wrap_control else _sensor_force_N(sensor))
             for sensor in self.right_stem_sensors], dtype=np.float32
        ) if self.right_stem_sensors else np.zeros(5, dtype=np.float32)
        self.peak_contact_force_N = max(self.peak_contact_force_N,
                                       float(self.right_contact_force_N.max()),
                                       float(self.left_contact_force_N.max()))
        if self.stem_pinch_control or self.bunch_wrap_control:
            incidental = np.asarray([_sensor_force_N(s) for s in self.right_bunch_sensors])
            self.peak_contact_force_N = (max(self.peak_contact_force_N, float(incidental.max()))
                                        if np.isfinite(incidental).all() else float('inf'))
        if self.main_stem_grasp:
            self._drive_cluster()
            raw_contact = (self.right_grip >= float(self.task_cfg["minimum_support_grip"])
                           and self.support_contacts_ready())
            self.support_contact_steps = self.support_contact_steps + 1 if raw_contact else 0
        self.refresh()

    def _update_fruit_visuals(self):
        if self.update_newton_visuals and self.visual_meshes:
            visual_names = tuple(
                f"{name}_detailed_visual" for name in self.visual_meshes
            )
            visual_positions = []
            visual_quaternions = []
            for name in self.visual_meshes:
                position, quaternion = self.visual_pose(name)
                visual_positions.append(position)
                visual_quaternions.append(quaternion)
            self.solver.set_visual_poses(
                visual_names,
                np.asarray(visual_positions, dtype=np.float32),
                np.asarray(visual_quaternions, dtype=np.float32),
            )

    def visual_pose(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        """Return a detailed visual's world pose from its owning rigid body."""

        visual = self.visual_meshes[name]
        index = self.indices[visual.body_name]
        if self.cluster is not None:
            pose = self.cluster.frame_poses[self.solver._body_indices[index]]
            position, quaternion = pose[:3], pose[3:]
        else:
            position, quaternion = self.solver.body_pose(index)
        offset = _quat_rotate_xyzw(
            quaternion, np.asarray(visual.local_position, dtype=np.float32)
        )
        return position + offset, quaternion

    def refresh(self) -> None:
        if self.controller is not None:
            if self._pending_observation:
                self.observations.publish(self)
                self._pending_observation = False
            return
        position, quaternion = self.solver.body_pose(self.tomato_index)
        support_position, _support_quaternion = self.solver.body_pose(
            self.support_index
        )
        branch_position, branch_quaternion = self.solver.body_pose(self.branch_index)
        self.cluster_clearance = 0.0
        if self.main_stem_grasp:
            bottom = (Rotation.from_quat(branch_quaternion).apply(self.branch_fruit_vertices)
                      + branch_position)[:, 2].min()
            bottom = min(bottom, support_position[2] - float(self.scene_cfg["tomato_radius_m"]))
            if not self.detached:
                bottom = min(bottom, position[2] - float(self.scene_cfg["tomato_radius_m"]))
            if self.harvest_sequence is not None:
                for i, fruit in enumerate(self.harvest_sequence.fruits):
                    detached = self.detached if i == self.harvest_sequence.active else fruit.detached
                    if not detached:
                        fruit_position, _ = self.solver.body_pose(fruit.index)
                        bottom = min(bottom, fruit_position[2] - float(self.scene_cfg['tomato_radius_m']))
            self.cluster_clearance = float(bottom - self.cfg["solver"]["ground_z"])
        linear, angular = self.solver.body_velocities((self.tomato_index,))
        left_nominal_center = self.robot.nominal_grasp_center("left")
        right_nominal_center = self.robot.nominal_grasp_center("right")
        support_ready, grasped, hold_distance = self._grasp_state(position)
        # Pre-fracture contact can elastically displace the attached fruit.  It
        # is not harvesting progress and must not feed the RL delta reward.
        harvest_origin = self.tomato_start + self.cluster_offset
        if self.harvest_sequence is not None:
            harvest_origin = branch_position + Rotation.from_quat(branch_quaternion).apply(
                self.anchor_local - self.params.local_point)
        current_harvest_distance = (
            float(np.linalg.norm(position - harvest_origin))
            if self.detached
            else 0.0
        )
        self.max_harvest_distance = max(
            self.max_harvest_distance, current_harvest_distance
        )
        dropped = bool(
            position[2] < float(self.task_cfg["drop_height_m"])
            or (
                self.detached
                and hold_distance > float(self.task_cfg["maximum_hold_distance_m"])
            )
        )
        self.retention_steps = (
            self.retention_steps + 1 if self.detached and grasped else 0
        )
        required_retention_steps = max(
            1,
            round(
                float(self.task_cfg.get("minimum_post_detach_hold_s", 0.0))
                / self.physics_dt
            ),
        )
        success_now = bool(
            self.detached
            and not self.support_lost
            and not self.robot.hand_collision_blocked
            and grasped
            and support_ready
            and (not self.main_stem_grasp or self.cluster_clearance >= 0.005)
            and self.retention_steps >= required_retention_steps
            and current_harvest_distance
            >= float(self.task_cfg["minimum_harvest_distance_m"])
        )
        wrong_pick = (
            self.cluster is not None
            and np.count_nonzero(self.cluster.detached) > int(self.detached)
        )
        self.success_achieved = (
            not wrong_pick and not self.support_lost and not self.robot.hand_collision_blocked
            and (self.success_achieved or success_now)
        )
        left_tcp, right_tcp = self.robot.tcp_poses()
        left_q, right_q = self.robot.arm_q()
        contact_force = np.concatenate(
            (self.left_contact_force_N, self.right_contact_force_N)
        )
        attachment_point = position + _quat_rotate_xyzw(
            quaternion, self.params.local_point
        )
        self._signals = {
            **(self.flexible_pedicel.signals() if self.flexible_pedicel is not None else {}),
            "right_stem_contact_force_N": self.right_stem_contact_force_N.copy(),
            "branch_pose": np.r_[branch_position, branch_quaternion].astype(np.float32),
            "cluster_clearance_m": np.asarray((self.cluster_clearance,), dtype=np.float32),
            "left_arm_q": left_q.astype(np.float32),
            "right_arm_q": right_q.astype(np.float32),
            "left_tcp_pose": left_tcp.astype(np.float32),
            "right_tcp_pose": right_tcp.astype(np.float32),
            "hand_closure": np.asarray(
                (self.left_grip, self.right_grip), dtype=np.float32
            ),
            "cluster_offset": self.cluster_offset.copy(),
            "tomato_to_left_hand": (position - left_nominal_center).astype(
                np.float32
            ),
            "support_to_right_hand": (
                support_position - right_nominal_center
            ).astype(np.float32),
            "tomato_pos": position,
            "tomato_quat": quaternion,
            "tomato_lin_vel": linear[0],
            "tomato_ang_vel": angular[0],
            "attachment_error": (self.anchor - attachment_point).astype(np.float32),
            "attachment_load": np.asarray((self.attachment_load,), dtype=np.float32),
            "attachment_raw_load": np.asarray(
                (self.attachment_raw_load,), dtype=np.float32
            ),
            "attachment_force_N": np.asarray((self.attachment_force_N,), dtype=np.float32),
            "attachment_torque_Nm": np.asarray((self.attachment_torque_Nm,), dtype=np.float32),
            "break_force_N": np.asarray((self.params.break_force_N,), dtype=np.float32),
            "break_torque_Nm": np.asarray((self.params.break_torque_Nm,), dtype=np.float32),
            "detached": np.asarray((float(self.detached),), dtype=np.float32),
            "support_ready": np.asarray((float(support_ready),), dtype=np.float32),
            "grasped": np.asarray((float(grasped),), dtype=np.float32),
            "harvest_distance": np.asarray(
                (self.max_harvest_distance,), dtype=np.float32
            ),
            "left_contact_force_N": self.left_contact_force_N.copy(),
            "left_target_contact_force_N": self.left_target_contact_force_N.copy(),
            "right_contact_force_N": self.right_contact_force_N.copy(),
            "contact_force_N": contact_force.astype(np.float32),
            "ik_failed": np.asarray((float(self.robot.ik_failed),), dtype=np.float32),
            "hand_collision_blocked": np.asarray((float(self.robot.hand_collision_blocked),), dtype=np.float32),
            "interhand_distance_m": np.asarray((self.robot.interhand_distance,), dtype=np.float32),
            "dropped": np.asarray((float(dropped),), dtype=np.float32),
            "success": np.asarray(
                (float(self.success_achieved),), dtype=np.float32
            ),
        }

        if self.cluster is not None:
            self._signals["fruit_detached"] = self.cluster.detached.copy()
            self._signals["fruit_attachment_load"] = self.cluster.loads.copy()

    def tactile_pressure(self):
        """Live GPU pressure view in canonical (finger, row, column) order."""
        field = self.tactile_sensor.field_device_reading()
        return wp.to_torch(field.pressure_Pa).reshape(field.shape)

    def tactile_recording(self):
        if self.tactile_sensor is None:
            return {}
        return {"tactile_pressure_Pa": self.tactile_pressure().detach().cpu().numpy().copy()}

    def read_signals(self) -> dict[str, np.ndarray | float]:
        if self._pending_observation:
            self.refresh()
        return self._signals


class CherryTomatoPickBackend:
    """Use replicated CUDA dynamics for the headless Cartesian policy.

    Visual recording, the standalone script and legacy presets retain the
    original scene interface and its external pose and joint setters.
    """

    accepts_torch = False
    supports_snapshot_reset = True

    def __init__(
        self,
        cfg: dict[str, Any],
        *,
        num_envs: int = 1,
        device: str = "cpu",
        randomize: bool = False,
        enable_visual_assets: bool = True,
        device_signals: bool = False,
        replicated: bool = False,
        seed: int = 42,
        config_path: Path | None = None,
    ) -> None:
        if num_envs <= 0:
            raise ValueError("num_envs must be positive")
        self.cfg = deepcopy(cfg)
        self.num_envs = int(num_envs)
        self.device = str(device)
        self.randomize = bool(randomize)
        self.rng = np.random.default_rng(seed)
        self.config_path = config_path
        cache_raw = Path(self.cfg.get("assets", {}).get("cache_dir", ".cache/litchisim/cherry_tomato_pick"))
        self.repository_root = Path(__file__).resolve().parents[3]
        if not cache_raw.is_absolute():
            cache_raw = self.repository_root / cache_raw
        self.cache_dir = cache_raw
        self.assets = ensure_procedural_assets(cache_raw, self.cfg)
        self.visual_meshes = (
            load_optional_visual_assets(self.repository_root, self.cfg)
            if enable_visual_assets
            else {}
        )
        self.assets["target_tomato"] = (
            _fruit_hull_path(
                self.repository_root,
                self.cache_dir,
                self.cfg,
                self.visual_meshes.get("tomato"),
                self.cfg["scene"].get("target_name", ""),
            )
            if self.cfg["scene"].get("use_fruit_hull", False)
            else self.assets["tomato"]
        )
        if self.cfg["scene"].get("interactive_cluster", False):
            if not self.cfg["scene"].get("use_fruit_hull"):
                raise ValueError("Interactive fruit requires split mesh hulls")
            self.assets["support_hull"] = _fruit_hull_path(
                self.repository_root, self.cache_dir, self.cfg,
                self.visual_meshes.get("support_tomato"), self.cfg["scene"]["support_name"],
            )
        self.accepts_torch = bool(device_signals and self.cfg["robot"].get("device_control"))
        self.batch = None
        if replicated:
            from .batch import PickBatch

            if not self.accepts_torch or enable_visual_assets:
                raise ValueError("Replicated picking needs headless CUDA control and device signals")

            if not wp.get_device(self.device).is_cuda:
                raise ValueError("Device-controlled picking requires CUDA")
            if not self.cfg["scene"].get("interactive_cluster") or self.cfg.get("tableware", {}).get("enabled"):
                raise ValueError("Batched picking requires the fixed interactive cluster without tableware")
            with wp.ScopedDevice(self.device):
                scene = _TomatoScene(
                    self.cfg, self.assets, {}, device=self.device,
                    repository_root=self.repository_root, cache_dir=self.cache_dir,
                    batch_worlds=self.num_envs,
                )
                self.scenes = [scene]
                self.physics_dt = scene.physics_dt
                self.batch = PickBatch(scene, randomize=self.randomize, seed=seed)
            return
        self.scenes = [self._make_scene() for _ in range(self.num_envs)]
        self.physics_dt = self.scenes[0].physics_dt
        self._commands = np.zeros((self.num_envs, 10), dtype=np.float32)

    def _randomized_cfg(self) -> dict[str, Any]:
        cfg = deepcopy(self.cfg)
        if not self.randomize:
            return cfg
        randomization = cfg.get("rl", {}).get("randomization", {})
        xy = float(randomization.get("position_xy_m", 0.0))
        delta = self.rng.uniform(-xy, xy, size=2).astype(np.float32)
        for key in ("tomato_position", "stem_anchor"):
            value = np.asarray(cfg["scene"][key], dtype=np.float32)
            value[:2] += delta
            cfg["scene"][key] = value.tolist()
        break_fraction = float(randomization.get("break_force_fraction", 0.0))
        cfg["attachment"]["break_force_N"] *= float(
            self.rng.uniform(1.0 - break_fraction, 1.0 + break_fraction)
        )
        mass_fraction = float(randomization.get("tomato_mass_fraction", 0.0))
        cfg["scene"]["tomato_mass_kg"] *= float(
            self.rng.uniform(1.0 - mass_fraction, 1.0 + mass_fraction)
        )
        return cfg

    def _make_scene(self) -> _TomatoScene:
        scene = _TomatoScene(
            self._randomized_cfg(),
            self.assets,
            self.visual_meshes,
            device=self.device,
            repository_root=self.repository_root,
            cache_dir=self.cache_dir,
        )
        if self.randomize and bool(
            self.cfg.get("rl", {}).get("start_from_pregrasp", True)
        ):
            scene.set_robot_state(
                scene.robot.left_pregrasp_tcp,
                scene.robot.right_pregrasp_tcp,
                0.0,
                0.0,
            )
        return scene

    def seed(self, seed: int) -> None:
        self.rng = np.random.default_rng(seed)
        if self.batch is not None:
            self.batch.seed(seed)

    def set_robot_command(self, command: np.ndarray) -> None:
        if self.accepts_torch:
            import torch

            commands = torch.as_tensor(command, device=self.device, dtype=torch.float32)
            if commands.shape == (10,) and self.num_envs == 1:
                commands = commands[None, :]
            if commands.shape != (self.num_envs, 10):
                raise ValueError(f"Expected ({self.num_envs}, 10) dual-arm commands")
            if self.batch is not None:
                self.batch.commands.copy_(commands)
            else:
                for i, scene in enumerate(self.scenes):
                    wp.to_torch(scene.controller.action).copy_(commands[i])
            return
        value = np.asarray(command, dtype=np.float32)
        if value.shape == (10,) and self.num_envs == 1:
            value = value[None, :]
        if value.shape != (self.num_envs, 10):
            raise ValueError(
                f"dual-arm command must have shape {(self.num_envs, 10)}, got {value.shape}"
            )
        self._commands = value.copy()
        for scene, row in zip(self.scenes, value, strict=True):
            if scene.controller is not None:
                scene.controller.action.assign(row)

    def set_robot_states(
        self,
        left_tcp_poses: np.ndarray,
        right_tcp_poses: np.ndarray,
        hand_closures: np.ndarray,
    ) -> None:
        if self.batch is not None:
            raise ValueError("The training batch accepts dual-arm velocities via set_robot_command")
        left = np.asarray(left_tcp_poses, dtype=np.float64).reshape(self.num_envs, 7)
        right = np.asarray(right_tcp_poses, dtype=np.float64).reshape(self.num_envs, 7)
        closures = np.asarray(hand_closures, dtype=np.float32).reshape(
            self.num_envs, 2
        )
        for index, scene in enumerate(self.scenes):
            scene.set_robot_state(
                left[index],
                right[index],
                float(closures[index, 0]),
                float(closures[index, 1]),
            )

    def set_robot_joint_targets(self, positions: np.ndarray, *, duration_s=1. / 30.) -> None:
        if not np.isfinite(duration_s) or duration_s <= 0:
            raise ValueError('Joint interpolation duration must be positive')
        values = np.asarray(positions, dtype=float)
        if values.shape != (self.num_envs, 54) or not np.isfinite(values).all():
            raise ValueError(f'Joint targets must have shape {(self.num_envs, 54)} and be finite')
        for scene, value in zip(self.scenes, values, strict=True):
            if not scene.joint_control:
                raise ValueError('Direct joint targets require joint policy mode')
            lo, hi = scene.robot.joint_limits()
            if np.any(value < lo - 1e-6) or np.any(value > hi + 1e-6):
                raise ValueError('Joint targets exceed authored limits')
            scene.joint_motion.set_target(value, duration_s)
            scene.joint_target = np.clip(value, lo, hi)

    def set_cluster_offsets(self, offsets: np.ndarray) -> None:
        if self.batch is not None:
            raise ValueError("Training uses a fixed support and contact-controlled retention")
        values = np.asarray(offsets, dtype=np.float32)
        if values.shape == (3,) and self.num_envs == 1:
            values = values[None, :]
        if values.shape != (self.num_envs, 3):
            raise ValueError(
                "cluster carrier offsets must have shape "
                f"{(self.num_envs, 3)}, got {values.shape}"
            )
        for index, scene in enumerate(self.scenes):
            scene.set_cluster_offset(values[index])

    def set_left_retentions(self, amounts: np.ndarray) -> None:
        if self.batch is not None:
            raise ValueError("Training uses a fixed support and contact-controlled retention")
        values = np.asarray(amounts, dtype=np.float32).reshape(self.num_envs)
        for index, scene in enumerate(self.scenes):
            scene.set_left_retention(float(values[index]))

    def step(self, script_time=None) -> None:
        if self.batch is not None:
            self.batch.step(script_time)
            return
        for index, scene in enumerate(self.scenes):
            if scene.controller is None:
                scene.command = self._commands[index].copy()
            scene.step(script_time)

    def refresh(self) -> None:
        if self.batch is not None:
            return  # Device signals are updated every physics tick.
        for scene in self.scenes:
            scene.refresh()

    def reset(self, env_ids=None) -> None:
        if self.batch is not None:
            self.batch.reset(env_ids)
            return
        if env_ids is None:
            ids = np.arange(self.num_envs, dtype=np.int64)
        else:
            if hasattr(env_ids, "detach"):
                env_ids = env_ids.detach().cpu().numpy()
            ids = np.asarray(env_ids, dtype=np.int64).reshape(-1)
        for index in ids:
            if index < 0 or index >= self.num_envs:
                raise IndexError(f"environment index out of range: {index}")
            self.scenes[int(index)] = self._make_scene()
            self._commands[int(index)] = 0.0

    def read_signals(self) -> dict[str, Any]:
        if self.batch is not None:
            return self.batch.read_signals()
        if self.accepts_torch:
            return self.primary_scene.observations.policy_batch(self.scenes)
        rows = [scene.read_signals() for scene in self.scenes]
        signals = {
            name: np.stack([np.asarray(row[name], dtype=np.float32) for row in rows])
            for name in rows[0]
        }
        if self.primary_scene.tactile_sensor is not None:
            import torch

            fields = [scene.tactile_pressure() for scene in self.scenes]
            signals["tactile_pressure_Pa"] = fields[0].unsqueeze(0) if len(fields) == 1 else torch.stack(fields)
        return signals

    @property
    def primary_scene(self) -> _TomatoScene:
        return self.scenes[0]

    def close(self) -> None:
        self.batch = None
        self.scenes.clear()


__all__ = [
    "AttachmentParams",
    "CherryTomatoPickBackend",
    "VisualMeshAsset",
    "attachment_wrench",
    "ensure_procedural_assets",
    "load_optional_visual_assets",
]
