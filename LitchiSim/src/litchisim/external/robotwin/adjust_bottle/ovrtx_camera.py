"""Live OVRTX RGB mirror for the Newton-owned ``adjust_bottle`` scene.

This is deliberately a small task-local integration gate.  Newton remains the
only physics owner; Isaac Lab receives kinematic copies of visible body meshes
and OVRTX renders them in a natively cloned scene.  The returned policy tensor
never leaves CUDA.

The implementation follows the live-camera design currently exercised by
LitChiMimic, while avoiding a dependency on that coworker-owned worktree.
"""

from __future__ import annotations

import math
from pathlib import Path
import tempfile
from typing import Any

import newton
import numpy as np
from scipy.spatial.transform import Rotation
import torch
import trimesh
import warp as wp


def _safe_body_name(index: int) -> str:
    return f"body_{index:03d}"


def _look_at_pose(position: Any, target: Any, up_vector: Any) -> tuple[np.ndarray, np.ndarray]:
    position = np.asarray(position, dtype=np.float64).reshape(3)
    target = np.asarray(target, dtype=np.float64).reshape(3)
    up = np.asarray(up_vector, dtype=np.float64).reshape(3)
    forward = target - position
    norm = np.linalg.norm(forward)
    if not np.isfinite(norm) or norm <= 1.0e-8:
        raise ValueError("OVRTX camera position and target must be distinct")
    forward /= norm
    right = np.cross(forward, up)
    norm = np.linalg.norm(right)
    if not np.isfinite(norm) or norm <= 1.0e-8:
        raise ValueError("OVRTX camera up vector must not be view-parallel")
    right /= norm
    camera_up = np.cross(right, forward)
    rotation = np.column_stack((right, camera_up, -forward))
    return position, Rotation.from_matrix(rotation).as_quat()


def _shape_mesh(shape_type: int, scale: np.ndarray, source: Any) -> newton.Mesh:
    """Convert one Newton primitive to a triangle mesh with scale applied."""

    geo_type = newton.GeoType(int(shape_type))
    if geo_type == newton.GeoType.SPHERE:
        return newton.Mesh.create_sphere(float(scale[0]), compute_inertia=False)
    if geo_type == newton.GeoType.BOX:
        return newton.Mesh.create_box(*map(float, scale), compute_inertia=False)
    if geo_type == newton.GeoType.CAPSULE:
        return newton.Mesh.create_capsule(
            float(scale[0]), float(scale[1]), up_axis=newton.Axis.Z, compute_inertia=False
        )
    if geo_type == newton.GeoType.CYLINDER:
        return newton.Mesh.create_cylinder(
            float(scale[0]), float(scale[1]), up_axis=newton.Axis.Z, compute_inertia=False
        )
    if geo_type == newton.GeoType.CONE:
        return newton.Mesh.create_cone(
            float(scale[0]), float(scale[1]), up_axis=newton.Axis.Z, compute_inertia=False
        )
    if geo_type == newton.GeoType.ELLIPSOID:
        return newton.Mesh.create_ellipsoid(*map(float, scale), compute_inertia=False)
    if geo_type in {newton.GeoType.MESH, newton.GeoType.CONVEX_MESH}:
        if source is None:
            raise ValueError("Newton mesh shape has no source geometry")
        return newton.Mesh(
            vertices=np.asarray(source.vertices, dtype=np.float32)
            * np.asarray(scale, dtype=np.float32),
            indices=np.asarray(source.indices, dtype=np.int32),
            compute_inertia=False,
            is_solid=bool(getattr(source, "is_solid", False)),
        )
    raise NotImplementedError(f"Unsupported OVRTX Newton shape type: {geo_type.name}")


def _compose_body_mesh(
    model: Any,
    shape_indices: list[int],
    shape_types: np.ndarray,
    shape_scales: np.ndarray,
    shape_transforms: np.ndarray,
    shape_colors: np.ndarray,
) -> dict[str, Any]:
    vertices: list[np.ndarray] = []
    faces: list[np.ndarray] = []
    colors: list[np.ndarray] = []
    vertex_offset = 0
    for shape_index in shape_indices:
        mesh = _shape_mesh(
            int(shape_types[shape_index]),
            shape_scales[shape_index],
            model.shape_source[shape_index],
        )
        shape_vertices = np.asarray(mesh.vertices, dtype=np.float32)
        pose = np.asarray(shape_transforms[shape_index], dtype=np.float64)
        shape_vertices = Rotation.from_quat(pose[3:]).apply(shape_vertices).astype(np.float32)
        shape_vertices += pose[:3].astype(np.float32)
        shape_faces = np.asarray(mesh.indices, dtype=np.int32).reshape(-1, 3)
        vertices.append(shape_vertices)
        faces.append(shape_faces + vertex_offset)
        colors.append(
            np.broadcast_to(
                np.asarray(shape_colors[shape_index], dtype=np.float32),
                (len(shape_vertices), 3),
            ).copy()
        )
        vertex_offset += len(shape_vertices)

    merged_vertices = np.concatenate(vertices, axis=0)
    merged_faces = np.concatenate(faces, axis=0)
    normal_mesh = trimesh.Trimesh(
        vertices=merged_vertices, faces=merged_faces, process=False
    )
    return {
        "vertices": merged_vertices,
        "faces": merged_faces,
        "color": np.ones(3, dtype=np.float32),
        "solid": False,
        "normals": np.asarray(normal_mesh.vertex_normals, dtype=np.float32),
        "vertex_colors": np.concatenate(colors, axis=0),
        "texcoords": None,
        "albedo_texture": None,
    }


class AdjustBottleOVRTXCamera:
    """Render batched RGB observations from live Newton body poses."""

    def __init__(
        self,
        model: Any,
        state: Any,
        *,
        width: int = 96,
        height: int = 72,
        position: tuple[float, float, float] = (-0.032, -0.45, 1.35),
        target: tuple[float, float, float] = (-0.032, 0.15, 0.55),
        fov_y_radians: float = math.radians(58.0),
        near_distance_m: float = 0.01,
        far_distance_m: float = 3.0,
        control_timestep: float = 0.04,
        env_spacing: float = 1.5,
        warmup_frames: int = 10,
    ) -> None:
        if not str(model.device).startswith("cuda"):
            raise ValueError("OVRTX live camera requires a CUDA Newton model")
        self.model = model
        self.state = state
        self.device = str(model.device)
        self.num_envs = int(model.world_count)
        self.width = int(width)
        self.height = int(height)
        self._closed = False
        self._sim = None
        self._scene = None
        self._collection = None
        self._camera = None
        self._temporary_assets = tempfile.TemporaryDirectory(
            prefix="litchisim-adjust-bottle-ovrtx-"
        )
        camera_position, camera_orientation = _look_at_pose(
            position, target, (0.0, 0.0, 1.0)
        )
        try:
            self._source_body_q = state.body_q
            self._source_body_poses = wp.to_torch(self._source_body_q).view(
                self.num_envs, -1, 7
            )
            self._bodies_per_env = int(self._source_body_poses.shape[1])
            body_indices, assets = self._export_body_assets()
            self._build_scene(
                body_indices=body_indices,
                assets=assets,
                camera_position=camera_position,
                camera_orientation=camera_orientation,
                fov_y_radians=float(fov_y_radians),
                near_distance_m=float(near_distance_m),
                far_distance_m=float(far_distance_m),
                control_timestep=float(control_timestep),
                env_spacing=float(env_spacing),
            )
            self._warm_up(int(warmup_frames))
        except Exception:
            self.close()
            raise

    def _export_body_assets(self) -> tuple[list[int], dict[str, Path]]:
        from litchisim.render.ovrtx.usd import mesh_asset_key, write_mesh_asset

        shape_bodies = self.model.shape_body.numpy()
        shape_types = self.model.shape_type.numpy()
        shape_scales = self.model.shape_scale.numpy()
        shape_transforms = self.model.shape_transform.numpy()
        shape_colors = self.model.shape_color.numpy()
        shape_flags = self.model.shape_flags.numpy()
        output = Path(self._temporary_assets.name)
        body_indices: list[int] = []
        assets: dict[str, Path] = {}
        assets_by_content: dict[str, Path] = {}
        for body_index in range(self._bodies_per_env):
            visible_shapes = [
                int(index)
                for index in np.flatnonzero(shape_bodies == body_index)
                if int(shape_flags[index]) & int(newton.ShapeFlags.VISIBLE)
            ]
            if not visible_shapes:
                continue
            name = _safe_body_name(body_index)
            data = _compose_body_mesh(
                self.model,
                visible_shapes,
                shape_types,
                shape_scales,
                shape_transforms,
                shape_colors,
            )
            key = mesh_asset_key(data)
            if key not in assets_by_content:
                path = output / f"{name}.usda"
                write_mesh_asset(path, name, data)
                assets_by_content[key] = path
            body_indices.append(body_index)
            assets[name] = assets_by_content[key]
        if not assets:
            raise RuntimeError("Newton model exposes no visible body geometry to OVRTX")
        return body_indices, assets

    def _build_scene(
        self,
        *,
        body_indices: list[int],
        assets: dict[str, Path],
        camera_position: np.ndarray,
        camera_orientation: np.ndarray,
        fov_y_radians: float,
        near_distance_m: float,
        far_distance_m: float,
        control_timestep: float,
        env_spacing: float,
    ) -> None:
        import isaaclab.sim as sim_utils
        from isaaclab.assets import AssetBaseCfg, RigidObjectCfg, RigidObjectCollectionCfg
        from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
        from isaaclab.sensors.camera import CameraCfg
        from isaaclab_newton.physics import NewtonCfg
        from isaaclab_ov.renderers import OVRTXRendererCfg

        scene_cfg = InteractiveSceneCfg(
            num_envs=self.num_envs,
            env_spacing=env_spacing,
            replicate_physics=True,
            filter_collisions=False,
            lazy_sensor_update=False,
        )
        initial = self._source_body_poses[0].detach().cpu().numpy()
        labels = [str(value).split("/")[-1] for value in self.model.body_label]
        rigid_objects = {}
        for body_index in body_indices:
            name = _safe_body_name(body_index)
            pose = initial[body_index]
            rigid_objects[name] = RigidObjectCfg(
                prim_path=f"{{ENV_REGEX_NS}}/{name}",
                spawn=sim_utils.UsdFileCfg(
                    usd_path=str(assets[name]),
                    rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(
                        rigid_body_enabled=True, kinematic_enabled=True
                    ),
                    mass_props=sim_utils.MassCfg(mass=1.0),
                    semantic_tags=[("class", labels[body_index])],
                ),
                init_state=RigidObjectCfg.InitialStateCfg(
                    pos=tuple(float(value) for value in pose[:3]),
                    rot=tuple(float(value) for value in pose[3:]),
                ),
                disable_shape_checks=True,
            )
        scene_cfg.render_objects = RigidObjectCollectionCfg(rigid_objects=rigid_objects)

        horizontal_aperture = 20.955
        focal_pixels = 0.5 * self.height / math.tan(0.5 * fov_y_radians)
        focal_length = focal_pixels * horizontal_aperture / self.width
        scene_cfg.camera = CameraCfg(
            prim_path="{ENV_REGEX_NS}/Camera",
            offset=CameraCfg.OffsetCfg(
                pos=tuple(float(value) for value in camera_position),
                rot=tuple(float(value) for value in camera_orientation),
                convention="opengl",
            ),
            data_types=["rgb"],
            spawn=sim_utils.PinholeCameraCfg(
                focal_length=float(focal_length),
                horizontal_aperture=horizontal_aperture,
                clipping_range=(near_distance_m, far_distance_m),
            ),
            width=self.width,
            height=self.height,
            update_period=0.0,
            background_color=(0.025, 0.03, 0.04),
            renderer_cfg=OVRTXRendererCfg(
                temp_usd_dir=None,
                log_level="warn",
                log_file_path=str(Path(self._temporary_assets.name) / "ovrtx.log"),
            ),
        )
        scene_cfg.key_light = AssetBaseCfg(
            prim_path="/World/KeyLight",
            spawn=sim_utils.DistantLightCfg(
                intensity=1150.0,
                color=(1.0, 0.98, 0.95),
                angle=12.0,
                enable_color_temperature=True,
                color_temperature=5200.0,
            ),
        )
        scene_cfg.fill_light = AssetBaseCfg(
            prim_path="/World/FillLight",
            spawn=sim_utils.DomeLightCfg(
                intensity=70.0,
                color=(0.82, 0.88, 1.0),
                visible_in_primary_ray=False,
            ),
        )

        self._sim = sim_utils.SimulationContext(
            sim_utils.SimulationCfg(
                dt=control_timestep,
                render_interval=1,
                device=self.device,
                gravity=(0.0, 0.0, 0.0),
                physics=NewtonCfg(use_cuda_graph=False),
            )
        )
        self._scene = InteractiveScene(scene_cfg)
        self._sim.reset()
        self._scene.reset()
        self._collection = self._scene.rigid_object_collections["render_objects"]
        self._camera = self._scene.sensors["camera"]

        index_by_name = {_safe_body_name(index): index for index in body_indices}
        order = []
        for body_name in self._collection.body_names:
            name = str(body_name).split("/")[-1]
            if name not in index_by_name:
                raise RuntimeError(f"OVRTX body {name!r} has no Newton mapping")
            order.append(index_by_name[name])
        self._body_order = torch.as_tensor(order, dtype=torch.long, device=self.device)
        self._pose_tensor = torch.empty(
            (self.num_envs, len(order), 7), dtype=torch.float32, device=self.device
        )
        self._rgb = torch.empty(
            (self.num_envs, 3, self.height, self.width),
            dtype=torch.float32,
            device=self.device,
        )

    def _write_body_poses(self) -> None:
        torch.index_select(
            self._source_body_poses, 1, self._body_order, out=self._pose_tensor
        )
        self._pose_tensor[..., :3].add_(self._scene.env_origins[:, None, :])
        self._collection.write_body_pose_to_sim_index(body_poses=self._pose_tensor)
        self._sim.render_context.reset_scene_state_cadence()

    def _render_once(self) -> torch.Tensor:
        self._write_body_poses()
        self._camera.update(dt=float(self._sim.get_physics_dt()), force_recompute=True)
        raw = self._camera.data.output["rgb"].torch
        self._rgb.copy_(raw[..., :3].permute(0, 3, 1, 2))
        self._rgb.mul_(1.0 / 255.0)
        return self._rgb

    def _warm_up(self, frames: int) -> None:
        if frames <= 0:
            raise ValueError("OVRTX warmup_frames must be positive")
        for _ in range(frames):
            self._render_once()
        if not bool(torch.isfinite(self._rgb).all()):
            raise RuntimeError("OVRTX warmup produced non-finite RGB")
        if float(self._rgb.std().item()) <= 1.0e-4:
            raise RuntimeError("OVRTX warmup produced an effectively blank RGB image")

    def update(self, state: Any | None = None) -> torch.Tensor:
        if state is not None:
            self.state = state
        if self.state.body_q is not self._source_body_q:
            self._source_body_q = self.state.body_q
            self._source_body_poses = wp.to_torch(self._source_body_q).view(
                self.num_envs, -1, 7
            )
        return self._render_once()

    @property
    def rgb(self) -> torch.Tensor:
        return self._rgb

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if torch.cuda.is_available():
            torch.cuda.synchronize(torch.device(self.device))
        self._camera = None
        self._collection = None
        self._scene = None
        if self._sim is not None:
            self._sim.clear_instance()
            self._sim = None
        self._temporary_assets.cleanup()
