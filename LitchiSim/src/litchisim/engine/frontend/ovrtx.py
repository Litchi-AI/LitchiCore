"""Capture frontend for isolated Isaac Lab OVRTX replay."""

from __future__ import annotations

from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
import importlib.metadata
import json
from pathlib import Path
import subprocess
from typing import Any

import h5py
from loguru import logger
import numpy as np
from PIL import Image

from litchisim.render.ovrtx.bundle import SCHEMA_ID, SCHEMA_ID_V2, validate_bundle
from litchisim.render.ovrtx.usd import (
    mesh_asset_key,
    safe_prim_name,
    write_inspection_stage,
    write_mesh_asset,
)

from .base import Frontend


# PNG encoding releases the GIL; a bounded backlog caps queued image memory.
_TEXTURE_WRITERS = 4
_TEXTURE_BACKLOG = 16


class OVRTXCaptureFrontend(Frontend):
    """Record fixed-topology meshes and calibrated camera poses for OVRTX.

    The frontend has no Isaac Lab dependency and never advances physics. Its
    output is consumed later by ``litchisim render ovrtx`` in an isolated
    Isaac Lab environment.
    """

    def __init__(
        self,
        out_dir: str | Path,
        *,
        default_camera: str | None = None,
        meta: dict[str, Any] | None = None,
        fallback_camera: dict[str, Any] | None = None,
    ) -> None:
        self.out_dir = Path(out_dir).expanduser().resolve()
        if self.out_dir.exists() and any(self.out_dir.iterdir()):
            raise FileExistsError(
                f"refusing to overwrite non-empty OVRTX bundle: {self.out_dir}"
            )
        self.default_camera = default_camera
        self.meta = dict(meta or {})
        self.fallback_camera = dict(fallback_camera or {})
        self.meshes: dict[str, dict[str, Any]] = {}
        self.cameras: dict[str, dict[str, Any]] = {}
        self.source_metadata: dict[str, dict[str, Any]] = {}
        self.sequence_metadata: dict[str, Any] = {}
        self._stage_poses: dict[str, np.ndarray] = {}
        self._stage_camera_poses: dict[str, np.ndarray] = {}
        self._times: list[float] = []
        self._object_poses: list[np.ndarray] = []
        self._camera_poses: list[np.ndarray] = []
        # Per-frame albedo maps (bundle v2), keyed by mesh name.
        self._textures: dict[str, dict[str, Any]] = {}
        self._texture_dirs: set[str] = set()
        self._texture_writer: ThreadPoolExecutor | None = None
        self._texture_writes: deque[Future] = deque()

    def _install_fallback_camera(self) -> None:
        if self.cameras or not self.fallback_camera:
            return
        spec = self.fallback_camera
        name = self.default_camera or str(spec.get("name", "evaluation_camera"))
        width = int(spec.get("width", 720))
        height = int(spec.get("height", 480))
        vertical_fov_deg = float(spec.get("vertical_fov_deg", 45.0))
        if width <= 0 or height <= 0 or not 0.0 < vertical_fov_deg < 180.0:
            raise ValueError("OVRTX fallback camera resolution/FOV is invalid")
        horizontal_aperture = float(spec.get("horizontal_aperture", 20.955))
        vertical_aperture = horizontal_aperture * height / width
        focal_pixels = 0.5 * height / np.tan(np.deg2rad(vertical_fov_deg) * 0.5)
        focal_length = focal_pixels * horizontal_aperture / width
        intrinsics = np.asarray(
            (
                (focal_pixels, 0.0, 0.5 * width),
                (0.0, focal_pixels, 0.5 * height),
                (0.0, 0.0, 1.0),
            ),
            dtype=np.float64,
        )
        position = np.asarray(spec["position"], dtype=np.float64).reshape(3)
        target = np.asarray(spec["look_target"], dtype=np.float64).reshape(3)
        up = np.asarray(spec.get("up", (0.0, 0.0, 1.0)), dtype=np.float64).reshape(3)
        forward = target - position
        forward_norm = float(np.linalg.norm(forward))
        if forward_norm <= 1.0e-12:
            raise ValueError("OVRTX fallback camera position and target must differ")
        forward /= forward_norm
        right = np.cross(forward, up)
        right_norm = float(np.linalg.norm(right))
        if right_norm <= 1.0e-12:
            raise ValueError("OVRTX fallback camera up must not parallel its view")
        right /= right_norm
        camera_up = np.cross(right, forward)
        rotation = np.column_stack((right, camera_up, -forward))
        from scipy.spatial.transform import Rotation

        quaternion = Rotation.from_matrix(rotation).as_quat()
        clipping = tuple(spec.get("clipping_range_m", (0.01, 10.0)))
        self.add_camera(
            name,
            width=width,
            height=height,
            intrinsic_matrix=intrinsics,
            horizontal_aperture=horizontal_aperture,
            vertical_aperture=vertical_aperture,
            focal_length=focal_length,
            clipping_range_m=clipping,
            pose_convention="opengl",
            source_path="render.camera",
        )
        self.update_camera_pose(name, position, quaternion)

    @staticmethod
    def _array(
        value: np.ndarray | None,
        *,
        dtype: Any,
        shape: tuple[int, ...] | None = None,
        name: str,
    ) -> np.ndarray | None:
        if value is None:
            return None
        result = np.ascontiguousarray(value, dtype=dtype)
        if shape is not None and result.shape != shape:
            raise ValueError(f"{name} must have shape {shape}, got {result.shape}")
        if not np.isfinite(result).all():
            raise ValueError(f"{name} must be finite")
        return result

    def add_mesh(
        self,
        name: str,
        vertices: np.ndarray,
        indices: np.ndarray,
        color: tuple[float, float, float] = (0.8, 0.8, 0.85),
        solid: bool = False,
        normals: np.ndarray | None = None,
        vertex_colors: np.ndarray | None = None,
        texcoords: np.ndarray | None = None,
        albedo_texture: np.ndarray | None = None,
    ) -> None:
        if name in self.meshes:
            raise ValueError(f"OVRTX mesh {name!r} is already registered")
        vertices_value = self._array(
            vertices, dtype=np.float32, name=f"{name} vertices"
        )
        faces = self._array(indices, dtype=np.int32, name=f"{name} faces")
        assert vertices_value is not None and faces is not None
        if vertices_value.ndim != 2 or vertices_value.shape[1] != 3:
            raise ValueError(f"OVRTX mesh {name!r} vertices must have shape (N, 3)")
        if faces.ndim != 2 or faces.shape[1] != 3:
            raise ValueError(f"OVRTX mesh {name!r} faces must have shape (M, 3)")
        count = len(vertices_value)
        normals_value = self._array(
            normals,
            dtype=np.float32,
            shape=(count, 3) if normals is not None else None,
            name=f"{name} normals",
        )
        colors_value = self._array(
            vertex_colors,
            dtype=np.float32,
            name=f"{name} vertex colors",
        )
        if colors_value is not None and (
            colors_value.ndim != 2
            or colors_value.shape[0] != count
            or colors_value.shape[1] not in (3, 4)
        ):
            raise ValueError(
                f"OVRTX mesh {name!r} vertex colors must have shape (N, 3|4)"
            )
        texcoords_value = self._array(
            texcoords,
            dtype=np.float32,
            shape=(count, 2) if texcoords is not None else None,
            name=f"{name} texture coordinates",
        )
        texture_value = None
        if albedo_texture is not None:
            texture_value = np.ascontiguousarray(albedo_texture, dtype=np.uint8)
            if texture_value.ndim != 3 or texture_value.shape[2] not in (3, 4):
                raise ValueError("OVRTX albedo textures must have shape (H, W, 3|4)")
            if texcoords_value is None:
                raise ValueError("OVRTX textured meshes require texture coordinates")
        self.meshes[name] = {
            "vertices": vertices_value,
            "faces": faces,
            "color": np.asarray(color, dtype=np.float32),
            "solid": bool(solid),
            "normals": normals_value,
            "vertex_colors": colors_value,
            "texcoords": texcoords_value,
            "albedo_texture": texture_value,
        }

    def add_deformable_mesh(self, *args, **kwargs) -> None:
        del args, kwargs
        raise NotImplementedError(
            "OVRTX bundle v1 supports fixed-topology rigid mesh poses only"
        )

    def update_dynamic_mesh(self, *args, **kwargs) -> None:
        del args, kwargs
        raise NotImplementedError(
            "OVRTX bundle v1 does not support dynamic-topology meshes"
        )

    def update_pose(self, name: str, pos: np.ndarray, quat: np.ndarray) -> None:
        if name not in self.meshes:
            return
        pose = np.concatenate(
            (
                np.asarray(pos, dtype=np.float64).reshape(3),
                np.asarray(quat, dtype=np.float64).reshape(4),
            )
        )
        if not np.isfinite(pose).all():
            raise ValueError(f"OVRTX pose for {name!r} must be finite")
        norm = float(np.linalg.norm(pose[3:]))
        if norm <= 1.0e-12:
            raise ValueError(f"OVRTX quaternion for {name!r} must be nonzero")
        pose[3:] /= norm
        self._stage_poses[name] = pose

    def update_texture(self, name: str, image: np.ndarray) -> None:
        if name not in self.meshes:
            return
        initial = self.meshes[name]["albedo_texture"]
        if initial is None:
            raise ValueError(f"OVRTX mesh {name!r} has no albedo texture to update")
        texture = np.asarray(image)
        if (
            texture.dtype != np.uint8
            or texture.ndim != 3
            or texture.shape[2] not in (3, 4)
            or texture.shape[:2] != initial.shape[:2]
        ):
            raise ValueError(
                f"OVRTX texture for {name!r} must be uint8 (H, W, 3|4) with "
                f"(H, W) = {initial.shape[:2]}, got {texture.dtype} {texture.shape}"
            )
        state = self._textures.get(name)
        if state is None:
            # Index 0 is the initial map, written once as the mesh asset texture.
            state = self._textures[name] = {
                "directory": safe_prim_name(name, self._texture_dirs),
                "files": [None],
                "last": initial,
                "pending": None,
                "indices": [0] * len(self._times),
            }
        if np.array_equal(state["last"], texture):
            state["pending"] = None
        else:
            # Own a copy: callers commonly update their field buffer in place.
            state["pending"] = texture.copy()

    def _write_texture(self, state: dict[str, Any], image: np.ndarray) -> None:
        relative = Path("textures") / state["directory"] / f"{len(state['files']):06d}.png"
        path = self.out_dir / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        if self._texture_writer is None:
            self._texture_writer = ThreadPoolExecutor(
                _TEXTURE_WRITERS, thread_name_prefix="ovrtx-texture"
            )
        while len(self._texture_writes) >= _TEXTURE_BACKLOG:
            self._texture_writes.popleft().result()
        self._texture_writes.append(
            self._texture_writer.submit(
                lambda: Image.fromarray(image).save(path, compress_level=1)
            )
        )
        state["files"].append(relative.as_posix())
        state["last"] = image

    def _finish_texture_writes(self) -> None:
        try:
            while self._texture_writes:
                self._texture_writes.popleft().result()
        finally:
            if self._texture_writer is not None:
                self._texture_writer.shutdown()
                self._texture_writer = None

    def add_camera(
        self,
        name: str,
        *,
        width: int,
        height: int,
        intrinsic_matrix: np.ndarray,
        horizontal_aperture: float,
        vertical_aperture: float,
        focal_length: float,
        clipping_range_m: tuple[float, float],
        pose_convention: str = "opengl",
        source_path: str | None = None,
    ) -> None:
        if name in self.cameras:
            raise ValueError(f"OVRTX camera {name!r} is already registered")
        intrinsics = np.asarray(intrinsic_matrix, dtype=np.float64)
        if intrinsics.shape != (3, 3) or not np.isfinite(intrinsics).all():
            raise ValueError("OVRTX camera intrinsics must be a finite 3x3 matrix")
        near, far = (float(value) for value in clipping_range_m)
        if width <= 0 or height <= 0 or near <= 0.0 or far <= near:
            raise ValueError("OVRTX camera resolution/clipping range is invalid")
        if pose_convention != "opengl":
            raise ValueError("OVRTX bundle v1 camera poses must use OpenGL convention")
        self.cameras[name] = {
            "name": name,
            "width": int(width),
            "height": int(height),
            "intrinsic_matrix": intrinsics.tolist(),
            "horizontal_aperture": float(horizontal_aperture),
            "vertical_aperture": float(vertical_aperture),
            "focal_length": float(focal_length),
            "clipping_range_m": [near, far],
            "pose_convention": pose_convention,
            "source_path": source_path,
        }

    def update_camera_pose(
        self, name: str, pos: np.ndarray, quat: np.ndarray
    ) -> None:
        if name not in self.cameras:
            return
        pose = np.concatenate(
            (
                np.asarray(pos, dtype=np.float64).reshape(3),
                np.asarray(quat, dtype=np.float64).reshape(4),
            )
        )
        if not np.isfinite(pose).all():
            raise ValueError(f"OVRTX camera pose for {name!r} must be finite")
        norm = float(np.linalg.norm(pose[3:]))
        if norm <= 1.0e-12:
            raise ValueError(f"OVRTX camera quaternion for {name!r} must be nonzero")
        pose[3:] /= norm
        self._stage_camera_poses[name] = pose

    def set_source_metadata(self, name: str, metadata: dict[str, Any]) -> None:
        self.source_metadata[name] = dict(metadata)

    def set_sequence_metadata(self, metadata: dict[str, Any]) -> None:
        self.sequence_metadata.update(metadata)

    def frame(self, t: float) -> None:
        self._install_fallback_camera()
        if not self.meshes:
            raise RuntimeError("OVRTX capture has no registered meshes")
        if not self.cameras:
            raise RuntimeError("OVRTX capture has no registered cameras")
        missing_meshes = [name for name in self.meshes if name not in self._stage_poses]
        missing_cameras = [
            name for name in self.cameras if name not in self._stage_camera_poses
        ]
        if missing_meshes or missing_cameras:
            raise RuntimeError(
                "OVRTX first frame is incomplete: "
                f"missing meshes={missing_meshes[:5]} cameras={missing_cameras}"
            )
        self._times.append(float(t))
        self._object_poses.append(
            np.stack([self._stage_poses[name] for name in self.meshes])
        )
        self._camera_poses.append(
            np.stack([self._stage_camera_poses[name] for name in self.cameras])
        )
        for state in self._textures.values():
            if state["pending"] is not None:
                self._write_texture(state, state["pending"])
                state["pending"] = None
            state["indices"].append(len(state["files"]) - 1)

    @staticmethod
    def _package_version(name: str) -> str:
        try:
            return importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            return "unknown"

    @staticmethod
    def _git_revision() -> str | None:
        try:
            root = Path(__file__).resolve().parents[4]
            return subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=root, text=True
            ).strip()
        except (OSError, subprocess.CalledProcessError):
            return None

    @staticmethod
    def _json_default(value: Any) -> Any:
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, Path):
            return str(value)
        raise TypeError(f"{type(value).__name__} is not JSON serializable")

    def close(self) -> None:
        self._finish_texture_writes()
        if not self._times:
            logger.warning("OVRTX capture: no frames; not writing {}", self.out_dir)
            return
        default_camera = self.default_camera or next(iter(self.cameras))
        if default_camera not in self.cameras:
            raise ValueError(
                f"OVRTX default camera {default_camera!r} was not registered"
            )
        self.out_dir.mkdir(parents=True, exist_ok=True)
        assets_dir = self.out_dir / "assets"
        assets_dir.mkdir(parents=True, exist_ok=False)
        used_names: set[str] = set()
        objects: list[dict[str, Any]] = []
        assets_by_content: dict[str, tuple[Path, str | None]] = {}
        for index, (name, data) in enumerate(self.meshes.items()):
            prim_name = safe_prim_name(name, used_names)
            key = mesh_asset_key(data)
            if name in self._textures:
                # A per-frame texture must not swap the map of shared assets.
                key = f"{key}:{name}"
            if key not in assets_by_content:
                asset_path = assets_dir / f"{prim_name}.usda"
                texture_name = write_mesh_asset(asset_path, prim_name, data)
                assets_by_content[key] = asset_path, texture_name
            asset_path, texture_name = assets_by_content[key]
            item = {
                "index": index,
                "name": name,
                "prim_name": prim_name,
                "asset": str(asset_path.relative_to(self.out_dir)),
                "texture": None
                if texture_name is None
                else str((assets_dir / texture_name).relative_to(self.out_dir)),
                "metadata": self.source_metadata.get(name, {}),
            }
            if name in self._textures:
                item["texture_sequence"] = [
                    item["texture"],
                    *self._textures[name]["files"][1:],
                ]
            objects.append(item)
        camera_used_names = set(used_names)
        cameras: list[dict[str, Any]] = []
        for index, (name, camera) in enumerate(self.cameras.items()):
            cameras.append(
                {
                    **camera,
                    "index": index,
                    "prim_name": safe_prim_name(f"camera_{name}", camera_used_names),
                }
            )

        object_poses = np.asarray(self._object_poses, dtype=np.float64)
        camera_poses = np.asarray(self._camera_poses, dtype=np.float64)
        trajectory_path = self.out_dir / "trajectory.h5"
        with h5py.File(trajectory_path, "x") as data:
            data.create_dataset("time_s", data=np.asarray(self._times, dtype=np.float64))
            data.create_dataset(
                "world_from_object_xyzw",
                data=object_poses,
                compression="lzf",
                shuffle=True,
            )
            data.create_dataset(
                "world_from_camera_xyzw",
                data=camera_poses,
                compression="lzf",
                shuffle=True,
            )
            strings = h5py.string_dtype(encoding="utf-8")
            data.create_dataset(
                "object_names",
                data=np.asarray(list(self.meshes), dtype=object),
                dtype=strings,
            )
            data.create_dataset(
                "camera_names",
                data=np.asarray(list(self.cameras), dtype=object),
                dtype=strings,
            )
            data.attrs["pose_convention"] = (
                "world_from_entity: position XYZ + quaternion XYZW"
            )
            if self._textures:
                texture_index = np.full(
                    (len(self._times), len(self.meshes)), -1, dtype=np.int32
                )
                for index, name in enumerate(self.meshes):
                    if name in self._textures:
                        texture_index[:, index] = self._textures[name]["indices"]
                data.create_dataset(
                    "texture_index",
                    data=texture_index,
                    compression="lzf",
                    shuffle=True,
                )

        write_inspection_stage(
            self.out_dir / "scene.usda",
            objects,
            cameras,
            object_poses[0],
            camera_poses[0],
        )
        times = np.asarray(self._times, dtype=np.float64)
        intervals = np.diff(times)
        if "fps" in self.meta:
            fps = float(self.meta["fps"])
        elif len(times) > 1:
            fps = float(1.0 / np.median(intervals))
        else:
            raise ValueError("a one-frame OVRTX bundle requires meta['fps']")
        manifest = {
            # Bundles without texture updates stay v1 for existing readers.
            "schema": SCHEMA_ID_V2 if self._textures else SCHEMA_ID,
            "frames": len(times),
            "fps": fps,
            "first_time_s": float(times[0]),
            "last_time_s": float(times[-1]),
            "trajectory": trajectory_path.name,
            "inspection_scene": "scene.usda",
            "coordinates": {
                "world": "right-handed Z-up, metres",
                "quaternion_order": "xyzw",
                "pose": "world_from_entity",
            },
            "default_camera": default_camera,
            "objects": objects,
            "cameras": cameras,
            "source": {
                **self.meta,
                "git_revision": self._git_revision(),
                "packages": {
                    name: self._package_version(name)
                    for name in ("litchisim", "newton", "warp-lang")
                },
            },
            "sequence_metadata": self.sequence_metadata,
        }
        manifest_path = self.out_dir / "manifest.json"
        with manifest_path.open("x", encoding="utf-8") as stream:
            json.dump(
                manifest,
                stream,
                indent=2,
                sort_keys=True,
                default=self._json_default,
            )
            stream.write("\n")
        validate_bundle(manifest, self.out_dir)
        logger.info(
            "OVRTX capture: wrote {} frames, {} meshes, {} cameras to {}",
            len(times),
            len(objects),
            len(cameras),
            self.out_dir,
        )
