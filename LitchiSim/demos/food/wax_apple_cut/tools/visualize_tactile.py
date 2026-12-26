#!/usr/bin/env python3
"""Render wax-apple cutting with geometry-only tactile proximity maps."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import yaml

from demos.food.wax_apple_cut.scene import build
from litchisim.engine.frontend.base import Frontend
from litchisim.render.diagnostic_video import (
    single_frame as _single_frame,
    write_video as _write_video,
)


FINGERS = ("thumb", "index", "middle", "ring", "pinky")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/wax_apple_cut.yaml"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/wax_apple_cut_tactile"),
    )
    parser.add_argument("--fps", type=float, default=15.0)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    return parser.parse_args()


def _rotation_matrix_xyzw(quaternion: np.ndarray) -> np.ndarray:
    values = np.asarray(quaternion, dtype=np.float64)
    norm = np.linalg.norm(values)
    x, y, z, w = values / norm
    return np.asarray(
        (
            (
                1.0 - 2.0 * (y * y + z * z),
                2.0 * (x * y - z * w),
                2.0 * (x * z + y * w),
            ),
            (
                2.0 * (x * y + z * w),
                1.0 - 2.0 * (x * x + z * z),
                2.0 * (y * z - x * w),
            ),
            (
                2.0 * (x * z - y * w),
                2.0 * (y * z + x * w),
                1.0 - 2.0 * (x * x + y * y),
            ),
        ),
        dtype=np.float64,
    )


@dataclass
class _Mesh:
    vertices: np.ndarray
    color_bgr: np.ndarray
    vertex_colors_bgr: np.ndarray | None
    position: np.ndarray
    quaternion_xyzw: np.ndarray


class _CaptureFrontend(Frontend):
    def __init__(
        self,
        *,
        width: int,
        height: int,
        camera_position: np.ndarray,
        camera_target: np.ndarray,
    ) -> None:
        self.width = int(width)
        self.height = int(height)
        self.meshes: dict[str, _Mesh] = {}
        self.particle_positions: dict[str, np.ndarray] = {}
        self.images: dict[str, np.ndarray] = {}
        self.scalars: dict[str, float] = {}
        self.times: list[float] = []
        self.rgb_frames: list[np.ndarray] = []
        self.maps: list[np.ndarray] = []
        self.raw: list[np.ndarray] = []
        self.center_distances: list[np.ndarray] = []
        self.phase_indices: list[int] = []
        self.damage: list[int] = []

        camera_position = np.asarray(camera_position, dtype=np.float64)
        forward = np.asarray(camera_target, dtype=np.float64) - camera_position
        forward /= np.linalg.norm(forward)
        right = np.cross(forward, np.asarray((0.0, 0.0, 1.0)))
        right /= np.linalg.norm(right)
        up = np.cross(right, forward)
        self._camera_position = camera_position
        self._view_axes = np.stack((right, up, forward), axis=0)
        self._focal = 0.5 * self.height / np.tan(np.deg2rad(45.0) * 0.5)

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
        del indices, solid, normals, texcoords, albedo_texture
        rgb = np.clip(np.asarray(color, dtype=np.float32), 0.0, 1.0)
        if name == "cutting_board":
            rgb = np.asarray((0.55, 0.31, 0.14), dtype=np.float32)
        colors_bgr = None
        if vertex_colors is not None and len(vertex_colors) == len(vertices):
            colors_bgr = np.clip(
                np.asarray(vertex_colors, dtype=np.float32)[:, ::-1] * 255.0,
                0.0,
                255.0,
            ).astype(np.uint8)
        self.meshes[name] = _Mesh(
            vertices=np.asarray(vertices, dtype=np.float32).copy(),
            color_bgr=np.rint(rgb[::-1] * 255.0).astype(np.uint8),
            vertex_colors_bgr=colors_bgr,
            position=np.zeros(3, dtype=np.float32),
            quaternion_xyzw=np.asarray(
                (0.0, 0.0, 0.0, 1.0), dtype=np.float32
            ),
        )

    def update_pose(
        self,
        name: str,
        pos: np.ndarray,
        quat: np.ndarray,
    ) -> None:
        mesh = self.meshes.get(name)
        if mesh is not None:
            mesh.position = np.asarray(pos, dtype=np.float32).copy()
            mesh.quaternion_xyzw = np.asarray(quat, dtype=np.float32).copy()

    def update_dynamic_mesh(
        self,
        name: str,
        vertices: np.ndarray,
        indices: np.ndarray,
        normals: np.ndarray | None = None,
        vertex_colors: np.ndarray | None = None,
    ) -> None:
        del indices, normals
        mesh = self.meshes[name]
        mesh.vertices = np.asarray(vertices, dtype=np.float32).copy()
        if vertex_colors is not None:
            mesh.vertex_colors_bgr = np.clip(
                np.asarray(vertex_colors, dtype=np.float32)[:, ::-1] * 255.0,
                0.0,
                255.0,
            ).astype(np.uint8)

    def add_particles(
        self,
        name: str,
        count: int,
        radius: float,
        color: tuple[float, float, float] = (0.2, 0.5, 1.0),
    ) -> None:
        del radius, color
        self.particle_positions[name] = np.zeros((count, 3), dtype=np.float32)

    def update_particles(
        self,
        name: str,
        positions: np.ndarray,
        colors: np.ndarray | None = None,
    ) -> None:
        del colors
        self.particle_positions[name] = np.asarray(
            positions, dtype=np.float32
        ).copy()

    def add_image(self, name: str, kind: str = "color") -> None:
        del name, kind

    def update_image(self, name: str, image: np.ndarray) -> None:
        self.images[name] = np.asarray(image).copy()

    def add_scalar(self, name: str) -> None:
        del name

    def update_scalar(self, name: str, value: float) -> None:
        self.scalars[name] = float(value)

    def _project(
        self, points: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        camera = (points - self._camera_position) @ self._view_axes.T
        depth = camera[:, 2]
        x = np.rint(
            self.width * 0.5 + self._focal * camera[:, 0] / depth
        ).astype(np.int32)
        y = np.rint(
            self.height * 0.5 - self._focal * camera[:, 1] / depth
        ).astype(np.int32)
        return x, y, depth

    def _render(self) -> np.ndarray:
        points: list[np.ndarray] = []
        colors: list[np.ndarray] = []
        for name, mesh in self.meshes.items():
            maximum = 7000 if name == "wax_apple/dynamic" else 600
            if name in {"table_support", "cutting_board"}:
                maximum = 2000
            stride = max(1, int(np.ceil(len(mesh.vertices) / maximum)))
            local = mesh.vertices[::stride]
            rotation = _rotation_matrix_xyzw(mesh.quaternion_xyzw)
            world = local @ rotation.T + mesh.position
            points.append(world)
            if (
                mesh.vertex_colors_bgr is not None
                and len(mesh.vertex_colors_bgr) == len(mesh.vertices)
            ):
                colors.append(mesh.vertex_colors_bgr[::stride])
            else:
                colors.append(
                    np.repeat(mesh.color_bgr[None, :], len(world), axis=0)
                )

        canvas = np.full(
            (self.height, self.width, 3), (18, 18, 22), dtype=np.uint8
        )
        if points:
            world = np.concatenate(points, axis=0)
            bgr = np.concatenate(colors, axis=0)
            pixel_x, pixel_y, depth = self._project(world)
            valid = (
                (depth > 0.01)
                & (pixel_x >= 0)
                & (pixel_x < self.width)
                & (pixel_y >= 0)
                & (pixel_y < self.height)
            )
            pixel_x = pixel_x[valid]
            pixel_y = pixel_y[valid]
            depth = depth[valid]
            bgr = bgr[valid]
            for offset_x, offset_y in ((0, 0), (1, 0), (0, 1), (1, 1)):
                x = np.clip(pixel_x + offset_x, 0, self.width - 1)
                y = np.clip(pixel_y + offset_y, 0, self.height - 1)
                flat = y * self.width + x
                order = np.argsort(depth)
                _, first = np.unique(flat[order], return_index=True)
                selected = order[first]
                canvas.reshape(-1, 3)[flat[selected]] = bgr[selected]

        centers = self.particle_positions.get("sensors/sharpa_tactile_centers")
        if centers is not None and len(centers):
            pixel_x, pixel_y, depth = self._project(centers)
            for x, y, z in zip(pixel_x, pixel_y, depth, strict=True):
                if z > 0.01 and 0 <= x < self.width and 0 <= y < self.height:
                    cv2.circle(canvas, (int(x), int(y)), 4, (20, 120, 255), -1)
        return canvas

    def frame(self, t: float) -> None:
        keys = [
            f"sensors/left_sharpa/{finger}_proximity_map"
            for finger in FINGERS
        ]
        if not all(key in self.images for key in keys):
            return
        maps = np.stack([self.images[key] for key in keys]).astype(np.uint8)
        distances = np.asarray(
            [
                self.scalars[f"sensors/left_sharpa/{finger}_distance_m"]
                for finger in FINGERS
            ],
            dtype=np.float32,
        )
        self.times.append(float(t))
        self.rgb_frames.append(self._render())
        self.maps.append(maps)
        self.raw.append((255 - maps).astype(np.uint8))
        self.center_distances.append(distances)
        self.phase_indices.append(int(self.scalars.get("task/phase_index", 0.0)))
        self.damage.append(int(self.scalars.get("cut/damaged_voxels", 0.0)))


def _frames(
    capture: _CaptureFrontend,
    *,
    kind: str,
):
    tactile_frames = capture.maps if kind == "proximity" else capture.raw
    for index, (time_s, rgb, tactile) in enumerate(
        zip(capture.times, capture.rgb_frames, tactile_frames, strict=True)
    ):
        yield _single_frame(
            rgb,
            tactile,
            header=(
                f"WAX APPLE | t={time_s:.3f}s | phase={capture.phase_indices[index]} "
                f"| damaged voxels={capture.damage[index]} | GEOMETRY ONLY"
            ),
            rgb_title="Software diagnostic view of scripted rigid-mesh task",
            tactile_title=(
                "Left pad mesh proximity_map (NO FORCE / NO PRESSURE)"
                if kind == "proximity"
                else "Synthetic inverse proximity image (NO OPTICAL MODEL)"
            ),
        )


def main() -> None:
    args = _parse_args()
    if args.fps <= 0.0:
        raise ValueError("--fps must be positive")
    cfg = yaml.safe_load(args.config.read_text())
    dt = float(cfg["sim"]["dt"])
    cfg["render"]["every"] = max(1, int(round(1.0 / (args.fps * dt))))
    cfg["tactile_sensor"]["proximity_map"]["enabled"] = True
    args.output_dir.mkdir(parents=True, exist_ok=True)

    setup = build(cfg, args.config)
    camera = cfg["render"]["camera"]
    capture = _CaptureFrontend(
        width=args.width,
        height=args.height,
        camera_position=np.asarray(camera["position"], dtype=np.float64),
        camera_target=np.asarray(camera["look_target"], dtype=np.float64),
    )
    setup.register(capture)
    for step in range(int(setup.duration / setup.dt)):
        time_s = step * setup.dt
        setup.step(time_s, {})
        if step % setup.every == 0:
            setup.snapshot(capture, time_s)
            capture.frame(time_s)
    setup.verify()

    proximity_path = args.output_dir / "01_wax_apple_mesh_proximity.mp4"
    raw_path = args.output_dir / "02_wax_apple_mesh_proximity_raw.mp4"
    outputs = {}
    for name, path, kind in (
        ("mesh_proximity", proximity_path, "proximity"),
        ("synthetic_raw", raw_path, "raw"),
    ):
        count = _write_video(path, _frames(capture, kind=kind), args.fps)
        outputs[name] = {
            "path": str(path),
            "frames": count,
            "fps": args.fps,
            "bytes": path.stat().st_size,
        }
        print(f"wrote {name}: {path} ({count} frames)")

    cache_path = args.output_dir / "capture.npz"
    np.savez_compressed(
        cache_path,
        times=np.asarray(capture.times, dtype=np.float64),
        proximity_map=np.stack(capture.maps),
        raw_image=np.stack(capture.raw),
        center_distance_m=np.stack(capture.center_distances),
        phase_index=np.asarray(capture.phase_indices, dtype=np.int32),
        damaged_voxels=np.asarray(capture.damage, dtype=np.int32),
    )
    manifest = {
        "simulation_config": str(args.config),
        "observation_kind": "mesh_surface_proximity_not_contact_force",
        "warning": (
            "This custom WarpRigidCut scene has no per-contact force export. "
            "The maps visualize geometry only and are not MeshTactileSensor force maps."
        ),
        "capture_frames": len(capture.times),
        "capture_times_s": [float(capture.times[0]), float(capture.times[-1])],
        "cache": str(cache_path),
        "outputs": outputs,
    }
    manifest_path = args.output_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"wrote manifest: {manifest_path}")


if __name__ == "__main__":
    main()
