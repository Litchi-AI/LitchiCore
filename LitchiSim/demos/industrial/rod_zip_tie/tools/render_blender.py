"""Render rod_zip_tie cache from the fixed iso camera.

Run with Blender:

    blender --background --python demos/industrial/rod_zip_tie/tools/render_blender.py -- \
        --cache outputs/rod_zip_tie/storyboard/cache.npz \
        --output-root outputs/rod_zip_tie/storyboard \
        --project-root .
"""
from __future__ import annotations

import argparse
import json
import sys
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[4]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from demos.industrial.rod_zip_tie.frames import path_frames, roll_frames, smooth_frame_normals, stabilize_frame_signs

try:
    import bpy
    from mathutils import Matrix, Quaternion, Vector
except ModuleNotFoundError as exc:  # pragma: no cover - this script is run by Blender.
    raise SystemExit("render_blender.py must be run inside Blender") from exc


def _parse_args() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path, default=Path("outputs/rod_zip_tie/storyboard/cache.npz"))
    p.add_argument("--output-root", type=Path, default=Path("outputs/rod_zip_tie/storyboard"))
    p.add_argument("--project-root", type=Path, default=Path("."))
    p.add_argument("--views", default="iso")
    p.add_argument("--engine", default="auto", choices=("auto", "cycles", "eevee", "workbench"))
    p.add_argument("--skip-frames", action="store_true")
    p.add_argument("--skip-mp4", action="store_true")
    return p.parse_args(argv)


def _clear_scene() -> None:
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete()


def _mat(name: str, color: tuple[float, float, float], roughness: float = 0.65):
    rgb = tuple(max(0.0, min(1.0, float(c))) for c in color)
    rgba = (*rgb, 1.0)
    mat = bpy.data.materials.new(name)
    mat.diffuse_color = rgba
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf is not None:
        if "Base Color" in bsdf.inputs:
            bsdf.inputs["Base Color"].default_value = rgba
        if "Roughness" in bsdf.inputs:
            bsdf.inputs["Roughness"].default_value = float(roughness)
        if "Metallic" in bsdf.inputs:
            bsdf.inputs["Metallic"].default_value = 0.0
        if "Alpha" in bsdf.inputs:
            bsdf.inputs["Alpha"].default_value = 1.0
    return mat


def _cube(name: str, half_extents, mat):
    bpy.ops.mesh.primitive_cube_add(size=1.0)
    obj = bpy.context.object
    obj.name = name
    obj.dimensions = (2.0 * float(half_extents[0]), 2.0 * float(half_extents[1]), 2.0 * float(half_extents[2]))
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    obj.data.materials.append(mat)
    return obj


def _curve(name: str, n: int, radius: float, mat):
    curve = bpy.data.curves.new(name, type="CURVE")
    curve.dimensions = "3D"
    curve.resolution_u = 2
    curve.bevel_depth = float(radius)
    curve.bevel_resolution = 5
    spl = curve.splines.new("POLY")
    spl.points.add(n - 1)
    obj = bpy.data.objects.new(name, curve)
    bpy.context.collection.objects.link(obj)
    obj.data.materials.append(mat)
    return obj


def _update_curve(obj, points: np.ndarray) -> None:
    spl = obj.data.splines[0]
    if len(spl.points) != points.shape[0]:
        raise ValueError(f"{obj.name}: expected {len(spl.points)} points, got {points.shape[0]}")
    for p, xyz in zip(spl.points, points):
        p.co = (float(xyz[0]), float(xyz[1]), float(xyz[2]), 1.0)


def _set_pose(obj, pos: np.ndarray, quat_xyzw: np.ndarray) -> None:
    obj.location = (float(pos[0]), float(pos[1]), float(pos[2]))
    # Blender mathutils is an external wxyz boundary.
    obj.rotation_euler = Quaternion((float(quat_xyzw[3]), float(quat_xyzw[0]), float(quat_xyzw[1]), float(quat_xyzw[2]))).to_euler()


def _look_at(obj, eye, target) -> None:
    obj.location = tuple(float(v) for v in eye)
    direction = Vector(tuple(float(v) for v in target)) - obj.location
    obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


def _setup_render(config: dict, fps: float, engine_choice: str = "auto") -> None:
    render_cfg = config.get("render", {})
    resolution = render_cfg.get("resolution", [1600, 900])
    scene = bpy.context.scene
    scene.frame_start = 1
    scene.render.fps = int(round(fps))
    scene.render.resolution_x = int(resolution[0])
    scene.render.resolution_y = int(resolution[1])
    scene.render.film_transparent = False
    view = scene.view_settings
    for transform in ("AgX", "Standard"):
        try:
            view.view_transform = transform
            break
        except TypeError:
            continue
    for look in ("Medium High Contrast", "High Contrast", "None"):
        try:
            view.look = look
            break
        except TypeError:
            continue
    view.exposure = float(render_cfg.get("exposure", -1.05))
    view.gamma = float(render_cfg.get("gamma", 1.0))
    engines = {item.identifier for item in scene.render.bl_rna.properties["engine"].enum_items}
    preferences = {
        "auto": ("CYCLES", "BLENDER_EEVEE_NEXT", "BLENDER_EEVEE", "BLENDER_WORKBENCH"),
        "cycles": ("CYCLES",),
        "eevee": ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE"),
        "workbench": ("BLENDER_WORKBENCH",),
    }
    for engine in preferences[engine_choice]:
        if engine in engines:
            scene.render.engine = engine
            break
    else:
        raise RuntimeError(f"No supported Blender render engine for choice {engine_choice!r}; available={sorted(engines)}")
    if scene.render.engine == "CYCLES":
        scene.cycles.samples = int(render_cfg.get("cycles_samples", 56))
        scene.cycles.use_denoising = True
    elif scene.render.engine in {"BLENDER_EEVEE_NEXT", "BLENDER_EEVEE"}:
        scene.eevee.taa_render_samples = int(render_cfg.get("eevee_samples", 48))
        if hasattr(scene.eevee, "use_gtao"):
            scene.eevee.use_gtao = bool(render_cfg.get("ambient_occlusion", False))
    world = bpy.data.worlds.new("rod_zip_tie_world")
    bg = render_cfg.get("background", [0.014, 0.016, 0.018])
    world.color = (float(bg[0]), float(bg[1]), float(bg[2]))
    world.use_nodes = True
    bg_node = world.node_tree.nodes.get("Background") if world.node_tree else None
    if bg_node is not None:
        if "Color" in bg_node.inputs:
            bg_node.inputs["Color"].default_value = (
                float(bg[0]),
                float(bg[1]),
                float(bg[2]),
                1.0,
            )
        if "Strength" in bg_node.inputs:
            bg_node.inputs["Strength"].default_value = float(render_cfg.get("world_strength", 0.18))
    scene.world = world


def _add_lights(config: dict) -> None:
    render_cfg = config.get("render", {})
    if str(render_cfg.get("lighting_mode", "studio")).lower() == "global":
        energy = float(render_cfg.get("global_light_energy", 36.0))
        size = float(render_cfg.get("global_light_size", 4.0))
        use_shadow = bool(render_cfg.get("global_light_shadow", False))
        lights = [
            ("global_top", (0.0, 0.0, 2.8)),
            ("global_front", (0.0, -2.1, 1.1)),
            ("global_back", (0.0, 2.1, 1.1)),
            ("global_left", (-1.8, 0.0, 1.0)),
            ("global_right", (1.8, 0.0, 1.0)),
        ]
        for name, loc in lights:
            bpy.ops.object.light_add(type="AREA", location=loc)
            light = bpy.context.object
            light.name = name
            light.data.energy = energy
            light.data.size = size
            if hasattr(light.data, "use_shadow"):
                light.data.use_shadow = use_shadow
        return
    bpy.ops.object.light_add(type="AREA", location=(0.04, -0.48, 0.62))
    key = bpy.context.object
    key.name = "softbox_key"
    key.data.energy = float(render_cfg.get("key_light_energy", 150.0))
    key.data.size = float(render_cfg.get("key_light_size", 0.58))
    bpy.ops.object.light_add(type="POINT", location=(-0.44, 0.34, 0.34))
    fill = bpy.context.object
    fill.name = "low_fill_light"
    fill.data.energy = float(render_cfg.get("fill_light_energy", 8.0))
    bpy.ops.object.light_add(type="AREA", location=(0.38, 0.22, 0.42))
    rim = bpy.context.object
    rim.name = "small_rim_light"
    rim.data.energy = float(render_cfg.get("rim_light_energy", 24.0))
    rim.data.size = float(render_cfg.get("rim_light_size", 0.32))


def _add_table(mat) -> None:
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, -0.006))
    table = bpy.context.object
    table.name = "dark_table"
    table.dimensions = (1.15, 0.72, 0.012)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    table.data.materials.append(mat)


@dataclass
class _ZipTieMeshPart:
    obj: object
    rest: np.ndarray
    is_head: np.ndarray
    strap_u: np.ndarray
    strap_lateral: np.ndarray
    strap_normal: np.ndarray
    head_longitudinal: np.ndarray
    head_lateral: np.ndarray
    head_normal: np.ndarray


def _smoothstep(edge0: float, edge1: float, value: float) -> float:
    width = max(float(edge1) - float(edge0), 1.0e-8)
    x = float(np.clip((float(value) - float(edge0)) / width, 0.0, 1.0))
    return x * x * (3.0 - 2.0 * x)


class ZipTieAssetVisual:
    def __init__(
        self,
        parts: list[_ZipTieMeshPart],
        *,
        roll_radians: float = 0.0,
        head_frame: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
        frame_spatial_smoothing: float = 0.25,
        frame_temporal_smoothing: float = 0.50,
        frame_temporal_twist_limit_degrees: float = 10.0,
        frame_smoothing_iterations: int = 3,
        post_frame_spatial_smoothing: float = 0.0,
        post_frame_temporal_smoothing: float = 0.0,
        post_frame_smoothing_iterations: int = 0,
        frame_spatial_twist_limit_degrees: float = 14.0,
        lock_tail_frame_strength: float = 0.0,
        lock_tail_frame_points: int = 0,
        lock_tail_frame_transition_points: int = 8,
        lock_tail_frame_engage_distance: float = 0.014,
        lock_tail_frame_full_distance: float = 0.059,
        lock_throat_offset: np.ndarray | None = None,
        lock_pull_offset: np.ndarray | None = None,
        lock_tail_frame_target_up_world: np.ndarray | None = None,
        loop_ribbon_frame_strength: float = 0.0,
        loop_ribbon_frame_min_z_span: float = 0.010,
        loop_ribbon_frame_min_x_span: float = 0.012,
        loop_ribbon_frame_span_blend: float = 0.020,
        loop_ribbon_frame_transition: float = 0.18,
        loop_ribbon_frame_start_u: float = 0.0,
        loop_ribbon_frame_end_u: float = 1.0,
        planar_ribbon_frame_strength: float = 0.0,
        planar_ribbon_side_world: np.ndarray | None = None,
        planar_ribbon_min_side_projection: float = 0.0,
    ):
        self.parts = parts
        self.roll_radians = float(roll_radians)
        self.head_frame = head_frame
        self.frame_spatial_smoothing = float(frame_spatial_smoothing)
        self.frame_temporal_smoothing = float(frame_temporal_smoothing)
        self.frame_temporal_twist_limit_radians = np.deg2rad(max(0.0, float(frame_temporal_twist_limit_degrees)))
        self.frame_smoothing_iterations = int(frame_smoothing_iterations)
        self.post_frame_spatial_smoothing = float(np.clip(post_frame_spatial_smoothing, 0.0, 0.95))
        self.post_frame_temporal_smoothing = float(np.clip(post_frame_temporal_smoothing, 0.0, 0.95))
        self.post_frame_smoothing_iterations = max(0, int(post_frame_smoothing_iterations))
        self.frame_spatial_twist_limit_radians = np.deg2rad(max(0.0, float(frame_spatial_twist_limit_degrees)))
        self.lock_tail_frame_strength = float(np.clip(lock_tail_frame_strength, 0.0, 1.0))
        self.lock_tail_frame_points = max(0, int(lock_tail_frame_points))
        self.lock_tail_frame_transition_points = max(0, int(lock_tail_frame_transition_points))
        self.lock_tail_frame_engage_distance = float(lock_tail_frame_engage_distance)
        self.lock_tail_frame_full_distance = float(lock_tail_frame_full_distance)
        self.lock_throat_offset = None if lock_throat_offset is None else np.asarray(lock_throat_offset, dtype=np.float64)
        self.lock_pull_offset = None if lock_pull_offset is None else np.asarray(lock_pull_offset, dtype=np.float64)
        self.lock_tail_frame_target_up_world = None if lock_tail_frame_target_up_world is None else _unit_vector(lock_tail_frame_target_up_world, (0.0, 0.0, -1.0))
        self.loop_ribbon_frame_strength = float(np.clip(loop_ribbon_frame_strength, 0.0, 1.0))
        self.loop_ribbon_frame_min_z_span = max(0.0, float(loop_ribbon_frame_min_z_span))
        self.loop_ribbon_frame_min_x_span = max(0.0, float(loop_ribbon_frame_min_x_span))
        self.loop_ribbon_frame_span_blend = max(1.0e-6, float(loop_ribbon_frame_span_blend))
        self.loop_ribbon_frame_transition = max(1.0e-3, float(loop_ribbon_frame_transition))
        self.loop_ribbon_frame_start_u = float(loop_ribbon_frame_start_u)
        self.loop_ribbon_frame_end_u = float(loop_ribbon_frame_end_u)
        self.planar_ribbon_frame_strength = float(np.clip(planar_ribbon_frame_strength, 0.0, 1.0))
        self.planar_ribbon_side_world = _unit_vector(
            planar_ribbon_side_world if planar_ribbon_side_world is not None else (-1.0, 0.0, 0.0),
            (-1.0, 0.0, 0.0),
        )
        self.planar_ribbon_min_side_projection = float(np.clip(planar_ribbon_min_side_projection, 0.0, 0.95))
        self._prev_side: np.ndarray | None = None
        self._prev_up: np.ndarray | None = None
        self._last_points: np.ndarray | None = None
        self._last_frames: dict[str, np.ndarray] | None = None

    def reset_temporal_frame(self) -> None:
        self._prev_side = None
        self._prev_up = None
        self._last_points = None
        self._last_frames = None

    @staticmethod
    def _head_local_point(head_pos: np.ndarray, head_frame: tuple[np.ndarray, np.ndarray, np.ndarray], offset: np.ndarray) -> np.ndarray:
        tangent, side, up = head_frame
        off = np.asarray(offset, dtype=np.float64)
        return head_pos + side * off[0] + tangent * off[1] + up * off[2]

    def _compute_lock_tail_frame_strength(
        self,
        points: np.ndarray,
        active_head_frame: tuple[np.ndarray, np.ndarray, np.ndarray] | None,
    ) -> float:
        if (
            self.lock_tail_frame_strength <= 0.0
            or active_head_frame is None
            or self.lock_throat_offset is None
            or self.lock_pull_offset is None
        ):
            return 0.0
        throat = self._head_local_point(points[0], active_head_frame, self.lock_throat_offset)
        pull = self._head_local_point(points[0], active_head_frame, self.lock_pull_offset)
        axis = pull - throat
        axis_len = float(np.linalg.norm(axis))
        if axis_len <= 1.0e-8:
            return 0.0
        progress = float(np.dot(points[-1] - throat, axis / axis_len))
        return self.lock_tail_frame_strength * _smoothstep(
            self.lock_tail_frame_engage_distance,
            self.lock_tail_frame_full_distance,
            progress,
        )

    def _apply_loop_ribbon_frame(self, frames: dict[str, np.ndarray], points: np.ndarray) -> dict[str, np.ndarray]:
        if self.loop_ribbon_frame_strength <= 0.0:
            return frames
        pts = np.asarray(points, dtype=np.float64)
        if pts.shape[0] < 3:
            return frames
        z = pts[:, 2]
        z_span = float(np.ptp(z))
        x_span = float(np.ptp(pts[:, 0]))
        if z_span < self.loop_ribbon_frame_min_z_span or x_span < self.loop_ribbon_frame_min_x_span:
            return frames
        span_weight = _smoothstep(
            self.loop_ribbon_frame_min_z_span,
            self.loop_ribbon_frame_min_z_span + self.loop_ribbon_frame_span_blend,
            z_span,
        ) * _smoothstep(
            self.loop_ribbon_frame_min_x_span,
            self.loop_ribbon_frame_min_x_span + self.loop_ribbon_frame_span_blend,
            x_span,
        )
        if span_weight <= 1.0e-6:
            return frames

        z_center = 0.5 * (float(z.min()) + float(z.max()))
        z_half = max(0.5 * z_span, 1.0e-8)
        side = np.asarray(frames["side"], dtype=np.float64).copy()
        up = np.asarray(frames["up"], dtype=np.float64).copy()
        tangent = np.asarray(frames["tangent"], dtype=np.float64)
        cum = np.asarray(frames["cum"], dtype=np.float64)
        world_up = np.asarray([0.0, 0.0, 1.0], dtype=np.float64)
        u0 = min(self.loop_ribbon_frame_start_u, self.loop_ribbon_frame_end_u)
        u1 = max(self.loop_ribbon_frame_start_u, self.loop_ribbon_frame_end_u)
        edge = min(0.08, max(0.02, 0.25 * (u1 - u0)))

        for i in range(up.shape[0]):
            u = float(cum[i]) if i < cum.shape[0] else 0.0
            if u < u0 or u > u1:
                continue
            u_weight = 1.0
            if u0 > 0.0:
                u_weight *= _smoothstep(u0, u0 + edge, u)
            if u1 < 1.0:
                u_weight *= 1.0 - _smoothstep(u1 - edge, u1, u)
            if u_weight <= 0.0:
                continue
            z_norm = (float(z[i]) - z_center) / z_half
            z_blend = float(np.tanh(z_norm / self.loop_ribbon_frame_transition))
            local_weight = self.loop_ribbon_frame_strength * span_weight * u_weight * abs(z_blend)
            if local_weight <= 1.0e-6:
                continue
            target_world = -world_up if z_blend > 0.0 else world_up
            t = _unit_vector(tangent[i], (0.0, 1.0, 0.0))
            target_up = target_world - t * float(np.dot(target_world, t))
            if np.linalg.norm(target_up) <= 1.0e-6:
                continue
            target_up = _unit_vector(target_up, tuple(up[i]))
            mixed_up = (1.0 - local_weight) * up[i] + local_weight * target_up
            up[i] = _unit_vector(mixed_up, tuple(target_up))
            side[i] = _unit_vector(np.cross(up[i], t), tuple(side[i]))
            up[i] = _unit_vector(np.cross(t, side[i]), tuple(up[i]))

        out = dict(frames)
        out["side"] = side
        out["up"] = up
        return out

    def _apply_planar_ribbon_frame(self, frames: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        strength = self.planar_ribbon_frame_strength
        if strength <= 0.0:
            return frames
        tangent = np.asarray(frames["tangent"], dtype=np.float64)
        side = np.asarray(frames["side"], dtype=np.float64).copy()
        up = np.asarray(frames["up"], dtype=np.float64).copy()
        side_ref = self.planar_ribbon_side_world
        cum = np.asarray(frames.get("cum", np.linspace(0.0, 1.0, side.shape[0])), dtype=np.float64)
        prev_frames = self._last_frames if self._last_frames is not None else None
        prev_cum = None if prev_frames is None else np.asarray(prev_frames.get("cum", np.linspace(0.0, 1.0, side.shape[0])), dtype=np.float64)
        prev_side_values = None if prev_frames is None else np.asarray(prev_frames.get("side", []), dtype=np.float64)

        for i in range(side.shape[0]):
            t = _unit_vector(tangent[i], (0.0, 1.0, 0.0))
            prev_side_at_u = None
            if prev_cum is not None and prev_side_values is not None and prev_side_values.shape[0] > 0:
                material_u = float(cum[i]) if i < cum.shape[0] else float(i) / max(float(side.shape[0] - 1), 1.0)
                prev_side_at_u = self._sample_frame_vector(prev_cum, prev_side_values, material_u, side[i])
            target_side = side_ref - t * float(np.dot(side_ref, t))
            projection_norm = float(np.linalg.norm(target_side))
            use_temporal_fallback = projection_norm <= self.planar_ribbon_min_side_projection
            if use_temporal_fallback:
                if prev_side_at_u is not None:
                    target_side = prev_side_at_u - t * float(np.dot(prev_side_at_u, t))
                if np.linalg.norm(target_side) <= 1.0e-6:
                    target_side = side[i] - t * float(np.dot(side[i], t))
            if np.linalg.norm(target_side) <= 1.0e-6:
                continue
            target_side = _unit_vector(target_side, tuple(side[i]))
            if use_temporal_fallback and prev_side_at_u is not None:
                prev_target = prev_side_at_u - t * float(np.dot(prev_side_at_u, t))
                if np.linalg.norm(prev_target) > 1.0e-6 and float(np.dot(target_side, prev_target)) < 0.0:
                    target_side = -target_side
            elif use_temporal_fallback and i > 0 and float(np.dot(target_side, side[i - 1])) < 0.0:
                target_side = -target_side
            mixed_side = (1.0 - strength) * side[i] + strength * target_side
            if np.linalg.norm(mixed_side) <= 1.0e-6:
                mixed_side = target_side
            side[i] = _unit_vector(mixed_side, tuple(target_side))
            up[i] = _unit_vector(np.cross(t, side[i]), tuple(up[i]))

        out = dict(frames)
        out["side"] = side
        out["up"] = up
        return out

    def _apply_lock_tail_frame(
        self,
        frames: dict[str, np.ndarray],
        points: np.ndarray,
        active_head_frame: tuple[np.ndarray, np.ndarray, np.ndarray] | None,
    ) -> dict[str, np.ndarray]:
        strength = self._compute_lock_tail_frame_strength(points, active_head_frame)
        n = int(frames["tangent"].shape[0])
        if strength <= 0.0 or n <= 1 or active_head_frame is None:
            return frames

        _, head_side, _ = active_head_frame
        tail_count = self.lock_tail_frame_points if self.lock_tail_frame_points > 0 else n
        start = max(0, n - min(n, tail_count))
        transition = max(1, self.lock_tail_frame_transition_points)
        side = np.asarray(frames["side"], dtype=np.float64).copy()
        up = np.asarray(frames["up"], dtype=np.float64).copy()
        tangent = np.asarray(frames["tangent"], dtype=np.float64)

        for i in range(start, n):
            local_weight = strength * _smoothstep(float(start), float(start + transition), float(i))
            if local_weight <= 0.0:
                continue
            t = _unit_vector(tangent[i], (0.0, 1.0, 0.0))
            if self.lock_tail_frame_target_up_world is not None:
                target_up = self.lock_tail_frame_target_up_world - t * float(np.dot(self.lock_tail_frame_target_up_world, t))
                if np.linalg.norm(target_up) <= 1.0e-6:
                    continue
                target_up = _unit_vector(target_up, tuple(up[i]))
                mixed_up = (1.0 - local_weight) * up[i] + local_weight * target_up
                if np.linalg.norm(mixed_up) <= 1.0e-6:
                    mixed_up = target_up
                up[i] = _unit_vector(mixed_up, tuple(target_up))
                side[i] = _unit_vector(np.cross(up[i], t), tuple(side[i]))
                up[i] = _unit_vector(np.cross(t, side[i]), tuple(up[i]))
                continue
            target_side = head_side - t * float(np.dot(head_side, t))
            if np.linalg.norm(target_side) <= 1.0e-6:
                target_side = np.cross(up[i], t)
            target_side = _unit_vector(target_side, tuple(side[i]))
            target_up = _unit_vector(np.cross(t, target_side), tuple(up[i]))
            if float(np.dot(target_up, up[i])) < 0.0:
                target_side = -target_side
            mixed_side = (1.0 - local_weight) * side[i] + local_weight * target_side
            side[i] = _unit_vector(mixed_side, tuple(target_side))
            up[i] = _unit_vector(np.cross(t, side[i]), tuple(up[i]))

        out = dict(frames)
        out["side"] = side
        out["up"] = up
        return out

    @staticmethod
    def _rotate_about_axis(vec: np.ndarray, axis: np.ndarray, angle: float) -> np.ndarray:
        c = float(np.cos(angle))
        s = float(np.sin(angle))
        return vec * c + np.cross(axis, vec) * s + axis * float(np.dot(axis, vec)) * (1.0 - c)

    @staticmethod
    def _sample_frame_vector(cum: np.ndarray, values: np.ndarray, u: float, fallback: np.ndarray) -> np.ndarray:
        vals = np.asarray(values, dtype=np.float64)
        if vals.shape[0] == 0:
            return np.asarray(fallback, dtype=np.float64)
        cc = np.asarray(cum, dtype=np.float64)
        if cc.shape[0] != vals.shape[0]:
            idx = int(np.clip(round(float(u) * max(vals.shape[0] - 1, 0)), 0, vals.shape[0] - 1))
            return vals[idx].copy()
        uu = float(np.clip(u, float(cc[0]), float(cc[-1])))
        if uu <= float(cc[0]):
            return vals[0].copy()
        if uu >= float(cc[-1]):
            return vals[-1].copy()
        idx = int(np.searchsorted(cc, uu, side="right") - 1)
        idx = int(np.clip(idx, 0, vals.shape[0] - 2))
        den = max(float(cc[idx + 1] - cc[idx]), 1.0e-8)
        alpha = float(np.clip((uu - float(cc[idx])) / den, 0.0, 1.0))
        return (1.0 - alpha) * vals[idx] + alpha * vals[idx + 1]

    def _limit_spatial_frame_rotation(self, frames: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        limit = float(self.frame_spatial_twist_limit_radians)
        if limit <= 0.0:
            return frames
        tangent = np.asarray(frames["tangent"], dtype=np.float64)
        side = np.asarray(frames["side"], dtype=np.float64).copy()
        up = np.asarray(frames["up"], dtype=np.float64).copy()
        for i in range(1, up.shape[0]):
            t = _unit_vector(tangent[i], (0.0, 1.0, 0.0))
            prev_up = up[i - 1] - t * float(np.dot(up[i - 1], t))
            if np.linalg.norm(prev_up) <= 1.0e-6:
                continue
            prev_up = _unit_vector(prev_up, tuple(up[i - 1]))
            target_up = up[i] - t * float(np.dot(up[i], t))
            if np.linalg.norm(target_up) <= 1.0e-6:
                continue
            target_up = _unit_vector(target_up, tuple(prev_up))
            cos_angle = float(np.clip(np.dot(prev_up, target_up), -1.0, 1.0))
            signed_angle = float(np.arctan2(float(np.dot(np.cross(prev_up, target_up), t)), cos_angle))
            if abs(signed_angle) > limit:
                signed_angle = float(np.sign(signed_angle) * limit)
                up_i = _unit_vector(self._rotate_about_axis(prev_up, t, signed_angle), tuple(target_up))
                side_i = _unit_vector(np.cross(up_i, t), tuple(side[i]))
                up[i] = _unit_vector(np.cross(t, side_i), tuple(up_i))
                side[i] = side_i
            else:
                side_i = _unit_vector(np.cross(target_up, t), tuple(side[i]))
                up[i] = _unit_vector(np.cross(t, side_i), tuple(target_up))
                side[i] = side_i
        out = dict(frames)
        out["side"] = side
        out["up"] = up
        return out

    def _limit_temporal_frame_rotation(self, frames: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        limit = float(self.frame_temporal_twist_limit_radians)
        if limit <= 0.0 or self._last_frames is None:
            return frames
        tangent = np.asarray(frames["tangent"], dtype=np.float64)
        side = np.asarray(frames["side"], dtype=np.float64).copy()
        up = np.asarray(frames["up"], dtype=np.float64).copy()
        cum = np.asarray(frames.get("cum", np.linspace(0.0, 1.0, up.shape[0])), dtype=np.float64)
        prev_cum = np.asarray(self._last_frames.get("cum", np.linspace(0.0, 1.0, up.shape[0])), dtype=np.float64)
        prev_up_values = np.asarray(self._last_frames.get("up", []), dtype=np.float64)
        prev_side_values = np.asarray(self._last_frames.get("side", []), dtype=np.float64)
        n = min(up.shape[0], tangent.shape[0], cum.shape[0])
        if n <= 0 or prev_up_values.shape[0] == 0:
            return frames

        for i in range(n):
            material_u = float(cum[i])
            t = _unit_vector(tangent[i], (0.0, 1.0, 0.0))
            prev_up = self._sample_frame_vector(prev_cum, prev_up_values, material_u, up[i])
            prev_up = prev_up - t * float(np.dot(prev_up, t))
            if np.linalg.norm(prev_up) <= 1.0e-6:
                continue
            prev_up = _unit_vector(prev_up, tuple(up[i]))

            target_up = up[i] - t * float(np.dot(up[i], t))
            if np.linalg.norm(target_up) <= 1.0e-6:
                continue
            target_up = _unit_vector(target_up, tuple(prev_up))
            cos_angle = float(np.clip(np.dot(prev_up, target_up), -1.0, 1.0))
            signed_angle = float(np.arctan2(float(np.dot(np.cross(prev_up, target_up), t)), cos_angle))
            if abs(signed_angle) <= limit:
                continue

            if abs(signed_angle) <= 1.0e-6 and cos_angle < 0.0:
                prev_side = self._sample_frame_vector(prev_cum, prev_side_values, material_u, side[i])
                target_side = side[i] - t * float(np.dot(side[i], t))
                if np.linalg.norm(target_side) <= 1.0e-6:
                    target_side = prev_side - t * float(np.dot(prev_side, t))
                target_side = _unit_vector(target_side, tuple(side[i]))
                pos_up = self._rotate_about_axis(prev_up, t, limit)
                neg_up = self._rotate_about_axis(prev_up, t, -limit)
                pos_side = _unit_vector(np.cross(pos_up, t), tuple(side[i]))
                neg_side = _unit_vector(np.cross(neg_up, t), tuple(side[i]))
                signed_angle = limit if float(np.dot(pos_side, target_side)) >= float(np.dot(neg_side, target_side)) else -limit
            else:
                signed_angle = float(np.sign(signed_angle) * limit)

            up_i = _unit_vector(self._rotate_about_axis(prev_up, t, signed_angle), tuple(target_up))
            side_i = _unit_vector(np.cross(up_i, t), tuple(side[i]))
            up[i] = _unit_vector(np.cross(t, side_i), tuple(up_i))
            side[i] = side_i

        out = dict(frames)
        out["side"] = side
        out["up"] = up
        return out

    def material_frame_samples(
        self,
        *,
        count: int,
        start_u: float = 0.06,
        end_u: float = 0.96,
    ) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
        if self._last_points is None or self._last_frames is None:
            return []
        count = max(0, int(count))
        if count == 0:
            return []
        frames = self._last_frames
        points = self._last_points
        cum = frames["cum"]
        safe_len = np.maximum(cum[1:] - cum[:-1], 1.0e-8)
        samples = []
        for u in np.linspace(float(start_u), float(end_u), count):
            uu = float(np.clip(u, float(cum[0]), float(cum[-1])))
            idx = int(np.searchsorted(cum, uu, side="right") - 1)
            idx = int(np.clip(idx, 0, len(safe_len) - 1))
            alpha = float(np.clip((uu - float(cum[idx])) / float(safe_len[idx]), 0.0, 1.0))
            pos = (1.0 - alpha) * points[idx] + alpha * points[idx + 1]
            tangent = (1.0 - alpha) * frames["tangent"][idx] + alpha * frames["tangent"][idx + 1]
            tangent = _unit_vector(tangent, (0.0, 1.0, 0.0))
            side = (1.0 - alpha) * frames["side"][idx] + alpha * frames["side"][idx + 1]
            side = side - tangent * float(np.dot(side, tangent))
            side = _unit_vector(side, (1.0, 0.0, 0.0))
            up = (1.0 - alpha) * frames["up"][idx] + alpha * frames["up"][idx + 1]
            up = up - tangent * float(np.dot(up, tangent)) - side * float(np.dot(up, side))
            if np.linalg.norm(up) <= 1.0e-6:
                up = np.cross(tangent, side)
            up = _unit_vector(up, (0.0, 0.0, 1.0))
            samples.append((pos, tangent, side, up))
        return samples

    def set_path(self, points: np.ndarray, head_frame: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None) -> None:
        points = np.asarray(points, dtype=np.float64)
        if points.shape[0] < 2:
            return
        frames = path_frames(points)
        frames = roll_frames(frames, self.roll_radians)
        frames = stabilize_frame_signs(
            frames,
            previous_side=self._prev_side,
            previous_up=self._prev_up,
        )
        frames = smooth_frame_normals(
            frames,
            previous_up=self._prev_up,
            spatial_strength=self.frame_spatial_smoothing,
            temporal_strength=self.frame_temporal_smoothing,
            iterations=self.frame_smoothing_iterations,
        )
        frames = stabilize_frame_signs(
            frames,
            previous_side=self._prev_side,
            previous_up=self._prev_up,
        )
        head_pos = points[0]
        active_head_frame = head_frame if head_frame is not None else self.head_frame
        if active_head_frame is None:
            head_tangent = frames["tangent"][0]
            head_side = frames["side"][0]
            head_up = frames["up"][0]
        else:
            head_tangent, head_side, head_up = active_head_frame
        frames = self._apply_loop_ribbon_frame(frames, points)
        frames = self._apply_lock_tail_frame(frames, points, active_head_frame)
        if self.post_frame_smoothing_iterations > 0 and (self.post_frame_spatial_smoothing > 0.0 or self.post_frame_temporal_smoothing > 0.0):
            frames = smooth_frame_normals(
                frames,
                previous_up=self._prev_up,
                spatial_strength=self.post_frame_spatial_smoothing,
                temporal_strength=self.post_frame_temporal_smoothing,
                iterations=self.post_frame_smoothing_iterations,
            )
            frames = stabilize_frame_signs(frames, previous_side=self._prev_side, previous_up=self._prev_up)
        frames = self._apply_planar_ribbon_frame(frames)
        frames = self._limit_spatial_frame_rotation(frames)
        frames = self._limit_temporal_frame_rotation(frames)
        self._prev_side = frames["side"].copy()
        self._prev_up = frames["up"].copy()
        self._last_points = points.copy()
        self._last_frames = {name: np.asarray(values, dtype=np.float64).copy() for name, values in frames.items()}
        cum = frames["cum"]
        safe_len = np.maximum(cum[1:] - cum[:-1], 1.0e-8)

        for part in self.parts:
            verts = np.empty_like(part.rest, dtype=np.float64)
            if np.any(~part.is_head):
                u = part.strap_u[~part.is_head]
                idx = np.searchsorted(cum, u, side="right") - 1
                idx = np.clip(idx, 0, len(safe_len) - 1)
                alpha = ((u - cum[idx]) / safe_len[idx])[:, None]
                pos = (1.0 - alpha) * points[idx] + alpha * points[idx + 1]
                side = (1.0 - alpha) * frames["side"][idx] + alpha * frames["side"][idx + 1]
                side /= np.maximum(np.linalg.norm(side, axis=1, keepdims=True), 1.0e-8)
                up = (1.0 - alpha) * frames["up"][idx] + alpha * frames["up"][idx + 1]
                up -= side * np.sum(up * side, axis=1, keepdims=True)
                up /= np.maximum(np.linalg.norm(up, axis=1, keepdims=True), 1.0e-8)
                verts[~part.is_head] = pos + side * part.strap_lateral[~part.is_head, None] + up * part.strap_normal[~part.is_head, None]
            if np.any(part.is_head):
                verts[part.is_head] = (
                    head_pos
                    + head_tangent * part.head_longitudinal[part.is_head, None]
                    + head_side * part.head_lateral[part.is_head, None]
                    + head_up * part.head_normal[part.is_head, None]
                )
            part.obj.data.vertices.foreach_set("co", verts.astype(np.float32).reshape(-1))
            part.obj.data.update()


class ZipTieFrameMarkers:
    def __init__(self, config: dict):
        zcfg = config.get("zip_tie", {})
        self.enabled = bool(zcfg.get("asset_debug_frames_enabled", False))
        self.count = max(0, int(zcfg.get("asset_debug_frame_count", 15)))
        self.start_u = float(zcfg.get("asset_debug_frame_start_u", 0.06))
        self.end_u = float(zcfg.get("asset_debug_frame_end_u", 0.96))
        self.length = float(zcfg.get("asset_debug_frame_length", 0.018))
        self.radius = float(zcfg.get("asset_debug_frame_radius", 0.00045))
        self.objects: list[tuple[object, str]] = []
        if not self.enabled or self.count <= 0 or self.length <= 0.0:
            return

        mats = {
            "tangent": _mat("mat_zip_frame_tangent_green", (0.06, 0.95, 0.18), 0.36),
            "side": _mat("mat_zip_frame_side_red", (1.00, 0.10, 0.06), 0.36),
            "up": _mat("mat_zip_frame_up_blue", (0.10, 0.36, 1.00), 0.36),
        }
        for i in range(self.count):
            for axis_name in ("tangent", "side", "up"):
                obj = _curve(f"zip_frame_{i:02d}_{axis_name}", 2, self.radius, mats[axis_name])
                self.objects.append((obj, axis_name))

    def update(self, visual: ZipTieAssetVisual) -> None:
        if not self.enabled or not self.objects:
            return
        samples = visual.material_frame_samples(count=self.count, start_u=self.start_u, end_u=self.end_u)
        if len(samples) != self.count:
            return
        axes = {"tangent": 1, "side": 2, "up": 3}
        for sample_i, (pos, tangent, side, up) in enumerate(samples):
            frame = (pos, tangent, side, up)
            for axis_j, axis_name in enumerate(("tangent", "side", "up")):
                obj, _ = self.objects[sample_i * 3 + axis_j]
                direction = frame[axes[axis_name]]
                points = np.asarray([pos, pos + direction * self.length], dtype=np.float64)
                _update_curve(obj, points)


def _unit_vector(values, fallback: tuple[float, float, float]) -> np.ndarray:
    v = np.asarray(values if values is not None else fallback, dtype=np.float64)
    n = float(np.linalg.norm(v))
    if n <= 1.0e-8:
        v = np.asarray(fallback, dtype=np.float64)
        n = max(float(np.linalg.norm(v)), 1.0e-8)
    return v / n


def _configured_head_frame(zcfg: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    if "asset_head_tangent_world" not in zcfg:
        return None
    tangent = _unit_vector(zcfg.get("asset_head_tangent_world"), (0.0, 1.0, 0.0))
    side = _unit_vector(zcfg.get("asset_head_side_world"), (1.0, 0.0, 0.0))
    side = side - tangent * float(np.dot(side, tangent))
    if np.linalg.norm(side) <= 1.0e-6:
        up_hint = _unit_vector(zcfg.get("asset_head_normal_world"), (0.0, 0.0, 1.0))
        side = np.cross(up_hint, tangent)
    side = _unit_vector(side, (1.0, 0.0, 0.0))

    up = zcfg.get("asset_head_normal_world")
    if up is None:
        up_vec = np.cross(tangent, side)
    else:
        up_vec = _unit_vector(up, (0.0, 0.0, 1.0))
        up_vec = up_vec - tangent * float(np.dot(up_vec, tangent)) - side * float(np.dot(up_vec, side))
        if np.linalg.norm(up_vec) <= 1.0e-6:
            up_vec = np.cross(tangent, side)
    up_vec = _unit_vector(up_vec, (0.0, 0.0, 1.0))
    return tangent, side, up_vec


def _quat_xyzw_to_matrix(quat_xyzw: np.ndarray) -> np.ndarray:
    q = np.asarray(quat_xyzw, dtype=np.float64).reshape(4)
    n = float(np.linalg.norm(q))
    if n <= 1.0e-8:
        return np.eye(3, dtype=np.float64)
    x, y, z, w = q / n
    return np.asarray(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _head_frame_from_quat(zcfg: dict, quat_xyzw: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    base = _configured_head_frame(zcfg)
    if base is None:
        base = (
            np.asarray([0.0, 1.0, 0.0], dtype=np.float64),
            np.asarray([1.0, 0.0, 0.0], dtype=np.float64),
            np.asarray([0.0, 0.0, 1.0], dtype=np.float64),
        )
    rot = _quat_xyzw_to_matrix(quat_xyzw)
    tangent = _unit_vector(rot @ base[0], (0.0, 1.0, 0.0))
    side = rot @ base[1]
    side = side - tangent * float(np.dot(side, tangent))
    side = _unit_vector(side, tuple(base[1]))
    up = rot @ base[2]
    up = up - tangent * float(np.dot(up, tangent)) - side * float(np.dot(up, side))
    if np.linalg.norm(up) <= 1.0e-6:
        up = np.cross(tangent, side)
    up = _unit_vector(up, tuple(base[2]))
    return tangent, side, up


def _selected_meshes_after_import(before: set[str]) -> list:
    created = [obj for obj in bpy.context.scene.objects if obj.name not in before]
    return [obj for obj in created if getattr(obj, "type", None) == "MESH"]


def _set_principled_input(bsdf, names: tuple[str, ...], value: float) -> None:
    for name in names:
        if name in bsdf.inputs:
            bsdf.inputs[name].default_value = value


def _apply_zip_asset_materials(meshes: list, zcfg: dict) -> None:
    color_values = zcfg.get("material_base_color", zcfg.get("color", [0.96, 0.68, 0.035]))
    color = tuple(float(np.clip(v, 0.0, 1.0)) for v in color_values[:3]) + (float(zcfg.get("material_alpha", 1.0)),)
    roughness = float(zcfg.get("material_roughness", 0.64))
    specular = float(zcfg.get("material_specular_ior_level", 0.32))
    transmission = float(zcfg.get("material_transmission", 0.0))
    for obj in meshes:
        for mat in obj.data.materials:
            if mat is None:
                continue
            mat.diffuse_color = color
            mat.use_nodes = True
            bsdf = mat.node_tree.nodes.get("Principled BSDF") if mat.node_tree else None
            if bsdf is None:
                continue
            if "Base Color" in bsdf.inputs and not bsdf.inputs["Base Color"].links:
                bsdf.inputs["Base Color"].default_value = color
            _set_principled_input(bsdf, ("Roughness",), roughness)
            _set_principled_input(bsdf, ("Metallic",), 0.0)
            _set_principled_input(bsdf, ("Specular IOR Level", "Specular"), specular)
            _set_principled_input(bsdf, ("Transmission Weight", "Transmission"), transmission)
            _set_principled_input(bsdf, ("Alpha",), color[3])
            _set_principled_input(bsdf, ("Subsurface Weight", "Subsurface"), 0.0)
            _set_principled_input(bsdf, ("Coat Weight", "Clearcoat"), 0.0)


def _load_zip_tie_asset_visual(config: dict, project_root: Path):
    zcfg = config.get("zip_tie", {})
    asset_path = zcfg.get("asset_visual")
    if not asset_path:
        return None
    path = Path(asset_path)
    if not path.is_absolute():
        path = project_root / path
    if not path.exists():
        print(f"zip tie visual asset not found: {path}; falling back to curve")
        return None

    before = {obj.name for obj in bpy.context.scene.objects}
    bpy.ops.import_scene.gltf(filepath=str(path))
    meshes = _selected_meshes_after_import(before)
    if not meshes:
        print(f"zip tie visual asset imported no meshes: {path}; falling back to curve")
        return None

    for obj in meshes:
        bpy.ops.object.select_all(action="DESELECT")
        obj.select_set(True)
        bpy.context.view_layer.objects.active = obj
        bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
        obj.name = f"zip_tie_asset_{obj.name}"
        obj.matrix_world = Matrix.Identity(4)
    _apply_zip_asset_materials(meshes, zcfg)

    all_rest = []
    for obj in meshes:
        rest = np.empty((len(obj.data.vertices), 3), dtype=np.float64)
        obj.data.vertices.foreach_get("co", rest.reshape(-1))
        all_rest.append(rest)
    merged = np.concatenate(all_rest, axis=0)
    axis_map = {"x": 0, "y": 1, "z": 2}
    default_axis = "xyz"[int(np.argmax(np.ptp(merged, axis=0)))]
    axis_name = str(zcfg.get("asset_axis", default_axis)).lower()
    axis_idx = axis_map.get(axis_name, axis_map[default_axis])
    remaining = [i for i in range(3) if i != axis_idx]
    lateral_name = str(zcfg.get("asset_lateral_axis", "x" if axis_idx != 0 else "y")).lower()
    normal_name = str(zcfg.get("asset_normal_axis", "y" if axis_idx != 1 else "x")).lower()
    lateral_idx = axis_map.get(lateral_name, remaining[0])
    normal_idx = axis_map.get(normal_name, remaining[-1])
    if lateral_idx == axis_idx or normal_idx == axis_idx or lateral_idx == normal_idx:
        lateral_idx, normal_idx = remaining[0], remaining[1]

    axis_values = merged[:, axis_idx]
    axis_min = float(axis_values.min())
    axis_max = float(axis_values.max())
    lateral_center = 0.5 * float(merged[:, lateral_idx].min() + merged[:, lateral_idx].max())
    normal_center = 0.5 * float(merged[:, normal_idx].min() + merged[:, normal_idx].max())
    head_positive = bool(zcfg.get("asset_head_at_positive_axis", zcfg.get("asset_head_at_positive_y", True)))
    default_cut = axis_min + (0.80 if head_positive else 0.20) * (axis_max - axis_min)
    head_cut = float(zcfg.get("asset_head_cut", zcfg.get("asset_head_cut_y", default_cut)))

    if head_positive:
        head_mask_all = axis_values >= head_cut
    else:
        head_mask_all = axis_values <= head_cut
    if "asset_head_anchor_axis" in zcfg:
        head_anchor_axis = float(zcfg["asset_head_anchor_axis"])
    elif not np.any(head_mask_all):
        head_anchor_axis = axis_max if head_positive else axis_min
    else:
        head_anchor_axis = float(axis_values[head_mask_all].mean())
    strap_den = max(abs(head_cut - (axis_min if head_positive else axis_max)), 1.0e-8)

    head_longitudinal_flip = bool(zcfg.get("asset_head_longitudinal_flip", False))
    parts = []
    for obj, rest in zip(meshes, all_rest):
        coord = rest[:, axis_idx]
        is_head = coord >= head_cut if head_positive else coord <= head_cut
        if head_positive:
            strap_u = (head_cut - coord) / strap_den
            head_longitudinal = head_anchor_axis - coord
        else:
            strap_u = (coord - head_cut) / strap_den
            head_longitudinal = coord - head_anchor_axis
        if head_longitudinal_flip:
            head_longitudinal = -head_longitudinal
        parts.append(_ZipTieMeshPart(
            obj=obj,
            rest=rest,
            is_head=is_head,
            strap_u=np.clip(strap_u, 0.0, 1.0),
            strap_lateral=rest[:, lateral_idx] - lateral_center,
            strap_normal=rest[:, normal_idx] - normal_center,
            head_longitudinal=head_longitudinal,
            head_lateral=rest[:, lateral_idx] - lateral_center,
            head_normal=rest[:, normal_idx] - normal_center,
        ))
    head_count = int(sum(np.count_nonzero(p.is_head) for p in parts))
    print(
        f"loaded rigid-head/deforming-strap zip tie GLB: {path} "
        f"({sum(len(p.rest) for p in parts)} vertices, head_vertices={head_count}, "
        f"axis={axis_name}, head_cut={head_cut:.5f})"
    )
    roll_radians = np.deg2rad(float(zcfg.get("asset_roll_degrees", 0.0)))
    return ZipTieAssetVisual(
        parts,
        roll_radians=roll_radians,
        head_frame=_configured_head_frame(zcfg),
        frame_spatial_smoothing=float(zcfg.get("asset_frame_spatial_smoothing", 0.25)),
        frame_temporal_smoothing=float(zcfg.get("asset_frame_temporal_smoothing", 0.50)),
        frame_temporal_twist_limit_degrees=float(zcfg.get("asset_frame_temporal_twist_limit_degrees", 10.0)),
        frame_smoothing_iterations=int(zcfg.get("asset_frame_smoothing_iterations", 3)),
        post_frame_spatial_smoothing=float(zcfg.get("asset_post_frame_spatial_smoothing", 0.0)),
        post_frame_temporal_smoothing=float(zcfg.get("asset_post_frame_temporal_smoothing", 0.0)),
        post_frame_smoothing_iterations=int(zcfg.get("asset_post_frame_smoothing_iterations", 0)),
        frame_spatial_twist_limit_degrees=float(zcfg.get("asset_frame_spatial_twist_limit_degrees", 14.0)),
        lock_tail_frame_strength=float(zcfg.get("asset_lock_tail_frame_strength", 0.0)),
        lock_tail_frame_points=int(zcfg.get("asset_lock_tail_frame_points", zcfg.get("lock_tail_points", 0))),
        lock_tail_frame_transition_points=int(zcfg.get("asset_lock_tail_frame_transition_points", 8)),
        lock_tail_frame_engage_distance=float(zcfg.get("asset_lock_tail_frame_engage_distance", zcfg.get("lock_thread_engage_distance", 0.014))),
        lock_tail_frame_full_distance=float(zcfg.get(
            "asset_lock_tail_frame_full_distance",
            float(zcfg.get("lock_thread_engage_distance", 0.014)) + float(zcfg.get("lock_thread_blend_distance", 0.045)),
        )),
        lock_tail_frame_target_up_world=np.asarray(zcfg["asset_lock_tail_frame_target_up_world"], dtype=np.float64) if "asset_lock_tail_frame_target_up_world" in zcfg else None,
        lock_throat_offset=np.asarray(zcfg.get("lock_throat_offset", [0.0, 0.0, 0.0]), dtype=np.float64),
        lock_pull_offset=np.asarray(zcfg.get("pull_out_offset", [0.0, -0.088, 0.006]), dtype=np.float64),
        loop_ribbon_frame_strength=float(zcfg.get("asset_loop_ribbon_frame_strength", 0.0)),
        loop_ribbon_frame_min_z_span=float(zcfg.get("asset_loop_ribbon_frame_min_z_span", 0.010)),
        loop_ribbon_frame_min_x_span=float(zcfg.get("asset_loop_ribbon_frame_min_x_span", 0.012)),
        loop_ribbon_frame_span_blend=float(zcfg.get("asset_loop_ribbon_frame_span_blend", 0.020)),
        loop_ribbon_frame_transition=float(zcfg.get("asset_loop_ribbon_frame_transition", 0.18)),
        loop_ribbon_frame_start_u=float(zcfg.get("asset_loop_ribbon_frame_start_u", 0.0)),
        loop_ribbon_frame_end_u=float(zcfg.get("asset_loop_ribbon_frame_end_u", 1.0)),
        planar_ribbon_frame_strength=float(zcfg.get("asset_planar_ribbon_frame_strength", 0.0)),
        planar_ribbon_side_world=np.asarray(zcfg.get("asset_planar_ribbon_side_world", [-1.0, 0.0, 0.0]), dtype=np.float64),
        planar_ribbon_min_side_projection=float(zcfg.get("asset_planar_ribbon_min_side_projection", 0.0)),
    )


def _panda_material_factory(prefix: str, accent: tuple[float, float, float]):
    mats = {
        "white": _mat(f"{prefix}_panda_white", (0.58, 0.61, 0.62), 0.72),
        "gray": _mat(f"{prefix}_panda_gray", (0.34, 0.37, 0.39), 0.76),
        "dark": _mat(f"{prefix}_panda_dark", (0.07, 0.08, 0.09), 0.78),
        "hand": _mat(f"{prefix}_panda_hand", tuple(0.46 * a + 0.15 for a in accent), 0.72),
        "finger": _mat(f"{prefix}_panda_finger", accent, 0.68),
    }

    def material_for_link(link_name: str):
        if "finger" in link_name:
            return mats["finger"]
        if "hand" in link_name:
            return mats["hand"]
        if link_name in {"panda_link0", "panda_link7", "panda_link8"}:
            return mats["dark"]
        if link_name in {"panda_link4", "panda_link6"}:
            return mats["gray"]
        return mats["white"]

    return material_for_link


def _load_panda_arms(cache, meta: dict, project_root: Path):
    robots = meta.get("robots", []) or []
    if not robots:
        return []
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    from demos.industrial.rod_zip_tie.tools.blender_panda_urdf import PandaArmVisual, PandaURDF

    out = []
    accents = {
        "arm_a": (0.08, 0.27, 0.90),
        "arm_b": (0.82, 0.10, 0.08),
    }
    for spec in robots:
        q_key = spec.get("q_key")
        if not q_key or q_key not in cache.files:
            continue
        urdf_path = Path(spec.get("urdf", "data/runtime/robots/franka_panda/panda.urdf"))
        if not urdf_path.is_absolute():
            urdf_path = project_root / urdf_path
        base_transform = np.asarray(spec["base_transform"], dtype=np.float64)
        name = str(spec.get("id", q_key.removeprefix("robot_q__")))
        urdf = PandaURDF(urdf_path)
        arm = PandaArmVisual(name, urdf, base_transform, _panda_material_factory(name, accents.get(name, (0.60, 0.60, 0.68))))
        finger_key = spec.get("finger_key", f"robot_finger_q__{name}")
        q_arr = np.asarray(cache[q_key], dtype=np.float32)
        finger_arr = np.asarray(cache[finger_key], dtype=np.float32) if finger_key in cache.files else np.full(q_arr.shape[0], 0.018, dtype=np.float32)
        out.append((arm, q_arr, finger_arr))
    return out


def _render_frame_sequence(scene, frames_dir: Path, frame_count: int, update_fn) -> None:
    frames_dir.mkdir(parents=True, exist_ok=True)
    scene.render.image_settings.file_format = "PNG"
    for idx in range(frame_count):
        update_fn(idx)
        scene.frame_set(idx + 1)
        scene.render.filepath = str(frames_dir / f"frame_{idx:04d}.png")
        bpy.ops.render.render(write_still=True)


def _encode_mp4(frames_dir: Path, out_path: Path, fps: float) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        print(f"ffmpeg not found; frames left at {frames_dir}")
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg,
        "-y",
        "-framerate",
        str(float(fps)),
        "-i",
        str(frames_dir / "frame_%04d.png"),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "18",
        str(out_path),
    ]
    subprocess.run(cmd, check=True)


def main() -> None:
    args = _parse_args()
    cache = np.load(args.cache, allow_pickle=False)
    meta = json.loads(str(cache["meta"]))
    config = meta["config"]
    fps = float(meta.get("fps", config.get("render", {}).get("fps", 60)))
    times = cache["times"]
    rods = cache["rods"]
    zip_points = cache["zip_points"]
    rigid_pos = cache["rigid_pos"]
    rigid_quat = cache["rigid_quat"]
    if meta.get("quaternion_order", "wxyz") == "wxyz":
        rigid_quat = rigid_quat[..., [1, 2, 3, 0]]
    rigid_names = list(meta["rigid_names"])
    rigid_specs = meta["rigid_specs"]

    project_root = args.project_root.resolve()

    _clear_scene()
    _setup_render(config, fps, args.engine)
    _add_lights(config)

    mat_table = _mat("mat_dark_table", (0.055, 0.060, 0.066), 0.86)
    mat_zip = _mat("mat_zip_tie_curve_fallback", tuple(config["zip_tie"].get("material_base_color", config["zip_tie"].get("color", [0.96, 0.68, 0.035]))), float(config["zip_tie"].get("material_roughness", 0.64)))
    mat_rods = [_mat(f"mat_rod_{i:02d}", tuple(c), 0.84) for i, c in enumerate(meta["rod_colors"])]
    rigid_mats = {name: _mat(f"mat_{name}", tuple(spec["color"]), 0.74) for name, spec in rigid_specs.items()}
    _add_table(mat_table)

    rod_objs = [
        _curve(f"rod_{i:02d}", rods.shape[2], float(config["rods"].get("radius", 0.006)), mat_rods[i % len(mat_rods)])
        for i in range(rods.shape[1])
    ]
    zip_asset = _load_zip_tie_asset_visual(config, project_root)
    zip_frame_markers = ZipTieFrameMarkers(config) if zip_asset is not None else None
    zip_head_index = rigid_names.index("zip_head") if "zip_head" in rigid_names else None
    zip_head_follow_pose = bool(config.get("zip_tie", {}).get("asset_head_follow_rigid_pose", True))
    zip_obj = None if zip_asset is not None else _curve("zip_tie_curve", zip_points.shape[1], float(config["zip_tie"].get("radius", 0.0028)), mat_zip)
    panda_arms = _load_panda_arms(cache, meta, project_root)
    arm_cfg = config.get("arms", {})
    grasp_tether_objs = {}
    if panda_arms and bool(arm_cfg.get("render_grasp_tethers", True)):
        tether_radius = float(arm_cfg.get("grasp_tether_radius", 0.0022))
        tether_mats = {
            "arm_a": _mat("mat_arm_a_grasp_tether", (0.08, 0.27, 0.90), 0.62),
            "arm_b": _mat("mat_arm_b_grasp_tether", (0.82, 0.10, 0.08), 0.62),
        }
        for arm, _q_arr, _finger_arr in panda_arms:
            grasp_tether_objs[arm.name] = _curve(
                f"{arm.name}_grasp_tether",
                2,
                tether_radius,
                tether_mats.get(arm.name, _mat(f"mat_{arm.name}_grasp_tether", (0.45, 0.45, 0.50), 0.62)),
            )
    skip_rigids = set()
    if zip_asset is not None:
        skip_rigids.add("zip_head")
    if panda_arms:
        skip_rigids.update({"a_palm", "a_finger_left", "a_finger_right", "b_palm", "b_finger_left", "b_finger_right"})
    rigid_objs = {
        name: _cube(name, rigid_specs[name]["half_extents"], rigid_mats[name])
        for name in rigid_names
        if name not in skip_rigids
    }

    def update_scene(idx: int) -> None:
        for i, obj in enumerate(rod_objs):
            _update_curve(obj, rods[idx, i])
        if zip_asset is not None:
            head_frame = None
            if zip_head_follow_pose and zip_head_index is not None:
                head_frame = _head_frame_from_quat(config.get("zip_tie", {}), rigid_quat[idx, zip_head_index])
            zip_asset.set_path(zip_points[idx], head_frame=head_frame)
            if zip_frame_markers is not None:
                zip_frame_markers.update(zip_asset)
        elif zip_obj is not None:
            _update_curve(zip_obj, zip_points[idx])
        for j, name in enumerate(rigid_names):
            obj = rigid_objs.get(name)
            if obj is not None:
                _set_pose(obj, rigid_pos[idx, j], rigid_quat[idx, j])
        for arm, q_arr, finger_arr in panda_arms:
            q = q_arr[idx]
            fq = float(finger_arr[idx])
            arm.set_pose(q, fq)
            tether = grasp_tether_objs.get(arm.name)
            if tether is not None:
                endpoint_idx = 0 if arm.name == "arm_a" else -1
                ee = arm.urdf.ee_pos(q, fq, arm.base_transform)
                endpoint = np.asarray(zip_points[idx, endpoint_idx], dtype=np.float64)
                _update_curve(tether, np.vstack([ee, endpoint]).astype(np.float32))

    camera_data = meta.get("cameras", {})
    views = [v.strip() for v in args.views.split(",") if v.strip()]
    output_root = args.output_root.resolve()
    scene = bpy.context.scene
    for view in views:
        if view not in camera_data:
            print(f"Skipping unknown view {view!r}")
            continue
        if zip_asset is not None:
            zip_asset.reset_temporal_frame()
        cam_cfg = camera_data[view]
        bpy.ops.object.camera_add()
        cam = bpy.context.object
        cam.name = f"camera_{view}"
        _look_at(cam, cam_cfg["eye"], cam_cfg["target"])
        cam.data.lens = float(cam_cfg.get("focal_length", 58))
        scene.camera = cam
        frames_dir = output_root / "frames" / view
        if not args.skip_frames:
            _render_frame_sequence(scene, frames_dir, len(times), update_scene)
        if not args.skip_mp4:
            _encode_mp4(frames_dir, output_root / f"{view}.mp4", fps)
        print(f"rendered {view}: frames={frames_dir} mp4={output_root / (view + '.mp4')}")


if __name__ == "__main__":
    main()
