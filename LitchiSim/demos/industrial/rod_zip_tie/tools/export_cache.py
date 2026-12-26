from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[4]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import yaml

from demos.industrial.rod_zip_tie.geometry import ROD_COLORS
from demos.industrial.rod_zip_tie.physics import RodZipTiePhysics, diagnostics_to_json_array
from demos.industrial.rod_zip_tie.storyboard import RodZipTieStoryboard
from demos.industrial.rod_zip_tie.zip_threading import (
    lock_tail_controls as build_lock_tail_controls,
    lock_tail_points as build_lock_tail_points,
)


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Export rod_zip_tie storyboard/physics cache.")
    p.add_argument("--config", type=Path, default=Path("configs/rod_zip_tie.yaml"))
    p.add_argument("--out", type=Path, default=Path("outputs/rod_zip_tie/storyboard/cache.npz"))
    p.add_argument("--duration", type=float, default=None)
    p.add_argument("--fps", type=float, default=None)
    p.add_argument("--set", dest="overrides", action="append", default=[], help="override YAML value, e.g. --set mode=physics")
    return p.parse_args()


def _json_default(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(type(obj).__name__)


def _parse_scalar(value: str) -> Any:
    try:
        return yaml.safe_load(value)
    except yaml.YAMLError:
        return value


def _set_nested(cfg: dict, key: str, value: Any) -> None:
    parts = [p for p in key.split(".") if p]
    if not parts:
        raise ValueError("--set requires a non-empty key")
    cur = cfg
    for part in parts[:-1]:
        nxt = cur.get(part)
        if nxt is None:
            nxt = {}
            cur[part] = nxt
        if not isinstance(nxt, dict):
            raise ValueError(f"--set {key}: {part!r} is not a mapping")
        cur = nxt
    cur[parts[-1]] = value


def _apply_overrides(cfg: dict, overrides: list[str]) -> None:
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"--set expects key=value, got {item!r}")
        key, value = item.split("=", 1)
        _set_nested(cfg, key.strip(), _parse_scalar(value.strip()))


def _times(cfg: dict, duration_arg: float | None, fps_arg: float | None) -> tuple[np.ndarray, float, float]:
    fps = float(fps_arg or cfg.get("render", {}).get("fps", 60))
    duration = float(duration_arg if duration_arg is not None else cfg["sim"]["duration"])
    times = np.arange(0.0, duration + 0.5 / fps, 1.0 / fps, dtype=np.float32)
    return times, fps, duration


def _rigid_specs(source) -> dict:
    return {spec.name: {"half_extents": spec.half_extents, "color": spec.color} for spec in source.rigid_specs}


def _common_meta(cfg: dict, mode: str, fps: float, source) -> dict:
    return {
        "demo": "rod_zip_tie",
        "mode": mode,
        "fps": fps,
        "dt": float(1.0 / fps),
        "quaternion_order": "xyzw",
        "config": cfg,
        "rigid_names": source.rigid_names,
        "rigid_specs": _rigid_specs(source),
        "rod_colors": ROD_COLORS[: int(cfg["rods"].get("count", 5))].tolist(),
        "cameras": cfg.get("cameras", {}),
    }


def _clamp_zip_frame_motion(zip_points: np.ndarray, max_step: float, passes: int) -> np.ndarray:
    max_step = max(0.0, float(max_step))
    passes = max(1, int(passes))
    if max_step <= 0.0 or zip_points.shape[0] < 2:
        return np.asarray(zip_points, dtype=np.float32)
    out = np.asarray(zip_points, dtype=np.float64).copy()
    for _ in range(passes):
        for i in range(1, out.shape[0]):
            delta = out[i] - out[i - 1]
            dist = np.linalg.norm(delta, axis=1)
            moving = dist > max_step
            if bool(np.any(moving)):
                delta[moving] *= (max_step / np.maximum(dist[moving], 1.0e-12))[:, None]
                out[i] = out[i - 1] + delta
        for i in range(out.shape[0] - 2, -1, -1):
            delta = out[i] - out[i + 1]
            dist = np.linalg.norm(delta, axis=1)
            moving = dist > max_step
            if bool(np.any(moving)):
                delta[moving] *= (max_step / np.maximum(dist[moving], 1.0e-12))[:, None]
                out[i] = out[i + 1] + delta
    return out.astype(np.float32)


def _presentation_rod_clearance(cfg: dict) -> float:
    pcfg = cfg.get("physics", {})
    if "zip_presentation_rod_clearance" in pcfg:
        return float(pcfg["zip_presentation_rod_clearance"])
    return (
        float(cfg.get("rods", {}).get("radius", 0.006))
        + float(cfg.get("zip_tie", {}).get("rod_collision_radius", 0.0030))
    )


def _project_zip_rod_clearance(zip_points: np.ndarray, rods: np.ndarray, cfg: dict) -> np.ndarray:
    if zip_points.size == 0 or rods.size == 0:
        return np.asarray(zip_points, dtype=np.float32)

    clearance = max(0.0, _presentation_rod_clearance(cfg))
    if clearance <= 0.0:
        return np.asarray(zip_points, dtype=np.float32)

    out = np.asarray(zip_points, dtype=np.float64).copy()
    rods64 = np.asarray(rods, dtype=np.float64)
    frame_count = min(out.shape[0], rods64.shape[0])

    for frame_idx in range(frame_count):
        frame_rods = rods64[frame_idx]
        if frame_rods.shape[1] < 2:
            continue
        seg_a = frame_rods[:, :-1, :].reshape(-1, 3)
        seg_b = frame_rods[:, 1:, :].reshape(-1, 3)
        ab = seg_b - seg_a
        ab_len2 = np.maximum(np.sum(ab * ab, axis=1), 1.0e-12)
        bundle_center = frame_rods.reshape(-1, 3).mean(axis=0)

        points = out[frame_idx]
        ap = points[:, None, :] - seg_a[None, :, :]
        h = np.clip(np.sum(ap * ab[None, :, :], axis=2) / ab_len2[None, :], 0.0, 1.0)
        closest = seg_a[None, :, :] + h[:, :, None] * ab[None, :, :]
        delta = points[:, None, :] - closest
        d2 = np.sum(delta * delta, axis=2)
        best = np.argmin(d2, axis=1)
        dist = np.sqrt(np.maximum(d2[np.arange(points.shape[0]), best], 0.0))

        for point_idx in np.flatnonzero(dist < clearance):
            point = points[point_idx]
            point_dist = float(dist[point_idx])
            normal = delta[point_idx, best[point_idx]]
            if point_dist > 1.0e-10:
                normal = normal / point_dist
            else:
                normal = point - bundle_center
                normal[0] = 0.0
                normal_len = float(np.linalg.norm(normal))
                if normal_len <= 1.0e-10:
                    normal = np.asarray([0.0, 0.0, 1.0], dtype=np.float64)
                else:
                    normal = normal / normal_len
            points[point_idx] = point + normal * (clearance - point_dist + 1.0e-5)

    return out.astype(np.float32)


def _project_zip_rod_segment_barrier(zip_points: np.ndarray, rods: np.ndarray, cfg: dict) -> np.ndarray:
    pcfg = cfg.get("physics", {})
    if not bool(pcfg.get("zip_presentation_rod_segment_barrier_enabled", False)):
        return np.asarray(zip_points, dtype=np.float32)
    if zip_points.shape[1] < 2 or rods.size == 0:
        return np.asarray(zip_points, dtype=np.float32)

    clearance = max(
        _presentation_rod_clearance(cfg),
        float(pcfg.get("zip_presentation_rod_segment_barrier_clearance", _presentation_rod_clearance(cfg))),
    )
    extra = max(0.0, float(pcfg.get("zip_presentation_rod_segment_barrier_extra", 0.0)))
    sample_count = max(1, int(pcfg.get("zip_presentation_rod_segment_barrier_samples", 4)))
    out = np.asarray(zip_points, dtype=np.float64).copy()
    rods64 = np.asarray(rods, dtype=np.float64)
    fractions = np.linspace(0.0, 1.0, sample_count + 2, dtype=np.float64)[1:-1]
    frame_count = min(out.shape[0], rods64.shape[0])

    for frame_idx in range(frame_count):
        points = out[frame_idx]
        frame_rods = rods64[frame_idx]
        if points.shape[0] < 2 or frame_rods.shape[1] < 2:
            continue
        seg_a = frame_rods[:, :-1, :].reshape(-1, 3)
        seg_b = frame_rods[:, 1:, :].reshape(-1, 3)
        rod_seg_count = max(1, frame_rods.shape[1] - 1)
        bundle_center = frame_rods.reshape(-1, 3).mean(axis=0)
        ab = seg_b - seg_a
        ab_len2 = np.maximum(np.sum(ab * ab, axis=1), 1.0e-12)

        zip_seg_a = points[:-1]
        zip_seg_b = points[1:]
        samples = ((1.0 - fractions[None, :, None]) * zip_seg_a[:, None, :] + fractions[None, :, None] * zip_seg_b[:, None, :])
        flat_samples = samples.reshape(-1, 3)
        owner_seg = np.repeat(np.arange(points.shape[0] - 1, dtype=np.int32), sample_count)
        ap = flat_samples[:, None, :] - seg_a[None, :, :]
        h = np.clip(np.sum(ap * ab[None, :, :], axis=2) / ab_len2[None, :], 0.0, 1.0)
        closest = seg_a[None, :, :] + h[:, :, None] * ab[None, :, :]
        d2 = np.sum((flat_samples[:, None, :] - closest) ** 2, axis=2)
        best = np.argmin(d2, axis=1)
        dist = np.sqrt(np.maximum(d2[np.arange(flat_samples.shape[0]), best], 0.0))
        hit_idxs = np.flatnonzero(dist < clearance)
        if hit_idxs.size == 0:
            continue

        plus_idx: list[int] = []
        plus_target: list[float] = []
        minus_idx: list[int] = []
        minus_target: list[float] = []
        for sample_idx in hit_idxs:
            seg_idx = int(owner_seg[sample_idx])
            best_idx = int(best[sample_idx])
            rod_center = 0.5 * (seg_a[best_idx] + seg_b[best_idx])
            side = float(np.sign(rod_center[1] - bundle_center[1]))
            if abs(float(rod_center[1] - bundle_center[1])) < 0.010:
                side = float(np.sign(flat_samples[sample_idx, 1] - bundle_center[1])) or 1.0
            target_y = float(rod_center[1] + side * (clearance + extra))
            for idx in (seg_idx - 1, seg_idx, seg_idx + 1, seg_idx + 2):
                if idx < 0 or idx >= points.shape[0]:
                    continue
                if side > 0.0:
                    plus_idx.append(idx)
                    plus_target.append(target_y)
                else:
                    minus_idx.append(idx)
                    minus_target.append(target_y)

        if plus_idx:
            targets = np.full(points.shape[0], -np.inf, dtype=np.float64)
            np.maximum.at(targets, np.asarray(plus_idx, dtype=np.int64), np.asarray(plus_target, dtype=np.float64))
            mask = targets > -np.inf
            points[mask, 1] = np.maximum(points[mask, 1], targets[mask])
        if minus_idx:
            targets = np.full(points.shape[0], np.inf, dtype=np.float64)
            np.minimum.at(targets, np.asarray(minus_idx, dtype=np.int64), np.asarray(minus_target, dtype=np.float64))
            mask = targets < np.inf
            points[mask, 1] = np.minimum(points[mask, 1], targets[mask])

    return out.astype(np.float32)


def _project_zip_rod_overpass_clearance(
    zip_points: np.ndarray, rods: np.ndarray, cfg: dict, times: np.ndarray | None
) -> np.ndarray:
    if zip_points.shape[1] < 2 or rods.size == 0:
        return np.asarray(zip_points, dtype=np.float32)

    pcfg = cfg.get("physics", {})
    clearance = max(0.0, _presentation_rod_clearance(cfg))
    if clearance <= 0.0:
        return np.asarray(zip_points, dtype=np.float32)

    out = np.asarray(zip_points, dtype=np.float64).copy()
    rods64 = np.asarray(rods, dtype=np.float64)
    time_values = np.asarray(times, dtype=np.float64)[: out.shape[0]] if times is not None else np.zeros(out.shape[0], dtype=np.float64)
    start_time = float(pcfg.get("zip_presentation_rod_overpass_start", cfg.get("timeline", {}).get("wrap_top_end", 0.0)))
    full_time = float(pcfg.get("zip_presentation_rod_overpass_full", start_time))
    extra = max(0.0, float(pcfg.get("zip_presentation_rod_overpass_extra", 0.002)))
    x_margin = max(0.0, float(pcfg.get("zip_presentation_rod_overpass_x_margin", 0.030)))
    y_margin = max(0.0, float(pcfg.get("zip_presentation_rod_overpass_y_margin", 0.045)))
    frame_count = min(out.shape[0], rods64.shape[0])

    for frame_idx in range(frame_count):
        t = float(time_values[frame_idx])
        if t < start_time:
            continue
        points = out[frame_idx]
        frame_rods = rods64[frame_idx]
        if points.shape[0] < 2 or frame_rods.shape[1] < 2:
            continue

        x_min = float(frame_rods[:, :, 0].min()) - x_margin
        x_max = float(frame_rods[:, :, 0].max()) + x_margin
        y_min = float(frame_rods[:, :, 1].min()) - clearance - y_margin
        y_max = float(frame_rods[:, :, 1].max()) + clearance + y_margin
        mask = (
            (points[:, 0] >= x_min)
            & (points[:, 0] <= x_max)
            & (points[:, 1] >= y_min)
            & (points[:, 1] <= y_max)
        )
        if not bool(np.any(mask)):
            continue

        # Rods share the same x/z sag profile; use the first rod to get the
        # visual membrane height at each zip sample's x coordinate.
        rod = frame_rods[0]
        base = np.searchsorted(rod[:, 0], points[mask, 0], side="right") - 1
        base = np.clip(base, 0, rod.shape[0] - 2)
        a = rod[base]
        b = rod[base + 1]
        ab = b - a
        h = np.clip(np.sum((points[mask] - a) * ab, axis=1) / np.maximum(np.sum(ab * ab, axis=1), 1.0e-12), 0.0, 1.0)
        closest = a + h[:, None] * ab
        rod_z = closest[:, 2]
        values = points[mask, 2].copy()
        below = values < rod_z
        values[below] = np.minimum(values[below], rod_z[below] - clearance - extra)
        values[~below] = np.maximum(values[~below], rod_z[~below] + clearance + extra)
        points[mask, 2] = values

    return out.astype(np.float32)


def _project_zip_rod_segment_clearance(zip_points: np.ndarray, rods: np.ndarray, cfg: dict) -> np.ndarray:
    if zip_points.shape[1] < 2 or rods.size == 0:
        return np.asarray(zip_points, dtype=np.float32)

    pcfg = cfg.get("physics", {})
    clearance = max(0.0, _presentation_rod_clearance(cfg))
    if clearance <= 0.0:
        return np.asarray(zip_points, dtype=np.float32)

    sample_count = max(1, int(pcfg.get("zip_presentation_rod_segment_clearance_samples", 5)))
    strength = float(np.clip(pcfg.get("zip_presentation_rod_segment_clearance_strength", 1.0), 0.0, 1.0))
    if strength <= 0.0:
        return np.asarray(zip_points, dtype=np.float32)

    out = np.asarray(zip_points, dtype=np.float64).copy()
    rods64 = np.asarray(rods, dtype=np.float64)
    fractions = np.linspace(0.0, 1.0, sample_count + 2, dtype=np.float64)[1:-1]
    frame_count = min(out.shape[0], rods64.shape[0])

    for frame_idx in range(frame_count):
        points = out[frame_idx]
        frame_rods = rods64[frame_idx]
        if points.shape[0] < 2 or frame_rods.shape[1] < 2:
            continue

        zip_seg_a = points[:-1]
        zip_seg_b = points[1:]
        samples = ((1.0 - fractions[None, :, None]) * zip_seg_a[:, None, :] + fractions[None, :, None] * zip_seg_b[:, None, :])
        flat_samples = samples.reshape(-1, 3)
        owner_seg = np.repeat(np.arange(points.shape[0] - 1, dtype=np.int32), sample_count)
        owner_frac = np.tile(fractions, points.shape[0] - 1)
        best_dist = np.full(flat_samples.shape[0], np.inf, dtype=np.float64)
        best_delta = np.zeros_like(flat_samples)
        bundle_center = frame_rods.reshape(-1, 3).mean(axis=0)

        for rod in frame_rods:
            xs = rod[:, 0]
            base = np.searchsorted(xs, flat_samples[:, 0], side="right") - 1
            base = np.clip(base, 0, rod.shape[0] - 2)
            candidates = np.stack(
                [
                    np.clip(base - 1, 0, rod.shape[0] - 2),
                    base,
                    np.clip(base + 1, 0, rod.shape[0] - 2),
                ],
                axis=1,
            )
            a = rod[candidates]
            b = rod[candidates + 1]
            ab = b - a
            ab_len2 = np.maximum(np.sum(ab * ab, axis=2), 1.0e-12)
            ap = flat_samples[:, None, :] - a
            h = np.clip(np.sum(ap * ab, axis=2) / ab_len2, 0.0, 1.0)
            closest = a + h[:, :, None] * ab
            delta = flat_samples[:, None, :] - closest
            d2 = np.sum(delta * delta, axis=2)
            local_best = np.argmin(d2, axis=1)
            row = np.arange(flat_samples.shape[0])
            local_dist = np.sqrt(np.maximum(d2[row, local_best], 0.0))
            improve = local_dist < best_dist
            if bool(np.any(improve)):
                best_dist[improve] = local_dist[improve]
                best_delta[improve] = delta[row[improve], local_best[improve]]

        for sample_idx in np.flatnonzero(best_dist < clearance):
            seg_idx = int(owner_seg[sample_idx])
            frac = float(owner_frac[sample_idx])
            sample_dist = float(best_dist[sample_idx])
            normal = best_delta[sample_idx]
            if sample_dist > 1.0e-10:
                normal = normal / sample_dist
            else:
                normal = flat_samples[sample_idx] - bundle_center
                normal[0] = 0.0
                normal_len = float(np.linalg.norm(normal))
                normal = normal / normal_len if normal_len > 1.0e-10 else np.asarray([0.0, 0.0, 1.0], dtype=np.float64)

            correction = normal * (clearance - sample_dist + 1.0e-5) * strength
            points[seg_idx] += correction * (1.0 - frac)
            points[seg_idx + 1] += correction * frac

    return out.astype(np.float32)


def _smoothstep(edge0: float, edge1: float, values: np.ndarray) -> np.ndarray:
    if edge1 <= edge0:
        return (values >= edge1).astype(np.float64)
    u = np.clip((values - edge0) / (edge1 - edge0), 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def _restore_presentation_pins(
    out: np.ndarray, source: np.ndarray, cfg: dict, times: np.ndarray | None = None
) -> np.ndarray:
    pcfg = cfg.get("physics", {})
    if out.shape[1] <= 0:
        return out

    source_arr = np.asarray(source, dtype=np.float32)
    if bool(pcfg.get("zip_presentation_preserve_tail", False)) and out.shape[1] > 1 and source_arr.shape[:2] == out.shape[:2]:
        tail_mask = np.ones(out.shape[0], dtype=bool)
        if times is not None:
            time_values = np.asarray(times, dtype=np.float64)[: out.shape[0]]
            default_start = cfg.get("timeline", {}).get("tail_under_end", 0.0)
            start = float(pcfg.get("zip_presentation_preserve_tail_start", default_start))
            tail_mask = time_values >= start
        out[tail_mask, -1, :] = source_arr[tail_mask, -1, :]

    if not bool(pcfg.get("zip_presentation_preserve_head", True)):
        return out

    zcfg = cfg.get("zip_tie", {})
    out[:, 0, :] = source_arr[:, 0, :]
    if "head_near" not in zcfg:
        return out
    fixed_head = np.asarray(zcfg["head_near"], dtype=np.float32)
    capture = max(0.0, float(pcfg.get("zip_presentation_preserve_head_capture_radius", 0.004)))
    dist = np.linalg.norm(source_arr[:, 0, :] - fixed_head[None, :], axis=1)
    fixed = dist <= capture
    out[fixed, 0, :] = fixed_head[None, :]
    return out


def _smooth_presentation_zip_spatial(
    zip_points: np.ndarray, source: np.ndarray, cfg: dict, times: np.ndarray | None = None
) -> np.ndarray:
    pcfg = cfg.get("physics", {})
    if not bool(pcfg.get("zip_presentation_spatial_smoothing_enabled", False)):
        return np.asarray(zip_points, dtype=np.float32)

    strength = float(pcfg.get("zip_presentation_spatial_smoothing_strength", 0.0))
    iterations = int(pcfg.get("zip_presentation_spatial_smoothing_iterations", 0))
    if strength <= 0.0 or iterations <= 0 or zip_points.shape[1] < 3:
        return np.asarray(zip_points, dtype=np.float32)

    out = np.asarray(zip_points, dtype=np.float64).copy()
    pins = out.copy()
    frame_count = out.shape[0]
    if times is None:
        weights = np.ones(frame_count, dtype=np.float64)
    else:
        time_values = np.asarray(times, dtype=np.float64)[:frame_count]
        start = float(pcfg.get("zip_presentation_spatial_smoothing_start", 0.0))
        full = float(pcfg.get("zip_presentation_spatial_smoothing_full", start))
        weights = _smoothstep(start, full, time_values)

    preserve_head = bool(pcfg.get("zip_presentation_spatial_smoothing_preserve_head", True))
    preserve_tail = bool(pcfg.get("zip_presentation_spatial_smoothing_preserve_tail", True))
    for frame_idx, weight in enumerate(weights):
        alpha = float(np.clip(strength * weight, 0.0, 1.0))
        if alpha <= 0.0:
            continue
        frame = out[frame_idx].copy()
        pin_frame = pins[frame_idx]
        for _ in range(iterations):
            frame[1:-1] = (1.0 - alpha) * frame[1:-1] + alpha * 0.5 * (frame[:-2] + frame[2:])
            if preserve_head:
                frame[0] = pin_frame[0]
            if preserve_tail:
                frame[-1] = pin_frame[-1]
        out[frame_idx] = frame

    return _restore_presentation_pins(out.astype(np.float32), pins.astype(np.float32), cfg, times)


def _resample_presentation_zip_arclength(zip_points: np.ndarray, cfg: dict) -> np.ndarray:
    pcfg = cfg.get("physics", {})
    if not bool(pcfg.get("zip_presentation_spatial_resample_enabled", False)):
        return np.asarray(zip_points, dtype=np.float32)

    points = np.asarray(zip_points, dtype=np.float64)
    if points.shape[1] < 2:
        return points.astype(np.float32)

    out = np.empty_like(points, dtype=np.float64)
    for frame_idx, frame in enumerate(points):
        seg = np.linalg.norm(np.diff(frame, axis=0), axis=1)
        arc = np.concatenate(([0.0], np.cumsum(seg)))
        total = float(arc[-1])
        if total <= 1.0e-9:
            out[frame_idx] = frame
            continue
        keep = np.concatenate(([True], np.diff(arc) > 1.0e-9))
        kept_arc = arc[keep]
        kept_points = frame[keep]
        target = np.linspace(0.0, total, frame.shape[0], dtype=np.float64)
        resampled = np.column_stack([np.interp(target, kept_arc, kept_points[:, axis]) for axis in range(3)])
        resampled[0] = frame[0]
        resampled[-1] = frame[-1]
        out[frame_idx] = resampled

    return out.astype(np.float32)


def _restore_presentation_lock_threading(out: np.ndarray, cfg: dict, times: np.ndarray | None) -> np.ndarray:
    pcfg = cfg.get("physics", {})
    if not bool(pcfg.get("zip_presentation_lock_threading_enabled", False)):
        return np.asarray(out, dtype=np.float32)
    if times is None or out.shape[1] < 8:
        return np.asarray(out, dtype=np.float32)

    zcfg = cfg.get("zip_tie", {})
    start_time = float(pcfg.get("zip_presentation_lock_threading_start", cfg.get("timeline", {}).get("align_lock_end", 0.0)))
    source = RodZipTieStoryboard(cfg)
    points = np.asarray(out, dtype=np.float32).copy()
    time_values = np.asarray(times, dtype=np.float64)[: points.shape[0]]
    blend_duration = max(1.0e-6, float(pcfg.get("zip_presentation_lock_threading_blend_duration", 1.8)))
    taper_count = max(1.0, float(pcfg.get("zip_presentation_lock_threading_spatial_taper", 16.0)))
    first_capture_time: float | None = None
    for frame_idx, t in enumerate(time_values):
        if float(t) < start_time:
            continue
        head = points[frame_idx, 0]
        tail = points[frame_idx, -1]
        entry, throat, pull = source.lock_points_at(head, float(t))
        axis = np.asarray(pull, dtype=np.float32) - np.asarray(throat, dtype=np.float32)
        axis_len = float(np.linalg.norm(axis))
        if axis_len <= 1.0e-8:
            continue
        axis /= axis_len
        tail_rel = np.asarray(tail, dtype=np.float32) - np.asarray(throat, dtype=np.float32)
        progress = float(np.dot(tail_rel, axis))
        radial = float(np.linalg.norm(tail_rel - progress * axis))
        entry_progress = float(np.dot(np.asarray(entry, dtype=np.float32) - np.asarray(throat, dtype=np.float32), axis))
        capture = max(
            float(zcfg.get("lock_entry_capture_distance", 0.004)),
            float(zcfg.get("lock_slot_entry_radius", 0.0032)),
        )
        capture_radius = float(zcfg.get("lock_slot_capture_radius", 0.018))
        preblend = max(0.0, float(pcfg.get("zip_presentation_lock_threading_preblend_distance", 0.012)))
        if progress < entry_progress - capture - preblend or radial > capture_radius:
            continue
        if first_capture_time is None:
            first_capture_time = float(t)
        time_alpha = float(_smoothstep(first_capture_time, first_capture_time + blend_duration, np.asarray([float(t)]))[0])
        progress_alpha = float(
            _smoothstep(
                entry_progress - capture - preblend,
                entry_progress + max(0.015, 0.45 * axis_len),
                np.asarray([progress]),
            )[0]
        )
        alpha = time_alpha * progress_alpha
        if alpha <= 1.0e-6:
            continue
        controls = build_lock_tail_controls(zcfg, entry, throat, pull, tail)
        tail_part = build_lock_tail_points(zcfg, controls, points.shape[1], default_count=14, min_count=8)
        start = max(0, points.shape[1] - tail_part.shape[0])
        count = points.shape[1] - start
        target = tail_part[-count:, :]
        spatial = _smoothstep(0.0, taper_count, np.arange(count, dtype=np.float64))[:, None]
        blend = (alpha * spatial).astype(np.float32)
        points[frame_idx, start:, :] = (1.0 - blend) * points[frame_idx, start:, :] + blend * target
    return points.astype(np.float32)


def _presentation_zip_points(
    cfg: dict, zip_points: np.ndarray, rods: np.ndarray | None = None, times: np.ndarray | None = None
) -> np.ndarray:
    pcfg = cfg.get("physics", {})
    max_step = float(pcfg.get("zip_presentation_max_frame_motion", 0.0))
    passes = int(pcfg.get("zip_presentation_clamp_passes", 1))
    source = np.asarray(zip_points, dtype=np.float32)
    out = _restore_presentation_pins(_clamp_zip_frame_motion(source, max_step, passes), source, cfg, times)
    has_rods = rods is not None and bool(pcfg.get("zip_presentation_rod_clearance_enabled", False))
    if has_rods:
        contact_passes = max(1, int(pcfg.get("zip_presentation_rod_clearance_passes", 1)))
        for _ in range(contact_passes):
            out = _restore_presentation_pins(_project_zip_rod_segment_barrier(out, rods, cfg), source, cfg, times)
            out = _restore_presentation_pins(_project_zip_rod_segment_clearance(out, rods, cfg), source, cfg, times)
            out = _restore_presentation_pins(_project_zip_rod_clearance(out, rods, cfg), source, cfg, times)
            out = _restore_presentation_pins(_clamp_zip_frame_motion(out, max_step, passes), source, cfg, times)
            out = _restore_presentation_pins(_project_zip_rod_segment_clearance(out, rods, cfg), source, cfg, times)
            out = _restore_presentation_pins(_project_zip_rod_clearance(out, rods, cfg), source, cfg, times)

    out = _smooth_presentation_zip_spatial(out, source, cfg, times)
    out = _restore_presentation_pins(_resample_presentation_zip_arclength(out, cfg), out, cfg, times)

    resample_max_step = float(pcfg.get("zip_presentation_spatial_resample_max_frame_motion", 0.0))
    if resample_max_step > 0.0:
        resample_passes = int(pcfg.get("zip_presentation_spatial_resample_clamp_passes", 1))
        out = _restore_presentation_pins(_clamp_zip_frame_motion(out, resample_max_step, resample_passes), out, cfg, times)

    if has_rods:
        out = _restore_presentation_pins(_project_zip_rod_segment_clearance(out, rods, cfg), source, cfg, times)
        out = _restore_presentation_pins(_project_zip_rod_clearance(out, rods, cfg), source, cfg, times)
    out = _restore_presentation_pins(_restore_presentation_lock_threading(out, cfg, times), out, cfg, times)
    out = _restore_presentation_pins(_resample_presentation_zip_arclength(out, cfg), out, cfg, times)

    final_max_step = float(pcfg.get("zip_presentation_final_max_frame_motion", 0.0))
    if final_max_step > 0.0:
        final_passes = int(pcfg.get("zip_presentation_final_clamp_passes", 1))
        out = _restore_presentation_pins(_clamp_zip_frame_motion(out, final_max_step, final_passes), out, cfg, times)

    if has_rods:
        final_contact_passes = max(1, int(pcfg.get("zip_presentation_final_rod_clearance_passes", 1)))
        for _ in range(final_contact_passes):
            out = _restore_presentation_pins(_project_zip_rod_overpass_clearance(out, rods, cfg, times), source, cfg, times)
        visual_max_step = float(pcfg.get("zip_presentation_final_visual_max_frame_motion", 0.0))
        if visual_max_step > 0.0:
            visual_passes = int(pcfg.get("zip_presentation_final_visual_clamp_passes", 1))
            out = _restore_presentation_pins(_clamp_zip_frame_motion(out, visual_max_step, visual_passes), source, cfg, times)
        for _ in range(final_contact_passes):
            out = _restore_presentation_pins(_project_zip_rod_overpass_clearance(out, rods, cfg, times), source, cfg, times)
        final_smooth_passes = max(0, int(pcfg.get("zip_presentation_final_smooth_resample_passes", 0)))
        for _ in range(final_smooth_passes):
            out = _smooth_presentation_zip_spatial(out, out, cfg, times)
            out = _restore_presentation_pins(_resample_presentation_zip_arclength(out, cfg), out, cfg, times)
        if final_smooth_passes > 0:
            if bool(pcfg.get("zip_presentation_final_rethread_after_smooth", True)):
                out = _restore_presentation_pins(_restore_presentation_lock_threading(out, cfg, times), out, cfg, times)
            out = _restore_presentation_pins(_resample_presentation_zip_arclength(out, cfg), out, cfg, times)
            out = _restore_presentation_pins(_project_zip_rod_segment_clearance(out, rods, cfg), source, cfg, times)
            out = _restore_presentation_pins(_project_zip_rod_clearance(out, rods, cfg), source, cfg, times)
        if bool(pcfg.get("zip_presentation_temporal_clearance_optimize_enabled", False)) and times is not None:
            out = _restore_presentation_pins(_presentation_zip_temporal_clearance_optimize(out, rods, cfg, times), source, cfg, times)
            temporal_resample_passes = max(0, int(pcfg.get("zip_presentation_temporal_clearance_resample_passes", 0)))
            for _ in range(temporal_resample_passes):
                out = _restore_presentation_pins(_resample_presentation_zip_arclength(out, cfg), out, cfg, times)
    return out


def _segment_segment_distances_with_points(
    pa: np.ndarray,
    pb: np.ndarray,
    qa: np.ndarray,
    qb: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    u = pb - pa
    v = qb - qa
    w = pa[:, None, :] - qa[None, :, :]
    a = np.sum(u * u, axis=1)[:, None]
    b = np.sum(u[:, None, :] * v[None, :, :], axis=2)
    c = np.sum(v * v, axis=1)[None, :]
    d = np.sum(u[:, None, :] * w, axis=2)
    e = np.sum(v[None, :, :] * w, axis=2)
    denom = a * c - b * b
    small = 1.0e-12
    s = np.where(denom > small, (b * e - c * d) / np.maximum(denom, small), 0.0)
    t = np.where(denom > small, (a * e - b * d) / np.maximum(denom, small), e / np.maximum(c, small))
    s = np.clip(s, 0.0, 1.0)
    t = np.clip((b * s + e) / np.maximum(c, small), 0.0, 1.0)
    s = np.clip((b * t - d) / np.maximum(a, small), 0.0, 1.0)
    cp = pa[:, None, :] + s[:, :, None] * u[:, None, :]
    cq = qa[None, :, :] + t[:, :, None] * v[None, :, :]
    return np.linalg.norm(cp - cq, axis=2), s, cp, cq


def _smooth_temporal_slice(
    values: np.ndarray, times: np.ndarray, start: float, end: float, max_point: int, passes: int
) -> np.ndarray:
    out = np.asarray(values, dtype=np.float64).copy()
    ids = np.flatnonzero((times >= start) & (times <= end))
    if ids.size < 3 or max_point <= 1:
        return out
    lo = int(ids[0])
    hi = int(ids[-1]) + 1
    point_hi = min(max_point, out.shape[1])
    for _ in range(max(0, int(passes))):
        old = out.copy()
        out[lo + 1 : hi - 1, 1:point_hi] = (
            0.25 * old[lo : hi - 2, 1:point_hi]
            + 0.50 * old[lo + 1 : hi - 1, 1:point_hi]
            + 0.25 * old[lo + 2 : hi, 1:point_hi]
        )
    return out


def _presentation_zip_temporal_clearance_delta(
    zip_points: np.ndarray, rods: np.ndarray, cfg: dict, times: np.ndarray, *, margin: float, strength: float
) -> np.ndarray:
    pcfg = cfg.get("physics", {})
    start = float(pcfg.get("zip_presentation_temporal_clearance_start", 13.0))
    end = float(pcfg.get("zip_presentation_temporal_clearance_end", 17.6))
    max_idx = min(int(pcfg.get("zip_presentation_temporal_clearance_max_point", 84)), zip_points.shape[1] - 1)
    window = max(1, int(pcfg.get("zip_presentation_temporal_clearance_window", 8)))
    threshold = float(cfg.get("rods", {}).get("radius", 0.006)) + float(
        cfg.get("zip_tie", {}).get("visual_clearance_radius", 0.008)
    )
    out_delta = np.zeros_like(zip_points, dtype=np.float64)
    weights = np.zeros(zip_points.shape[:2], dtype=np.float64)
    rods64 = np.asarray(rods, dtype=np.float64)
    for frame_idx, t in enumerate(times):
        if float(t) < start or float(t) > end:
            continue
        points = zip_points[frame_idx]
        frame_rods = rods64[frame_idx]
        if points.shape[0] < 2 or frame_rods.shape[1] < 2:
            continue
        dist, seg_s, cp, cq = _segment_segment_distances_with_points(
            points[:-1],
            points[1:],
            frame_rods[:, :-1, :].reshape(-1, 3),
            frame_rods[:, 1:, :].reshape(-1, 3),
        )
        if dist.shape[0] > max_idx:
            dist[max_idx:, :] = np.inf
        hit = np.argwhere(dist < threshold + margin)
        if hit.size == 0:
            continue
        order = np.argsort(dist[hit[:, 0], hit[:, 1]])[:60]
        for order_idx in order:
            zip_seg = int(hit[order_idx, 0])
            rod_seg = int(hit[order_idx, 1])
            gap = float(dist[zip_seg, rod_seg])
            normal = cp[zip_seg, rod_seg] - cq[zip_seg, rod_seg]
            normal_len = float(np.linalg.norm(normal))
            if normal_len <= 1.0e-9:
                normal = np.asarray([0.0, 0.0, 1.0], dtype=np.float64)
            else:
                normal /= normal_len
            up = np.asarray([0.0, 0.0, 1.0], dtype=np.float64)
            if float(np.dot(normal, up)) < 0.0:
                direction = 0.85 * normal - 0.15 * up
            else:
                direction = 0.45 * normal + 0.55 * up
            direction[0] *= float(pcfg.get("zip_presentation_temporal_clearance_x_weight", 1.0))
            direction_len = float(np.linalg.norm(direction))
            if direction_len <= 1.0e-9:
                continue
            direction /= direction_len
            amount = (threshold + margin - gap) * strength
            lo = max(1, zip_seg - window)
            hi = min(max_idx + 1, zip_seg + window + 2)
            idx = np.arange(lo, hi, dtype=np.int32)
            center = zip_seg + float(seg_s[zip_seg, rod_seg])
            local = np.exp(-0.5 * ((idx.astype(np.float64) - center) / max(window * 0.55, 1.0e-6)) ** 2)
            out_delta[frame_idx, idx, :] += amount * local[:, None] * direction[None, :]
            weights[frame_idx, idx] += local
    mask = weights > 1.0e-12
    out_delta[mask] /= weights[mask, None]
    passes = int(pcfg.get("zip_presentation_temporal_clearance_delta_smooth_passes", 4))
    return _smooth_temporal_slice(out_delta, times, start, end, max_idx, passes)


def _presentation_zip_temporal_clearance_optimize(zip_points: np.ndarray, rods: np.ndarray, cfg: dict, times: np.ndarray) -> np.ndarray:
    if zip_points.shape[0] < 3 or zip_points.shape[1] < 4 or rods.size == 0:
        return np.asarray(zip_points, dtype=np.float32)
    pcfg = cfg.get("physics", {})
    start = float(pcfg.get("zip_presentation_temporal_clearance_start", 13.0))
    end = float(pcfg.get("zip_presentation_temporal_clearance_end", 17.6))
    max_idx = min(int(pcfg.get("zip_presentation_temporal_clearance_max_point", 84)), zip_points.shape[1] - 1)
    cycles = max(0, int(pcfg.get("zip_presentation_temporal_clearance_cycles", 45)))
    final_cycles = max(0, int(pcfg.get("zip_presentation_temporal_clearance_final_project_cycles", 20)))
    margin = max(0.0, float(pcfg.get("zip_presentation_temporal_clearance_margin", 0.004)))
    strength = float(np.clip(pcfg.get("zip_presentation_temporal_clearance_strength", 0.55), 0.0, 1.0))
    out = np.asarray(zip_points, dtype=np.float64).copy()
    pins = out.copy()
    time_values = np.asarray(times, dtype=np.float64)[: out.shape[0]]
    ids = np.flatnonzero((time_values >= start) & (time_values <= end))
    if ids.size < 3:
        return out.astype(np.float32)
    point_hi = max(2, min(max_idx, out.shape[1] - 1))
    point_cols = np.arange(1, point_hi, dtype=np.int32)
    for _ in range(cycles):
        out = _smooth_temporal_slice(out, time_values, start, end, point_hi, 2)
        prev = out.copy()
        out[:, 1:point_hi, :] = (
            0.04 * 0.5 * (prev[:, : point_hi - 1, :] + prev[:, 2 : point_hi + 1, :])
            + 0.96 * prev[:, 1:point_hi, :]
        )
        out[np.ix_(ids, point_cols)] = 0.99 * out[np.ix_(ids, point_cols)] + 0.01 * pins[np.ix_(ids, point_cols)]
        delta = _presentation_zip_temporal_clearance_delta(out, rods, cfg, time_values, margin=margin, strength=strength)
        out[:, 1:point_hi, :] += delta[:, 1:point_hi, :]
        out[:, 0, :] = pins[:, 0, :]
        out[:, -1, :] = pins[:, -1, :]
    final_margin = max(0.0, float(pcfg.get("zip_presentation_temporal_clearance_final_margin", 0.004)))
    final_strength = float(np.clip(pcfg.get("zip_presentation_temporal_clearance_final_strength", 0.80), 0.0, 1.0))
    for _ in range(final_cycles):
        delta = _presentation_zip_temporal_clearance_delta(out, rods, cfg, time_values, margin=final_margin, strength=final_strength)
        out[:, 1:point_hi, :] += delta[:, 1:point_hi, :]
        out[:, 0, :] = pins[:, 0, :]
        out[:, -1, :] = pins[:, -1, :]
    return out.astype(np.float32)


def _align_zip_head_rigid(source, rigid_pos: np.ndarray, zip_points: np.ndarray) -> np.ndarray:
    if "zip_head" not in source.rigid_names or rigid_pos.size == 0 or zip_points.size == 0:
        return rigid_pos
    out = np.asarray(rigid_pos, dtype=np.float32).copy()
    out[:, source.rigid_names.index("zip_head"), :] = np.asarray(zip_points[:, 0, :], dtype=np.float32)
    return out


def _export_storyboard(cfg: dict, times: np.ndarray, fps: float, out: Path) -> None:
    source = RodZipTieStoryboard(cfg)
    rods = []
    zip_points = []
    rigid_pos = []
    rigid_quat = []
    phases = []
    tighten = []
    for t in times:
        frame = source.frame(float(t))
        rods.append(frame.rods)
        zip_points.append(frame.zip_points)
        rigid_pos.append([frame.rigid_poses[name].pos for name in source.rigid_names])
        rigid_quat.append([frame.rigid_poses[name].quat_xyzw for name in source.rigid_names])
        phases.append(frame.phase)
        tighten.append(frame.tighten)

    rods_arr = np.asarray(rods, dtype=np.float32)
    zip_points_arr = _presentation_zip_points(cfg, np.asarray(zip_points, dtype=np.float32), rods_arr, times)
    rigid_pos_arr = _align_zip_head_rigid(source, np.asarray(rigid_pos, dtype=np.float32), zip_points_arr)
    meta = _common_meta(cfg, "storyboard", fps, source)
    extra = {}
    if bool(cfg.get("arms", {}).get("render_panda", True)):
        arm_source = RodZipTiePhysics(cfg)
        robot_q, finger_q = arm_source._build_arm_trajectories(times)
        meta["robots"] = arm_source.cache_robot_meta()
        for name, arr in robot_q.items():
            extra[f"robot_q__{name}"] = np.asarray(arr, dtype=np.float32)
        for name, arr in finger_q.items():
            extra[f"robot_finger_q__{name}"] = np.asarray(arr, dtype=np.float32)
    _write_cache(
        out,
        times=times,
        rods=rods_arr,
        zip_points=zip_points_arr,
        rigid_pos=rigid_pos_arr,
        rigid_quat=np.asarray(rigid_quat, dtype=np.float32),
        phases=np.asarray(phases),
        tighten=np.asarray(tighten, dtype=np.float32),
        meta=meta,
        **extra,
    )


def _export_physics(cfg: dict, times: np.ndarray, fps: float, out: Path) -> None:
    source = RodZipTiePhysics(cfg)
    frames, robot_q, finger_q = source.run(times)
    rigid_pos = []
    rigid_quat = []
    for frame in frames:
        rigid_pos.append([frame.rigid_poses[name].pos for name in source.rigid_names])
        rigid_quat.append([frame.rigid_poses[name].quat_xyzw for name in source.rigid_names])

    meta = _common_meta(cfg, "physics", fps, source)
    meta["robots"] = source.cache_robot_meta()
    meta["physics_contact_participants"] = [
        "arm_vs_rod",
        "arm_vs_zip",
        "arm_vs_block",
        "arm_vs_table",
        "zip_vs_rod",
        "zip_vs_block",
        "zip_vs_table",
        "rod_vs_block_anchor",
        "rod_vs_rod",
        "rod_vs_table",
    ]
    extra = {}
    for name, arr in robot_q.items():
        extra[f"robot_q__{name}"] = np.asarray(arr, dtype=np.float32)
    for name, arr in finger_q.items():
        extra[f"robot_finger_q__{name}"] = np.asarray(arr, dtype=np.float32)

    rods_arr = np.asarray([f.rods for f in frames], dtype=np.float32)
    zip_points_arr = _presentation_zip_points(
        cfg, np.asarray([f.zip_points for f in frames], dtype=np.float32), rods_arr, times
    )
    rigid_pos_arr = _align_zip_head_rigid(source, np.asarray(rigid_pos, dtype=np.float32), zip_points_arr)
    _write_cache(
        out,
        times=times,
        rods=rods_arr,
        zip_points=zip_points_arr,
        rigid_pos=rigid_pos_arr,
        rigid_quat=np.asarray(rigid_quat, dtype=np.float32),
        phases=np.asarray([f.phase for f in frames]),
        tighten=np.asarray([f.tighten for f in frames], dtype=np.float32),
        diagnostics=diagnostics_to_json_array(frames),
        meta=meta,
        **extra,
    )


def _write_cache(out: Path, **arrays) -> None:
    meta = arrays.pop("meta")
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, meta=np.asarray(json.dumps(meta, default=_json_default)), **arrays)


def main() -> None:
    args = _parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    _apply_overrides(cfg, args.overrides)
    mode = str(cfg.get("mode", "storyboard")).strip().lower()
    times, fps, _duration = _times(cfg, args.duration, args.fps)

    if mode == "storyboard":
        _export_storyboard(cfg, times, fps, args.out)
    elif mode == "physics":
        _export_physics(cfg, times, fps, args.out)
    else:
        raise ValueError(f"unknown rod_zip_tie mode: {mode!r}")
    print(f"wrote {args.out.resolve()} ({len(times)} frames @ {fps:g} fps, mode={mode})")


if __name__ == "__main__":
    main()
