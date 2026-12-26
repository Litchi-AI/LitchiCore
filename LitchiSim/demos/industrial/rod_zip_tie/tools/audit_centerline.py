from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class Check:
    name: str
    passed: bool
    value: float
    limit: float
    time: float
    phase: str
    detail: str


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Audit rod_zip_tie zip centerline continuity before rendering.")
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--sample-dt", type=float, default=0.5)
    p.add_argument("--csv", type=Path, default=None, help="write 0.5s centerline samples")
    p.add_argument("--json", type=Path, default=None, help="write checks, events, and samples")
    p.add_argument("--top", type=int, default=12)
    return p.parse_args()


def _phase(phases: np.ndarray, i: int) -> str:
    return str(phases[min(max(i, 0), len(phases) - 1)])


def _turn_angles(points: np.ndarray) -> np.ndarray:
    a = points[1:-1] - points[:-2]
    b = points[2:] - points[1:-1]
    la = np.linalg.norm(a, axis=1)
    lb = np.linalg.norm(b, axis=1)
    dots = np.sum(a * b, axis=1) / np.maximum(la * lb, 1.0e-12)
    return np.arccos(np.clip(dots, -1.0, 1.0))


def _all_turn_angles(zip_points: np.ndarray) -> np.ndarray:
    return np.asarray([_turn_angles(points) for points in zip_points], dtype=np.float64)


def _check(name: str, value: float, limit: float, passed: bool, time: float, phase: str, detail: str) -> Check:
    return Check(name, bool(passed), float(value), float(limit), float(time), str(phase), str(detail))


def _event_rows(metric: np.ndarray, times: np.ndarray, phases: np.ndarray, *, count: int, offset: int = 0) -> list[dict[str, Any]]:
    if metric.size == 0:
        return []
    flat = np.argsort(metric.reshape(-1))[::-1][: max(0, int(count))]
    rows = []
    for flat_i in flat:
        idx = np.unravel_index(int(flat_i), metric.shape)
        frame = int(idx[0]) + int(offset)
        point = int(idx[1]) if len(idx) > 1 else -1
        rows.append({
            "time": float(times[min(frame, len(times) - 1)]),
            "phase": _phase(phases, frame),
            "point": point,
            "value": float(metric[idx]),
        })
    return rows


def _sample_rows(times: np.ndarray, phases: np.ndarray, zip_points: np.ndarray, sample_dt: float, speeds: np.ndarray) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if len(times) == 0:
        return rows
    sample_times = np.arange(float(times[0]), float(times[-1]) + 0.25 * sample_dt, float(sample_dt), dtype=np.float64)
    for st in sample_times:
        i = int(np.argmin(np.abs(times - st)))
        points = zip_points[i]
        seg = np.linalg.norm(np.diff(points, axis=0), axis=1)
        turn = _turn_angles(points)
        bbox_min = points.min(axis=0)
        bbox_max = points.max(axis=0)
        local_speed = 0.0
        if speeds.size:
            lo = max(0, i - 1)
            hi = min(speeds.shape[0], i + 1)
            if hi > lo:
                local_speed = float(np.max(speeds[lo:hi]))
        rows.append({
            "time": float(times[i]),
            "phase": _phase(phases, i),
            "head_x": float(points[0, 0]),
            "head_y": float(points[0, 1]),
            "head_z": float(points[0, 2]),
            "tail_x": float(points[-1, 0]),
            "tail_y": float(points[-1, 1]),
            "tail_z": float(points[-1, 2]),
            "centroid_x": float(points[:, 0].mean()),
            "centroid_y": float(points[:, 1].mean()),
            "centroid_z": float(points[:, 2].mean()),
            "bbox_min_x": float(bbox_min[0]),
            "bbox_min_y": float(bbox_min[1]),
            "bbox_min_z": float(bbox_min[2]),
            "bbox_max_x": float(bbox_max[0]),
            "bbox_max_y": float(bbox_max[1]),
            "bbox_max_z": float(bbox_max[2]),
            "arc_length": float(seg.sum()),
            "chord_length": float(np.linalg.norm(points[-1] - points[0])),
            "min_segment_length": float(seg.min()),
            "max_segment_length": float(seg.max()),
            "max_turn_degrees": float(np.degrees(turn.max())) if turn.size else 0.0,
            "local_max_speed": local_speed,
        })
    return rows


def main() -> None:
    args = _parse_args()
    cache = np.load(args.cache, allow_pickle=True)
    times = cache["times"].astype(np.float64)
    phases = cache["phases"]
    zip_points = cache["zip_points"].astype(np.float64)
    if zip_points.ndim != 3 or zip_points.shape[2] != 3:
        raise ValueError("cache zip_points must have shape (frames, points, 3)")
    if len(times) != zip_points.shape[0]:
        raise ValueError("times and zip_points frame counts do not match")

    dt = np.diff(times)
    frame_dt = float(np.median(dt)) if dt.size else 0.0
    seg = np.linalg.norm(np.diff(zip_points, axis=1), axis=2)
    seg_med = np.median(seg, axis=1)
    seg_ratio = np.maximum(seg.max(axis=1) / np.maximum(seg_med, 1.0e-8), seg_med / np.maximum(seg.min(axis=1), 1.0e-8))
    turn = _all_turn_angles(zip_points)
    turn_deg = np.degrees(turn)
    turn_jump = np.abs(np.diff(turn, axis=0)) if turn.shape[0] > 1 else np.zeros((0, max(0, zip_points.shape[1] - 2)))
    speeds = np.linalg.norm(np.diff(zip_points, axis=0), axis=2) / np.maximum(dt[:, None], 1.0e-8) if dt.size else np.zeros((0, zip_points.shape[1]))
    speed_delta = np.abs(np.diff(speeds, axis=0)) / np.maximum(dt[1:, None], 1.0e-8) if speeds.shape[0] > 1 else np.zeros((0, zip_points.shape[1]))
    arc = seg.sum(axis=1)
    arc_jump = np.abs(np.diff(arc)) if arc.size > 1 else np.zeros(0, dtype=np.float64)

    min_seg_idx = np.unravel_index(int(np.argmin(seg)), seg.shape)
    max_ratio_i = int(np.argmax(seg_ratio))
    max_turn_idx = np.unravel_index(int(np.argmax(turn_deg)), turn_deg.shape)
    max_turn_jump_idx = np.unravel_index(int(np.argmax(turn_jump)), turn_jump.shape) if turn_jump.size else (0, 0)
    max_speed_idx = np.unravel_index(int(np.argmax(speeds)), speeds.shape) if speeds.size else (0, 0)
    max_accel_idx = np.unravel_index(int(np.argmax(speed_delta)), speed_delta.shape) if speed_delta.size else (0, 0)
    max_arc_jump_i = int(np.argmax(arc_jump)) if arc_jump.size else 0

    checks = [
        _check("min_segment_length", seg[min_seg_idx], 0.0015, seg[min_seg_idx] >= 0.0015, times[min_seg_idx[0]], _phase(phases, min_seg_idx[0]), f"segment={min_seg_idx[1]}"),
        _check("segment_length_uniformity", seg_ratio[max_ratio_i], 1.35, seg_ratio[max_ratio_i] <= 1.35, times[max_ratio_i], _phase(phases, max_ratio_i), "max(max/median, median/min)"),
        _check("max_local_turn_degrees", turn_deg[max_turn_idx], 150.0, turn_deg[max_turn_idx] <= 150.0, times[max_turn_idx[0]], _phase(phases, max_turn_idx[0]), f"vertex={max_turn_idx[1] + 1}"),
        _check("max_turn_frame_jump_degrees", np.degrees(turn_jump[max_turn_jump_idx]) if turn_jump.size else 0.0, 75.0, (not turn_jump.size) or np.degrees(turn_jump[max_turn_jump_idx]) <= 75.0, times[min(max_turn_jump_idx[0] + 1, len(times) - 1)], _phase(phases, max_turn_jump_idx[0] + 1), f"vertex={max_turn_jump_idx[1] + 1}"),
        _check("max_point_speed", speeds[max_speed_idx] if speeds.size else 0.0, 1.45, (not speeds.size) or speeds[max_speed_idx] <= 1.45, times[min(max_speed_idx[0] + 1, len(times) - 1)], _phase(phases, max_speed_idx[0] + 1), f"point={max_speed_idx[1]}"),
        _check("max_point_speed_change", speed_delta[max_accel_idx] if speed_delta.size else 0.0, 70.0, (not speed_delta.size) or speed_delta[max_accel_idx] <= 70.0, times[min(max_accel_idx[0] + 1, len(times) - 1)], _phase(phases, max_accel_idx[0] + 1), f"point={max_accel_idx[1]}"),
        _check("max_arc_length_frame_jump", arc_jump[max_arc_jump_i] if arc_jump.size else 0.0, 0.006, (not arc_jump.size) or arc_jump[max_arc_jump_i] <= 0.006, times[min(max_arc_jump_i + 1, len(times) - 1)], _phase(phases, max_arc_jump_i + 1), "arc length continuity"),
    ]

    samples = _sample_rows(times, phases, zip_points, float(args.sample_dt), speeds)
    if args.csv is not None:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(samples[0].keys()))
            writer.writeheader()
            writer.writerows(samples)

    events = {
        "top_speeds": _event_rows(speeds, times, phases, count=args.top, offset=1),
        "top_turns_degrees": _event_rows(turn_deg, times, phases, count=args.top, offset=0),
        "top_turn_jumps_degrees": _event_rows(np.degrees(turn_jump), times, phases, count=args.top, offset=1),
    }
    payload = {
        "cache": str(args.cache),
        "frames": int(len(times)),
        "points": int(zip_points.shape[1]),
        "frame_dt": frame_dt,
        "sample_dt": float(args.sample_dt),
        "checks": [asdict(c) for c in checks],
        "events": events,
        "samples": samples,
    }
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(payload, indent=2, sort_keys=True))

    print(f"cache={args.cache}")
    print(f"frames={len(times)} points={zip_points.shape[1]} frame_dt={frame_dt:.6f}s sample_dt={args.sample_dt:g}s")
    for c in checks:
        status = "PASS" if c.passed else "FAIL"
        cmp = "<=" if c.name != "min_segment_length" else ">="
        print(f"{status:4s} {c.name:<30s} value={c.value:.5f} {cmp} {c.limit:.5f} at {c.time:.3f}s {c.phase}  {c.detail}")
    print("0.5s centerline samples:")
    for row in samples:
        print(
            f"{row['time']:5.2f}s {row['phase']:<22s} "
            f"head=({row['head_x']:.3f},{row['head_y']:.3f},{row['head_z']:.3f}) "
            f"tail=({row['tail_x']:.3f},{row['tail_y']:.3f},{row['tail_z']:.3f}) "
            f"arc={row['arc_length']:.4f} chord={row['chord_length']:.4f} "
            f"turn={row['max_turn_degrees']:.1f}deg vmax={row['local_max_speed']:.3f}"
        )
    failed = [c for c in checks if not c.passed]
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
