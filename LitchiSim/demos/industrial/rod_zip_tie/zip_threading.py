from __future__ import annotations

import numpy as np

from .geometry import sample_polyline, sample_smooth_polyline


def slot_progress(throat: np.ndarray, pull: np.ndarray, tail: np.ndarray) -> float:
    axis = np.asarray(pull, dtype=np.float32) - np.asarray(throat, dtype=np.float32)
    axis_len = float(np.linalg.norm(axis))
    if axis_len <= 1.0e-8:
        return 0.0
    axis /= axis_len
    return float(np.dot(np.asarray(tail, dtype=np.float32) - np.asarray(throat, dtype=np.float32), axis))


def tail_has_entered_lock(zcfg: dict, throat: np.ndarray, pull: np.ndarray, tail: np.ndarray) -> bool:
    engage = float(zcfg.get("lock_thread_engage_distance", 0.014))
    return slot_progress(throat, pull, tail) >= engage


def threaded_tail_count(zcfg: dict, n: int, *, default_count: int, min_count: int) -> int:
    return int(np.clip(int(zcfg.get("lock_tail_points", default_count)), min_count, max(min_count, int(n) // 3)))


def lock_tail_controls(zcfg: dict, entry: np.ndarray, throat: np.ndarray, pull: np.ndarray, tail: np.ndarray) -> list[np.ndarray]:
    merge = float(zcfg.get("lock_pull_merge_distance", 0.008))
    entry = np.asarray(entry, dtype=np.float32)
    throat = np.asarray(throat, dtype=np.float32)
    pull = np.asarray(pull, dtype=np.float32)
    tail = np.asarray(tail, dtype=np.float32)
    axis = pull - throat
    axis_len = float(np.linalg.norm(axis))
    if axis_len <= 1.0e-8:
        return [entry, throat, tail]
    axis /= axis_len
    progress = float(np.dot(tail - throat, axis))
    if progress <= 0.0:
        return [entry, tail]
    if progress <= axis_len + merge:
        return [entry, throat, tail]
    return [entry, throat, pull, tail]


def sample_polyline_with_controls(controls: list[np.ndarray], n: int) -> np.ndarray:
    pts = [np.asarray(p, dtype=np.float32) for p in controls]
    if len(pts) <= 2 or int(n) <= len(pts):
        return sample_polyline(pts, int(n)).astype(np.float32)
    lengths = np.asarray([np.linalg.norm(pts[i + 1] - pts[i]) for i in range(len(pts) - 1)], dtype=np.float64)
    total = float(lengths.sum())
    if total <= 1.0e-8:
        return np.repeat(pts[0][None, :], int(n), axis=0).astype(np.float32)
    samples = np.linspace(0.0, total, int(n), dtype=np.float64)
    out = np.empty((int(n), 3), dtype=np.float32)
    accum = np.concatenate([[0.0], np.cumsum(lengths)])
    for axis in range(3):
        out[:, axis] = np.interp(samples, accum, [p[axis] for p in pts]).astype(np.float32)
    return out


def lock_tail_points(
    zcfg: dict,
    controls: list[np.ndarray],
    n: int,
    *,
    default_count: int,
    min_count: int,
) -> np.ndarray:
    return sample_polyline_with_controls(
        controls,
        threaded_tail_count(zcfg, n, default_count=default_count, min_count=min_count),
    )


def threaded_lock_path(
    zcfg: dict,
    loop_controls: list[np.ndarray],
    tail_controls: list[np.ndarray],
    n: int,
    *,
    tension: float,
    default_count: int,
    min_count: int,
) -> np.ndarray:
    tail_count = threaded_tail_count(zcfg, n, default_count=default_count, min_count=min_count)
    loop_count = max(2, int(n) - tail_count + 1)
    loop = sample_smooth_polyline(loop_controls, loop_count, tension=tension)
    loop[0] = np.asarray(loop_controls[0], dtype=np.float32)
    loop[-1] = np.asarray(loop_controls[-1], dtype=np.float32)
    tail_part = sample_polyline_with_controls(tail_controls, tail_count)
    return np.vstack([loop, tail_part[1:]]).astype(np.float32)
