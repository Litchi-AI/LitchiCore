from __future__ import annotations

import numpy as np


def _unit(v: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n <= 1.0e-8:
        v = np.asarray(fallback, dtype=np.float64)
        n = max(float(np.linalg.norm(v)), 1.0e-8)
    return v / n


def path_frames(points: np.ndarray) -> dict[str, np.ndarray]:
    """Build low-twist material frames along a sampled path.

    The frame is returned as tangent/side/up arrays. `up` is the strap/rod
    normal used by the rod_zip_tie renderer; it is not the curve tangent.
    """
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3 or pts.shape[0] < 2:
        raise ValueError("path_frames expects an (N, 3) array with N >= 2")

    seg = pts[1:] - pts[:-1]
    seg_len = np.linalg.norm(seg, axis=1)
    total = float(seg_len.sum())
    if total <= 1.0e-8:
        seg_len = np.ones_like(seg_len)
        total = float(seg_len.sum())
    cum = np.concatenate([[0.0], np.cumsum(seg_len)]) / total

    seg_dir = np.zeros_like(seg)
    valid = seg_len > 1.0e-8
    seg_dir[valid] = seg[valid] / seg_len[valid, None]
    if not bool(np.any(valid)):
        seg_dir[:] = np.asarray([1.0, 0.0, 0.0], dtype=np.float64)
    else:
        last = seg_dir[int(np.flatnonzero(valid)[0])]
        for i in range(seg_dir.shape[0]):
            if valid[i]:
                last = seg_dir[i]
            else:
                seg_dir[i] = last
        last = seg_dir[int(np.flatnonzero(valid)[-1])]
        for i in range(seg_dir.shape[0] - 1, -1, -1):
            if valid[i]:
                last = seg_dir[i]
            elif np.linalg.norm(seg_dir[i]) <= 1.0e-8:
                seg_dir[i] = last

    tangent = np.zeros_like(pts)
    tangent[0] = seg_dir[0]
    tangent[-1] = seg_dir[-1]
    for i in range(1, pts.shape[0] - 1):
        t = seg_dir[i - 1] + seg_dir[i]
        if np.linalg.norm(t) <= 1.0e-6:
            t = seg_dir[i] if seg_len[i] >= seg_len[i - 1] else seg_dir[i - 1]
        tangent[i] = t
    tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1.0e-8)

    world_up = np.asarray([0.0, 0.0, 1.0], dtype=np.float64)
    fallback = np.asarray([1.0, 0.0, 0.0], dtype=np.float64)
    side = np.zeros_like(pts)
    up = np.zeros_like(pts)
    s0 = np.cross(world_up, tangent[0])
    if np.linalg.norm(s0) < 1.0e-6:
        s0 = np.cross(fallback, tangent[0])
    side[0] = _unit(s0, fallback)
    up[0] = _unit(np.cross(tangent[0], side[0]), world_up)
    for i in range(1, pts.shape[0]):
        s = side[i - 1] - tangent[i] * float(np.dot(side[i - 1], tangent[i]))
        if np.linalg.norm(s) < 1.0e-6:
            s = np.cross(world_up, tangent[i])
        if np.linalg.norm(s) < 1.0e-6:
            s = np.cross(fallback, tangent[i])
        side[i] = _unit(s, fallback)
        up[i] = _unit(np.cross(tangent[i], side[i]), world_up)

    return {"cum": cum, "tangent": tangent, "side": side, "up": up}


def roll_frames(frames: dict[str, np.ndarray], roll_radians: float) -> dict[str, np.ndarray]:
    if abs(float(roll_radians)) <= 1.0e-8:
        return frames
    c = float(np.cos(roll_radians))
    s = float(np.sin(roll_radians))
    side = c * frames["side"] + s * frames["up"]
    up = -s * frames["side"] + c * frames["up"]
    out = dict(frames)
    out["side"] = side
    out["up"] = up
    return out


def stabilize_frame_signs(
    frames: dict[str, np.ndarray],
    *,
    previous_side: np.ndarray | None = None,
    previous_up: np.ndarray | None = None,
    temporal_weight: float = 0.80,
) -> dict[str, np.ndarray]:
    """Choose side/up signs so the normal does not flip along or across frames."""
    side = np.asarray(frames["side"], dtype=np.float64).copy()
    up = np.asarray(frames["up"], dtype=np.float64).copy()
    prev_side = None if previous_side is None or previous_side.shape != side.shape else np.asarray(previous_side, dtype=np.float64)
    prev_up = None if previous_up is None or previous_up.shape != up.shape else np.asarray(previous_up, dtype=np.float64)

    sign_values = np.asarray([1.0, -1.0], dtype=np.float64)
    n = side.shape[0]
    dp = np.full((n, 2), -1.0e18, dtype=np.float64)
    parent = np.zeros((n, 2), dtype=np.int8)
    for si, sign in enumerate(sign_values):
        score = 0.0
        if prev_up is not None and prev_side is not None:
            score += float(temporal_weight) * float(
                np.dot(sign * up[0], prev_up[0]) + 0.30 * np.dot(sign * side[0], prev_side[0])
            )
        dp[0, si] = score
    for i in range(1, n):
        for si, sign in enumerate(sign_values):
            temporal_score = 0.0
            if prev_up is not None and prev_side is not None:
                temporal_score = float(temporal_weight) * float(
                    np.dot(sign * up[i], prev_up[i]) + 0.30 * np.dot(sign * side[i], prev_side[i])
                )
            best_score = -1.0e18
            best_parent = 0
            for pi, prev_sign in enumerate(sign_values):
                spatial_score = float(
                    np.dot(sign * up[i], prev_sign * up[i - 1])
                    + 0.30 * np.dot(sign * side[i], prev_sign * side[i - 1])
                )
                score = dp[i - 1, pi] + spatial_score + temporal_score
                if score > best_score:
                    best_score = score
                    best_parent = pi
            dp[i, si] = best_score
            parent[i, si] = best_parent

    signs = np.ones(n, dtype=np.float64)
    state = int(np.argmax(dp[-1]))
    for i in range(n - 1, -1, -1):
        signs[i] = sign_values[state]
        state = int(parent[i, state])

    out = dict(frames)
    out["side"] = side * signs[:, None]
    out["up"] = up * signs[:, None]
    return out


def smooth_frame_normals(
    frames: dict[str, np.ndarray],
    *,
    previous_up: np.ndarray | None = None,
    spatial_strength: float = 0.25,
    temporal_strength: float = 0.50,
    iterations: int = 3,
) -> dict[str, np.ndarray]:
    """Low-pass only the material normal, then rebuild a right-handed frame."""
    tangent = np.asarray(frames["tangent"], dtype=np.float64)
    side = np.asarray(frames["side"], dtype=np.float64).copy()
    up = np.asarray(frames["up"], dtype=np.float64).copy()
    prev_up = None if previous_up is None or previous_up.shape != up.shape else np.asarray(previous_up, dtype=np.float64)
    spatial = float(np.clip(spatial_strength, 0.0, 0.95))
    temporal = float(np.clip(temporal_strength, 0.0, 0.95))
    for _ in range(max(0, int(iterations))):
        old = up.copy()
        for i in range(up.shape[0]):
            desired = (1.0 - spatial) * old[i]
            weight = 1.0 - spatial
            if i > 0:
                desired += 0.5 * spatial * old[i - 1]
                weight += 0.5 * spatial
            if i + 1 < up.shape[0]:
                desired += 0.5 * spatial * old[i + 1]
                weight += 0.5 * spatial
            if prev_up is not None:
                desired += temporal * prev_up[i]
                weight += temporal
            desired /= max(weight, 1.0e-8)
            desired = desired - tangent[i] * float(np.dot(desired, tangent[i]))
            if np.linalg.norm(desired) > 1.0e-6:
                up[i] = _unit(desired, up[i])
        for i in range(up.shape[0]):
            side[i] = _unit(np.cross(up[i], tangent[i]), side[i])
            up[i] = _unit(np.cross(tangent[i], side[i]), up[i])

    out = dict(frames)
    out["side"] = side
    out["up"] = up
    return out


def frame_normal_angles(frames: dict[str, np.ndarray]) -> np.ndarray:
    up = np.asarray(frames["up"], dtype=np.float64)
    if up.shape[0] < 2:
        return np.zeros(0, dtype=np.float64)
    dots = np.sum(up[:-1] * up[1:], axis=1)
    return np.arccos(np.clip(dots, -1.0, 1.0))
