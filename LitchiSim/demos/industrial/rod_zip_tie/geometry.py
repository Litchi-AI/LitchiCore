from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RigidSpec:
    name: str
    half_extents: tuple[float, float, float]
    color: tuple[float, float, float]


@dataclass(frozen=True)
class RigidPose:
    pos: np.ndarray
    quat_xyzw: np.ndarray


ROD_COLORS = np.asarray(
    [
        [0.95, 0.10, 0.08],
        [0.00, 0.62, 0.86],
        [0.20, 0.32, 0.96],
        [1.00, 0.54, 0.03],
        [0.10, 0.70, 0.24],
    ],
    dtype=np.float32,
)


def quat_from_yaw(yaw: float) -> np.ndarray:
    h = 0.5 * float(yaw)
    return np.asarray([0.0, 0.0, np.sin(h), np.cos(h)], dtype=np.float32)


def quat_identity() -> np.ndarray:
    return np.asarray([0.0, 0.0, 0.0, 1.0], dtype=np.float32)


def box_mesh(half_extents: tuple[float, float, float]) -> tuple[np.ndarray, np.ndarray]:
    hx, hy, hz = [float(v) for v in half_extents]
    verts = np.asarray(
        [
            [-hx, -hy, -hz], [hx, -hy, -hz], [hx, hy, -hz], [-hx, hy, -hz],
            [-hx, -hy, hz], [hx, -hy, hz], [hx, hy, hz], [-hx, hy, hz],
        ],
        dtype=np.float32,
    )
    faces = np.asarray(
        [
            [0, 1, 2], [0, 2, 3], [4, 6, 5], [4, 7, 6],
            [0, 4, 5], [0, 5, 1], [1, 5, 6], [1, 6, 2],
            [2, 6, 7], [2, 7, 3], [3, 7, 4], [3, 4, 0],
        ],
        dtype=np.int32,
    )
    return verts, faces


def rod_lines(cfg: dict, *, tighten: float = 0.0) -> np.ndarray:
    rcfg = cfg["rods"]
    count = int(rcfg.get("count", 5))
    n = int(rcfg.get("points", 64))
    length = float(rcfg.get("length", 0.7))
    end_z = float(rcfg.get("end_z", 0.135))
    sag = float(rcfg.get("sag", 0.027))
    y_offsets = list(rcfg.get("y_offsets", []))
    if len(y_offsets) < count:
        y_offsets = np.linspace(-0.04, 0.04, count).tolist()
    y_scale = (1.0 - float(tighten)) + float(tighten) * float(rcfg.get("tighten_y_scale", 0.62))
    xs = np.linspace(-0.5 * length, 0.5 * length, n, dtype=np.float32)
    u = (xs / max(length, 1.0e-6)) + 0.5
    z = end_z - sag * (4.0 * u * (1.0 - u))
    rods = np.zeros((count, n, 3), dtype=np.float32)
    for i in range(count):
        rods[i, :, 0] = xs
        rods[i, :, 1] = float(y_offsets[i]) * y_scale
        rods[i, :, 2] = z
    return rods


def sample_polyline(control: list[np.ndarray], n: int) -> np.ndarray:
    pts = [np.asarray(p, dtype=np.float32) for p in control]
    if len(pts) == 1:
        return np.repeat(pts[0][None, :], n, axis=0).astype(np.float32)
    lengths = np.asarray([np.linalg.norm(pts[i + 1] - pts[i]) for i in range(len(pts) - 1)], dtype=np.float32)
    total = float(lengths.sum())
    if total <= 1.0e-8:
        return np.repeat(pts[0][None, :], n, axis=0).astype(np.float32)
    samples = np.linspace(0.0, total, n, dtype=np.float32)
    out = np.zeros((n, 3), dtype=np.float32)
    accum = 0.0
    seg = 0
    for j, s in enumerate(samples):
        while seg < len(lengths) - 1 and s > accum + lengths[seg]:
            accum += float(lengths[seg])
            seg += 1
        local = 0.0 if lengths[seg] <= 1.0e-8 else (float(s) - accum) / float(lengths[seg])
        out[j] = (1.0 - local) * pts[seg] + local * pts[seg + 1]
    return out


def sample_smooth_polyline(control: list[np.ndarray], n: int, *, tension: float = 0.42) -> np.ndarray:
    pts = [np.asarray(p, dtype=np.float32) for p in control]
    if len(pts) <= 2:
        return sample_polyline(pts, n)

    # Cubic Hermite sampling keeps the important waypoints but rounds the
    # visually distracting hard corners in the storyboard path.
    lengths = np.asarray([np.linalg.norm(pts[i + 1] - pts[i]) for i in range(len(pts) - 1)], dtype=np.float32)
    total = float(lengths.sum())
    if total <= 1.0e-8:
        return np.repeat(pts[0][None, :], n, axis=0).astype(np.float32)

    smooth = float(np.clip(tension, 0.0, 1.0))
    tangents: list[np.ndarray] = []
    for i, p in enumerate(pts):
        if i == 0:
            tangent = pts[1] - p
        elif i == len(pts) - 1:
            tangent = p - pts[i - 1]
        else:
            tangent = 0.5 * (pts[i + 1] - pts[i - 1])
        tangents.append((smooth * tangent).astype(np.float32))

    samples = np.linspace(0.0, total, n, dtype=np.float32)
    out = np.zeros((n, 3), dtype=np.float32)
    accum = 0.0
    seg = 0
    for j, s in enumerate(samples):
        while seg < len(lengths) - 1 and s > accum + lengths[seg]:
            accum += float(lengths[seg])
            seg += 1
        seg_len = max(float(lengths[seg]), 1.0e-8)
        u = (float(s) - accum) / seg_len
        p0 = pts[seg]
        p1 = pts[seg + 1]
        m0 = tangents[seg]
        m1 = tangents[seg + 1]
        u2 = u * u
        u3 = u2 * u
        h00 = 2.0 * u3 - 3.0 * u2 + 1.0
        h10 = u3 - 2.0 * u2 + u
        h01 = -2.0 * u3 + 3.0 * u2
        h11 = u3 - u2
        out[j] = h00 * p0 + h10 * m0 + h01 * p1 + h11 * m1
    out[0] = pts[0]
    out[-1] = pts[-1]
    return sample_polyline([p for p in out], n).astype(np.float32)


def gripper_specs(cfg: dict) -> list[RigidSpec]:
    gc = cfg["grippers"]
    palm = tuple(float(v) for v in gc.get("palm_half_extents", [0.034, 0.014, 0.018]))
    finger = tuple(float(v) for v in gc.get("finger_half_extents", [0.006, 0.036, 0.008]))
    colors = {"a": (0.10, 0.34, 0.95), "b": (0.95, 0.18, 0.16)}
    specs: list[RigidSpec] = []
    for side in ("a", "b"):
        specs.append(RigidSpec(f"{side}_palm", palm, colors[side]))
        specs.append(RigidSpec(f"{side}_finger_left", finger, colors[side]))
        specs.append(RigidSpec(f"{side}_finger_right", finger, colors[side]))
    return specs


def scene_rigid_specs(cfg: dict) -> list[RigidSpec]:
    rcfg = cfg["rods"]
    zcfg = cfg["zip_tie"]
    block_he = tuple(float(v) for v in rcfg.get("block_half_extents", [0.045, 0.095, 0.070]))
    head_he = tuple(float(v) for v in zcfg.get("head_half_extents", [0.015, 0.020, 0.010]))
    specs = [
        RigidSpec("left_block", block_he, (0.18, 0.20, 0.23)),
        RigidSpec("right_block", block_he, (0.18, 0.20, 0.23)),
        RigidSpec("zip_head", head_he, tuple(float(v) for v in zcfg.get("color", [1.00, 0.76, 0.04]))),
    ]
    specs.extend(gripper_specs(cfg))
    return specs
