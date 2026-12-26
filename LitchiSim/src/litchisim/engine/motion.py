"""YAML keyframe motion: load + sample (pos, quat) at any time t."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml
from loguru import logger


def euler_deg_to_quat(euler_deg: np.ndarray) -> np.ndarray:
    """Intrinsic XYZ Euler (degrees) → quaternion ``xyzw``."""
    r = np.deg2rad(euler_deg) * 0.5
    cx, cy, cz = np.cos(r)
    sx, sy, sz = np.sin(r)
    return np.array(
        [
            sx * cy * cz - cx * sy * sz,
            cx * sy * cz + sx * cy * sz,
            cx * cy * sz - sx * sy * cz,
            cx * cy * cz + sx * sy * sz,
        ],
        dtype=np.float32,
    )


def _slerp(q0: np.ndarray, q1: np.ndarray, u: float) -> np.ndarray:
    if np.dot(q0, q1) < 0.0:
        q1 = -q1
    d = float(np.clip(np.dot(q0, q1), -1.0, 1.0))
    if d > 0.9995:
        q = q0 + u * (q1 - q0)
        return q / np.linalg.norm(q)
    theta = np.arccos(d)
    s = np.sin(theta)
    return (np.sin((1 - u) * theta) / s) * q0 + (np.sin(u * theta) / s) * q1


@dataclass
class Motion:
    """Time-parameterized rigid pose trajectory."""

    duration: float
    fps: int
    interpolation: str  # 'linear' | 'smooth' | 'cubic'
    times: np.ndarray  # (N,) float32
    positions: np.ndarray  # (N, 3) float32
    quats: np.ndarray  # (N, 4) float32, xyzw

    def sample(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        """Return (pos[3], quat[4]) at time t (clamped to keyframe range)."""
        t = float(np.clip(t, self.times[0], self.times[-1]))
        i = int(np.searchsorted(self.times, t, side="right") - 1)
        i = max(0, min(i, len(self.times) - 2))
        t0, t1 = self.times[i], self.times[i + 1]
        u = 0.0 if t1 == t0 else float((t - t0) / (t1 - t0))
        if self.interpolation == "cubic":
            # Cubic Hermite interpolation with centered, time-aware tangents.
            # Unlike per-segment smoothstep, this preserves velocity through
            # waypoints and therefore produces a genuinely continuous orbit.
            i0 = max(i - 1, 0)
            i3 = min(i + 2, len(self.times) - 1)
            tangent_1 = (self.positions[i + 1] - self.positions[i0]) / float(
                self.times[i + 1] - self.times[i0]
            )
            tangent_2 = (self.positions[i3] - self.positions[i]) / float(
                self.times[i3] - self.times[i]
            )
            u2 = u * u
            u3 = u2 * u
            segment_dt = float(t1 - t0)
            pos = (
                (2.0 * u3 - 3.0 * u2 + 1.0) * self.positions[i]
                + (u3 - 2.0 * u2 + u) * segment_dt * tangent_1
                + (-2.0 * u3 + 3.0 * u2) * self.positions[i + 1]
                + (u3 - u2) * segment_dt * tangent_2
            )
            quat = _slerp(self.quats[i], self.quats[i + 1], u)
            return pos.astype(np.float32), quat.astype(np.float32)
        if self.interpolation == "smooth":
            u = u * u * (3 - 2 * u)  # smoothstep easing
        pos = (1 - u) * self.positions[i] + u * self.positions[i + 1]
        quat = _slerp(self.quats[i], self.quats[i + 1], u)
        return pos.astype(np.float32), quat.astype(np.float32)


def load_motion(path: str | Path) -> Motion:
    """Load keyframe YAML. See demos/sph_*/motion/generate.py for samples."""
    path = Path(path)
    with open(path) as f:
        data = yaml.safe_load(f)

    kfs = data["keyframes"]
    times = np.array([kf["t"] for kf in kfs], dtype=np.float32)
    positions = np.array([kf["pos"] for kf in kfs], dtype=np.float32)
    quats = np.stack(
        [euler_deg_to_quat(np.array(kf.get("euler_deg", [0, 0, 0]))) for kf in kfs]
    )

    if not np.all(np.diff(times) > 0):
        raise ValueError(f"keyframes in {path} must have strictly increasing t")

    interpolation = str(data.get("interpolation", "linear"))
    if interpolation not in {"linear", "smooth", "cubic"}:
        raise ValueError(
            f"motion interpolation must be linear, smooth, or cubic, got "
            f"{interpolation!r} in {path}"
        )

    motion = Motion(
        duration=float(data.get("duration", times[-1])),
        fps=int(data.get("fps", 60)),
        interpolation=interpolation,
        times=times,
        positions=positions,
        quats=quats.astype(np.float32),
    )
    logger.info("loaded motion {} ({} keyframes, {:.2f}s)", path.name, len(kfs), motion.duration)
    return motion
