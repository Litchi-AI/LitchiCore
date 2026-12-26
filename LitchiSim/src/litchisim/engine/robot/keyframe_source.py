"""Keyframe-driven joint trajectory source.

Per-joint scalar keyframes with linear or smoothstep easing. This is the
multi-joint generalization of `engine.motion.Motion` (which carries a single
rigid pose). Useful for hand-keying robot poses in YAML for testing.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .base import TrajectorySource


@dataclass
class KeyframeSource(TrajectorySource):
    """Per-joint keyframe interpolation.

    YAML config schema::

        driver:
          type: keyframe
          interpolation: linear | smooth     # default linear
          joints: [j0, j1, j2, j3, j4, j5, j6]   # optional, for documentation
          keyframes:
            - {t: 0.0, q: [0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785]}
            - {t: 2.0, q: [0.5,  0.0,   0.0, -1.500, 0.0, 1.300, 0.785]}
    """

    times: np.ndarray            # (K,) float32, strictly increasing
    qs: np.ndarray               # (K, n_joints) float32
    interpolation: str = "linear"
    joint_names: list[str] | None = None

    def __post_init__(self) -> None:
        self.times = np.asarray(self.times, dtype=np.float32).reshape(-1)
        self.qs = np.asarray(self.qs, dtype=np.float32)
        if self.qs.ndim != 2 or self.qs.shape[0] != self.times.shape[0]:
            raise ValueError(
                f"KeyframeSource: qs shape {self.qs.shape} incompatible with "
                f"times shape {self.times.shape}")
        if self.times.shape[0] < 2:
            raise ValueError("KeyframeSource requires at least 2 keyframes")
        if not np.all(np.diff(self.times) > 0):
            raise ValueError("KeyframeSource: times must be strictly increasing")
        if self.interpolation not in {"linear", "smooth"}:
            raise ValueError(
                f"KeyframeSource: interpolation must be 'linear' or 'smooth', "
                f"got {self.interpolation!r}")

    @property
    def n_joints(self) -> int:
        return int(self.qs.shape[1])

    def duration(self) -> float:
        return float(self.times[-1] - self.times[0])

    def sample(self, t: float, inputs: dict[str, Any] | None = None) -> dict[str, np.ndarray]:
        t = float(np.clip(t, self.times[0], self.times[-1]))
        i = int(np.searchsorted(self.times, t, side="right") - 1)
        i = max(0, min(i, self.times.shape[0] - 2))
        t0, t1 = self.times[i], self.times[i + 1]
        u = 0.0 if t1 == t0 else (t - t0) / (t1 - t0)
        if self.interpolation == "smooth":
            u = u * u * (3 - 2 * u)
        q = (1 - u) * self.qs[i] + u * self.qs[i + 1]
        return {"joint_q": q.astype(np.float32)}

    @classmethod
    def from_config(cls, cfg: dict) -> "KeyframeSource":
        kfs = cfg.get("keyframes")
        if not kfs:
            raise ValueError("keyframe driver requires non-empty 'keyframes' list")
        times = np.asarray([kf["t"] for kf in kfs], dtype=np.float32)
        qs = np.asarray([kf["q"] for kf in kfs], dtype=np.float32)
        return cls(
            times=times,
            qs=qs,
            interpolation=str(cfg.get("interpolation", "linear")),
            joint_names=cfg.get("joints"),
        )
