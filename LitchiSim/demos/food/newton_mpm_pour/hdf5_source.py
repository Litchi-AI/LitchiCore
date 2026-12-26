"""HDF5-driven joint trajectory source.

Reads ``joint_state/position`` (shape N×14) from a robotwin-format HDF5 file:
  cols 0-6  → left arm  (Fr3 joints 1-7)
  cols 7-13 → right arm (Fr3 joints 1-7)

Expands to the 56-DOF Newton layout used by newton_mpm_pour:
  [0:7]   left arm   [7:28]  left hand (zeroed)
  [28:35] right arm  [35:56] right hand (zeroed)

The HDF5 file carries no timestamps; equidistant frames are assumed at
``sample_dt`` seconds (default 1/30 s).  Times outside the recorded range
are clamped to the first / last frame.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from loguru import logger

from litchisim.engine.robot.base import TrajectorySource

# Newton 56-DOF layout slices
_N56_LA = slice(0,   7)   # left arm
_N56_RA = slice(28, 35)   # right arm


@dataclass
class Hdf5Source(TrajectorySource):
    """Time-indexed joint trajectory loaded from a robotwin HDF5 file."""

    times: np.ndarray          # (N,) float32, equidistant
    qs: np.ndarray             # (N, 56) float32, Newton 56-DOF layout
    source_path: str = "<inline>"

    def __post_init__(self) -> None:
        self.times = np.asarray(self.times, dtype=np.float32).reshape(-1)
        self.qs    = np.asarray(self.qs,    dtype=np.float32)
        if self.qs.shape != (self.times.shape[0], 56):
            raise ValueError(
                f"Hdf5Source: qs shape {self.qs.shape} expected "
                f"({self.times.shape[0]}, 56)")
        if self.times.shape[0] < 2:
            raise ValueError(
                f"Hdf5Source: need at least 2 frames, got {self.times.shape[0]}")

    @property
    def n_joints(self) -> int:
        return 56

    def duration(self) -> float:
        return float(self.times[-1] - self.times[0])

    def sample(self, t: float, inputs: dict[str, Any] | None = None) -> dict[str, np.ndarray]:
        t = float(np.clip(t, self.times[0], self.times[-1]))
        i = int(np.searchsorted(self.times, t, side="right") - 1)
        i = max(0, min(i, self.times.shape[0] - 2))
        t0, t1 = self.times[i], self.times[i + 1]
        u = 0.0 if t1 == t0 else (t - t0) / (t1 - t0)
        q = (1.0 - u) * self.qs[i] + u * self.qs[i + 1]
        return {"joint_q": q.astype(np.float32)}

    # ─── factories ───────────────────────────────────────────────────────────

    @classmethod
    def from_file(cls, path: str | Path, *, sample_dt: float = 1.0 / 30.0) -> "Hdf5Source":
        import h5py
        path = Path(path)
        with h5py.File(path, "r") as f:
            positions = f["joint_state/position"][:]   # (N, 14)

        if positions.ndim != 2 or positions.shape[1] != 14:
            raise ValueError(
                f"Hdf5Source: expected joint_state/position shape (N, 14), "
                f"got {positions.shape} (file: {path})")

        n = positions.shape[0]
        times = np.arange(n, dtype=np.float32) * float(sample_dt)

        qs = np.zeros((n, 56), dtype=np.float32)
        qs[:, _N56_LA] = positions[:, 0:7].astype(np.float32)
        qs[:, _N56_RA] = positions[:, 7:14].astype(np.float32)

        src = cls(times=times, qs=qs, source_path=str(path))
        logger.info(
            "Hdf5Source: loaded {} ({} frames, {:.2f}s @ {:.4f}s/frame)",
            path.name, n, src.duration(), sample_dt,
        )
        return src

    @classmethod
    def from_config(cls, cfg: dict) -> "Hdf5Source":
        path = cfg.get("path")
        if not path:
            raise ValueError("hdf5_trajectory requires 'path'")
        return cls.from_file(path, sample_dt=float(cfg.get("sample_dt", 1.0 / 30.0)))
