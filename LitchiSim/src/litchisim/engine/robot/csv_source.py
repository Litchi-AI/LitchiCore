"""CSV-driven joint trajectory source.

Reads a CSV with a `time` column and one column per joint, then linearly
interpolates joint positions at any sample time. Pure stdlib + numpy — no
pandas dependency.

Canonical CSV schema::

    time,joint_0,joint_1,joint_2,joint_3,joint_4,joint_5,joint_6
    0.000,0.0,-0.785,0.0,-2.356,0.0,1.571,0.785
    0.010,0.001,-0.783,...

Times must be strictly increasing. Sample times outside the range are
clamped to the first / last frame (no extrapolation).
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from loguru import logger

from .base import TrajectorySource


@dataclass
class CsvSource(TrajectorySource):
    """Time-indexed joint trajectory loaded from a CSV file."""

    times: np.ndarray              # (N,) float32, strictly increasing
    qs: np.ndarray                 # (N, n_joints) float32
    joint_names: list[str]
    source_path: str = "<inline>"

    def __post_init__(self) -> None:
        self.times = np.asarray(self.times, dtype=np.float32).reshape(-1)
        self.qs = np.asarray(self.qs, dtype=np.float32)
        if self.qs.ndim != 2 or self.qs.shape[0] != self.times.shape[0]:
            raise ValueError(
                f"CsvSource: qs shape {self.qs.shape} incompatible with "
                f"times shape {self.times.shape}")
        if self.times.shape[0] < 2:
            raise ValueError(
                f"CsvSource: need at least 2 rows, got {self.times.shape[0]} "
                f"(file: {self.source_path})")
        if not np.all(np.diff(self.times) > 0):
            raise ValueError(
                f"CsvSource: times must be strictly increasing (file: {self.source_path})")
        if len(self.joint_names) != self.qs.shape[1]:
            raise ValueError(
                f"CsvSource: {len(self.joint_names)} joint names but qs has "
                f"{self.qs.shape[1]} columns (file: {self.source_path})")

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
        q = (1 - u) * self.qs[i] + u * self.qs[i + 1]
        return {"joint_q": q.astype(np.float32)}

    # ─── factories ───────────────────────────────────────────────────────────

    @classmethod
    def from_file(
        cls,
        path: str | Path,
        *,
        time_column: str = "time",
        joint_columns: list[str] | None = None,
    ) -> "CsvSource":
        """Load a CSV. ``joint_columns`` may be None → infer all non-time cols."""
        path = Path(path)
        with open(path, newline="") as f:
            reader = csv.reader(f)
            header = next(reader, None)
            if not header:
                raise ValueError(f"CsvSource: empty file {path}")
            header = [h.strip() for h in header]
            if time_column not in header:
                raise ValueError(
                    f"CsvSource: time column {time_column!r} not in header "
                    f"{header} (file: {path})")
            t_idx = header.index(time_column)

            if joint_columns is None:
                joint_columns = [h for h in header if h != time_column]
            missing = [c for c in joint_columns if c not in header]
            if missing:
                raise ValueError(
                    f"CsvSource: joint columns {missing} not in header "
                    f"{header} (file: {path})")
            j_idx = [header.index(c) for c in joint_columns]

            times: list[float] = []
            qs: list[list[float]] = []
            for row_no, row in enumerate(reader, start=2):
                if not row or all(not c.strip() for c in row):
                    continue   # skip blank lines
                try:
                    times.append(float(row[t_idx]))
                    qs.append([float(row[i]) for i in j_idx])
                except (ValueError, IndexError) as exc:
                    raise ValueError(
                        f"CsvSource: parse error at {path}:{row_no}: {exc}") from exc

        source = cls(
            times=np.asarray(times, dtype=np.float32),
            qs=np.asarray(qs, dtype=np.float32),
            joint_names=list(joint_columns),
            source_path=str(path),
        )
        logger.info(
            "CsvSource: loaded {} ({} rows × {} joints, {:.2f}s)",
            path.name, source.times.shape[0], source.n_joints, source.duration(),
        )
        return source

    @classmethod
    def from_config(cls, cfg: dict) -> "CsvSource":
        path = cfg.get("path")
        if not path:
            raise ValueError("csv driver requires 'path'")
        return cls.from_file(
            path,
            time_column=cfg.get("time_column", "time"),
            joint_columns=cfg.get("joint_columns"),
        )
