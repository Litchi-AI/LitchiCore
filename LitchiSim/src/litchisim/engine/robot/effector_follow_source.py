"""TrajectorySource that IK-follows another effector's pose.

The active arm publishes joint_q each step; the passive effector (rolling
pin / cup / shaker / cube / bolt) provides the target pose via the runner's
inputs dict. Demos write the target pose under a configurable key in their
`step()` (or earlier) before the runner calls `RobotAgent.step()`.

Convention: target = numpy float32 of shape (7,) = [pos[3], quat[4]] with
quat in xyzw. Pose must already be in Newton's Z-up frame — Y-up demos
should swap before publishing.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .base import TrajectorySource
from .ik_solver import NewtonIKSolver


@dataclass
class EffectorFollowSource(TrajectorySource):
    """Reads ``inputs[target_key]`` each step and IK-solves to joint_q.

    The published target is in the demo's backend frame. If ``view_up == "y"``,
    we swap pos[1]↔pos[2] before passing to IK (which works in Newton's
    Z-up frame). Quat swap under axis reflection is non-trivial — for Y-up
    demos we drop the quat target and rely on position-only IK (set
    ``rotation_weight: 0`` in the YAML).

    Falls back to the previous joint_q if the target hasn't been published
    yet (e.g. before the first demo step writes inputs).
    """

    ik: NewtonIKSolver
    target_key: str
    initial_q: np.ndarray | None = None
    view_up: str = "z"
    _last_target: np.ndarray | None = field(init=False, default=None, repr=False)

    def __post_init__(self) -> None:
        if self.view_up not in {"y", "z"}:
            raise ValueError(f"view_up must be 'y' or 'z', got {self.view_up!r}")
        if self.initial_q is not None:
            self.ik.set_joint_q(np.asarray(self.initial_q, dtype=np.float32))

    @property
    def n_joints(self) -> int:
        return self.ik.n_coords

    def sample(self, t: float, inputs: dict[str, Any] | None = None) -> dict[str, np.ndarray]:
        target = inputs.get(self.target_key) if inputs else None
        if target is not None:
            arr = np.asarray(target, dtype=np.float32).reshape(-1)
            pos = arr[:3].copy()
            quat = arr[3:7].copy() if arr.shape[0] >= 7 else None
            if self.view_up == "y":
                pos = np.array([pos[0], pos[2], pos[1]], dtype=np.float32)
                quat = None         # see class docstring on quat under Y↔Z swap
            if quat is not None:
                self.ik.solve(pos, quat)
            else:
                self.ik.solve(pos)
            self._last_target = arr
        return {"joint_q": self.ik.joint_q}

    @classmethod
    def from_config(cls, cfg: dict) -> "EffectorFollowSource":
        mjcf = cfg.get("mjcf")
        if not mjcf:
            raise ValueError("effector_follow driver requires 'mjcf'")
        ee_link = cfg.get("ee_link")
        if not ee_link:
            raise ValueError("effector_follow driver requires 'ee_link'")
        view_up = str(cfg.get("view_up", "z"))
        ik = NewtonIKSolver(
            mjcf_path=Path(mjcf),
            ee_link=str(ee_link),
            base_pose=tuple(cfg.get("base_pose", (0.0, 0.0, 0.0))),
            view_up=view_up,
            n_iters=int(cfg.get("n_iters", 80)),
            n_seeds=int(cfg.get("n_seeds", 8)),
            position_weight=float(cfg.get("position_weight", 1.0)),
            rotation_weight=float(cfg.get("rotation_weight", 0.3)),
            joint_limit_weight=float(cfg.get("joint_limit_weight", 0.1)),
        )
        initial_q = cfg.get("initial_q")
        return cls(
            ik=ik,
            target_key=str(cfg.get("target_key", "target/pose")),
            view_up=view_up,
            initial_q=np.asarray(initial_q, dtype=np.float32) if initial_q else None,
        )
