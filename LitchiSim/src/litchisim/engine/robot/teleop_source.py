"""Teleop trajectory source: read joint targets from the runner's inputs dict.

GenesisFrontend.read_inputs() publishes per-robot joint state. A
TeleopSource forwards that to the RobotAgent so the user can drive the
robot interactively in Genesis while our backend treats the resulting
pose as a kinematic boundary condition.

Lookup keys (set by GenesisFrontend):

    "<robot_id>/joint_q"   per-robot joint position (preferred, multi-robot)
    "robot_joint_targets"  legacy single-robot key (no id prefix)

If neither is published yet (e.g. before the first Genesis frame, or
when running with a non-Genesis frontend), the source returns the last
known q — or its `initial_q` / a zero vector if nothing has arrived yet.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .base import TrajectorySource


@dataclass
class TeleopSource(TrajectorySource):
    """Reads joint_q from the per-step inputs dict (live teleop or any
    frontend that publishes ``<robot_id>/joint_q``)."""

    n_dof: int
    robot_id: str | None = None
    initial_q: np.ndarray | None = None
    _last_q: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if self.n_dof <= 0:
            raise ValueError(f"TeleopSource: n_dof must be positive, got {self.n_dof}")
        if self.initial_q is not None:
            q0 = np.asarray(self.initial_q, dtype=np.float32).reshape(-1)
            if q0.shape[0] != self.n_dof:
                raise ValueError(
                    f"TeleopSource: initial_q length {q0.shape[0]} != n_dof {self.n_dof}")
            self._last_q = q0
        else:
            self._last_q = np.zeros(self.n_dof, dtype=np.float32)

    @property
    def n_joints(self) -> int:
        return self.n_dof

    def sample(self, t: float, inputs: dict[str, Any] | None = None) -> dict[str, np.ndarray]:
        if inputs:
            keys = []
            if self.robot_id is not None:
                keys.append(f"{self.robot_id}/joint_q")
            keys.append("robot_joint_targets")
            for k in keys:
                if k in inputs:
                    q = np.asarray(inputs[k], dtype=np.float32).reshape(-1)
                    if q.shape[0] == self.n_dof:
                        self._last_q = q
                    break
        return {"joint_q": self._last_q.astype(np.float32)}

    @classmethod
    def from_config(cls, cfg: dict) -> "TeleopSource":
        n_dof = cfg.get("n_dof") or cfg.get("n_joints")
        if n_dof is None:
            raise ValueError("teleop driver requires 'n_dof' (number of joints)")
        initial = cfg.get("initial_q")
        return cls(
            n_dof=int(n_dof),
            robot_id=cfg.get("robot_id"),
            initial_q=np.asarray(initial, dtype=np.float32) if initial is not None else None,
        )
