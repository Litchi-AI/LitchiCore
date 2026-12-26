"""TrajectorySource ABC + RobotSpec dataclass + RobotAgent."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np


class TrajectorySource(ABC):
    """Produces robot pose data at time t. Stateless w.r.t. the consumer.

    Concrete sources differ in *where* the data comes from (keyframes, CSV
    file, live teleop). The contract is the same: given a time t and the
    runner's per-step `inputs` dict, return a sample dict that contains at
    least `joint_q` (1-D float32 array, length == n_joints).
    """

    @property
    @abstractmethod
    def n_joints(self) -> int:
        """Number of joint DoFs the source produces."""

    def duration(self) -> float:
        """Trajectory length in seconds. inf for unbounded sources (teleop)."""
        return float("inf")

    @abstractmethod
    def sample(self, t: float, inputs: dict[str, Any] | None = None) -> dict[str, np.ndarray]:
        """Return at minimum ``{'joint_q': (n_joints,) float32}``.

        Implementations may include ``ee_pos`` (3,) and ``ee_quat`` (4,) xyzw.
        """


@dataclass
class RobotSpec:
    """Static description of a robot in the scene."""

    id: str
    mjcf: str
    ee_link: str | None = None
    base_pose: tuple[float, float, float] = (0.0, 0.0, 0.0)
    initial_q: np.ndarray | None = None    # optional pose at t=0


def resolve_mjcf_path(path: str) -> str:
    """Resolve a Genesis-style relative MJCF path (e.g. ``xml/franka_emika_panda/panda.xml``)
    against the bundled `genesis-world` asset directory if it doesn't exist locally.

    Absolute paths and existing relative paths are returned unchanged.
    """
    from pathlib import Path
    p = Path(path)
    if p.is_absolute() or p.exists():
        return str(p)
    try:
        import genesis as gs
        bundle = Path(gs.__file__).parent / "assets"
        candidate = bundle / path
        if candidate.exists():
            return str(candidate)
    except ImportError:
        pass
    return str(p)             # let downstream raise its own FileNotFoundError


class RobotAgent:
    """Drives one robot from a TrajectorySource.

    Lifecycle in a demo's build()::

        register(fe):  fe.add_robot(spec.id, spec.mjcf, ee_link=...)
        step(t, inp):  agent.step(t, inp)        # samples source, caches q
        snapshot(fe):  agent.write_to(fe)        # broadcasts q to frontend
    """

    def __init__(self, spec: RobotSpec, source: TrajectorySource):
        if source.n_joints <= 0:
            raise ValueError(f"source for robot {spec.id!r} has n_joints=0")
        self.spec = spec
        self.source = source
        self._latest_q: np.ndarray | None = None
        self._latest_extras: dict[str, np.ndarray] = {}

    def step(self, t: float, inputs: dict[str, Any] | None = None) -> None:
        sample = self.source.sample(t, inputs)
        if "joint_q" not in sample:
            raise KeyError(
                f"trajectory source for robot {self.spec.id!r} returned no 'joint_q'")
        q = np.asarray(sample["joint_q"], dtype=np.float32).reshape(-1)
        if q.shape[0] != self.source.n_joints:
            raise ValueError(
                f"robot {self.spec.id!r}: source returned joint_q of length "
                f"{q.shape[0]}, expected {self.source.n_joints}")
        self._latest_q = q
        self._latest_extras = {k: np.asarray(v, dtype=np.float32)
                               for k, v in sample.items() if k != "joint_q"}

    def write_to(self, fe) -> None:
        if self._latest_q is None:
            return
        fe.update_joint_q(self.spec.id, self._latest_q)

    @property
    def joint_q(self) -> np.ndarray | None:
        return self._latest_q


# ─── YAML → agents ───────────────────────────────────────────────────────────


def build_robot_agents(cfg: dict) -> tuple[list[RobotSpec], list[RobotAgent]]:
    """Parse the top-level ``robots:`` block from a demo YAML and return
    parallel lists of (specs, agents).

    Schema::

        robots:
          - id: panda
            mjcf: xml/franka_emika_panda/panda.xml
            ee_link: hand
            base_pose: [0, 0, 0]
            driver:
              type: csv | keyframe | teleop
              # ... type-specific keys; see each source's from_config()

    Demos call this from build() and integrate the returned agents into
    their own register/step/snapshot closures.
    """
    entries = cfg.get("robots", []) or []
    specs: list[RobotSpec] = []
    agents: list[RobotAgent] = []

    for entry in entries:
        spec = RobotSpec(
            id=str(entry["id"]),
            mjcf=str(entry["mjcf"]),
            ee_link=entry.get("ee_link"),
            base_pose=tuple(entry.get("base_pose", (0.0, 0.0, 0.0))),
        )
        driver = entry.get("driver") or {}
        source = _build_source(driver, robot_id=spec.id)
        agents.append(RobotAgent(spec, source))
        specs.append(spec)

    return specs, agents


def _build_source(driver_cfg: dict, *, robot_id: str) -> TrajectorySource:
    """Dispatch on driver.type. Lazy imports keep the module graph minimal."""
    kind = driver_cfg.get("type")
    if kind == "csv":
        from .csv_source import CsvSource
        return CsvSource.from_config(driver_cfg)
    if kind == "keyframe":
        from .keyframe_source import KeyframeSource
        return KeyframeSource.from_config(driver_cfg)
    if kind == "teleop":
        from .teleop_source import TeleopSource
        return TeleopSource.from_config(driver_cfg)
    if kind == "effector_follow":
        from .effector_follow_source import EffectorFollowSource
        return EffectorFollowSource.from_config(driver_cfg)
    raise ValueError(
        f"robot {robot_id!r}: unknown driver.type {kind!r} "
        f"(expected one of: csv, keyframe, teleop, effector_follow)")
