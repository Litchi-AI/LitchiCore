"""Tactile adapter for SPH particle-to-mesh boundary reactions."""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Iterable, Mapping

from ...engine.contact import ParticleBoundaryContactBatch
from ._field import TactileGridConfig
from .base import TactileSensorInput
from .mpm import MPMTactileSensor


@dataclass(frozen=True)
class _SPHBoundaryBody:
    name: str
    _body_index: int


class SPHTactileSensor(MPMTactileSensor):
    """Project SPH boundary reaction impulses through the common skin model.

    ``SPHSolver`` exposes one fixed-capacity contact slot per particle and a
    device-resident transform per mesh boundary. The adapter intentionally
    shares the particle contact rasterizer and elastomer response with MPM;
    only contact production differs.
    """

    solver_kind = "sph"

    def __init__(
        self,
        solver: Any,
        *,
        boundary_indices: Iterable[int] | None = None,
        sensor_names: Iterable[str] | None = None,
        grid_config: TactileGridConfig
        | Mapping[str, TactileGridConfig]
        | None = None,
    ) -> None:
        if not callable(getattr(solver, "collect_boundary_contacts", None)):
            raise TypeError(
                "SPH tactile solver must implement collect_boundary_contacts(state)"
            )
        if not hasattr(solver, "boundary_body_index") or not hasattr(
            solver, "boundary_q"
        ):
            raise TypeError(
                "SPH tactile solver must expose boundary_body_index and boundary_q"
            )

        available = int(solver.boundary_body_index.shape[0])
        indices = tuple(
            range(available) if boundary_indices is None else boundary_indices
        )
        if not indices:
            raise ValueError("SPH tactile sensor requires at least one boundary")
        if any(index < 0 or index >= available for index in indices):
            raise ValueError("SPH tactile boundary index is out of range")
        if sensor_names is None:
            boundaries = getattr(solver, "boundaries", ())
            names = tuple(
                str(boundaries[index].name)
                if index < len(boundaries)
                else f"boundary_{index}"
                for index in indices
            )
        else:
            names = tuple(str(name) for name in sensor_names)
            if len(names) != len(indices):
                raise ValueError(
                    "SPH tactile sensor_names must align with boundary_indices"
                )
        effectors = tuple(
            _SPHBoundaryBody(name=name, _body_index=index)
            for name, index in zip(names, indices, strict=True)
        )
        super().__init__(solver, effectors, grid_config=grid_config)

    @property
    def input_fields(self) -> tuple[str, ...]:
        return (
            "solver.boundary_q",
            "solver.boundary_body_index",
            "solver.collect_boundary_contacts(state)",
        )

    def _boundary_state(self, state: Any | None) -> Any:
        if state is not None and getattr(state, "body_q", None) is not None:
            return state
        return SimpleNamespace(body_q=self.solver.boundary_q)

    def update(self, state: Any | None = None, dt: float | None = None) -> None:
        """Sample the last SPH step, defaulting to the solver's public ``dt``."""

        sample_dt = self.solver.dt if dt is None else dt
        boundary_state = self._boundary_state(state)
        self.begin_frame()
        self.accumulate(boundary_state)
        self.end_frame(sample_dt, boundary_state)

    def update_sample(self, sample: TactileSensorInput) -> None:
        boundary_state = self._boundary_state(sample.state)
        if sample.contacts is None:
            self.update(boundary_state, sample.dt)
            return
        if not isinstance(sample.contacts, ParticleBoundaryContactBatch):
            raise TypeError(
                "SPH tactile contacts must be ParticleBoundaryContactBatch"
            )
        self.begin_frame()
        self.accumulate_contacts(sample.contacts, boundary_state)
        self.end_frame(sample.dt, boundary_state)


__all__ = ["SPHTactileSensor"]
