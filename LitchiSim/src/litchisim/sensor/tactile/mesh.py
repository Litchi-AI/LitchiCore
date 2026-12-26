"""Tactile adapter for explicit Newton mesh/rigid contacts."""

from __future__ import annotations

from ._field import _MeshTactileFieldBackend
from .base import TactileSensorBase, TactileSensorInput


class MeshTactileSensor(_MeshTactileFieldBackend, TactileSensorBase):
    """Dense tactile sensor backed by explicit mesh contact points and forces."""

    solver_kind = "mesh"

    @property
    def input_fields(self) -> tuple[str, ...]:
        return (
            "state.body_q",
            "contacts.rigid_contact_shape0/shape1",
            "contacts.rigid_contact_point0/point1",
            "solver observables.contact_f",
        )

    def update_sample(self, sample: TactileSensorInput) -> None:
        if sample.contacts is None:
            raise ValueError("mesh tactile input requires explicit contacts")
        if sample.solver is not None and sample.observables is None:
            try:
                sample.solver.update_contacts(sample.contacts, sample.state)
            except NotImplementedError as exc:
                raise ValueError(
                    "the selected solver exposes a contact manifold but does "
                    "not expose per-contact forces required by mesh tactile "
                    "sensing"
                ) from exc
        self.update(sample.state, sample.contacts, sample.dt, observables=sample.observables)

    def update_from_solver(
        self,
        state,
        contacts,
        solver,
        dt: float,
        *, observables=None,
    ) -> None:
        """Refresh solver forces and sample through the normalized interface."""

        self.update_sample(
            TactileSensorInput(
                state=state,
                contacts=contacts,
                solver=solver,
                dt=dt,
                observables=observables,
            )
        )


# Existing scenes use this name. Keep it as an exact alias so type checks and
# serialized class paths do not introduce a second behavior.
RigidTactileSensor = MeshTactileSensor


__all__ = ["MeshTactileSensor", "RigidTactileSensor"]
