"""Contact sensor contracts and Newton adapter."""

from __future__ import annotations

from abc import abstractmethod
from dataclasses import dataclass
from typing import Any

from ..base import SensorBase, SensorSpec


@dataclass(frozen=True)
class ContactSensorInput:
    state: Any
    contacts: Any
    observables: Any


class ContactSensorBase(SensorBase):
    @abstractmethod
    def update(
        self,
        state: Any,
        contacts: Any,
        *,
        observables: Any,
    ) -> None:
        """Consume an explicit contact manifold and resolved forces."""

    def sample(self, sample: ContactSensorInput) -> None:
        self.update(sample.state, sample.contacts, observables=sample.observables)


class NewtonContactSensor(ContactSensorBase):
    """Measure mesh--mesh contact forces through Newton ``SensorContact``.

    The public attributes mirror Newton's sensor and remain Warp arrays on the
    model device.  In particular, ``total_force`` and ``force_matrix`` contain
    world-frame forces in newtons.

    Contact forces come from Newton 1.7 solver-owned observables allocated
    against the same Contacts instance used for stepping.
    """

    def __init__(
        self,
        model: Any,
        *,
        sensing_bodies: str | list[str] | list[int] | None = None,
        sensing_shapes: str | list[str] | list[int] | None = None,
        counterpart_bodies: str | list[str] | list[int] | None = None,
        counterpart_shapes: str | list[str] | list[int] | None = None,
        measure_total: bool = True,
        verbose: bool | None = None,
        _sensor_cls: type | None = None,
    ) -> None:
        if _sensor_cls is None:
            from newton.sensors import SensorContact

            _sensor_cls = SensorContact

        kwargs: dict[str, Any] = {
            "sensing_bodies": sensing_bodies, "sensing_shapes": sensing_shapes,
            "counterpart_bodies": counterpart_bodies,
            "counterpart_shapes": counterpart_shapes,
            "measure_total": measure_total, "verbose": verbose,
        }
        self.model = model
        self.native_sensor = _sensor_cls(
            model, **{name: value for name, value in kwargs.items() if value is not None}
        )

    @property
    def spec(self) -> SensorSpec:
        return SensorSpec(
            sensor_type="contact",
            adapter="newton_explicit_contact_force",
            input_fields=(
                "state.body_q",
                "contacts contact manifold",
                "solver observables.contact_f",
            ),
            output_fields=(
                "total_force_N",
                "force_matrix_N",
                "friction_force_N",
                "contact_position",
            ),
            differentiable=False,
        )

    @property
    def device(self):
        return self.native_sensor.device

    @property
    def total_force(self):
        return self.native_sensor.total_force

    @property
    def force_matrix(self):
        return self.native_sensor.force_matrix

    @property
    def total_force_friction(self):
        return self.native_sensor.total_force_friction

    @property
    def force_matrix_friction(self):
        return self.native_sensor.force_matrix_friction

    @property
    def position_matrix(self):
        """Force-weighted contact positions, when provided by Newton."""
        return getattr(self.native_sensor, "position_matrix", None)

    @property
    def sensing_transforms(self):
        return self.native_sensor.sensing_transforms

    @property
    def sensing_indices(self) -> list[int]:
        return list(self.native_sensor.sensing_indices)

    @property
    def sensing_type(self) -> str:
        return str(self.native_sensor.sensing_type)

    @property
    def solver_observable_kinds(self):
        return self.native_sensor.solver_observable_kinds

    @property
    def counterpart_indices(self) -> list[list[int]]:
        return self.native_sensor.counterpart_indices

    @property
    def counterpart_type(self) -> str | None:
        return self.native_sensor.counterpart_type

    def update(self, state: Any, contacts: Any, *, observables: Any) -> None:
        """Read forces produced by the preceding step using the same contacts.

        Allocate ``solver.observables(self.solver_observable_kinds,
        contacts=contacts)`` once and pass it to both ``solver.step()`` and here.
        """
        self.native_sensor.update(state, contacts, observables=observables)
