"""Isothermal ideal-gas state and reduced membrane pressure/volume laws."""

from __future__ import annotations

from dataclasses import dataclass
import math

IDEAL_GAS_CONSTANT_J_MOL_K = 8.31446261815324


def _positive_finite(value: float, name: str) -> float:
    result = float(value)
    if not math.isfinite(result) or result <= 0.0:
        raise ValueError(f"{name} must be positive and finite")
    return result


class PneumaticChamber:
    """Isothermal, spatially lumped ideal-gas chamber.

    Positive ``standard_volume_flow_m3_s`` adds the amount of ambient gas
    occupying that volume at ambient pressure. Chamber volume may be supplied
    by any solver, so deformable surfaces can couple back into pressure through
    the ideal-gas law without making this class solver-specific.
    """

    def __init__(
        self,
        *,
        volume_m3: float,
        ambient_pressure_pa: float = 101_325.0,
        temperature_k: float = 293.15,
        initial_pressure_pa: float | None = None,
    ) -> None:
        self._volume_m3 = _positive_finite(volume_m3, "chamber volume")
        self._ambient_pressure_pa = _positive_finite(
            ambient_pressure_pa, "ambient pressure"
        )
        self._temperature_k = _positive_finite(temperature_k, "gas temperature")
        pressure = (
            self._ambient_pressure_pa
            if initial_pressure_pa is None
            else _positive_finite(initial_pressure_pa, "initial pressure")
        )
        self._gas_amount_mol = (
            pressure
            * self._volume_m3
            / (IDEAL_GAS_CONSTANT_J_MOL_K * self._temperature_k)
        )

    @property
    def ambient_pressure_pa(self) -> float:
        return self._ambient_pressure_pa

    @property
    def temperature_k(self) -> float:
        return self._temperature_k

    @property
    def volume_m3(self) -> float:
        return self._volume_m3

    @property
    def gas_amount_mol(self) -> float:
        return self._gas_amount_mol

    @property
    def pressure_pa(self) -> float:
        return (
            self._gas_amount_mol
            * IDEAL_GAS_CONSTANT_J_MOL_K
            * self._temperature_k
            / self._volume_m3
        )

    def set_volume(self, volume_m3: float) -> None:
        """Change chamber volume while conserving gas amount."""

        self._volume_m3 = _positive_finite(volume_m3, "chamber volume")

    def set_pressure(self, pressure_pa: float) -> None:
        """Set pressure by changing gas amount at the current volume."""

        pressure = _positive_finite(pressure_pa, "chamber pressure")
        self._gas_amount_mol = (
            pressure
            * self._volume_m3
            / (IDEAL_GAS_CONSTANT_J_MOL_K * self._temperature_k)
        )

    def step(
        self,
        dt: float,
        *,
        volume_m3: float | None = None,
        standard_volume_flow_m3_s: float = 0.0,
        equalization_time_constant_s: float | None = None,
    ) -> None:
        """Advance flow, leakage, and an optional externally supplied volume."""

        step_dt = _positive_finite(dt, "pneumatic dt")
        if volume_m3 is not None:
            self.set_volume(volume_m3)
        flow = float(standard_volume_flow_m3_s)
        if not math.isfinite(flow):
            raise ValueError("standard volume flow must be finite")
        updated_amount = self._gas_amount_mol + (
            self._ambient_pressure_pa
            * flow
            * step_dt
            / (IDEAL_GAS_CONSTANT_J_MOL_K * self._temperature_k)
        )
        if updated_amount <= 0.0:
            raise ValueError("outflow removed all gas from the pneumatic chamber")
        self._gas_amount_mol = updated_amount

        if equalization_time_constant_s is not None:
            tau = _positive_finite(
                equalization_time_constant_s, "pressure equalization time constant"
            )
            ambient_amount = (
                self._ambient_pressure_pa
                * self._volume_m3
                / (IDEAL_GAS_CONSTANT_J_MOL_K * self._temperature_k)
            )
            retention = math.exp(-step_dt / tau)
            self._gas_amount_mol = ambient_amount + retention * (
                self._gas_amount_mol - ambient_amount
            )


class GasSlitLeak:
    """Ideal-gas flow through parallel rectangular slits, at chamber temperature.

    The isothermal Poiseuille rate uses the difference of squared absolute
    pressures. An isentropic orifice bound limits the same total open area,
    including choking. The minimum is a reduced flow model, not a resolved
    transition or CFD solution. Flow is signed from A to B and expressed as
    ambient volume at ``temperature_k``, matching ``PneumaticChamber.step``.

    The choking relation follows NASA Glenn's Mass Flow Rate Equations:
    https://www1.grc.nasa.gov/beginners-guide-to-aeronautics/mass-flow-rate-equations/
    """

    def __init__(
        self,
        *,
        apertures_m,
        width_m: float,
        length_m: float,
        viscosity_pa_s: float,
        ambient_pressure_pa: float = 101_325.0,
        temperature_k: float = 293.15,
        specific_gas_constant_j_kg_k: float = 287.05,
        heat_capacity_ratio: float = 1.4,
        discharge_coefficient: float = 0.62,
    ) -> None:
        apertures = tuple(float(h) for h in apertures_m)
        if not apertures or any(not math.isfinite(h) or h < 0 for h in apertures):
            raise ValueError("slit apertures must be a nonempty finite nonnegative sequence")
        width = _positive_finite(width_m, "slit width")
        length = _positive_finite(length_m, "slit length")
        viscosity = _positive_finite(viscosity_pa_s, "gas viscosity")
        ambient = _positive_finite(ambient_pressure_pa, "ambient pressure")
        temperature = _positive_finite(temperature_k, "gas temperature")
        gas_constant = _positive_finite(specific_gas_constant_j_kg_k, "specific gas constant")
        gamma = _positive_finite(heat_capacity_ratio, "heat capacity ratio")
        coefficient = _positive_finite(discharge_coefficient, "discharge coefficient")
        if gamma <= 1 or coefficient > 1:
            raise ValueError("heat capacity ratio must exceed one and discharge coefficient must not exceed one")
        self.area_m2 = width * sum(apertures)
        self._slit_factor = width * sum(h**3 for h in apertures) / (24 * viscosity * length * ambient)
        self._gamma = gamma
        self._coefficient = coefficient
        self._specific_rt = gas_constant * temperature
        self._ambient_density = ambient / self._specific_rt
        self._critical_ratio = (2 / (gamma + 1)) ** (gamma / (gamma - 1))

    def standard_volume_flow_m3_s(self, pressure_a_pa: float, pressure_b_pa: float) -> float:
        """Return ambient-volume flow; zero area and equal pressures close a path."""
        a = _positive_finite(pressure_a_pa, "pressure A")
        b = _positive_finite(pressure_b_pa, "pressure B")
        if self.area_m2 == 0 or a == b:
            return 0.0
        high, low = max(a, b), min(a, b)
        ratio = low / high
        gamma = self._gamma
        if ratio <= self._critical_ratio:
            flux = high * math.sqrt(gamma / self._specific_rt) * (2 / (gamma + 1)) ** ((gamma + 1) / (2 * (gamma - 1)))
        else:
            expansion = ratio ** (2 / gamma) - ratio ** ((gamma + 1) / gamma)
            flux = high * math.sqrt(max(0., 2 * gamma * expansion / (self._specific_rt * (gamma - 1))))
        orifice = self._coefficient * self.area_m2 * flux / self._ambient_density
        slit = self._slit_factor * (high - low) * (high + low)
        return math.copysign(min(slit, orifice), a - b)


@dataclass(frozen=True, slots=True)
class IsotropicMembraneCompliance:
    """Reduced-order elastic membrane pressure--volume relation.

    The scalar stretch is the cube root of the volume ratio. Linear and cubic
    terms provide a monotonic elastic pressure law suitable for a balloon-like
    closed membrane without prescribing an inflation timeline.
    """

    reference_volume_m3: float
    linear_stiffness_pa: float
    cubic_stiffness_pa: float = 0.0
    minimum_stretch_ratio: float = 0.5
    maximum_stretch_ratio: float = 2.0

    def __post_init__(self) -> None:
        values = (
            self.reference_volume_m3,
            self.linear_stiffness_pa,
            self.cubic_stiffness_pa,
            self.minimum_stretch_ratio,
            self.maximum_stretch_ratio,
        )
        if not all(math.isfinite(value) for value in values):
            raise ValueError("membrane compliance parameters must be finite")
        if self.reference_volume_m3 <= 0.0 or self.linear_stiffness_pa <= 0.0:
            raise ValueError("reference volume and linear stiffness must be positive")
        if self.cubic_stiffness_pa < 0.0:
            raise ValueError("cubic stiffness must be non-negative")
        if not 0.0 < self.minimum_stretch_ratio < 1.0:
            raise ValueError("minimum membrane stretch must be within (0, 1)")
        if self.maximum_stretch_ratio <= 1.0:
            raise ValueError("maximum membrane stretch must exceed 1")

    def stretch_ratio(self, volume_m3: float) -> float:
        volume = _positive_finite(volume_m3, "membrane volume")
        return (volume / self.reference_volume_m3) ** (1.0 / 3.0)

    def gauge_pressure_pa(self, volume_m3: float) -> float:
        strain = self.stretch_ratio(volume_m3) - 1.0
        return self.linear_stiffness_pa * strain + self.cubic_stiffness_pa * strain**3

    def equilibrium_volume_m3(self, chamber: PneumaticChamber) -> float:
        """Solve ideal-gas pressure against membrane pressure by bisection."""

        if not isinstance(chamber, PneumaticChamber):
            raise TypeError("membrane equilibrium requires a PneumaticChamber")
        lower = self.reference_volume_m3 * self.minimum_stretch_ratio**3
        upper = self.reference_volume_m3 * self.maximum_stretch_ratio**3
        gas_energy_j = (
            chamber.gas_amount_mol
            * IDEAL_GAS_CONSTANT_J_MOL_K
            * chamber.temperature_k
        )

        def residual(volume: float) -> float:
            return (
                gas_energy_j / volume
                - chamber.ambient_pressure_pa
                - self.gauge_pressure_pa(volume)
            )

        if residual(lower) <= 0.0:
            return lower
        if residual(upper) >= 0.0:
            raise ValueError("gas amount exceeds the membrane maximum stretch")
        for _ in range(64):
            middle = 0.5 * (lower + upper)
            if residual(middle) > 0.0:
                lower = middle
            else:
                upper = middle
        return 0.5 * (lower + upper)



class SlackMembraneCompliance(IsotropicMembraneCompliance):
    """Unfold without compressive membrane stress until the envelope is taut."""

    def gauge_pressure_pa(self, volume_m3: float) -> float:
        return max(0.0, super().gauge_pressure_pa(volume_m3))
