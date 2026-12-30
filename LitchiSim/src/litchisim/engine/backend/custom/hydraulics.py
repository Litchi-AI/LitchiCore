"""Tube flow, valve discharge and reduced-order capillary coupling, in SI units."""
from dataclasses import dataclass
import math
import numpy as np
from .pneumatic import PneumaticChamber

def positive(value, name):
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f'{name} must be positive and finite')
    return value


def tube_resistance(viscosity_pa_s, length_m, radius_m):
    """Laminar circular-nozzle pressure drop divided by volumetric flow, Pa s/m³."""
    return 8 * positive(viscosity_pa_s, 'viscosity') * positive(length_m, 'tube length') / (
        math.pi * positive(radius_m, 'tube radius') ** 4
    )


def bingham_tube_flow(pressure_drop_pa, radius_m, length_m, yield_stress_pa, plastic_viscosity_pa_s):
    """Steady laminar flow of a Bingham plastic through a circular tube, m³/s (Buckingham-Reiner equation).

    No flow until the wall shear stress dp R / (2 L) exceeds the yield stress; no wall slip.
    """
    radius = positive(radius_m, 'tube radius')
    length = positive(length_m, 'tube length')
    viscosity = positive(plastic_viscosity_pa_s, 'plastic viscosity')
    yield_stress = float(yield_stress_pa)
    if not math.isfinite(yield_stress) or yield_stress < 0:
        raise ValueError('yield stress must be nonnegative and finite')
    dp = float(pressure_drop_pa)
    if not math.isfinite(dp):
        raise ValueError('pressure drop must be finite')
    wall = abs(dp) * radius / (2 * length)
    if wall <= yield_stress:
        return 0.
    ratio = yield_stress / wall
    q = math.pi * radius ** 4 * abs(dp) / (8 * viscosity * length) * (1 - 4 * ratio / 3 + ratio ** 4 / 3)
    return math.copysign(q, dp)


def liquid_orifice_flow(
    pressure_drop_pa,
    area_m2,
    discharge_coefficient,
    density_kg_m3,
    line_resistance_pa_s_m3=0.0,
):
    """Signed incompressible flow through a contraction and linear line loss in series."""
    rho = positive(density_kg_m3, "density")
    cd = positive(discharge_coefficient, "discharge coefficient")
    dp, area, resistance = map(
        float, (pressure_drop_pa, area_m2, line_resistance_pa_s_m3)
    )
    if (
        not all(map(math.isfinite, (dp, area, resistance)))
        or min(area, resistance) < 0
        or cd > 1
    ):
        raise ValueError("invalid pressure, area, resistance or discharge coefficient")
    if dp == 0 or area == 0:
        return 0.0
    # Solve |dp| = R |Q| + rho Q² / (2 (Cd A)²), stable at small openings.
    conductance = cd * area
    scaled_line = resistance * conductance
    return (
        2
        * dp
        * conductance
        / (scaled_line + math.hypot(scaled_line, math.sqrt(2 * rho * abs(dp))))
    )


def pendant_drop_volume(radius_m, tension_n_m, density_kg_m3, gravity_m_s2=9.81):
    """Tate's gravity detachment volume for a wetted circular rim, in m³."""
    return 2 * math.pi * positive(radius_m, 'tip radius') * positive(tension_n_m, 'surface tension') / (
        positive(density_kg_m3, 'density') * positive(gravity_m_s2, 'gravity')
    )


@dataclass(frozen=True)
class CapillaryParameters:
    density_kg_m3: float
    viscosity_pa_s: float
    surface_tension_n_m: float
    tip_radius_m: float
    tip_length_m: float
    bulb_volume_m3: float
    maximum_compression: float
    gravity_m_s2: float = 9.81
    vent_time_constant_s: float = 0.008
    bisection_iterations: int = 55


class CapillaryHydraulics:
    """Isothermal gas, hydrostatic liquid, Poiseuille resistance and Tate drops.

    ``column_heights_m`` and ``column_volumes_m3`` describe a strictly increasing
    tube capacity curve starting at zero. ``step`` returns signed liquid inflow
    in m³; ``detach`` transfers pendant volume to the caller's flight solver.
    Reservoir bookkeeping/absorption belong to the composing task.
    """
    def __init__(self, parameters, *, column_heights_m, column_volumes_m3, chamber=None):
        self.parameters = p = parameters
        self.rho = positive(p.density_kg_m3, 'density')
        self.viscosity = positive(p.viscosity_pa_s, 'viscosity')
        self.surface_tension = positive(p.surface_tension_n_m, 'surface tension')
        self.radius = positive(p.tip_radius_m, 'tip radius')
        self.length = positive(p.tip_length_m, 'tip length')
        self.bulb_volume = positive(p.bulb_volume_m3, 'bulb volume')
        self.gravity = positive(p.gravity_m_s2, 'gravity')
        positive(p.vent_time_constant_s, 'vent time constant')
        if isinstance(p.bisection_iterations, bool) or not isinstance(p.bisection_iterations, int) or p.bisection_iterations < 1:
            raise ValueError('bisection_iterations must be a positive integer')
        self.maximum_compression = p.maximum_compression
        if not 0 < self.maximum_compression < .8:
            raise ValueError('maximum compression must be within (0, .8)')
        self.column_heights = np.array(column_heights_m, dtype=float, copy=True)
        self.column_volumes = np.array(column_volumes_m3, dtype=float, copy=True)
        h, v = self.column_heights, self.column_volumes
        if (h.ndim != 1 or v.shape != h.shape or len(h) < 2
            or not np.isfinite(h).all() or not np.isfinite(v).all()
            or h[0] != 0 or v[0] != 0 or np.any(np.diff(h) <= 0) or np.any(np.diff(v) <= 0)):
            raise ValueError('capacity table must be finite, strictly increasing and start at zero')
        self.capacity = float(v[-1])
        self.resistance = tube_resistance(self.viscosity, self.length, self.radius)
        self.capillary_pressure = 2 * self.surface_tension / self.radius
        self.detachment_volume = pendant_drop_volume(self.radius, self.surface_tension, self.rho, self.gravity)
        self.chamber = chamber if chamber is not None else PneumaticChamber(volume_m3=self.capacity + self.bulb_volume)
        self.liquid = self.pendant = self.drawn = self.expelled = 0.
        self.gauge_min = self.gauge_max = self.last_flow = self.compression = 0.

    def step(self, dt, compression, *, immersion_depth=None, available=math.inf):
        dt = positive(dt, 'hydraulic dt')
        if not math.isfinite(available) and available != math.inf or available < 0:
            raise ValueError('available volume must be nonnegative')
        if immersion_depth is not None and (not math.isfinite(immersion_depth) or immersion_depth < 0):
            raise ValueError('immersion depth must be nonnegative and finite')
        compression = float(compression)
        if not math.isfinite(compression) or not 0 <= compression <= 1:
            raise ValueError('bulb command must be a finite fraction in [0, 1]')
        self.compression = compression
        total = self.capacity + self.bulb_volume * (1 - self.maximum_compression * compression)
        old = self.liquid
        self.chamber.set_volume(total - old)
        ambient = self.chamber.ambient_pressure_pa
        # Empty glass open to air vents during the initial squeeze. Gas amount
        # is conserved while the opening is immersed or protected by liquid.
        if immersion_depth is None and old <= 1.e-13:
            self.chamber.step(dt, equalization_time_constant_s=self.parameters.vent_time_constant_s)
            self.last_flow = 0.
            return 0.
        gas_pv = self.chamber.pressure_pa * self.chamber.volume_m3
        external = ambient + self.rho * self.gravity * (immersion_depth or 0.)

        def head(volume):
            height = float(np.interp(volume, self.column_volumes, self.column_heights))
            return gas_pv / (total - volume) + self.rho * self.gravity * height - external

        # Advancing/receding meniscus approximation; immersed inlet is already
        # wetted. An exposed tip supports a static column within this dead band.
        def driving(volume):
            pressure = head(volume)
            if immersion_depth is not None:
                return pressure
            return max(pressure - self.capillary_pressure, 0.)

        lower, upper = 0., min(self.capacity, old + available)
        if immersion_depth is None:
            upper = old
        for _ in range(self.parameters.bisection_iterations):
            trial = (lower + upper) / 2
            residual = trial - old + dt * driving(trial) / self.resistance
            if residual > 0:
                upper = trial
            else:
                lower = trial
        self.liquid = (lower + upper) / 2
        change = self.liquid - old
        self.chamber.set_volume(total - self.liquid)
        if change > 0:
            self.drawn += change
        else:
            self.expelled -= change
            if immersion_depth is None:
                self.pendant -= change
        gauge = self.chamber.pressure_pa - ambient
        self.gauge_min, self.gauge_max = min(self.gauge_min, gauge), max(self.gauge_max, gauge)
        self.last_flow = change / dt
        return change

    def detach(self):
        if self.pendant + 1.e-14 < self.detachment_volume:
            return None
        volume = self.detachment_volume
        self.pendant -= volume
        return volume
