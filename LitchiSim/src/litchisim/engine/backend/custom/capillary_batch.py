"""Float64 isothermal chamber and capillary transfer for CUDA compositions.

State is per world. The capacity curve and other immutable properties are shared.
The model uses the same column interpolation and implicit solve as CapillaryHydraulics.
"""

import math

import warp as wp

from .device import cuda_device
from .pneumatic import IDEAL_GAS_CONSTANT_J_MOL_K

F = wp.float64
ZERO = wp.constant(F(0.0))


@wp.struct
class CapillarySpec:
    capacity: F
    bulb: F
    compression_max: F
    ambient: F
    gas_rt: F
    vent_retention: F
    gravity_density: F
    threshold: F
    drop: F
    dt_over_resistance: F
    iterations: int
    volumes: wp.array(dtype=F)
    heights: wp.array(dtype=F)


@wp.struct
class CapillaryState:
    mol: F
    pressure: F
    liquid: F
    pendant: F
    drawn: F
    expelled: F
    peak: F
    change: F


def make_capillary(model, dt, device):
    if not math.isfinite(dt) or dt <= 0:
        raise ValueError("positive finite hydraulic dt required")
    device = cuda_device(device)
    chamber = model.chamber
    p = CapillarySpec()
    p.capacity = model.capacity
    p.bulb = model.bulb_volume
    p.compression_max = model.maximum_compression
    p.ambient = chamber.ambient_pressure_pa
    p.gas_rt = IDEAL_GAS_CONSTANT_J_MOL_K * chamber.temperature_k
    p.vent_retention = math.exp(-dt / model.parameters.vent_time_constant_s)
    p.gravity_density = model.rho * model.gravity
    p.threshold = model.capillary_pressure
    p.drop = model.detachment_volume
    p.dt_over_resistance = dt / model.resistance
    p.iterations = model.parameters.bisection_iterations
    p.volumes = wp.array(model.column_volumes, dtype=F, device=device)
    p.heights = wp.array(model.column_heights, dtype=F, device=device)
    initial = CapillaryState()
    initial.mol = chamber.gas_amount_mol
    initial.pressure = chamber.pressure_pa
    initial.liquid = model.liquid
    initial.peak = model.liquid
    initial.pendant = model.pendant
    initial.drawn = model.drawn
    initial.expelled = model.expelled
    return p, initial


@wp.func
def advance(p: CapillarySpec, s: CapillaryState, compression: F, immersed: bool, depth: F, available: F):
    """Update gas and liquid. The caller removes s.change from an immersed reservoir."""
    total = p.capacity + p.bulb * (F(1.0) - p.compression_max * compression)
    old = s.liquid
    s.change = ZERO
    if not immersed and old <= F(1.0e-13):
        ambient_mol = p.ambient * (total - old) / p.gas_rt
        s.mol = ambient_mol + p.vent_retention * (s.mol - ambient_mol)
    else:
        gas_pv = s.mol * p.gas_rt
        external = p.ambient + p.gravity_density * depth
        lower = F(0.0)
        upper = old
        if immersed:
            upper = wp.min(p.capacity, old + available)
        for i in range(p.iterations):
            trial = (lower + upper) * F(0.5)
            j = wp.clamp(wp.lower_bound(p.volumes, trial), 1, p.volumes.shape[0] - 1)
            t = (trial - p.volumes[j - 1]) / (p.volumes[j] - p.volumes[j - 1])
            height = p.heights[j - 1] + t * (p.heights[j] - p.heights[j - 1])
            drive = gas_pv / (total - trial) + p.gravity_density * height - external
            if not immersed:
                drive = wp.max(ZERO, drive - p.threshold)
            if trial - old + p.dt_over_resistance * drive > ZERO:
                upper = trial
            else:
                lower = trial
        s.liquid = (lower + upper) * F(0.5)
        s.change = s.liquid - old
        s.drawn += wp.max(ZERO, s.change)
        s.expelled += wp.max(ZERO, -s.change)
        s.peak = wp.max(s.peak, s.liquid)
        if not immersed:
            s.pendant -= s.change
    s.pressure = s.mol * p.gas_rt / (total - s.liquid)
    return s


@wp.func
def can_detach(p: CapillarySpec, s: CapillaryState):
    return s.pendant + F(1.0e-14) >= p.drop
