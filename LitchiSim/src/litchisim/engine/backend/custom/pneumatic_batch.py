"""Device-side ideal gas and slack-membrane equilibrium, in SI units."""

import warp as wp

from .pneumatic import IDEAL_GAS_CONSTANT_J_MOL_K, SlackMembraneCompliance

F = wp.float64


@wp.struct
class Membrane:
    ambient: F
    gas_rt: F
    reference: F
    linear: F
    cubic: F
    lower: F
    upper: F


def membrane_spec(chamber, membrane):
    if not isinstance(membrane, SlackMembraneCompliance):
        raise TypeError("a slack membrane is required")
    p = Membrane()
    p.ambient = chamber.ambient_pressure_pa
    p.gas_rt = IDEAL_GAS_CONSTANT_J_MOL_K * chamber.temperature_k
    p.reference = membrane.reference_volume_m3
    p.linear = membrane.linear_stiffness_pa
    p.cubic = membrane.cubic_stiffness_pa
    p.lower = p.reference * membrane.minimum_stretch_ratio**3
    p.upper = p.reference * membrane.maximum_stretch_ratio**3
    return p


@wp.func
def gas_exchange(mol: F, volume: F, standard_inflow: F, ambient: F, gas_rt: F, retention: F):
    """standard_inflow is volume over this tick, retention is one with a closed vent."""
    updated = mol + ambient * standard_inflow / gas_rt
    if retention == F(1.0):
        return updated
    target = ambient * volume / gas_rt
    return target + retention * (updated - target)


@wp.func
def membrane_pressure(p: Membrane, volume: F):
    strain = wp.max(F(0.0), wp.pow(volume / p.reference, F(1.0 / 3.0)) - F(1.0))
    return (p.linear + p.cubic * strain * strain) * strain


@wp.func
def equilibrium_volume(p: Membrane, mol: F):
    """The slack branch is analytic. Bisect stretch on the monotone taut branch."""
    energy = mol * p.gas_rt
    if energy <= p.ambient * p.reference:
        return wp.max(p.lower, energy / p.ambient)
    if energy / p.upper >= p.ambient + membrane_pressure(p, p.upper):
        return F(-1.0)
    lo = F(1.0)
    hi = wp.pow(p.upper / p.reference, F(1.0 / 3.0))
    for it in range(56):
        x = (lo + hi) * F(0.5)
        strain = x - F(1.0)
        pressure = p.ambient + (p.linear + p.cubic * strain * strain) * strain
        if pressure * p.reference * x * x * x < energy:
            lo = x
        else:
            hi = x
    x = (lo + hi) * F(0.5)
    return p.reference * x * x * x
