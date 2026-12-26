"""Fixed-geometry gas parameters for parallel slits with time-varying gaps (SI)."""

import math

import warp as wp

from .pneumatic import GasSlitLeak
from .pneumatic_batch import F


@wp.struct
class Slit:
    slit_factor: F
    gamma: F
    critical_ratio: F
    choked: F
    subsonic: F
    discharge: F


def slit_spec(**kwargs):
    """Extract GasSlitLeak coefficients per metre of opening and per m? of cubed gaps."""
    unit = GasSlitLeak(apertures_m=[1.], **kwargs)
    p = Slit()
    g = unit._gamma
    p.slit_factor = unit._slit_factor
    p.gamma = g
    p.critical_ratio = unit._critical_ratio
    p.choked = math.sqrt(g / unit._specific_rt) * (2 / (g + 1)) ** ((g + 1) / (2 * (g - 1)))
    p.subsonic = 2 * g / (unit._specific_rt * (g - 1))
    p.discharge = unit._coefficient * unit.area_m2 / unit._ambient_density
    return p


@wp.func
def slit_flow(p: Slit, a: F, b: F, sum_gaps: F, sum_cubes: F):
    """Signed standard m?/s. Inputs are positive absolute pressures and sums of nonnegative gaps."""
    if sum_gaps == F(0.) or a == b:
        return F(0.)
    high = wp.max(a, b)
    low = wp.min(a, b)
    ratio = low / high
    flux = high * p.choked
    if ratio > p.critical_ratio:
        expansion = wp.pow(ratio, F(2.) / p.gamma) - wp.pow(ratio, (p.gamma + F(1.)) / p.gamma)
        flux = high * wp.sqrt(wp.max(F(0.), p.subsonic * expansion))
    slit = p.slit_factor * sum_cubes * (high - low) * (high + low)
    orifice = p.discharge * sum_gaps * flux
    return wp.sign(a - b) * wp.min(slit, orifice)
