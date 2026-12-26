"""Device operations for the Cartesian phase_change.EnthalpySolid.

Each row is an independent solid. The caller provides conductances (W/K)
for two finite or prescribed reservoirs and consumes their heat in joules.
A flattened index never wraps across a grid, a face or a world.
"""

import numpy as np
import warp as wp

wp.set_module_options({"enable_backward": False})
D = wp.float64


@wp.struct
class Phase:
    shape: wp.vec3i
    dt: D
    dx: D
    latent: D
    capacity: D
    mass: D
    flux: D


def phase_spec(solid, dt):
    """Read material properties and initial grid from the reference solid."""
    p, dx = solid.material, solid.spacing
    stability = 6 * p.conductivity * dt / (p.density * p.solid_heat_capacity * dx**2)
    if not np.isfinite(dt) or dt <= 0 or stability > 1:
        raise ValueError("unstable explicit solid conduction step")
    m = Phase()
    m.shape = wp.vec3i(*solid.occupied.shape)
    m.dt, m.dx = float(dt), dx
    m.latent, m.capacity = p.latent_heat, p.solid_heat_capacity
    m.mass = solid.cell_mass
    m.flux = dt * p.conductivity * dx
    return m


@wp.func
def coordinates(p: Phase, i: int):
    return wp.vec3i(i / (p.shape[1] * p.shape[2]), (i / p.shape[2]) % p.shape[1], i % p.shape[2])


@wp.func
def fraction(p: Phase, h: D):
    return D(1.0) - wp.clamp(h / p.latent, D(0.0), D(1.0))


@wp.func
def has_solid(p: Phase, h: D):
    """Use the exact fraction test near the melt threshold only."""
    if h < D(0.999999) * p.latent:
        return True
    if h >= p.latent:
        return False
    return fraction(p, h) > D(1.e-10)


@wp.func
def conduct(p: Phase, world: int, cell: int, h: wp.array2d(dtype=D)):
    """Signed heat into a cell and a bit mask of free faces in x-, x+, y-, ... order."""
    delta = D(0.0)
    mask = int(0)
    value = h[world, cell]
    if has_solid(p, value):
        xyz = coordinates(p, cell)
        stride = wp.vec3i(p.shape[1] * p.shape[2], p.shape[2], 1)
        # The material has one heat capacity for the whole grid.
        sensible = wp.min(value, D(0.0))
        scale = p.flux / p.capacity
        for axis in range(3):
            for d in range(2):
                sign = 2 * d - 1
                index = xyz[axis] + sign
                exposed = bool(True)
                if index >= 0 and index < p.shape[axis]:
                    other = h[world, cell + stride[axis] * sign]
                    if has_solid(p, other):
                        # Both sides read the previous time level. The same
                        # temperature difference carries opposite signs.
                        delta += scale * (wp.min(other, D(0.0)) - sensible)
                        exposed = False
                if exposed:
                    mask = mask | (1 << (2 * axis + d))
    return delta, mask


@wp.func
def exchange(p: Phase, h: D, delta: D, g: wp.vec2d, reservoirs: wp.vec2d):
    """Backward Euler through the latent plateau with a finite transfer cap."""
    heat = wp.vec2d()
    if has_solid(p, h):
        w = g * p.dt
        energy = p.mass * h + delta
        num = energy + w[0] * reservoirs[0] + w[1] * reservoirs[1]
        surface = wp.min(D(0.0), num / (p.mass * p.capacity + w[0] + w[1]))
        heat = wp.vec2d(w[0] * (reservoirs[0] - surface), w[1] * (reservoirs[1] - surface))
        remaining = wp.max(D(0.0), p.mass * p.latent - energy)
        net = heat[0] + heat[1]
        scale = D(1.0)
        if net > remaining:
            scale = remaining / net
        h += (delta + net * scale) / p.mass
        heat = heat * scale
    return h, heat


@wp.kernel
def advance(p: Phase, h: wp.array2d(dtype=D), g: wp.array2d(dtype=wp.vec2d),
            reservoirs: wp.array(dtype=wp.vec2d), updated: wp.array2d(dtype=D),
            heat: wp.array2d(dtype=wp.vec2d), exposed: wp.array2d(dtype=int),
            invalid: wp.array(dtype=int)):
    """One step with spatially varying boundary coefficients in two baths."""
    e, i = wp.tid()
    w = g[e, i]
    t = reservoirs[e]
    delta, mask = conduct(p, e, i, h)
    value, flux = exchange(p, h[e, i], delta, w, t)
    if (not wp.isfinite(w) or w[0] < D(0.0) or w[1] < D(0.0) or not wp.isfinite(t)
            or not wp.isfinite(value) or value > p.latent + D(1.e-5)):
        wp.atomic_max(invalid, e, 1)
    updated[e, i] = value
    heat[e, i] = flux
    exposed[e, i] = mask
