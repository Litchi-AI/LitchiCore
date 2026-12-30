"""Steady, signed tube and valve laws in SI units.

The Warp functions take physical inputs validated by the enclosing solver.
The CUDA batch calls take one float64 per world and write caller-owned output.
Pass a zeroed int32 status vector on the same stream. Failures latch until
reset (1 resistance, 2 Bingham, 3 valve). Failed lanes always return zero.
"""

import math

import warp as wp

from .device import cuda_device

F = wp.float64
PI = wp.constant(F(math.pi))
ZERO = wp.constant(F(0.0))


@wp.func
def tube_resistance(viscosity: F, length: F, radius: F):
    r2 = radius * radius
    return F(8.0) * viscosity * length / (PI * r2 * r2)


@wp.func
def bingham_tube_flow(dp: F, radius: F, length: F, yield_stress: F, viscosity: F):
    wall = wp.abs(dp) * radius / (F(2.0) * length)
    if wall <= yield_stress:
        return ZERO
    # Factoring the double root avoids cancellation at incipient yield.
    a = yield_stress / wall
    gap = (wall - yield_stress) / wall
    correction = gap * gap * (F(3.0) + a * (F(2.0) + a)) / F(3.0)
    return dp * correction / tube_resistance(viscosity, length, radius)


@wp.func
def liquid_orifice_flow(dp: F, area: F, coefficient: F, density: F, resistance: F):
    if dp == ZERO or area == ZERO:
        return ZERO
    # Rationalized quadratic root. Scale the norm as in the scalar hypot
    # so a high line loss does not overflow when squared.
    conductance = coefficient * area
    line = resistance * conductance
    head = wp.sqrt(F(2.0) * density * wp.abs(dp))
    scale = wp.max(line, head)
    a = line / scale
    b = head / scale
    return (dp / scale) * (F(2.0) * conductance) / (a + wp.sqrt(a * a + b * b))


@wp.func
def _positive(x: F):
    return wp.isfinite(x) and x > ZERO


@wp.func
def _nonnegative(x: F):
    return wp.isfinite(x) and x >= ZERO


@wp.kernel(enable_backward=False)
def _resistance(
    viscosity: wp.array(dtype=F), length: wp.array(dtype=F), radius: wp.array(dtype=F),
    out: wp.array(dtype=F), status: wp.array(dtype=int),
):
    i = wp.tid()
    if status[i] == 0:
        mu, span, r = viscosity[i], length[i], radius[i]
        if _positive(mu) and _positive(span) and _positive(r):
            value = tube_resistance(mu, span, r)
            if _positive(value):
                out[i] = value
                return
        status[i] = 1
    out[i] = ZERO


@wp.kernel(enable_backward=False)
def _bingham(
    pressure: wp.array(dtype=F), radius: wp.array(dtype=F), length: wp.array(dtype=F),
    yield_stress: wp.array(dtype=F), viscosity: wp.array(dtype=F),
    out: wp.array(dtype=F), status: wp.array(dtype=int),
):
    i = wp.tid()
    if status[i] == 0:
        dp, r, span = pressure[i], radius[i], length[i]
        tau, mu = yield_stress[i], viscosity[i]
        if (wp.isfinite(dp) and _positive(r) and _positive(span)
                and _nonnegative(tau) and _positive(mu)):
            value = bingham_tube_flow(dp, r, span, tau, mu)
            if wp.isfinite(value):
                out[i] = value
                return
        status[i] = 2
    out[i] = ZERO


@wp.kernel(enable_backward=False)
def _orifice(
    pressure: wp.array(dtype=F), area: wp.array(dtype=F), coefficient: wp.array(dtype=F),
    density: wp.array(dtype=F), resistance: wp.array(dtype=F),
    out: wp.array(dtype=F), status: wp.array(dtype=int),
):
    i = wp.tid()
    if status[i] == 0:
        dp, a, cd, rho, drag = pressure[i], area[i], coefficient[i], density[i], resistance[i]
        if (wp.isfinite(dp) and _nonnegative(a) and _positive(cd) and cd <= F(1.0)
                and _positive(rho) and _nonnegative(drag)):
            value = liquid_orifice_flow(dp, a, cd, rho, drag)
            if wp.isfinite(value):
                out[i] = value
                return
        status[i] = 3
    out[i] = ZERO


def _launch(kernel, inputs, out, status):
    device = cuda_device(out.device)
    if out.ndim != 1 or out.size == 0:
        raise ValueError("expected a nonempty vector of worlds")
    for buf in (*inputs, out):
        if buf.shape != out.shape or buf.device != device or buf.dtype != F:
            raise ValueError("expected matching CUDA float64 vectors")
    if status.shape != out.shape or status.device != device or status.dtype != wp.int32:
        raise ValueError("expected a matching CUDA int32 status vector")
    wp.launch(kernel, out.size, inputs=inputs, outputs=[out, status], device=device)


def tube_resistance_batch(viscosity, length, radius, out, status):
    """Write the Hagen–Poiseuille resistance in Pa s/m³ for each world."""
    _launch(_resistance, [viscosity, length, radius], out, status)


def bingham_tube_flow_batch(pressure, radius, length, yield_stress, viscosity, out, status):
    """Write the Buckingham–Reiner flow in m³/s, with a stationary plug below yield."""
    _launch(_bingham, [pressure, radius, length, yield_stress, viscosity], out, status)


def liquid_orifice_flow_batch(pressure, area, coefficient, density, resistance, out, status):
    """Write flow in m³/s through each valve and its series line resistance."""
    _launch(_orifice, [pressure, area, coefficient, density, resistance], out, status)
