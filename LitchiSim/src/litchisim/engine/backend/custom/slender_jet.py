"""Batched, volume-conserving material sections for slender free jets."""

from math import pi

import warp as wp

F = wp.float64
ZERO = wp.constant(F(0.0))


@wp.struct
class Jet:
    amount: wp.array2d(dtype=F)
    position: wp.array2d(dtype=wp.vec3)
    velocity: wp.array2d(dtype=wp.vec3)
    pulse: wp.array2d(dtype=int)
    inside: wp.array2d(dtype=int)
    captured: wp.array(dtype=F)
    lost: wp.array(dtype=F)
    moment: wp.array2d(dtype=F)
    overflow: wp.array(dtype=int)
    mouth: float
    aperture: float
    bottom: float
    area: float
    floor: float
    receiver: int


def allocate(n, slots, device, *, receiver, mouth, aperture, bottom, radius, floor):
    """Use fixed storage so graph replay cannot allocate or silently drop liquid."""
    jet = Jet()
    jet.receiver, jet.mouth, jet.aperture = receiver, mouth, aperture
    jet.bottom, jet.area, jet.floor = bottom, pi * radius**2, floor
    jet.amount = wp.zeros((n, slots), dtype=F, device=device)
    jet.position = wp.zeros((n, slots), dtype=wp.vec3, device=device)
    jet.velocity = wp.zeros_like(jet.position)
    jet.pulse = wp.zeros((n, slots), dtype=int, device=device)
    jet.inside = wp.zeros_like(jet.pulse)
    jet.captured = wp.zeros(n, dtype=F, device=device)
    jet.lost = wp.zeros_like(jet.captured)
    jet.moment = wp.zeros((n, 2), dtype=F, device=device)
    jet.overflow = wp.zeros(n, dtype=int, device=device)
    return jet


def reset(jet):
    for buf in (jet.amount, jet.position, jet.velocity, jet.pulse, jet.inside,
                jet.captured, jet.lost, jet.moment, jet.overflow):
        buf.zero_()


@wp.func
def emit(jet: Jet, e: int, tick: int, pulse: int, volume: F, point: wp.vec3, speed: wp.vec3):
    j = tick % jet.amount.shape[1]
    if jet.amount[e, j] > ZERO:
        jet.overflow[e] = 1
    else:
        jet.position[e, j] = point
        jet.velocity[e, j] = speed
        jet.amount[e, j] = volume
        jet.pulse[e, j] = pulse
        jet.inside[e, j] = 0


@wp.kernel
def advect(jet: Jet, dt: float, xpos: wp.array2d(dtype=wp.vec3), xmat: wp.array2d(dtype=wp.mat33),
           level: wp.array(dtype=float)):
    """Test the segment against the moving inlet, then the common pre-deposit level."""
    e, j = wp.tid()
    v = jet.amount[e, j]
    if v <= ZERO:
        return
    g = wp.vec3(0.0, 0.0, -9.81)
    p = jet.position[e, j]
    q = p + dt * jet.velocity[e, j] + 0.5 * dt * dt * g
    jet.position[e, j] = q
    jet.velocity[e, j] += dt * g
    origin = xpos[e, jet.receiver]
    inv = wp.transpose(xmat[e, jet.receiver])
    a = inv * (p - origin)
    b = inv * (q - origin)
    inside = jet.inside[e, j] != 0
    if a[2] >= jet.mouth and b[2] <= jet.mouth:
        fraction = wp.clamp((a[2] - jet.mouth) / wp.max(a[2] - b[2], 1.0e-12), 0.0, 1.0)
        x = wp.lerp(a, b, fraction)
        inside = x[0] * x[0] + x[1] * x[1] < jet.aperture * jet.aperture
        jet.inside[e, j] = int(inside)
    if inside and b[2] <= level[e]:
        wp.atomic_add(jet.captured, e, v)
        jet.amount[e, j] = ZERO
    elif not inside and q[2] <= jet.floor:
        wp.atomic_add(jet.lost, e, v)
        wp.atomic_add(jet.moment, e, 0, v * F(q[0]))
        wp.atomic_add(jet.moment, e, 1, v * F(q[1]))
        jet.amount[e, j] = ZERO
