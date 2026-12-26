"""Depth transport on a moving rectangular bed, with one velocity per internal face.

Use a staggered local-inertia approximation. The normal component of gravity
drives surface levelling. In-plane acceleration includes gravity projected
onto the bed and the translational acceleration of the frame. Momentum
advection and rotational inertial terms are neglected. Lengths are metres.
"""

import warp as wp

D = wp.float64
ZERO = wp.constant(D(0.0))
ONE = wp.constant(D(1.0))


@wp.struct
class Pool:
    cols: int
    rows: int
    dx: float
    damping: float
    h: wp.array2d(dtype=D)
    bed: wp.array2d(dtype=float)
    acceleration: wp.array(dtype=wp.vec3)
    speed: wp.array2d(dtype=wp.vec2)
    flux: wp.array2d(dtype=wp.vec2d)
    limiter: wp.array2d(dtype=D)
    invalid: wp.array(dtype=int)


def allocate(n, cols, rows, dx, damping, device):
    if min(n, cols, rows) < 1 or not dx > 0 or not damping >= 0:
        raise ValueError("Expected positive extent and nonnegative damping")
    p = Pool()
    p.cols, p.rows, p.dx, p.damping = cols, rows, dx, damping
    shape = (n, cols * rows)
    p.h = wp.zeros(shape, dtype=D, device=device)
    p.bed = wp.zeros(shape, dtype=float, device=device)
    p.speed = wp.zeros(shape, dtype=wp.vec2, device=device)
    p.flux = wp.zeros(shape, dtype=wp.vec2d, device=device)
    p.limiter = wp.zeros_like(p.h)
    p.acceleration = wp.zeros(n, dtype=wp.vec3, device=device)
    p.invalid = wp.zeros(n, dtype=int, device=device)
    return p


def reset(p):
    for field in (p.h, p.bed, p.acceleration, p.speed, p.flux, p.limiter, p.invalid):
        field.zero_()


@wp.func
def face(p: Pool, e: int, i: int, j: int, k: int, dt: float):
    z0 = p.bed[e, i]
    z1 = p.bed[e, j]
    a = float(p.h[e, i]) + z0
    b = float(p.h[e, j]) + z1
    sill = wp.max(z0, z1)
    u = float(0.0)  # noqa: UP018 - mutable Warp local
    f = ZERO
    if wp.max(a, b) > sill + 1.0e-7:
        g = p.acceleration[e]
        gravity = wp.max(-g[2], 0.0)
        slope = (wp.max(a, sill) - wp.max(b, sill)) / p.dx
        u = (p.speed[e, i][k] + dt * (g[k] + gravity * slope)) / (1.0 + dt * p.damping)
        wet = wp.max(0.0, wp.where(u > 0.0, a, b) - sill)
        if wet == 0.0:
            u = 0.0
        f = D(u * dt / p.dx) * D(wet)
        if (wp.abs(u) + wp.sqrt(gravity * wet)) * dt > p.dx:
            p.invalid[e] = 1
    return u, f


@wp.kernel
def faces(p: Pool, dt: float):
    e, i = wp.tid()
    u = float(0.0)  # noqa: UP018 - mutable Warp local
    v = float(0.0)  # noqa: UP018 - mutable Warp local
    x = ZERO
    y = ZERO
    if i % p.cols + 1 < p.cols:
        u, x = face(p, e, i, i + 1, 0, dt)
    if i + p.cols < p.cols * p.rows:
        v, y = face(p, e, i, i + p.cols, 1, dt)
    p.speed[e, i] = wp.vec2(u, v)
    p.flux[e, i] = wp.vec2d(x, y)


@wp.kernel
def limit(p: Pool):
    e, i = wp.tid()
    v = p.flux[e, i]
    out = wp.max(ZERO, v[0]) + wp.max(ZERO, v[1])
    if i % p.cols != 0:
        out += wp.max(ZERO, -p.flux[e, i - 1][0])
    if i >= p.cols:
        out += wp.max(ZERO, -p.flux[e, i - p.cols][1])
    r = ONE
    if out > p.h[e, i]:
        r = p.h[e, i] / out
    p.limiter[e, i] = r


@wp.func
def amount(p: Pool, e: int, i: int, j: int, k: int):
    f = p.flux[e, i][k]
    donor = wp.where(f >= ZERO, i, j)
    return f * p.limiter[e, donor]


@wp.kernel
def update(p: Pool):
    e, i = wp.tid()
    h = p.h[e, i]
    if i % p.cols + 1 < p.cols:
        h -= amount(p, e, i, i + 1, 0)
    if i % p.cols != 0:
        h += amount(p, e, i - 1, i, 0)
    if i + p.cols < p.cols * p.rows:
        h -= amount(p, e, i, i + p.cols, 1)
    if i >= p.cols:
        h += amount(p, e, i - p.cols, i, 1)
    if not wp.isfinite(h) or h < D(-1.0e-12):
        p.invalid[e] = 2
    p.h[e, i] = wp.max(ZERO, h)


def step(pool, dt):
    """Run after updating the bed, local acceleration and any source depths."""
    for kernel, inputs in ((faces, [pool, dt]), (limit, [pool]), (update, [pool])):
        wp.launch(kernel, pool.h.shape, inputs=inputs, device=pool.h.device)
