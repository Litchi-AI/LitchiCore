"""Hydrostatic drawdown and ballistic discharge from the rotating French press.

The drink is represented in mL. The pressure head is solved on the actual
vessel angle. A fixed mesh aperture controls the outgoing stream. Packets
remain in flight until their ballistic trajectories reach the cup opening.
"""

import warp as wp

RADIUS = 0.0378
ZBASE = 0.025
ZLID = 0.128
MOUTH_X = -0.0492
MOUTH_Z = 0.1347
CUP_X = -0.108
CUP_Z = 0.0593
AREA_ML = 4488.83324715524
FILL_ML = 363.59549301957446


@wp.struct
class Drain:
    removed: float
    received: float
    missed: float
    flow: float
    intercept: float
    peak_flux: float
    min_x: float
    max_x: float
    count: int


@wp.func
def wet_section(level: float, slope: float, co: float, si: float):
    # Gauss-Chebyshev quadrature of the circular planform.
    # Warp requires mutable scalars for loop-carried accumulators.
    weight = float(0.0)  # noqa: UP018
    moment = float(0.0)  # noqa: UP018
    zsum = float(0.0)  # noqa: UP018
    for i in range(1, 17):
        phase = 0.184799568 * float(i)
        x = RADIUS * wp.cos(phase)
        h = wp.clamp(level - slope * x, ZBASE, ZLID)
        slab = (h - ZBASE) * (2.0 / 17.0) * wp.sin(phase) * wp.sin(phase)
        weight += slab
        moment += slab * x
        zsum += slab * 0.5 * (ZBASE + h)
    return wp.vec3(weight, moment, zsum)


@wp.kernel(enable_backward=False)
def discharge(
    dt: float,
    q: wp.array2d(dtype=float),
    v: wp.array2d(dtype=float),
    force: wp.array2d(dtype=float),
    drain: wp.array(dtype=Drain),
    landing: wp.array2d(dtype=wp.vec2),
    packet: wp.array3d(dtype=float),
):
    e = wp.tid()
    r = drain[e]
    n = landing.shape[1]
    slot = r.count % n
    delivered = landing[e, slot]
    landing[e, slot] = wp.vec2()
    r.received += delivered[0]
    r.missed += delivered[1]
    pos = wp.vec3(q[e, 0], q[e, 1], q[e, 2])
    rot = wp.quat(q[e, 4], q[e, 5], q[e, 6], q[e, 3])
    up = wp.quat_rotate_inv(rot, wp.vec3(0.0, 0.0, 1.0))
    co = wp.max(0.15, up[2])
    si = wp.length(wp.vec2(up[0], up[1]))
    slope = si / co
    mean = (FILL_ML - r.removed) / AREA_ML
    level = ZBASE + mean
    if level + wp.abs(slope) * RADIUS > ZLID or level - wp.abs(slope) * RADIUS < ZBASE:
        lo = ZBASE - 0.06
        hi = ZLID + 0.06
        for i in range(14):
            middle = 0.5 * (lo + hi)
            span = wet_section(middle, slope, co, si)
            if span[0] < mean:
                lo = middle
            else:
                hi = middle
        level = 0.5 * (lo + hi)
    r.intercept = level
    head = wp.max(0.0, (level - MOUTH_Z) * co - MOUTH_X * up[0])
    # Gravitational wrench from retained liquid. The inertia tensor is
    # approximated by that of the full charge in the upright carafe.
    wet = wet_section(level, slope, co, si)
    remain = FILL_ML - r.removed
    force[e, 2] = 9.81 * (0.38 - 0.001 * remain)
    moment = wp.vec3(up[0], up[1], 0.0) * (
        wet[1] / wp.max(si, 1.0e-6) * AREA_ML * 0.001
    )
    moment[2] = wet[2] * AREA_ML * 0.001 - 0.38 * 0.0605
    tau = wp.cross(moment, up) * (-9.81)
    for j in range(3):
        force[e, 3 + j] = tau[j]
    nozzle = wp.vec3(MOUTH_X, 0.0, MOUTH_Z)
    source = pos + wp.quat_rotate(rot, nozzle)
    speed = wp.sqrt(19.62 * head)
    spin = wp.vec3(v[e, 3], v[e, 4], v[e, 5])
    vel = wp.vec3(v[e, 0], v[e, 1], v[e, 2]) + wp.quat_rotate(
        rot, wp.cross(spin, nozzle) - wp.vec3(speed, 0.0, 0.0)
    )
    x = source[0]
    z = source[2]
    vx = vel[0]
    vz = vel[2]
    # Wetted slot is limited by both head and the 9 mm clear height.
    flow = 1.0e6 * 0.64 * 0.014 * wp.min(head, 0.009) * speed
    emitted = wp.min(flow * dt, wp.max(0.0, FILL_ML - r.removed))
    r.flow = emitted / dt
    r.peak_flux = wp.max(r.peak_flux, r.flow)
    r.removed += emitted
    flight = (vz + wp.sqrt(wp.max(0.0, vz * vz + 19.62 * (z - CUP_Z)))) / 9.81
    if emitted > 0.0:
        arrive = (slot + wp.clamp(int(flight / dt + 0.5), 1, n - 1)) % n
        caught = (
            z > CUP_Z
            and wp.length(wp.vec2(x + vx * flight - CUP_X, source[1] + vel[1] * flight))
            < 0.029
        )
        if r.min_x == 0.0:
            r.max_x = x + vx * flight
        r.min_x = wp.min(r.min_x, x + vx * flight)
        r.max_x = wp.max(r.max_x, x + vx * flight)
        amount = wp.vec2(emitted, 0.0) if caught else wp.vec2(0.0, emitted)
        landing[e, arrive] = landing[e, arrive] + amount
    packet[e, slot, 0] = x
    packet[e, slot, 1] = z
    packet[e, slot, 2] = vx
    packet[e, slot, 3] = vz
    packet[e, slot, 4] = r.flow
    packet[e, slot, 5] = source[1]
    packet[e, slot, 6] = vel[1]
    r.count += 1
    drain[e] = r
