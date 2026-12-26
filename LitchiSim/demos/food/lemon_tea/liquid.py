"""CUDA mixing glass with a moving free surface and two free jets.

World coordinates are in metres, positive Z up. Volumes in the ledger are
double precision. The implicit surface uses a damped first slosh mode and a
precomputed geometric integral over a cylinder, including tipped poses.
"""

import math
from functools import lru_cache

import numpy as np
import warp as wp

from litchisim.engine.backend.custom import slender_jet as jets

D = wp.float64
ZERO = wp.constant(D(0.0))
PI = wp.constant(3.14159265359)
UP = wp.constant(wp.vec3(0.0, 0.0, 1.0))


@lru_cache(maxsize=8)
def cylinder(radius, height):
    """Surface offset, horizontal centroid and axial centroid by tilt and fill.

    For an axial slice at height z, the free plane clips the disk to a
    circular segment. Integrate segment area and first moments along z.
    Plane offsets use a closed form disk integral and monotone inversion.
    """
    r, h = radius, height
    m = np.linspace(0.0, 1.0, 129)[:, None]
    s = np.sqrt(1.0 - m * m)
    v = np.linspace(0.0, 1.0, 257)[None, :] * (math.pi * r * r * h)
    lo = -s * r + np.zeros_like(v)
    hi = m * h - lo

    def section(x):
        x = np.clip(x, -r, r)
        scale = np.sqrt(np.maximum(0.0, r * r - x * x))
        return x * scale + r * r * (np.pi / 2 + np.arcsin(x / r)), -(2 / 3) * scale**3

    for _ in range(26):
        z = (lo + hi) * 0.5
        a, b = section(z / np.maximum(s, 1.0e-15))
        c, d = section((z - h * m) / np.maximum(s, 1.0e-15))
        volume = h * c + (z * (a - c) - s * (b - d)) / np.maximum(m, 1.0e-15)
        volume[0] = h * a[0]
        low = volume < v
        lo, hi = np.where(low, z, lo), np.where(low, hi, z)
    z = (lo + hi) * 0.5
    z[:, 0] = -s[:, 0] * r
    z[:, -1] = (m * h + s * r)[:, 0]
    mx, mz = np.zeros_like(z), np.zeros_like(z)
    for x in (np.arange(64) + 0.5) * h / 64:
        a, b = section((z - m * x) / np.maximum(s, 1.0e-15))
        mx += b * (h / 64)
        mz += a * (x * h / 64)
    cx = np.clip(mx / np.maximum(v, 1.0e-16), -r, r)
    cz = np.clip(mz / np.maximum(v, 1.0e-16), 0.0, h)
    cx[:, 0] = cx[:, 1]
    cz[:, 0] = cz[:, 1]
    cx[-1] = 0.0
    cz[-1] = z[-1] * 0.5
    return np.stack((z, cx, cz), axis=-1).astype(np.float32)


@wp.struct
class Vessel:
    radius: float
    height: float
    capacity: float
    tap: wp.vec3
    nozzle: float
    head: float
    supply: float
    paper: wp.vec3
    paper_base: float
    paper_radius: float
    paper_height: float
    paper_capacity: float
    area: float
    juice: float
    dt: float
    floor: float
    table: wp.array2d(dtype=wp.vec3)


@wp.struct
class Flow:
    sample: wp.array2d(dtype=float)
    state: wp.array2d(dtype=float)
    force: wp.array2d(dtype=float)
    # Cumulative issued, expressed, received, poured, served, served juice,
    # spilled, poured juice. Two airborne streams reconcile against these.
    ledger: wp.array2d(dtype=D)
    motion: wp.array2d(dtype=wp.vec3)
    tick: wp.array(dtype=int)
    tracer: wp.array2d(dtype=D)
    impulse: wp.array(dtype=wp.vec3)
    fill: jets.Jet
    pour: jets.Jet


@wp.func
def read3(a: wp.array2d(dtype=float), e: int, k: int):
    return wp.vec3(a[e, k], a[e, k + 1], a[e, k + 2])


@wp.func
def surface(v: Vessel, vol: float, m: float):
    c = wp.clamp(wp.abs(m) * 128.0, 0.0, 128.0)
    f = wp.clamp(vol / v.capacity * 256.0, 0.0, 256.0)
    i, j = wp.min(127, int(c)), wp.min(255, int(f))
    p = wp.lerp(v.table[i, j], v.table[i, j + 1], f - float(j))
    q = wp.lerp(v.table[i + 1, j], v.table[i + 1, j + 1], f - float(j))
    u = wp.lerp(p, q, c - float(i))
    if m < 0.0:
        u[0] += m * v.height
        u[2] = v.height - u[2]
    u[0] += wp.max(0.0, vol - v.capacity) * v.height / v.capacity
    return u


@wp.func
def immersed(v: Vessel, f: Flow, e: int):
    return wp.max(0.0, f.sample[e, 14]) + wp.max(0.0, f.sample[e, 15]) * v.area


@wp.func
def inside(f: Flow, e: int):
    return wp.max(ZERO, f.ledger[e, 2] + f.ledger[e, 1] - f.ledger[e, 3])


@wp.kernel
def sources(v: Vessel, f: Flow):
    e = wp.tid()
    k = f.tick[e]
    f.tick[e] += 1
    p = read3(f.sample, e, 0)
    u = wp.normalize(read3(f.sample, e, 3))
    vel, omega = read3(f.sample, e, 6), read3(f.sample, e, 9)
    # Small-angle forced pendulum approximation of the fundamental slosh mode.
    tilt, speed = wp.vec3(f.motion[e, 1]), wp.vec3(f.motion[e, 2])
    acc = wp.where(k > 0, (vel - f.motion[e, 0]) / v.dt, wp.vec3(0.0))
    f.motion[e, 0] = vel
    depth = wp.clamp(float(inside(f, e)) / v.capacity, 0.0, 1.0) * v.height
    w = wp.sqrt(
        9.81 * 1.84 / v.radius * wp.tanh(1.84 * wp.max(depth, 0.006) / v.radius)
    )
    target = wp.vec3(acc[0], acc[1], 0.0) / wp.max(9.81 + acc[2], 3.0)
    target = target / wp.max(1.0, wp.length(target) / 0.8)
    speed = speed + v.dt * (w * w * (target - tilt) - 1.15 * w * speed)
    tilt = tilt + v.dt * speed
    f.motion[e, 1] = tilt
    f.motion[e, 2] = speed
    n = wp.normalize(UP + tilt)
    # Saturating pressure-driven expression beyond the pulp yield force.
    excess = wp.clamp(f.sample[e, 13] - 2.0, 0.0, 45.0)
    yield_fraction = D(1.0 - wp.exp(-0.32 * excess * v.dt))
    f.ledger[e, 1] += yield_fraction * wp.max(ZERO, D(v.juice) - f.ledger[e, 1])
    # Torricelli discharge with falling head, opening enters as area fraction.
    remaining = wp.max(ZERO, D(v.supply) - f.ledger[e, 0])
    jet_speed = 0.92 * wp.sqrt(19.62 * v.head * float(remaining) / v.supply)
    rate = wp.clamp(f.sample[e, 12], 0.0, 1.0) * PI * v.nozzle * v.nozzle * jet_speed
    amount = wp.min(remaining, D(v.dt * rate))
    slot = k % f.fill.amount.shape[1]
    if amount > ZERO:
        if f.fill.amount[e, slot] > ZERO:
            f.fill.overflow[e] = 1
        else:
            jets.emit(f.fill, e, k, k, amount, v.tap, -jet_speed * UP)
            f.ledger[e, 0] += amount
    f.state[e, 14] = float(amount) / v.dt
    # Compute the lowest point on the mouth circle and contact line width.
    vol = inside(f, e)
    m = wp.clamp(wp.dot(u, n), -1.0, 1.0)
    s = wp.sqrt(wp.max(0.0, 1.0 - m * m))
    low = wp.normalize(m * u - n)
    a = surface(v, float(vol) + immersed(v, f, e), m)
    head = wp.max(0.0, a[0] - m * v.height + s * v.radius)
    y = wp.clamp(1.0 - head / wp.max(v.radius * s, 0.000001), 0.0, 1.0)
    width = 2.0 * v.radius * wp.sqrt(1.0 - y * y)
    speed_out = wp.sqrt(19.62 * head)
    # Free discharge over the open rim.
    discharge = 0.43 * width * head * speed_out
    out = wp.min(vol, D(v.dt * discharge))
    rim = v.height * u + v.radius * low
    stream = wp.normalize(0.9 * u + 0.2 * low - 0.12 * n) * (0.68 * speed_out)
    if out > ZERO:
        if f.pour.amount[e, slot] > ZERO:
            f.pour.overflow[e] = 1
        else:
            fraction = (f.ledger[e, 1] - f.ledger[e, 7]) / vol
            f.tracer[e, slot] = fraction * out
            f.ledger[e, 7] += fraction * out
            jets.emit(
                f.pour, e, k, k, out, p + rim, vel + wp.cross(omega, rim) + stream
            )
            f.ledger[e, 3] += out
    f.state[e, 15] = float(out) / v.dt
    # Liquid weight, horizontal inertial reaction and relative jet momentum.
    mass = 1000.0 * float(vol)
    weight = -9.81 * mass * (UP + tilt)
    centroid = u * a[2] - low * a[1]
    reaction = -stream * (1000.0 * float(out) / v.dt)
    torque = wp.cross(centroid, weight) + wp.cross(rim, reaction)
    f.impulse[e] = wp.vec3()
    for i in range(3):
        f.state[e, i] = n[i]
        f.force[e, i] = weight[i] + reaction[i]
        f.force[e, i + 3] = torque[i]
    f.state[e, 3] = a[0]


@wp.kernel
def flight(v: Vessel, f: Flow, jet: jets.Jet, delivery: int):
    e, j = wp.tid()
    vol = jet.amount[e, j]
    if vol <= ZERO:
        return
    a = jet.position[e, j]
    b = a + jet.velocity[e, j] * v.dt - 4.905 * v.dt * v.dt * UP
    jet.position[e, j] = b
    jet.velocity[e, j] -= 9.81 * v.dt * UP
    top = read3(f.sample, e, 0)
    axis = wp.normalize(read3(f.sample, e, 3))
    offset = read3(f.sample, e, 6) * v.dt
    if delivery != 0:
        top = v.paper
        axis = UP
        offset = wp.vec3()
    da = wp.dot(a - top + offset, axis) - jet.mouth
    db = wp.dot(b - top, axis) - jet.mouth
    entered = jet.inside[e, j] != 0
    if da >= 0.0 and db < 0.0:
        q = wp.lerp(
            a - top + offset, b - top, wp.clamp(da / wp.max(1.0e-8, da - db), 0.0, 1.0)
        )
        entered = wp.length(q - axis * jet.mouth) < jet.aperture
        jet.inside[e, j] = int(entered)
    if entered:
        wet = wp.dot(b - top, read3(f.state, e, 0)) <= f.state[e, 3]
        if delivery != 0:
            wet = b[2] - top[2] <= f.state[e, 4]
        width = jet.aperture
        if delivery != 0:
            h = wp.clamp((b[2] - top[2]) / v.paper_height, 0.0, 1.0)
            width = wp.lerp(v.paper_base, v.paper_radius, h)
        if wet or db <= -jet.mouth or wp.length(wp.cross(b - top, axis)) >= width:
            if delivery != 0:
                wp.atomic_add(f.ledger, e, 4, vol)
                wp.atomic_add(f.ledger, e, 5, f.tracer[e, j])
            else:
                wp.atomic_add(f.ledger, e, 2, vol)
                wp.atomic_add(
                    f.impulse,
                    e,
                    (jet.velocity[e, j] - offset / v.dt) * (1000.0 * float(vol)),
                )
            jet.amount[e, j] = ZERO
    elif b[2] < v.floor:
        wp.atomic_add(f.ledger, e, 6, vol)
        jet.amount[e, j] = ZERO


@wp.kernel
def settle(v: Vessel, f: Flow):
    e = wp.tid()
    vol = inside(f, e)
    m = wp.dot(read3(f.state, e, 0), wp.normalize(read3(f.sample, e, 3)))
    z = surface(v, float(vol) + immersed(v, f, e), m)
    f.state[e, 3] = z[0]
    served = D(f.ledger[e, 4])
    displaced = wp.clamp(f.sample[e, 17], 0.0, v.paper_capacity)
    excess = wp.max(ZERO, served + D(displaced) - D(v.paper_capacity))
    if excess > ZERO:
        f.ledger[e, 6] += excess
        f.ledger[e, 5] = f.ledger[e, 5] * (served - excess) / served
        f.ledger[e, 4] -= excess
        served = served - excess
    # Invert the frustum volume. Use the analytic cylinder limit at zero taper.
    k = (v.paper_radius - v.paper_base) / v.paper_height
    occupied = float(served) + displaced
    height = occupied / (PI * v.paper_base * v.paper_base)
    if wp.abs(k) > 1.0e-5:
        height = (
            wp.pow(
                v.paper_base * v.paper_base * v.paper_base + occupied * 3.0 * k / PI,
                1.0 / 3.0,
            )
            - v.paper_base
        ) / k
    lost = f.ledger[e, 6]
    f.state[e, 4] = wp.max(0.0, height)
    f.state[e, 5] = float(vol)
    f.state[e, 6] = float(served)
    f.state[e, 7] = float(lost)
    f.state[e, 8] = float(f.ledger[e, 1])
    f.state[e, 9] = float(f.ledger[e, 0])
    f.state[e, 10] = float(
        wp.max(ZERO, f.ledger[e, 0] + f.ledger[e, 1] - served - lost - vol)
    )
    f.state[e, 11] = float(f.ledger[e, 3])
    f.state[e, 12] = float(f.ledger[e, 1] - f.ledger[e, 7])
    f.state[e, 13] = float(f.ledger[e, 5])
    for i in range(3):
        f.force[e, i] += f.impulse[e][i] / v.dt


class Liquid:
    """Graph-capturable liquid transport for batched CUDA glass trajectories.

    sample rows are base xyz, unit axis xyz, base velocity xyz, angular
    velocity xyz, valve fraction, force compressing fruit (N), submerged fruit
    volume (m³), submerged shaft length (m), wet fruit mass before extraction
    (kg, zero otherwise) and submerged fruit volume in the paper cup (m³).
    Base is the centre of the interior floor. Only give press force for a
    supported piece in the glass.
    State columns 0:3 are n, 3 is h for dot(x-base,n)<=h, 4 is paper depth.
    5:14 are glass, paper, spill, juice produced, tap issued, airborne, glass
    outflow integral, juice in glass and juice served (m³). 14:16 are the tap
    and glass outlet flow rates. force contains N and Nm about the glass base.
    """

    def __init__(
        self,
        n,
        device,
        dt=0.002,
        *,
        radius=0.048,
        height=0.13,
        tap=(0.0, 0.0, 0.28),
        paper=(-0.2, 0.0, 0.0),
        paper_radius=0.042,
        paper_height=0.11,
        paper_base=0.032,
        juice_ml=10.0,
        nozzle=0.005,
        muddler_radius=0.017,
        floor=0.0,
        head=0.22,
        supply=0.0015,
        flight_s=0.55,
    ):
        self.device = wp.get_device(str(device))
        if not self.device.is_cuda:
            raise ValueError("Liquid transport requires CUDA")
        if (
            n < 1
            or min(
                dt,
                radius,
                height,
                paper_height,
                paper_radius,
                paper_base,
                head,
                supply,
                flight_s,
            )
            <= 0
        ):
            raise ValueError("Positive extents, supply and timestep required")
        if min(juice_ml, nozzle, muddler_radius) < 0:
            raise ValueError("Invalid juice or tool parameters")
        self.n = n
        self.slots = math.ceil(flight_s / dt)
        v = self.v = Vessel()
        v.radius, v.height = radius, height
        v.capacity = math.pi * radius**2 * height
        v.tap, v.paper = wp.vec3(*tap), wp.vec3(*paper)
        v.nozzle, v.head, v.supply = nozzle, head, supply
        v.paper_radius, v.paper_height, v.paper_base = (
            paper_radius,
            paper_height,
            paper_base,
        )
        v.paper_capacity = (
            math.pi
            * paper_height
            * (paper_base**2 + paper_base * paper_radius + paper_radius**2)
            / 3
        )
        v.area = math.pi * muddler_radius**2
        v.juice = juice_ml * 1.0e-6
        v.dt, v.floor = dt, floor
        v.table = wp.array(cylinder(radius, height), dtype=wp.vec3, device=self.device)
        f = self.f = Flow()

        def buf(shape, dtype=float):
            return wp.zeros(shape, dtype=dtype, device=self.device)

        self.sample = f.sample = buf((n, 18))
        self.state = f.state = buf((n, 16))
        self.force = f.force = buf((n, 6))
        self.ledger = f.ledger = buf((n, 8), D)
        self.motion = f.motion = buf((n, 3), wp.vec3)
        self.tick = f.tick = buf(n, int)
        self.tracer = f.tracer = buf((n, self.slots), D)
        self.impulse = f.impulse = buf(n, wp.vec3)

        def stream(h, r):
            return jets.allocate(
                n,
                self.slots,
                self.device,
                receiver=0,
                mouth=h,
                aperture=r,
                bottom=0.0,
                radius=r,
                floor=floor,
            )

        self.fill = f.fill = stream(height, radius)
        self.pour = f.pour = stream(paper_height, paper_radius)

    def reset(self):
        for a in (
            self.sample,
            self.state,
            self.force,
            self.ledger,
            self.motion,
            self.tick,
            self.tracer,
            self.impulse,
        ):
            a.zero_()
        jets.reset(self.fill)
        jets.reset(self.pour)

    def advance(self):
        args = [self.v, self.f]
        wp.launch(sources, self.n, inputs=args, device=self.device)
        for index, jet in enumerate((self.fill, self.pour)):
            wp.launch(
                flight,
                (self.n, self.slots),
                inputs=[*args, jet, index],
                device=self.device,
            )
        wp.launch(settle, self.n, inputs=args, device=self.device)
