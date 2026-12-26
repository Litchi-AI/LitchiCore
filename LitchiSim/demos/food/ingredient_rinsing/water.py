"""Intercept a falling water jet with a moving dish and two free vegetable slices."""

from math import ceil

import warp as wp

from litchisim.engine.backend.custom import shallow_water as sw
from litchisim.engine.backend.custom import slender_jet as sj

from .model import DRAIN, FLOOR, HALF, RAD, RIM, RX, RY, TAP, N

wp.set_module_options({"enable_backward": False})
D = wp.float64
ZERO = wp.constant(D(0.0))
COLS = 24
ROWS = 12
CELLS = COLS * ROWS
DX = 2 * RX / COLS
AREA = DX * DX
RADIUS = 0.0048
BINS = 8
assert abs(DX * ROWS - 2 * RY) < 1.0e-9


@wp.struct
class Rinse:
    pool: sw.Pool
    jet: sj.Jet
    dish: int
    spout: wp.vec3
    radius: float
    first_geom: int
    wet_mu: float
    mu: wp.array2d(dtype=float)
    surface: wp.array2d(dtype=float)
    slope: wp.array2d(dtype=wp.vec2)
    flow: wp.array(dtype=float)
    prev: wp.array(dtype=wp.vec3)
    acc: wp.array(dtype=wp.vec3)
    stats: wp.array2d(dtype=D)
    centre: wp.array(dtype=wp.vec3d)
    impact: wp.array2d(dtype=wp.spatial_vector)
    coverage: wp.array3d(dtype=float)
    floor: wp.array(dtype=float)


@wp.func
def cell(x: wp.vec3):
    i = wp.clamp(int((x[0] + RX) / DX), 0, COLS - 1)
    j = wp.clamp(int((x[1] + RY) / DX), 0, ROWS - 1)
    return j * COLS + i


@wp.func
def point(i: int):
    return wp.vec3(
        (float(i % COLS) + 0.5) * DX - RX, (float(i / COLS) + 0.5) * DX - RY, FLOOR
    )


@wp.func
def wrench(f: wp.vec3, r: wp.vec3):
    t = wp.cross(r, f)
    return wp.spatial_vector(f[0], f[1], f[2], t[0], t[1], t[2])


@wp.kernel
def emit(
    f: Rinse,
    tick: wp.array(dtype=int),
    dt: float,
    v: wp.array2d(dtype=float),
    rot: wp.array2d(dtype=wp.mat33),
):
    e = wp.tid()
    vel = wp.vec3(v[e, N], v[e, N + 1], v[e, N + 2])
    a = f.acc[e] + (vel - f.prev[e] - dt * f.acc[e]) / (0.025 + dt)
    f.acc[e] = a
    f.prev[e] = vel
    f.pool.acceleration[e] = wp.transpose(rot[e, f.dish]) * (
        wp.vec3(0.0, 0.0, -9.81) - a
    )
    f.centre[e] = wp.vec3d()
    for k in range(3):
        f.impact[e, k] = wp.spatial_vector()
    f.stats[e, 4] = ZERO
    f.stats[e, 5] = ZERO
    f.stats[e, 10] = ZERO
    rate = f.flow[e]
    if rate > 0.0:
        w = rate / (3.14159265 * f.radius * f.radius)
        amount = D(rate) * D(dt)
        sj.emit(f.jet, e, tick[0], 1, amount, f.spout, wp.vec3(0.0, 0.0, -w))
        f.stats[e, 0] += amount


@wp.kernel
def floor_height(
    f: Rinse, pos: wp.array2d(dtype=wp.vec3), rot: wp.array2d(dtype=wp.mat33)
):
    e, i = wp.tid()
    t = f.dish
    p = pos[e, t] + rot[e, t] * point(i)
    z = float(0.0)  # noqa: UP018 - mutable Warp local
    for j in range(2):
        k = t + j + 1
        local = wp.transpose(rot[e, k]) * (p - pos[e, k])
        # Thickness occupied along a dish-normal ray. When the slice floats,
        # water in the gap remains part of the water column. Blending the
        # projected area over one cell avoids a jump at a moving edge.
        normal = wp.transpose(rot[e, k]) * (rot[e, t] * wp.vec3(0.0, 0.0, 1.0))
        if wp.abs(normal[2]) > 0.15:
            mid = -local[2] / normal[2]
            axis = local + normal * mid
            dist = wp.length(wp.vec2(axis[0], axis[1]))
            mask = wp.clamp(0.5 + (RAD - dist) / DX, 0.0, 1.0)
            half = HALF / wp.abs(normal[2])
            base = wp.max(0.0, mid - half)
            water = f.surface[e, j]
            # A grounded piece blocks inflow. As it lifts, use the displaced
            # volume, not the elevation of the top above the dish bottom.
            submerged = wp.clamp(water - base, 0.0, 2.0 * half)
            fill = wp.lerp(2.0 * half, submerged, wp.min(1.0, base / 0.001))
            z += mask * fill
    f.pool.bed[e, i] = wp.min(z, RIM - FLOOR)


@wp.kernel
def intercept(
    f: Rinse,
    dt: float,
    pos: wp.array2d(dtype=wp.vec3),
    rot: wp.array2d(dtype=wp.mat33),
    com: wp.array2d(dtype=wp.vec3),
    v: wp.array2d(dtype=float),
):
    e, j = wp.tid()
    vol = f.jet.amount[e, j]
    if vol <= ZERO:
        return
    t = f.dish
    q = f.jet.position[e, j]
    speed = f.jet.velocity[e, j]
    # A shallow pool has no attached surface after a rollover. Existing
    # droplets and incoming sections continue in world space to the drain.
    if rot[e, t][2, 2] < 0.5:
        f.jet.pulse[e, j] = 4
        return
    inv = wp.transpose(rot[e, t])
    b = inv * (q - pos[e, t])
    flag = f.jet.pulse[e, j]
    if flag == 1:
        # Entry through the moving rectangular aperture. A failed entry stays a miss.
        vel = wp.vec3(v[e, N], v[e, N + 1], v[e, N + 2])
        a = b - dt * (inv * (speed - vel))
        # Phase 1 means this is the first below-rim sample. A rotating rim
        # can overtake a material section between samples.
        if b[2] < RIM:
            crossing = wp.lerp(
                a, b, wp.clamp((a[2] - RIM) / wp.max(a[2] - b[2], 1.0e-9), 0.0, 1.0)
            )
            flag = 4
            if wp.abs(crossing[0]) < RX and wp.abs(crossing[1]) < RY:
                flag = 2
            f.jet.pulse[e, j] = flag
    if flag == 3 and (wp.abs(b[0]) > RX or wp.abs(b[1]) > RY):
        if b[2] > RIM:
            f.jet.pulse[e, j] = 4
            flag = 4
        else:
            b[0] = wp.clamp(b[0], -RX, RX)
            b[1] = wp.clamp(b[1], -RY, RY)
            q = pos[e, t] + rot[e, t] * b
            f.jet.position[e, j] = q
            speed = rot[e, t] * wp.vec3(0.0, 0.0, wp.min(0.0, (inv * speed)[2]))
            f.jet.velocity[e, j] = speed
    if flag == 2 or flag == 3:
        i = cell(b)
        level = FLOOR + f.pool.bed[e, i] + float(f.pool.h[e, i])
        target = int(0)  # noqa: UP018, RUF046 - mutable Warp local
        local = wp.vec3()
        for k in range(2):
            u = wp.transpose(rot[e, t + k + 1]) * (q - pos[e, t + k + 1])
            if u[0] * u[0] + u[1] * u[1] < RAD * RAD and u[2] > -HALF:
                target = k + 1
                local = u
                level = wp.max(level, b[2] + HALF - u[2])
        if b[2] <= level and (inv * speed)[2] < 0.0:
            outgoing = wp.vec3()
            splash = ZERO
            if flag == 2:
                # A small part of the impact leaves again as ballistic spray.
                phi = float(j) * 2.39996323
                energy = wp.length(speed)
                outgoing = rot[e, t] * wp.vec3(
                    0.23 * energy * wp.cos(phi),
                    0.23 * energy * wp.sin(phi),
                    (0.18 + 0.10 * wp.sin(phi * 3.17)) * energy,
                )
                splash = D(0.048) * vol
                f.jet.pulse[e, j] = 3
                f.jet.position[e, j] = q + (level - b[2] + 0.0001) * (
                    rot[e, t] * wp.vec3(0.0, 0.0, 1.0)
                )
                f.jet.velocity[e, j] = outgoing
                wp.atomic_add(f.stats, e, 9, splash)
                if target > 0:
                    wp.atomic_add(f.stats, e, target, vol)
                    # Separate cut-face samples report the local volume of direct exposure.
                    for k in range(BINS):
                        angle = float(k) * 0.785398163
                        d = wp.vec2(
                            local[0] - 0.017 * wp.cos(angle),
                            local[1] - 0.017 * wp.sin(angle),
                        )
                        dose = float(vol) * wp.exp(-wp.dot(d, d) / 0.00032)
                        wp.atomic_add(f.coverage, e, target - 1, k, dose)
            force = (speed * float(vol) - outgoing * float(splash)) * (1000.0 / dt)
            transmitted = force
            if target > 0:
                # Only normal inflow is stopped by the cut face. The runoff
                # carries the tangential momentum into the pool.
                normal = rot[e, t + target] * wp.vec3(0.0, 0.0, 1.0)
                transmitted = normal * wp.dot(force, normal)
                wp.atomic_add(
                    f.impact, e, 0, wrench(force - transmitted, q - com[e, t])
                )
            wp.atomic_add(
                f.impact, e, target, wrench(transmitted, q - com[e, t + target])
            )
            wp.atomic_add(f.stats, e, 10, D(-force[2]))
            wp.atomic_add(f.pool.h, e, i, (vol - splash) / D(AREA))
            wp.atomic_add(f.jet.captured, e, vol - splash)
            f.jet.amount[e, j] = splash


@wp.kernel
def inventory(f: Rinse):
    e, i = wp.tid()
    wp.atomic_add(f.stats, e, 4, f.jet.amount[e, i])


@wp.kernel
def integrate(f: Rinse, rot: wp.array2d(dtype=wp.mat33)):
    e, i = wp.tid()
    depth = f.pool.h[e, i]
    cap = D(RIM - FLOOR - f.pool.bed[e, i])
    if rot[e, f.dish][2, 2] < 0.5:
        cap = ZERO
    if depth > cap:
        wp.atomic_add(f.stats, e, 3, (depth - cap) * D(AREA))
        depth = cap
        f.pool.h[e, i] = cap
    vol = depth * D(AREA)
    p = point(i)
    wp.atomic_add(f.stats, e, 5, vol)
    wp.atomic_max(f.stats, e, 7, depth)
    wp.atomic_add(
        f.centre,
        e,
        vol * wp.vec3d(D(p[0]), D(p[1]), D(FLOOR + f.pool.bed[e, i]) + depth * D(0.5)),
    )


@wp.func
def linear(v: wp.array2d(dtype=float), e: int, i: int):
    return wp.vec3(v[e, i], v[e, i + 1], v[e, i + 2])


@wp.func
def flow_at(f: Rinse, e: int, i: int):
    # Depth-averaged speed at the cell centre from the staggered faces.
    uv = f.pool.speed[e, i] * 0.5
    left = wp.max(0, i - 1)
    below = wp.max(0, i - COLS)
    x = uv[0] + wp.where(i % COLS == 0, 0.0, 0.5 * f.pool.speed[e, left][0])
    y = uv[1] + wp.where(i < COLS, 0.0, 0.5 * f.pool.speed[e, below][1])
    return wp.vec3(x, y, 0.0)


@wp.func
def waterline(f: Rinse, e: int, k: int, o: wp.vec3, dt: float):
    # Dry cells count toward mean depth. Only wet cells contribute to
    # the wave slope. Omit solid walls and neighbouring food from both.
    g = f.pool.acceleration[e]
    z = float(0.0)  # noqa: UP018 - mutable Warp local
    speed = wp.vec3()
    count = float(0.0)  # noqa: UP018 - mutable Warp local
    volume = float(0.0)  # noqa: UP018 - mutable Warp local
    support = float(0.0)  # noqa: UP018 - mutable Warp local
    level = float(0.0)  # noqa: UP018 - mutable Warp local
    xy = wp.vec2()
    xz = wp.vec2()
    cov = wp.vec3()
    for a in range(24):
        angle = float(a) * 0.261799388
        p = o + wp.vec3(wp.cos(angle), wp.sin(angle), 0.0) * (RAD + DX)
        if wp.abs(p[0]) < RX and wp.abs(p[1]) < RY:
            i = cell(p)
            if f.pool.bed[e, i] < 0.0002:
                h = float(f.pool.h[e, i])
                # Extrapolate to the axis in the accelerating dish frame.
                slope = wp.dot(g, point(i) - wp.vec3(o[0], o[1], FLOOR)) / wp.max(
                    -g[2], 1.0
                )
                head = wp.max(0.0, h - slope) if h > 0.00001 else 0.0
                z += head
                offset = (point(i) - o) / (RAD + DX)
                x = wp.vec2(offset[0], offset[1])
                wet = wp.min(1.0, h / 0.002)
                support += wet
                level += wet * (h - slope)
                xy += x * wet
                xz += x * (wet * (h - slope))
                cov += wet * wp.vec3(x[0] * x[0], x[1] * x[1], x[0] * x[1])
                speed += flow_at(f, e, i) * h
                volume += h
                count += 1.0
    mean = z / wp.max(count, 1.0)
    # Fit a wave slope relative to the equilibrium plane. Centre the
    # observations to avoid a spurious gradient at a wall. Ridge terms
    # attenuate poorly sampled directions when another piece occludes the ring.
    centre = xy / wp.max(support, 1.0e-5)
    xx = cov[0] - xy[0] * centre[0] + 0.34 * count + 0.001
    yy = cov[1] - xy[1] * centre[1] + 0.34 * count + 0.001
    cross = cov[2] - xy[0] * centre[1]
    rhs = xz - level * centre
    fit = wp.vec2(yy * rhs[0] - cross * rhs[1], xx * rhs[1] - cross * rhs[0]) / (
        xx * yy - cross * cross
    )
    mean = wp.max(0.0, mean - wp.dot(fit, xy / wp.max(count, 1.0)))
    # Smooth cell transitions on the time scale of a passing ripple.
    prev = f.slope[e, k]
    wave = wp.where(
        volume > 0.0, prev + (fit / (RAD + DX) - prev) * (dt / (dt + 0.037)), wp.vec2()
    )
    f.slope[e, k] = wave
    old = f.surface[e, k]
    # Average over the transit time of a gravity wave across one cell.
    eta = wp.where(volume > 0.0, old + (mean - old) * (dt / (dt + 0.024)), 0.0)
    f.surface[e, k] = eta
    return FLOOR + eta, speed / wp.max(volume, 1.0e-6)


@wp.func
def immersed_slice(
    f: Rinse,
    e: int,
    k: int,
    o: wp.vec3,
    orient: wp.mat33,
    rel: wp.vec3,
    spin: wp.vec3,
    dt: float,
):
    water_z, current = waterline(f, e, k, o, dt)
    g = f.pool.acceleration[e]
    # Without local water, extrapolating a tilted plane through the dry
    # base would produce a spurious upthrust on one half of the disk.
    if water_z <= FLOOR + 1.0e-7:
        return wp.vec3(), wp.vec3(), 0.0
    normal = orient * wp.vec3(0.0, 0.0, 1.0)
    # Wave pressure acts across the whole displaced volume, including
    # the submerged sidewall. The local normal sets the wet column lengths.
    wave = f.slope[e, k]
    pressure = -g + g[2] * wp.vec3(wave[0], wave[1], 0.0)
    up = wp.normalize(pressure)
    # The coarse grid resolves the pressure gradient outside the cut face.
    # Attenuate only the dynamic part across the unresolved footprint.
    thrust = wp.lerp(-g, pressure, 0.57)
    heave = wp.dot(current - rel, normal)
    # Midpoint quadrature over equal-area annuli in the slice frame.
    # Integrate the submerged part of each column, including its moment.
    area = 3.14159265 * RAD * RAD / 32.0
    length = float(0.0)  # noqa: UP018 - mutable Warp local
    force = wp.vec3()
    moment = wp.vec3()
    for j in range(32):
        angle = float(j % 16) * 0.392699082
        radius = RAD * wp.sqrt((float(j / 16) + 0.5) / 2.0)
        centre = orient * wp.vec3(radius * wp.cos(angle), radius * wp.sin(angle), 0.0)
        axis = wp.where(wp.dot(up, normal) >= 0.0, normal, -normal)
        bottom = centre - axis * HALF
        distance = (water_z - o[2]) * up[2] - wp.dot(up, bottom)
        wet = wp.clamp(distance / wp.max(wp.dot(axis, up), 0.001), 0.0, 2.0 * HALF)
        length += wet
        arm = bottom + axis * (0.5 * wet)
        buoyancy = thrust * (1000.0 * area * wet)
        # Relative flow at each patch couples heave, tilt and lateral drift.
        dv = current - rel - wp.cross(spin, arm)
        vn = wp.dot(dv, normal)
        vt = dv - normal * vn
        # Normal projected area and the submerged edge area, distributed
        # across the wet disk. Quadratic drag also dissipates pitch/roll.
        drag = (
            500.0
            * area
            * (
                1.15 * normal * (vn * wp.abs(vn)) * wp.min(1.0, wet / 0.001)
                + vt * (wp.length(vt) * (2.0 * wet / (3.14159265 * RAD)))
            )
        )
        # Linear radiation resistance of the long waves generated by motion
        # relative to the pool. For a disk heaving at normal speed v the
        # displaced flux A*v exits across the wetted perimeter at speed c.
        depth = wp.max(water_z - FLOOR, 0.001)
        c = wp.sqrt(9.81 * depth)
        wetted = wp.min(1.0, wet / 0.001)
        # Opposite sectors have cancelling flux during rocking. Reduce
        # the heave coefficient for the angular component of radiation drag.
        radiation_speed = wp.lerp(heave, vn, 0.75)
        # Tangential skin friction uses a viscous length based on the wave time.
        drag += (1000.0 * area) * (
            normal * (radiation_speed * 9.81 * RAD * wetted / (2.0 * c))
            + vt * (2.0 * wp.sqrt(1.0e-6 * c / RAD) * wetted)
        )
        force += buoyancy + drag
        moment += wp.cross(arm, buoyancy + drag)
    return force, moment, length / 32.0


@wp.kernel
def feedback(
    f: Rinse,
    pos: wp.array2d(dtype=wp.vec3),
    rot: wp.array2d(dtype=wp.mat33),
    com: wp.array2d(dtype=wp.vec3),
    ext: wp.array2d(dtype=wp.spatial_vector),
    friction: wp.array2d(dtype=wp.vec3),
    v: wp.array2d(dtype=float),
    dt: float,
):
    e = wp.tid()
    t = f.dish
    volume = f.stats[e, 5]
    f.stats[e, 6] = f.jet.lost[e]
    error = wp.abs(
        f.stats[e, 0] - f.stats[e, 3] - f.stats[e, 4] - volume - f.jet.lost[e]
    )
    f.stats[e, 8] = wp.max(f.stats[e, 8], error)
    c = wp.vec3()
    if volume > ZERO:
        m = f.centre[e] / volume
        c = wp.vec3(float(m[0]), float(m[1]), float(m[2]))
    g = wp.vec3(0.0, 0.0, -9.81) - f.acc[e]
    r = rot[e, t]
    pool_load = wrench(g * (1000.0 * float(volume)), pos[e, t] + r * c - com[e, t])
    # The water load is already applied to the dish. Subtract the wrench
    # transferred to each free slice about the same centre of moment.
    inv = wp.transpose(r)
    base_spin = linear(v, e, N + 3)
    for k in range(2):
        obj = t + k + 1
        o = inv * (pos[e, obj] - pos[e, t])
        push = wp.vec3()
        torque = wp.vec3()
        immersion = float(0.0)  # noqa: UP018 - mutable Warp local
        if wp.abs(o[0]) < RX and wp.abs(o[1]) < RY and o[2] > FLOOR and o[2] < RIM:
            j = N + 6 * (k + 1)
            orient = inv * rot[e, obj]
            rel = inv * (linear(v, e, j) - linear(v, e, N)) - wp.cross(base_spin, o)
            spin = orient * linear(v, e, j + 3) - base_spin
            push, torque, immersion = immersed_slice(f, e, k, o, orient, rel, spin, dt)
        resistance = f.wet_mu + (0.205 - f.wet_mu) * wp.exp(-immersion / 0.002)
        f.mu[e, k] = resistance
        friction[e, f.first_geom + k] = wp.vec3(resistance, 0.0006, 0.00008)
        reaction = r * push
        couple = r * torque
        moment = wp.spatial_vector(0.0, 0.0, 0.0, couple[0], couple[1], couple[2])
        ext[e, obj] = f.impact[e, k + 1] + wrench(reaction, wp.vec3()) + moment
        pool_load -= wrench(reaction, com[e, obj] - com[e, t]) + moment
    ext[e, t] = pool_load + f.impact[e, 0]


class Flow:
    """Water and external forces share the rigid solver stream and graph."""

    def __init__(self, rigid, model, flow_lpm, wet_mu):
        n, dev = rigid.num_envs, rigid.device
        self.a = rigid
        self.f = f = Rinse()
        f.dish = model.body("dish").id
        assert [model.body("round" + str(k)).id for k in range(2)] == [
            f.dish + 1,
            f.dish + 2,
        ]
        f.first_geom = model.geom("round0").id
        assert model.geom("round1").id == f.first_geom + 1
        f.mu = wp.full((n, 2), 0.205, dtype=float, device=dev)
        f.surface = wp.zeros((n, 2), dtype=float, device=dev)
        f.slope = wp.zeros((n, 2), dtype=wp.vec2, device=dev)
        f.wet_mu = wet_mu
        self.friction = wp.clone(rigid.model.geom_friction)
        f.spout = wp.vec3(*TAP)
        f.radius = RADIUS
        f.flow = wp.full(n, flow_lpm / 60000.0, dtype=float, device=dev)
        f.pool = sw.allocate(n, COLS, ROWS, DX, 5.0, dev)
        # A zero circular aperture leaves interception to the rectangular receiver.
        # The shared jet still handles emission, gravity, storage and sink discharge.
        f.jet = sj.allocate(
            n,
            ceil(0.56 / rigid.dt),
            dev,
            receiver=f.dish,
            mouth=RIM,
            aperture=0.0,
            bottom=FLOOR,
            radius=RADIUS,
            floor=DRAIN,
        )
        f.prev = wp.zeros(n, dtype=wp.vec3, device=dev)
        f.acc = wp.zeros_like(f.prev)
        f.floor = wp.full(n, -1.0, dtype=float, device=dev)
        f.stats = wp.zeros((n, 11), dtype=D, device=dev)
        f.impact = wp.zeros((n, 3), dtype=wp.spatial_vector, device=dev)
        f.coverage = wp.zeros((n, 2, BINS), dtype=float, device=dev)
        f.centre = wp.zeros(n, dtype=wp.vec3d, device=dev)

    def reset(self):
        f = self.f
        f.mu.fill_(0.205)
        wp.copy(self.a.model.geom_friction, self.friction)
        sw.reset(f.pool)
        sj.reset(f.jet)
        for field in (
            f.surface,
            f.slope,
            f.prev,
            f.acc,
            f.stats,
            f.centre,
            f.impact,
            f.coverage,
            self.a.data.xfrc_applied,
        ):
            field.zero_()

    def advance(self, tick):
        a = self.a
        f = self.f
        d = a.data
        n = a.num_envs
        wp.launch(emit, n, inputs=[f, tick, a.dt, d.qvel, d.xmat])
        wp.launch(floor_height, f.pool.h.shape, inputs=[f, d.xpos, d.xmat])
        wp.launch(
            sj.advect, f.jet.amount.shape, inputs=[f.jet, a.dt, d.xpos, d.xmat, f.floor]
        )
        wp.launch(
            intercept,
            f.jet.amount.shape,
            inputs=[f, a.dt, d.xpos, d.xmat, d.xipos, d.qvel],
        )
        sw.step(f.pool, a.dt)
        wp.launch(inventory, f.jet.amount.shape, inputs=[f])
        wp.launch(integrate, f.pool.h.shape, inputs=[f, d.xmat])
        wp.launch(
            feedback,
            n,
            inputs=[
                f,
                d.xpos,
                d.xmat,
                d.xipos,
                d.xfrc_applied,
                a.model.geom_friction,
                d.qvel,
                a.dt,
            ],
        )
