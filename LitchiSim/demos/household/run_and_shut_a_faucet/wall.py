"""Warp contact, short-range cohesion and gas transport for the fixed oval fixture."""

import warp as wp


@wp.func
def wall_height(r: float, rings: wp.array(dtype=wp.vec2)):
    a = rings[0]
    h = a[1]
    slope = float(0.0)  # noqa: UP018 - Warp needs a mutable register here.
    for k in range(1, 9):
        b = rings[k]
        if (r >= a[0] and r < b[0]) or (k == 8 and r >= b[0]):
            slope = (b[1] - a[1]) / (b[0] - a[0])
            h = a[1] + (r - a[0]) * slope
        a = b
    return wp.vec2(h, slope)


@wp.kernel
def interact(
    grid: wp.uint64,
    pos: wp.array(dtype=wp.vec3),
    vel: wp.array(dtype=wp.vec3),
    acc: wp.array(dtype=wp.vec3),
    phase: wp.array(dtype=wp.vec4),
    gas: wp.array(dtype=wp.vec3),
    h: float,
    dt: float,
    sigma: float,
):
    # phase = (time since first contact, first radius, rise distance, live gas)
    i = wp.tid()
    p = pos[i]
    if p[2] < -1.0:
        return
    b = phase[i]
    a = acc[i]
    # Compact attractive part of a pair potential supplies surface cohesion.
    # Density/pressure/viscous terms are the stock backend kernels.
    gas_samp = gas[i]
    rise = b[2]
    void = b[3]
    tracer = p
    tracking = b[0] >= 0.0 and void > 0.0
    if tracking:
        rise += dt * gas_samp[2]
        tracer += wp.vec3(0.0, 0.0, rise)
    neighbours = wp.hash_grid_query(grid, p, h)
    cohesion = wp.vec3(0.0)
    for j in neighbours:
        if j != i:
            d = pos[j] - p
            length = wp.length(d)
            if length < h and length > 0.000001:
                u = length / h
                w = wp.max(0.0, (1.0 - u) * (u - 0.34)) * 9.18
                cohesion += d * (w / length)
    a += sigma * cohesion
    acc[i] = a
    if tracking:
        # Integrate vertical slip relative to the carrier. Vent at the local
        # free surface, identified by loss of liquid support at the tracer.
        liquid = float(0.0)  # noqa: UP018 - accumulator in a Warp grid loop.
        nearby = wp.hash_grid_query(grid, tracer, h)
        for j in nearby:
            dr = pos[j] - tracer
            k = wp.max(0.0, 1.0 - wp.dot(dr, dr) / (h * h))
            liquid += k * k * k
        # normalized liquid support at h=2 ds is about 5.1 in the bulk.
        # Count the top of the packet as exposed once the interpolant has
        # dropped below ~36% of the bulk value on the upward trajectory.
        if liquid < 1.85:
            void = 0.0
        phase[i] = wp.vec4(b[0], b[1], rise, void)


@wp.kernel
def wall(
    pos: wp.array(dtype=wp.vec3),
    vel: wp.array(dtype=wp.vec3),
    phase: wp.array(dtype=wp.vec4),
    rings: wp.array(dtype=wp.vec2),
    ds: float,
    dt: float,
    drag: float,
):
    i = wp.tid()
    p = pos[i]
    if p[2] < -1.0:
        vel[i] = wp.vec3(0.0)
        return
    v = vel[i]
    b = phase[i]
    age = b[0]
    radius = b[1]
    if age >= 0.0:
        age += dt
    # Open circular outlet inside the metal waste rim. A particle is counted
    # only after crossing its plane. Park it outside the domain until compaction.
    y = p[1] + 0.065
    rad = wp.sqrt(p[0] * p[0] + y * y)
    if rad < 0.00955 and p[2] < -0.0871:
        pos[i] = wp.vec3(
            float(i % 80) * 0.006,
            float((i / 80) % 80) * 0.006,
            -2.0 - float(i / 6400) * 0.006,
        )
        vel[i] = wp.vec3(0.0)
        return
    if p[2] < 0.009 and rad >= 0.00955:
        r = wp.sqrt(p[0] * p[0] + y * y / (0.79 * 0.79))
        if r < 0.19:
            hs = wall_height(r, rings)
            normal = wp.normalize(
                wp.vec3(-hs[1] * p[0] / r, -hs[1] * y / (0.79 * 0.79 * r), 1.0)
            )
            distance = (p[2] - hs[0]) * normal[2]
            if distance < ds * 0.44:
                p += normal * (0.44 * ds - distance)
                vn = wp.dot(normal, v)
                if vn < 0.0:
                    if age < 0.0:
                        age = 0.0
                        radius = r
                    vt = v - vn * normal
                    # Tangential slip and small normal restitution. Dissipation
                    # scales with incident normal momentum, not a prescribed path.
                    # Impact loss fades quadratically at small normal speeds.
                    # Sustained wetting uses viscous slip, not dry stiction.
                    friction = wp.min(
                        0.62, (-0.31 * vn) / (wp.length(vt) + 0.004)
                    ) * wp.min(1.0, -vn / 0.18)
                    v = vt * (1.0 - friction) * wp.exp(-drag * dt) - 0.054 * vn * normal
            elif distance < 1.1 * ds:
                vt = v - normal * wp.dot(v, normal)
                v -= vt * (1.0 - wp.exp(-drag * 0.25 * dt))
        elif p[2] < 0.0:
            p[2] = 0.0001
            v[2] = wp.max(v[2], 0.0)
            v *= 0.99
    phase[i] = wp.vec4(age, radius, b[2], b[3])
    pos[i] = p
    vel[i] = v
