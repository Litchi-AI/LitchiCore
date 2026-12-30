"""Batched discrete grains and a suspended open bag, all coordinates in SI.

Two lumped half-panels share horizontal translation. Their independent
vertical displacements tilt the floor. The four generalized coordinates
are x, y, z_left, z_right. The contact Jacobian is also used in transpose
to return each grain's reaction to the panel masses.
"""

import warp as wp


@wp.struct
class Model:
    n: int
    dt: float
    mass: float
    bag_mass: float
    radius: float
    stiffness: float
    damping: float
    width: float
    depth: float
    height: float
    rest: float
    lift: float
    friction: float
    grip_mu: float
    compression: float
    rate: float
    source: wp.array[wp.vec3]
    velocity: wp.array[wp.vec3]


@wp.struct
class State:
    q: wp.array[wp.vec3]
    v: wp.array[wp.vec3]
    active: wp.array[int]
    pair: wp.array[wp.vec3]
    reaction: wp.array[wp.vec4]
    bag: wp.array[wp.vec4]
    speed: wp.array[wp.vec4]
    jaw: wp.array[wp.vec4]
    load: wp.array[wp.vec4]
    normal: wp.array[wp.vec2]
    demand: wp.array[wp.vec2]
    peak: wp.array[wp.vec2]
    lost: wp.array[wp.vec2i]
    admitted: wp.array[int]
    blocked: wp.array[int]
    meter: wp.array[float]
    travel: wp.array[float]
    potential: wp.array[float]
    tick: wp.array[int]


@wp.kernel(enable_backward=False)
def reset(m: Model, s: State, mask: wp.array[wp.bool], obs: wp.array2d[float]):
    e, i = wp.tid()
    if not mask[e]:
        return
    k = e * m.n + i
    s.q[k] = wp.vec3(0.0)
    s.v[k] = wp.vec3(0.0)
    s.active[k] = 0
    s.pair[k] = wp.vec3(0.0)
    s.reaction[k] = wp.vec4(0.0)
    if i == 0:
        s.bag[e] = wp.vec4(0.0, 0.0, m.rest, m.rest)
        s.speed[e] = wp.vec4(0.0)
        s.jaw[e] = wp.vec4(0.0)
        s.load[e] = wp.vec4(0.0)
        s.normal[e] = wp.vec2(m.compression)
        s.demand[e] = wp.vec2(0.0)
        s.peak[e] = wp.vec2(0.0)
        s.lost[e] = wp.vec2i(0)
        s.admitted[e] = 0
        s.meter[e] = 0.0
        s.blocked[e] = 0
        s.travel[e] = 0.0
        s.potential[e] = 0.0
        s.tick[e] = 0
        for j in range(28):
            obs[e, j] = 0.0
        obs[e, 14] = 1.0
        obs[e, 15] = 1.0
        obs[e, 24] = 1.0
        obs[e, 25] = 1.0


@wp.func
def _fraction(x: float, width: float):
    return wp.clamp(x / width + 0.5, 0.0, 1.0)


@wp.func
def _floor(b: wp.vec4, t: float):
    return (1.0 - t) * b[2] + t * b[3]


@wp.func
def _nearest(m: Model, b: wp.vec4, p: wp.vec3):
    # Closest points on the finite bottom and the two nearest side panels.
    # A point above the open rim sees the edges only. Both sides can collide.
    half = 0.5 * m.width
    deep = 0.5 * m.depth
    slope = (b[3] - b[2]) / m.width
    x = p[0] - b[0]
    y = p[1] - b[1]
    z = p[2] - 0.5 * (b[2] + b[3])
    cy = wp.clamp(y, -deep, deep)
    u = wp.clamp((x + slope * z) / (1.0 + slope * slope), -half, half)
    floor = wp.vec3(x - u, y - cy, z - slope * u)
    # The x faces have different elevations when the floor tilts.
    left = wp.vec3(x + half, y - cy, p[2] - wp.clamp(p[2], b[2], b[2] + m.height))
    right = wp.vec3(x - half, y - cy, p[2] - wp.clamp(p[2], b[3], b[3] + m.height))
    side = wp.where(wp.length_sq(left) < wp.length_sq(right), left, right)
    # Orthogonal projection onto the sloped parallelogram at +/- depth.
    w = wp.clamp(x, -half, half)
    h = wp.clamp(z - slope * w, 0.0, m.height)
    w = wp.clamp((x + slope * (z - h)) / (1.0 + slope * slope), -half, half)
    back = wp.vec3(x - w, y - wp.where(y < 0.0, -deep, deep), z - h - slope * w)
    return floor, side, back


@wp.kernel(enable_backward=False)
def drive(m: Model, s: State, action: wp.array2d[float]):
    e = wp.tid()
    # Finite jaw travel. The two pneumatic clamps have a 35 ms time constant.
    jaw = s.jaw[e]
    x = wp.clamp(jaw[0] + 0.75 * m.dt * action[e, 4], -0.12, 0.12)
    lift = wp.clamp(jaw[1] + 0.25 * m.dt * action[e, 3], 0.0, 1.25 * m.lift)
    s.jaw[e] = wp.vec4(x, lift, (x - jaw[0]) / m.dt, (lift - jaw[1]) / m.dt)
    target = (wp.vec2(action[e, 0], action[e, 1]) + wp.vec2(1.0)) * (0.5 * m.compression)
    s.normal[e] += (target - s.normal[e]) * (m.dt / (0.035 + m.dt))

    # A single metered hopper drives successive outlets. A blocked request
    # occupies one feed slot and is retried while the valve remains open.
    i = s.admitted[e]
    rate = 0.5 * (1.0 + action[e, 2]) * m.rate
    if i == m.n or rate == 0.0:
        return
    phase = s.meter[e] + rate * m.dt
    if phase < 1.0:
        s.meter[e] = phase
        return
    p = m.source[i]
    floor, side, back = _nearest(m, s.bag[e], p)
    gap = m.radius + 0.006
    blocked = wp.min(wp.min(wp.length_sq(floor), wp.length_sq(side)), wp.length_sq(back)) < gap * gap
    for j in range(i):
        if wp.length_sq(s.q[e * m.n + j] - p) < 4.0 * m.radius * m.radius:
            blocked = True
            break
    if blocked:
        s.meter[e] = 1.0
        s.blocked[e] = 1
        return
    k = e * m.n + i
    s.q[k] = p
    s.v[k] = m.velocity[i]
    s.active[k] = 1
    s.meter[e] = phase - 1.0
    s.admitted[e] = i + 1


@wp.kernel(enable_backward=False)
def pairs(m: Model, s: State):
    # Same finite-grain law as grain_contacts._normal_forces. For short
    # rows a fixed-order scan avoids grid construction and atomic sums.
    e, i = wp.tid()
    n = s.admitted[e]
    if i >= n:
        return
    k = e * m.n + i
    p = s.q[k]
    v = s.v[k]
    diameter = 2.0 * m.radius
    force = wp.vec3(0.0)
    for j in range(e * m.n, e * m.n + n):
        d = p - s.q[j]
        d2 = wp.length_sq(d)
        if 1.0e-16 < d2 and d2 < diameter * diameter:
            distance = wp.sqrt(d2)
            normal = d / distance
            speed = wp.dot(v - s.v[j], normal)
            force += wp.max(0.0, m.stiffness * (diameter - distance) - m.damping * speed) * normal
    s.pair[k] = force


@wp.func
def _contact(m: Model, d: wp.vec3, v: wp.vec3):
    distance = wp.length(d)
    n = d / wp.max(1.0e-9, distance)
    speed = wp.dot(n, v)
    f = wp.max(0.0, 2.0 * m.stiffness * (m.radius - distance) - 1.1 * m.damping * speed)
    tangent = v - speed * n
    drag = wp.min(0.10 * m.mass / m.dt, m.friction * f / wp.max(wp.length(tangent), 1.0e-8))
    return f * n - drag * tangent


@wp.func
def _wall(m: Model, b: wp.vec4, w: wp.vec4, p: wp.vec3, v: wp.vec3, d: wp.vec3):
    if wp.length_sq(d) < m.radius * m.radius:
        t = _fraction(p[0] - d[0] - b[0], m.width)
        relative = v - wp.vec3(w[0], w[1], _floor(w, t))
        f = _contact(m, d, relative)
        return wp.vec4(f[0], f[1], (1.0 - t) * f[2], t * f[2])
    return wp.vec4(0.0)


@wp.kernel(enable_backward=False)
def grains(m: Model, s: State):
    e, i = wp.tid()
    if i >= s.admitted[e]:
        return
    k = e * m.n + i
    p = s.q[k]
    v = s.v[k]
    b = s.bag[e]
    w = s.speed[e]
    floor, side, back = _nearest(m, b, p)
    f = _wall(m, b, w, p, v, floor) + _wall(m, b, w, p, v, side) + _wall(m, b, w, p, v, back)
    s.reaction[k] = -f
    force = s.pair[k] + wp.vec3(f[0], f[1], f[2] + f[3] - m.mass * 9.81)
    if p[2] < m.radius:
        force += _contact(m, wp.vec3(0.0, 0.0, wp.max(p[2], 1.0e-7)), v)
    v += (m.dt / m.mass) * force
    s.v[k] = v
    s.q[k] = p + m.dt * v

@wp.kernel(enable_backward=False)
def sum_reactions(m: Model, s: State, partial: wp.array2d[wp.vec4]):
    # Reduce long rows in two passes, with no unordered atomic summation.
    e, lane = wp.tid()
    load = wp.vec4(0.0)
    for j in range(lane, s.admitted[e], partial.shape[1]):
        load += s.reaction[e * m.n + j]
    partial[e, lane] = load


@wp.kernel(enable_backward=False)
def bag(m: Model, s: State, partial: wp.array2d[wp.vec4]):
    e = wp.tid()
    b = s.bag[e]
    w = s.speed[e]
    jaw = s.jaw[e]
    mass = 0.5 * m.bag_mass
    load = wp.vec4(0.0)
    if partial:
        for j in range(partial.shape[1]):
            load += partial[e, j]
    else:
        for i in range(e * m.n, e * m.n + s.admitted[e]):
            load += s.reaction[i]
    s.load[e] = load

    # Finite shear and stretch of the two suspended panels. Only the
    # transverse (y, z) traction consumes the pad's x-normal friction cone.
    shear = 90.0 * (b[3] - b[2]) + 0.5 * (w[3] - w[2])
    force = load + wp.vec4(0.0, 0.0, shear - 9.81 * mass, -shear - 9.81 * mass)
    lost = s.lost[e]
    peak = s.peak[e]
    demand = wp.vec2(0.0)
    for j in range(2):
        index = j + 2
        if lost[j] == 0:
            d = wp.vec3(jaw[0] - b[0], -b[1], m.height + m.rest + jaw[1] - b[index])
            dv = wp.vec3(jaw[2] - w[0], -w[1], jaw[3] - w[index])
            axis = wp.normalize(d)
            # Cubic hardening of a taut panel. A slack panel cannot push.
            stretch = wp.max(0.0, wp.length(d) - m.height)
            elastic = (140.0 + 600000.0 * stretch * stretch) * stretch
            tension = wp.where(stretch > 0.0, wp.max(0.0, elastic + 5.0 * wp.dot(axis, dv)), 0.0)
            # A tilted bottom rotates the upper shear anchor about the y axis.
            arm = m.height / m.width
            dx = d[0] + arm * (b[3] - b[2])
            vx = dv[0] + arm * (w[3] - w[2])
            lateral = 25.0 * dx + 3.0 * vx
            fx = lateral + tension * axis[0]
            fy = 25.0 * d[1] + 3.0 * dv[1] + tension * axis[1]
            fz = tension * axis[2]
            traction = wp.sqrt(fy * fy + fz * fz)
            peak[j] = wp.max(peak[j], traction)
            if traction > m.grip_mu * s.normal[e][j] or s.normal[e][j] <= 0.001:
                lost[j] = 1
            else:
                demand[j] = traction
                force[0] += fx
                force[1] += fy
                force[index] += fz
                # The shear moment is a couple with zero net vertical force.
                force[2] += arm * lateral
                force[3] -= arm * lateral
        if b[index] < 0.0:
            ground = wp.max(0.0, -2000.0 * b[index] - 10.0 * w[index])
            force[index] += ground
            friction = wp.min(0.5 * ground / wp.max(1.0e-8, wp.length(wp.vec2(w[0], w[1]))),
                              0.5 * mass / m.dt)
            force[0] -= friction * w[0]
            force[1] -= friction * w[1]
    s.lost[e] = lost
    s.peak[e] = peak
    s.demand[e] = demand
    w += (m.dt / mass) * wp.vec4(0.5 * force[0], 0.5 * force[1], force[2], force[3])
    s.speed[e] = w
    s.bag[e] = b + m.dt * w


@wp.kernel(enable_backward=False)
def measure(m: Model, s: State, dt: float, obs: wp.array2d[float], reward: wp.array[float],
            success: wp.array[wp.bool], failure: wp.array[wp.bool]):
    e = wp.tid()
    b = s.bag[e]
    w = s.speed[e]
    jaw = s.jaw[e]
    n = s.admitted[e]
    inside = int(0)
    spill = int(0)
    center = wp.vec3(0.0)
    valid = wp.isfinite(b) and wp.isfinite(w)
    for i in range(e * m.n, e * m.n + n):
        p = s.q[i]
        valid = valid and wp.isfinite(p) and wp.isfinite(s.v[i])
        x = p[0] - b[0]
        y = p[1] - b[1]
        z = p[2] - _floor(b, _fraction(x, m.width))
        if wp.abs(x) < 0.5 * m.width and wp.abs(y) < 0.5 * m.depth and z >= 0.0 and z < m.height:
            inside += 1
            center += wp.vec3(x, z, s.v[i][0])
        elif p[2] <= 1.5 * m.radius:
            spill += 1
    center /= float(wp.max(1, inside))
    fill = float(inside) / float(m.n)
    bottom = wp.min(b[2], b[3])
    lift = wp.clamp((bottom - m.rest) / (0.75 * m.lift), 0.0, 1.0)
    # Horizontal path length of the loaded grain centre of mass. No credit
    # for moving an empty container or for stationary time at the target.
    if inside == m.n and lift == 1.0:
        s.travel[e] += dt * wp.abs(center[2])
    agitation = wp.min(1.0, s.travel[e] / 0.4)
    lost = s.lost[e]
    failed = lost[0] != 0 or lost[1] != 0 or spill > 0 or not valid
    settled = wp.abs(b[0]) < 0.012 and wp.length(w) < 0.035 and wp.abs(center[2]) < 0.03
    success[e] = not failed and inside == m.n and lift == 1.0 and agitation == 1.0 and settled
    failure[e] = failed
    # Potential differences pay for delivered material, retained elevation
    # and actual loaded motion. A lost grip forfeits the carried load.
    # Pay for actual centering and settling after loaded agitation. The
    # potential difference removes this credit again if the bag drifts.
    residual = wp.abs(b[0]) / 0.012 + wp.length(w) / 0.035 + wp.abs(center[2]) / 0.03
    stability = fill * lift * agitation / (1.0 + residual)
    value = 6.0 * fill + 8.0 * fill * lift + 4.0 * agitation + 2.0 * stability
    if failed:
        value = -2.0
    effort = wp.length_sq(s.normal[e]) / (2.0 * m.compression * m.compression)
    reward[e] = value - s.potential[e] - dt * (0.02 * effort + 0.2 * float(s.blocked[e]))
    s.potential[e] = value
    s.tick[e] += 1

    obs[e, 0] = jaw[0] / 0.12
    obs[e, 1] = jaw[1] / m.lift
    obs[e, 2] = jaw[2] / 0.75
    obs[e, 3] = jaw[3] / 0.25
    obs[e, 4] = (b[0] - jaw[0]) / m.width
    obs[e, 5] = b[1] / m.depth
    obs[e, 6] = (b[2] - m.rest) / m.lift
    obs[e, 7] = (b[3] - m.rest) / m.lift
    for i in range(4):
        obs[e, 8 + i] = w[i]
    for j in range(2):
        obs[e, 12 + j] = s.demand[e][j] * 0.1
        obs[e, 14 + j] = 1.0 - float(lost[j])
        obs[e, 24 + j] = s.normal[e][j] / m.compression
    obs[e, 16] = float(n) / float(m.n)
    obs[e, 17] = fill
    obs[e, 18] = float(spill) / float(m.n)
    obs[e, 19] = float(s.blocked[e])
    obs[e, 20] = center[0] / m.width
    obs[e, 21] = center[1] / m.height
    obs[e, 22] = -(s.load[e][2] + s.load[e][3]) * 0.1
    obs[e, 23] = agitation
    obs[e, 26] = s.meter[e]
    obs[e, 27] = center[2]
