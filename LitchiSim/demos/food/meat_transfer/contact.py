"""Compliant surface quadrature against a block, blade, fingertips and basin."""

import warp as wp

from litchisim.engine.backend.custom.stock_contact import (
    accumulate,
    f_contact,
    sample,
    surface_point,
)
from litchisim.engine.backend.custom.stock_topology import (
    SLOTS,
    Solid,
    Volume,
    material,
    relative,
    velocity,
)

from .model import BED, BOARD, BOWL, FLOOR, RIM, SPAN, WALL, WIDTH


@wp.kernel
def sample_hands(
    prev: wp.array[wp.transform],
    xp: wp.array2d[wp.vec3],
    xr: wp.array2d[wp.mat33],
    ids: wp.array[int],
    hz: float,
    pose: wp.array[wp.transform],
    vel: wp.array[wp.spatial_vector],
):
    i = wp.tid()
    e = i // ids.shape[0]
    j = ids[i % ids.shape[0]]
    r = wp.quat_from_matrix(xr[e, j])
    x = xp[e, j]
    last = prev[i]
    dq = r * wp.quat_inverse(wp.transform_get_rotation(last))
    if dq[3] < 0.0:
        dq = -dq
    vel[i] = wp.spatial_vector(
        (x - wp.transform_get_translation(last)) * hz,
        wp.vec3(dq[0], dq[1], dq[2]) * (2.0 * hz),
    )
    pose[i] = wp.transform(x, r)
    prev[i] = pose[i]


@wp.kernel
def cutting(tools: wp.array[wp.transform], enabled: wp.array[int], mask: wp.array[int]):
    # A tangential scrape at the block wedges underneath the tissue. There is
    # no backing force to fracture the freely supported lower face in shear.
    e = wp.tid()
    t = tools[2 * e]
    d = wp.transform_vector(t, wp.vec3(0.0, 0.0, 1.0))
    slide = wp.abs(d[2]) < 0.22 and wp.transform_get_translation(t)[2] < 0.004
    mask[e] = wp.where(slide, 0, enabled[e])


@wp.func
def support(x: wp.vec3):
    up = wp.vec3(0.0, 0.0, 1.0)
    u = wp.vec2(x[0] - wp.static(BOARD[0]), x[1] - wp.static(BOARD[1]))
    if wp.length(u) < wp.static(BOARD[2]):
        return up, x[2]
    # Flat bottom, tapered wall and rolled lip of a spun steel bowl.
    u = wp.vec2(x[0] - wp.static(BOWL[0]), x[1] - wp.static(BOWL[1]))
    r = wp.length(u)
    z = x[2] - FLOOR
    if r <= RIM + 0.005 and z < WALL + 0.006:
        slope = (RIM - BED) / WALL
        normal = wp.vec3(-u[0], -u[1], slope * r)
        side = (BED + slope * z - r) / wp.sqrt(1.0 + slope * slope)
        if z >= WALL and r > RIM - 0.006:
            n = wp.vec3((r - RIM) * u[0] / r, (r - RIM) * u[1] / r, z - WALL)
            return wp.normalize(n), wp.length(n) - 0.0025
        if side < z - 0.003:
            return wp.normalize(normal), side
        return up, z - 0.003
    return up, z


@wp.func
def bevel(p: wp.vec3, radius: float, side: int):
    # Distance to the two flanks of a single-bevel Chinese cleaver.
    z = wp.clamp(p[2], 0.0, WIDTH)
    top = 0.00008 + 0.00202 * wp.min(1.0, z / 0.016)
    base = -0.00008 - 0.00020 * z / WIDTH
    d = wp.max(p[0] - top, base - p[0])
    slope = wp.where(z < 0.016, 0.00202 / 0.016, 0.0)
    n = wp.where(
        p[0] - top >= base - p[0],
        wp.vec3(1.0, 0.0, -slope),
        wp.vec3(-1.0, 0.0, -0.00020 / WIDTH),
    )
    if -p[2] > d:
        n = wp.vec3(0.0, 0.0, -1.0)
        d = -p[2]
    if p[2] - WIDTH > d:
        n = wp.vec3(0.0, 0.0, 1.0)
        d = p[2] - WIDTH
    if wp.abs(p[1]) - SPAN * 0.5 > d:
        n = wp.vec3(0.0, wp.sign(p[1]), 0.0)
        d = wp.abs(p[1]) - SPAN * 0.5
    # A sample compressed past the middle of the thin blade can switch
    # nearest faces in a single tick. Track which face it approached
    # until it clears the blade. Leave the cutting edge free to separate
    # material, with independent contact histories on either side.
    if p[2] > 0.001 and p[2] < WIDTH and wp.abs(p[1]) < SPAN * 0.5:
        if side == 0:
            side = wp.where(n[0] > 0.0, 1, wp.where(n[0] < 0.0, -1, 0))
        elif n[0] * float(side) < 0.0:
            if side < 0:
                n = wp.vec3(-1.0, 0.0, -0.00020 / WIDTH)
                d = base - p[0]
            else:
                n = wp.vec3(1.0, 0.0, -slope)
                d = p[0] - top
    else:
        side = 0
    return wp.normalize(n), radius - d, side


@wp.func
def collide(
    normal: wp.vec3,
    d: float,
    rel: wp.vec3,
    k: float,
    mu: float,
    slip: wp.vec3,
    dt: float,
):
    # A finite contact patch stiffens under compression. Extra normal
    # dissipation on impact falls away near rest to avoid tensile force.
    u = wp.clamp((d - 0.0007) / 0.0015, 0.0, 1.5)
    stiffness = k * (1.0 + u * u)
    vn = wp.dot(rel, normal)
    t = rel - normal * vn
    visc = 0.001 + 0.0026 * wp.clamp(-vn / 0.5, 0.0, 1.0)
    pressure = stiffness * wp.max(0.0, d - visc * vn)
    # Integrate tangential compliance at the surface quadrature point.
    # Return mapping onto the Coulomb disk retains static traction at rest.
    tangent = slip - wp.dot(slip, normal) * normal + t * dt
    damping = 0.0028
    trial = tangent + damping * t
    kt = k * 0.46
    radius = mu * pressure / kt
    friction = trial * wp.min(1.0, radius / wp.max(wp.length(trial), 1.0e-12))
    tangent = tangent * wp.min(1.0, radius / wp.max(wp.length(tangent), 1.0e-12))
    return pressure * normal - kt * friction, tangent


@wp.func
def rolling_patch(
    spin: wp.vec3,
    pressure: float,
    angle: wp.vec3,
    stiffness: float,
    dt: float,
    lever: float,
):
    # A finite patch can carry a moment even at zero angular velocity.
    # Store the recoverable rotation up to the eccentricity allowed by
    # the compressive load. The contact releases when that load vanishes.
    angle += dt * spin
    kn = stiffness * 0.003 * 0.003
    limit = lever * pressure / kn
    angle *= wp.min(1.0, limit / wp.max(wp.length(angle), 1.0e-12))
    viscous = -0.0025 * pressure * spin / wp.max(1.5, wp.length(spin))
    return viscous * 0.72 - kn * angle, angle


# A wet contact forms under compression and stretches briefly on unloading.
# The finite range stops a nearby surface from attracting a fresh sample.
BRIDGE = 0.00125


@wp.func
def film_force(
    n: wp.vec3,
    d: float,
    rel: wp.vec3,
    old: float,
    dt: float,
    area: float,
    tack: float,
    drag: float,
):
    vn = wp.dot(rel, n)
    tangent = rel - vn * n
    slip = wp.length(tangent)
    opening = wp.max(-d, 0.0)
    # A wetted patch builds over tens of milliseconds. Sliding replaces
    # the patch with fresh material. An opening gap drains the film.
    build = wp.clamp(d / 0.00014, 0.0, 1.0) / 0.026
    loss = slip / 0.006 + wp.min(1.0, opening / BRIDGE) / 0.012
    wet = (old + dt * build) / (1.0 + dt * (build + loss))
    fraction = wp.max(0.0, 1.0 - opening / BRIDGE)
    area_wet = area * wet * fraction * fraction
    # Cap separation and tangential rates to bound the viscous stress.
    pull = area_wet * (tack + drag * wp.clamp(vn, 0.0, 0.18))
    shear = area_wet * drag * wp.min(slip, 0.20)
    force = -n * pull - tangent * (shear / wp.max(slip, 1.0e-7))
    return force, wet, pull, shear


@wp.func
def patch_contact(
    a: int,
    k: int,
    v: Volume,
    b: Solid,
    tools: wp.array[wp.transform],
    toolvel: wp.array[wp.spatial_vector],
    pads: wp.array[wp.transform],
    vel: wp.array[wp.spatial_vector],
    ids: wp.array[int],
    com: wp.array2d[wp.vec3],
    applied: wp.array2d[wp.spatial_vector],
    rolling_memory: wp.array2d[wp.vec3],
    floor_memory: wp.array2d[wp.vec3],
    flank: wp.array2d[wp.int8],
    pair_memory: wp.array2d[wp.vec4],
    pair_angle: wp.array2d[wp.vec3],
    wet: wp.array2d[wp.vec3],
    film: wp.array2d[float],
    tack: float,
    drag: float,
    dt: float,
    mu: float,
    steel: float,
    young: float,
    weight: float,
    diag: wp.array2d[float],
    board: wp.vec4,
    counter_z: float,
):
    e = a // 2
    i = v.cells[k]
    j = v.owner[a, i]
    h = v.pitch
    phi = v.phi[a, i]
    if j < 0 or phi > h * 1.04:
        return
    r = relative(b, j, v.rest[k])
    x = b.pos[j] + r
    speed = velocity(b, j, r)
    radius = wp.clamp(phi, 0.27 * h, 0.86 * h)
    stiffness = young * h * h / 0.012
    normal, dist = support(x)
    rectangular = board[2] > 0.0
    if rectangular:
        normal = wp.vec3(0.0, 0.0, 1.0)
        inside = (
            wp.abs(x[0] - board[0]) < board[2] and wp.abs(x[1] - board[1]) < board[3]
        )
        dist = wp.where(inside, x[2], x[2] - counter_z)
    history = wet[a, k]
    area = h * h
    board_wet = 0.0
    blade_wet = 0.0
    meat_wet = wp.float32(0.0)
    if dist < radius or (history[0] > 0.0 and dist < radius + BRIDGE):
        old = floor_memory[a, k]
        angle = rolling_memory[a, k]
        force, stick = collide(
            normal, wp.max(0.0, radius - dist), speed, stiffness, mu, old, dt
        )
        if dist >= radius:
            force = wp.vec3()
            stick = wp.vec3()
        pressure = wp.dot(force, normal)
        wet_force, board_wet, pull, board_drag = film_force(
            normal, radius - dist, speed, history[0], dt, area * 0.18, tack, drag
        )
        force += wet_force
        wp.atomic_add(film, e, 0, weight * pull)
        wp.atomic_add(film, e, 1, weight * board_drag)
        floor_memory[a, k] = stick
        accumulate(b, j, r, force)
        # A rigid support can shift the centre of pressure to the
        # patch edge. Two conforming pieces share the deformation
        # and use a smaller effective rolling arm.
        resist, angle = rolling_patch(b.spin[j], pressure, angle, stiffness, dt, 0.003)
        rolling_memory[a, k] = angle
        wp.atomic_add(b.load, j, wp.spatial_vector(wp.vec3(), resist))
        wp.atomic_max(diag, e, 0, radius - dist)

    elif history[0] > 0.0:
        rolling_memory[a, k] = wp.vec3()
        floor_memory[a, k] = wp.vec3()

    next_side = 0
    X = tools[2 * e]
    p = wp.transform_point(wp.transform_inverse(X), x)
    if (
        wp.abs(p[0]) < 0.009
        and wp.abs(p[1]) < SPAN * 0.5 + radius
        and p[2] > -radius
        and p[2] < WIDTH + radius
    ):
        previous = int(flank[a, k])
        # When scraping an object off the board, a sphere in contact
        # with the support cannot fit between the knife and the board.
        # Resolve the otherwise ambiguous contact on the upper face.
        if (
            wp.transform_get_translation(X)[2] < radius + 0.0002
            and wp.transform_vector(X, wp.vec3(1.0, 0.0, 0.0))[2] > 0.982
            and p[2] > 0.0
            and p[2] < 0.005
            and (
                rectangular
                or wp.length(wp.vec2(x[0] - wp.static(BOARD[0]), x[1] - wp.static(BOARD[1])))
                < wp.static(BOARD[2])
            )
        ):
            previous = 1
        norm, over, next_side = bevel(p, radius, previous)
        last_wet = wp.where(
            next_side != 0 and next_side == int(flank[a, k]), history[1], 0.0
        )
        if over > 0.0 or (last_wet > 0.0 and over > -BRIDGE):
            arm = x - wp.transform_get_translation(X)
            rel = (
                speed
                - wp.spatial_top(toolvel[2 * e])
                - wp.cross(wp.spatial_bottom(toolvel[2 * e]), arm)
            )
            world_n = wp.transform_vector(X, norm)
            force = wp.vec3()
            if over > 0.0:
                force = f_contact(world_n, over, rel, stiffness * 0.65, steel)
            if next_side != 0:
                extra, blade_wet, tension, resistance = film_force(
                    world_n, over, rel, last_wet, dt, area, tack, drag
                )
                force += extra
                wp.atomic_add(film, e, 2, weight * tension)
                wp.atomic_add(film, e, 3, weight * resistance)
            accumulate(b, j, r, force)
            wp.atomic_add(
                v.probe, e, 1, wp.spatial_vector(-force, wp.cross(arm, -force)) * weight
            )
            wp.atomic_max(diag, e, 2, over)

    if next_side != int(flank[a, k]):
        flank[a, k] = wp.int8(next_side)

    for finger in range(ids.shape[0]):
        idx = e * ids.shape[0] + finger
        P = pads[idx]
        delta = x - wp.transform_get_translation(P)
        if wp.length_sq(delta) > 0.032 * 0.032:
            continue
        axis = wp.transform_vector(P, wp.vec3(0.0, 0.0, -1.0))
        q = delta - axis * wp.clamp(wp.dot(delta, axis), 0.0, 0.019)
        depth = 0.008 + radius - wp.length(q)
        if depth > 0.0:
            rel = (
                speed
                - wp.spatial_top(vel[idx])
                - wp.cross(wp.spatial_bottom(vel[idx]), delta)
            )
            force = f_contact(wp.normalize(q), depth, rel, stiffness, 0.76)
            accumulate(b, j, r, force)
            body = ids[finger]
            reaction = (
                wp.spatial_vector(-force, wp.cross(x - com[e, body], -force)) * weight
            )
            wp.atomic_add(applied, e, body, reaction)
            wp.atomic_add(
                v.probe,
                e,
                2,
                wp.spatial_vector(-force, wp.cross(delta, -force)) * weight,
            )
            wp.atomic_max(diag, e, 1, depth)
    # Surface quadrature on both bodies, half the pressure on each pass.
    memory = pair_memory[a, k]
    old_angle = wp.vec3()
    if memory[3] != 0.0:
        old_angle = pair_angle[a, k]
        pair_angle[a, k] = wp.vec3()
        pair_memory[a, k] = wp.vec4()
    closest = wp.float32(-BRIDGE)
    for slot in range(1, v.live[e, 0] + 1):
        other = v.live[e, slot]
        if other == j:
            continue
        if wp.max(wp.max(b.world_min[other] - x, x - b.world_max[other])) > h:
            continue
        reach = surface_point(v, b, j, a, i, r, phi)
        point = b.pos[j] + reach
        sep = point - b.pos[other]
        if wp.length_sq(sep) > 0.078 * 0.078:
            continue
        local = material(b, other, point)
        if wp.max(wp.max(b.lower[other] - local, local - b.upper[other])) > 0.0:
            continue
        d, n = sample(v, other // SLOTS, other, local)
        same = memory[3] == float(other + 1)
        if d <= 0.0 and (not same or history[2] <= 0.0 or d <= -BRIDGE):
            continue
        motion = velocity(b, j, reach)
        normal = wp.quat_rotate(b.rot[other], n)
        rel = motion - velocity(b, other, sep)
        past = wp.vec3()
        if same:
            past = wp.vec3(memory[0], memory[1], memory[2])
        force = wp.vec3()
        shear = wp.vec3()
        if d > 0.0:
            force, shear = collide(normal, d, rel, 0.8 * stiffness, 0.44, past, dt)
        contact_load = wp.dot(normal, force)
        extra, coverage, cohesion, resistance = film_force(
            normal,
            d,
            rel,
            wp.where(same, history[2], 0.0),
            dt,
            area * 0.65 * 0.5,
            tack,
            drag,
        )
        force += extra
        wp.atomic_add(film, e, 4, weight * cohesion)
        wp.atomic_add(film, e, 5, weight * resistance)
        # Retain the rotation of the same contacting pair only. In a
        # pile, imposing a torque against world spin would drain the
        # angular momentum of fragments rotating together.
        torque, roll = rolling_patch(
            b.spin[j] - b.spin[other],
            contact_load,
            wp.where(same, old_angle, wp.vec3()),
            0.8 * stiffness,
            dt,
            0.002,
        )
        if d > closest:
            pair_angle[a, k] = roll
            meat_wet = coverage
            closest = d
            pair_memory[a, k] = wp.vec4(shear[0], shear[1], shear[2], float(other + 1))
        accumulate(b, j, reach, force)
        accumulate(b, other, sep, -force)
        wp.atomic_add(b.load, j, wp.spatial_vector(wp.vec3(), torque))
        wp.atomic_add(b.load, other, wp.spatial_vector(wp.vec3(), -torque))
        wp.atomic_max(diag, e, 3, d)
    updated = wp.vec3(board_wet, blade_wet, meat_wet)
    if history[0] != board_wet or history[1] != blade_wet or history[2] != meat_wet:
        wet[a, k] = updated


@wp.kernel
def contact(
    v: Volume,
    b: Solid,
    tools: wp.array[wp.transform],
    toolvel: wp.array[wp.spatial_vector],
    pads: wp.array[wp.transform],
    vel: wp.array[wp.spatial_vector],
    ids: wp.array[int],
    com: wp.array2d[wp.vec3],
    applied: wp.array2d[wp.spatial_vector],
    rolling_memory: wp.array2d[wp.vec3],
    floor_memory: wp.array2d[wp.vec3],
    flank: wp.array2d[wp.int8],
    pair_memory: wp.array2d[wp.vec4],
    pair_angle: wp.array2d[wp.vec3],
    wet: wp.array2d[wp.vec3],
    film: wp.array2d[float],
    tack: float,
    drag: float,
    dt: float,
    mu: float,
    steel: float,
    young: float,
    weight: float,
    diag: wp.array2d[float],
    width: int,
):
    a, lane = wp.tid()
    for index in range(lane, v.surface_count[a], width):
        k = v.surface[a, index]
        patch_contact(
            a,
            k,
            v,
            b,
            tools,
            toolvel,
            pads,
            vel,
            ids,
            com,
            applied,
            rolling_memory,
            floor_memory,
            flank,
            pair_memory,
            pair_angle,
            wet,
            film,
            tack,
            drag,
            dt,
            mu,
            steel,
            young,
            weight,
            diag,
            wp.vec4(),
            0.0,
        )


@wp.kernel
def feedback(
    v: Volume,
    tools: wp.array[wp.transform],
    knife: int,
    com: wp.array2d[wp.vec3],
    wrench: wp.array2d[wp.spatial_vector],
    stop: wp.array[int],
    diag: wp.array2d[float],
    peak: wp.array2d[float],
):
    e = wp.tid()
    w = v.probe[e, 0] + v.probe[e, 1]
    f = wp.spatial_top(w)
    r = wp.transform_get_translation(tools[2 * e]) - com[e, knife]
    wrench[e, knife] = wp.spatial_vector(f, wp.spatial_bottom(w) + wp.cross(r, f))
    guide = wp.length(wp.spatial_top(v.probe[e, 2]))
    peak[e, 0] = wp.max(peak[e, 0], wp.length(f))
    peak[e, 1] = wp.max(peak[e, 1], guide)
    if (
        wp.length(f) > 35.0
        or guide > 20.0
        or diag[e, 7] > 0.0
        or diag[e, 8] > 0.002
        or v.flags[2 * e, 1] != 0
        or v.flags[2 * e + 1, 1] != 0
    ):
        stop[e] = 1
