"""Two-way fragment interaction with two open vessels and a muddler."""

import warp as wp

from litchisim.engine.backend.custom.stock_contact import accumulate, f_contact
from litchisim.engine.backend.custom.stock_topology import SLOTS, Solid

from .motion import HEAD, HEIGHT, RADIUS, PAPER, PAPER_BASE, PAPER_RADIUS, PAPER_HEIGHT

RECEIVER = wp.constant(wp.vec3(*PAPER))
PAPER_SLOPE = (PAPER_RADIUS - PAPER_BASE) / PAPER_HEIGHT


@wp.func
def axis(r: wp.vec3):
    return wp.vec3(r[0], r[1], 0.0)


@wp.func
def corner(dr: float, dz: float, radial: wp.vec3, up: wp.vec3):
    # Signed distance to an axisymmetric corner. Both normals face out of material.
    if dr > 0.0 and dz > 0.0:
        offset = dr * radial + dz * up
        return wp.length(offset), wp.normalize(offset)
    if dr > dz:
        return dr, radial
    return dz, up


@wp.func
def load(
    d: float,
    n: wp.vec3,
    radius: float,
    v: wp.vec3,
    k: float,
    mu: float,
):
    if d < radius:
        return f_contact(n, radius - d, v, k, mu)
    return wp.vec3()


@wp.func
def wall(
    x: wp.vec3,
    radius: float,
    velocity: wp.vec3,
    young: float,
    interior: bool,
    base: float,
    mouth: float,
    height: float,
    thickness: float,
    floor: float,
    bead: float,
):
    # Finite, open shell in coordinates relative to the inside floor.
    z = x[2]
    a = axis(x)
    r = wp.length(a)
    if z > height + bead + radius or (
        not interior and (z < -floor - radius or r > mouth + thickness + bead + radius)
    ):
        return wp.vec3()
    radial = wp.normalize(a)
    up = wp.vec3(0.0, 0.0, 1.0)
    slope = (mouth - base) / height
    wall_r = base + slope * wp.clamp(z, 0.0, height)
    dr = r - wall_r
    force = wp.vec3()
    # Use the fragment centre to resolve the side of a thin wall when a
    # press drives a surface sample across the shell's midplane.
    if not interior and z < -0.5 * floor:
        d, n = corner(r - base - thickness, -floor - z, radial, -up)
        return load(d, n, radius, velocity, young, 0.37)
    if interior or dr < 0.5 * thickness:
        force += load(z, up, radius, velocity, young, 0.39)
    # Only the annular bead extends beyond the end of the wall.
    lip_z = height - 0.5 * thickness
    if z > lip_z:
        # Measure in the radial plane even on the axis, where the radial
        # unit vector is zero and cannot encode distance to the ring.
        lip_r = r - mouth - 0.5 * thickness
        distance = wp.length(wp.vec2(lip_r, z - lip_z))
        offset = radial * lip_r + up * (z - lip_z)
        force += load(
            distance - bead,
            wp.normalize(offset),
            radius,
            velocity,
            young,
            0.27,
        )
    elif dr > -radius * (1.0 + wp.abs(slope)):
        scale = 1.0 / wp.sqrt(1.0 + slope * slope)
        normal = (radial - slope * up) * scale
        if interior or dr < 0.5 * thickness:
            force += load(-dr * scale, -normal, radius, velocity, young, 0.27)
        else:
            force += load(
                (dr - thickness) * scale, normal, radius, velocity, young, 0.27
            )
    return force


@wp.func
def in_paper(p: wp.vec3):
    r = PAPER_BASE + PAPER_SLOPE * p[2]
    return p[2] > 0.0 and p[2] < PAPER_HEIGHT and wp.length_sq(axis(p)) < r * r


@wp.func
def paper_wall(
    center: wp.vec3, x: wp.vec3, speed: wp.vec3, radius: float, young: float
):
    p = x - RECEIVER
    if wp.length_sq(p) > 0.125 * 0.125:
        return wp.vec3()
    return wall(
        p,
        radius,
        speed,
        young,
        in_paper(center - RECEIVER),
        PAPER_BASE,
        PAPER_RADIUS,
        PAPER_HEIGHT,
        0.001,
        0.004,
        0.0016,
    )


@wp.func
def piston(
    x: wp.vec3,
    radius: float,
    velocity: wp.vec3,
    young: float,
):
    # Base of local +Z is the flat, pressing face.
    a = axis(x)
    r = wp.length(a)
    z = x[2]
    if z < -radius or z > 0.224 + radius or r > HEAD + radius:
        return wp.vec3()
    up = wp.vec3(0.0, 0.0, 1.0)
    radial = wp.normalize(a)
    d, n = corner(r - HEAD, wp.abs(z - 0.010) - 0.010, radial, wp.sign(z - 0.010) * up)
    if z > 0.010 and r - 0.008 < d:
        d = r - 0.008
        n = radial
    return load(d, n, radius, velocity, young, 0.34)


@wp.func
def wet_contact(
    center: wp.vec3,
    x: wp.vec3,
    speed: wp.vec3,
    radius: float,
    poses: wp.array(dtype=wp.transform),
    vels: wp.array(dtype=wp.spatial_vector),
    e: int,
    young_stiff: float,
    weight: float,
    feedback: wp.array(dtype=wp.spatial_vector),
):
    """Force at one quadrature sample. Average the opposite wrench over substeps."""
    total = paper_wall(center, x, speed, radius, young_stiff)
    for side in range(2):
        k = e * 3 + 1 + side
        offset = x - wp.transform_get_translation(poses[k])
        reach = 0.155 + 0.08 * float(side)
        if wp.length_sq(offset) < reach * reach:
            rot = wp.transform_get_rotation(poses[k])
            local = wp.quat_rotate_inv(rot, offset)
            v = (
                speed
                - wp.spatial_top(vels[k])
                - wp.cross(wp.spatial_bottom(vels[k]), offset)
            )
            relative = wp.quat_rotate_inv(rot, v)
            contact = wp.vec3()
            if side == 0:
                c = wp.quat_rotate_inv(
                    rot, center - wp.transform_get_translation(poses[k])
                )
                interior = (
                    c[2] > 0.0
                    and c[2] < HEIGHT - 0.003
                    and wp.length_sq(axis(c)) < RADIUS * RADIUS
                )
                contact = wall(
                    local,
                    radius,
                    relative,
                    young_stiff,
                    interior,
                    RADIUS,
                    RADIUS,
                    HEIGHT,
                    0.0022,
                    0.006,
                    0.0011,
                )
            else:
                contact = piston(local, radius, relative, young_stiff)
            if wp.length_sq(contact) > 0.0:
                force = wp.quat_rotate(rot, contact)
                reaction = -weight * force
                wp.atomic_add(
                    feedback, k, wp.spatial_vector(reaction, wp.cross(offset, reaction))
                )
                total += force
    return total


@wp.kernel
def buoyancy(
    b: Solid,
    poses: wp.array(dtype=wp.transform),
    vels: wp.array(dtype=wp.spatial_vector),
    state: wp.array2d(dtype=float),
    sample: wp.array2d(dtype=float),
    density: float,
    weight: float,
    feedback: wp.array(dtype=wp.spatial_vector),
):
    """Hydrostatics and drag on each living fragment. Accumulate displacement in both cups."""
    j = wp.tid()
    mass = b.mass[j]
    if mass <= 0.0:
        return
    e = j // (2 * SLOTS)
    k = e * 3 + 1
    paper = b.pos[j] - RECEIVER
    receiver = in_paper(paper)
    off = b.pos[j] - wp.transform_get_translation(poses[k])
    n = wp.vec3(state[e, 0], state[e, 1], state[e, 2])
    depth = state[e, 3] - wp.dot(off, n)
    if receiver:
        if state[e, 6] <= 1.0e-10:
            return
        n = wp.vec3(0.0, 0.0, 1.0)
        depth = state[e, 4] - paper[2]
    else:
        if state[e, 5] <= 1.0e-10:
            return
        p = wp.quat_rotate_inv(wp.transform_get_rotation(poses[k]), off)
        if p[2] < 0.0 or p[2] > HEIGHT or wp.length_sq(axis(p)) > RADIUS * RADIUS:
            return
    # Integrate a uniform column whose height is the fragment's projected span.
    half = 0.5 * wp.cw_mul(b.upper[j] - b.lower[j], wp.vec3(1.0) + b.strain[j])
    span = wp.max(1.0e-5, wp.dot(half, wp.abs(wp.quat_rotate_inv(b.rot[j], n))))
    frac = wp.clamp(0.5 + 0.5 * depth / span, 0.0, 1.0)
    if frac <= 0.0:
        return
    volume = frac * mass / density
    wp.atomic_add(sample, e, wp.where(receiver, 17, 14), weight * volume)
    r = -n * span * (1.0 - frac)
    u = wp.vec3()
    if not receiver:
        u = wp.spatial_top(vels[k]) + wp.cross(wp.spatial_bottom(vels[k]), off + r)
    delta = u - b.vel[j] - wp.cross(b.spin[j], r)
    force = 1000.0 * volume * (9.81 * n + (4.0 + 15.0 * wp.length(delta)) * delta)
    accumulate(b, j, r, force)
    if receiver:
        return
    reaction = -weight * force
    wp.atomic_add(feedback, k, wp.spatial_vector(reaction, wp.cross(off + r, reaction)))


@wp.kernel
def express(
    b: Solid,
    poses: wp.array(dtype=wp.transform),
    sample: wp.array2d(dtype=float),
    state: wp.array2d(dtype=float),
    exported: wp.array(dtype=float),
):
    """Debit expressed liquid from the contents, scaling inertia at fixed shape."""
    e = wp.tid()
    output = state[e, 8] * 1000.0
    loss = output - exported[e]
    if loss <= 0.0:
        return
    exported[e] = output
    inverse = wp.transform_inverse(poses[3 * e + 1])
    mass = float(0.0)
    for j in range(e * 2 * SLOTS, (e * 2 + 1) * SLOTS):
        if b.mass[j] > 0.0:
            y = wp.transform_point(inverse, b.pos[j])
            if y[2] > 0.0 and y[2] < HEIGHT and wp.length_sq(axis(y)) < RADIUS * RADIUS:
                mass += b.mass[j]
    if mass > loss:
        # Record the in-glass mass immediately before extraction as a diagnostic.
        sample[e, 16] = mass
        ratio = 1.0 - loss / mass
        for j in range(e * 2 * SLOTS, (e * 2 + 1) * SLOTS):
            if b.mass[j] > 0.0:
                y = wp.transform_point(inverse, b.pos[j])
                if (
                    y[2] > 0.0
                    and y[2] < HEIGHT
                    and wp.length_sq(axis(y)) < RADIUS * RADIUS
                ):
                    b.mass[j] = b.mass[j] * ratio
                    b.inertia[j] = b.inertia[j] * ratio
