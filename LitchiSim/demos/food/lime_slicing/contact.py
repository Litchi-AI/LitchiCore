"""Soft contact at retained surface samples, paired arm loads and body motion."""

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


@wp.func
def box_normal(local: wp.vec3, half: wp.vec3):
    d = wp.abs(local) - half
    vec = local - wp.vec3(
        wp.clamp(local[0], -half[0], half[0]),
        wp.clamp(local[1], -half[1], half[1]),
        wp.clamp(local[2], -half[2], half[2]),
    )
    axis = wp.where(d[0] > d[1], 0, 1)
    if d[2] > d[axis]:
        axis = 2
    dist = wp.length(vec)
    if dist > 0.000001:
        return vec / dist, dist
    vec[axis] = wp.where(local[axis] > 0.0, 1.0, -1.0)
    return vec, d[axis]


@wp.func
def _contact(
    a: int,
    k: int,
    v: Volume,
    b: Solid,
    tools: wp.array[wp.transform],
    toolvel: wp.array[wp.spatial_vector],
    pad: wp.array2d(dtype=wp.vec3),
    board: wp.vec3,
    mu: float,
    young: float,
    weight: float,
    diagnostic: wp.array2d(dtype=float),
    rind: wp.array[int],
    patch: float,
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
    # A layer of compressible pulp under the stiffer rind. Stiffness scales
    # with sample area, in N/m, and surface depth is bounded by one cell.
    radius = wp.clamp(phi, 0.27 * h, 0.86 * h)
    stiffness = young * h * h / 0.012 * (1.0 + 0.85 * float(rind[k]))
    plane = wp.where(
        wp.abs(x[0]) <= board[0] and wp.abs(x[1]) <= board[1], 0.0, -2.0 * board[2]
    )
    overlap = plane + radius - x[2]
    if overlap > 0.0:
        force = f_contact(wp.vec3(0.0, 0.0, 1.0), overlap, speed, stiffness, mu)
        accumulate(b, j, r, force)
        # Finite contact patch. A viscoelastic peel resists rolling even at
        # zero slip. Bound the opposing moment by a 1.5 mm pressure offset.
        omega = b.spin[j]
        drag = -0.0015 * force[2] * omega / wp.max(1.8, wp.length(omega))
        wp.atomic_add(b.load, j, wp.spatial_vector(wp.vec3(), drag))
        wp.atomic_max(diagnostic, e, 0, overlap)
    for tool in range(2):
        idx = 2 * e + tool
        X = tools[idx]
        p = wp.transform_point(wp.transform_inverse(X), x)
        arm = x - wp.transform_get_translation(X)
        rel = (
            speed
            - wp.spatial_top(toolvel[idx])
            - wp.cross(wp.spatial_bottom(toolvel[idx]), arm)
        )
        force = wp.vec3()
        if tool == 1:
            if (
                p[2] > 0.015
                or p[2] < -0.046
                or wp.abs(p[0]) > 0.039
                or wp.abs(p[1]) > 0.044
            ):
                continue
            for u in range(pad.shape[0]):
                norm, dist = box_normal(p - pad[u, 0], pad[u, 1])
                if dist < radius:
                    force += f_contact(
                        wp.transform_vector(X, norm),
                        radius - dist,
                        rel,
                        stiffness,
                        1.08,
                    )
                    wp.atomic_max(diagnostic, e, 1, radius - dist)
        else:
            if (
                wp.abs(p[0]) > 0.004
                or wp.abs(p[1]) > 0.091
                or p[2] < -radius
                or p[2] > 0.063
            ):
                continue
            z = wp.max(p[2], 0.0)
            mn = -0.00006 - 0.00164 * wp.min(1.0, z / 0.012)
            mx = 0.00006 + 0.00024 * z / 0.063
            d = wp.max(mn - p[0], p[0] - mx)
            if d >= radius:
                continue
            slope = wp.where(z < 0.012, 0.00164 / 0.012, 0.0)
            normal = wp.where(
                mn - p[0] > p[0] - mx,
                wp.vec3(-1.0, 0.0, -slope),
                wp.vec3(1.0, 0.0, -0.00024 / 0.063),
            )
            if -p[2] > d:
                normal = wp.vec3(0.0, 0.0, -1.0)
                d = -p[2]
            # Two opposing flanks compress the opened faces. Intact material
            # loads the edge as well, including when cutting is disabled.
            force = f_contact(
                wp.transform_vector(X, wp.normalize(normal)),
                radius - d,
                rel,
                stiffness * 0.27,
                0.12,
            )
            wp.atomic_max(diagnostic, e, 2, radius - d)
        if wp.length_sq(force) > 0.0:
            accumulate(b, j, r, force)
            wp.atomic_add(
                v.probe,
                e,
                tool + 1,
                wp.spatial_vector(-force, wp.cross(arm, -force)) * weight,
            )
    # Surface quadrature on both bodies, half the pressure on each pass.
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
        if d <= 0.0:
            continue
        motion = velocity(b, j, reach)
        normal = wp.quat_rotate(b.rot[other], n)
        rel = motion - velocity(b, other, sep)
        # A thick citrus peel supports a finite, damped contact patch
        # against its neighbours. Opposing rolling moments conserve momentum.
        depth = d
        if patch > 0.0:
            depth -= 0.0032 * wp.dot(normal, rel)
        force = f_contact(normal, depth, rel, 0.58 * stiffness, 0.36)
        if patch > 0.0:
            omega = b.spin[j] - b.spin[other]
            pressure = wp.max(0.0, wp.dot(normal, force))
            roll = -patch * pressure * omega / wp.max(0.45, wp.length(omega))
            wp.atomic_add(b.load, j, wp.spatial_vector(wp.vec3(), roll))
            wp.atomic_add(b.load, other, wp.spatial_vector(wp.vec3(), -roll))
        accumulate(b, j, reach, force)
        accumulate(b, other, sep, -force)
        wp.atomic_max(diagnostic, e, 3, d)


@wp.kernel
def contacts(
    v: Volume,
    b: Solid,
    tools: wp.array[wp.transform],
    toolvel: wp.array[wp.spatial_vector],
    pad: wp.array2d(dtype=wp.vec3),
    board: wp.vec3,
    mu: float,
    young: float,
    weight: float,
    diagnostic: wp.array2d(dtype=float),
    rind: wp.array[int],
    patch: float,
    width: int,
):
    a, lane = wp.tid()
    for index in range(lane, v.surface_count[a], width):
        k = v.surface[a, index]
        _contact(
            a,
            k,
            v,
            b,
            tools,
            toolvel,
            pad,
            board,
            mu,
            young,
            weight,
            diagnostic,
            rind,
            patch,
        )


@wp.kernel
def transfer(
    v: Volume,
    tools: wp.array[wp.transform],
    links: wp.array[int],
    com: wp.array2d(dtype=wp.vec3),
    reaction: wp.array2d(dtype=wp.spatial_vector),
):
    e, a = wp.tid()
    load = v.probe[e, a + 1]
    if a == 0:
        load += v.probe[e, 0]
    j = links[a]
    r = wp.transform_get_translation(tools[2 * e + a]) - com[e, j]
    f = wp.spatial_top(load)
    reaction[e, j] = wp.spatial_vector(f, wp.spatial_bottom(load) + wp.cross(r, f))
