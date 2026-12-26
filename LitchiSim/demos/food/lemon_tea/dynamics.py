"""Position-controlled Frankas and load-limited compliant tool grasps on CUDA."""

import warp as wp

from .motion import BOARD, DT, HEIGHT, PUSH, TABLE

UP = wp.constant(wp.vec3(0.0, 0.0, 1.0))


@wp.func
def angular(q: wp.quat, p: wp.quat):
    r = q * wp.quat_inverse(p)
    return wp.vec3(r[0], r[1], r[2]) * wp.where(r[3] < 0.0, -2.0, 2.0)


@wp.func
def limit(x: wp.vec3, capacity: float):
    return x * wp.min(1.0, capacity / wp.max(wp.length(x), 1.0e-8))


@wp.kernel
def actuate(
    clock: wp.array[int],
    target: wp.array2d[float],
    user: wp.array2d[float],
    manual: wp.array[int],
    limits: wp.array[wp.vec3],
    cmd: wp.array2d[float],
    links: wp.array[wp.transform],
    tips: wp.array[wp.transform],
    palms: wp.array[wp.transform],
    pads: wp.array[wp.transform],
    speed: wp.array[wp.spatial_vector],
    centers: wp.array2d[wp.vec3],
):
    e, a = wp.tid()
    step = wp.min(clock[0], target.shape[0] - 1)
    base = 10 * a
    X = links[base]
    for k in range(8):
        j = 7 * a + k
        if k == 7:
            j = 14 + a
        angle = target[step, j]
        if manual[e] != 0:
            bound = limits[j]
            angle = wp.clamp(
                cmd[e, j] + wp.clamp(user[e, j], -1.0, 1.0) * DT * bound[2],
                bound[0],
                bound[1],
            )
        cmd[e, j] = angle
        if k < 7:
            X = (
                X
                * links[base + 1 + k]
                * wp.transform(wp.vec3(), wp.quat_from_axis_angle(UP, angle))
            )
    X = X * links[base + 8] * links[base + 9]
    palms[2 * e + a] = X
    if a == 1:
        row = int(wp.round(cmd[e, 15] * 80.0))
        for i in range(5):
            n = 5 * e + i
            t = X * tips[5 * row + i]
            x = wp.transform_get_translation(t)
            old = pads[n]
            speed[n] = wp.spatial_vector(
                (x - wp.transform_get_translation(old)) / DT,
                angular(wp.transform_get_rotation(t), wp.transform_get_rotation(old))
                / DT,
            )
            pads[n] = t
            centers[e, i] = x


@wp.func
def board_z(x: wp.vec3):
    if wp.abs(x[0] - wp.static(BOARD[0])) < wp.static(BOARD[2]) and wp.abs(
        x[1]
    ) < wp.static(BOARD[3]):
        return 0.0
    return TABLE


@wp.func
def spring(error: wp.vec3, rate: wp.vec3, mass: float, k: float, cap: float):
    # Semi-implicit spring with a force limit. Extra error from the moving
    # reference is subtracted since the new pose is already available.
    damp = 1.78 * wp.sqrt(k * mass)
    return limit((k * error + damp * rate) / (1.0 + DT * (damp + k * DT) / mass), cap)


@wp.kernel
def move(
    palms: wp.array[wp.transform],
    grip: wp.array[wp.transform],
    rack: wp.array[wp.vec3],
    cmd: wp.array2d[float],
    pose: wp.array[wp.transform],
    vel: wp.array[wp.spatial_vector],
    held: wp.array[int],
    prev: wp.array[wp.transform],
    load: wp.array[wp.spatial_vector],
    probe: wp.array2d[wp.spatial_vector],
    liquid: wp.array2d[float],
    blade: wp.array[wp.transform],
    velocity: wp.array[wp.spatial_vector],
    wrist: wp.array[wp.spatial_vector],
):
    i = wp.tid()
    e = i // 3
    k = i % 3
    a = wp.where(k == 1, 1, 0)
    c = cmd[e, 14 + a] - float(a)
    goal = palms[2 * e + a] * wp.transform_inverse(grip[k])
    t = wp.transform_get_translation(goal)
    R = wp.transform_get_rotation(goal)
    u = (t - wp.transform_get_translation(prev[i])) / DT
    omega = angular(R, wp.transform_get_rotation(prev[i])) / DT
    prev[i] = goal
    q = wp.transform_get_rotation(pose[i])
    p = wp.transform_get_translation(pose[i])
    delta = t - p
    turn = angular(R, q)
    # Capture is local to the grasp surfaces. A closed empty hand at a
    # distance cannot summon a tool. Overload can pull it free.
    if c < 0.31 or wp.length(delta) > 0.068 or wp.length(turn) > 0.62:
        held[i] = 0
    elif c > 0.69 and wp.length(delta) < 0.009 and wp.length(turn) < 0.133:
        held[i] = 1
    mass = wp.where(k == 0, 0.273, wp.where(k == 1, 0.245, 0.184))
    inertia = wp.where(k == 1, 0.0016, 0.0029)
    v = wp.spatial_top(vel[i])
    w = wp.spatial_bottom(vel[i])
    f = wp.spatial_top(load[i])
    torque = wp.spatial_bottom(load[i])
    if k == 0:
        contact = probe[e, 0] + probe[e, 1]
        f += wp.spatial_top(contact)
        torque += wp.spatial_bottom(contact)
    if k == 1:
        f += wp.vec3(liquid[e, 0], liquid[e, 1], liquid[e, 2])
        torque += wp.vec3(liquid[e, 3], liquid[e, 4], liquid[e, 5])
    pull = wp.vec3()
    twist = wp.vec3()
    if held[i] != 0:
        pull = spring(delta - u * DT, u - v, mass, 35500.0, 36.0)
        if k == 2:
            # A softer axial grip allows the press to stall on the fruit.
            push = spring(delta - u * DT, u - v, mass, 640.0, 14.0)
            pull = wp.vec3(pull[0], pull[1], push[2])
        pull += mass * 9.81 * UP
        twist = spring(turn - omega * DT, omega - w, inertia, 285.0, 2.65)
    wrist[i] = wp.spatial_vector(-pull, -twist)
    v += DT * ((pull + f) / mass - 9.81 * UP)
    w += DT * (twist + torque) / inertia
    p += v * DT
    q = wp.normalize(q + wp.quat(w[0], w[1], w[2], 0.0) * q * (0.5 * DT))
    # Unilateral table/slot support. Static friction on a broad base
    # and the guides keeps parked objects from slowly drifting.
    shelf = board_z(p)
    dock = rack[k]
    in_rack = k != 1 and wp.length(wp.vec2(p[0] - dock[0], p[1] - dock[1])) < 0.015
    if in_rack:
        shelf = dock[2]
    if k == 1:
        shelf += 0.006
    if p[2] < shelf:
        p = wp.vec3(p[0], p[1], shelf)
        slide = wp.vec3(v[0], v[1], 0.0)
        v = slide - limit(slide, 0.68 * wp.abs(v[2]))
        if held[i] == 0 and (in_rack or k == 1):
            w *= 0.5
            if wp.length(angular(q, wp.quat_identity())) < 0.10:
                w -= angular(q, wp.quat_identity()) * 65.0
    pose[i] = wp.transform(p, q)
    vel[i] = wp.spatial_vector(v, w)
    if k == 0:
        blade[2 * e] = pose[i]
        velocity[2 * e] = vel[i]


@wp.kernel
def couple(
    poses: wp.array[wp.transform],
    vel: wp.array[wp.spatial_vector],
    pads: wp.array[wp.transform],
    feedback: wp.array[wp.spatial_vector],
    sample: wp.array2d[float],
    state: wp.array2d[float],
    lever: wp.array[float],
    tick: wp.array[int],
):
    e = wp.tid()
    g = 3 * e + 1
    cup = poses[g]
    p = wp.transform_get_translation(cup)
    u = wp.transform_vector(cup, UP)
    v = wp.spatial_top(vel[g])
    w = wp.spatial_bottom(vel[g])
    for j in range(3):
        sample[e, j] = p[j]
        sample[e, j + 3] = u[j]
        sample[e, j + 6] = v[j]
        sample[e, j + 9] = w[j]
    # The paddle pivots 65 mm below the pad. A 25 mm stroke fully opens it.
    opening = float(0.0)
    for i in range(5):
        x = wp.transform_point(pads[5 * e + i], wp.vec3(0.0, 0.0, -0.019)) - wp.vec3(
            wp.static(float(PUSH[0])), 0.0, wp.static(float(PUSH[2]))
        )
        if wp.abs(x[1]) < 0.026 and wp.abs(x[2]) < 0.031 and x[0] > -0.047:
            opening = wp.max(opening, wp.clamp((0.015 - x[0]) / 0.025, 0.0, 1.0))
    lever[e] += (opening - lever[e]) * 0.14
    sample[e, 12] = lever[e]
    local = wp.transform_point(
        wp.transform_inverse(cup), wp.transform_get_translation(poses[g + 1])
    )
    if wp.length(wp.vec2(local[0], local[1])) < 0.035 and local[2] < HEIGHT:
        force = wp.dot(wp.spatial_top(feedback[g + 1]), u)
        sample[e, 13] = wp.max(0.0, force)
        sample[e, 15] = wp.clamp(state[e, 3] - local[2], 0.0, HEIGHT)
    if e == 0:
        tick[0] += 1
