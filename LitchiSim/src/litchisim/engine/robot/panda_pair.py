"""CUDA servo and two-way tool coupling for pairs of torque-driven Panda arms."""

import warp as wp

from litchisim.core.demo_registry import repository_root

PANDA_URDF = repository_root() / "data/runtime/robots/franka_panda/panda.urdf"
HOME = [0.0, -0.45, 0.0, -2.32, 0.0, 1.87, 0.7854]


@wp.kernel
def servo(
    q: wp.array2d(dtype=float),
    v: wp.array2d(dtype=float),
    bias: wp.array2d(dtype=float),
    action: wp.array2d(dtype=float),
    u: wp.array2d(dtype=float),
):
    e, i = wp.tid()
    k = i % 7
    kp, kd, limit = 4600.0, 135.0, 87.0
    if k == 3:
        kp, kd = 3000.0, 82.0
    elif k >= 4:
        kp, kd, limit = 1100.0, 26.0, 12.0
    effort = (
        kp * (action[e, i] - q[e, i])
        + kd * (action[e, 14 + i] - v[e, i])
        + 2.0 * v[e, i]
    )
    u[e, i] = wp.clamp(effort + bias[e, i], -limit, limit)


@wp.kernel
def tick(i: wp.array(dtype=int)):
    i[0] += 1


@wp.kernel
def move(
    tip: wp.array2d(dtype=wp.vec3),
    rot: wp.array2d(dtype=wp.mat33),
    prev: wp.array(dtype=wp.transform),
    offsets: wp.array(dtype=wp.vec3),
    a: float,
    b: float,
    hz: float,
    t0: wp.array(dtype=wp.transform),
    t1: wp.array(dtype=wp.transform),
    v0: wp.array(dtype=wp.spatial_vector),
    v1: wp.array(dtype=wp.spatial_vector),
):
    i = wp.tid()
    e = i // 2
    p0, p1 = wp.transform_get_translation(prev[i]), tip[e, i % 2] + offsets[e]
    r0, r1 = wp.transform_get_rotation(prev[i]), wp.quat_from_matrix(rot[e, i % 2])
    if wp.dot(r1, r0) < 0.0:
        r1 = -r1
    dq = r1 * wp.quat_inverse(r0)
    vel = wp.spatial_vector((p1 - p0) * hz, wp.vec3(dq[0], dq[1], dq[2]) * (2.0 * hz))
    t0[i] = wp.transform(p0 + (p1 - p0) * a, wp.quat_slerp(r0, r1, a))
    t1[i] = wp.transform(p0 + (p1 - p0) * b, wp.quat_slerp(r0, r1, b))
    v0[i] = vel
    v1[i] = vel
    if b >= 1.0:
        prev[i] = wp.transform(p1, r1)


@wp.kernel
def reactions(
    n: wp.array(dtype=int),
    shape: wp.array(dtype=int),
    body: wp.array(dtype=int),
    w: wp.array(dtype=wp.spatial_vector),
    origin: wp.array(dtype=wp.transform),
    rod: wp.array(dtype=int),
    offsets: wp.array(dtype=wp.vec3),
    com: wp.array2d(dtype=wp.vec3),
    load: wp.array2d(dtype=wp.spatial_vector),
    weight: float,
):
    j = wp.tid()
    if j < n[0]:
        hand = body[shape[j]]
        if hand >= 0:
            e = hand // 2
            link = rod[hand % 2]
            r = wp.transform_get_translation(origin[hand]) - (com[e, link] + offsets[e])
            force = wp.spatial_top(w[j])
            torque = wp.spatial_bottom(w[j]) + wp.cross(r, force)
            wp.atomic_add(load, e, link, wp.spatial_vector(force, torque) * weight)


@wp.kernel
def monitor(
    q: wp.array2d(dtype=float),
    v: wp.array2d(dtype=float),
    u: wp.array2d(dtype=float),
    ranges: wp.array(dtype=wp.vec2),
    vmax: wp.array(dtype=float),
    peak: wp.array2d(dtype=float),
    ncon: wp.array(dtype=int),
    count: wp.array(dtype=int),
    budget: int,
):
    e, j = wp.tid()
    limit = 87.0 if j % 7 < 4 else 12.0
    wp.atomic_max(peak, e, 0, wp.abs(v[e, j]) / vmax[j])
    wp.atomic_max(peak, e, 1, wp.abs(u[e, j]) / limit)
    wp.atomic_max(peak, e, 2, wp.max(q[e, j] - ranges[j][1], ranges[j][0] - q[e, j]))
    if j == 0:
        wp.atomic_max(peak, e, 3, float(ncon[0]))
        wp.atomic_max(peak, e, 4, float(count[0]) / float(budget))


@wp.kernel
def guard_blade_contacts(
    count: wp.array[int],
    world: wp.array[int],
    pair: wp.array[wp.vec2i],
    dist: wp.array[float],
    classes: wp.array2d[int],
    board: int,
    edge: int,
    diagnostic: wp.array2d(dtype=float),
    stop: wp.array[int],
):
    """Allow grasp pairs and a shallow blade-board contact. Stop on any other collision."""
    k = wp.tid()
    if k >= count[0] or dist[k] >= 0.0:
        return
    i, j = pair[k][0], pair[k][1]
    e = world[k]
    if classes[i, j] > 0:
        return
    if (i == board and j == edge) or (i == edge and j == board):
        wp.atomic_max(diagnostic, e, 9, -dist[k])
        if dist[k] >= -0.00075:
            return
    wp.atomic_max(stop, e, 1)
