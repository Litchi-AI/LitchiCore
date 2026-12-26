"""CPU Warp kernels for ordered curve constraints and capsule CCD.

The fixed-end rods retain ordered reconstruction. The strap uses alternating
mass-weighted Gauss-Seidel sweeps so endpoint loads reach its interior.
"""

from __future__ import annotations

import numpy as np
import warp as wp

wp.set_module_options({"enable_backward": False})


@wp.kernel
def _lengths(
    points: wp.array(dtype=wp.vec3),
    rest: wp.array(dtype=wp.float32),
    first: int,
    last: int,
    iterations: int,
):
    n = points.shape[0]
    begin = points[0]
    end = points[n - 1]
    for _ in range(iterations):
        if first != 0:
            points[0] = begin
            for j in range(n - 1):
                delta = points[j + 1] - points[j]
                distance = wp.length(delta)
                if distance > 1.0e-8:
                    points[j + 1] = points[j] + delta * (rest[j] / distance)
        if last != 0:
            points[n - 1] = end
            for k in range(n - 1):
                j = n - 2 - k
                delta = points[j] - points[j + 1]
                distance = wp.length(delta)
                if distance > 1.0e-8:
                    points[j] = points[j + 1] + delta * (rest[j] / distance)
        if first == 0 and last == 0:
            for j in range(n - 1):
                delta = points[j + 1] - points[j]
                distance = wp.length(delta)
                if distance > 1.0e-8:
                    correction = delta * ((distance - rest[j]) / distance)
                    points[j] = points[j] + 0.5 * correction
                    points[j + 1] = points[j + 1] - 0.5 * correction
    if first != 0:
        points[0] = begin
    if last != 0:
        points[n - 1] = end


@wp.func
def _unit(value: wp.vec3d, fallback: wp.vec3d):
    result = value
    length = wp.length(value)
    if length <= wp.float64(1.0e-8):
        result = fallback
        length = wp.max(wp.length(result), wp.float64(1.0e-8))
    return result / length


@wp.kernel
def _frames(
    points: wp.array(dtype=wp.vec3d),
    side_ref: wp.vec3d,
    normal_ref: wp.vec3d,
    tangent: wp.array(dtype=wp.vec3d),
    side: wp.array(dtype=wp.vec3d),
    normal: wp.array(dtype=wp.vec3d),
):
    n = points.shape[0]
    fallback_side = wp.vec3d(1.0, 0.0, 0.0)
    fallback_normal = wp.vec3d(0.0, 0.0, 1.0)
    previous_t = wp.vec3d(0.0, 1.0, 0.0)
    previous_s = fallback_side
    previous_u = normal_ref
    for i in range(n):
        delta = wp.vec3d(0.0, 1.0, 0.0)
        if n > 1:
            delta = points[wp.min(i + 1, n - 1)] - points[wp.max(i - 1, 0)]
        t = _unit(delta, previous_t)
        reference = previous_s
        if i == 0:
            reference = side_ref
        s = reference - t * wp.dot(reference, t)
        if wp.length(s) <= wp.float64(1.0e-6) and i != 0:
            s = side_ref - t * wp.dot(side_ref, t)
        if wp.length(s) <= wp.float64(1.0e-6):
            s = wp.cross(normal_ref, t)
        if wp.length(s) <= wp.float64(1.0e-6):
            s = wp.cross(fallback_normal, t)
        if wp.length(s) <= wp.float64(1.0e-6) and i == 0:
            s = fallback_side - t * wp.dot(fallback_side, t)
        s = _unit(s, previous_s)
        u = _unit(wp.cross(s, t), previous_u)
        if wp.dot(u, previous_u) < wp.float64(0.0):
            s = -s
            u = -u
        tangent[i] = t
        side[i] = s
        normal[i] = u
        previous_t = t
        previous_s = s
        previous_u = u


@wp.kernel
def _distributed_lengths(
    points: wp.array(dtype=wp.vec3),
    rest: wp.array(dtype=wp.float32),
    first: int,
    last: int,
    iterations: int,
):
    n = points.shape[0]
    for _ in range(iterations):
        for direction in range(2):
            for k in range(n - 1):
                j = k
                if direction != 0:
                    j = n - 2 - k
                wa = float(1.0)
                wb = float(1.0)
                if j == 0 and first != 0:
                    wa = 0.0
                if j == n - 2 and last != 0:
                    wb = 0.0
                delta = points[j + 1] - points[j]
                distance = wp.length(delta)
                if distance > 1.0e-8 and wa + wb > 0.0:
                    correction = delta * ((distance - rest[j]) / distance)
                    points[j] = points[j] + correction * (wa / (wa + wb))
                    points[j + 1] = points[j + 1] - correction * (wb / (wa + wb))


def relax_lengths(points, lengths, first, last, iterations, *, distribute=False):
    """Reconstruct a curve or project equal-mass strap lengths on the CPU."""
    points_wp = wp.array(points, dtype=wp.vec3, device="cpu", copy=False)
    rest_wp = wp.array(lengths, dtype=wp.float32, device="cpu", copy=False)
    wp.launch(
        _distributed_lengths if distribute else _lengths, dim=1,
        inputs=[points_wp, rest_wp, int(first), int(last),
                max(1, int(iterations)) if first or last else int(iterations)],
        device="cpu",
    )


def transported_frames(points, side_ref, normal_ref):
    points = np.ascontiguousarray(points, dtype=np.float64)
    result = [np.empty_like(points) for _ in range(3)]
    arrays = [wp.array(x, dtype=wp.vec3d, device="cpu", copy=False)
              for x in [points, *result]]
    wp.launch(_frames, dim=1,
              inputs=[arrays[0], wp.vec3d(*side_ref), wp.vec3d(*normal_ref), *arrays[1:]],
              device="cpu")
    return tuple(result)


@wp.kernel
def _nearest_segments(
    query: wp.array(dtype=wp.vec3d),
    begin: wp.array(dtype=wp.vec3d),
    end: wp.array(dtype=wp.vec3d),
    index: wp.array(dtype=wp.int32),
    closest: wp.array(dtype=wp.vec3d),
    distance: wp.array(dtype=wp.float64),
):
    i = wp.tid()
    best = wp.float64(1.0e100)
    best_index = int(0)
    best_point = wp.vec3d(0.0)
    for j in range(begin.shape[0]):
        delta = end[j] - begin[j]
        h = wp.clamp(wp.dot(query[i] - begin[j], delta) /
                     wp.max(wp.dot(delta, delta), wp.float64(1.0e-12)),
                     wp.float64(0.0), wp.float64(1.0))
        candidate = begin[j] + h * delta
        d = query[i] - candidate
        d2 = wp.dot(d, d)
        if d2 < best:
            best = d2
            best_index = j
            best_point = candidate
    index[i] = best_index
    closest[i] = best_point
    distance[i] = wp.sqrt(best)


def nearest_segments(points, begin, end):
    """Exact exhaustive nearest segment queries without a large broadcast tensor."""
    inputs = [wp.array(np.ascontiguousarray(x, dtype=np.float64),
                       dtype=wp.vec3d, device="cpu", copy=False)
              for x in (points, begin, end)]
    index = np.empty(len(points), dtype=np.int32)
    closest = np.empty((len(points), 3), dtype=np.float64)
    distance = np.empty(len(points), dtype=np.float64)
    outputs = [wp.array(x, dtype=dtype, device="cpu", copy=False)
               for x, dtype in ((index, wp.int32), (closest, wp.vec3d),
                                (distance, wp.float64))]
    wp.launch(_nearest_segments, dim=len(points), inputs=[*inputs, *outputs], device="cpu")
    return index, closest, distance


@wp.func
def _sphere_hit(p: wp.vec3d, motion: wp.vec3d, center: wp.vec3d, radius: wp.float64):
    relative = p - center
    a = wp.dot(motion, motion)
    b = wp.dot(relative, motion)
    c = wp.dot(relative, relative) - radius * radius
    result = wp.float64(2.0)
    discriminant = b * b - a * c
    if a > wp.float64(1.0e-24) and discriminant > wp.float64(0.0):
        root = (-b - wp.sqrt(discriminant)) / a
        if root >= wp.float64(-1.0e-9) and root <= wp.float64(1.0):
            result = wp.max(root, wp.float64(0.0))
    return result


@wp.func
def _capsule_hit(p: wp.vec3d, motion: wp.vec3d, begin: wp.vec3d,
                 end: wp.vec3d, radius: wp.float64):
    axis = end - begin
    length2 = wp.max(wp.dot(axis, axis), wp.float64(1.0e-24))
    h0 = wp.dot(p - begin, axis) / length2
    dh = wp.dot(motion, axis) / length2
    offset = p - begin - h0 * axis
    velocity = motion - dh * axis
    a = wp.dot(velocity, velocity)
    b = wp.dot(offset, velocity)
    c = wp.dot(offset, offset) - radius * radius
    result = wp.min(_sphere_hit(p, motion, begin, radius),
                    _sphere_hit(p, motion, end, radius))
    discriminant = b * b - a * c
    if a > wp.float64(1.0e-24) and discriminant > wp.float64(0.0):
        root = (-b - wp.sqrt(discriminant)) / a
        height = h0 + root * dh
        if (root >= wp.float64(-1.0e-9) and root <= wp.float64(1.0)
                and height >= wp.float64(0.0) and height <= wp.float64(1.0)):
            result = wp.min(result, wp.max(root, wp.float64(0.0)))
    return result


@wp.kernel
def _sweep_points(
    previous: wp.array(dtype=wp.vec3d),
    proposed: wp.array(dtype=wp.vec3),
    begin: wp.array(dtype=wp.vec3d),
    end: wp.array(dtype=wp.vec3d),
    radius: wp.float64,
    first: int,
    last: int,
    hits: wp.array(dtype=wp.int32),
):
    i = wp.tid()
    if (i == 0 and first != 0) or (i == proposed.shape[0] - 1 and last != 0):
        return
    position = previous[i]
    remaining = wp.vec3d(proposed[i]) - position
    collisions = int(0)
    for _ in range(4):
        earliest = wp.float64(2.0)
        obstacle = int(0)
        finish = position + remaining
        padding = radius + wp.float64(1.0e-7)
        lower = wp.vec3d(wp.min(position[0], finish[0]) - padding,
                        wp.min(position[1], finish[1]) - padding,
                        wp.min(position[2], finish[2]) - padding)
        upper = wp.vec3d(wp.max(position[0], finish[0]) + padding,
                        wp.max(position[1], finish[1]) + padding,
                        wp.max(position[2], finish[2]) + padding)
        for j in range(begin.shape[0]):
            a = begin[j]
            b = end[j]
            overlaps = (wp.min(a[0], b[0]) <= upper[0] and wp.max(a[0], b[0]) >= lower[0]
                and wp.min(a[1], b[1]) <= upper[1] and wp.max(a[1], b[1]) >= lower[1]
                and wp.min(a[2], b[2]) <= upper[2] and wp.max(a[2], b[2]) >= lower[2])
            if overlaps:
                hit = _capsule_hit(position, remaining, a, b, radius)
                if hit < earliest:
                    earliest = hit
                    obstacle = j
        if earliest > wp.float64(1.0):
            position = position + remaining
            remaining = wp.vec3d(0.0)
            break
        position = position + earliest * remaining
        axis = end[obstacle] - begin[obstacle]
        h = wp.clamp(wp.dot(position - begin[obstacle], axis) /
                     wp.max(wp.dot(axis, axis), wp.float64(1.0e-24)),
                     wp.float64(0.0), wp.float64(1.0))
        normal = _unit(position - begin[obstacle] - h * axis, wp.vec3d(0.0, 0.0, 1.0))
        position = position + wp.float64(2.0e-7) * normal
        remaining = (wp.float64(1.0) - earliest) * remaining
        remaining = remaining - wp.min(wp.dot(remaining, normal), wp.float64(0.0)) * normal
        collisions = collisions + 1
    proposed[i] = wp.vec3(position)
    hits[i] = collisions


def sweep_points(previous, proposed, begin, end, radius, first=False, last=False):
    """Conservative point/capsule CCD with tangential sliding, on CPU.

    Inputs must start outside the capsules. A bounded iteration stops remaining
    motion at unresolved multi-contact corners instead of letting it tunnel.
    """
    positions = wp.array(proposed, dtype=wp.vec3, device='cpu', copy=False)
    arrays = [wp.array(np.ascontiguousarray(x, dtype=np.float64), dtype=wp.vec3d,
                       device='cpu', copy=False) for x in (previous, begin, end)]
    hits = np.zeros(len(proposed), dtype=np.int32)
    result = wp.array(hits, dtype=wp.int32, device='cpu', copy=False)
    wp.launch(_sweep_points, dim=len(proposed), inputs=[arrays[0], positions,
        *arrays[1:], wp.float64(radius), int(first), int(last), result], device='cpu')
    return hits
