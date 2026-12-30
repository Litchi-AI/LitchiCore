"""Persistent GPU state for the lychee squeeze.

Newton's full-surface mesh queries use 32-bit indices and reserve contact
scratch per lane. A group solves several independent fruits concurrently.
Between groups only positions, the two velocities used by AdaptiveVBD,
cohesive history, clocks and diagnostics persist for each world. Kinematic
poses and collision lists are rebuilt from those inputs every substep.
"""
from __future__ import annotations

import warp as wp


@wp.kernel
def previous_group(base: wp.array[int], width: int, groups: int):
    # Visit the group containing the recorded world last. Its end-of-step
    # contacts remain available to the recorder until the next call.
    base[0] = (base[0] + width * (groups - 1)) % (width * groups)


@wp.kernel
def reset_particles(rest: wp.array[wp.vec3], q: wp.array2d[wp.vec3]):
    world, i = wp.tid()
    q[world, i] = rest[i]


@wp.kernel
def copy_particles(base: wp.array[int], load: bool,
                   positions: wp.array2d[wp.vec3], velocities: wp.array2d[wp.vec3], previous: wp.array2d[wp.vec3],
                   q: wp.array[wp.vec3], qd: wp.array[wp.vec3], prev: wp.array[wp.vec3]):
    lane, i = wp.tid()
    world = base[0] + lane
    j = lane * positions.shape[1] + i
    if load:
        # An incomplete last group has inert scratch lanes with no write-back.
        w = wp.min(world, positions.shape[0] - 1)
        q[j] = positions[w, i]
        qd[j] = velocities[w, i]
        prev[j] = previous[w, i]
    elif world < positions.shape[0]:
        positions[world, i] = q[j]
        velocities[world, i] = qd[j]
        previous[world, i] = prev[j]


@wp.kernel
def restore_springs(base: wp.array[int], damage: wp.array2d[float], ke: wp.array[float], kd: wp.array[float],
                    stiffness: wp.array[float], damping: wp.array[float]):
    lane, k = wp.tid()
    world = wp.min(base[0] + lane, damage.shape[0] - 1)
    i = lane * damage.shape[1] + k
    stiffness[i] = (1.0 - damage[world, k]) * ke[k]
    damping[i] = (1.0 - damage[world, k]) * kd[k]


@wp.kernel
def start_frame(base: wp.array[int], frames: wp.array[int], ramp: wp.array[wp.vec4],
                gravity: wp.array[wp.vec3], keep: wp.array[float], bodies: int,
                load: wp.array[wp.vec3d], overlap: wp.array[float]):
    lane, part = wp.tid()
    i = (base[0] + lane) * bodies + part
    if i < load.shape[0]:
        load[i] = wp.vec3d()
        overlap[i] = 0.0
    if part != 0:
        return
    world = wp.min(base[0] + lane, frames.shape[0] - 1)
    row = ramp[wp.min(frames[world], ramp.shape[0] - 1)]
    g = wp.vec3(row[0], row[1], row[2])
    gravity[lane] = g
    if lane == 0:
        # Newton places unreplicated particles in the global world (-1).
        gravity[gravity.shape[0] - 1] = g
    keep[lane] = row[3]


@wp.kernel
def calm(qd: wp.array[wp.vec3], keep: wp.array[float], particles: int):
    i = wp.tid()
    qd[i] = qd[i] * keep[i // particles]


@wp.kernel
def tick(base: wp.array[int], clock: wp.array[float], dt: float, count: wp.array[int], capacity: int,
         resize: wp.array[int], overflow: wp.array[int]):
    w = base[0] + wp.tid()
    if w < clock.shape[0]:
        clock[w] += dt
        # Newton rewrites these counters at the next detection. Latch loss
        # before that, conservatively invalidating the entire affected group.
        if count[0] > capacity or resize[0] + resize[1] + resize[2] + resize[3] > 0:
            overflow[w] = 1


@wp.kernel
def finish_frame(base: wp.array[int], frames: wp.array[int], every: int, bodies: int,
                 load: wp.array[wp.vec3d], overlap: wp.array[float], peak: wp.array[wp.vec2d]):
    w = base[0] + wp.tid()
    if w >= frames.shape[0]:
        return
    frames[w] += 1
    if frames[w] % every != 0:
        return
    f = peak[w][0]
    d = peak[w][1]
    for b in range(bodies):
        i = w * bodies + b
        f = wp.max(f, wp.length(load[i]))
        d = wp.max(d, wp.float64(overlap[i]))
    peak[w] = wp.vec2d(f, d)
