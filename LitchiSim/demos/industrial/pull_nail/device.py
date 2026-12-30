"""CUDA control, contact measurements and recording for the FR3 claw tasks."""

import numpy as np
import warp as wp

from litchisim.engine.backend.custom.nail_batch import Bore


@wp.struct
class DriveState:
    targets: wp.array3d(dtype=wp.vec3)
    selection: wp.array(dtype=int)
    gains: wp.array(dtype=wp.vec2)
    limits: wp.array(dtype=float)
    acceleration: wp.array2d(dtype=float)
    torque: wp.array2d(dtype=float)
    index: wp.array(dtype=int)
    residual: wp.array2d(dtype=float)


@wp.kernel(enable_backward=False)
def set_drive(s: DriveState, q: wp.array2d(dtype=float), v: wp.array2d(dtype=float),
              bias: wp.array2d(dtype=float), applied: wp.array2d(dtype=float)):
    e, j = wp.tid()
    i = wp.min(s.index[e], s.targets.shape[1]-1)
    reference = s.targets[s.selection[e], i, j]
    err = reference[0] - q[e, j]
    if j >= 29 and j < 36:
        err += s.residual[e, j-29]
    ed = reference[1] - v[e, j]
    if j % 29 < 7:
        s.acceleration[e, j] = reference[2] + 6400.0*err + 145.0*ed
    else:
        gains = s.gains[j % 29 - 7]
        effort = gains[0]*err + gains[1]*ed + bias[e, j]
        applied[e, j] = wp.clamp(effort, -1.2, 1.2)


@wp.kernel(enable_backward=False)
def arm_torque(s: DriveState, v: wp.array2d(dtype=float), bias: wp.array2d(dtype=float),
               applied: wp.array2d(dtype=float)):
    e, i = wp.tid()
    j = (i // 7)*29 + i%7
    torque = s.torque[e, j] + bias[e, j] + v[e, j]
    applied[e, j] = wp.clamp(torque, -s.limits[i], s.limits[i])


@wp.struct
class Recording:
    hammer: int
    height: float
    offset: float
    frame_stride: int
    kind: wp.array2d(dtype=int)
    trace: wp.array3d(dtype=float)
    poses: wp.array3d(dtype=float)
    unknown: wp.array2d(dtype=int)
    overlap: wp.array(dtype=float)
    first: int


@wp.kernel(enable_backward=False)
def pose_samples(x: Recording, ticks: wp.array(dtype=int), q: wp.array2d(dtype=float)):
    e, j = wp.tid()
    i = ticks[e]
    if i % x.frame_stride == 0:
        x.poses[e, (i // x.frame_stride) % x.poses.shape[1], j] = q[e, j]


@wp.kernel(enable_backward=False)
def before_step(x: Recording, b: Bore, ticks: wp.array(dtype=int), pos: wp.array2d(dtype=wp.vec3),
                mat: wp.array2d(dtype=wp.mat33), vel: wp.array2d(dtype=float)):
    e = wp.tid()
    i = ticks[e] % x.trace.shape[1]
    # Densely sampled values match the public score and replay schema.
    p = pos[e, x.hammer]
    tip = pos[e, b.nail]
    h = mat[e, x.hammer]
    stock = pos[e, b.board]
    centre = tip + mat[e, b.nail] @ wp.vec3(0.0, 0.0, x.height)
    cap = wp.transpose(h) @ (centre - p)
    face = p + h @ wp.vec3(.048, 0.0, .0295) - tip - mat[e, b.nail] @ wp.vec3(0.0, 0.0, .0337)
    x.trace[e, i, 0] = float(x.first + ticks[e]) / b.hz
    for j in range(1, 10):
        x.trace[e, i, j] = 0.0
    for j in range(3):
        x.trace[e, i, 10+j] = 1000.0*p[j]
        x.trace[e, i, 16+j] = 1000.0*cap[j]
        x.trace[e, i, 19+j] = 1000.0*b.local[e][j]
        x.trace[e, i, 26+j] = 1000.0*face[j]
    x.trace[e, i, 13] = wp.atan2(h[0, 2], h[2, 2])
    x.trace[e, i, 14] = 1000.0*b.memory[e][1]
    x.trace[e, i, 15] = b.reaction[e][0]
    x.trace[e, i, 22] = b.reaction[e][1]
    x.trace[e, i, 23] = 1000.0 * wp.length(wp.vec2(stock[0], stock[1]-x.offset))
    x.trace[e, i, 24] = 0.0
    x.trace[e, i, 25] = 0.0
    peak = float(0.0)
    for j in range(7):
        speed = wp.abs(vel[e, 29+j]) / (2.175 if j < 4 else 2.61)
        peak = wp.max(peak, speed)
    x.trace[e, i, 29] = peak
    x.trace[e, i, 30] = b.reaction[e][1] * b.compression


@wp.kernel(enable_backward=False)
def contacts(x: Recording, ticks: wp.array(dtype=int), n: wp.array(dtype=int),
             world: wp.array(dtype=int), geom: wp.array(dtype=wp.vec2i), dist: wp.array(dtype=float),
             address: wp.array2d(dtype=int), force: wp.array2d(dtype=float)):
    k = wp.tid()
    if k >= n[0]:
        return
    e = world[k]
    i = ticks[e] % x.trace.shape[1]
    a = geom[k][0]
    b = geom[k][1]
    column = x.kind[a, b]
    row = address[k, 0]
    if column == 0:
        pair = a*x.kind.shape[1] + b
        wp.atomic_or(x.unknown, e, pair//32, 1 << (pair%32))
    elif row >= 0 and row < force.shape[1]:
        # Elliptic friction cones store the resolved normal in the first row.
        wp.atomic_add(x.trace, e, i, column, force[e, row])
    overlap = -1000.0*dist[k]
    wp.atomic_max(x.trace, e, i, 24, overlap)
    wp.atomic_max(x.overlap, e, overlap)


@wp.kernel(enable_backward=False)
def advance_index(ticks: wp.array(dtype=int)):
    e = wp.tid()
    ticks[e] += 1


def drive_state(m, plans, selection, start, end):
    s = DriveState()
    commands = np.stack([np.stack([p.pos[start:end], p.vel[start:end], p.acc[start:end]], axis=-1)
                         for p in plans])
    s.targets = wp.array(commands, dtype=wp.vec3)
    s.selection = wp.array(selection, dtype=int)
    s.index = wp.zeros(len(selection), dtype=int)
    s.residual = wp.zeros((len(selection), 7), dtype=float)
    s.gains = wp.array(np.stack([plans[0].gains[:22], plans[0].kd[:22]], axis=-1), dtype=wp.vec2)
    s.limits = wp.array(plans[0].arm_limit, dtype=float)
    s.acceleration = wp.zeros((len(selection), m.nv), dtype=float)
    s.torque = wp.empty_like(s.acceleration)
    return s
