"""GPU joint targets and bounded feedback torques for the free-hammer task."""

import numpy as np
import warp as wp
from scipy.interpolate import CubicSpline

F = wp.float64


@wp.struct
class Control:
    dt: F
    start: F
    fall: F
    period: F
    strokes: int
    follow: float
    windup: float
    opened: float
    closed: float
    finger_limit: float
    min_depth: float
    spacing: float
    aim: wp.array2d(dtype=float)
    targets: wp.array2d(dtype=float)
    times: wp.array(dtype=F)
    gains: wp.array2d(dtype=float)
    # Each world independently stores the current swing and its first touch.
    turn: wp.array(dtype=int)
    touch: wp.array(dtype=F)
    before: wp.array2d(dtype=float)
    top: wp.array2d(dtype=float)
    down: wp.array2d(dtype=float)
    measured: wp.array2d(dtype=float)


def make_control(arm, dt, n):
    x = Control()
    x.dt, x.start, x.fall, x.period = dt, arm.start, arm.fall, arm.period
    x.strokes = arm.task["strokes"] if arm.task["strike_enabled"] else 0
    x.follow, x.windup = arm.task["follow_through_rad"], arm.task["windup_rad"]
    x.opened, x.closed, x.finger_limit = arm.open, arm.closed, arm.robot["finger_force_limit_N"]
    x.gains = wp.array(np.stack([arm.kp, arm.kd, arm.limits, arm.swing]), dtype=float)
    x.targets = wp.array(np.array(arm.goals), dtype=float)
    x.times = wp.array(arm.times, dtype=F)
    # IK is a function of the measured slide coordinate only. Sample this
    # smooth reach curve once, leaving time and contact feedback on CUDA.
    x.min_depth = -arm.task["nail_start_m"]
    samples = np.linspace(x.min_depth, x.min_depth + arm.task["nail_length_m"], 32)
    reach = CubicSpline(samples, [arm._aim(d) for d in samples])
    grid = np.linspace(samples[0], samples[-1], 1025)
    x.spacing = float(grid[1] - grid[0])
    x.aim = wp.array(reach(grid), dtype=float)
    x.turn = wp.empty(n, dtype=int)
    x.touch = wp.empty(n, dtype=F)
    x.before = wp.empty((n, 7), dtype=float)
    x.top = wp.empty((n, 7), dtype=float)
    x.down = wp.empty((n, 7), dtype=float)
    x.measured = wp.empty((n, 7), dtype=float)
    return x


@wp.func
def _blend(t: F, start: F, end: F, a: float, b: float):
    u = wp.clamp(float((t - start) / (end - start)), 0.0, 1.0)
    weight = u*u*u*(10.0 - 15.0*u + 6.0*u*u)
    rate = 30.0*u*u*(1.0-u)*(1.0-u) / float(end-start)
    return a + (b-a)*weight, (b-a)*rate


@wp.kernel(enable_backward=False)
def apply(
    c: Control, tick: wp.array(dtype=int), interval: int, last_hit: wp.array(dtype=F),
    q: wp.array2d(dtype=float), v: wp.array2d(dtype=float), bias: wp.array2d(dtype=float),
    applied: wp.array2d(dtype=float),
):
    e = wp.tid()
    if tick[e] % interval != 0:
        return
    t = F(tick[e]) * c.dt
    if tick[e] == 0:
        c.turn[e] = -1
        for j in range(7):
            c.top[e, j] = c.targets[5, j]
    segment = int(0)
    for k in range(1, 5):
        if t >= c.times[k]:
            segment = k

    turn = int((t - c.start + F(1.e-9)) / c.period)
    active = t >= c.start and turn < c.strokes
    offset = c.start + F(turn) * c.period
    if active and turn > c.turn[e]:
        c.turn[e] = turn
        c.touch[e] = F(-1.0)
        depth = (q[e, q.shape[1]-1] - c.min_depth) / c.spacing
        index = wp.clamp(depth, 0.0, float(c.aim.shape[0]-1))
        lo = wp.min(int(index), c.aim.shape[0]-2)
        for j in range(7):
            centre = wp.lerp(c.aim[lo, j], c.aim[lo+1, j], index-float(lo))
            c.before[e, j] = c.top[e, j]
            c.down[e, j] = centre + c.follow*c.gains[3, j]
            c.top[e, j] = centre - c.windup*c.gains[3, j]
    if active and last_hit[e] >= offset and c.touch[e] < F(0.0):
        c.touch[e] = last_hit[e] - offset
        for j in range(7):
            c.measured[e, j] = q[e, j]

    for j in range(7):
        pos = c.top[e, j]
        speed = float(0.0)
        if t < c.start:
            pos, speed = _blend(t, c.times[segment], c.times[segment+1],
                                c.targets[segment, j], c.targets[segment+1, j])
        elif active:
            elapsed = t - offset
            if c.touch[e] >= F(0.0):
                pos, speed = _blend(elapsed, c.touch[e], c.period, c.measured[e, j], c.top[e, j])
            elif elapsed < c.fall:
                pos, speed = _blend(elapsed, F(0.0), c.fall, c.before[e, j], c.down[e, j])
            else:
                pos, speed = _blend(elapsed, c.fall, c.period, c.down[e, j], c.top[e, j])
        torque = bias[e, j] + c.gains[0, j]*(pos-q[e, j]) + c.gains[1, j]*(speed-v[e, j])
        applied[e, j] = wp.clamp(torque, -c.gains[2, j], c.gains[2, j])
    gap, rate = _blend(t, F(.74), F(1.05), c.opened, c.closed)
    for j in range(7, 9):
        effort = 5200.0*(gap-q[e, j]) + 42.0*(rate-v[e, j])
        applied[e, j] = wp.clamp(effort, -c.finger_limit, c.finger_limit)
