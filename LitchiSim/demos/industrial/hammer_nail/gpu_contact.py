"""Read resolved jaw and hammer contacts in each CUDA world at the native rate."""

import numpy as np
import warp as wp

F = wp.float64


@wp.struct
class Impact:
    time_s: F
    speed_m_s: float
    offset_m: float
    advance_before_m: float
    peak_N: float
    impulse_Ns: float
    peak_1ms_N: float
    contact_s: float
    jaws: int
    advance_20ms_m: float
    advance_after_m: float


@wp.struct
class Observation:
    count: int
    bilateral_steps: int
    jaws: int
    first_grip: F
    lift_time: F
    lift: float
    max_lift: float
    previous_z: float
    max_overlap: float
    force: float
    peak: float
    peak_1ms: float
    prestrike_depth: float


@wp.struct
class Monitor:
    dt: F
    start: F
    local: wp.vec3
    centre: wp.vec3
    initial_z: float
    hammer: int
    handle: int
    cap: int
    face: int
    jaw: wp.array(dtype=int)
    loads: wp.array2d(dtype=float)
    last_hit: wp.array(dtype=F)
    speeds: wp.array2d(dtype=float)
    window: wp.array2d(dtype=float)
    obs: wp.array(dtype=Observation)
    events: wp.array2d(dtype=Impact)
    # Dense native-rate trace of the visible world, exported only for replay.
    pulses: wp.array(dtype=wp.vec3)
    recorded: wp.array(dtype=int)


def make_monitor(obs, n, duration):
    x = Monitor()
    x.dt, x.start, x.initial_z = obs.dt, obs.arm.start, float(obs.initial_z)
    x.local, x.centre = wp.vec3(*obs.arm.local), wp.vec3(*obs.arm.centre)
    x.hammer, x.handle, x.cap, x.face = obs.hammer, obs.handle, obs.cap, obs.face
    jaw = np.zeros(obs.m.ngeom, dtype=np.int32)
    for geom, side in obs.jaws.items():
        jaw[geom] = side
    x.jaw = wp.array(jaw, dtype=int)
    x.loads = wp.zeros((n, 4), dtype=float)
    x.last_hit = wp.empty(n, dtype=F)
    x.speeds = wp.zeros((n, 9), dtype=float)
    x.window = wp.zeros((n, obs.window.maxlen), dtype=float)
    x.obs = wp.zeros(n, dtype=Observation)
    x.events = wp.zeros((n, obs.arm.task["strokes"] + 1), dtype=Impact)
    x.pulses = wp.empty(round(duration / obs.dt), dtype=wp.vec3)
    x.recorded = wp.zeros(1, dtype=int)
    return x


@wp.kernel(enable_backward=False)
def contacts(
    m: Monitor, count: wp.array(dtype=int), world: wp.array(dtype=int), pair: wp.array(dtype=wp.vec2i),
    frame: wp.array(dtype=wp.mat33), dist: wp.array(dtype=float), rows: wp.array2d(dtype=int),
    force: wp.array2d(dtype=float),
):
    k = wp.tid()
    if k >= count[0]:
        return
    e = world[k]
    a = pair[k][0]
    b = pair[k][1]
    row = rows[k, 0]
    if row < 0 or row >= force.shape[1]:
        return
    if a == m.handle or b == m.handle:
        side = m.jaw[b] if a == m.handle else m.jaw[a]
        if side > 0 and force[e, row] > 1.e-3:
            wp.atomic_max(m.loads, e, side, 1.0)
    elif (a == m.face and b == m.cap) or (b == m.face and a == m.cap):
        # The native elliptic, condim-3 contact rows are normal, tangent 1 and tangent 2.
        if row + 2 < force.shape[1]:
            f = wp.vec3(force[e, row], force[e, row+1], force[e, row+2])
            axial = (wp.transpose(frame[k]) @ f)[2]
            wp.atomic_add(m.loads, e, 0, axial if a == m.cap else -axial)
            wp.atomic_max(m.loads, e, 3, -dist[k])


@wp.kernel(enable_backward=False)
def record(
    m: Monitor, ticks: wp.array(dtype=int), previous: wp.array(dtype=float),
    q: wp.array2d(dtype=float), v: wp.array2d(dtype=float), xpos: wp.array2d(dtype=wp.vec3),
    xmat: wp.array2d(dtype=wp.mat33),
):
    e = wp.tid()
    i = ticks[e]
    t = F(i)*m.dt
    dt = float(m.dt)
    o = m.obs[e]
    if i == 0:
        o.first_grip = F(-1.0)
        o.lift_time = F(-1.0)
        o.previous_z = m.initial_z
    xyz = xpos[e, m.hammer] + xmat[e, m.hammer] @ m.local
    vz = (o.previous_z - xyz[2])/dt
    o.previous_z = xyz[2]
    o.lift = xyz[2] - m.initial_z
    o.max_lift = wp.max(o.lift, o.max_lift)
    for j in range(9):
        m.speeds[e, j] = wp.max(m.speeds[e, j], wp.abs(v[e, j]))
    o.jaws = int(m.loads[e, 1] + m.loads[e, 2])
    if o.jaws == 2:
        if o.first_grip < F(0.0):
            o.first_grip = t
        o.bilateral_steps += 1
    if o.lift_time < F(0.0) and o.lift > .010:
        o.lift_time = t
    advance = q[e, q.shape[1]-1]
    if t < m.start:
        o.prestrike_depth = advance
    o.max_overlap = wp.max(o.max_overlap, m.loads[e, 3])
    o.force = wp.max(0.0, m.loads[e, 0])
    o.peak = wp.max(o.peak, o.force)
    width = m.window.shape[1]
    m.window[e, i % width] = o.force
    if o.force > 1.0:
        if t - m.last_hit[e] > F(.060):
            if o.count < m.events.shape[1]:
                event = Impact()
                event.time_s = t
                event.speed_m_s = vz
                event.offset_m = wp.length(wp.vec2(xyz[0]-m.centre[0], xyz[1]-m.centre[1]))
                event.advance_before_m = previous[e]
                event.jaws = o.jaws
                m.events[e, o.count] = event
            o.count += 1
        m.last_hit[e] = t
    if o.count > 0 and o.count <= m.events.shape[1]:
        hit = m.events[e, o.count-1]
        age = t - hit.time_s
        if o.force > 1.0:
            hit.peak_N = wp.max(hit.peak_N, o.force)
            hit.impulse_Ns += o.force*dt
            hit.contact_s += dt
        if age < F(.040):
            total = float(0.0)
            for j in range(width):
                total = total + m.window[e, j]
            hit.peak_1ms_N = wp.max(hit.peak_1ms_N, total/float(wp.min(i+1, width)))
            o.peak_1ms = wp.max(o.peak_1ms, hit.peak_1ms_N)
        if age <= F(.020):
            hit.advance_20ms_m = advance - hit.advance_before_m
        hit.advance_after_m = advance
        m.events[e, o.count-1] = hit
        if e == 0 and (age < F(.040) or o.force > 1.0):
            k = m.recorded[0]
            if k < m.pulses.shape[0]:
                m.pulses[k] = wp.vec3(float(t), o.force, advance)
            m.recorded[0] = k + 1
    m.obs[e] = o
