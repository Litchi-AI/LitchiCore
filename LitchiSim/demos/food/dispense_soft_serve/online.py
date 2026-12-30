"""Contact-driven gate and finite pressurised reservoir on CUDA.

Only the right hand's nominal poses come from FK. The hinge and hydraulic
state are advanced one tick at a time, including during MPM dispensing.
"""

import math

import numpy as np
import warp as wp

from litchisim.engine.backend.cuda_mj import CudaMjStep
from litchisim.engine.backend.custom.hydraulics_batch import PI, tube_resistance
from litchisim.engine.backend.custom.hydraulics_controls import reset_mask, reset_rigid

F = wp.float64


@wp.struct
class Gate:
    tick: int
    shift: wp.vec3
    angle: float
    opening: F
    normal: float
    overlap: float
    friction_limit: float
    torque: float
    work: F
    rate: F
    volume: F
    thrust: F
    invalid: int


@wp.struct
class Tube:
    resistance: F
    threshold: F


@wp.struct
class Pipe:
    neck: Tube
    cap: Tube
    die: F
    length: F
    port: F
    edge: F
    tau: F
    viscosity: F
    density: F
    rack: F
    travel: F
    friction: F
    start: F
    dt: F


@wp.func
def _tube(radius: F, span: F, tau: F, mu: F):
    t = Tube()
    t.resistance = tube_resistance(mu, span, radius)
    t.threshold = F(2.) * tau * span / radius
    return t


@wp.func
def _drop(t: Tube, q: F):
    # Invert qR = p - 4y/3 + y^4/(3p^3), y the yield pressure.
    # Iterate on the excess p-y. Its residual and derivative both have
    # factored forms that do not subtract nearly equal pressure terms.
    v = t.resistance * q
    y = t.threshold
    x = v + wp.min(y/F(3.), wp.sqrt(v*y/F(2.)))
    for i in range(4):
        u = x / (x + y)
        a = y / (x + y)
        r = x * u * (F(3.) + a * (F(2.) + a)) / F(3.) - v
        x -= r / (u * (F(1.) + a) * (F(1.) + a*a))
    a = y / (x + y)
    slope = t.resistance / ((x / (x + y)) * (F(1.) + a) * (F(1.) + a*a))
    return wp.vec2d(x, slope)


@wp.func
def flow(p: Pipe, opening: F, pressure: F):
    """Common flux through the round gate segment, neck and star cap."""
    z = F(0.)
    e = wp.min(p.port, opening - p.edge)
    if e <= -p.port or pressure <= z:
        return z
    area = p.port*p.port*wp.acos(-e/p.port) + e*wp.sqrt(wp.max(z, p.port*p.port-e*e))
    if area <= z:
        return z
    gate = _tube(wp.sqrt(area/PI), p.length, p.tau, p.viscosity)
    excess = pressure - (gate.threshold + p.neck.threshold + p.cap.threshold)
    if excess <= z:
        return z
    # Each excess pressure is bounded above by R*q + sqrt(y*R*q/2).
    # Inverting their sum gives a positive lower bound on the common
    # flux. The exact drop is increasing and concave, so Newton steps
    # from this side approach the root without crossing it.
    a = gate.resistance + p.neck.resistance + p.cap.resistance
    b = (wp.sqrt(gate.resistance * gate.threshold * F(.5))
         + wp.sqrt(p.neck.resistance * p.neck.threshold * F(.5))
         + wp.sqrt(p.cap.resistance * p.cap.threshold * F(.5)))
    root = F(2.) * excess / (b + wp.sqrt(b*b + F(4.)*a*excess))
    q = root * root
    if q <= z:
        return z
    for iteration in range(4):
        total = _drop(gate, q) + _drop(p.neck, q) + _drop(p.cap, q)
        q += (excess - total[0]) / total[1]
    return q


@wp.kernel(enable_backward=False)
def _drive(p: Pipe, states: wp.array(dtype=Gate), poses: wp.array3d(dtype=float),
           actions: wp.array(dtype=wp.vec3), pressure: wp.array(dtype=F),
           capacity: wp.array(dtype=F), friction: wp.array2d(dtype=float),
           q: wp.array2d(dtype=float), v: wp.array2d(dtype=float)):
    e, b = wp.tid()
    d = states[e]
    k = wp.min(d.tick, poses.shape[0]-1)
    speed = actions[e]
    if not wp.isfinite(speed) or not wp.isfinite(pressure[e]) or not wp.isfinite(capacity[e]) or capacity[e] < F(0.):
        speed = wp.vec3()
    shift = d.shift + speed * float(p.dt)
    for j in range(7):
        q[e, 1+7*b+j] = poses[k, b, j]
    for j in range(6):
        v[e, 1+6*b+j] = poses[k, b, 7+j]
    for j in range(3):
        q[e, 1+7*b+j] += shift[j]
        v[e, 1+6*b+j] += speed[j]
    if b == 0:
        # Shift is integrated in _measure. No pose thread observes a
        # partially advanced hand during this launch.
        friction[e, 0] = float(wp.abs(pressure[e]) * p.friction) if wp.isfinite(pressure[e]) else 0.


@wp.kernel(enable_backward=False)
def _loads(n: wp.array(dtype=int), ids: wp.array(dtype=int), dist: wp.array(dtype=float),
           address: wp.array2d(dtype=int), efc: wp.array2d(dtype=float), loads: wp.array2d(dtype=float)):
    i = wp.tid()
    if i < n[0]:
        e = ids[i]
        row = address[i, 0]
        if row >= 0 and row < efc.shape[1]:
            wp.atomic_add(loads, e, 0, efc[e, row])
        wp.atomic_max(loads, e, 1, -dist[i])


@wp.kernel(enable_backward=False)
def _measure(p: Pipe, states: wp.array(dtype=Gate), actions: wp.array(dtype=wp.vec3),
             pressure: wp.array(dtype=F), capacity: wp.array(dtype=F), loads: wp.array2d(dtype=float),
             q: wp.array2d(dtype=float), v: wp.array2d(dtype=float), trace: wp.array2d(dtype=F),
             friction: wp.array2d(dtype=int), force: wp.array2d(dtype=float), nefc: wp.array(dtype=int)):
    e = wp.tid()
    d = states[e]
    k = d.tick
    if k >= trace.shape[0] or not wp.isfinite(actions[e]) or not wp.isfinite(pressure[e]) or not wp.isfinite(capacity[e]) or capacity[e] < d.volume:
        d.invalid = 1
    d.shift += actions[e] * float(p.dt)
    # The pressure sets an upper bound. Read the actual friction
    # torque from the constrained hinge and accumulate its work.
    row = friction[e, 0]
    d.friction_limit = float(wp.abs(pressure[e]) * p.friction)
    d.torque = 0.
    if row >= 0 and row < nefc[e] and row < force.shape[1] and d.friction_limit > 0.:
        d.torque = force[e, row]
        d.work -= F(d.torque) * (F(q[e, 0]) - F(d.angle))
    elif d.friction_limit > 0.:
        d.invalid = 2
    d.angle = q[e, 0]
    d.normal = loads[e, 0]
    d.overlap = loads[e, 1]
    d.opening = wp.clamp(F(d.angle) * p.rack, F(0.), p.travel)
    d.rate = F(0.)
    if k > 0 and d.invalid == 0 and capacity[e] > d.volume:
        flux = flow(p, d.opening, pressure[e])
        d.rate = wp.min(flux, (capacity[e] - d.volume) / p.dt)
        d.volume = wp.min(capacity[e], d.volume + d.rate * p.dt)
    d.thrust = p.density * d.rate * d.rate / p.die
    if e == 0 and k < trace.shape[0]:
        trace[k, 0] = p.start + F(k)*p.dt
        trace[k, 1] = F(d.angle)
        trace[k, 2] = F(v[e, 0])
        trace[k, 3] = F(d.normal)
        trace[k, 4] = F(d.overlap)
    d.tick += 1
    states[e] = d


@wp.kernel
def _reset(selected: wp.array(dtype=wp.bool), states: wp.array(dtype=Gate)):
    e = wp.tid()
    if selected[e]:
        states[e] = Gate()


def _tube_spec(ss, radius, length):
    t = Tube()
    t.resistance = 8. * ss['viscosity'] * length / (math.pi * radius**4)
    t.threshold = 2. * ss['shear_yield_stress'] * length / radius
    return t


class LeverBatch:
    """Per-world extra hand velocity (m/s), pressure (Pa) and supply (m³)."""

    def __init__(self, lever, law, t0, t1, set_time, *, device="cuda:0", num_envs=1, hand_poses=None):
        from .lever import gate_friction_torque, rack_radius

        model, cfg = lever.model, lever.cfg
        self.dt = model.opt.timestep
        self.start = t0
        self.count = int(round((t1-t0) / self.dt)) + 1
        table = hand_poses
        if table is None:
            table = lever.hand_table(t0 + self.dt * np.arange(self.count), set_time)
        if table.shape != (self.count, len(lever.solids), 13) or not np.isfinite(table).all():
            raise ValueError("expected one pose and velocity per hand solid at each hinge tick")
        self.rigid = r = CudaMjStep(model, lever.data, device=device, num_envs=num_envs,
                                    contacts=64, rows=256, ccd_contacts=64,
                                    batch_sizes={"dof_frictionloss": num_envs})
        self.n, self.device = num_envs, r.device
        ss, path = law.ss, law.flow
        f = path.f
        p = self.p = Pipe()
        p.neck = _tube_spec(ss, path.r_port, f['throat_length'])
        p.cap = _tube_spec(ss, math.sqrt(path.die_area/math.pi), f['cap_length'])
        p.port, p.die = path.r_port, path.die_area
        p.edge, p.length = f['gate_half_length'], f['gate_thickness'] + 2*f['plate']
        p.tau, p.viscosity, p.density = ss['shear_yield_stress'], ss['viscosity'], ss['density']
        p.rack, p.travel = rack_radius(cfg), law.full
        p.friction = gate_friction_torque(cfg, 1.)
        p.start, p.dt = t0, self.dt
        with wp.ScopedDevice(self.device):
            self.state = wp.zeros(self.n, dtype=Gate)
            self.poses = wp.array(table, dtype=float)
            self.trace = wp.zeros((self.count, 5), dtype=F)
            self.actions = wp.zeros(self.n, dtype=wp.vec3)
            self.pressure = wp.full(self.n, law.pressure, dtype=F)
            self.capacity = wp.full(self.n, ss['capacity_ml'] * 1e-6, dtype=F)
            self.loads = wp.zeros((self.n, 2), dtype=float)
        self.cursor = 0

    def _advance(self):
        r = self.rigid
        d = r.data
        wp.launch(_drive, (self.n, self.poses.shape[1]), inputs=[self.p, self.state, self.poses,
                  self.actions, self.pressure, self.capacity, r.model.dof_frictionloss, d.qpos, d.qvel])
        r.integrate()
        r.check_step()
        self.loads.zero_()
        wp.launch(_loads, d.naconmax, inputs=[d.nacon, d.contact.worldid, d.contact.dist,
                  d.contact.efc_address, d.efc.force, self.loads])
        wp.launch(_measure, self.n, inputs=[self.p, self.state, self.actions, self.pressure, self.capacity,
                  self.loads, d.qpos, d.qvel, self.trace, d.dof_frictionadr, d.efc.force, d.nefc])

    def step(self):
        self.rigid.step(self._advance)
        self.cursor += 1

    def advance_to(self, time):
        """Match the single MPM world using a right-endpoint flux on each hinge step."""
        if self.n != 1:
            raise ValueError("one MPM inlet needs one live lever")
        target = min(self.count, 1 + math.ceil(max(0., time - self.start) / self.dt))
        while self.cursor < target:
            self.step()
        return max(0., min(self.dt, self.start + (self.cursor-1)*self.dt - time))

    def angle(self, time):
        """One display sample, never used for physics."""
        x = np.clip((time-self.start)/self.dt, 0., max(0, self.cursor-1))
        i = int(x)
        pair = self.trace[i:min(i+2, self.cursor)].numpy()
        return float(pair[0, 1] + (x-i) * (pair[-1, 1]-pair[0, 1]))

    def reset(self, mask=None):
        selected = reset_mask(mask, self.n, self.device)
        reset_rigid(self.rigid, selected)
        wp.launch(_reset, self.n, inputs=[selected, self.state], device=self.device)
        if mask is None:
            self.cursor = 0

    def validate(self):
        self.rigid.validate()
        state = self.state.numpy()
        if state["invalid"].any() or not np.isfinite(state["volume"]).all():
            raise RuntimeError("invalid lever episode or hydraulic state")
        return state
