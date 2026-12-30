"""Contact and reservoir dynamics for independently operated FR3 pairs on CUDA."""

import math

import mujoco
import numpy as np
import warp as wp

from litchisim.engine.backend import host_mjcf
from litchisim.engine.backend.cuda_mj import CudaMjStep
from litchisim.engine.backend.custom.hydraulics_batch import bingham_tube_flow
from litchisim.engine.backend.custom.hydraulics_controls import reset_mask, reset_rigid
from demos.industrial.insole_trimming import geometry

from .motion import END, Servo
from .paste import AREA, BORE_LENGTH, DENSITY, EXIT, MODULUS, OFFSET, WEIGHT, YIELD
from .scene import HOLE, M, TIP, TRAVEL, make
from .simulate import classify

F = wp.float64


@wp.struct
class Tube:
    tick: int
    pressure: F
    head: F
    rate: F
    emitted: F
    thrust: F
    unload: float
    speed: float
    gap: float
    invalid: int


@wp.struct
class Controller:
    dt: F
    stride: int
    tube: int
    brush: int
    carry: float
    offset: wp.vec3
    brush_com: wp.vec3
    pos: wp.array2d(dtype=float)
    vel: wp.array2d(dtype=float)
    acc: wp.array2d(dtype=float)
    gains: wp.array(dtype=float)
    kd: wp.array(dtype=float)
    closing: wp.array(dtype=float)
    limits: wp.array(dtype=float)


@wp.struct
class Trace:
    poses: wp.array2d(dtype=float)
    reference: wp.array2d(dtype=float)
    flow: wp.array2d(dtype=F)
    loads: wp.array2d(dtype=float)
    applied: wp.array2d(dtype=float)
    window: wp.array2d(dtype=float)
    dose: wp.array(dtype=F)


@wp.func
def orientation(q: wp.array2d(dtype=float), e: int, j: int):
    return wp.quat(q[e, j+1], q[e, j+2], q[e, j+3], q[e, j])


@wp.func
def location(q: wp.array2d(dtype=float), e: int, i: int):
    return wp.vec3(q[e, i], q[e, i+1], q[e, i+2])


@wp.func
def dispense(d: Tube, dt: F, stroke: F, axis_z: F, viscosity: F, capacity: F):
    """One-way discharge to air. A hypothetically empty reservoir cannot exert pressure."""
    d.pressure = F(0.)
    d.rate = F(0.)
    d.head = -F(WEIGHT * TIP * M) * axis_z
    remaining = capacity - d.emitted
    if remaining > F(0.):
        d.pressure = wp.max(F(0.), (stroke * F(AREA) - d.emitted) * F(MODULUS))
        dp = wp.max(F(0.), d.pressure + d.head)
        flux = bingham_tube_flow(dp, F(HOLE), F(BORE_LENGTH), F(YIELD), viscosity)
        d.rate = wp.min(remaining / dt, flux)
        d.emitted = wp.min(capacity, d.emitted + d.rate * dt)
    d.thrust = F(DENSITY / EXIT) * d.rate * d.rate
    return d


@wp.kernel
def _control(c: Controller, state: wp.array(dtype=Tube), record: Trace, loads: wp.array2d(dtype=float),
             viscosity: wp.array(dtype=F), capacity: wp.array(dtype=F), reaction: wp.array2d(dtype=float),
             q: wp.array2d(dtype=float), force: wp.array2d(dtype=float),
             wrench: wp.array2d(dtype=wp.spatial_vector)):
    e = wp.tid()
    d = state[e]
    frame = d.tick // c.stride
    sample = d.tick % c.stride == 0
    if sample:
        t = float(F(d.tick) * c.dt)
        if t >= 6.05 and t < 7.37:
            excess = wp.max(0., loads[e, 0] / float(c.stride) - c.carry)
            d.unload = wp.min(.035, d.unload + .0012 * excess)
        for j in range(8):
            loads[e, j] = 0.
    axis = wp.quat_rotate(orientation(q, e, 61), wp.vec3(1., 0., 0.))
    brush = orientation(q, e, 69)
    if not wp.isfinite(viscosity[e]) or viscosity[e] <= F(0.) or not wp.isfinite(capacity[e]) or capacity[e] < F(0.):
        d.invalid = 1
    previous = d.emitted
    if d.invalid == 0:
        d = dispense(d, c.dt, F(q[e, 65]), F(axis[2]), viscosity[e], capacity[e])
    force[e, 64] = -float(F(AREA) * d.pressure)
    f = -axis * float(d.thrust)
    f[2] += float(F(WEIGHT) * d.emitted)
    wrench[e, c.tube] = wp.spatial_vector(f, wp.vec3())
    load = location(reaction, e, 0)
    torque = location(reaction, e, 3) + wp.cross(wp.quat_rotate(brush, c.offset - c.brush_com), load)
    wrench[e, c.brush] = wp.spatial_vector(load, torque)
    tip = location(q, e, 58) + float(TIP * M) * axis
    start = wp.quat_rotate_inv(brush, tip - location(q, e, 66)) - c.offset
    direction = wp.quat_rotate_inv(brush, axis)
    if direction[2] < -.5 and wp.abs(start[0]) < .020 and wp.abs(start[1]) < .012:
        clearance = start[2] - .0056 * wp.sqrt(wp.max(0., 1. - direction[2]*direction[2]))
        d.gap = wp.min(d.gap, clearance)
    if e == 0:
        record.dose[d.tick % c.stride] = previous
    if sample and e == 0 and frame < record.flow.shape[0]:
        record.flow[frame, 0] = F(q[e, 65])
        record.flow[frame, 1] = d.pressure
        record.flow[frame, 2] = d.head
        record.flow[frame, 3] = d.rate
        record.flow[frame, 4] = previous
        for j in range(6):
            record.applied[frame, j] = reaction[e, j]
    state[e] = d


@wp.kernel
def _servo(c: Controller, state: wp.array(dtype=Tube), external: wp.array(dtype=wp.bool),
           actions: wp.array2d(dtype=float), q: wp.array2d(dtype=float), v: wp.array2d(dtype=float),
           bias: wp.array2d(dtype=float), accel: wp.array2d(dtype=float), force: wp.array2d(dtype=float),
           record: Trace):
    e, j = wp.tid()
    d = state[e]
    k = wp.min(d.tick, c.pos.shape[0] - 1)
    if e == 0:
        record.window[d.tick % c.stride, j] = q[e, j]
    if d.tick % c.stride == 0 and d.tick // c.stride < record.poses.shape[0]:
        if e == 0:
            record.poses[d.tick // c.stride, j] = q[e, j]
        if e == 1:
            record.reference[d.tick // c.stride, j] = q[e, j]
    if j >= 58:
        return
    desired = c.pos[k, j]
    speed = c.vel[k, j]
    feed = c.acc[k, j]
    if external[e]:
        desired = actions[e, j]
        speed = 0.
        feed = 0.
    elif j >= 7 and j < 29:
        sec = float(F((k // c.stride) * c.stride) * c.dt)
        desired -= wp.clamp((8.13 - sec) / .28, 0., 1.) * d.unload * c.closing[j-7]
    error, rate = desired - q[e, j], speed - v[e, j]
    if j % 29 < 7:
        accel[e, j] = feed + 6400. * error + 145. * rate
    else:
        i = (j // 29) * 22 + j % 29 - 7
        force[e, j] = wp.clamp(c.gains[i]*error + c.kd[i]*rate + bias[e, j], -1.2, 1.2)


@wp.kernel
def _torque(c: Controller, mass_times_accel: wp.array2d(dtype=float), bias: wp.array2d(dtype=float),
            v: wp.array2d(dtype=float), force: wp.array2d(dtype=float)):
    e, i = wp.tid()
    j = 29 * (i // 7) + i % 7
    force[e, j] = wp.clamp(mass_times_accel[e, j] + bias[e, j] + v[e, j], -c.limits[i], c.limits[i])


@wp.kernel
def _contacts(n: wp.array(dtype=int), world: wp.array(dtype=int), pairs: wp.array(dtype=wp.vec2i),
              distance: wp.array(dtype=float), address: wp.array2d(dtype=int), forces: wp.array2d(dtype=float),
              tags: wp.array2d(dtype=int), loads: wp.array2d(dtype=float), deepest: wp.array(dtype=float),
              pair_depth: wp.array2d(dtype=float)):
    i = wp.tid()
    if i < n[0]:
        e, pair, row = world[i], pairs[i], address[i, 0]
        wp.atomic_max(deepest, e, -distance[i])
        if e == 0:
            wp.atomic_max(pair_depth, pair[0], pair[1], -distance[i])
        if row >= 0 and row < forces.shape[1]:
            wp.atomic_add(loads, e, tags[pair[0], pair[1]], forces[e, row])


@wp.kernel
def _finish(c: Controller, state: wp.array(dtype=Tube), record: Trace, loads: wp.array2d(dtype=float),
            v: wp.array2d(dtype=float)):
    e = wp.tid()
    d = state[e]
    for i in range(7):
        d.speed = wp.max(d.speed, wp.max(wp.abs(v[e, i]), wp.abs(v[e, i+29])))
    d.tick += 1
    if e == 0 and d.tick % c.stride == 0 and d.tick // c.stride <= record.loads.shape[0]:
        for j in range(8):
            record.loads[d.tick // c.stride - 1, j] = loads[e, j] / float(c.stride)
    state[e] = d


@wp.kernel
def _reset(mask: wp.array(dtype=wp.bool), state: wp.array(dtype=Tube), loads: wp.array2d(dtype=float),
           deepest: wp.array(dtype=float), reaction: wp.array2d(dtype=float)):
    e = wp.tid()
    if mask[e]:
        d = Tube()
        d.gap = 1.
        state[e] = d
        deepest[e] = 0.
        for j in range(8):
            loads[e, j] = 0.
        for j in range(6):
            reaction[e, j] = 0.


@wp.kernel
def _clear_pairs(selected: wp.array(dtype=wp.bool), pair_depth: wp.array2d(dtype=float)):
    i, j = wp.tid()
    if selected[0]:
        pair_depth[i, j] = 0.


class TubeBatch:
    """Two torque-controlled arms, loose tube and brush, with a passive squeeze joint.

    One step is one rigid tick. Optional external actions are 58 joint targets
    in radians. A particle solver may write the brush wrench about its head
    into reaction. The pose and flow traces are observation buffers only.
    """

    def __init__(self, hz=2500, viscosity=17.5, shift_m=0., control="default", *, num_envs=1, device="cuda:0"):
        if type(hz) is not int or hz < 2000 or hz % 100 or not 8 <= viscosity <= 40:
            raise ValueError("invalid contact rate or viscosity")
        self.hz, self.control, self.shift_m = hz, control, shift_m
        m = self.model = make(1. / hz, shift_m)
        d = mujoco.MjData(m)
        steps = round(END * hz)
        self.stride = hz // 100
        self.bins = steps // self.stride
        servo = Servo(m, np.arange(steps) / hz, control)
        d.qpos[:58] = servo.pos[0]
        host_mjcf.kinematics(m, d)
        self.initial = d.qpos.copy()
        self.rigid = CudaMjStep(m, d, device=device, num_envs=num_envs, contacts=160, rows=768)
        self.n, self.device = num_envs, self.rigid.device
        self.backend = self.rigid.solver.import_mujoco()[1]
        with wp.ScopedDevice(self.device):
            # The first torque command uses the precomputed mass matrix
            # and bias terms. Restore only the selected rows on a reset.
            data = self.rigid.data
            self.initial_fields = tuple((wp.clone(a[:1]), a) for a in (data.M, data.qfrc_bias))
            p = self.p = Controller()
            p.dt, p.stride = 1. / hz, self.stride
            p.tube, p.brush = m.body("tube").id, m.body("brush").id
            p.carry = float(servo.carry_limit)
            p.offset, p.brush_com = wp.vec3(*OFFSET), wp.vec3(*m.body_ipos[p.brush])
            for key in ("pos", "vel", "acc", "gains", "kd"):
                setattr(p, key, wp.array(getattr(servo, key), dtype=float))
            p.closing = wp.array(geometry.SHUT - geometry.GRIP, dtype=float)
            p.limits = wp.array(servo.arm_limit, dtype=float)
            self.tags = wp.array(classify(m), dtype=int)
            self.state = wp.zeros(self.n, dtype=Tube)
            self.deepest = wp.zeros(self.n, dtype=float)
            self.pair_depth = wp.zeros(self.tags.shape, dtype=float)
            self.external = wp.zeros(self.n, dtype=wp.bool)
            self.actions = wp.zeros((self.n, 58), dtype=float)
            self.loads = wp.zeros((self.n, 8), dtype=float)
            self.reaction = wp.zeros((self.n, 6), dtype=float)
            self.viscosity = wp.full(self.n, viscosity, dtype=F)
            self.capacity = wp.full(self.n, TRAVEL * AREA, dtype=F)
            self.qdd = wp.zeros((self.n, m.nv), dtype=float)
            self.forces = wp.zeros_like(self.qdd)
            log = self.record = Trace()
            log.poses = wp.zeros((self.bins, m.nq), dtype=float)
            log.reference = wp.zeros_like(log.poses)
            log.loads = wp.zeros((self.bins, 8), dtype=float)
            log.applied = wp.zeros((self.bins, 6), dtype=float)
            log.flow = wp.zeros((self.bins, 5), dtype=F)
            log.window = wp.empty((self.stride, m.nq), dtype=float)
            log.dose = wp.empty(self.stride, dtype=F)
            self._clear(None)

    def _clear(self, mask):
        selected = reset_mask(mask, self.n, self.device)
        wp.launch(_clear_pairs, self.pair_depth.shape, inputs=[selected, self.pair_depth], device=self.device)
        wp.launch(_reset, self.n, inputs=[selected, self.state, self.loads, self.deepest, self.reaction],
                  device=self.device)

    def reset(self, mask=None):
        selected = reset_mask(mask, self.n, self.device)
        reset_rigid(self.rigid, selected, initial_fields=self.initial_fields)
        self._clear(selected)

    def _advance(self):
        r = self.rigid
        d = r.data
        wp.launch(_control, self.n, inputs=[self.p, self.state, self.record, self.loads, self.viscosity,
                  self.capacity, self.reaction, d.qpos, d.qfrc_applied, d.xfrc_applied])
        wp.launch(_servo, (self.n, self.model.nq), inputs=[self.p, self.state, self.external, self.actions,
                  d.qpos, d.qvel, d.qfrc_bias, self.qdd, d.qfrc_applied, self.record])
        self.backend.mul_m(r.model, d, self.forces, self.qdd)
        wp.launch(_torque, (self.n, 14), inputs=[self.p, self.forces, d.qfrc_bias, d.qvel, d.qfrc_applied])
        r.integrate()
        r.check_step()
        wp.launch(_contacts, d.naconmax, inputs=[d.nacon, d.contact.worldid, d.contact.geom, d.contact.dist,
                  d.contact.efc_address, d.efc.force, self.tags, self.loads, self.deepest, self.pair_depth])
        wp.launch(_finish, self.n, inputs=[self.p, self.state, self.record, self.loads, d.qvel])

    def step(self):
        self.rigid.step(self._advance)

    def peak_pair(self):
        depth = self.pair_depth.numpy()
        if not np.any(depth):
            return ""
        i, j = np.unravel_index(np.argmax(depth), depth.shape)
        return f"{self.model.geom(int(i)).name} / {self.model.geom(int(j)).name}"

    def validate(self):
        self.rigid.validate()
        state = self.state.numpy()
        if state["invalid"].any():
            raise RuntimeError("invalid hydraulic inputs")
        return state
