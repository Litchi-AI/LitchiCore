"""Moving boundaries and conservative transfers on the native MPM device."""
import numpy as np
import warp as wp

from .device_exchange import Storage, _limits_at, _outlets_at
from .device_film import Material
from .device_lift import _join
from .device_motion import _ease
from .device_rigid import Boundary
from .device_transfer import Interface, _classify_at, _emit_at, _retire

F = wp.float64
V = wp.vec3d
M = wp.mat33d
W = wp.spatial_vector


@wp.struct
class Frame:
    interface: Interface
    velocity: V
    spin: V
    nozzle: V
    axis: V
    flow_velocity: V
    capture: int


@wp.struct
class Moving:
    released: int
    first: int
    jaw: V
    width: F
    duration: F
    tip: V
    dt: F
    count: int
    mass: wp.array(dtype=F)
    inverse: wp.array(dtype=M)
    free: wp.array(dtype=wp.spatial_vectord)
    frame: wp.array(dtype=Frame)
    ledger: wp.array(dtype=int)
    fault: wp.array(dtype=int)


@wp.func
def _quat(a: Boundary):
    return wp.normalize(wp.quat_from_matrix(M(a.rotation)))


@wp.kernel
def _work(p: Moving, states: wp.array(dtype=Boundary), t: F, previous: wp.array(dtype=W),
          body_q: wp.array(dtype=wp.transform), body_qd: wp.array(dtype=W), com: wp.array(dtype=wp.vec3)):
    # Rigid observations order the upper board first. Newton's liquid body
    # array orders the lower board first when it is released from the vise.
    f = p.frame[0]
    m = f.interface
    rb = wp.quat_to_matrix(_quat(states[0]))
    pb = V(states[0].pos)
    if p.released == 1:
        lower = states[3]
        m.lower = V(lower.pos)
        m.lower_r = wp.transpose(wp.quat_to_matrix(_quat(lower)))
        m.upper = m.c + m.lower_r*(pb - m.lower)
        m.upper_r = wp.transpose(m.lower_r*rb)
        f.velocity = V(lower.linear)
        f.spin = V(lower.angular)
        u = wp.clamp(t / p.duration, F(0.), F(1.))
        pos = p.jaw
        pos[0] = p.width*_ease(u)
        vel = p.width*F(30.)*u*u*(F(1.)-u)*(F(1.)-u)/p.duration
        body_q[2] = wp.transform(wp.vec3(pos), wp.quat_identity())
        body_qd[2] = W(float(vel), 0., 0., 0., 0., 0.)
        com[2] = wp.vec3(pos)
    else:
        if p.first == 1:
            # The lower board and jaw are fixed until release. The jaw
            # mesh is already expressed in the fixture's coordinates.
            body_q[0] = wp.transform(wp.vec3(m.c), wp.quat_identity())
            body_q[2] = wp.transform_identity()
            body_qd[0] = W()
            body_qd[2] = W()
            com[0] = wp.vec3(m.c)
            com[2] = wp.vec3()
        m.upper = pb
        m.upper_r = wp.transpose(rb)
        bottle = states[1]
        q = _quat(bottle)
        f.nozzle = V(bottle.pos) + wp.quat_rotate(q, p.tip)
        f.axis = wp.quat_rotate(q, V(F(0.), F(0.), F(1.)))
        f.flow_velocity = V(bottle.linear) + wp.cross(V(bottle.angular), f.nozzle - V(bottle.com))
    # Classify in the lower board's original coordinates.
    ext = V()
    for i in range(3):
        for j in range(3):
            ext[i] += wp.abs(m.upper_r[j, i])*m.half_b[j]
    f.capture = int(m.upper[2]-ext[2] <= m.top+F(.0035)
                    and wp.abs(m.upper[0]-m.c[0]) <= ext[0]+m.half_a[0]
                    and wp.abs(m.upper[1]-m.c[1]) <= ext[1]+m.half_a[1])
    if m.upper_r[2, 2] < F(.98) and (f.capture != 0 or p.ledger[2] != 0):
        wp.atomic_max(p.fault, 0, 5)
        f.capture = 0
    f.interface = m
    p.frame[0] = f

    for j in range(p.count):
        b = states[3*j]
        i = p.count-1-j
        r = _quat(b)
        inv = wp.quat_to_matrix(r)*p.inverse[i]*wp.transpose(wp.quat_to_matrix(r))
        position = b.pos
        lin = V(b.linear) - p.dt*V(wp.spatial_top(previous[j]))/p.mass[i]
        ang = V(b.angular) - p.dt*(inv*V(wp.spatial_bottom(previous[j])))
        p.free[i] = _join(lin, ang)
        slot = p.first + i
        body_q[slot] = wp.transform(position, wp.quat(r))
        body_qd[slot] = W(_join(lin, ang))
        com[slot] = position


@wp.kernel
def _correct(p: Moving, states: wp.array(dtype=Boundary), loads: wp.array(dtype=W),
             force: wp.array(dtype=wp.vec3), torque: wp.array(dtype=wp.vec3),
             body_qd: wp.array(dtype=W)):
    j = wp.tid()
    i = p.count-1-j
    r = wp.quat_to_matrix(_quat(states[3*j]))
    inv = r*p.inverse[i]*wp.transpose(r)
    f, w = force[p.first + i], torque[p.first + i]
    if not wp.isfinite(f) or not wp.isfinite(w):
        wp.atomic_max(p.fault, 0, 6)
        return
    loads[j] = W(f[0], f[1], f[2], w[0], w[1], w[2])
    lin = wp.spatial_top(p.free[i]) + p.dt*V(f)/p.mass[i]
    ang = wp.spatial_bottom(p.free[i]) + p.dt*(inv*V(w))
    body_qd[p.first + i] = W(_join(lin, ang))


@wp.kernel
def _release(p: Moving, samples: wp.array(dtype=V), offset: int, per_layer: int, depth: F, speed: F,
             q: wp.array(dtype=wp.vec3), v: wp.array(dtype=wp.vec3), flags: wp.array(dtype=int)):
    i = wp.tid()
    f = p.frame[0]
    if i + p.ledger[0] >= flags.shape[0]:
        wp.atomic_max(p.fault, 0, 7)
        return
    _emit_at(i, samples, p.ledger[0], offset, per_layer, f.nozzle, f.axis, f.flow_velocity,
             depth, speed, q, v, flags, 1)


@wp.kernel
def _measure(p: Moving, m: Material, s: Storage):
    j = wp.tid()
    f = p.frame[0]
    if f.capture == 0 and p.ledger[2] == 0:
        # Keep inactive outlets dry even while a distant board rotates through vertical.
        for k in range(7):
            s.limits[0, j, k] = F(0.)
        return
    _limits_at(j, m, s, f.interface.upper, wp.transpose(f.interface.upper_r))


@wp.kernel
def _tag(p: Moving, s: Storage, q: wp.array(dtype=wp.vec3), flags: wp.array(dtype=int),
         keys: wp.array(dtype=int), ids: wp.array(dtype=int)):
    i = wp.tid()
    f = p.frame[0]
    if f.capture == 0:
        keys[i] = 2*s.limits.shape[1]+1
        ids[i] = i
        return
    _classify_at(i, f.interface, s.limits[0], q, flags, keys, ids, s.admissions[0])


@wp.kernel
def _discharge(p: Moving, m: Material, s: Storage, incoming: int,
               q: wp.array(dtype=wp.vec3), v: wp.array(dtype=wp.vec3), flags: wp.array(dtype=int)):
    j, i = wp.tid()
    f = p.frame[0]
    first = p.ledger[0]+incoming
    if first+s.change[0][1] > flags.shape[0]:
        wp.atomic_max(p.fault, 0, 8)
        return
    a = f.interface
    normal = V(a.upper_r[2, 0], a.upper_r[2, 1], a.upper_r[2, 2])
    _outlets_at(j, i, m, s, p.dt, normal, a.lower, wp.transpose(a.lower_r),
                f.velocity, f.spin, first, 1, q, v, flags)


@wp.kernel
def _counts(p: Moving, s: Storage, incoming: int, capacity: int):
    delta = s.change[0]
    used = p.ledger[0] + delta[1] + incoming
    live = p.ledger[1] + incoming + delta[1] - delta[0]
    # During closure the film may absorb every particle. The empty
    # sparse grid produces no wrench and can accept the next discharge.
    if (used > capacity or live < 0 or live > used or delta[0] < 0 or delta[1] < 0
            or delta[0] > p.ledger[1] + incoming):
        wp.atomic_max(p.fault, 0, 9)
    p.ledger[0] = used
    p.ledger[1] = live
    p.ledger[2] = delta[2]

class Coupling:
    """Pass measured body state and the liquid reaction directly between solvers."""

    def __init__(self, cell, glue, film):
        self.rigid = r = cell.gpu
        self.device = dev = r.device
        self.glue = glue
        self.exchange = film.exchange
        if glue.model.device != dev or film.solver.device != dev or film.solver.worlds != 1:
            raise ValueError("one shared CUDA device and one MPM reservoir required")
        r.coupled = True
        p = self.data = Moving()
        p.released = int(cell.release_vise)
        p.dt = glue.dt
        p.tip = V(*cell.tip_local)
        p.fault = r.p.fault
        bodies = [cell.board]
        if cell.release_vise:
            bodies.insert(0, r.s.lower)
            p.jaw = V(*cell.data.mocap_pos[r.s.jaw])
            p.width = cell.cfg["lift"]["jaw_open_m"]
            p.duration = cell.cfg["lift"]["release_s"]
        p.count = len(bodies)
        p.first = int(glue.n_bodies == 3 and not cell.release_vise)
        if not p.first and glue.n_bodies != len(bodies) + p.released:
            raise ValueError("unexpected liquid collider ordering")
        p.mass = wp.array(cell.model.body_mass[bodies], dtype=F, device=dev)
        inertia = [np.diag(1./cell.model.body_inertia[b]) for b in bodies]
        p.inverse = wp.array(np.asarray(inertia), dtype=M, device=dev)
        p.free = wp.empty(len(bodies), dtype=wp.spatial_vectord, device=dev)
        p.ledger = wp.array([glue.allocated, glue.active, int(film.wet)], dtype=int, device=dev)
        f = Frame()
        m = Interface()
        m.c = V(*film.c)
        m.half_a = V(*film.ha)
        m.half_b = V(*film.hb)
        m.top, m.dy, m.dx, m.voxel = film.top, film.dy, film.spacing, glue.spec.voxel
        m.lower = m.c
        m.lower_r = M(*np.eye(3).ravel())
        f.interface = m
        p.frame = wp.array([f], dtype=Frame, device=dev)

    def prepare(self, t):
        g, r = self.glue, self.rigid
        r.observe(device_only=True)
        wp.launch(_work, 1, device=self.device, inputs=[
            self.data, r.boundaries, t, r.loads, g.body_q, g.body_qd, g._com_world])

    def transfer(self, n, speed):
        dev, p, g, e = self.device, self.data, self.glue, self.exchange
        s, m, res = e.s, e.solver.material, g.reservoir
        q, v = g.state_0.particle_q, g.state_0.particle_qd
        flags = g.model.particle_flags
        if n:
            wp.launch(_release, n, device=dev, inputs=[
                p, res.samples, g.emitted, len(g._disk), g._slab_depth, speed, q, v, flags])
            g.emitted += n
            g.emitted_volume += n*g.spec.spacing**3

        # Inactive entries sort after every live group. Fixed capacity avoids
        # reading the live particle count on the host between MPM steps.
        count = g.spec.capacity
        wp.launch(_measure, e.n, device=dev, inputs=[p, m, s])
        s.admissions.zero_()
        wp.launch(_tag, count, device=dev, inputs=[p, s, q, flags, res.keys, res.indices])
        wp.utils.radix_sort_pairs(res.keys, res.indices, count)
        wp.launch(_retire, count, device=dev, inputs=[
            s.limits[0], res.keys, res.indices, s.admissions[0], wp.vec3(*g.park), flags, q, v,
            g.state_1.particle_q, g.state_1.particle_qd])
        e.transport()
        wp.launch(_discharge, (e.n, 2), device=dev, inputs=[p, m, s, n, q, v, flags])
        wp.launch(_counts, 1, device=dev, inputs=[p, s, n, count])
        g._notify()

    def react(self):
        g, r = self.glue, self.rigid
        wp.launch(_correct, self.data.count, device=self.device, inputs=[
            self.data, r.boundaries, r.loads, g._f, g._t, g.body_qd])

    def step(self, t):
        g = self.glue
        n, speed = (0, 0.) if self.data.released else g.meter()
        if not (n or g.emitted):
            return
        self.prepare(t)
        self.transfer(n, speed)
        g.advance()
        g.collect()
        self.react()
        g.project()

    def observe(self):
        g = self.glue
        g.allocated, g.active, wet = map(int, self.data.ledger.numpy())
        self.exchange.wet = bool(wet)
        if not (0 <= g.active <= g.allocated <= g.spec.capacity):
            raise RuntimeError("invalid recorded MPM reservoir counts")
        return self.rigid.loads.numpy()[0].astype(float)
