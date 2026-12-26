"""Volume balance and grouped discharge between the wet strips and MPM."""
import numpy as np
import warp as wp

from .device_film import F, V, Material, footprint


@wp.struct
class Storage:
    capacity: F
    dv: F
    volume: wp.array2d(dtype=F)
    flux: wp.array2d(dtype=wp.vec2d)
    split: wp.array2d(dtype=wp.vec2d)
    edge: wp.array2d(dtype=wp.vec2d)
    pending: wp.array2d(dtype=wp.vec2d)
    serial: wp.array2d(dtype=wp.vec2i)
    limits: wp.array3d(dtype=F)
    admissions: wp.array3d(dtype=int)
    releases: wp.array2d(dtype=wp.vec2i)
    offsets: wp.array2d(dtype=int)
    amounts: wp.array(dtype=wp.vec3d)
    change: wp.array(dtype=wp.vec3i)


@wp.func
def _limits_at(j: int, m: Material, s: Storage, position: V, rotation: wp.mat33d):
    span = footprint(m, position, rotation, j)
    s.limits[0, j, 0] = span[1]-(m.center[2]+m.lower[2])
    s.limits[0, j, 1] = span[2]
    s.limits[0, j, 6] = span[0]
    for side in range(2):
        edge = s.edge[0, j][side]
        s.limits[0, j, 2+side] = wp.sqrt(F(4.)*edge/(F(wp.pi)*m.dy))
        s.limits[0, j, 4+side] = wp.floor(wp.max(F(0.), s.capacity-edge)/s.dv)


@wp.kernel(enable_backward=False)
def _limits(m: Material, s: Storage, position: V, rotation: wp.mat33d):
    j = wp.tid()
    _limits_at(j, m, s, position, rotation)


@wp.kernel(enable_backward=False)
def _exchange(m: Material, s: Storage):
    e, j = wp.tid()
    vol = s.volume[e, j]+F(s.admissions[e, j, 0])*s.dv
    gap = s.limits[e, j, 0]
    width = s.limits[e, j, 1]
    center = s.limits[e, j, 6]
    overflow = wp.max(F(0.), vol-wp.max(F(0.), gap)*width*m.dy)
    s.volume[e, j] = vol-overflow
    flux = s.flux[e, j]
    ratio = s.split[e, j]
    total = flux[0]+flux[1]
    if total > F(0.):
        ratio = flux/total
    s.flux[e, j] = wp.vec2d()

    pending = s.pending[e, j]
    edge = s.edge[e, j]
    emit = wp.vec2i()
    for i in range(2):
        # Preserve the ascending slot order of individual edge deposits.
        for k in range(s.admissions[e, j, i+1]):
            edge[i] = edge[i]+s.dv
        sign = F(2*i-1)
        corner = m.center[0]+sign*m.lower[0]
        x = center+sign*width*F(.5)
        discharge = overflow*ratio[i]
        held = F(0.)
        if width > F(0.) and wp.abs(x-corner) <= m.spacing*F(.5):
            held = wp.min(discharge, wp.max(s.capacity-edge[i], F(0.)))
        edge[i] = edge[i]+held
        balance = pending[i]+(discharge-held)
        if balance >= s.dv:
            emit[i] = int(balance/s.dv)
            balance -= F(emit[i])*s.dv
        pending[i] = balance
    s.pending[e, j] = pending
    s.edge[e, j] = edge
    s.releases[e, j] = emit
    s.serial[e, j] = s.serial[e, j]+emit


@wp.kernel(enable_backward=False)
def _prefix(s: Storage):
    # Compact by strip and then side, as in the reference outlet order.
    e = wp.tid()
    removed = int(0)
    added = int(0)
    liquid = F(0.)
    stored = F(0.)
    for j in range(s.volume.shape[1]):
        removed += s.admissions[e, j, 0]+s.admissions[e, j, 1]+s.admissions[e, j, 2]
        s.offsets[e, j] = added
        count = s.releases[e, j]
        added += count[0]+count[1]
        liquid += s.volume[e, j]
        extra = s.pending[e, j]+s.edge[e, j]
        stored += extra[0]+extra[1]
    amounts = s.amounts[e]
    amounts[0] += F(removed)*s.dv
    amounts[1] += F(added)*s.dv
    amounts[2] = wp.max(amounts[2], wp.abs(amounts[0]-liquid-stored-amounts[1]))
    s.amounts[e] = amounts
    s.change[e] = wp.vec3i(removed, added, int(liquid > F(0.)))


@wp.func
def _outlets_at(j: int, i: int, m: Material, s: Storage, dt: F, normal: V,
             origin: V, rotation: wp.mat33d, linear: V, angular: V,
             first: int, active: int, q: wp.array(dtype=wp.vec3),
             v: wp.array(dtype=wp.vec3), flags: wp.array(dtype=int)):
    count = s.releases[0, j]
    n = count[i]
    if n == 0:
        return
    offset = first+s.offsets[0, j]+i*count[0]
    start = s.serial[0, j][i]-n
    sign = F(2*i-1)
    center = s.limits[0, j, 6]
    width = s.limits[0, j, 1]
    x = center+sign*width*F(.5)
    corner = m.center[0]+sign*m.lower[0]
    gap = wp.max(F(0.), s.limits[0, j, 0]-(x-center)*normal[0]/normal[2])
    speed = F(n)*s.dv/(dt*m.dy*wp.max(gap, m.spacing))
    edge = s.edge[0, j][i]
    radius = F(0.)
    if width > F(0.) and wp.abs(x-corner) <= m.spacing*F(.5) and edge > F(0.):
        x = corner
        radius = wp.sqrt(F(4.)*edge/(F(wp.pi)*m.dy))
        speed = F(0.)
    for k in range(n):
        index = start+k
        y = m.y[j]+((F(index%4)+F(.5))*F(.25)-F(.5))*m.dy
        frac = F(index)*F(.61803398875)
        z = m.center[2]+m.lower[2]+gap*(frac-wp.floor(frac))
        if radius > F(0.):
            z = m.center[2]+m.lower[2]-radius
        arm = rotation*(V(x+sign*m.spacing*F(.5), y, z)-m.center)
        vel = linear+wp.cross(angular, arm)+rotation*V(sign*speed, F(0.), F(0.))
        q[offset+k] = wp.vec3(origin+arm)
        v[offset+k] = wp.vec3(vel)
        flags[offset+k] = active


@wp.kernel(enable_backward=False)
def _outlets(m: Material, s: Storage, dt: F, normal: V,
             origin: V, rotation: wp.mat33d, linear: V, angular: V,
             first: int, active: int, q: wp.array(dtype=wp.vec3),
             v: wp.array(dtype=wp.vec3), flags: wp.array(dtype=int)):
    j, i = wp.tid()
    _outlets_at(j, i, m, s, dt, normal, origin, rotation, linear, angular, first, active, q, v, flags)


class StripExchange:
    """Wet material remains resident between couplings, including rounding remainders."""

    def __init__(self, film, solver):
        self.solver = solver
        self.n = film.n
        self.device = solver.device
        self.s = s = Storage()
        s.volume, s.flux, s.split = solver.volume, solver.flux, solver.split
        s.capacity, s.dv = film.edge_capacity, film.spacing**3
        with wp.ScopedDevice(self.device):
            s.edge = wp.zeros(solver.shape, dtype=wp.vec2d)
            s.pending = wp.zeros_like(s.edge)
            s.serial = wp.zeros(solver.shape, dtype=wp.vec2i)
            s.releases = wp.zeros_like(s.serial)
            s.offsets = wp.zeros(solver.shape, dtype=int)
            s.limits = wp.zeros((*solver.shape, 7), dtype=F)
            s.admissions = wp.zeros((*solver.shape, 3), dtype=int)
            s.amounts = wp.zeros(solver.worlds, dtype=wp.vec3d)
            s.change = wp.zeros(solver.worlds, dtype=wp.vec3i)
        self.wet = False

    def reset(self):
        self.solver.reset()
        for a in (self.s.edge, self.s.pending, self.s.serial, self.s.releases, self.s.offsets,
                  self.s.admissions, self.s.amounts, self.s.change):
            a.zero_()
        self.wet = False

    def transport(self):
        wp.launch(_exchange, self.solver.shape, device=self.device, inputs=[self.solver.material, self.s])
        wp.launch(_prefix, self.solver.worlds, device=self.device, inputs=[self.s])

    def update(self, film, g, p, r, dt, motion, capture):
        if self.solver.worlds != 1 or g.model.device != self.device:
            raise ValueError("expected one reservoir on the wet board device")
        mat = r.as_matrix()
        if mat[2, 2] < .98:
            raise ValueError("Reynolds film requires an upright, nearly parallel board")
        s = self.s
        wp.launch(_limits, self.n, device=self.device, inputs=[
            self.solver.material, s, V(*p), wp.mat33d(*mat.ravel())])
        s.admissions.zero_()
        if capture:
            frame = None if motion is None else motion[:2]
            g.reservoir.capture(g, film, p, r, frame, s.limits[0], s.admissions[0])
        self.transport()
        # Newton's reservoir allocator and change notification need only
        # the slot totals. Keep the per-strip ledger on the device.
        removed, added, wet = map(int, s.change.numpy()[0])
        if removed > g.active or added < 0 or g.allocated+added > g.spec.capacity:
            raise RuntimeError("invalid liquid ledger or glue outlet capacity exhausted")
        self.wet = bool(wet)
        if added:
            if motion is None:
                origin, rotation, v, w = film.c, np.eye(3), np.zeros(3), np.zeros(3)
            else:
                origin, a, v, w = motion
                rotation = a.as_matrix()
            wp.launch(_outlets, (self.n, 2), device=self.device, inputs=[
                self.solver.material, s, dt, V(*mat[:, 2]), V(*origin), wp.mat33d(*rotation.ravel()), V(*v), V(*w),
                g.allocated, g._active_flag, g.state_0.particle_q, g.state_0.particle_qd, g.model.particle_flags])
        if removed or added:
            g.active += added-removed
            g.allocated += added
            g._notify()

    def observe(self, film):
        s = self.s
        film.volume[:] = s.volume.numpy()[0]
        film.edge[:] = s.edge.numpy()[0]
        film.pending[:] = s.pending.numpy()[0]
        film.out_count[:] = s.serial.numpy()[0]
        film.captured, film.released, film.max_balance_error = map(float, s.amounts.numpy()[0])
