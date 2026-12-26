"""Device-side quadrature transfers between the orifice, the liquid and the wood."""
import math

import numpy as np
import warp as wp


F = wp.float64



@wp.kernel(enable_backward=False)
def _program(pressure: wp.array2d(dtype=F), threshold: F, resistance: F,
             dt: F, slab: F, rates: wp.array2d(dtype=F),
             layers: wp.array2d(dtype=int), requested: wp.array(dtype=F)):
    e = wp.tid()
    pending = F(0.)
    volume = F(0.)
    for i in range(pressure.shape[1]):
        q = wp.max(F(0.), pressure[e, i] - threshold) / resistance
        volume += q * dt
        pending += q * dt
        n = int(pending / slab)
        pending -= F(n) * slab
        rates[e, i] = q
        layers[e, i] = n
    requested[e] = volume


class FlowProgram:
    """Integrate the prescribed overpressure in Pa for each independent nozzle.

    Retain the shot's threshold-linear law. The steady resistance is supplied
    by GlueSpec.resistance using the shared hydraulic tube model. Discrete
    layer release conserves the sub-slab remainder across pressure ramps.
    """

    def __init__(self, spec, slab, dt, pressures):
        self.device = pressures.device
        if (not self.device.is_cuda or pressures.ndim != 2 or pressures.dtype != F
                or not math.isfinite(slab) or slab <= 0. or not math.isfinite(dt) or dt <= 0.):
            raise ValueError("expected CUDA double pressure histories and positive dt and slab volume")
        self.layers = wp.empty(pressures.shape, dtype=int, device=self.device)
        self.rates = wp.empty_like(pressures)
        self.requested = wp.empty(pressures.shape[0], dtype=F, device=self.device)
        self.args = [pressures, 2. * spec.nozzle_length * spec.yield_stress / spec.orifice_radius,
                     spec.resistance(), dt, slab, self.rates, self.layers, self.requested]

    def integrate(self):
        wp.launch(_program, self.requested.size, inputs=self.args, device=self.device)


@wp.func
def _emit_at(i: int, samples: wp.array(dtype=wp.vec3d), first: int, offset: int, per_layer: int,
          tip: wp.vec3d, direction: wp.vec3d, tip_velocity: wp.vec3d, depth: F, speed: F,
          q: wp.array(dtype=wp.vec3), v: wp.array(dtype=wp.vec3), flags: wp.array(dtype=int), active: int):
    slot = first + i
    axis = wp.normalize(direction)
    ref = wp.vec3d(F(0.), F(0.), F(1.))
    if wp.abs(axis[2]) >= F(.9):
        ref = wp.vec3d(F(1.), F(0.), F(0.))
    a = wp.normalize(wp.cross(axis, ref))
    b = wp.cross(axis, a)
    u = samples[offset + i]
    p = u[0]*a + u[1]*b + u[2]*axis
    q[slot] = wp.vec3(p + tip + axis * (F(i // per_layer) + F(.5)) * depth)
    v[slot] = wp.vec3(axis * speed + tip_velocity)
    flags[slot] = active


@wp.kernel(enable_backward=False)
def _emit(samples: wp.array(dtype=wp.vec3d), first: int, offset: int, per_layer: int,
          tip: wp.vec3d, direction: wp.vec3d, tip_velocity: wp.vec3d, depth: F, speed: F,
          q: wp.array(dtype=wp.vec3), v: wp.array(dtype=wp.vec3), flags: wp.array(dtype=int), active: int):
    i = wp.tid()
    _emit_at(i, samples, first, offset, per_layer, tip, direction, tip_velocity, depth, speed, q, v, flags, active)


@wp.kernel(enable_backward=False)
def _outlet(first: int, src: wp.array(dtype=wp.spatial_vector),
            q: wp.array(dtype=wp.vec3), v: wp.array(dtype=wp.vec3), flags: wp.array(dtype=int), active: int):
    i = wp.tid()
    q[first + i] = wp.spatial_top(src[i])
    v[first + i] = wp.spatial_bottom(src[i])
    flags[first + i] = active


@wp.kernel(enable_backward=False)
def _pack(q: wp.array(dtype=wp.vec3), flags: wp.array(dtype=int),
          offsets: wp.array(dtype=int), active: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    if flags[i]:
        active[offsets[i]] = q[i]


@wp.struct
class Interface:
    c: wp.vec3d
    half_a: wp.vec3d
    half_b: wp.vec3d
    top: F
    dy: F
    dx: F
    voxel: F
    lower: wp.vec3d
    lower_r: wp.mat33d
    upper: wp.vec3d
    upper_r: wp.mat33d


@wp.func
def _classify_at(i: int, m: Interface, limits: wp.array2d(dtype=F),
              q: wp.array(dtype=wp.vec3), flags: wp.array(dtype=int),
              keys: wp.array(dtype=int), ids: wp.array(dtype=int), counts: wp.array2d(dtype=int)):
    ids[i] = i
    n = limits.shape[0]
    # [0,2n) holds wet-edge candidates, 2n occupied film, 2n+1 untouched.
    keys[i] = 2*n + 1
    if flags[i] == 0:
        return
    p = m.c + m.lower_r * (wp.vec3d(q[i]) - m.lower)
    j = int(wp.floor((p[1] - (m.c[1] - m.half_a[1])) / m.dy))
    if j < 0 or j >= n:
        return
    u = m.upper_r * (p - m.upper)
    if (limits[j, 1] > F(0.) and limits[j, 0] < F(.0035)
            and wp.abs(p[0] - m.c[0]) < m.half_a[0] and wp.abs(u[0]) < m.half_b[0]
            and wp.abs(u[1]) < m.half_b[1] and p[2] >= m.top - F(.00005)
            and u[2] < -m.half_b[2] + m.voxel):
        wp.atomic_add(counts, j, 0, 1)
        keys[i] = 2*n
        return
    side = int(p[0] > m.c[0])
    dx = wp.abs(p[0] - m.c[0]) - m.half_a[0]
    dz = m.top - p[2]
    if (dx >= -m.dx * F(.5) and dz >= -m.dx * F(.5)
            and wp.sqrt(dx*dx + dz*dz) <= limits[j, 2 + side] + m.dx):
        keys[i] = 2*j + side


@wp.kernel(enable_backward=False)
def _classify(m: Interface, limits: wp.array2d(dtype=F),
              q: wp.array(dtype=wp.vec3), flags: wp.array(dtype=int),
              keys: wp.array(dtype=int), ids: wp.array(dtype=int), counts: wp.array2d(dtype=int)):
    i = wp.tid()
    _classify_at(i, m, limits, q, flags, keys, ids, counts)


@wp.kernel(enable_backward=False)
def _retire(limits: wp.array2d(dtype=F), keys: wp.array(dtype=int), ids: wp.array(dtype=int),
            counts: wp.array2d(dtype=int), park: wp.vec3, flags: wp.array(dtype=int),
            q0: wp.array(dtype=wp.vec3), v0: wp.array(dtype=wp.vec3),
            q1: wp.array(dtype=wp.vec3), v1: wp.array(dtype=wp.vec3)):
    k = wp.tid()
    key = keys[k]
    if key > 2*limits.shape[0]:
        return
    if key < 2*limits.shape[0]:
        j = key // 2
        side = key % 2
        # Stable sorting preserves the native lowest-reservoir-ID priority.
        # A slot is outside its strip's allowance iff the element "allowance"
        # places earlier belongs to the same sorted group.
        allowance = int(limits[j, 4 + side])
        if k >= allowance and keys[k - allowance] == key:
            return
        wp.atomic_add(counts, j, 1 + side, 1)
    i = ids[k]
    flags[i] = 0
    q0[i] = park
    q1[i] = park
    v0[i] = wp.vec3()
    v1[i] = wp.vec3()


class Reservoir:
    """Mutable slots stay in Newton's particle states and flags."""

    def __init__(self, glue, disk):
        self.device = glue.model.device
        if not self.device.is_cuda:
            raise ValueError("the production glue reservoir requires CUDA")
        n = glue.spec.capacity
        # Precompute the stochastic inlet in generator order, consuming
        # exactly one disk sample per emitted particle, never per outlet.
        jitter = (np.random.default_rng(3).random((n, 3)) - .5) * .2 * glue.spec.spacing
        jitter += disk[np.arange(n) % len(disk)]
        self.samples = wp.array(jitter, dtype=wp.vec3d, device=self.device)
        self.keys = wp.empty(2*n, dtype=int, device=self.device)
        self.indices = wp.empty_like(self.keys)
        self.points = wp.empty(n, dtype=wp.vec3, device=self.device)
        self.outlet = None

    def emit(self, g, tip, direction, velocity, amount, speed):
        wp.launch(_emit, amount, device=self.device,
                  inputs=[self.samples, g.allocated, g.emitted, len(g._disk),
                          wp.vec3d(*tip), wp.vec3d(*direction), wp.vec3d(*velocity),
                          g._slab_depth, speed, g.state_0.particle_q, g.state_0.particle_qd,
                          g.model.particle_flags, g._active_flag])

    def inject(self, g, points, velocities):
        n = len(points)
        if self.outlet is None or self.outlet.size < n:
            self.outlet = wp.empty(max(128, 2*n), dtype=wp.spatial_vector, device=self.device)
        self.outlet[:n].assign(np.asarray(np.c_[points, velocities], dtype=np.float32))
        wp.launch(_outlet, n, inputs=[g.allocated, self.outlet, g.state_0.particle_q, g.state_0.particle_qd,
                                     g.model.particle_flags, g._active_flag], device=self.device)

    def capture(self, g, film, p, r, board_frame, limits, counts):
        m = Interface()
        m.c = wp.vec3d(*film.c)
        m.half_a = wp.vec3d(*film.ha)
        m.half_b = wp.vec3d(*film.hb)
        m.top, m.dy, m.dx, m.voxel = film.top, film.dy, film.spacing, g.spec.voxel
        if board_frame is None:
            m.lower, m.lower_r = m.c, wp.mat33d(*np.eye(3).ravel())
        else:
            pa, ra = board_frame
            m.lower = wp.vec3d(*pa)
            m.lower_r = wp.mat33d(*ra.inv().as_matrix().ravel())
        m.upper = wp.vec3d(*p)
        m.upper_r = wp.mat33d(*r.inv().as_matrix().ravel())
        flags = g.model.particle_flags
        wp.launch(_classify, g.allocated, device=self.device,
                  inputs=[m, limits, g.state_0.particle_q, flags, self.keys, self.indices, counts])
        wp.utils.radix_sort_pairs(self.keys, self.indices, g.allocated)
        wp.launch(_retire, g.allocated, device=self.device,
                  inputs=[limits, self.keys, self.indices, counts, wp.vec3(*g.park), flags,
                          g.state_0.particle_q, g.state_0.particle_qd, g.state_1.particle_q, g.state_1.particle_qd])

    def positions(self, g):
        if not g.active:
            return np.empty((0, 3), np.float32)
        wp.utils.array_scan(g.model.particle_flags, self.indices[:g.spec.capacity], inclusive=False)
        wp.launch(_pack, g.allocated, device=self.device,
                  inputs=[g.state_0.particle_q, g.model.particle_flags, self.indices, self.points])
        return self.points[:g.active].numpy()
