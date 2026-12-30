"""Staggered cutting response for the dynamic knife and unsevered fruit."""

import math

import warp as wp


@wp.struct
class CutState:
    removal: wp.array2d(dtype=int)
    energy: wp.array(dtype=float)
    point: wp.array(dtype=wp.vec3)
    advance: wp.array(dtype=wp.vec3)
    power: wp.array(dtype=float)
    work: wp.array(dtype=float)
    wrench: wp.array2d(dtype=wp.spatial_vector)
    peak: wp.array(dtype=float)


@wp.kernel(enable_backward=False)
def _reset(ids: wp.array(dtype=wp.int64), c: CutState):
    e = int(ids[wp.tid()])
    for j in range(4):
        c.removal[e, j] = 0
    c.point[e] = wp.vec3()
    c.advance[e] = wp.vec3()
    c.power[e] = 0.
    c.work[e] = 0.
    c.peak[e] = 0.
    c.wrench[e, 0] = wp.spatial_vector()
    c.wrench[e, 1] = wp.spatial_vector()


@wp.kernel(enable_backward=False)
def _prepare(c: CutState, edges: wp.array3d(dtype=wp.vec3), grid: wp.vec3,
             local: wp.vec3, spacing: float, area_rate: float):
    e = wp.tid()
    count = c.removal[e, 0]
    c.power[e] = 0.
    if count == 0:
        return
    ijk = wp.vec3(float(c.removal[e, 1]), float(c.removal[e, 2]), float(c.removal[e, 3]))
    delta = ijk * (spacing / float(count))
    c.point[e] = local + delta
    # Measured advance of the nearest blade segment, in material coordinates.
    # The preceding sweep may have included translation and rotation.
    p = grid + delta
    best = float(1.e30)
    drift = wp.vec3()
    for j in range(1, edges.shape[2]):
        a, b = edges[e, 1, j - 1], edges[e, 1, j]
        v = b - a
        t = wp.clamp(wp.dot(p - a, v) / wp.max(wp.dot(v, v), 1.e-18), 0., 1.)
        contact = a + t*v
        d2 = wp.length_sq(contact - p)
        if d2 < best:
            best = d2
            drift = contact - wp.lerp(edges[e, 0, j - 1], edges[e, 0, j], t)
    c.advance[e] = drift
    # G [J/m²] * newly cut volume / full kerf width / tick length [s].
    c.power[e] = c.energy[e] * float(count) * area_rate


@wp.func
def _velocity(v: wp.spatial_vector, arm: wp.vec3):
    return wp.spatial_top(v) + wp.cross(wp.spatial_bottom(v), arm)


@wp.func
def _angular(q: wp.quat, arm: wp.vec3, direction: wp.vec3, inv_inertia: wp.mat33):
    a = wp.quat_rotate_inv(q, wp.cross(arm, direction))
    return wp.dot(a, inv_inertia * a)


@wp.kernel(enable_backward=False)
def _resist(c: CutState, terminal: wp.array(dtype=int), stride: int, fruit: int, knife: int,
            q: wp.array(dtype=wp.transform), v: wp.array(dtype=wp.spatial_vector),
            centroid: wp.array(dtype=wp.vec3), inv_mass: wp.array(dtype=float),
            inv_inertia: wp.array(dtype=wp.mat33), h: float, regularization: float,
            forces: wp.array(dtype=wp.spatial_vector)):
    e = wp.tid()
    c.wrench[e, 0] = wp.spatial_vector()
    c.wrench[e, 1] = wp.spatial_vector()
    if terminal[e] != 0 or c.power[e] <= 0.:
        return
    a, b = e*stride + fruit, e*stride + knife
    qa, qb = wp.transform_get_rotation(q[a]), wp.transform_get_rotation(q[b])
    x = wp.transform_point(q[a], c.point[e])
    ra = x - wp.transform_point(q[a], centroid[a])
    rb = x - wp.transform_point(q[b], centroid[b])
    speed = _velocity(v[b], rb) - _velocity(v[a], ra)
    # The cutting plane is YZ in the knife frame. Exclude lateral motion
    # and suppress a stale resistance when the edge stops or reverses.
    normal = wp.quat_rotate(qb, wp.vec3(1., 0., 0.))
    tangent = speed - normal * wp.dot(normal, speed)
    u = wp.length(tangent)
    if u < 1.e-8 or wp.dot(tangent, wp.quat_rotate(qa, c.advance[e])) <= 0.:
        return
    direction = tangent / u
    k = (inv_mass[a] + inv_mass[b] + _angular(qa, ra, direction, inv_inertia[a])
         + _angular(qb, rb, direction, inv_inertia[b]))
    # Bound power by the measured cut and impulse by the free pair's
    # effective mass. This impulse alone cannot reverse projected slip.
    force = wp.min(c.power[e] / wp.sqrt(u*u + regularization*regularization), u / (k*h))
    f = direction * force
    af = wp.spatial_vector(f, wp.cross(ra, f))
    bf = wp.spatial_vector(-f, wp.cross(rb, -f))
    forces[a] += af
    forces[b] += bf
    c.wrench[e, 0] = af
    c.wrench[e, 1] = bf
    c.work[e] += h * wp.dot(f, speed)
    c.peak[e] = wp.max(c.peak[e], force)


class CuttingLoad:
    """One pending measured cut per world. No voxel-sized history buffer."""

    def __init__(self, rigid, sweeps, origin, radius, config):
        n, d = rigid.n, rigid.device
        self.rigid = rigid
        self.step_dt = rigid.dt / rigid.steps
        self.spacing = sweeps.spacing
        self.grid = sweeps.origin
        self.local = self.grid - wp.vec3(origin)
        self.area_rate = self.spacing**3 / (2. * radius * rigid.dt)
        energy = float(config.get("cutting_energy_j_m2", 8.))
        self.regularization = float(config.get("cutting_speed_scale_m_s", 0.002))
        if (not math.isfinite(energy) or energy < 0. or not math.isfinite(self.regularization)
                or self.regularization <= 0.):
            raise ValueError("cutting energy must be nonnegative and regularization speed positive")
        self.state = c = CutState()
        c.removal = wp.empty((n, 4), dtype=int, device=d)
        c.energy = wp.full(n, energy, dtype=float, device=d)
        c.point = wp.empty(n, dtype=wp.vec3, device=d)
        c.advance = wp.empty_like(c.point)
        c.power = wp.empty(n, dtype=float, device=d)
        c.work = wp.empty_like(c.power)
        c.peak = wp.empty_like(c.power)
        c.wrench = wp.empty((n, 2), dtype=wp.spatial_vector, device=d)

    def reset(self, ids):
        wp.launch(_reset, len(ids), inputs=[ids, self.state], device=self.rigid.device)

    def prepare(self, edges):
        wp.launch(_prepare, self.rigid.n, device=self.rigid.device, inputs=[
            self.state, edges, self.grid, self.local, self.spacing, self.area_rate])

    def apply(self, state, terminal):
        r = self.rigid
        m = r.model
        wp.launch(_resist, r.n, device=r.device, inputs=[
            self.state, terminal, r.stride, r.fruit, r.tool, state.body_q, state.body_qd,
            m.body_com, m.body_inv_mass, m.body_inv_inertia,
            self.step_dt, self.regularization, state.body_f])
