"""CUDA flow, friction, particle admission and moving colliders for the soft-serve demo."""
import newton
import numpy as np
from scipy.spatial.transform import Rotation
import warp as wp

from .lever import rack_radius
from .online import Gate, LeverBatch

_ACTIVE = wp.constant(int(newton.ParticleFlags.ACTIVE))


@wp.struct
class Draw:
    emitted: int
    spawn: int
    volume: wp.float64
    rate: wp.float64
    speed: wp.float64
    z: wp.float64
    slip: wp.float64
    slip_v: wp.float64
    peak: wp.float64
    error: int


@wp.struct
class Parameters:
    dt: wp.float64
    lever_dt: wp.float64
    rack: wp.float64
    travel: wp.float64
    area: wp.float64
    h: wp.float64
    inlet: wp.float64
    mass: wp.float64
    grip: wp.float64
    layer: int
    initial: int
    capacity: int


@wp.kernel(enable_backward=False)
def _reaction(impulses: wp.array(dtype=wp.vec3), ids: wp.array(dtype=int),
              bodies: wp.array(dtype=int), cup: int, dt: wp.float64, force: wp.array(dtype=wp.vec3d)):
    i = wp.tid()
    j = ids[i]
    if j >= 0 and j < bodies.shape[0] and bodies[j] == cup:
        wp.atomic_add(force, 0, wp.vec3d(impulses[i]) / dt)


@wp.func
def _flow(time: wp.float64, p: Parameters, lever: wp.array2d(dtype=wp.float64), law: wp.array(dtype=wp.float64)):
    # Linearly interpolate the two nonnegative rack travels, then the original hydraulic Q(s).
    zero = wp.float64(0.)
    end = lever.shape[0] - 1
    x = wp.clamp((time - lever[0, 0]) / p.lever_dt, zero, wp.float64(end))
    i = int(x)
    a = wp.max(zero, lever[i, 1])
    b = wp.max(zero, lever[wp.min(i + 1, end), 1])
    opening = p.rack * (a + (x - wp.float64(i)) * (b - a))
    last = law.shape[0] - 1
    u = wp.min(opening * wp.float64(last) / p.travel, wp.float64(last))
    j = int(u)
    return law[j] + (u - wp.float64(j)) * (law[wp.min(j + 1, last)] - law[j])


@wp.func
def _grip(d: Draw, required: wp.float64, p: Parameters):
    zero = wp.float64(0.)
    d.peak = wp.max(d.peak, wp.abs(required) / p.grip)
    if d.slip_v != zero or wp.abs(required) > p.grip:
        friction = p.grip * wp.sign(d.slip_v if d.slip_v != zero else required)
        v = d.slip_v + p.dt * (required - friction) / p.mass
        d.slip_v = zero if d.slip_v * v < zero else v
        d.slip += p.dt * d.slip_v
    return d


@wp.kernel(enable_backward=False)
def _advance(draw: wp.array(dtype=Draw), p: Parameters, time: wp.float64, step: int,
             lever: wp.array2d(dtype=wp.float64), law: wp.array(dtype=wp.float64),
             axis: wp.array(dtype=wp.vec3d), load: wp.array(dtype=wp.float64),
             force: wp.array(dtype=wp.vec3d), points: wp.array(dtype=wp.vec3),
             gate: wp.array(dtype=Gate), overshoot: wp.float64):
    d = draw[0]
    if gate.shape[0] > 0:
        # Intersect the last valve interval with the material step. The
        # integral preserves a finite dose even if the supply runs out
        # between MPM updates or the command changes during an interval.
        target = gate[0].volume - gate[0].rate * overshoot
        d.rate = wp.max(wp.float64(0.), target - d.volume) / p.dt
        d.volume = wp.max(d.volume, target)
    else:
        d.rate = _flow(time, p, lever, law)
        d.volume += d.rate * p.dt
    n = wp.float64(p.layer)
    owed = d.volume / (p.h * p.h * p.h) - wp.float64(d.emitted - p.initial)
    d.spawn = 0
    # The newest layer is measured in the current MPM state only when the
    # accumulated dose is sufficient. At most one new layer can enter a step.
    if owed >= n:
        z = wp.float64(0.)
        for j in range(p.layer):
            z += wp.float64(points[d.emitted - p.layer + j][2])
        z /= n
        if z <= p.inlet - wp.float64(1.5) * p.h:
            if d.emitted + p.layer > p.capacity:
                d.error = 1
            else:
                d.z = wp.min(p.inlet - wp.float64(0.5) * p.h, z + p.h)
                d.spawn = 1
                d.emitted += p.layer
                owed -= n
    one = wp.float64(1.)
    d.speed = d.rate / p.area * wp.clamp(one + wp.float64(2.) * (owed / n - one), one, wp.float64(3.))
    required = load[step] - wp.dot(axis[step + 1], force[0])
    draw[0] = _grip(d, required, p)


@wp.kernel(enable_backward=False)
def _activate(draw: wp.array(dtype=Draw), p: Parameters, samples: wp.array(dtype=wp.vec3d),
              pos: wp.array(dtype=wp.vec3), vel: wp.array(dtype=wp.vec3),
              strain: wp.array(dtype=wp.mat33), jp: wp.array(dtype=float), stress: wp.array(dtype=wp.mat33),
              grad: wp.array(dtype=wp.mat33), transform: wp.array(dtype=wp.mat33),
              flags: wp.array(dtype=int), transfer: wp.array(dtype=int), material: wp.array(dtype=int),
              volume: wp.array(dtype=float), material_volume: wp.array(dtype=float)):
    d = draw[0]
    if d.spawn == 0:
        return
    i = d.emitted - p.layer + wp.tid()
    v = samples[i - p.initial]
    pos[i] = wp.vec3(float(v[0]), float(v[1]), float(v[2] + d.z))
    vel[i] = wp.vec3(0., 0., -float(d.rate / p.area))
    strain[i] = wp.identity(n=3, dtype=float)
    jp[i] = 1.
    stress[i] = wp.mat33(0.)
    grad[i] = wp.mat33(0.)
    transform[i] = wp.identity(n=3, dtype=float)
    # Uniform material, no proxy/deformable particles. Material extrema and
    # density are unchanged. Refresh the same derived masks as Newton.
    flags[i] = _ACTIVE
    transfer[i] = _ACTIVE
    material[i] = _ACTIVE
    material_volume[i] = volume[i]


@wp.kernel(enable_backward=False)
def _pose(draw: wp.array(dtype=Draw), step: int, dt: wp.float64, cup: int, valve: int,
          pose: wp.array2d(dtype=wp.transform), velocity: wp.array2d(dtype=wp.spatial_vector),
          axis: wp.array(dtype=wp.vec3d), q: wp.array(dtype=wp.transform), qd: wp.array(dtype=wp.spatial_vector)):
    b = wp.tid()
    x = pose[step, b]
    v = velocity[step, b]
    d = draw[0]
    if b == valve:
        v = wp.spatial_vector(0., 0., -float(d.speed), 0., 0., 0.)
    if b == cup:
        slip = axis[step + 1] * d.slip
        old = axis[step] * (d.slip - d.slip_v * dt)
        x = wp.transform(wp.transform_get_translation(x) - wp.vec3(slip), wp.transform_get_rotation(x))
        v -= wp.spatial_vector(wp.vec3((slip - old) / dt), wp.vec3(0.))
    q[b] = x
    qd[b] = v


@wp.kernel(enable_backward=False)
def _audit(draw: wp.array(dtype=Draw), points: wp.array(dtype=wp.vec3), failures: wp.array(dtype=int),
           check_wall: int, pose: wp.array2d(dtype=wp.transform), step: int, cup: int,
           bottom: float, slope: float, height: float, wall: float, tol: float):
    i = wp.tid()
    d = draw[0]
    if i >= d.emitted:
        return
    if not wp.isfinite(points[i]):
        wp.atomic_max(failures, 0, 1)
    if check_wall != 0:
        x = wp.transform_point(wp.transform_inverse(pose[step, cup]), points[i])
        z = x[2] + float(d.slip)
        r = wp.sqrt(x[0] * x[0] + x[1] * x[1])
        outer = bottom + slope * wp.clamp(z, 0., height)
        if z > 0. and wp.min(r - outer + wall, wp.min(outer - r, height - z)) > tol:
            wp.atomic_max(failures, 1, 1)


def kinematics(m, count):
    """Sample the prescribed part of the motion only. Cup slip is solved at run time."""
    dt = m.dt
    times = np.r_[-dt, 0., np.cumsum(np.full(count, dt))]
    cup = np.stack([m.cup_pose(t) for t in times])
    axis = cup[:, :3, 2]
    accel = np.diff(cup[:, :3, 3], n=2, axis=0) / dt**2
    load = m.cfg['cup']['mass'] * np.sum(axis[1:-1] * (accel + [0., 0., 9.81]), axis=1)
    com = m.model.body_com.numpy().astype(float)
    pose = np.zeros((count + 1, len(com), 7), np.float32)
    velocity = np.zeros((count + 1, len(com), 6), np.float32)
    pose[:, :, :3] = m.origin
    pose[:, :, 6] = 1.

    def store(body, transforms):
        r = transforms[:, :3, :3]
        x = transforms[:, :3, 3]
        pose[:, body, :3] = x[1:]
        pose[:, body, 3:] = Rotation.from_matrix(r[1:]).as_quat()
        velocity[:, body, :3] = np.diff(x + r @ com[body], axis=0) / dt
        velocity[:, body, 3:] = Rotation.from_matrix(r[1:] @ r[:-1].transpose(0, 2, 1)).as_rotvec() / dt

    store(m.body_cup, cup)
    if m.body_hand:
        # Fixed finger posture. World-space colliders are rigid to the reference cup.
        local = np.linalg.inv(cup[1]) @ np.stack(m.hand[1](0.))
        for body, frame in zip(m.body_hand, local, strict=True):
            store(body, cup @ frame)
    return pose, velocity, axis, load


def layer_samples(m, capacity):
    """Offset draws in the original RNG order. Layer heights and admission depend on the native state."""
    n = len(m.layer)
    samples = np.empty((capacity - m.initial, 3))
    for j in range(0, len(samples) - n + 1, n):
        xy = m.layer + (m.rng.random(m.layer.shape) - .5) * .5 * m.spacing
        samples[j:j+n, :2] = xy + m.origin[:2]
        samples[j:j+n, 2] = (m.rng.random(n) - .5) * .5 * m.spacing
    return samples


class Inlet:
    def __init__(self, machine, trace):
        m = machine
        self.machine = m
        self.device = m.model.device
        self.lever = trace if isinstance(trace, LeverBatch) else None
        if self.lever is not None:
            trace = self.lever.trace
            self.gate = self.lever.state
        else:
            self.gate = wp.empty(0, dtype=Gate, device=self.device)
        if trace.device != self.device or trace.dtype != wp.float64 or trace.ndim != 2 or trace.shape[1] != 5:
            raise ValueError("expected a resident five-column CUDA hinge trace")
        self.trace = trace
        sim = m.cfg['sim']
        self.warm = sim['warmup_seconds']
        self.count = int(np.ceil((sim['duration'] + self.warm) / m.dt)) + 2 * sim['substeps']
        self.step = 0
        p = self.params = Parameters()
        p.dt, p.lever_dt = m.dt, m.cfg['lever']['timestep']
        p.rack, p.travel = rack_radius(m.cfg), m.law.full
        p.area, p.h, p.inlet = m.flow.die_area, m.spacing, m.origin[2] + m.flow.z_inlet
        p.mass, p.grip = m.cfg['cup']['mass'], m.grip_capacity
        p.layer, p.initial, p.capacity = len(m.layer), m.initial, m.model.particle_count
        if m.initial < len(m.layer) or m.grip_capacity <= 0. or p.capacity < m.initial:
            raise ValueError("expected a primed cap and a positive grip capacity")
        d = Draw()
        d.emitted = m.initial
        self.draw = wp.array([d], dtype=Draw, device=self.device)
        self.force = wp.zeros(1, dtype=wp.vec3d, device=self.device)
        self.failures = wp.zeros(2, dtype=int, device=self.device)
        self.samples = wp.array(layer_samples(m, m.model.particle_count), dtype=wp.vec3d, device=self.device)
        table = m.law.table_q if self.lever is None else np.empty(0)
        self.law = wp.array(table, dtype=wp.float64, device=self.device)
        pose, velocity, axis, load = kinematics(m, self.count)
        self.pose = wp.array(pose, dtype=wp.transform, device=self.device)
        self.velocity = wp.array(velocity, dtype=wp.spatial_vector, device=self.device)
        self.axis = wp.array(axis, dtype=wp.vec3d, device=self.device)
        self.load = wp.array(load, dtype=wp.float64, device=self.device)

    def check_material(self):
        m = self.machine
        data = m.mpm._mpm_model
        ids = getattr(data.collider, 'collider_particle_ids', None)
        flags = m.model.particle_flags.numpy()
        arrays = (m.model.particle_mass, m.model.particle_radius, m.model.mpm.young_modulus,
                  m.model.mpm.hardening, m.model.mpm.viscosity, m.model.mpm.dilatancy)
        if ((ids is not None and ids.size) or np.any(flags[:m.initial] != int(newton.ParticleFlags.ACTIVE))
                or np.any(flags[m.initial:]) or any(np.ptp(a.numpy()) != 0. for a in arrays)):
            raise ValueError("inlet requires one uniform material and no proxy or deformable collider particles")

    def write(self, state):
        m = self.machine
        wp.launch(_pose, len(state.body_q), inputs=[self.draw, self.step, m.dt, m.body_cup, m.body_valve,
                  self.pose, self.velocity, self.axis, state.body_q, state.body_qd], device=self.device)

    def audit(self, state, *, wall):
        m = self.machine
        c = m.cfg['cup']
        slope = (c['top_radius'] - c['bottom_radius']) / c['height']
        wp.launch(_audit, m.model.particle_count, inputs=[self.draw, state.particle_q, self.failures,
                  int(wall), self.pose, self.step, m.body_cup, c['bottom_radius'], slope, c['height'],
                  c['collider_wall'], m.cfg['audit']['penetration_m']], device=self.device)

    def advance(self, state):
        m = self.machine
        if self.step >= self.count:
            raise RuntimeError("soft-serve motion exceeded the configured duration")
        if (self.step + 1) % 24 == 0:
            self.audit(state, wall=False)
        if self.step:
            impulses, _, ids = m.mpm.collect_collider_impulses(state)
            self.force.zero_()
            wp.launch(_reaction, len(ids), inputs=[impulses, ids, m.mpm.collider_body_index, m.body_cup,
                      m.dt, self.force], device=self.device)
        overshoot = 0.
        if self.lever is not None:
            overshoot = self.lever.advance_to(m.time + m.dt - self.warm)
        wp.launch(_advance, 1, inputs=[self.draw, self.params, m.time - self.warm, self.step, self.trace,
                  self.law, self.axis, self.load, self.force, state.particle_q,
                  self.gate, overshoot], device=self.device)
        s = state.mpm
        data = m.mpm._mpm_model
        wp.launch(_activate, len(m.layer), inputs=[self.draw, self.params, self.samples, state.particle_q,
                  state.particle_qd, s.particle_elastic_strain, s.particle_Jp, s.particle_stress,
                  s.particle_qd_grad, s.particle_transform, m.model.particle_flags, data.particle_flags,
                  data.material_particle_flags, data.particle_volume, data.material_particle_volume], device=self.device)
        self.step += 1
        self.write(state)

    def observe(self):
        """Read diagnostics at observation/verification boundaries only."""
        m = self.machine
        m.mpm.check_sparse_grid_rebuild_status()
        d = self.draw.numpy()[0]
        if d['error']:
            raise RuntimeError("pre-allocated soft serve exhausted: raise soft_serve.capacity_ml")
        finite_failure, wall_failure = self.failures.numpy()
        if finite_failure:
            raise RuntimeError("nonfinite active soft-serve particles")
        m.emitted = int(d['emitted'])
        m.valve_volume, m.flow_rate, m.face_speed = map(float, (d['volume'], d['rate'], d['speed']))
        m.pending_volume = m.valve_volume - (m.emitted - m.initial) * m.spacing**3
        if not np.isfinite(m.pending_volume) or m.pending_volume < -1.e-12:
            raise RuntimeError("inlet admitted more material than the integrated dose")
        m.slip, m.slip_v, m.max_grip_ratio = map(float, (d['slip'], d['slip_v'], d['peak']))
        m.cup_force = self.force.numpy()[0].copy()
        return not wall_failure
