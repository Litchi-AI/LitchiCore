"""Causal partitioned coupling of the actual two-arm drive and native implicit MPM."""

import math

import numpy as np
import warp as wp
from scipy.spatial.transform import Rotation

from .material import build_plug, trajectories
from .online import Tube, Trace, TubeBatch, location, orientation
from .paste import AREA, EXIT, OFFSET
from .scene import HOLE, M, TIP, TRAVEL
from .tufts import YOUNG

F = wp.float64


@wp.func
def _interpolate(history: wp.array2d(dtype=float), end: wp.array2d(dtype=float),
                 j: int, u: F, offset: wp.vec3):
    # Keep every rigid tick within this exchange interval. The endpoint
    # is still resident in the two-arm solver's generalized coordinates.
    x = u * F(history.shape[0])
    k = wp.min(int(x), history.shape[0] - 1)
    t = float(x - F(k))
    dest = location(end, 0, j)
    target = orientation(end, 0, j+3)
    if k+1 < history.shape[0]:
        dest = location(history, k+1, j)
        target = orientation(history, k+1, j+3)
    center = wp.lerp(location(history, k, j), dest, t)
    rot = wp.quat_slerp(orientation(history, k, j+3), target, t)
    return wp.transform(center + wp.quat_rotate(rot, offset), rot)


@wp.func
def _dose(dose: wp.array(dtype=F), final: F, u: F):
    x = u * F(dose.shape[0])
    k = wp.min(int(x), dose.shape[0]-1)
    dest = final
    if k+1 < dose.shape[0]:
        dest = dose[k+1]
    return dose[k] + (dest - dose[k]) * (x - F(k))


@wp.kernel
def _transfer(record: Trace, state: wp.array(dtype=Tube), q: wp.array2d(dtype=float),
              tick: wp.array(dtype=int), stride: int, rate: int, depth: float, offset: wp.vec3,
              com: wp.array(dtype=wp.vec3), poses: wp.array2d(dtype=wp.transform),
              speed: wp.array2d(dtype=wp.spatial_vector), count: wp.array(dtype=int),
              credit: wp.array(dtype=F), layer: F, per: int):
    # Match material flux to the integral of the rigid-rate Bingham solve.
    j = tick[0]
    u, v = F(j % stride) / F(stride), F(j % stride + 1) / F(stride)
    volume = _dose(record.dose, state[0].emitted, v) - _dose(record.dose, state[0].emitted, u)
    remaining = credit[j] + volume
    count[j+1] = count[j]
    if remaining >= layer:
        count[j+1] += per
        remaining -= layer
    credit[j+1] = remaining
    for b in range(3):
        idx = int(58)
        off = wp.vec3(float(TIP*M), 0., 0.)
        if b == 1:
            off[0] -= depth
        if b == 2:
            idx = 66
            off = offset
        a = _interpolate(record.window, q, idx, u, off)
        z = _interpolate(record.window, q, idx, v, off)
        shift = wp.transform_point(z, com[b]) - wp.transform_point(a, com[b])
        r = wp.transform_get_rotation(a)
        delta = wp.transform_get_rotation(z) * wp.quat_inverse(r)
        axis, angle = wp.quat_to_axis_angle(delta)
        if b == 1:
            shift += wp.quat_rotate(r, wp.vec3(float(volume / F(EXIT)), 0., 0.))
        poses[j, b] = a
        speed[j, b] = wp.spatial_vector(shift * float(rate), axis * (angle * float(rate)))


@wp.kernel
def _resolve(state: wp.array(dtype=Tube), history: wp.array2d(dtype=float), offset: wp.vec3,
             active: wp.array(dtype=int)):
    # Before first yield the filled bore belongs to the Bingham reservoir.
    # Resolve it earlier if the exposed circular face touches the brush
    # envelope or the counter. Once released, particles stay in MPM.
    if active[0] != 0:
        return
    if state[0].emitted > F(0.):
        active[0] = 1
        return
    for j in range(history.shape[0]):
        axis = wp.quat_rotate(orientation(history, j, 61), wp.vec3(1., 0., 0.))
        tip = location(history, j, 58) + float(TIP*M) * axis
        brush = orientation(history, j, 69)
        local = wp.quat_rotate_inv(brush, tip-location(history, j, 66)) - offset
        n = wp.quat_rotate_inv(brush, axis)
        reach = float(HOLE) * wp.sqrt(wp.max(0., 1. - n[2]*n[2]))
        if (wp.abs(local[0]) <= .0155 + float(HOLE) and wp.abs(local[1]) <= .0065 + float(HOLE)
                and local[2] <= reach and local[2] >= -.0165):
            active[0] = 1
        if tip[2] <= float(HOLE) * wp.sqrt(wp.max(0., 1. - axis[2]*axis[2])):
            active[0] = 1


@wp.func
def _inside(q: wp.array2d(dtype=float), k: int, x: wp.vec3, depth: float):
    local = x + wp.vec3(float(TIP*M) - depth, 0., 0.)
    return location(q, k, 58) + wp.quat_rotate(orientation(q, k, 61), local)


@wp.kernel
def _admit(active: wp.array(dtype=int), history: wp.array2d(dtype=float), hz: float,
           samples: wp.array(dtype=wp.vec3), depth: float, x: wp.array(dtype=wp.vec3),
           v: wp.array(dtype=wp.vec3), flags: wp.array(dtype=int), transfer: wp.array(dtype=int),
           material: wp.array(dtype=int), volume: wp.array(dtype=float), mvol: wp.array(dtype=float)):
    if active[0] != 1:
        return
    i = wp.tid()
    start = _inside(history, 0, samples[i], depth)
    x[i] = start
    v[i] = (_inside(history, 1, samples[i], depth) - start) * hz
    flags[i] = 1
    transfer[i] = 1
    material[i] = 1
    mvol[i] = volume[i]


@wp.kernel
def _latch(active: wp.array(dtype=int)):
    if active[0] == 1:
        active[0] = 2


@wp.kernel
def _feedback(tick: wp.array(dtype=int), stride: int, wrench: wp.array2d(dtype=float),
              reaction: wp.array2d(dtype=float), xyz: wp.array(dtype=wp.vec3),
              positions: wp.array2d(dtype=wp.vec3), active: wp.array(dtype=int),
              q: wp.array2d(dtype=float), samples: wp.array(dtype=wp.vec3), depth: float,
              initial: int, upstream: wp.array(dtype=int)):
    i = wp.tid()
    k = tick[0] // stride
    if i < 6:
        reaction[0, i] = wrench[k-1, i]
    if active[0] == 0 and i < initial:
        # Display samples of the unresolved bore fill are absent from
        # the active particle set and cannot apply a contact force.
        positions[k, i] = _inside(q, 0, samples[i], depth)
        if i == 0:
            upstream[k] = initial
    else:
        positions[k, i] = xyz[i]


class OnlinePaste:
    """Advance both arms and the material in 10 ms causal intervals."""

    def __init__(self, hz, viscosity, shift_m, control, material_hz=800, cell_m=.0009,
                 young_pa=YOUNG, cohesion_n_m=.055, *, device="cuda:0"):
        if material_hz < 400 or material_hz % 200:
            raise ValueError("material_hz must be a multiple of 200 at or above 400")
        wp.set_device(device)
        wp.config.use_precompiled_headers = False
        # A second simultaneous rigid world measures the uncoupled head motion.
        # Only world zero consumes the computed material wrench.
        self.rig = b = TubeBatch(hz, viscosity, shift_m, control, num_envs=2, device=device)
        self.rate = material_hz
        self.stride = material_hz // 100
        self.cell_m, self.gamma = cell_m, cohesion_n_m
        h = cell_m / 2
        self.per = round(EXIT / h**2)
        layers = max(4, round(.003 / h))
        depth = h * layers
        strokes = math.ceil(TRAVEL * AREA / (h * EXIT))
        # Only the initial pose is known. Later rows are written by _transfer.
        poses, distance = trajectories(np.tile(b.initial, (b.bins, 1)), np.zeros(b.bins), depth, self.rate)
        self.solver, self.tools, _, self.dvol = build_plug(
            poses, distance, depth=depth, h=h, per=self.per, layers=layers, strokes=strokes,
            rate=self.rate, dx=cell_m, its=56, strength=60., elastic=15000., viscosity=viscosity,
            friction=.6, mu=.15, gamma=cohesion_n_m, young=young_pa)
        self.credit = wp.zeros(len(poses), dtype=F)
        p = self.solver.state_0.particle_q
        self.particles = wp.empty((b.bins, p.shape[0] - self.per), dtype=wp.vec3)
        wp.copy(self.particles[0], p, count=self.particles.shape[1])
        self.active = wp.zeros(1, dtype=int)
        self.upstream = wp.zeros(b.bins, dtype=int)
        self.upstream[:1].fill_(self.tools.initial)
        m = self.solver.solver._mpm_model
        for buf in (self.solver.model.particle_flags, m.particle_flags, m.material_particle_flags,
                    m.material_particle_volume):
            buf[:self.tools.initial].zero_()
        if self.tools.cohesion is not None:
            self.tools.cohesion.grid.reserve(p.shape[0], with_groups=True)
            self.tools.cohesion.free = wp.zeros(p.shape[0], dtype=float)
        self.steps = 0
        self.graph = None

    def _material(self):
        t, s, r = self.tools, self.solver, self.rig
        m = s.solver._mpm_model
        wp.launch(_admit, t.initial, inputs=[self.active, r.record.window, float(r.hz), t.samples,
                  t.depth, s.state_0.particle_q, s.state_0.particle_qd, s.model.particle_flags,
                  m.particle_flags, m.material_particle_flags, m.particle_volume, m.material_particle_volume])
        wp.launch(_latch, 1, inputs=[self.active])
        for _ in range(self.stride):
            wp.launch(_transfer, 1, inputs=[r.record, r.state, r.rigid.data.qpos, t.tick, self.stride, self.rate,
                      t.depth, wp.vec3(*OFFSET), t.model.body_com, t.p, t.v, t.count, self.credit,
                      self.dvol * self.per, self.per])
            s.step()
        wp.launch(_feedback, self.particles.shape[1], inputs=[t.tick, self.stride, t.reaction,
                  r.reaction, s.state_0.particle_q, self.particles, self.active, r.rigid.data.qpos,
                  t.samples, t.depth, t.initial, self.upstream])

    def step(self):
        b = self.rig
        if self.steps >= b.bins:
            raise RuntimeError("finished the configured toothpaste episode")
        with wp.ScopedDevice(b.device):
            for _ in range(b.stride):
                b.step()
            # The trace contains the state at the beginning of each window.
            if self.steps < b.bins - 1:
                if self.graph is None:
                    with wp.ScopedCapture(device=b.device) as cap:
                        wp.launch(_resolve, 1, inputs=[b.state, b.record.window, wp.vec3(*OFFSET), self.active])
                        self._material()
                    self.graph = cap.graph
                wp.capture_launch(self.graph)
        self.steps += 1

    def record(self):
        b, s, t = self.rig, self.solver, self.tools
        if self.steps != b.bins:
            raise RuntimeError("complete the episode before final verification")
        d = b.validate()[0]
        s.solver.check_sparse_grid_rebuild_status()
        counts = t.count.numpy()[::self.stride]
        upstream = self.upstream.numpy()
        if (int(t.tick.numpy()[0]) != (b.bins - 1) * self.stride
                or np.count_nonzero(s.model.particle_flags.numpy()[:-self.per]) != counts[-1] - upstream[-1]
                or not np.all(s.model.particle_mass.numpy()[:-self.per] > 0)):
            raise RuntimeError("invalid particle count, mass or time")
        q = b.record.poses.numpy().astype(float)
        ref = b.record.reference.numpy().astype(float)

        def head(x):
            return x[:, 66:69] + Rotation.from_quat(x[:, 69:73], scalar_first=True).apply(OFFSET)

        return dict(qpos=q, flow=b.record.flow.numpy(), loads=b.record.loads.numpy(),
                    applied=b.record.applied.numpy(), max_correction=np.linalg.norm(head(q)-head(ref), axis=1).max(),
                    peak=float(b.deepest.numpy()[0]), peak_pair=b.peak_pair(),
                    arm_speed=float(d["speed"]), clearance=float(d["gap"]), hz=b.hz,
                    control=b.control, shift_m=b.shift_m, viscosity=float(b.viscosity.numpy()[0]),
                    material_start=0, particles=self.particles.numpy()[:, :counts[-1]].copy(),
                    particle_volume=self.dvol, count=counts, wrench=t.reaction.numpy(),
                    upstream_priming=upstream * self.dvol, resolved_count=counts-upstream,
                    inlet_storage=self.credit.numpy()[::self.stride], gamma=self.gamma,
                    rate=self.rate, dx=self.cell_m, **s.flex.record())
