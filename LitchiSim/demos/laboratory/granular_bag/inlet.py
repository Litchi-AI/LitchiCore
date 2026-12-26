"""CUDA material admission for the fixed-capacity Newton MPM and cloth views."""

import newton
import numpy as np
import warp as wp

from .motion import emission_schedule, grip_offset


@wp.kernel
def _candidates(
    surface: wp.uint64, clearance: float, step: int, due: wp.array[int],
    ids: wp.array[int], source: wp.array[wp.vec3], active: wp.array[int],
    open_slot: wp.array[int], blocked: wp.array[int],
):
    i = wp.tid()
    blocked[i] = 0
    open_slot[i] = 0
    if due[i] > step or active[ids[i]]:
        return
    p = source[i]
    result = wp.mesh_query_point(surface, p, 10.0)
    if result.result:
        nearest = wp.mesh_eval_position(surface, result.face, result.u, result.v)
        open_slot[i] = int(wp.length(p - nearest) >= clearance)


_LANES = wp.constant(32)


@wp.kernel
def _occupied(
    source: wp.array[wp.vec3], open_slot: wp.array[int], active: wp.array[int],
    particles: wp.array[int], q: wp.array[wp.vec3], diameter: float, blocked: wp.array[int],
):
    # Only the few due outlets read the resident particle positions.
    i, lane = wp.tid()
    if not open_slot[i]:
        return
    j = lane
    while j < active.shape[0]:
        if active[j] and wp.length(q[particles[j]] - source[i]) < diameter:
            wp.atomic_max(blocked, i, 1)
            return
        j += _LANES


@wp.kernel
def _choose(
    source: wp.array[wp.vec3], open_slot: wp.array[int], blocked: wp.array[int],
    diameter: float, accepted: wp.array[int], count: wp.array[int],
):
    # Match the original increasing-ID arbitration for simultaneous arrivals.
    # Usually one or two slots are due. Retain blocked rows for the next tick.
    n = int(0)
    for i in range(source.shape[0]):
        if open_slot[i] and not blocked[i]:
            free = bool(True)
            for j in range(n):
                if wp.length(source[i] - source[accepted[j]]) < diameter:
                    free = False
                    break
            if free:
                accepted[n] = i
                n += 1
    count[0] = n


@wp.kernel
def _masks(
    count: wp.array[int], rows: wp.array[int], ids: wp.array[int],
    particles: wp.array[int], enabled: int, active_flag: int,
    active: wp.array[int], parent: wp.array[int], view: wp.array[int],
    transfer: wp.array[int], material: wp.array[int],
    volume: wp.array[float], material_volume: wp.array[float],
):
    k = wp.tid()
    if k >= count[0]:
        return
    g = ids[rows[k]]
    p = particles[g]
    flag = enabled * active_flag
    active[g] = enabled
    parent[p] = flag
    view[p] = flag
    transfer[p] = flag
    material[p] = flag
    material_volume[p] = float(enabled) * volume[p]


@wp.kernel
def _seed(
    count: wp.array[int], rows: wp.array[int], ids: wp.array[int],
    particles: wp.array[int], source: wp.array[wp.vec3], velocity: wp.array[wp.vec3],
    q: wp.array[wp.vec3], qd: wp.array[wp.vec3], initial: wp.array[float],
    strain: wp.array[wp.mat33], plastic: wp.array[float], gradient: wp.array[wp.mat33],
    stress: wp.array[wp.mat33], frame: wp.array[wp.mat33],
):
    k = wp.tid()
    if k >= count[0]:
        return
    row = rows[k]
    i = particles[ids[row]]
    q[i] = source[row]
    qd[i] = velocity[row]
    strain[i] = wp.identity(n=3, dtype=float)
    plastic[i] = initial[i]
    gradient[i] = wp.mat33(0.)
    stress[i] = wp.mat33(0.)
    frame[i] = wp.identity(n=3, dtype=float)


class Inlet:
    """Keep the activation of each uniform material point on the device."""

    def __init__(self, system):
        self.system = system
        self.device = dev = system.device
        self.n = n = system.spec.grain_count
        self.active = wp.zeros(n, dtype=int, device=dev)
        self.ids = wp.array(np.arange(n, dtype=np.int32), dtype=int, device=dev)
        self.open = wp.zeros_like(self.active)
        self.blocked = wp.zeros_like(self.active)
        self.rows = wp.clone(self.ids)
        self.count = wp.full(1, n, dtype=int, device=dev)
        self.particles = system._render_material_ids
        self.surface = system._birth_surface
        self.view = system.solver.view("mpm")
        # Newton 1.7's full material notification copies arrays back to Python.
        # Run it only during setup, on the uniform material with all rows
        # present. Only occupancy changes later. Cloth proxies retain the
        # collider exclusion masks computed here.
        system.mpm_solver.notify_model_changed(newton.ModelFlags.MODEL_PROPERTIES)
        self.native = native = system.mpm_solver._mpm_model
        if n:
            for field in (system.model.particle_flags, self.view.particle_flags,
                          native.particle_flags, native.material_particle_flags):
                if not np.all(field.numpy()[system.material_ids] == int(newton.ParticleFlags.ACTIVE)):
                    raise RuntimeError("expected an unmodified active flag for every source point")
            self.set_masks(self.ids, self.rows, self.count, 0)
        self.scheduled = False

    def set_masks(self, ids, rows, count, enabled):
        m, s = self.native, self.system
        wp.launch(_masks, len(ids), inputs=[
            count, rows, ids, self.particles, enabled, int(newton.ParticleFlags.ACTIVE), self.active,
            s.model.particle_flags, self.view.particle_flags, m.particle_flags, m.material_particle_flags,
            m.particle_volume, m.material_particle_volume,
        ], device=self.device)

    def configure(self, motion, total_steps):
        s = self.system
        times, positions, velocities = emission_schedule(self.n, s.spec.radius_m, motion)
        due = np.ceil((times - 1.e-12) / s.dt).astype(np.int32)
        self.first = int(due.min()) if self.n else total_steps
        self.last = int(np.floor((motion.fill_end_s + 1.e-12) / s.dt))
        self.due = wp.array(due, dtype=int, device=self.device)
        self.source = wp.array(positions, dtype=wp.vec3, device=self.device)
        self.velocity = wp.array(velocities, dtype=wp.vec3, device=self.device)
        # Grip motion is prescribed. Evaluate the original splines once.
        t = np.arange(total_steps, dtype=float) * s.dt + s.dt
        moves = [grip_offset(v, motion) for v in t]
        shift, speed = (np.stack(v) for v in zip(*moves))
        base = s.geometry.rest_vertices_world_m[s.pins]
        self.hands = wp.array(base[None, :, :] + shift[:, None, :], dtype=wp.vec3, device=self.device)
        self.speeds = wp.array(np.repeat(speed[:, None, :], len(base), axis=1), dtype=wp.vec3, device=self.device)
        self.scheduled = True

    def choose(self, ids, source, due, tick):
        s = self.system
        wp.copy(self.surface.points, s.state_0.particle_q, count=s.cloth_count)
        self.surface.refit()
        diameter = 2.0 * s.spec.radius_m
        wp.launch(_candidates, len(ids), inputs=[
            self.surface.id, s.spec.radius_m + s.coupling.collider_margin_m, tick, due,
            ids, source, self.active, self.open, self.blocked,
        ], device=self.device)
        wp.launch(_occupied, (len(ids), 32), inputs=[
            source, self.open, self.active, self.particles, s.state_0.particle_q, diameter, self.blocked,
        ], device=self.device)
        wp.launch(_choose, 1, inputs=[
            source, self.open, self.blocked, diameter, self.rows, self.count,
        ], device=self.device)

    def seed(self, ids, rows, count, source, velocity):
        s = self.system
        # Both ping-pong states must see a fresh history for new rows.
        for state in (s.state_0, s.state_1):
            m = state.mpm
            wp.launch(_seed, len(ids), inputs=[
                count, rows, ids, self.particles, source, velocity,
                state.particle_q, state.particle_qd, s.model.mpm.particle_Jp,
                m.particle_elastic_strain, m.particle_Jp, m.particle_qd_grad,
                m.particle_stress, m.particle_transform,
            ], device=self.device)
        self.set_masks(ids, rows, count, 1)

    def drive(self, tick):
        if self.first <= tick <= self.last and self.n:
            self.choose(self.ids, self.source, self.due, tick)
            self.seed(self.ids, self.rows, self.count, self.source, self.velocity)
        s = self.system
        if len(s.pins):
            wp.copy(s._pin_positions, self.hands[tick])
            wp.copy(s._pin_velocities, self.speeds[tick])
