"""Frame driver for pinned Newton films with optional prescribed rigid motion."""

import time

import numpy as np

import warp as wp


@wp.kernel
def follow(
    clock: wp.array(dtype=float),
    fps: float,
    ids: wp.array(dtype=int),
    targets: wp.array2d(dtype=wp.vec3),
    q0: wp.array(dtype=wp.vec3),
    q1: wp.array(dtype=wp.vec3),
):
    """Kinematic particles at their per-frame targets (row k: shot frame k + 1), linearly between frames."""
    k = wp.tid()
    x = wp.clamp(clock[0] * fps, 0.0, float(targets.shape[0] - 1))
    f0 = int(wp.floor(x))
    f1 = wp.min(f0 + 1, targets.shape[0] - 1)
    a = x - float(f0)
    p = targets[f0, k] * (1.0 - a) + targets[f1, k] * a
    q0[ids[k]] = p
    q1[ids[k]] = p


@wp.kernel
def advance(t: wp.array(dtype=float), dt: float):
    t[0] = t[0] + dt


VERTEX_CONTACTS = 64
EDGE_CONTACTS = 128


@wp.kernel(enable_backward=False)
def _contact_usage(vertices: wp.array(dtype=int), edges: wp.array(dtype=int),
                   total: wp.array(dtype=int), high: wp.array(dtype=int)):
    i = wp.tid()
    if i == 0:
        high[0] = wp.max(high[0], total[0])
    if i < vertices.shape[0] and vertices[i] > 0:
        wp.atomic_max(high, 1, vertices[i])
    if i < edges.shape[0] and edges[i] > 0:
        wp.atomic_max(high, 2, edges[i])


def film_model(builder, spec, n, device, *, vertex_slots=VERTEX_CONTACTS, edge_slots=EDGE_CONTACTS):
    """Replicate the complete topology after coloring a single Newton world."""
    import newton

    if type(n) is not int or n < 1:
        raise ValueError("sim.num_envs must be a positive integer")
    if not wp.get_device(device).is_cuda:
        raise ValueError("recorded VBD films require a CUDA device")
    # Two signed int32 indices per candidate in each of Newton's fixed arrays.
    entries = n * 2 * max(builder.particle_count*vertex_slots, builder.edge_count*edge_slots)
    if spec.self_contact and entries > np.iinfo(np.int32).max:
        raise ValueError(f"{n} bags need a contact array with {entries} int32 entries "
                         f"({4*entries} bytes), exceeding signed 32-bit indexing")
    if n > 1:
        replica = newton.ModelBuilder()
        replica.replicate(builder, n)
        builder = replica
    model = builder.finalize(device=device)
    model.soft_contact_ke = spec.contact_ke
    model.soft_contact_kd = spec.contact_kd
    model.soft_contact_mu = spec.friction
    return model


class PinnedFilm:
    """Solve an even number of ping-pong substeps per captured frame.

    Targets have shape (frames, pins, 3) in model metres. Only the supplied
    particle IDs are kinematic. Other film and payload particles remain free.
    """

    vertex_slots, edge_slots = VERTEX_CONTACTS, EDGE_CONTACTS

    def __init__(self, model, spec, fps, pin_ids, targets, *, exclude_from=None, exclusion_stride=None):
        import newton
        from litchisim.engine.backend.custom.thin_film_vbd import (
            membrane as vbd_membrane,
        )
        from litchisim.engine.backend.custom.thin_film_vbd.adaptive import AdaptiveVBD

        if spec.substeps < 2 or spec.substeps % 2:
            raise ValueError("pinned film requires an even number of substeps")
        self.model, self.spec, self.device = model, spec, model.device
        self.fps, self.dt = fps, 1.0 / fps
        self.substep_dt = self.dt / spec.substeps
        self.self_excluded_from = exclude_from
        flags = model.particle_flags.numpy()
        flags[pin_ids] &= ~int(newton.ParticleFlags.ACTIVE)
        model.particle_flags.assign(flags)
        self._follow_ids = wp.array(pin_ids, dtype=int, device=self.device)
        self._follow_targets = wp.array(targets, dtype=wp.vec3, device=self.device)
        worlds = max(1, model.world_count)
        self._usage = wp.zeros(3, dtype=int, device=self.device)
        self.solver = AdaptiveVBD(
            model,
            adaptive=spec.adaptive_start,
            air_drag=spec.air_drag_kg_m3,
            iterations=spec.iterations,
            particle_enable_self_contact=spec.self_contact,
            integrate_with_external_rigid_solver=True,
            particle_self_contact_margin=spec.self_contact_margin_m,
            particle_self_contact_gap=spec.self_contact_gap_m,
            particle_vertex_contact_buffer_size=self.vertex_slots,
            particle_edge_contact_buffer_size=self.edge_slots,
        )
        vbd_membrane.configure(self.solver, true_membrane=spec.true_membrane, compression=spec.compression)
        if self.self_excluded_from is not None:
            from . import self_exclude as vbd_self_exclude

            vbd_self_exclude.configure(self.solver.trimesh_collision_detector, self.self_excluded_from,
                                        stride=exclusion_stride)
        if spec.self_contact:  # detect once per step, before the initial guess
            slot = self.solver.CollisionSlot.SOFT_SELF_CONTACT
            self.solver.set_collision_frequency(
                collision_frequency_type={slot: self.solver.CollisionFrequencyType.PRE_INIT}
            )
        # Keep every point/shape candidate. Only the active contact records
        # are bounded. Reject an unexpectedly dense frame at verification.
        soft_limit = None
        if worlds > 1 and spec.self_contact:
            # The bin and each of its contents have separate candidate
            # sets. An empty bin or a single counter needs no cap.
            points = model.particle_count // worlds
            shapes = model.shape_count // worlds
            if shapes * points > 8192:
                soft_limit = worlds * 8192
        self.pipeline = newton.CollisionPipeline(
            model, soft_contact_gap=spec.soft_contact_gap_m, soft_contact_max=soft_limit,
        )
        self.contacts = self.pipeline.contacts()
        self.state = [model.state(), model.state()]
        self.control = model.control()
        self.clock = wp.zeros(1, dtype=float, device=self.device)
        self._graph, self._eager = None, 0
        self.frame = 1  # the shot frame of the current state
        self.ms_per_frame = []

    def drive_pins(self):
        state = self.state
        wp.launch(
            follow,
            dim=len(self._follow_ids),
            inputs=[
                self.clock,
                float(self.fps),
                self._follow_ids,
                self._follow_targets,
                state[0].particle_q,
                state[1].particle_q,
            ],
            device=self.device,
        )

    def drive_solids(self):
        """Called before collision detection if a scene prescribes rigid poses."""

    def after_solve(self, state):
        """Optional velocity damping on the completed substep."""

    def _audit(self):
        info = self.solver.trimesh_collision_detector.collision_info
        v, e = info.vertex_colliding_triangles_count, info.edge_colliding_edges_count
        wp.launch(_contact_usage, max(len(v), len(e)), device=self.device,
                  inputs=[v, e, self.contacts.soft_contact_count, self._usage])

    def contact_peaks(self):
        """Read at verification only. Counts include the entire physical preroll."""
        total, vertices, edges = map(int, self._usage.numpy())
        limit = self.contacts.soft_contact_max
        if (total and total >= limit) or vertices > self.vertex_slots or edges > self.edge_slots:
            raise RuntimeError(f"film contact buffers exhausted, soft {total}/{limit}, "
                               f"vertex {vertices}/{self.vertex_slots}, edge {edges}/{self.edge_slots}")
        return dict(soft=total, soft_capacity=limit, vertex=vertices, vertex_slots=self.vertex_slots,
                    edge=edges, edge_slots=self.edge_slots)

    def _simulate(self):
        state = self.state
        if self.spec.self_contact:
            self.solver.rebuild_bvh(state[0])
        for _ in range(self.spec.substeps):
            state[0].clear_forces()
            self.drive_pins()
            self.drive_solids()
            self.pipeline.collide(state[0], self.contacts)
            self.solver.step(state[0], state[1], self.control, self.contacts, self.substep_dt)
            if self.spec.self_contact:
                self._audit()
            self.after_solve(state[1])
            wp.launch(advance, dim=1, inputs=[self.clock, self.substep_dt], device=self.device)
            state[0], state[1] = state[1], state[0]

    def preroll_frame(self):
        """Settle one frame with everything held at frame 1."""
        self._advance()
        self.clock.zero_()

    def _advance(self):
        if self._graph is None and self._eager and self.spec.cuda_graph and self.device.is_cuda:
            with wp.ScopedCapture(device=self.device) as capture:
                self._simulate()
            self._graph = capture.graph
        if self._graph is not None:
            wp.capture_launch(self._graph)
        else:
            self._simulate()
            self._eager += 1

    def enqueue(self):
        """Queue a frame on the current stream without a host timing fence."""
        self._advance()
        self.frame += 1

    def step(self):
        """Advance one frame and record synchronous playback time."""
        started, steady = time.perf_counter(), self._graph is not None
        self.enqueue()
        wp.synchronize_device(self.device)
        if steady:
            self.ms_per_frame.append((time.perf_counter() - started) * 1000.0)


class RecordedFilm(PinnedFilm):
    """Preserve every frame for deferred per-world verification on explicit reads."""

    def __init__(self, model, spec, fps, pins, targets, *, num_envs, exclude_from=None,
                 record=True, shared_targets=False):
        self.num_envs = num_envs
        self.stride = model.particle_count // num_envs
        if not shared_targets:
            targets = np.tile(targets, (1, num_envs, 1))
        pins = (pins[None, :] + self.stride*np.arange(num_envs)[:, None]).ravel()
        with wp.ScopedDevice(model.device):
            super().__init__(model, spec, fps, pins, targets, exclude_from=exclude_from,
                             exclusion_stride=self.stride if num_envs > 1 else None)
            self.history = wp.empty((len(targets), model.particle_count), dtype=wp.vec3) if record else None
        self.recorded = 0
        self._rows = []

    def samples(self, world, start=0):
        if world < 0 or world >= self.num_envs or start < 0 or start >= self.recorded:
            raise IndexError("invalid film sample range")
        i = world*self.stride
        return self.history[start:self.recorded, i:i+self.stride].contiguous().numpy()

    def _record(self):
        wp.copy(self.history[self.recorded], self.state[0].particle_q)
        self.recorded += 1

    def step(self):
        if self.history is None:
            self.enqueue()
            return
        if self.frame >= self.history.shape[0]:
            raise RuntimeError("film episode has ended")
        if not self.recorded:
            self._record()
        self.enqueue()
        self._record()

    def reset(self):
        self.clock.zero_()
        self._usage.zero_()
        self.solver.particle_vel_prev.zero_()
        for state in self.state:
            self.solver.reset(state)
        self.frame = 1
        self.recorded = 0
        self._rows.clear()
