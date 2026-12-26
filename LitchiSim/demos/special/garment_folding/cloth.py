"""Gravity, membrane, bending, frictional support and self-contact on CUDA."""

import newton
import numpy as np
import warp as wp
from newton.solvers import SolverBase

from litchisim.engine.backend.custom.cloth_vbd import BatchedClothVBD

from .arms import PAD, REACH
from .pattern import card, pattern


@wp.kernel
def _initial(
    rest: wp.array[wp.vec3],
    q: wp.array[wp.vec3],
    qd: wp.array[wp.vec3],
):
    i = wp.tid()
    q[i] = rest[i % rest.shape[0]]
    qd[i] = wp.vec3()


@wp.kernel
def _stage(
    start: wp.array[int],
    stride: int,
    q: wp.array[wp.vec3],
    qd: wp.array[wp.vec3],
    force: wp.array[wp.vec3],
    old: wp.array[wp.transform],
    new: wp.array[wp.transform],
    speed: wp.array[wp.spatial_vector],
    next_speed: wp.array[wp.spatial_vector],
    rest: wp.array[wp.vec3],
    shape_body: wp.array[int],
    x: wp.array[wp.vec3],
    v: wp.array[wp.vec3],
    f: wp.array[wp.vec3],
    b0: wp.array[wp.transform],
    b1: wp.array[wp.transform],
    v0: wp.array[wp.spatial_vector],
    v1: wp.array[wp.spatial_vector],
    links: wp.array[int],
):
    i = wp.tid()
    j = start[0] * stride + i
    if j < q.shape[0]:
        x[i] = q[j]
        v[i] = qd[j]
        f[i] = force[j]
    else:
        # Inactive tail worlds have no external load and no output.
        x[i] = rest[i]
        v[i] = wp.vec3()
        f[i] = wp.vec3()
    if i < b0.shape[0]:
        k = 2 * start[0] + i
        if k < old.shape[0]:
            b0[i] = old[k]
            b1[i] = new[k]
            v0[i] = speed[k]
            v1[i] = next_speed[k]
        else:
            high = wp.transform(wp.vec3(0.0, 0.0, 1.0), wp.quat_identity())
            b0[i] = high
            b1[i] = high
            v0[i] = wp.spatial_vector()
            v1[i] = wp.spatial_vector()
    if i < links.shape[0]:
        body = shape_body[i]
        target = 2 * start[0] + body
        links[i] = wp.where(body < 0 or target >= old.shape[0], -1, target)


@wp.kernel
def _publish(
    start: wp.array[int],
    stride: int,
    x: wp.array[wp.vec3],
    v: wp.array[wp.vec3],
    flags: wp.array[int],
    q: wp.array[wp.vec3],
    qd: wp.array[wp.vec3],
    invalid: wp.array[int],
):
    i = wp.tid()
    j = start[0] * stride + i
    if j < q.shape[0]:
        q[j] = x[i]
        qd[j] = v[i]
    e = start[0] + i
    if i < flags.shape[0] and e < invalid.shape[0] and flags[i] != 0:
        invalid[e] = wp.max(invalid[e], flags[i])


@wp.kernel
def _track_contacts(count: wp.array[int], peak: wp.array[int]):
    peak[0] = wp.max(peak[0], count[0])


@wp.kernel
def _next(width: int, start: wp.array[int], left: wp.array[int]):
    start[0] += width
    left[0] -= 1


class Garment:
    def __init__(
        self,
        cell=0.0125,
        iterations=12,
        ke=285.0,
        kb=0.00014,
        density=0.18,
        num_envs=1,
        insert=False,
        card_kb=2.0,
        card_ke=4000.0,
        finger_shapes=None,
        long_sleeve=False,
    ):
        self.rest, self.faces, self.panel, self.uv = pattern(cell, long_sleeve=long_sleeve)
        self.shirt = len(self.rest)
        b = newton.ModelBuilder()

        def surface(xyz, triangles, rho, membrane, bend):
            b.add_cloth_mesh(
                pos=wp.vec3(0.0),
                rot=wp.quat_identity(),
                scale=1.0,
                vel=wp.vec3(0.0),
                vertices=[wp.vec3(*v) for v in xyz],
                indices=triangles.ravel().tolist(),
                density=rho,
                tri_ke=membrane,
                tri_ka=0.7 * membrane,
                tri_kd=0.002,
                edge_ke=bend,
                edge_kd=0.002 * bend,
                particle_radius=0.0012,
            )

        def append(xyz, triangles, groups, rho, membrane, bend):
            surface(xyz, triangles, rho, membrane, bend)
            self.faces = np.vstack([self.faces, triangles + len(self.rest)]).astype(
                np.int32
            )
            self.panel = np.r_[self.panel, groups]
            self.rest = np.vstack([self.rest, xyz])

        surface(self.rest, self.faces, density, ke, kb)
        self.insert = insert
        if insert:
            xyz, faces = card()
            append(xyz, faces, np.full(len(faces), 3), 0.30, card_ke, card_kb)
        self.n = len(self.rest)
        cfg = newton.ModelBuilder.ShapeConfig
        b.add_shape_box(
            -1,
            xform=wp.transform(wp.vec3(-0.12, 0.0, -0.023), wp.quat_identity()),
            hx=0.83,
            hy=0.76,
            hz=0.023,
            cfg=cfg(mu=0.66**2),
            label="worktop",
        )
        if finger_shapes is not None:
            for k, (kind, size) in enumerate(finger_shapes):
                body = b.add_body(
                    xform=wp.transform(wp.vec3(0.0, 0.0, 0.4), wp.quat_identity()),
                    mass=0.0,
                    is_kinematic=True,
                    label=f"fingerpad{k}",
                )
                if kind == "sphere":
                    b.add_shape_sphere(body, radius=float(size[0]), cfg=cfg(mu=1.45**2))
                elif kind == "capsule":
                    b.add_shape_capsule(
                        body,
                        radius=float(size[0]),
                        half_height=float(size[1]),
                        cfg=cfg(mu=0.88**2),
                    )
                elif kind == "box":
                    b.add_shape_box(
                        body,
                        hx=float(size[0]),
                        hy=float(size[1]),
                        hz=float(size[2]),
                        cfg=cfg(mu=0.65**2),
                    )
                else:
                    raise ValueError(kind)
        else:
            hh = 0.012 if insert else 0.0245
            for arm in range(2):
                body = b.add_body(
                    xform=wp.transform(wp.vec3(0.0, 0.0, 0.4), wp.quat_identity()),
                    mass=0.0,
                    is_kinematic=True,
                    label=f"head{arm}",
                )
                b.add_shape_box(
                    body,
                    xform=wp.transform(wp.vec3(0.0, 0.0, -hh), wp.quat_identity()),
                    hx=0.017,
                    hy=PAD if insert else 0.043,
                    hz=hh,
                    cfg=cfg(mu=0.88**2),
                )
                if insert:
                    dy = (1 - 2 * arm) * REACH
                    b.add_shape_box(
                        body,
                        xform=wp.transform(wp.vec3(0.0, dy / 2, -0.021), wp.quat_identity()),
                        hx=0.012,
                        hy=REACH / 2,
                        hz=0.006,
                        cfg=cfg(mu=0.42),
                    )
                    b.add_shape_cylinder(
                        body,
                        xform=wp.transform(wp.vec3(0.0, dy, -0.077), wp.quat_identity()),
                        radius=0.033,
                        half_height=0.05,
                        cfg=cfg(mu=0.42),
                    )
        b.color(include_bending=True)
        # Newton uses world-local BVHs and soft contact pairs. Keeping local
        # coordinates avoids losing precision at the far edge of a large batch.
        self.offset = np.zeros((num_envs, 3), np.float32)
        self.offsets = wp.array(self.offset, dtype=wp.vec3)
        # Cap scratch space while retaining full precision for the cloth and insert.
        # Balance partial batches so that 65 worlds require 33 slots per pass.
        # Keep each 32-bit detector and incident array well below 2**31 elements.
        limit = min(64, max(1, (1 << 18) // self.n))
        if finger_shapes is not None and num_envs > limit:
            raise ValueError("Direct hands require an untiled batch")
        self.tiles = (num_envs + limit - 1) // limit
        width = (num_envs + self.tiles - 1) // self.tiles
        if width > 1:
            source = b
            b = newton.ModelBuilder()
            b.replicate(source, width)
            # Reproduce the single-world Gauss-Seidel order in every world.
            starts = np.arange(width, dtype=np.int32) * self.n
            b.set_coloring(
                [
                    (starts[:, None] + group).ravel()
                    for group in source.particle_color_groups
                ]
            )
        self.model = m = b.finalize(device=wp.get_device())
        m.soft_contact_ke, m.soft_contact_kd, m.soft_contact_mu = (
            1200.0 * (cell / 0.0125) ** 2,
            0.0007,
            0.6,
        )
        self.solver = BatchedClothVBD(
            m,
            iterations=iterations,
            worlds=width,
            integrate_with_external_rigid_solver=True,
            particle_enable_self_contact=True,
            particle_self_contact_margin=0.00235,
            particle_self_contact_gap=0.0025,
            particle_topological_contact_filter_threshold=1,
            particle_rest_shape_contact_exclusion_radius=0.0,
            particle_vertex_contact_buffer_size=48,
            particle_edge_contact_buffer_size=96,
            collision_frequency_type={
                SolverBase.CollisionSlot.SOFT_SELF_CONTACT: SolverBase.CollisionFrequencyType.PRE_INIT,
            },
        )
        self.pipeline = newton.CollisionPipeline(
            m,
            soft_contact_gap=0.002,
            broad_phase="explicit",
            rigid_contact_max=0,
            shape_pairs_filtered=wp.empty(0, dtype=wp.vec2i),
            soft_contact_max=self.n * 3 * width,
            include_static_kinematic_pairs=False,
        )
        self.contacts = self.pipeline.contacts()
        self.s, self.next = m.state(), m.state()
        self.control = m.control()
        self.loads = self.solver.observables(["contact_f"], contacts=self.contacts)

        self.tiled = width < num_envs
        self.width = width
        self.peak = wp.zeros(1, dtype=int)
        if self.tiled:
            self.start = wp.zeros(1, dtype=int)
            self.left = wp.zeros(1, dtype=int)
            self.invalid = wp.zeros(num_envs, dtype=int)
            self.links = wp.empty_like(m.shape_body)
            self.q = wp.empty(self.n * num_envs, dtype=wp.vec3)
            self.qd = wp.empty_like(self.q)
            self.force = wp.empty_like(self.q)
            self.old = wp.empty(2 * num_envs, dtype=wp.transform)
            self.new = wp.empty_like(self.old)
            self.speed = wp.empty(2 * num_envs, dtype=wp.spatial_vector)
            self.next_speed = wp.empty_like(self.speed)
            wp.launch(_initial, self.q.size, inputs=[m.particle_q, self.q, self.qd])
        else:
            # An even number of substeps returns to this buffer each servo tick.
            self.q = self.s.particle_q
            self.qd = self.s.particle_qd
            self.invalid = self.solver.invalid

    def reset(self):
        self.invalid.zero_()
        self.peak.zero_()
        if self.tiled:
            wp.launch(
                _initial, self.q.size, inputs=[self.model.particle_q, self.q, self.qd]
            )
        for s in (self.s, self.next):
            wp.copy(s.particle_q, self.model.particle_q)
            wp.copy(s.particle_qd, self.model.particle_qd)
        self.solver.reset(self.s)

    def advance(self, dt, react):
        if self.tiled:
            if not wp.get_stream().is_capturing:
                raise RuntimeError("Batched garment stepping requires a CUDA graph")
            self.start.zero_()
            self.left.fill_(self.tiles)
            wp.capture_while(self.left, self._tile, dt=dt, react=react)
        else:
            self._step(dt)
            self.s, self.next = self.next, self.s
            react(self.model.shape_body, self.s.body_q)

    def _tile(self, dt, react):
        # All persistent particles, needle anchors, tool states and arm forces
        # remain distinct. Reuse only a full Newton substep's scratch arrays.
        m, s, out = self.model, self.s, self.next
        wp.launch(
            _stage,
            m.particle_count,
            inputs=[
                self.start,
                self.n,
                self.q,
                self.qd,
                self.force,
                self.old,
                self.new,
                self.speed,
                self.next_speed,
                m.particle_q,
                m.shape_body,
                s.particle_q,
                s.particle_qd,
                s.particle_f,
                s.body_q,
                out.body_q,
                s.body_qd,
                out.body_qd,
                self.links,
            ],
        )
        self.solver.invalid.zero_()
        self._step(dt)
        react(self.links, self.new)
        wp.launch(
            _publish,
            m.particle_count,
            inputs=[
                self.start,
                self.n,
                out.particle_q,
                out.particle_qd,
                self.solver.invalid,
                self.q,
                self.qd,
                self.invalid,
            ],
        )
        wp.launch(_next, 1, inputs=[self.width, self.start, self.left])

    def _step(self, dt):
        self.pipeline.collide(self.s, self.contacts)
        # Detect a full rigid-soft buffer even on an intermediate cloth substep.
        wp.launch(
            _track_contacts, 1, inputs=[self.contacts.soft_contact_count, self.peak]
        )
        self.solver.step(
            self.s, self.next, self.control, self.contacts, dt, observables=self.loads
        )
