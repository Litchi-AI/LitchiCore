"""Squeezing a lychee until its rind tears, on Newton's VBD solver.

* The rind and the flesh are neo-Hookean solids. The fingers squeeze the fruit between opposing pads.
  The flesh bulges and loads the rind from inside.
* Adjacent regions of the rind hold together through cohesive ties at the outer and the inner surface
  (the mailer demo's law: elastic up to the strength, then softening until the tear energy is spent, irreversible).
  They break one after another, so the crack starts where the squeeze stretches the rind most and runs from there.
* The flesh is bonded to the rind's inner skin by the same law, much weaker.
* The hands are kinematic bodies with their full collision meshes. They hold the fruit by contact and Coulomb friction
  only; nothing is attached to them. ``hand_contacts`` reads back every contact force the last substep applied, by the
  solver's own contact law, for the fingertips' sensors.

Fruit frame (``rupture_mesh``), SI units; gravity along -z.
"""
from __future__ import annotations

from dataclasses import dataclass, fields
import time

import numpy as np
import warp as wp
from newton._src.geometry.soft_contacts_mesh import (
    _make_soft_contact_filter_data,
    _soft_contact_force_enabled,
    _SoftContactFilterData,
)
from newton._src.solvers.vbd.rigid_vbd_kernels import _eval_soft_ef_contact

from .rupture_mesh import FruitMesh


@dataclass(frozen=True)
class Parameters:
    fps: float = 240.0                  # recorded frames
    substeps: int = 10
    iterations: int = 20
    rind_young_pa: float = 8.0e6
    rind_poisson: float = 0.35
    rind_density: float = 1000.0
    rind_damping_s: float = 1.0e-3      # viscosity over stiffness
    flesh_young_pa: float = 1.2e5
    flesh_poisson: float = 0.47
    flesh_damping_s: float = 2.0e-3
    seed_young_pa: float = 6.0e6
    seed_size_m: tuple = (0.005, 0.005, 0.009)   # half axes of the stone
    rind_strength_pa: float = 2.8e5
    rind_energy_j_m2: float = 38.0
    rind_stiffness_pa_m: float = 2.0e10
    shear_weight: float = 0.0           # optional slip contribution once both skins are opening
    # Only the legacy suture uses the following strength gradient and scatter.
    suture_strength_pa: float = 2.5e5
    suture_energy_j_m2: float = 150.0
    suture_stiffness_pa_m: float = 2.0e10
    suture_scatter: float = 0.15        # tie to tie, of the strength
    crown_weakness: float = 0.5         # the strength lost at the crown's scar
    crown_size_m: float = 0.004
    stem_toughness: float = 0.5         # gained by the rind around the stem, opposite the crown
    stem_rind_m: float = 0.012
    bond_strength_pa: float = 1.5e4
    bond_energy_j_m2: float = 4.0
    bond_stiffness_pa_m: float = 1.5e9
    stem_strength_pa: float = 2.0e5     # the flesh grows from the stem, at the fruit's underside: it stays on the rind
    stem_energy_j_m2: float = 200.0     # at the stem
    stem_size_m: float = 0.0045
    gravity_m_s2: tuple = (0.0, 0.0, -9.81)      # in the fruit frame
    contact_radius_m: float = 1.5e-4
    contact_ke: float = 3.0e3
    contact_kd: float = 1.0e-4
    wet_friction: float = 0.15          # the rind's inner skin on the flesh
    finger_friction: float = 1.0        # elastomer pads on the rind
    finger_skin_m: float = 3.0e-4
    friction_eps_m_s: float = 2.0e-4
    sdf_resolution: int = 96
    weightless_s: float = 0.52          # before the shot only: until then the fruit floats, held back by drag, between
    gravity_ramp_s: float = 0.2         # the closing fingers, and its weight comes on over this time
    seed: int = 3

    @classmethod
    def of(cls, values: dict):
        names = {f.name for f in fields(cls)}
        unknown = set(values) - names
        if unknown:
            raise ValueError(f"unknown rupture parameters: {sorted(unknown)}")
        return cls(**{k: tuple(v) if isinstance(v, list) else v for k, v in values.items()})


@wp.func
def _pose_at(poses: wp.array2d(dtype=wp.transform), b: int, x: float):
    f = wp.min(int(wp.floor(x)), poses.shape[0] - 2)
    a = poses[f, b]
    c = poses[f + 1, b]
    s = x - float(f)
    return wp.transform(wp.lerp(wp.transform_get_translation(a), wp.transform_get_translation(c), s),
                        wp.quat_slerp(wp.transform_get_rotation(a), wp.transform_get_rotation(c), s))


@wp.kernel
def drive_bodies(clock: wp.array(dtype=float), fps: float, dt: float, poses: wp.array2d(dtype=wp.transform),
                 q0: wp.array(dtype=wp.transform), q1: wp.array(dtype=wp.transform),
                 qd0: wp.array(dtype=wp.spatial_vector), qd1: wp.array(dtype=wp.spatial_vector)):
    """The hands' collision meshes at the start and the end of the substep, with the velocity between them."""
    b = wp.tid()
    last = float(poses.shape[0] - 1)
    a = _pose_at(poses, b, wp.clamp(clock[0] * fps, 0.0, last))
    c = _pose_at(poses, b, wp.clamp((clock[0] + dt) * fps, 0.0, last))
    dq = wp.transform_get_rotation(c) * wp.quat_inverse(wp.transform_get_rotation(a))
    w = wp.vec3(dq[0], dq[1], dq[2]) * (2.0 / dt)
    if dq[3] < 0.0:
        w = -w
    v = wp.spatial_vector((wp.transform_get_translation(c) - wp.transform_get_translation(a)) / dt, w)
    q0[b] = a
    q1[b] = c
    qd0[b] = v
    qd1[b] = v


@wp.func
def _opening(k: int, pairs: wp.array(dtype=int), q: wp.array(dtype=wp.vec3), columns: int, shear: float):
    """The wall can tear through only while both skins are in tension."""
    # Two pairs per edge in winding order. The inner copies follow the outer columns.
    first = 4 * ((k % columns) // 2)
    a, b = pairs[first], pairs[first + 1]
    c, d = pairs[first + 2], pairs[first + 3]
    tangent = (q[c] - q[a]) + (q[d] - q[b])
    tangent += (q[c + columns] - q[a + columns]) + (q[d + columns] - q[b + columns])
    radial = (q[a] - q[a + columns]) + (q[b] - q[b + columns])
    radial += (q[c] - q[c + columns]) + (q[d] - q[d + columns])
    normal = wp.normalize(wp.cross(tangent, radial))
    # Average along the edge on each skin. An indentation can open one
    # skin in bending while the other remains closed and carries load.
    outer = 0.5 * ((q[b] - q[a]) + (q[d] - q[c]))
    inner = 0.5 * ((q[b + columns] - q[a + columns]) + (q[d + columns] - q[c + columns]))
    opening = wp.min(wp.dot(outer, normal), wp.dot(inner, normal))
    if opening <= 0.0:
        return float(0.0)
    delta = 0.5 * (outer + inner)
    slip = delta - normal * wp.dot(delta, normal)
    return wp.sqrt(opening * opening + shear * shear * wp.dot(slip, slip))


@wp.kernel
def cohesive_ties(pairs: wp.array(dtype=int), rest: wp.array(dtype=float), q: wp.array(dtype=wp.vec3),
                  ke: wp.array(dtype=float), kd: wp.array(dtype=float), d0: wp.array(dtype=float),
                  df: wp.array(dtype=float), clock: wp.array(dtype=float), opening: wp.array(dtype=float),
                  damage: wp.array(dtype=float), broke: wp.array(dtype=float), stiffness: wp.array(dtype=float),
                  damping: wp.array(dtype=float), free_columns: int, shear: float):
    """Bilinear irreversible law on each tie's opening beyond its rest length."""
    k = wp.tid()
    separation = wp.length(q[pairs[2 * k]] - q[pairs[2 * k + 1]]) - rest[k]
    if k < 2 * free_columns:
        separation = _opening(k, pairs, q, free_columns, shear)
    gap = wp.max(opening[k], separation)
    opening[k] = gap
    d = damage[k]
    if gap > d0[k]:
        d = wp.max(d, wp.min(df[k] * (gap - d0[k]) / (gap * (df[k] - d0[k])), 1.0))
    if d >= 1.0 and damage[k] < 1.0:
        broke[k] = clock[0]
    damage[k] = d
    stiffness[k] = (1.0 - d) * ke[k]
    damping[k] = (1.0 - d) * kd[k]


@wp.kernel
def calm(qd: wp.array(dtype=wp.vec3), keep: wp.array(dtype=float)):
    """Before the shot only: the hand closes on the fruit without knocking it away."""
    i = wp.tid()
    qd[i] = qd[i] * keep[0]


@wp.kernel
def tick(clock: wp.array(dtype=float), dt: float):
    clock[0] = clock[0] + dt


@wp.kernel(enable_backward=False)
def contact_forces(dt: float, q: wp.array(dtype=wp.vec3), q_prev: wp.array(dtype=wp.vec3), radius: wp.array(dtype=float),
                   epsilon: float, barrier: bool, count: wp.array(dtype=int), corners: wp.array(dtype=wp.vec3i),
                   bary: wp.array(dtype=wp.vec3), ke: wp.array(dtype=float), kd: wp.array(dtype=float),
                   mu: wp.array(dtype=float), shape_body: wp.array(dtype=int), body_q: wp.array(dtype=wp.transform),
                   body_q_prev: wp.array(dtype=wp.transform), body_qd: wp.array(dtype=wp.spatial_vector),
                   body_com: wp.array(dtype=wp.vec3), shape: wp.array(dtype=int), body_pos: wp.array(dtype=wp.vec3),
                   body_vel: wp.array(dtype=wp.vec3), normal: wp.array(dtype=wp.vec3), margin: wp.array(dtype=float),
                   contact_filter: _SoftContactFilterData,
                   body: wp.array(dtype=int), point: wp.array(dtype=wp.vec3), force: wp.array(dtype=wp.vec3),
                   depth: wp.array(dtype=float)):
    """Each soft contact's force on the fruit, its point on the hand and its overlap (skin included), as the solver
    evaluates it; ``body`` is -1 where it pushes nothing. Its records are nodes, edges and faces of the fruit."""
    k = wp.tid()
    body[k] = -1
    if k >= count[0] or corners[k][0] < 0 or shape[k] < 0 or shape_body[shape[k]] < 0:
        return
    # Neighbouring triangles may report the same physical contact.
    if not _soft_contact_force_enabled(k, contact_filter):
        return
    f, h, x = _eval_soft_ef_contact(k, corners[k], bary[k], q, q_prev, radius, ke[k], kd[k], mu[k], epsilon, shape_body,
                                    body_q, body_q_prev, body_qd, body_com, shape, body_pos, body_vel, normal, margin,
                                    dt, barrier)
    if wp.length_sq(f) > 0.0:
        c = corners[k]
        w = bary[k]
        p = w[0] * q[c[0]]
        r = radius[c[0]]
        for j in range(1, 3):
            if c[j] >= 0:
                p += w[j] * q[c[j]]
                r = wp.max(r, radius[c[j]])
        body[k] = shape_body[shape[k]]
        point[k] = x
        force[k] = f
        depth[k] = r + margin[shape[k]] - wp.dot(normal[k], p - x)


def _lame(young, poisson):
    return young / (2.0 * (1.0 + poisson)), young * poisson / ((1.0 + poisson) * (1.0 - 2.0 * poisson))


def _colour(builder):
    from newton._src.sim.graph_coloring import color_graph

    tets = np.asarray(builder.tet_indices, np.int64).reshape(-1, 4)
    springs = np.asarray(builder.spring_indices, np.int64).reshape(-1, 2)
    graph = np.concatenate([tets[:, [0, 1]], tets[:, [0, 2]], tets[:, [0, 3]], tets[:, [1, 2]], tets[:, [1, 3]],
                            tets[:, [2, 3]], springs])
    graph = np.unique(np.sort(graph, axis=1), axis=0)
    builder.set_coloring(color_graph(builder.particle_count, wp.array(graph, dtype=int, device="cpu"),
                                     balance_colors=False))


class Rupture:
    """The fruit and the hands' collision meshes. ``solids``: (name, vertices, faces) in their own frames;
    ``poses``: (K, B, 7) their poses (xyz, xyzw) in the fruit frame, ``fps`` apart from time 0."""

    def __init__(self, mesh: FruitMesh, solids, poses, parameters: Parameters, device=None):
        import newton
        from litchisim.engine.backend.custom.thin_film_vbd.adaptive import AdaptiveVBD

        started = time.perf_counter()
        self.mesh, self.p = mesh, parameters
        p, dev = parameters, wp.get_device(device)
        self.device, self.dt = dev, 1.0 / p.fps / p.substeps
        builder = newton.ModelBuilder()
        self.columns = P = len(mesh.parent)
        mu, lam = _lame(p.rind_young_pa, p.rind_poisson)
        builder.add_soft_mesh(pos=wp.vec3(0.0), rot=wp.quat_identity(), scale=1.0, vel=wp.vec3(0.0),
                              vertices=[wp.vec3(*x) for x in mesh.rind], indices=mesh.rind_tets.ravel().tolist(),
                              density=p.rind_density, k_mu=mu, k_lambda=lam, k_damp=p.rind_damping_s * p.rind_young_pa,
                              particle_radius=p.contact_radius_m)
        flesh0 = 2 * P
        centre = mesh.flesh[mesh.flesh_tets].mean(axis=1)
        stone = (centre / np.asarray(p.seed_size_m)) ** 2
        young = np.where(stone.sum(axis=1) < 1.0, p.seed_young_pa, p.flesh_young_pa)
        mu, lam = _lame(young, p.flesh_poisson)
        builder.add_soft_mesh(pos=wp.vec3(0.0), rot=wp.quat_identity(), scale=1.0, vel=wp.vec3(0.0),
                              vertices=[wp.vec3(*x) for x in mesh.flesh], indices=mesh.flesh_tets.ravel().tolist(),
                              density=1050.0, k_mu=mu, k_lambda=lam, k_damp=p.flesh_damping_s * p.flesh_young_pa,
                              particle_radius=p.contact_radius_m)
        # the rind ties (outer ones, then inner ones), then the flesh's bonds
        S = len(mesh.joins)
        area = np.tile(mesh.join_width * 0.5 * self._thickness(), 2)
        column = mesh.rind[mesh.bonds[:, 1]]
        self.free_columns = 0
        if mesh.suture_angle is None:
            # A closed triangular surface has three corners per face and two per edge.
            if S != P:
                raise ValueError("incomplete rind interface network")
            self.free_columns = P
            values = (p.rind_strength_pa, p.rind_energy_j_m2, p.rind_stiffness_pa_m)
            if not np.isfinite((*values, p.shear_weight)).all() or min(values) <= 0 or p.shear_weight < 0:
                raise ValueError("invalid cohesive parameters")
            strength = 1.0
            stiffness, stress, toughness = p.rind_stiffness_pa_m, p.rind_strength_pa, p.rind_energy_j_m2
            stem = (np.linalg.norm(column[:, :2], axis=1) < p.stem_size_m) & (column[:, 2] < 0.0)
        else:
            rng = np.random.default_rng(p.seed)
            stem = ((np.linalg.norm(column[:, :2] - [-0.7 * p.stem_size_m, 0.0], axis=1) < p.stem_size_m)
                    & (column[:, 2] < 0.0) & (mesh.rind_side[mesh.bonds[:, 1]] < 0.0))
            stiffness, stress, toughness = p.suture_stiffness_pa_m, p.suture_strength_pa, p.suture_energy_j_m2
            at_crown = np.exp(-(mesh.suture_angle * np.linalg.norm(mesh.rind[mesh.joins[:, 0]], axis=1)
                                / p.crown_size_m) ** 2)
            at_stem = np.exp(-((np.pi - np.abs(mesh.suture_angle)) * np.linalg.norm(mesh.rind[mesh.joins[:, 0]], axis=1)
                               / p.stem_rind_m) ** 2)
            strength = np.tile((1.0 + p.suture_scatter * np.clip(rng.normal(size=S), -2, 2))
                               * (1.0 - p.crown_weakness * at_crown) * (1.0 + p.stem_toughness * at_stem), 2)
        pairs = np.concatenate([mesh.joins, mesh.joins + P,
                                np.c_[flesh0 + mesh.bonds[:, 0], mesh.bonds[:, 1] + P]])
        ke = np.r_[stiffness * area, p.bond_stiffness_pa_m * mesh.bond_area]
        peak = np.r_[stress * strength * area,
                     np.where(stem, p.stem_strength_pa, p.bond_strength_pa) * mesh.bond_area]
        energy = np.r_[toughness * strength * area,
                       np.where(stem, p.stem_energy_j_m2, p.bond_energy_j_m2) * mesh.bond_area]
        nodes = np.concatenate([mesh.rind, mesh.flesh])
        rest = np.linalg.norm(nodes[pairs[:, 0]] - nodes[pairs[:, 1]], axis=1)
        kd = ke * 1.0e-4
        for (i, j), k, c, length in zip(pairs, ke, kd, rest):
            builder.add_spring(int(i), int(j), float(k), float(c), 0.0)
            builder.spring_rest_length[-1] = float(length)
        self.rind_ties, self.ties = 2 * S, len(pairs)
        # the hands: one kinematic body per collision mesh, with a distance field for contact over its whole surface;
        # Newton mixes the friction of a pair as the root of the product
        finger = newton.ModelBuilder.ShapeConfig(mu=p.finger_friction ** 2 / p.wet_friction, ke=p.contact_ke,
                                                 kd=p.contact_kd, margin=p.finger_skin_m, has_shape_collision=True)
        for k, (name, vertices, faces) in enumerate(solids):
            body = builder.add_body(xform=wp.transform(wp.vec3(*poses[0, k, :3]), wp.quat(*poses[0, k, 3:])),
                                    mass=0.0, is_kinematic=True, label=name)
            solid = newton.Mesh(np.asarray(vertices, np.float32), np.asarray(faces, np.int32).ravel())
            solid.build_sdf(device=dev, max_resolution=p.sdf_resolution)
            builder.add_shape_mesh(body, mesh=solid, cfg=finger, label=name)
        self.bodies = len(solids)
        _colour(builder)
        builder.body_color_groups = [np.arange(self.bodies, dtype=np.int32)]
        self.model = model = builder.finalize(device=dev)
        model.soft_contact_ke, model.soft_contact_kd, model.soft_contact_mu = p.contact_ke, p.contact_kd, p.wet_friction
        self._poses = wp.array(np.asarray(poses, np.float32), dtype=wp.transform, device=dev)
        real = lambda x: wp.array(np.asarray(x, np.float32), dtype=float, device=dev)  # noqa: E731
        self._ke, self._kd = real(ke), real(kd)
        self._d0, self._df = real(peak / ke), real(2.0 * energy / peak)
        if np.any(self._df.numpy() <= self._d0.numpy()):
            raise ValueError("a tie breaks before its softening starts: raise its energy or its stiffness")
        self.opening, self.damage = wp.zeros(self.ties, dtype=float, device=dev), wp.zeros(self.ties, dtype=float,
                                                                                           device=dev)
        self.broke = wp.full(self.ties, -1.0, dtype=float, device=dev)
        self.solver = AdaptiveVBD(
            model, adaptive=True, iterations=p.iterations, integrate_with_external_rigid_solver=True,
            friction_epsilon=p.friction_eps_m_s, particle_enable_self_contact=True,
            particle_self_contact_margin=p.contact_radius_m, particle_self_contact_gap=p.contact_radius_m,
            # the suture's two faces start on top of each other: pairs that close at rest do not push
            particle_rest_shape_contact_exclusion_radius=2.0 * p.contact_radius_m,
            particle_vertex_contact_buffer_size=48, particle_edge_contact_buffer_size=96)
        slot = self.solver.CollisionSlot.SOFT_SELF_CONTACT
        self.solver.set_collision_frequency(
            collision_frequency_type={slot: self.solver.CollisionFrequencyType.PRE_INIT})
        self.pipeline = newton.CollisionPipeline(model, soft_contact_gap=5.0e-4,
                                                 enable_rigid_soft_full_surface_contact=True,
                                                 include_static_kinematic_pairs=False)
        self.contacts = self.pipeline.contacts()
        self._readback = tuple(wp.zeros(self.contacts.soft_contact_max, dtype=t, device=dev)
                               for t in (int, wp.vec3, wp.vec3, float))           # body, point, force, overlap
        self.state = [model.state(), model.state()]
        self.control = model.control()
        self.clock = wp.zeros(1, dtype=float, device=dev)
        self.gravity = np.tile(np.asarray(p.gravity_m_s2, np.float32), (len(model.gravity), 1))
        model.gravity.assign(self.gravity)
        self._keep = wp.ones(1, dtype=float, device=dev)
        self.frame, self._graph = 0, None
        self.info = dict(particles=int(model.particle_count), tets=int(model.tet_count), triangles=int(model.tri_count),
                         ties=self.ties, colours=len(model.particle_color_groups), bodies=self.bodies,
                         build_s=round(time.perf_counter() - started, 1))

    def _thickness(self):
        P = self.columns
        return float(np.linalg.norm(self.mesh.rind[:P] - self.mesh.rind[P:], axis=1).mean())

    def _substeps(self, count):
        p, state, dev = self.p, self.state, self.device
        for _ in range(count):
            state[0].clear_forces()
            wp.launch(drive_bodies, dim=self.bodies,
                      inputs=[self.clock, p.fps, self.dt, self._poses, state[0].body_q, state[1].body_q,
                              state[0].body_qd, state[1].body_qd], device=dev)
            self.pipeline.collide(state[0], self.contacts)
            self.solver.step(state[0], state[1], self.control, self.contacts, self.dt)
            wp.launch(cohesive_ties, dim=self.ties,
                      inputs=[self.model.spring_indices, self.model.spring_rest_length, state[1].particle_q,
                              self._ke, self._kd, self._d0, self._df, self.clock, self.opening, self.damage,
                              self.broke, self.model.spring_stiffness, self.model.spring_damping,
                              self.free_columns, p.shear_weight], device=dev)
            wp.launch(calm, dim=self.model.particle_count, inputs=[state[1].particle_qd, self._keep], device=dev)
            wp.launch(tick, dim=1, inputs=[self.clock, self.dt], device=dev)
            state[0], state[1] = state[1], state[0]

    def step(self):
        """One recorded frame."""
        p = self.p
        if self.frame <= (p.weightless_s + p.gravity_ramp_s) * p.fps + 1:
            weight = np.clip((self.frame / p.fps - p.weightless_s) / max(p.gravity_ramp_s, 1.0e-9), 0.0, 1.0)
            self.model.gravity.assign((self.gravity * weight).astype(np.float32))
            self._keep.fill_(1.0 if weight >= 1.0 else 0.9)
        self.solver.rebuild_bvh(self.state[0])
        if self._graph is None and self.frame > 0 and self.device.is_cuda and self.p.substeps % 2 == 0:
            with wp.ScopedCapture(device=self.device) as capture:
                self._substeps(self.p.substeps)
            self._graph = capture.graph
        if self._graph is not None:
            wp.capture_launch(self._graph)
        else:
            self._substeps(self.p.substeps)
        self.frame += 1

    def positions(self) -> np.ndarray:
        """(2P + N, 3) the rind's outer nodes, its inner nodes, then the flesh's nodes."""
        return self.state[0].particle_q.numpy()

    def loads(self):
        """Each hand body's force on the fruit (N) and its deepest contact overlap (m), skin included."""
        body, _, force, depth = self._contacts()
        total, deepest = np.zeros((self.bodies, 3)), np.zeros(self.bodies)
        np.add.at(total, body, force)
        np.maximum.at(deepest, body, depth)
        return np.linalg.norm(total, axis=1), deepest

    def hand_contacts(self):
        """The hands' contacts in the last substep: body, point on its surface and force on the fruit (N), fruit frame.

        The same contact law, stiffness, damping and friction the solver applied: Newton's own evaluation, with the
        substep's positions before and after and the hands' poses at its start and its end."""
        return self._contacts()[:3]

    def contacts_at(self, frame, q, q_before):
        """The hands' contacts the solver's law gives where a record has the fruit, for records made before contacts
        were kept: particles ``q`` at the end of recorded frame ``frame`` and ``q_before`` a frame earlier, fruit frame.
        The last substep is taken to make a ``substeps``-th of the frame's motion, which sets the friction.

        The hands are posed by the clock the solve had. It adds each substep in float32 and runs about 1 ms ahead of
        ``frame / fps`` by the end: enough to press a carrying hand a few hundredths of a millimetre deeper.

        It overwrites the solver's state, clock and contacts, so use an instance kept for reading records."""
        p, state, dev = self.p, self.state, self.device
        state[0].particle_q.assign(np.asarray(q, np.float32))
        state[1].particle_q.assign(np.asarray(q - (q - q_before) / p.substeps, np.float32))
        ticks = frame * p.substeps - 1                                  # all substeps before the frame's last
        self.clock.fill_(float(np.full(ticks, self.dt, np.float32).cumsum(dtype=np.float32)[-1]) if ticks else 0.0)
        wp.launch(drive_bodies, dim=self.bodies,
                  inputs=[self.clock, p.fps, self.dt, self._poses, state[1].body_q, state[0].body_q,
                          state[1].body_qd, state[0].body_qd], device=dev)
        self.pipeline.collide(state[1], self.contacts)
        law = [wp.full(self.contacts.soft_contact_max, value, dtype=float, device=dev)
               for value in (p.contact_ke, p.contact_kd, p.finger_friction)]
        return self._contacts(state[1].particle_q, *law)[:3]

    def _contacts(self, q_prev=None, ke=None, kd=None, mu=None):
        """Body, point, force and overlap of every contact pushing the fruit, by the solver's arrays unless given."""
        c, s, state = self.contacts, self.solver, self.state
        if q_prev is None:
            q_prev, ke = s.particle_q_prev, s.body_particle_contact_material_ke
            kd, mu = s.body_particle_contact_material_kd, s.body_particle_contact_material_mu
        body, point, force, depth = self._readback
        # after the swap state[0] holds the substep's end and state[1] its start
        wp.launch(contact_forces, dim=c.soft_contact_max,
                  inputs=[self.dt, state[0].particle_q, q_prev, self.model.particle_radius,
                          float(s.friction_epsilon), s.rigid_soft_contact_use_log_barrier, c.soft_contact_count,
                          c.soft_contact_indices, c.soft_contact_barycentric, ke, kd, mu, self.model.shape_body,
                          state[0].body_q, state[1].body_q, state[0].body_qd, self.model.body_com, c.soft_contact_shape,
                          c.soft_contact_body_pos, c.soft_contact_body_vel, c.soft_contact_normal, self.model.shape_margin,
                          _make_soft_contact_filter_data(self.model, c, state[0].particle_q, state[0].body_q)],
                  outputs=[body, point, force, depth], device=self.device)
        used = min(int(c.soft_contact_count.numpy()[0]), c.soft_contact_max)
        b = body[:used].numpy()
        keep = b >= 0
        return b[keep], point[:used].numpy()[keep], force[:used].numpy()[keep], depth[:used].numpy()[keep]
