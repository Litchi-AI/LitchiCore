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

from . import batch
from .rupture_mesh import FruitMesh

CHECK_EVERY = 12  # recorded frames between peak load samples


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
    soft_contacts_per_world: int = 524288  # active records only, all mesh queries are retained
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
def drive_bodies(base: wp.array[int], clock: wp.array[float], fps: float, dt: float,
                 poses: wp.array3d[wp.transform], plan: wp.array[int],
                 q0: wp.array(dtype=wp.transform), q1: wp.array(dtype=wp.transform),
                 qd0: wp.array(dtype=wp.spatial_vector), qd1: wp.array(dtype=wp.spatial_vector)):
    """The hands' collision meshes at the start and the end of the substep, with the velocity between them."""
    lane, part = wp.tid()
    world = wp.min(base[0] + lane, clock.shape[0] - 1)
    b = lane * poses.shape[2] + part
    path = poses[plan[world]]
    last = float(poses.shape[1] - 1)
    a = _pose_at(path, part, wp.clamp(clock[world] * fps, 0.0, last))
    c = _pose_at(path, part, wp.clamp((clock[world] + dt) * fps, 0.0, last))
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
def cohesive_ties(base: wp.array[int], pairs: wp.array[int], rest: wp.array[float], q: wp.array2d[wp.vec3],
                  ke: wp.array[float], kd: wp.array[float], d0: wp.array[float], df: wp.array[float],
                  clock: wp.array[float], opening: wp.array2d[float], damage: wp.array2d[float],
                  broke: wp.array2d[float], stiffness: wp.array[float], damping: wp.array[float],
                  free_columns: int, shear: float):
    """Use the first copy's local topology and material for every independent history."""
    lane, k = wp.tid()
    world = base[0] + lane
    if world >= clock.shape[0]:
        return
    if k < 2 * free_columns:
        separation = _opening(k, pairs, q[lane], free_columns, shear)
    else:
        separation = wp.length(q[lane, pairs[2 * k]] - q[lane, pairs[2 * k + 1]]) - rest[k]
    gap = wp.max(opening[world, k], separation)
    opening[world, k] = gap
    old = damage[world, k]
    d = old
    if gap > d0[k]:
        d = wp.max(old, wp.min(df[k] * (gap - d0[k]) / (gap * (df[k] - d0[k])), 1.0))
    if d >= 1.0 and old < 1.0:
        broke[world, k] = clock[world]
    damage[world, k] = d
    i = lane * damage.shape[1] + k
    stiffness[i] = (1.0 - d) * ke[k]
    damping[i] = (1.0 - d) * kd[k]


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
                   depth: wp.array(dtype=float), base: wp.array[int], bodies: int,
                   load: wp.array[wp.vec3d], overlap: wp.array[float]):
    """Each soft contact's force on the fruit, its point on the hand and its overlap (skin included), as the solver
    evaluates it; ``body`` is -1 where it pushes nothing. Its records are nodes, edges and faces of the fruit."""
    k = wp.tid()
    if body:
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
        b = shape_body[shape[k]]
        penetration = r + margin[shape[k]] - wp.dot(normal[k], p - x)
        if body:
            if b < bodies:  # recording is restricted to world zero
                body[k] = b
                point[k] = x
                force[k] = f
                depth[k] = penetration
        else:
            i = base[0] * bodies + b
            if i < load.shape[0]:
                wp.atomic_add(load, i, wp.vec3d(f))
                wp.atomic_max(overlap, i, penetration)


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
    """Fruit and hand collisions for independent worlds in the same fruit frame.

    Each solid supplies its name, vertices and faces. Body poses (xyz, xyzw)
    have shape (frames, bodies, 7), optionally prefixed by a plan dimension.
    Each entry of ``plan`` selects one pose sequence for a world.
    """

    def __init__(self, mesh: FruitMesh, solids, poses, parameters: Parameters, device=None, *,
                 plan=None, worlds_per_batch=16):
        import newton
        from litchisim.engine.backend.custom.thin_film_vbd.adaptive import AdaptiveVBD

        started = time.perf_counter()
        self.mesh, self.p = mesh, parameters
        p, dev = parameters, wp.get_device(device)
        if not dev.is_cuda:
            raise ValueError("the lychee squeeze requires a CUDA device")
        if type(worlds_per_batch) is not int or worlds_per_batch < 1:
            raise ValueError("worlds_per_batch must be a positive integer")
        if type(p.soft_contacts_per_world) is not int or p.soft_contacts_per_world < 1:
            raise ValueError("soft_contacts_per_world must be a positive integer")
        if p.substeps < 1 or p.fps <= 0.0:
            raise ValueError("positive substeps and fps are required")
        poses = np.asarray(poses, np.float32)
        if poses.ndim == 3:
            poses = poses[None]
        plan = np.asarray([0] if plan is None else plan, np.int32)
        if (poses.ndim != 4 or poses.shape[1] < 2 or poses.shape[2:] != (len(solids), 7)
                or plan.ndim != 1 or not len(plan) or np.any((plan < 0) | (plan >= len(poses)))):
            raise ValueError("expected a valid hand pose sequence index for every world")
        self.num_envs = n = len(plan)
        self.particles = len(mesh.rind) + len(mesh.flesh)
        self.bodies = len(solids)
        # Newton partitions each particle-mesh query across 32 lanes.
        limit = np.iinfo(np.int32).max // (32 * self.particles * self.bodies)
        self.width = width = min(n, worlds_per_batch, limit)
        if not width:
            raise ValueError("one fruit exceeds Newton's mesh query index range")
        self.groups = (n + width - 1) // width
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
        initial = poses[plan[0], 0]
        for k, (name, vertices, faces) in enumerate(solids):
            body = builder.add_body(xform=wp.transform(wp.vec3(*initial[k, :3]), wp.quat(*initial[k, 3:])),
                                    mass=0.0, is_kinematic=True, label=name)
            solid = newton.Mesh(np.asarray(vertices, np.float32), np.asarray(faces, np.int32).ravel())
            solid.build_sdf(device=dev, max_resolution=p.sdf_resolution)
            builder.add_shape_mesh(body, mesh=solid, cfg=finger, label=name)
        _colour(builder)
        builder.body_color_groups = [np.arange(self.bodies, dtype=np.int32)]
        if width > 1:
            group = newton.ModelBuilder()
            group.replicate(builder, width)
            builder = group
        self.model = model = builder.finalize(device=dev)
        if width > 1:
            for ids, stride in ((model.particle_world, self.particles), (model.body_world, self.bodies),
                                (model.shape_world, self.bodies)):
                if not np.array_equal(ids.numpy(), np.repeat(np.arange(width), stride)):
                    raise RuntimeError("Newton did not preserve contiguous lychee worlds")
        model.soft_contact_ke, model.soft_contact_kd, model.soft_contact_mu = p.contact_ke, p.contact_kd, p.wet_friction
        self._poses = wp.array(poses, dtype=wp.transform, device=dev)
        self._plan = wp.array(plan, dtype=int, device=dev)
        d0, df = (peak / ke).astype(np.float32), (2.0 * energy / peak).astype(np.float32)
        if np.any(df <= d0):
            raise ValueError("a tie breaks before its softening starts: raise its energy or its stiffness")
        self._ke, self._kd, self._d0, self._df = (
            wp.array(x, dtype=float, device=dev) for x in (ke, kd, d0, df))
        self.opening, self.damage, self.broke = (
            wp.empty((n, self.ties), dtype=float, device=dev) for _ in range(3))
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
        # No rigid-rigid pairs exist between the externally posed kinematic
        # bodies. Only emitted contacts need storage; keep every mesh query.
        self.pipeline = newton.CollisionPipeline(
            model, soft_contact_gap=5.0e-4, enable_rigid_soft_full_surface_contact=True,
            broad_phase="explicit", shape_pairs_filtered=wp.empty(0, dtype=wp.vec2i, device=dev),
            rigid_contact_max=0, include_static_kinematic_pairs=False,
            soft_contact_max=width * p.soft_contacts_per_world)
        self.contacts = self.pipeline.contacts()
        # Newton initially estimates particle-body material storage from
        # particle queries alone. Reserve any extra mesh records before capture.
        if self.contacts.soft_contact_max > len(self.solver.body_particle_contact_material_ke):
            self.solver._init_body_particle_contact_state(self.contacts.soft_contact_max)
        self._readback = None
        self.state = [model.state(), model.state()]
        self.control = model.control()
        self._base = wp.zeros(1, dtype=int, device=dev)
        self.clock = wp.zeros(n, dtype=float, device=dev)
        self.frames = wp.zeros(n, dtype=int, device=dev)
        self.overflow = wp.zeros(n, dtype=int, device=dev)
        self._keep = wp.ones(width, dtype=float, device=dev)
        # Match the original double-precision ramp calculation, including
        # the final full-weight frame. This table is shared across episodes.
        t = np.arange(max(2, int((p.weightless_s + p.gravity_ramp_s) * p.fps) + 3)) / p.fps
        ramp = np.clip((t - p.weightless_s) / max(p.gravity_ramp_s, 1.0e-9), 0.0, 1.0)
        gravity = np.asarray(p.gravity_m_s2, np.float32) * ramp[:, None]
        self._ramp = wp.array(np.c_[gravity, np.where(ramp >= 1.0, 1.0, 0.9)], dtype=wp.vec4, device=dev)
        self.load = wp.zeros(n * self.bodies, dtype=wp.vec3d, device=dev)
        self.overlap = wp.zeros(n * self.bodies, dtype=float, device=dev)
        self.peak = wp.zeros(n, dtype=wp.vec2d, device=dev)
        # With a single group and paired substeps, the same state buffer
        # starts and ends each graph. Alias it instead of keeping a second copy.
        self._staged = self.groups > 1 or p.substeps % 2 != 0
        shape = (n, self.particles)
        if self._staged:
            self.q, self.qd, self.prev = (wp.empty(shape, dtype=wp.vec3, device=dev) for _ in range(3))
        else:
            self.q = self.state[0].particle_q.reshape(shape)
            self.qd = self.state[0].particle_qd.reshape(shape)
            self.prev = self.solver.particle_vel_prev.reshape(shape)
        self.reset()
        # Capture before the first integrated step. Eager Newton validation
        # and shape-scale checks may otherwise copy flags to the host.
        with wp.ScopedCapture(device=dev) as capture:
            self._group_step()
        self._graph = capture.graph
        self.info = dict(worlds=n, worlds_per_batch=width, particles=self.particles, tets=model.tet_count // width,
                         triangles=model.tri_count // width, ties=self.ties, colours=len(model.particle_color_groups),
                         bodies=self.bodies, build_s=round(time.perf_counter() - started, 1))

    def _thickness(self):
        P = self.columns
        return float(np.linalg.norm(self.mesh.rind[:P] - self.mesh.rind[P:], axis=1).mean())

    def reset(self, world=None):
        """Restart one world or the entire batch before pre-roll, retaining the captured graph."""
        if world is not None and not 0 <= world < self.num_envs:
            raise IndexError("lychee world index out of range")
        lo, hi = (0, self.num_envs) if world is None else (world, world + 1)
        if lo == 0:
            self.frame = 0
            self.contacts.clear()
        self._base.zero_()
        q = self.q[lo:hi]
        wp.launch(batch.reset_particles, dim=q.shape, inputs=[self.model.particle_q, q], device=self.device)
        for a in (self.clock, self.frames, self.qd, self.prev, self.opening, self.damage, self.overflow, self.peak):
            a[lo:hi].zero_()
        for a in (self.load, self.overlap):
            a[lo * self.bodies:hi * self.bodies].zero_()
        self.broke[lo:hi].fill_(-1.0)
        if world is None:
            self.solver.particle_vel_prev.zero_()
            for state in self.state:
                self.solver.reset(state)
                wp.copy(state.body_q, self.model.body_q)
                state.body_qd.zero_()
                state.clear_forces()
        # Staged groups reload particle and adaptive velocity scratch on
        # entry. The kinematic hands have no persistent rigid contact state.
        self._restore_springs()

    def _restore_springs(self):
        wp.launch(batch.restore_springs, dim=(self.width, self.ties),
                  inputs=[self._base, self.damage, self._ke, self._kd, self.model.spring_stiffness,
                          self.model.spring_damping], device=self.device)

    def _particles(self, load):
        if not self._staged:
            return
        state = self.state[0]
        wp.launch(batch.copy_particles, dim=(self.width, self.particles),
                  inputs=[self._base, load, self.q, self.qd, self.prev, state.particle_q, state.particle_qd,
                          self.solver.particle_vel_prev], device=self.device)

    def _drive(self, start, end):
        wp.launch(drive_bodies, dim=(self.width, self.bodies),
                  inputs=[self._base, self.clock, self.p.fps, self.dt, self._poses, self._plan,
                          start.body_q, end.body_q, start.body_qd, end.body_qd], device=self.device)

    def _group_step(self):
        p, state, dev = self.p, self.state, self.device
        if self.groups > 1:
            wp.launch(batch.previous_group, dim=1, inputs=[self._base, self.width, self.groups], device=dev)
            self._restore_springs()
        self._particles(load=True)
        wp.launch(batch.start_frame, dim=(self.width, self.bodies),
                  inputs=[self._base, self.frames, self._ramp, self.model.gravity, self._keep,
                          self.bodies, self.load, self.overlap], device=dev)
        self.solver.trimesh_collision_detector.resize_flags.zero_()
        self.solver.rebuild_bvh(state[0])
        for _ in range(p.substeps):
            state[0].clear_forces()
            self._drive(state[0], state[1])
            self.pipeline.collide(state[0], self.contacts)
            self.solver.step(state[0], state[1], self.control, self.contacts, self.dt)
            wp.launch(cohesive_ties, dim=(self.width, self.ties),
                      inputs=[self._base, self.model.spring_indices, self.model.spring_rest_length,
                              state[1].particle_q.reshape((self.width, self.particles)), self._ke, self._kd,
                              self._d0, self._df, self.clock, self.opening, self.damage, self.broke,
                              self.model.spring_stiffness, self.model.spring_damping, self.free_columns,
                              p.shear_weight], device=dev)
            wp.launch(batch.calm, dim=self.model.particle_count,
                      inputs=[state[1].particle_qd, self._keep, self.particles], device=dev)
            wp.launch(batch.tick, dim=self.width,
                      inputs=[self._base, self.clock, self.dt, self.contacts.soft_contact_count,
                              self.contacts.soft_contact_max, self.solver.trimesh_collision_detector.resize_flags,
                              self.overflow], device=dev)
            state[0], state[1] = state[1], state[0]
        self._particles(load=False)
        self._evaluate_contacts()
        wp.launch(batch.finish_frame, dim=self.width,
                  inputs=[self._base, self.frames, CHECK_EVERY, self.bodies, self.load, self.overlap, self.peak],
                  device=dev)

    def step(self):
        """One recorded frame, including the weight ramp and contact diagnostics."""
        for _ in range(self.groups):
            wp.capture_launch(self._graph)
        self.frame += 1

    def positions(self, world=0) -> np.ndarray:
        """Observe one fruit's outer nodes, inner nodes, then flesh nodes."""
        return self.q[world].numpy()

    def loads(self, world=0):
        """Per-body resultant force magnitude (N) and deepest overlap (m), including the finger skin."""
        total = self.load.reshape((self.num_envs, self.bodies))[world].numpy()
        deepest = self.overlap.reshape((self.num_envs, self.bodies))[world].numpy()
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
        if self.num_envs != 1:
            raise ValueError("offline contact reconstruction needs a single-world solver")
        p, state, dev = self.p, self.state, self.device
        state[0].particle_q.assign(np.asarray(q, np.float32))
        state[1].particle_q.assign(np.asarray(q - (q - q_before) / p.substeps, np.float32))
        ticks = frame * p.substeps - 1                                  # all substeps before the frame's last
        self.clock.fill_(float(np.full(ticks, self.dt, np.float32).cumsum(dtype=np.float32)[-1]) if ticks else 0.0)
        self._drive(state[1], state[0])
        self.pipeline.collide(state[1], self.contacts)
        law = [wp.full(self.contacts.soft_contact_max, value, dtype=float, device=dev)
               for value in (p.contact_ke, p.contact_kd, p.finger_friction)]
        return self._contacts(state[1].particle_q, *law)[:3]

    def _evaluate_contacts(self, q_prev=None, ke=None, kd=None, mu=None, records=None):
        """Body, point, force and overlap of every contact pushing the fruit, by the solver's arrays unless given."""
        c, s, state = self.contacts, self.solver, self.state
        if q_prev is None:
            q_prev, ke = s.particle_q_prev, s.body_particle_contact_material_ke
            kd, mu = s.body_particle_contact_material_kd, s.body_particle_contact_material_mu
        body, point, force, depth = records or (None,) * 4
        # after the swap state[0] holds the substep's end and state[1] its start
        wp.launch(contact_forces, dim=c.soft_contact_max,
                  inputs=[self.dt, state[0].particle_q, q_prev, self.model.particle_radius,
                          float(s.friction_epsilon), s.rigid_soft_contact_use_log_barrier, c.soft_contact_count,
                          c.soft_contact_indices, c.soft_contact_barycentric, ke, kd, mu, self.model.shape_body,
                          state[0].body_q, state[1].body_q, state[0].body_qd, self.model.body_com, c.soft_contact_shape,
                          c.soft_contact_body_pos, c.soft_contact_body_vel, c.soft_contact_normal, self.model.shape_margin,
                          _make_soft_contact_filter_data(self.model, c, state[0].particle_q, state[0].body_q)],
                  outputs=[body, point, force, depth, self._base, self.bodies, self.load, self.overlap],
                  device=self.device)

    def _contacts(self, *args):
        """Observation boundary for world zero's complete tactile record."""
        c = self.contacts
        if self._readback is None:
            self._readback = tuple(wp.empty(c.soft_contact_max, dtype=t, device=self.device)
                                   for t in (int, wp.vec3, wp.vec3, float))
        self._evaluate_contacts(*args, records=self._readback)
        body, point, force, depth = self._readback
        used = min(int(c.soft_contact_count.numpy()[0]), c.soft_contact_max)
        if used == 0:
            return (np.empty(0, np.int32), np.empty((0, 3), np.float32),
                    np.empty((0, 3), np.float32), np.empty(0, np.float32))
        b = body[:used].numpy()
        keep = b >= 0
        return b[keep], point[:used].numpy()[keep], force[:used].numpy()[keep], depth[:used].numpy()[keep]
