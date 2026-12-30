# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""VBD cloth with implicit-MPM fill and two-way lagged proxy coupling.

Uses Newton 1.7's experimental coupling API, following
newton/examples/multiphysics/example_vbd_mpm_coupled_solver.py (Apache-2.0,
Copyright 2026 The Newton Developers). The bag collider faces point inward:
the open container interior is the admissible side of its signed distance.
Native MPM grid contact supplies collider impulses through SolverCoupledProxy.
No post-step particle projection, extra velocity-correction feedback, artificial
lid or geometric containment clamp is added.
"""
from dataclasses import dataclass

import newton
import numpy as np
import warp as wp
from newton.solvers import SolverImplicitMPM
from newton.solvers.experimental.coupled import SolverCoupledProxy

from litchisim.engine.backend.custom.device import cuda_device
from .support import SuspendedGrip
from litchisim.engine.backend.custom.moving_boundary import _restore_pin_history
from .geometry import BagGeometry
from .inlet import Inlet
from .physics import PhysicsSnapshot, PhysicsSpec, add_rim_reinforcement, refine_spring_coloring


@wp.kernel
def _material_orientations(ids: wp.array(dtype=wp.int32),
                           frames: wp.array(dtype=wp.mat33),
                           rotations: wp.array(dtype=wp.quat)):
    k = wp.tid()
    u, stretch, v = wp.svd3(frames[ids[k]])
    rotation = u * wp.transpose(v)
    if wp.determinant(rotation) < 0.0:
        u[0, 2] = -u[0, 2]
        u[1, 2] = -u[1, 2]
        u[2, 2] = -u[2, 2]
        rotation = u * wp.transpose(v)
    rotations[k] = wp.normalize(wp.quat_from_matrix(rotation))


@wp.kernel(enable_backward=False)
def _friction_pins(ids: wp.array(dtype=int), side: wp.array(dtype=int), released: wp.array(dtype=int),
                   material: wp.array(dtype=float), mass: wp.array(dtype=float), inverse: wp.array(dtype=float),
                   cloth_mass: wp.array(dtype=float), cloth_inverse: wp.array(dtype=float),
                   proxy_mass: wp.array(dtype=float), proxy_inverse: wp.array(dtype=float), scale: float,
                   q: wp.array(dtype=wp.vec3), v: wp.array(dtype=wp.vec3),
                   position: wp.array(dtype=wp.vec3), velocity: wp.array(dtype=wp.vec3),
                   previous: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    p = ids[i]
    previous[i] = q[p]
    if released[side[i]] == 0:
        q[p] = position[i]
        v[p] = velocity[i]
    else:
        # Parent and VBD view can have different mass overrides.
        mass[p] = material[i]
        inverse[p] = 1.0 / material[i]
        cloth_mass[p] = material[i]
        cloth_inverse[p] = 1.0 / material[i]
        proxy_mass[p] = scale * material[i]
        proxy_inverse[p] = 1.0 / proxy_mass[p]


class _HistoryCoupledProxy(SolverCoupledProxy):
    """Transfer MPM history omitted by Newton 1.7 core-state copies.

    Proxy iterations restart the same interval using parent input history.
    Only the final iterate is committed to the parent output. This demo
    requires the full-domain identity particle view checked at construction.
    """

    _history_fields = ('particle_elastic_strain', 'particle_Jp',
                       'particle_qd_grad', 'particle_stress', 'particle_transform')

    @classmethod
    def _copy_mpm_history(cls, source, destination):
        for name in cls._history_fields:
            wp.copy(getattr(destination.mpm, name), getattr(source.mpm, name))

    def _distribute_state(self, state_in, *, dt=0.0, iteration_restart=False):
        self._material_frame_dt = dt
        super()._distribute_state(state_in, dt=dt, iteration_restart=iteration_restart)
        self._copy_mpm_history(state_in, self._entries['mpm'].state_0)

    def _reconcile_state(self, state_out):
        # Advect the render frame once, from the accepted final material step.
        # This native display field does not add rigid-grain rolling mechanics.
        entry = self._entries['mpm']
        self.solver('mpm').update_particle_frames(
            entry.state_0, entry.state_1, self._material_frame_dt)
        super()._reconcile_state(state_out)
        self._copy_mpm_history(self._entries['mpm'].state_1, state_out)


class _MovingGripVBD17(newton.solvers.SolverVBD):
    """Preserve the old grip damping anchor with Newton 1.7's init signature."""

    def __init__(self, *args, pin_ids, pin_history, contact_iterations=0,
                 use_capture=False, **kwargs):
        super().__init__(*args, **kwargs)
        self._grip_ids, self._grip_history = pin_ids, pin_history
        self._capture_iterations=bool(use_capture) and self.device.is_cuda
        if self._capture_iterations and (self.model.body_count or self.model.joint_count):
            raise ValueError('captured bag-cloth iterations require a particle-only view')
        self._iteration_graphs={}
        if self.particle_enable_self_contact and contact_iterations:
            slot = self.CollisionSlot.SOFT_SELF_CONTACT
            self.set_collision_frequency(
                collision_frequency={slot: contact_iterations},
                collision_frequency_type={slot: self.CollisionFrequencyType.ITERATIONS})

    @staticmethod
    def _array_bindings(value):
        if value is None:
            return ()
        return tuple((name, int(array.ptr), tuple(array.shape))
                     for name,array in sorted(vars(value).items())
                     if isinstance(array,wp.array))

    def step(self, state_in, state_out, control, contacts, dt, *, observables=None):
        if not self._capture_iterations:
            return super().step(state_in,state_out,control,contacts,dt,observables=observables)
        # Standalone cloth capture is used only without outer coupling capture.
        key=(float(dt),bool(self._update_rigid_history),
             *(self._array_bindings(value) for value in
               (self.model,state_in,state_out,control,contacts,observables,
                getattr(observables,'contact_f',None))))
        if key not in self._iteration_graphs:
            # A real first step prepares lazy buffers without hidden advance.
            super().step(state_in,state_out,control,contacts,dt,observables=observables)
            self._iteration_graphs[key]=None
            return
        graph=self._iteration_graphs[key]
        if graph is None:
            with wp.ScopedCapture(device=self.device) as capture:
                super().step(state_in,state_out,control,contacts,dt,observables=observables)
            graph=capture.graph
            self._iteration_graphs[key]=graph
        wp.capture_launch(graph)

    def _initialize_particles(self, state_in, state_out, contacts, dt):
        super()._initialize_particles(state_in, state_out, contacts, dt)
        if len(self._grip_ids):
            wp.launch(_restore_pin_history, dim=len(self._grip_ids),
                inputs=[self._grip_history, self._grip_ids, self.particle_q_prev], device=self.device)


@dataclass(frozen=True)
class CouplingSpec:
    vbd_cuda_graphs: bool = False
    capture_coupled_step: bool = False
    voxel_size_m: float = .008
    mpm_iterations: int = 60
    proxy_iterations: int = 3
    proxy_mode: str = 'lagged'
    # Broad-phase slack; the physical cloth contact distance stays unchanged.
    vbd_detection_gap_m: float = .004
    vbd_collision_iterations: int = 16
    # Thin cloth vertices are much lighter than the fill's material volumes.
    proxy_mass_scale: float = 100.
    proxy_relaxation: float = .2
    grain_wall_friction: float = .3
    collider_margin_m: float = .006
    young_modulus_pa: float = 1.0e5
    poisson_ratio: float = .3
    max_active_cell_count: int = 32768
    collider_basis: str = 'S2'
    grain_wall_projection: bool = False
    grain_wall_radius_m: float = .0034
    grain_contact_radius_m: float = .0027
    grain_contact_ke_n_m: float = 0.
    grain_contact_kd_n_s_m: float = .01
    grain_contact_substeps: int = 4

    def __post_init__(self):
        positive = ('voxel_size_m', 'proxy_mass_scale', 'young_modulus_pa', 'vbd_detection_gap_m', 'grain_contact_radius_m', 'grain_wall_radius_m')
        integers = ('mpm_iterations', 'proxy_iterations', 'max_active_cell_count', 'grain_contact_substeps')
        if (type(self.vbd_collision_iterations) is not int or self.vbd_collision_iterations < 0
                or self.proxy_mode not in ('lagged', 'staggered')
                or type(self.grain_wall_projection) is not bool
                or type(self.vbd_cuda_graphs) is not bool
                or type(self.capture_coupled_step) is not bool
                or (self.grain_wall_projection and self.grain_wall_radius_m > self.collider_margin_m)
                or self.collider_basis not in ('S2', 'Q1', 'pic8', 'pic27')
                or any(not np.isfinite(getattr(self, k)) or getattr(self, k) <= 0 for k in positive)
                or any(type(getattr(self, k)) is not int or getattr(self, k) < 1 for k in integers)
                or not np.isfinite(self.grain_wall_friction) or self.grain_wall_friction < 0
                or not np.isfinite(self.collider_margin_m) or self.collider_margin_m < 0
                or not np.isfinite([self.grain_contact_ke_n_m, self.grain_contact_kd_n_s_m]).all()
                or min(self.grain_contact_ke_n_m, self.grain_contact_kd_n_s_m) < 0
                or not 0 < self.proxy_relaxation <= 1
                or not -1 < self.poisson_ratio < .5):
            raise ValueError('invalid MPM material, grid, or proxy coupling parameters')


def require_granular_bag_runtime():
    """Verify the locked Newton 1.9+ / Warp 1.19+ coupled MPM+VBD contracts."""
    newton_version = tuple(int(part) for part in newton.__version__.split('.')[:2])
    warp_version = tuple(int(part) for part in wp.__version__.split('.')[:2])
    if newton_version < (1, 9) or warp_version < (1, 19):
        raise RuntimeError(
            f'granular-bag MPM+VBD requires Newton >= 1.9 / Warp >= 1.19 '
            f'(got Newton {newton.__version__}, Warp {wp.__version__})'
        )
    if not (hasattr(SolverCoupledProxy, '_distribute_state')
            and hasattr(SolverCoupledProxy, '_reconcile_state')
            and hasattr(newton.solvers.SolverVBD, '_initialize_particles')):
        raise RuntimeError('granular-bag MPM+VBD private coupled/VBD hooks are missing')


class MPMVBDBagSystem:
    """MPM fill and dynamic cloth with prescribed grip and emission inputs.

    Each emitted point represents a cuboid material volume, not a rigid bean.
    Snapshot quaternions follow the polar rotation of native material frames;
    they are display orientations, not independent rigid-grain dynamics.
    The inlet updates existing material masks in place. Captured steps
    retain both state buffers and the fixed-capacity sparse grid.
    """

    def __init__(self, geometry: BagGeometry, spec: PhysicsSpec, coupling: CouplingSpec, *, device: str):
        require_granular_bag_runtime()

        self.geometry, self.spec, self.coupling = geometry, spec, coupling
        self.dt, self.device, self.steps = spec.dt_s, cuda_device(device), 0
        self.pins = geometry.pins
        points = np.asarray(geometry.rest_vertices_world_m, dtype=np.float32)
        self.cloth_count = len(points)
        builder = newton.ModelBuilder(gravity=spec.gravity)
        SolverImplicitMPM.register_custom_attributes(builder)
        builder.add_cloth_mesh(pos=wp.vec3(), rot=wp.quat_identity(), scale=1., vel=wp.vec3(),
            vertices=points.tolist(), indices=geometry.triangles.ravel().tolist(),
            density=spec.cloth_density_kg_m2, tri_ke=spec.tri_ke, tri_ka=spec.tri_ka,
            tri_kd=spec.tri_kd, edge_ke=spec.edge_ke, edge_kd=spec.edge_kd,
            particle_radius=spec.thickness_m/2, label='ClothBag')
        hem = points[:, 2] >= points[:, 2].max()-spec.rim_width_m
        for i, indices in enumerate(builder.edge_indices):
            if min(indices) >= 0 and hem[indices].all():
                ke, kd = builder.edge_bending_properties[i]
                builder.edge_bending_properties[i] = (ke*spec.rim_bending_multiplier, kd)
        for i in np.flatnonzero(hem):
            builder.particle_mass[int(i)] *= spec.rim_density_multiplier
        weights = np.asarray(builder.particle_mass)
        patch = [geometry.grip_left_vertex_ids, geometry.grip_right_vertex_ids]
        self._pin_side = wp.array(np.repeat([0, 1], list(map(len, patch))), dtype=int, device=self.device)
        self._material_mass = wp.array(weights[self.pins], dtype=float, device=self.device)
        for i in self.pins:
            builder.particle_mass[int(i)] = 0.

        add_rim_reinforcement(builder, geometry, spec)

        # Park inactive points close to the emitter, not in a distant grid region.
        parking = np.tile((0., 0., float(points[:, 2].max()+.04)), (spec.grain_count, 1))
        self.material_ids = np.arange(self.cloth_count, self.cloth_count+spec.grain_count, dtype=np.int32)
        mass = (2*spec.radius_m)**3 * spec.grain_density_kg_m3
        builder.add_particles(pos=parking.tolist(), vel=np.zeros_like(parking).tolist(),
            mass=[mass]*spec.grain_count, radius=[spec.radius_m]*spec.grain_count,
            custom_attributes={
                'mpm:young_modulus': [coupling.young_modulus_pa]*spec.grain_count,
                'mpm:poisson_ratio': [coupling.poisson_ratio]*spec.grain_count,
                'mpm:friction': [spec.grain_friction]*spec.grain_count,
                # Perfect plasticity: Jp does not enter the yield law when
                # hardening is zero. Disable its unused exponential history
                # accumulation to avoid overflow in freely dilating material.
                'mpm:hardening': [0.]*spec.grain_count,
                'mpm:hardening_rate': [0.]*spec.grain_count,
                'mpm:softening_rate': [0.]*spec.grain_count,
                'mpm:yield_stress': [0.]*spec.grain_count,
                'mpm:tensile_yield_ratio': [0.]*spec.grain_count,
            })
        if spec.ground:
            builder.add_ground_plane(cfg=newton.ModelBuilder.ShapeConfig(
                ke=spec.contact_ke, kd=spec.contact_kd, mu=spec.cloth_friction))
        # Include bending dependencies; isolated MPM points need no balancing.
        builder.color(include_bending=True, balance_colors=False)
        refine_spring_coloring(builder)
        self.model = builder.finalize(device=self.device)
        self.grip = SuspendedGrip(weights, len(patch[0]), spec, self.device)
        self.model.soft_contact_ke = spec.contact_ke
        self.model.soft_contact_kd = spec.contact_kd
        self.model.soft_contact_mu = spec.cloth_friction
        self._pin_ids = wp.array(self.pins, dtype=wp.int32, device=self.device)
        self._pin_positions = wp.array(points[self.pins], dtype=wp.vec3, device=self.device)
        self._pin_velocities = wp.zeros(len(self.pins), dtype=wp.vec3, device=self.device)
        self._pin_history = wp.clone(self._pin_positions)
        mpm_config = SolverImplicitMPM.Config()
        mpm_config.voxel_size = coupling.voxel_size_m
        # Rebuild around active fill; inactive parking points must not size the grid.
        mpm_config.grid_type = 'sparse'
        mpm_config.grid_padding = 0
        mpm_config.max_active_cell_count = coupling.max_active_cell_count
        mpm_config.max_iterations = coupling.mpm_iterations
        mpm_config.critical_fraction = 0.
        mpm_config.strain_basis = 'P0'
        mpm_config.collider_velocity_mode = 'forward'
        mpm_config.collider_basis = coupling.collider_basis

        self.solver = _HistoryCoupledProxy(self.model, entries=[
            SolverCoupledProxy.Entry(name='vbd', particles=list(range(self.cloth_count)),
                solver=lambda view: _MovingGripVBD17(view, iterations=spec.iterations,
                    pin_ids=self._pin_ids, pin_history=self._pin_history,
                    use_capture=coupling.vbd_cuda_graphs and not coupling.capture_coupled_step,
                    contact_iterations=coupling.vbd_collision_iterations,
                    particle_enable_self_contact=spec.self_contact,
                    particle_self_contact_margin=spec.thickness_m/2,
                    particle_self_contact_gap=coupling.vbd_detection_gap_m)),
            SolverCoupledProxy.Entry(name='mpm', particles=self.material_ids.tolist(),
                solver=lambda view: SolverImplicitMPM(view, config=mpm_config)),
        ], coupling=SolverCoupledProxy.Config(iterations=coupling.proxy_iterations, proxies=[
            SolverCoupledProxy.Proxy(source='vbd', destination='mpm',
                particles=list(range(self.cloth_count)),
                proxy_particles=list(range(self.cloth_count)),
                mass_scale=coupling.proxy_mass_scale, proxy_relaxation=coupling.proxy_relaxation,
                mode=coupling.proxy_mode),
        ]))
        self.mpm_solver = self.solver.solver('mpm')
        self.vbd_solver = self.solver.solver('vbd')
        # Keep native entry mappings explicit. Newton 1.7 preserves the parent
        # particle domain, but other entity domains can be compacted.
        self._render_material_ids = wp.array(self.material_ids, dtype=wp.int32, device=self.device)
        self._render_rotations = wp.zeros(spec.grain_count, dtype=wp.quat, device=self.device)
        self._mpm_local_ids = self.solver._entries['mpm'].particle_global_to_local.numpy()
        if not np.array_equal(self._mpm_local_ids, np.arange(self.model.particle_count)):
            raise RuntimeError('MPM history transfer requires a full-domain identity particle mapping')
        vbd_ids = self.solver._entries['vbd'].particle_local_to_global.numpy()
        if not np.array_equal(vbd_ids[:self.cloth_count], np.arange(self.cloth_count)):
            raise RuntimeError('VBD cloth view no longer preserves the bag vertex ordering')
        if spec.self_contact:
            # Newton 1.7 preserves the parent domain. All triangles and edges
            # belong to the cloth prefix. Keep the full state/adjacency buffers
            # but query only that prefix for vertex vs. triangle collisions.
            # This avoids storing a copy of every cloth face for every grain.
            from newton._src.solvers.coupled.model_view import ModelView

            detector = self.vbd_solver.trimesh_collision_detector
            cloth = ModelView(detector.model, "cloth_contact")
            cloth.particle_count = self.cloth_count
            detector.model = cloth
            detector.vertex_colliding_triangles_count.zero_()
            detector.vertex_colliding_triangles_min_dist.fill_(self.vbd_solver._self_contact_query_radius)
        collider_ids = self._mpm_local_ids[:self.cloth_count].tolist()
        self._collider_mesh = wp.Mesh(points=wp.array(points, dtype=wp.vec3, device=self.device),
            indices=wp.array(geometry.triangles[:, ::-1].copy().ravel(), dtype=wp.int32, device=self.device),
            velocities=wp.zeros(self.cloth_count, dtype=wp.vec3, device=self.device))
        meshes, particle_ids = [self._collider_mesh], [collider_ids]
        # Both bag distances are measured from grain centres. Newton 1.9
        # already subtracts the particle radius from the PIC contact SDF.
        radius = spec.radius_m if self.mpm_solver.collider_basis.startswith("pic") else 0.0
        margin = max(0.0, coupling.collider_margin_m - radius)
        body_ids, margins, friction = [None], [margin], [coupling.grain_wall_friction]
        if spec.ground:
            meshes.append(None)
            particle_ids.append(None)
            body_ids.append(-1)
            margins.append(0.)
            friction.append(spec.grain_friction)
        self.mpm_solver.setup_collider(collider_meshes=meshes, collider_body_ids=body_ids,
            collider_particle_ids=particle_ids, collider_margins=margins,
            collider_friction=friction,
            collider_projection_threshold=([margin + radius - coupling.grain_wall_radius_m]+[0.]*(len(meshes)-1)
                if coupling.grain_wall_projection else None),
            model=self.solver.view('mpm'))
        self.state_0, self.state_1 = self.model.state(), self.model.state()
        self.control = self.model.control()
        self.pipeline = newton.CollisionPipeline(self.model, soft_contact_max=spec.soft_contact_max)
        self.contacts = self.pipeline.contacts()
        self._birth_surface = wp.Mesh(points=wp.array(points, dtype=wp.vec3, device=self.device),
            indices=wp.array(geometry.triangles.ravel(), dtype=wp.int32, device=self.device))
        self.inlet = Inlet(self)
        self._solve_graphs = {}
        self.wall_projection = None
        if coupling.grain_wall_projection:
            from .wall_projection import MaterialWallProjection
            self.wall_projection = MaterialWallProjection(self.model, self.mpm_solver,
                self._collider_mesh, geometry.triangles[:, ::-1].copy(), self.material_ids,
                self.cloth_count, mass)
        self.grain_contacts = None
        if coupling.grain_contact_ke_n_m > 0:
            from .grain_contacts import GrainNormalContacts
            self.grain_contacts = GrainNormalContacts(self.material_ids, mass,
                coupling.grain_contact_radius_m, coupling.grain_contact_ke_n_m,
                coupling.grain_contact_kd_n_s_m, coupling.grain_contact_substeps,
                self.dt, self.device)

    @property
    def active(self):
        """Read the active rows at an explicit observation boundary."""
        return self.inlet.active.numpy().astype(bool)

    def set_grips(self, positions_world_m, velocities_m_s):
        if (np.shape(positions_world_m) != (len(self.pins), 3)
                or np.shape(velocities_m_s) != (len(self.pins), 3)
                or not np.isfinite(positions_world_m).all() or not np.isfinite(velocities_m_s).all()):
            raise ValueError('grip positions/velocities must match the fixed pin IDs')
        self._pin_positions.assign(np.asarray(positions_world_m, dtype=np.float32))
        self._pin_velocities.assign(np.asarray(velocities_m_s, dtype=np.float32))

    def _validate_births(self, ids, positions):
        ids, positions = np.asarray(ids), np.asarray(positions)
        if (ids.ndim != 1 or ids.dtype.kind not in 'iu' or len(np.unique(ids)) != len(ids)
                or np.any(ids < 0) or np.any(ids >= self.spec.grain_count)
                or positions.shape != (len(ids), 3) or not np.isfinite(positions).all()
                or self.active[ids].any()):
            raise ValueError('invalid pending material birth IDs or positions')
        return ids.astype(np.int32), positions

    def available_births(self, ids, positions_world_m):
        """Interactive query. The native scheduled run stays entirely on device."""
        ids, positions = self._validate_births(ids, positions_world_m)
        if not len(ids):
            return ids
        feed = self.inlet
        feed.choose(wp.array(ids, dtype=int, device=self.device),
                    wp.array(positions, dtype=wp.vec3, device=self.device),
                    wp.zeros(len(ids), dtype=int, device=self.device), 0)
        return ids[feed.rows.numpy()[:int(feed.count.numpy()[0])]]

    def emit(self, ids, positions_world_m, velocities_m_s):
        """Accept explicit external particle inputs outside scheduled stepping."""
        ids, positions = self._validate_births(ids, positions_world_m)
        if np.shape(velocities_m_s) != (len(ids), 3) or not np.isfinite(velocities_m_s).all():
            raise ValueError("invalid material birth velocities")
        if not len(ids):
            return
        n, dev = len(ids), self.device
        self.inlet.seed(wp.array(ids, dtype=int, device=dev),
                        wp.array(np.arange(n, dtype=np.int32), dtype=int, device=dev),
                        wp.full(1, n, dtype=int, device=dev),
                        wp.array(positions, dtype=wp.vec3, device=dev),
                        wp.array(velocities_m_s, dtype=wp.vec3, device=dev))

    def step(self, *, grip_normal_n=None):
        if grip_normal_n is not None:
            self.grip.set_force(grip_normal_n)
        if self.inlet.scheduled:
            self.inlet.drive(self.steps)
        # No material can be present before the first scheduled arrival.
        # Afterwards the native per-row flags guard every material interaction.
        material = not self.inlet.scheduled or self.steps >= self.inlet.first
        if self.coupling.capture_coupled_step:
            # Each parity binds a different native input and output. Capture
            # from the first step so Newton selects the compliance branch on
            # the device even before the first grain is admitted.
            key = self.steps % 2
            if key not in self._solve_graphs:
                with wp.ScopedCapture(device=self.device) as cap:
                    self._solve()
                self._solve_graphs[key] = cap.graph
            wp.capture_launch(self._solve_graphs[key])
        else:
            self._solve()
        if self.wall_projection is not None and material:
            self.wall_projection.project(self.state_1, self.dt)
            entry = self.solver._entries['mpm']
            self.mpm_solver.update_particle_frames(entry.state_0, self.state_1, self.dt)
            for name in self.solver._history_fields:
                wp.copy(getattr(entry.state_1.mpm, name), getattr(self.state_1.mpm, name))
        self.state_0, self.state_1 = self.state_1, self.state_0
        self.steps += 1

    def _solve(self):
        self.state_0.clear_forces()
        if self.wall_projection is not None:
            wp.copy(self.state_0.particle_f, self.wall_projection.reaction_forces)
        if len(self.pins):
            self.grip.check(self.state_0, self._pin_positions, self.feedback_force_array(), self.dt)
            cloth = self.vbd_solver.model
            wp.launch(_friction_pins, len(self.pins), device=self.device, inputs=[
                self._pin_ids, self._pin_side, self.grip.released, self._material_mass,
                self.model.particle_mass, self.model.particle_inv_mass, cloth.particle_mass,
                cloth.particle_inv_mass, self.mpm_solver.model.particle_mass,
                self.mpm_solver.model.particle_inv_mass, self.coupling.proxy_mass_scale,
                self.state_0.particle_q, self.state_0.particle_qd,
                self._pin_positions, self._pin_velocities, self._pin_history])
        self.pipeline.collide(self.state_0, self.contacts)
        self.solver.step(self.state_0, self.state_1, self.control, self.contacts, self.dt)
        # Only active points enter the tables. No host-side sparse grid
        # descriptor or special graph is needed for the first grain birth.
        if self.grain_contacts is not None:
            self.grain_contacts.integrate(self.state_0, self.state_1,
                self.model.particle_flags, int(newton.ParticleFlags.ACTIVE), self.dt)

    def snapshot(self):
        self.mpm_solver.check_sparse_grid_rebuild_status()
        q = self.state_0.particle_q.numpy()
        wp.launch(_material_orientations, dim=self.spec.grain_count,
            inputs=[self._render_material_ids, self.state_0.mpm.particle_transform,
                    self._render_rotations], device=self.device)
        quaternions = self._render_rotations.numpy()
        return PhysicsSnapshot(q[:self.cloth_count].copy(), q[self.material_ids].copy(),
            quaternions, self.active, self.steps*self.dt)

    def feedback_forces(self):
        """Last relaxed cloth-vertex feedback (N), for coupling diagnostics."""
        return self.feedback_force_array().numpy().copy()

    def feedback_force_array(self):
        """Native collider forces plus distinct projection velocity impulses/dt."""
        native = self.solver._proxy_particle_mappings[0].coupling_forces
        return self.wall_projection.feedback(native) if self.wall_projection is not None else native
