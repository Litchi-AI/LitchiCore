"""Real-mesh prescribed pouring fixture for parallel Newton 1.7 validation.

This isolates MPM cup/water evolution. It does not implement the canonical
demo's robot, XPBD drive, thermal transport or two-way rigid coupling.
"""
from __future__ import annotations

import math
import numpy as np
import warp as wp

from .scene import _make_cup_collision_mesh, _add_kinematic_cup, _emit_in_cup_local


@wp.kernel
def _prescribe_cups(
    clocks: wp.array(dtype=wp.int32), poses: wp.array(dtype=wp.transform),
    velocities: wp.array(dtype=wp.spatial_vector), source_ids: wp.array(dtype=wp.int32),
    origins: wp.array(dtype=wp.vec3), body_q: wp.array(dtype=wp.transform),
    body_qd: wp.array(dtype=wp.spatial_vector),
):
    env = wp.tid()
    index = wp.min(clocks[env] + 1, poses.shape[0] - 1)
    pose = poses[index]
    body = source_ids[env]
    body_q[body] = wp.transform(wp.transform_get_translation(pose) + origins[env], wp.transform_get_rotation(pose))
    body_qd[body] = velocities[index]


@wp.kernel
def _advance_clocks(clocks: wp.array(dtype=wp.int32)):
    env = wp.tid()
    clocks[env] += 1


@wp.kernel
def _accumulate_cup_impulses(
    impulse: wp.array(dtype=wp.vec3), point: wp.array(dtype=wp.vec3),
    collider_ids: wp.array(dtype=wp.int32), collider_bodies: wp.array(dtype=wp.int32),
    body_to_slot: wp.array(dtype=wp.int32), linear: wp.array(dtype=wp.vec3),
    angular: wp.array(dtype=wp.vec3), counts: wp.array(dtype=wp.int32),
):
    i = wp.tid()
    cid = collider_ids[i]
    if cid >= 0:
        body = collider_bodies[cid]
        if body >= 0:
            slot = body_to_slot[body]
            if slot >= 0:
                wp.atomic_add(linear, slot, impulse[i])
                wp.atomic_add(angular, slot, wp.cross(point[i], impulse[i]))
                wp.atomic_add(counts, slot, 1)


@wp.kernel
def _reset_coupling(
    mask: wp.array(dtype=wp.bool), linear: wp.array(dtype=wp.vec3),
    angular: wp.array(dtype=wp.vec3), counts: wp.array(dtype=wp.int32),
):
    slot = wp.tid()
    if mask[slot // 2]:
        linear[slot] = wp.vec3(0.0)
        angular[slot] = wp.vec3(0.0)
        counts[slot] = 0


@wp.func
def _inside_cup(point: wp.vec3, pose: wp.transform, height: float, bottom: float, rb: float, rt: float):
    local = wp.transform_point(wp.transform_inverse(pose), point)
    fraction = wp.clamp((local[2] - bottom) / (height - bottom), 0.0, 1.0)
    radius = rb + (rt - rb) * fraction
    return local[2] >= bottom and local[2] <= height and local[0]*local[0] + local[1]*local[1] <= radius*radius


@wp.kernel
def _pour_metrics(
    q: wp.array(dtype=wp.vec3), v: wp.array(dtype=wp.vec3), masses: wp.array(dtype=float),
    worlds: wp.array(dtype=wp.int32), body_q: wp.array(dtype=wp.transform),
    sources: wp.array(dtype=wp.int32), destinations: wp.array(dtype=wp.int32),
    height: float, bottom: float, rb: float, rt: float, metrics: wp.array2d(dtype=float),
    selected: wp.array(dtype=wp.bool),
):
    p = wp.tid()
    env = worlds[p]
    if selected.shape[0] > 0 and not selected[env]:
        return
    valid = wp.isfinite(q[p][0]) and wp.isfinite(q[p][1]) and wp.isfinite(q[p][2]) and wp.isfinite(v[p][0]) and wp.isfinite(v[p][1]) and wp.isfinite(v[p][2])
    if not valid:
        wp.atomic_add(metrics, env, 4, 1.0)
    source = _inside_cup(q[p], body_q[sources[env]], height, bottom, rb, rt)
    destination = _inside_cup(q[p], body_q[destinations[env]], height, bottom, rb, rt)
    if source:
        wp.atomic_add(metrics, env, 0, 1.0)
    if destination:
        wp.atomic_add(metrics, env, 1, 1.0)
    if not source and not destination:
        wp.atomic_add(metrics, env, 2, 1.0)
    wp.atomic_add(metrics, env, 3, masses[p])


@wp.kernel
def _reset_particles(
    q: wp.array(dtype=wp.vec3), v: wp.array(dtype=wp.vec3), forces: wp.array(dtype=wp.vec3),
    initial: wp.array(dtype=wp.vec3), worlds: wp.array(dtype=wp.int32), mask: wp.array(dtype=wp.bool),
    flags: wp.array(dtype=wp.int32), initial_flags: wp.array(dtype=wp.int32),
):
    p = wp.tid()
    if mask[worlds[p]]:
        q[p] = initial[p]
        v[p] = wp.vec3(0.0)
        forces[p] = wp.vec3(0.0)
        flags[p] = initial_flags[p]


@wp.kernel
def _reset_material(values: wp.array(dtype=float), initial: wp.array(dtype=float),
                    worlds: wp.array(dtype=wp.int32), mask: wp.array(dtype=wp.bool)):
    p = wp.tid()
    if mask[worlds[p]]:
        values[p] = initial[p]


@wp.kernel
def _clear_selected_metrics(values: wp.array2d(dtype=float), mask: wp.array(dtype=wp.bool)):
    env = wp.tid()
    if mask[env]:
        for column in range(5):
            values[env,column] = 0.0


@wp.kernel
def _reset_cups(
    q: wp.array(dtype=wp.transform), v: wp.array(dtype=wp.spatial_vector),
    forces: wp.array(dtype=wp.spatial_vector), initial: wp.array(dtype=wp.transform),
    worlds: wp.array(dtype=wp.int32), mask: wp.array(dtype=wp.bool), clocks: wp.array(dtype=wp.int32),
):
    b = wp.tid()
    world = worlds[b]
    if world >= 0 and mask[world]:
        q[b] = initial[b]
        v[b] = wp.spatial_vector(wp.vec3(0.0), wp.vec3(0.0))
        forces[b] = wp.spatial_vector(wp.vec3(0.0), wp.vec3(0.0))


@wp.kernel
def _reset_clocks(clocks: wp.array(dtype=wp.int32), mask: wp.array(dtype=wp.bool)):
    env = wp.tid()
    if mask[env]:
        clocks[env] = 0


class BatchedPourBackend:
    """Independent real cup meshes with a fixed four-second pouring episode.

    Native reference and parallel execution use this identical model,
    materials, trajectory table, native substeps, projection and evaluator.
    """

    def __init__(self, *, num_envs: int, device: str, use_cuda_graph: bool = False,
                 dt: float = 1.0/60.0, substeps: int = 10, duration: float = 4.0,
                 sparse_capacity: dict[str, int] | None = None, world_layout: str = "spaced"):
        import newton
        from newton.solvers import SolverImplicitMPM
        from litchisim.engine.backend.mpm import create_solver
        from litchisim.engine.backend.newton_parallel_mpm import require_newton17

        require_newton17()
        if num_envs <= 0 or substeps <= 0 or not math.isfinite(dt) or dt <= 0.0 or not math.isclose(duration, 4.0):
            raise ValueError("pour fixture requires positive env/substeps and its fixed four-second motion")
        if world_layout not in {"spaced", "overlap"}:
            raise ValueError("world_layout must be spaced or overlap")
        capacity = dict(sparse_capacity or {})
        capacity_names = {"active_cells", "leaf_nodes", "lower_nodes", "upper_nodes"}
        if capacity.keys() - capacity_names or any(type(v) is not int or v <= 0 for v in capacity.values()):
            raise ValueError("sparse_capacity accepts positive integer total counts for active_cells/leaf_nodes/lower_nodes/upper_nodes")
        self.num_envs = int(num_envs)
        self.dt = float(dt)
        self.substeps = int(substeps)
        self.sub_dt = self.dt / self.substeps
        self.duration = float(duration)
        self.frames = int(round(duration / dt))
        if not math.isclose(self.frames * dt, duration, abs_tol=1e-9):
            raise ValueError("pour duration must contain an integer number of frames")
        self.device = wp.get_device(device)
        self.height, self.bottom, self.rb, self.rt = .14, .01665, .02338, .03770
        vertices, faces = _make_cup_collision_mesh(
            self.height, .03981, .02654, self.rt, self.rb, self.bottom,
            particle_clearance=.002, corner_radius=.002, sections=32, sdf_backing_thickness=.030)
        template = newton.ModelBuilder()
        SolverImplicitMPM.register_custom_attributes(template)
        source = _add_kinematic_cup(template, vertices, faces, np.array([.25,-.10,.30]), np.array([0.,0.,0.,1.]))
        destination = _add_kinematic_cup(template, vertices, faces, np.array([.48,-.10,0.]), np.array([0.,0.,0.,1.]))
        spacing, radius, density = .004, .002, 1000.0
        mass = spacing**3 * density
        self.particles_per_env = _emit_in_cup_local(
            template, np.array([.25,-.10,.30]), np.array([0.,0.,0.,1.]),
            self.height, self.rt-.002, self.rb-.002, self.bottom+.002, .022, .042, spacing,
            mass, radius, margin=.00075, seed=42)
        spacing_worlds = (1.0,0.0,1.0) if world_layout == "spaced" else (0.0,0.0,0.0)
        offsets = newton.utils.compute_world_offsets(num_envs, spacing_worlds, template.up_axis).astype(np.float32)
        builder = newton.ModelBuilder()
        builder.replicate(template, num_envs, spacing=spacing_worlds)
        self.model = builder.finalize(device=self.device)
        self.model.set_gravity(wp.vec3(0.0,0.0,-9.81))
        # Native Newton17 SI parameters, not the legacy1.5 calibration.
        for name, value in {"young_modulus":1e15,"poisson_ratio":.30,"yield_stress":0.,
                            "tensile_yield_ratio":0.,"viscosity":.001,"friction":0.}.items():
            getattr(self.model.mpm,name).fill_(value)
        self.state = self.model.state()
        self.source_ids = wp.array(np.arange(num_envs,dtype=np.int32)*template.body_count+source,dtype=wp.int32,device=self.device)
        self.destination_ids = wp.array(np.arange(num_envs,dtype=np.int32)*template.body_count+destination,dtype=wp.int32,device=self.device)
        self.origins = wp.array(offsets,dtype=wp.vec3,device=self.device)
        self.clock = wp.zeros(num_envs,dtype=wp.int32,device=self.device)
        self.metrics = wp.zeros((num_envs,5),dtype=float,device=self.device)
        self._initial_q = wp.clone(self.state.particle_q)
        self._initial_body_q = wp.clone(self.state.body_q)
        self._initial_flags = wp.clone(self.model.particle_flags)
        self._initial_materials = {name:wp.clone(getattr(self.model.mpm,name)) for name in
            ["young_modulus","poisson_ratio","yield_stress","yield_pressure","viscosity","friction",
             "tensile_yield_ratio","hardening","hardening_rate","softening_rate","dilatancy","damping","particle_Jp"]}
        self._make_motion_table()
        self._reset_mask = wp.zeros(num_envs+1,dtype=wp.bool,device=self.device)
        self._all_metrics = wp.empty(0,dtype=wp.bool,device=self.device)
        body_ids = np.column_stack((self.source_ids.numpy(),self.destination_ids.numpy())).reshape(-1)
        body_to_slot=np.full(self.model.body_count,-1,np.int32)
        body_to_slot[body_ids]=np.arange(2*num_envs,dtype=np.int32)
        self.body_to_slot=wp.array(body_to_slot,dtype=wp.int32,device=self.device)
        self.coupling_linear=wp.zeros(2*num_envs,dtype=wp.vec3,device=self.device)
        self.coupling_angular=wp.zeros(2*num_envs,dtype=wp.vec3,device=self.device)
        self.coupling_counts=wp.zeros(2*num_envs,dtype=wp.int32,device=self.device)
        config = SolverImplicitMPM.Config()
        config.voxel_size=.012
        config.grid_type="sparse"
        config.grid_padding=0
        config.max_active_cell_count=capacity.get("active_cells",self.model.particle_count*8)
        config.max_leaf_node_count=capacity.get("leaf_nodes",self.model.particle_count*8)
        # Include escaped water's full four-second free-fall region, rather
        # than the upstream default based only on the initial compact cup.
        config.max_lower_node_count=capacity.get("lower_nodes",num_envs*512)
        config.max_upper_node_count=capacity.get("upper_nodes",num_envs*16)
        config.transfer_scheme="apic"
        config.integration_scheme="gimp"
        config.velocity_basis="Q1"
        config.strain_basis="P1d"
        config.collider_basis="S2"
        config.collider_velocity_mode="forward"
        config.critical_fraction=0.0
        config.max_iterations=250
        config.tolerance=1e-6
        config.separate_worlds=True
        self.parallel = create_solver("newton",
            self.model,config,state=self.state,dt=self.dt,substeps=self.substeps,
            use_cuda_graph=use_cuda_graph,before_frame=self._before_frame,
            before_substep=self._before_substep,after_substep=self._after_substep,
            after_frame=self._after_frame)
        self.solver = self.parallel.native_solver
        self.solver.setup_collider(body_mass=wp.zeros_like(self.model.body_mass),body_q=self.state.body_q)
        self.metadata = {"task":"prescribed real-mesh MPM pour", "duration_s":duration,
                         "execution_mode":"frame_graph" if use_cuda_graph else "native",
                         "world_layout":world_layout,
                         "phases_s":{"settle":[0,.4],"tilt":[.4,1.8],"hold":[1.8,3.2],"return":[3.2,3.8],"settle_final":[3.8,4.]},
                         "material_units":"native-1.7", "density_kg_m3":density,
                         "particle_mass_kg":mass,"particles_per_env":self.particles_per_env,
                         "minimum_destination_fraction":.35,"cup_backing_m":.030,
                         "particle_cavity_clearance_m":.002,
                         "destination_position_m":[.48,-.10,0.],
                         "reaction_angular_reference":"world origin",
                         "sparse_capacity":{"active_cells":config.max_active_cell_count,
                            "leaf_nodes":config.max_leaf_node_count,"lower_nodes":config.max_lower_node_count,
                            "upper_nodes":config.max_upper_node_count},
                         "unsupported":["robot","XPBD cup drive","thermal","two-way rigid coupling"]}

    def _make_motion_table(self):
        times = np.arange(self.frames*self.substeps+1)*self.sub_dt
        def smooth(x):
            x=np.clip(x,0.,1.);return x*x*(3.-2.*x)
        tilt=smooth((times-.4)/1.4)*(1.-smooth((times-3.2)/.6))
        angle=np.deg2rad(100.)*tilt
        positions=np.column_stack((np.full(len(times),.25),np.full(len(times),-.10),.30-.02*tilt))
        poses=np.column_stack((positions,np.zeros(len(times)),np.sin(angle/2),np.zeros(len(times)),np.cos(angle/2))).astype(np.float32)
        velocities=np.zeros((len(times),6),np.float32)
        velocities[1:,:3]=np.diff(positions,axis=0)/self.sub_dt
        velocities[1:,4]=np.diff(angle)/self.sub_dt
        self.motion_poses=wp.array(poses,dtype=wp.transform,device=self.device)
        self.motion_velocities=wp.array(velocities,dtype=wp.spatial_vector,device=self.device)

    def _before_frame(self):
        self.coupling_linear.zero_()
        self.coupling_angular.zero_()
        self.coupling_counts.zero_()

    def _before_substep(self):
        wp.launch(_prescribe_cups,self.num_envs,
                  inputs=[self.clock,self.motion_poses,self.motion_velocities,self.source_ids,
                          self.origins,self.state.body_q,self.state.body_qd],device=self.device)
        self.state.clear_forces()

    def _after_substep(self):
        impulse,point,ids=self.solver.collect_collider_impulses(self.state)
        wp.launch(_accumulate_cup_impulses,len(impulse),
                  inputs=[impulse,point,ids,self.solver.collider_body_index,self.body_to_slot,
                          self.coupling_linear,self.coupling_angular,self.coupling_counts],device=self.device)
        self.solver.project_outside(self.state,self.state,self.sub_dt)
        wp.launch(_advance_clocks,self.num_envs,inputs=[self.clock],device=self.device)

    def _after_frame(self):
        self.metrics.zero_()
        wp.launch(_pour_metrics,self.model.particle_count,
                  inputs=[self.state.particle_q,self.state.particle_qd,self.model.particle_mass,
                          self.model.particle_world,self.state.body_q,self.source_ids,self.destination_ids,
                          self.height,self.bottom,self.rb,self.rt,self.metrics,self._all_metrics],device=self.device)

    def step(self):
        self.parallel.step()

    def reset(self, env_ids=None):
        ids=np.arange(self.num_envs) if env_ids is None else np.asarray(env_ids,dtype=np.int32)
        mask=np.zeros(self.num_envs+1,dtype=bool);mask[ids]=True
        self._reset_mask.assign(mask)
        self.reset_mask(self._reset_mask)

    def reset_mask(self, world_mask):
        """Reset directly from Newton's device bool mask (world_count+1)."""
        if world_mask.dtype != wp.bool or world_mask.shape != (self.num_envs+1,) or world_mask.device != self.device:
            raise ValueError("pour reset mask must be a device bool array of shape (num_envs+1,)")
        wp.launch(_reset_particles,self.model.particle_count,
                  inputs=[self.state.particle_q,self.state.particle_qd,self.state.particle_f,
                          self._initial_q,self.model.particle_world,world_mask,
                          self.model.particle_flags,self._initial_flags],device=self.device)
        for name,initial in self._initial_materials.items():
            wp.launch(_reset_material,self.model.particle_count,
                      inputs=[getattr(self.model.mpm,name),initial,self.model.particle_world,world_mask],device=self.device)
        wp.launch(_reset_cups,self.model.body_count,
                  inputs=[self.state.body_q,self.state.body_qd,self.state.body_f,self._initial_body_q,
                          self.model.body_world,world_mask,self.clock],device=self.device)
        wp.launch(_reset_clocks,self.num_envs,inputs=[self.clock,world_mask],device=self.device)
        self.parallel.reset_history(world_mask)
        wp.launch(_reset_coupling,2*self.num_envs,
                  inputs=[world_mask,self.coupling_linear,self.coupling_angular,self.coupling_counts],
                  device=self.device)
        wp.launch(_clear_selected_metrics,self.num_envs,inputs=[self.metrics,world_mask],device=self.device)
        wp.launch(_pour_metrics,self.model.particle_count,
                  inputs=[self.state.particle_q,self.state.particle_qd,self.model.particle_mass,
                          self.model.particle_world,self.state.body_q,self.source_ids,self.destination_ids,
                          self.height,self.bottom,self.rb,self.rt,self.metrics,world_mask],device=self.device)

    def metrics_torch(self):
        values=wp.to_torch(self.metrics)
        return {"source_fraction":values[:,0]/self.particles_per_env,
                "destination_fraction":values[:,1]/self.particles_per_env,
                "outside_cups_fraction":values[:,2]/self.particles_per_env,
                "total_mass_kg":values[:,3],"nonfinite_particles":values[:,4]}

    def validate(self):
        self.parallel.validate()

    def close(self):
        return None
