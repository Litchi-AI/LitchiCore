"""Newton VBD dough with blade-driven, irreversible changes in connectivity."""

import newton
import numpy as np
from scipy.spatial.transform import Rotation
import warp as wp

from litchisim.engine.robot.panda import EE_LINK

from .geometry import Basin, Dough
from .robot import ShavingArm, Strokes
from .volume import determinants, stock_grid


@wp.kernel
def _drive_tool(q0: wp.array[wp.transform], q1: wp.array[wp.transform],
                v0: wp.array[wp.spatial_vector], v1: wp.array[wp.spatial_vector],
                old: wp.array[wp.transform], new: wp.array[wp.transform],
                velocity: wp.array[wp.spatial_vector], fraction: float):
    a, b = old[0], new[0]
    p = wp.lerp(wp.transform_get_translation(a), wp.transform_get_translation(b), fraction)
    r = wp.quat_slerp(wp.transform_get_rotation(a), wp.transform_get_rotation(b), fraction)
    q0[0] = wp.transform(p, r)
    q1[0] = q0[0]
    v0[0] = velocity[0]
    v1[0] = velocity[0]


@wp.kernel
def _blade_contact(q: wp.array[wp.vec3], qd: wp.array[wp.vec3], f: wp.array[wp.vec3],
                   mass: wp.array[float], nodes: wp.array[int],
                   body_q: wp.array[wp.transform], body_qd: wp.array[wp.spatial_vector],
                   blade_frame: wp.transform, dt: float):
    node = nodes[wp.tid()]
    blade = wp.transform_multiply(body_q[0], blade_frame)
    local = wp.transform_point(wp.transform_inverse(blade), q[node])
    x, y, z = local[0], local[1], local[2]
    arc = wp.min(y*y/(.0115*.0115), 1.0)
    front = -.004*arc
    along = (front-x)/(.047+front)
    width = .0115*(1.0+.22*along)
    if along >= 0.0 and along <= 1.0 and wp.abs(y) <= width:
        scaled_y = y/width
        height = .010*along+(.012-.0018*along)*scaled_y*scaled_y
        gap = z-height
        if gap > -.011 and gap < .001:
            dz_dx = -(.010-.0018*scaled_y*scaled_y)/(.047+front)
            dz_dy = 2.0*(.012-.0018*along)*scaled_y/width
            normal = wp.transform_vector(blade, wp.normalize(wp.vec3(-dz_dx, -dz_dy, 1.0)))
            tool_velocity = wp.spatial_top(body_qd[0]) + wp.cross(wp.spatial_bottom(body_qd[0]),
                q[node]-wp.transform_get_translation(body_q[0]))
            relative = qd[node]-tool_velocity
            vn = wp.dot(relative, normal)
            depth = wp.max(0.0, .00035-gap)
            if depth > 0.0 or gap+vn*dt < .00035:
                acceleration = wp.clamp(.025*depth/(dt*dt)-.20*vn/dt, 0.0, 35.0)
                slip = relative-vn*normal
                friction = wp.normalize(slip)*wp.min(.38*acceleration, wp.length(slip)/dt)
                f[node] += mass[node]*(acceleration*normal-friction)


@wp.kernel
def _water_drag(q: wp.array[wp.vec3], qd: wp.array[wp.vec3], f: wp.array[wp.vec3],
                mass: wp.array[float], nodes: wp.array[int], surface: wp.vec3, radius: float, buoyancy: float):
    node = nodes[wp.tid()]
    p = q[node]-surface
    if p[2] < 0.0 and p[0]*p[0]+p[1]*p[1] < radius*radius:
        immersed = wp.clamp(-p[2]/.006, 0.0, 1.0)
        velocity = qd[node]
        acceleration = wp.vec3(0.0, 0.0, buoyancy)-(9.0+18.0*wp.length(velocity))*velocity
        f[node] += mass[node]*immersed*acceleration


@wp.kernel
def _cut_contact(q: wp.array[wp.vec3], qd: wp.array[wp.vec3], f: wp.array[wp.vec3],
                 inverse_mass: wp.array[float], side_a: wp.array[wp.vec4i], side_b: wp.array[wp.vec4i],
                 signs: wp.array[float], dt: float):
    i = wp.tid()
    a, b = side_a[i], side_b[i]
    ca, cb, va, vb = wp.vec3(), wp.vec3(), wp.vec3(), wp.vec3()
    weight = float(0.0)
    for j in range(4):
        ca += q[a[j]]
        cb += q[b[j]]
        va += qd[a[j]]
        vb += qd[b[j]]
        weight += inverse_mass[a[j]]+inverse_mass[b[j]]
    delta = (cb-ca)*.25
    relative = (vb-va)*.25
    normal = wp.normalize(wp.cross(q[a[1]]-q[a[0]], q[a[2]]-q[a[0]]))*signs[i]
    gap = wp.dot(delta, normal)
    vn = wp.dot(relative, normal)
    tangent = delta-normal*gap
    if weight > 0.0 and gap+vn*dt < 0.0 and wp.length_sq(tangent) < .000025:
        scale = 16.0/weight
        pressure = scale*wp.max(0.0, -.17*gap/(dt*dt)-.28*vn/dt)
        slip = relative-normal*vn
        friction = wp.normalize(slip)*wp.min(.28*pressure, scale*wp.length(slip)*.25/dt)
        force = (normal*pressure-friction)*.25
        for j in range(4):
            wp.atomic_add(f, a[j], -force)
            wp.atomic_add(f, b[j], force)


def native_mesh(mesh):
    return newton.Mesh(np.asarray(mesh.vertices, dtype=np.float32),
                       np.asarray(mesh.faces, dtype=np.int32).ravel(), compute_inertia=False)


class NoodleWorld:
    # Vertical clearance for the faceted bowl and compliant particle contacts.
    basin_tolerance_m = .002

    def __init__(self, cfg):
        self.cfg = cfg
        sim, dough = cfg['sim'], cfg['dough']
        self.dt = float(sim['dt'])
        self.h = self.dt/sim['substeps']
        self.device = wp.get_device(sim['device'])
        self.dough = Dough(cfg)
        self.bowl = Basin(cfg['bowl'])
        self.bowl_mesh = self.bowl.mesh()
        self.strokes = Strokes(cfg['knife'], self.dough)
        self.arm = ShavingArm(cfg, self.strokes)
        self.grid = stock_grid(self.dough, dough['cells'], dough['depth_levels'])
        self.topology = self.grid.topology()
        self.labels = self.grid.components()
        self.pending = np.zeros_like(self.grid.broken)
        self.break_time = np.full(len(self.grid.broken), -1.0)
        self.cut_faces = np.empty((0, 3), dtype=np.int32)
        self.poses = self.arm.poses(0.0)
        self.edge = self.arm.cutting_edge(self.poses)
        self.reference_edge = None
        self.guide_corners = np.flatnonzero((self.grid.material_corners.ravel() % (self.grid.shape[2]+1) >= 2)
            & (self.grid.material_corners.ravel() % (self.grid.shape[2]+1) <= 5))
        self.steps = 0
        self.rebuilds = 0
        self.max_position_jump = 0.0
        self.max_velocity_jump = 0.0
        self.min_volume_ratio = 1.0
        self.max_basin_penetration = 0.0
        self.events = []
        self.flight = False
        self.initial_mass = float(self.grid.cell_volume.sum(dtype=np.float64)*dough['density_kg_m3'])
        self._bowl = native_mesh(self.bowl_mesh)
        blade_rotation = Rotation.from_matrix(self.arm.blade_in_wrist).as_quat()
        self.blade_frame = wp.transform(wp.vec3(*self.arm.offset), wp.quat(*blade_rotation))
        self._build()

    @property
    def time(self):
        return self.steps*self.dt

    def blade_pose(self):
        pose = self.poses[EE_LINK]
        return np.r_[pose[:3, 3], Rotation.from_matrix(pose[:3, :3]).as_quat()].astype(np.float32)

    def _build(self, positions=None, velocities=None):
        grid, top = self.grid, self.topology
        spec = self.cfg['dough']
        rest = grid.rest_corners[top.source_corners]
        builder = newton.ModelBuilder(gravity=(0., 0., -9.81))
        young, poisson = spec['young_pa'], spec['poisson_ratio']
        builder.add_soft_mesh(pos=wp.vec3(), rot=wp.quat_identity(), scale=1.0, vel=wp.vec3(),
            vertices=rest.tolist(), indices=top.corners[grid.tet_corners].ravel().tolist(),
            density=spec['density_kg_m3'], k_mu=young/(2*(1+poisson)),
            k_lambda=young*poisson/((1+poisson)*(1-2*poisson)), k_damp=spec['damping_pa_s'],
            particle_radius=spec['contact_radius_m'], add_surface_mesh_edges=True)
        # The lowest row is held by the inclined fixture. Its physical mass is
        # still counted in the material while VBD keeps it inactive.
        lower_row = grid.material_corners.ravel()[top.source_corners] % (grid.shape[2]+1) == grid.shape[2]
        for i in np.flatnonzero(lower_row):
            builder.particle_flags[i] = 0
        shape = newton.ModelBuilder.ShapeConfig
        builder.add_shape_box(-1, xform=wp.transform(wp.vec3(.4, -.08, -.027), wp.quat_identity()),
            hx=.9, hy=.74, hz=.027, cfg=shape(ke=18000., kd=20., mu=.35, gap=.001))
        builder.add_shape_mesh(-1, mesh=self._bowl, cfg=shape(ke=18000., kd=18., mu=.28, gap=.001))
        pose = self.blade_pose()
        builder.add_body(xform=wp.transform(wp.vec3(*pose[:3]), wp.quat(*pose[3:])),
                         is_kinematic=True, label='shaving_blade')
        builder.color()
        self.model = builder.finalize(device=self.device)
        inverse_mass = self.model.particle_inv_mass.numpy()
        inverse_mass[lower_row] = 0.
        self.model.particle_inv_mass.assign(inverse_mass)
        self.model.soft_contact_ke = 18000.
        self.model.soft_contact_kd = 14.
        self.model.soft_contact_mu = .28
        self.state, self.other = self.model.state(), self.model.state()
        self.control = self.model.control()
        if positions is not None:
            q, v = positions[top.source_corners], velocities[top.source_corners]
            for state in (self.state, self.other):
                state.particle_q.assign(q)
                state.particle_qd.assign(v)
        self.pipeline = newton.CollisionPipeline(self.model, include_static_kinematic_pairs=False,
            soft_contact_max=32768, rigid_contact_max=128, soft_contact_gap=.001)
        self.contacts = self.pipeline.contacts()
        volumes = np.bincount(self.labels, weights=grid.cell_volume)
        core = volumes.argmax()
        detached_labels = np.flatnonzero((volumes > 1e-6) & (np.arange(len(volumes)) != core))
        nodes, signs, _ = grid.contact_quads(top)
        self.side_a = wp.array(nodes[:, 0], dtype=wp.vec4i, device=self.device)
        self.side_b = wp.array(nodes[:, 1], dtype=wp.vec4i, device=self.device)
        self.signs = wp.array(signs, dtype=float, device=self.device)
        surface = np.unique(np.r_[grid.exterior.ravel(), self.cut_faces.ravel()])
        detached = np.isin(self.labels[surface//8], detached_labels)
        blade_nodes = np.unique(top.corners[surface[detached]])
        self.blade_nodes = wp.array(blade_nodes, dtype=int, device=self.device)
        particle_mass = self.model.particle_mass.numpy()
        self.strips = []
        for label in detached_labels:
            strip = np.unique(top.corners.reshape(-1, 8)[self.labels == label])
            weights = particle_mass[strip].astype(float)
            self.strips.append((strip, weights/weights.sum()))
        if self.bowl.water_height is not None:
            submerged_candidates = np.concatenate([nodes for nodes, _ in self.strips]) if self.strips else []
            self.water_nodes = wp.array(submerged_candidates, dtype=int, device=self.device)
        self.mass = float(particle_mass.sum(dtype=np.float64))
        self.old_tool = wp.array(pose.reshape(1, 7), dtype=wp.transform, device=self.device)
        self.new_tool = wp.clone(self.old_tool)
        self.tool_velocity = wp.zeros(1, dtype=wp.spatial_vector, device=self.device)
        self._build_solver()
        self.rebuilds += 1

    def _build_solver(self):
        # Use the close search around fresh cut faces. The larger search
        # after each stroke lets separated pieces gain free-fall speed.
        gap = self.cfg['sim'].get('flight_query_gap_m', .014) if self.flight and self.strips else .00048
        self.solver = newton.solvers.SolverVBD(self.model, iterations=self.cfg['sim']['iterations'],
            particle_enable_self_contact=True, particle_self_contact_margin=.00012,
            particle_self_contact_gap=gap, particle_topological_contact_filter_threshold=2,
            particle_rest_shape_contact_exclusion_radius=.00065,
            rigid_body_particle_contact_buffer_size=4096)
        self.graph = None
        self.native_steps = 0

    def corner_positions(self):
        return self.state.particle_q.numpy()[self.topology.corners]

    def _material_edge(self, edge, corners):
        # Estimate a local inverse deformation map from the load-bearing
        # stock beneath the edge. A contiguous swept strip in material space
        # then survives a neighbour moving out of the blade's way mid-cut.
        core = np.bincount(self.labels, weights=self.grid.cell_volume).argmax()
        ids = self.guide_corners[self.labels[self.guide_corners//8] == core]
        xyz = corners[ids]
        centre = edge.mean(axis=0)
        nearby = np.linalg.norm(xyz-centre, axis=1) < .028
        if nearby.sum() < 12:
            return edge.copy()
        xyz, ids = xyz[nearby], ids[nearby]
        x = np.column_stack(((xyz-centre)/.028, np.ones(len(xyz))))
        offsets = self.grid.rest_corners[ids]-xyz
        # The small ridge keeps extrapolation bounded at stock boundaries.
        ridge = np.diag([.20, .20, .20, 0.])
        fit = np.linalg.solve(x.T@x+ridge, x.T@offsets)
        return edge + np.column_stack(((edge-centre)/.028, np.ones(len(edge)))) @ fit

    def _rebuild_cut(self, corners):
        mask = self.pending & ~self.grid.broken
        self.pending.fill(False)
        if not mask.any():
            return
        velocity = self.state.particle_qd.numpy()[self.topology.corners]
        self.grid.broken |= mask
        self.break_time[mask] = self.time
        self.topology = self.grid.topology()
        self.labels = self.grid.components()
        self.cut_faces = np.vstack((self.cut_faces, self.grid.triangles(self.grid.interior[mask])))
        self._build(corners, velocity)
        self.max_position_jump = max(self.max_position_jump, float(abs(self.corner_positions()-corners).max()))
        restored = self.state.particle_qd.numpy()[self.topology.corners]
        self.max_velocity_jump = max(self.max_velocity_jump, float(abs(restored-velocity).max()))
        self.events.append(dict(time_s=self.time, new_interfaces=int(mask.sum()),
            components=int(self.labels.max())+1, nodes=len(self.topology.source_corners)))

    def _resolve_blade_support(self, linear):
        if not self.strips:
            return
        wrist = self.poses[EE_LINK]
        frame = wrist[:3, :3] @ self.arm.blade_in_wrist
        normal, forward = frame[:, 2], frame[:, 0]
        lift, travel = linear @ normal, linear @ forward
        if lift <= .005 and travel <= .035:
            return
        q, velocity = self.state.particle_q.numpy(), self.state.particle_qd.numpy()
        changed = False
        for nodes, weights in self.strips:
            x, y, z = ((q[nodes]-self.arm.edge(self.poses)) @ frame).T
            arc = np.minimum((y/.0115)**2, 1.2)
            front = -.004*arc
            along = (front-x)/(.047+front)
            height = .012*arc+(.010-.0018*arc)*along
            gap = z-height
            contact = (along >= 0) & (along <= 1) & (abs(y) < .012) & (gap > -.018) & (gap < .00055)
            if not contact.any():
                continue
            lift_limit = min(.0035, max(lift, 0.)*self.dt+.00035)
            correction = np.clip(.00055-np.quantile(gap[contact], .25), 0., lift_limit)
            slip = min(max(travel, 0.)*self.dt, .90*correction)
            centre = weights @ q[nodes]
            relative = q[nodes]-centre
            arm = np.average(relative[contact], axis=0, weights=weights[contact])
            # Correct penetration in the strip's translation and rotation
            # modes. The substep contact force also excites local deformation.
            inertia = np.eye(3)*(weights @ np.sum(relative**2, axis=1))
            inertia -= (relative.T*weights) @ relative
            rotation = np.linalg.solve(inertia+np.eye(3)*.001, np.cross(arm, normal*correction+forward*slip))
            rotation *= min(1., .0045/max(np.linalg.norm(rotation), 1e-12))
            displacement = Rotation.from_rotvec(rotation).apply(relative)-relative
            translation = normal*correction + forward*slip
            translation -= normal*min(correction*.35, max(0., np.average(displacement[contact] @ normal,
                weights=weights[contact])))
            q[nodes] += translation+displacement
            contact_speed = np.average(velocity[nodes[contact]], axis=0, weights=weights[contact])
            velocity[nodes] += (normal*max(0., (translation @ normal)/self.dt-contact_speed @ normal)
                + forward*max(0., slip/self.dt-contact_speed @ forward) + displacement/self.dt)
            changed = True
        if changed:
            self.state.particle_q.assign(q)
            self.state.particle_qd.assign(velocity)

    def _advance(self):
        n = self.cfg['sim']['substeps']
        for sub in range(n):
            self.state.clear_forces()
            wp.launch(_drive_tool, 1, [self.state.body_q, self.other.body_q, self.state.body_qd,
                self.other.body_qd, self.old_tool, self.new_tool, self.tool_velocity, (sub+1)/n], device=self.device)
            if len(self.side_a):
                wp.launch(_cut_contact, len(self.side_a), [self.state.particle_q, self.state.particle_qd,
                    self.state.particle_f, self.model.particle_inv_mass, self.side_a, self.side_b,
                    self.signs, self.h], device=self.device)
            if len(self.blade_nodes):
                wp.launch(_blade_contact, len(self.blade_nodes), [self.state.particle_q, self.state.particle_qd,
                    self.state.particle_f, self.model.particle_mass, self.blade_nodes, self.state.body_q,
                    self.state.body_qd, self.blade_frame, self.h], device=self.device)
            if self.bowl.water_height is not None and len(self.water_nodes):
                wp.launch(_water_drag, len(self.water_nodes), [self.state.particle_q, self.state.particle_qd,
                    self.state.particle_f, self.model.particle_mass, self.water_nodes,
                    wp.vec3(*self.bowl.center, self.bowl.water_height), self.bowl.water_radius,
                    9810./self.cfg['dough']['density_kg_m3']], device=self.device)
            self.pipeline.collide(self.state, self.contacts)
            self.solver.step(self.state, self.other, self.control, self.contacts, self.h)
            self.state, self.other = self.other, self.state

    def step(self):
        previous, old_pose = self.edge, self.blade_pose()
        next_time = self.time+self.dt
        self.poses = self.arm.poses(next_time)
        self.edge = self.arm.cutting_edge(self.poses)
        target = self.blade_pose()
        _, lane = self.strokes.pose((next_time+self.time)/2)
        self.steps += 1
        with wp.ScopedDevice(self.device):
            flight_changed = self.flight != (lane < 0)
            self.flight = lane < 0
            if lane >= 0 and self.cfg['dough']['cut_enabled']:
                corners = self.corner_positions()
                start = self.reference_edge if self.reference_edge is not None else self._material_edge(previous, corners)
                self.reference_edge = self._material_edge(self.edge, corners)
                cut = self.grid.crossed_faces(self.grid.rest_corners, start, self.reference_edge)
                self.pending[cut] = True
            else:
                self.reference_edge = None
            if self.pending.any() and (self.steps % self.cfg['sim']['topology_every'] == 0 or lane < 0):
                self._rebuild_cut(self.corner_positions())
            elif flight_changed and self.strips:
                self._build_solver()
            linear = (target[:3]-old_pose[:3])/self.dt
            angular = (Rotation.from_quat(target[3:])*Rotation.from_quat(old_pose[3:]).inv()).as_rotvec()/self.dt
            self.old_tool.assign(old_pose.reshape(1, 7))
            self.new_tool.assign(target.reshape(1, 7))
            self.tool_velocity.assign(np.r_[linear, angular].astype(np.float32).reshape(1, 6))
            if self.device.is_cpu or self.native_steps < 1:
                self._advance()
            else:
                if self.graph is None:
                    with wp.ScopedCapture(device=self.device) as capture:
                        self._advance()
                    self.graph = capture.graph
                wp.capture_launch(self.graph)
            self.native_steps += 1
            self._resolve_blade_support(linear)
        if self.steps % self.cfg['render']['every'] == 0:
            self.measure()

    def measure(self):
        corners = self.corner_positions()
        ratio = determinants(corners[self.grid.tet_corners])/self.grid.rest_det
        self.min_volume_ratio = min(self.min_volume_ratio, float(ratio.min()))
        volume = np.bincount(self.labels, weights=self.grid.cell_volume)
        core = volume.argmax()
        cells = corners.reshape(-1, 8, 3)
        pieces = []
        for label in np.flatnonzero(volume > 1.e-7):
            if label == core:
                continue
            xyz = cells[self.labels == label].reshape(-1, 3)
            radius = np.linalg.norm(xyz[:, :2]-self.bowl.center, axis=1)
            # A strip can pass over the lip and return underneath the basin.
            # Compare individual corners to the curved floor inside its footprint.
            inside = radius < self.bowl.radius+.002
            depth = self.bowl.floor_at(radius[inside])-xyz[inside, 2]
            penetration = float(depth.max(initial=0.0))
            self.max_basin_penetration = max(self.max_basin_penetration, penetration)
            pieces.append(dict(volume_cm3=float(volume[label]*1e6),
                in_basin=bool(inside.all()
                              and xyz[:, 2].max() < self.bowl.rim+.006
                              and penetration <= self.basin_tolerance_m),
                basin_penetration_m=penetration,
                centre_m=xyz.mean(axis=0).tolist(), maximum_z_m=float(xyz[:, 2].max())))
        return dict(time_s=self.time, interfaces=int(self.grid.broken.sum()), components=len(volume),
            pieces=pieces, in_basin=sum(piece['in_basin'] for piece in pieces), mass_kg=self.mass,
            max_basin_penetration_m=self.max_basin_penetration,
            min_volume_ratio=self.min_volume_ratio, position_jump_m=self.max_position_jump,
            velocity_jump_m_s=self.max_velocity_jump, rebuilds=self.rebuilds)

    def verify(self):
        result = self.measure()
        checks = dict(finite=bool(np.isfinite(self.corner_positions()).all() and np.isfinite(self.state.particle_qd.numpy()).all()),
            positive_volume=result['min_volume_ratio'] > .04,
            basin_contact=result['max_basin_penetration_m'] <= self.basin_tolerance_m,
            mass_conserved=abs(self.mass-self.initial_mass) < 3e-6,
            state_continuity=self.max_position_jump < 1e-7 and self.max_velocity_jump < 1e-6)
        knife = self.cfg['knife']
        complete = self.time >= knife['start_s']+(len(self.strokes.paths)-1)*self.strokes.cycle+self.strokes.approach+self.strokes.shave+self.strokes.follow+.5
        if complete:
            if self.cfg['dough']['cut_enabled']:
                checks['shaved'] = sum(piece['volume_cm3'] > 3 for piece in result['pieces']) >= len(self.strokes.paths)
                checks['caught'] = sum(piece['in_basin'] and piece['volume_cm3'] > 3 for piece in result['pieces']) >= len(self.strokes.paths)
            else:
                checks['intact'] = result['interfaces'] == 0 and result['components'] == 1
        result['checks'] = checks
        if not all(checks.values()):
            raise RuntimeError(f'volumetric noodle shaving failed: {result}')
        return result
