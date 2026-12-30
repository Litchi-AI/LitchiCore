"""Newton VBD volume, force-limited knife and contact-driven cohesive bonds."""

import newton
import numpy as np
import warp as wp

from litchisim.engine.backend.custom.device import cuda_device
from .samples import Samples, command
from .robot import KnifeGrip
from litchisim.engine.backend.custom.impedance import impedance_force

from .geometry import (BLADE_BEVEL, BLADE_EDGE_END, BLADE_HALF_EDGE, BLADE_HALF_WIDTH,
                       BLADE_HEEL, determinants, knife_meshes, make_meat)

EDGE_START = wp.constant(BLADE_HEEL)
EDGE_END = wp.constant(BLADE_EDGE_END)
EDGE_HALF_WIDTH = wp.constant(BLADE_HALF_EDGE)
BEVEL_HEIGHT = wp.constant(BLADE_BEVEL)
BEVEL_SLOPE = wp.constant((BLADE_HALF_WIDTH - BLADE_HALF_EDGE) / BLADE_BEVEL)
CUT_DISTANCE = wp.constant(0.0012)


@wp.kernel
def _drive(q: wp.array[wp.transform], qd: wp.array[wp.spatial_vector],
           force: wp.array[wp.spatial_vector], target: wp.array[wp.vec3],
           reaction: wp.array[wp.vec3], drive_force: wp.array[wp.vec3],
           mass: float, limit: float):
    e = wp.tid()
    load = impedance_force(wp.transform_get_translation(q[e]), wp.spatial_top(qd[e]), target[e],
                           wp.vec3(3200.0, 2200.0, 1800.0), wp.vec3(55.0, 47.0, 43.0),
                           wp.vec3(0.0, 0.0, 9.81*mass), limit)
    drive_force[e] = load
    force[e] = wp.spatial_vector(load + reaction[e], wp.vec3())


@wp.kernel
def _bevel_normals(count: wp.array[int], shape: wp.array[int], blade_shape: int,
                   indices: wp.array[wp.vec3i], pairs: wp.array[wp.vec2i], bond: wp.array[int],
                   cut_time: wp.array[float], q: wp.array[wp.vec3], body_q: wp.array[wp.transform],
                   point: wp.array[wp.vec3], normal: wp.array[wp.vec3], radius: float, size: int,
                   edge_bond: wp.array[int], invalid: wp.array[int]):
    i = wp.tid()
    if i >= count[0]:
        return
    edge_bond[i] = -1
    vertex = indices[i][0]
    e = vertex // bond.shape[0]
    if e < 0 or e >= body_q.shape[0] or shape[i] // 2 != e:
        wp.atomic_max(invalid, 0, 2)
        return
    j = bond[vertex % bond.shape[0]]
    if shape[i] % 2 != blade_shape or j < 0:
        return
    local = wp.transform_point(wp.transform_inverse(body_q[e]), q[vertex])
    if local[1] < EDGE_START or local[1] > EDGE_END or local[2] < -2.0*radius or local[2] > BEVEL_HEIGHT:
        return

    # A node pair represents the two incident half-cells. Their bounds
    # follow the moving tetrahedra, including after another section opens.
    start = e * bond.shape[0]
    a, b = start + pairs[j][0], start + pairs[j][1]
    x = wp.transform_get_translation(body_q[e])[0]
    if x < 0.5*(q[a-size][0] + q[a][0]) or x >= 0.5*(q[b][0] + q[b+size][0]):
        return
    idx = e * pairs.shape[0] + j
    if cut_time[idx] < 0.0:
        # Integrate the line load at the edge. Both copies of an intact
        # sample bear against its underside, even between grid planes.
        point[i] = wp.vec3(0.0, local[1], 0.0)
        normal[i] = wp.transform_vector(body_q[e], wp.vec3(0.0, 0.0, -1.0))
        edge_bond[i] = idx
    else:
        z = wp.max(local[2], 0.0)
        width = EDGE_HALF_WIDTH + BEVEL_SLOPE*z
        sign = float(1.0)
        if vertex == a:
            sign = -1.0
        if local[2] >= -radius and sign*local[0] <= width + radius:
            # Released copies resolve onto opposite bevels. Limit the first
            # correction for a cut made off the nodal line.
            offset = wp.min(width, sign*local[0] - 0.5*radius)
            point[i] = wp.vec3(sign*offset, local[1], z)
            normal[i] = wp.transform_vector(body_q[e], wp.normalize(wp.vec3(sign, 0.0, -BEVEL_SLOPE)))


@wp.kernel
def _loads(count: wp.array[int], shape: wp.array[int], blade_shape: int,
           rigid: wp.array[int], rigid_capacity: int, invalid: wp.array[int],
           forces: wp.array[wp.spatial_vector], edge_bond: wp.array[int],
           active: wp.array[int], load: wp.array[float]):
    i = wp.tid()
    if i == 0 and (count[0] > shape.shape[0] or rigid[0] > rigid_capacity):
        wp.atomic_max(invalid, 0, 1)
    if i >= count[0] or shape[i] % 2 != blade_shape:
        return
    # Newton exports the reaction on the rigid body at the final iterate.
    f = wp.spatial_top(forces[rigid_capacity + i])
    if wp.length_sq(f) > 1.e-12:
        wp.atomic_add(active, shape[i] // 2, 1)
    idx = edge_bond[i]
    if idx >= 0 and f[2] > 0.0:
        wp.atomic_add(load, idx, f[2])


@wp.kernel
def _release(velocity: wp.array[wp.vec3], force: wp.array[wp.vec3],
             qd: wp.array[wp.spatial_vector], reaction: wp.array[wp.vec3],
             pairs: wp.array[wp.vec2i], stiffness: wp.array[float], damping: wp.array[float],
             energy: wp.array[float], travel: wp.array[float], cut_time: wp.array[float],
             load: wp.array[float], clock: wp.array[float], dt: float,
             vertices: int, enabled: wp.array[int], toughness: wp.array[float],
             size: int, counts: wp.array2d(dtype=int), separated: wp.array[int]):
    e, j = wp.tid()
    i = e * pairs.shape[0] + j
    if enabled[e] == 0 or load[i] <= 0.0 or cut_time[i] >= 0.0:
        return
    speed = wp.spatial_top(qd[e])
    a, b = pairs[j][0] + e * vertices, pairs[j][1] + e * vertices
    relative = speed - 0.5*(velocity[a]+velocity[b])
    if wp.abs(speed[1]) < 0.001 or speed[2] > 0.002:
        return
    # Use the local load and relative draw of the just-solved substep.
    # Carry the equal/opposite traction into the next implicit solve.
    slide = wp.vec3(0.0, relative[1], wp.min(relative[2], 0.0))
    distance = wp.length(slide)*dt
    if distance < 1.0e-9:
        return
    resistance = energy[j]*toughness[e]/CUT_DISTANCE
    remaining = CUT_DISTANCE - travel[i]
    # The bevel converts edge pressure into a larger opening force.
    advance = wp.min(remaining, distance * wp.min(1.0, load[i]/(BEVEL_SLOPE*resistance)))
    traction = slide * (resistance * advance/distance / wp.length(slide))
    wp.atomic_add(force, a, 0.5*traction)
    wp.atomic_add(force, b, 0.5*traction)
    wp.atomic_add(reaction, e, -traction)
    travel[i] += advance
    if advance >= remaining:
        stiffness[i] = 0.0
        damping[i] = 0.0
        cut_time[i] = clock[e]
        # One fully disconnected section splits the chain of slabs. The
        # drive can use this even when the renderer records no frames.
        if wp.atomic_add(counts, e, j // size, 1) == size - 1:
            wp.atomic_max(separated, e, 1)


@wp.kernel
def _tick(clock: wp.array[float], dt: float):
    clock[wp.tid()] += dt


def knife_target(time, spec, cut_x, board_z, separated, cut_enabled=True):
    approach, draw, nudge, retract = (spec[key] for key in
        ('approach_s', 'draw_end_s', 'nudge_end_s', 'retract_end_s'))
    y = spec['start_y_m']
    start = spec['start_clearance_m']
    pressed = spec['approach_clearance_m']
    bottom = spec['cut_clearance_m']

    def eased(a, b):
        u = np.clip((time-a)/(b-a), 0.0, 1.0)
        return u*u*(3-2*u)

    height = start + (pressed-start)*eased(0, approach)
    if not cut_enabled:
        # Keep the uncut material under a bounded indentation, then unload it.
        height += (start-pressed)*eased(draw, nudge)
        return np.array([cut_x, y, board_z + height], dtype=np.float32)

    feed = eased(approach, draw)
    x = cut_x + (spec['nudge_m'] * eased(draw, nudge) if separated else 0.0)
    height += (bottom-pressed)*feed
    height += (start-bottom)*eased(nudge, retract)
    return np.array([x, y + spec['draw_m']*feed, board_z + height], dtype=np.float32)


class MeatWorld:
    def __init__(self, cfg):
        self.cfg = cfg
        sim, spec, knife = cfg['sim'], cfg['meat'], cfg['knife']
        self.dt = float(sim['dt'])
        self.h = self.dt / sim['substeps']
        self.device = cuda_device(sim["device"])
        self.n = n = sim.get("num_envs", 1)
        if type(n) is not int or n < 1:
            raise ValueError("sim.num_envs must be a positive integer")
        self.board_z = cfg['board']['top_m']
        self.mesh = mesh = make_meat(spec, self.board_z)
        self.cut_x = spec['size_m'][0] / 2 - spec['slice_thickness_m'] + knife.get('offset_x_m', 0.0)
        self.blade, self.handle, self.rivets = knife_meshes()
        self.arm = KnifeGrip(cfg)
        self.tool_mass = knife["mass_kg"] + self.arm.mass

        builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
        z = mesh.points[mesh.tets, 2].mean(axis=1)
        young = np.where(z > self.board_z + .86*spec['size_m'][2], spec['fat_young_pa'], spec['young_pa'])
        nu = spec['poisson_ratio']
        builder.add_soft_mesh(pos=wp.vec3(), rot=wp.quat_identity(), scale=1.0, vel=wp.vec3(),
            vertices=mesh.points.tolist(), indices=mesh.tets.ravel().tolist(), density=spec['density_kg_m3'],
            k_mu=young/(2*(1+nu)), k_lambda=young*nu/((1+nu)*(1-2*nu)), k_damp=spec['damping_pa_s'],
            particle_radius=spec['particle_radius_m'], add_surface_mesh_edges=False)
        for (a, b), area in zip(mesh.pairs, mesh.bond_areas):
            builder.add_spring(int(a), int(b), spec['cohesion_pa_m']*float(area), .12, 0.0)

        contact = cfg['contact']
        shape = newton.ModelBuilder.ShapeConfig
        hx, hy = np.asarray(cfg['board']['size_m'])/2
        builder.add_shape_box(-1, xform=wp.transform(wp.vec3(0, 0, self.board_z-.0125), wp.quat_identity()),
            hx=hx, hy=hy, hz=.0125, cfg=shape(ke=contact['stiffness_n_m'], kd=contact['damping_ns_m'],
                                            mu=contact['board_friction'], gap=.001))
        initial = knife_target(0.0, knife, self.cut_x, self.board_z, False)
        # Reduce the locked Panda gripper and blade to one body. The frame
        # stays at the edge so that contact and cohesive work share a datum.
        body = builder.add_link(xform=wp.transform(wp.vec3(*initial), wp.quat_identity()),
            mass=self.tool_mass, inertia=wp.mat33(np.diag([.0008, .0002, .0008]).astype(np.float32)),
            lock_inertia=True, label='panda_grasped_knife')
        axes = [newton.ModelBuilder.JointDofConfig.create_unlimited(axis) for axis in
                (newton.Axis.X, newton.Axis.Y, newton.Axis.Z)]
        joint = builder.add_joint_d6(-1, body, linear_axes=axes, angular_axes=[])
        builder.add_articulation([joint])
        blade = newton.Mesh(self.blade.vertices.astype(np.float32), self.blade.faces.ravel().astype(np.int32))
        self.blade_shape = builder.add_shape_mesh(body, mesh=blade, cfg=shape(density=0.0,
            ke=contact['stiffness_n_m'], kd=contact['damping_ns_m'], mu=contact['knife_friction'], gap=.001))
        builder.color()
        if n > 1:
            replica = newton.ModelBuilder()
            replica.replicate(builder, n)
            builder = replica
        self.model = builder.finalize(device=self.device)
        vertices = len(mesh.points)
        if (self.model.body_count != n or self.model.shape_count != 2 * n
                or self.model.particle_count != n * vertices
                or self.model.spring_count != n * len(mesh.pairs)):
            raise RuntimeError("incomplete VBD worlds")
        # One dynamic shape and the board can contribute at most two
        # point/shape contacts per vertex. Preserve per-world isolation.
        self.model.soft_contact_ke = contact['stiffness_n_m']
        self.model.soft_contact_kd = contact['damping_ns_m']
        self.solver = newton.solvers.SolverVBD(self.model, iterations=sim['iterations'],
            rigid_body_particle_contact_buffer_size=vertices)
        # The broad phase must cover at least a half cell on coarse grids.
        pitch = spec["size_m"][0] / spec["cells"][0]
        self.pipeline = newton.CollisionPipeline(self.model, soft_contact_max=2 * n * vertices,
            rigid_contact_max=256 * n, soft_contact_gap=max(.010, .75*pitch))
        self.contacts = self.pipeline.contacts()
        self.observables = self.solver.observables([self.solver.ObservableKind.CONTACT_F], contacts=self.contacts)
        self.edge_bond = wp.empty(self.contacts.soft_contact_max, dtype=int, device=self.device)
        self.edge_load = wp.zeros(n * len(mesh.pairs), dtype=float, device=self.device)
        self.control_offset = wp.zeros(n, dtype=wp.vec3, device=self.device)
        self.state, self.other = self.model.state(), self.model.state()
        self.control = self.model.control()
        self.target = wp.full(n, wp.vec3(*initial), dtype=wp.vec3, device=self.device)
        self.enabled = wp.full(n, int(spec["cut_enabled"]), dtype=int, device=self.device)
        self.toughness = wp.ones(n, dtype=float, device=self.device)
        self.frame = wp.zeros(n, dtype=int, device=self.device)
        self.invalid = wp.zeros(1, dtype=int, device=self.device)
        # The drive knots are fixed. Whether the nudge is allowed depends
        # on the observed bond history in the individual world.
        steps = int(np.ceil(sim["duration"] / self.dt))
        paths = [[knife_target(i*self.dt, knife, self.cut_x, self.board_z, mode == 2, mode != 0)
                  for mode in range(3)] for i in range(steps + 1)]
        self.paths = wp.array(self.arm.commands(np.asarray(paths)), dtype=wp.vec3, device=self.device)
        self.initial_stiffness = wp.clone(self.model.spring_stiffness)
        self.initial_damping = wp.clone(self.model.spring_damping)
        self.cut_time = wp.full(n * len(mesh.pairs), -1.0, dtype=float, device=self.device)
        self.energy = wp.array((mesh.bond_areas*spec['fracture_j_m2']).astype(np.float32), device=self.device)
        self.cut_travel = wp.zeros(n * len(mesh.pairs), dtype=float, device=self.device)
        self.pairs = wp.array(mesh.pairs, dtype=wp.vec2i, device=self.device)
        bond = np.full(len(mesh.points), -1, dtype=np.int32)
        bond[mesh.pairs] = np.arange(len(mesh.pairs))[:, None]
        self.bond = wp.array(bond, device=self.device)
        self.active_contact = wp.zeros(n, dtype=int, device=self.device)
        self.blade_reaction = wp.zeros(n, dtype=wp.vec3, device=self.device)
        self.drive_force = wp.zeros(n, dtype=wp.vec3, device=self.device)
        self.clock = wp.zeros(n, dtype=float, device=self.device)
        self.steps = 0
        self.graph = None
        self.mass = float(self.model.particle_mass[:vertices].numpy().sum())
        self.rest_det = determinants(mesh.points, mesh.tets)
        self.top_band = mesh.points[:, 2] > self.board_z + .90*spec['size_m'][2]
        self.top_reference = (mesh.points[:, 0] < 0) & (
            mesh.points[:, 2] > self.board_z + .90*spec['size_m'][2])

        with wp.ScopedDevice(self.device):
            self.samples = Samples(self)
        self.results = []
        self.failures = {}

    @property
    def time(self):
        return self.steps*self.dt

    def _advance(self):
        k, m, c = self.cfg['knife'], self.model, self.contacts
        wp.launch(command, self.n, [self.frame, self.paths, self.enabled, self.samples.separated,
                  self.control_offset, self.target], device=self.device)
        radius = self.cfg['meat']['particle_radius_m']
        for _ in range(self.cfg['sim']['substeps']):
            s = self.state
            s.clear_forces()
            self.pipeline.collide(s, c)
            self.blade_reaction.zero_()
            wp.launch(_release, (self.n, len(self.mesh.pairs)), [s.particle_qd, s.particle_f,
                s.body_qd, self.blade_reaction, self.pairs, m.spring_stiffness,
                m.spring_damping, self.energy, self.cut_travel, self.cut_time, self.edge_load,
                self.clock, self.h, len(self.mesh.points), self.enabled, self.toughness,
                self.mesh.section_size, self.samples.broken, self.samples.separated], device=self.device)
            wp.launch(_drive, self.n, [s.body_q, s.body_qd, s.body_f, self.target,
                self.blade_reaction, self.drive_force, self.tool_mass, k['max_force_n']], device=self.device)
            wp.launch(_bevel_normals, c.soft_contact_max, [c.soft_contact_count, c.soft_contact_shape,
                self.blade_shape, c.soft_contact_indices, self.pairs, self.bond, self.cut_time, s.particle_q,
                s.body_q, c.soft_contact_body_pos, c.soft_contact_normal, radius,
                self.mesh.section_size, self.edge_bond, self.invalid], device=self.device)
            self.solver.step(s, self.other, self.control, c, self.h, observables=self.observables)
            self.active_contact.zero_()
            self.edge_load.zero_()
            wp.launch(_loads, c.soft_contact_max, [c.soft_contact_count, c.soft_contact_shape,
                self.blade_shape, c.rigid_contact_count, c.rigid_contact_max, self.invalid,
                self.observables.contact_f, self.edge_bond, self.active_contact, self.edge_load], device=self.device)
            self.state, self.other = self.other, s
            wp.launch(_tick, self.n, [self.clock, self.h], device=self.device)

    def step(self):
        if not self.cfg["sim"]["cuda_graph"] or not self.steps:
            with wp.ScopedDevice(self.device):
                self._advance()
        else:
            if self.graph is None:
                with wp.ScopedCapture(device=self.device) as capture:
                    self._advance()
                self.graph = capture.graph
            wp.capture_launch(self.graph)
        self.steps += 1
        if self.steps % self.cfg["render"]["every"] == 0:
            self.samples.update(self)

    def reset(self):
        with wp.ScopedDevice(self.device):
            self.solver.reset(self.state)
            self.pipeline.reset_contact_matching()
            wp.copy(self.model.spring_stiffness, self.initial_stiffness)
            wp.copy(self.model.spring_damping, self.initial_damping)
            self.cut_time.fill_(-1.0)
            for buf in (self.cut_travel, self.clock, self.frame, self.invalid,
                        self.active_contact, self.edge_load, self.drive_force, self.blade_reaction):
                buf.zero_()
            self.samples.reset()
        self.steps = 0
        self.results.clear()
        self.failures.clear()

    def _measure(self, q, cuts, blade, drive, minimum, peaks, active):
        ratio = determinants(q, self.mesh.tets) / self.rest_det
        vertical_drop = self.mesh.points[:, 2] - q[:, 2]
        indentation = float(vertical_drop[self.top_band].max() - np.median(vertical_drop[self.top_reference]))
        size = self.mesh.section_size
        counts = (cuts >= 0).reshape(-1, size).sum(axis=1)
        section = int(counts.argmax())
        left, right = self.mesh.pairs.reshape(-1, size, 2)[section].T
        gap = q[right, 0] - q[left, 0]
        return dict(
            time_s=self.time, severed_bonds=int((cuts >= 0).sum()), total_bonds=len(cuts),
            bonds_per_section=size, complete_sections=int((counts == size).sum()),
            cut_section_x_m=float(self.mesh.points[left[0], 0]) if counts[section] else None,
            knife_xyz_m=blade[:3].tolist(),
            minimum_edge_clearance_m=float(min(-peaks[3], blade[2])) - self.board_z,
            minimum_volume_ratio=float(min(minimum, ratio.min())),
            median_volume_ratio=float(np.median(ratio)),
            peak_volume_strain_p99=float(max(peaks[1], np.quantile(abs(ratio-1), .99))),
            indentation_m=indentation, peak_indentation_m=float(max(peaks[0], indentation)),
            median_slice_gap_m=float(np.median(gap)),
            max_blade_contacts=int(max(peaks[2], active)), mass_kg=self.mass,
            drive_force_n=drive.tolist(),
            gripper_and_knife_mass_kg=self.tool_mass,
            commanded_edge_error_m=self.arm.command_error,
        )

    def measure(self):
        """Read the visible world at recording boundaries without changing feedback."""
        return self._measure(
            self.state.particle_q[:len(self.mesh.points)].numpy(),
            self.cut_time[:len(self.mesh.pairs)].numpy(),
            self.state.body_q[:1].numpy()[0], self.drive_force[:1].numpy()[0],
            self.samples.minimum[:1].numpy()[0], self.samples.peaks[:1].numpy()[0],
            self.active_contact[:1].numpy()[0],
        )

    def verify(self):
        error = int(self.invalid.numpy()[0])
        if error:
            raise RuntimeError("cross-world contact" if error == 2 else "contact buffer overflow")
        states = zip(
            self.state.particle_q.numpy().reshape(self.n, -1, 3),
            self.cut_time.numpy().reshape(self.n, -1),
            self.state.body_q.numpy(), self.drive_force.numpy(), self.samples.minimum.numpy(),
            self.samples.peaks.numpy(), self.active_contact.numpy(),
            self.state.particle_qd.numpy().reshape(self.n, -1, 3),
            self.model.particle_mass.numpy().reshape(self.n, -1), self.enabled.numpy(),
        )
        self.results.clear()
        self.failures.clear()
        for e, (q, cuts, pose, drive, minimum, peaks, active, qd, mass, enabled) in enumerate(states):
            result = self._measure(q, cuts, pose, drive, minimum, peaks, active)
            checks = dict(
                finite=bool(all(np.isfinite(x).all() for x in (q, qd, cuts, pose, drive, peaks, minimum))),
                positive_volume=result["minimum_volume_ratio"] > .15,
                mass_conserved=abs(self.mass-float(mass.sum())) < 1e-8,
                board_clearance=bool(q[:, 2].min() >= self.board_z-.0015),
            )
            if self.time >= self.cfg["knife"]["retract_end_s"]:
                checks["blade_contact"] = result["max_blade_contacts"] > 0
                if enabled:
                    checks["progressive_cut"] = bool(result["complete_sections"] == 1
                        and result["severed_bonds"] == self.mesh.section_size and np.ptp(cuts[cuts >= 0]) > .10)
                    checks["slice_separated"] = result["median_slice_gap_m"] > .008
                    checks["visible_deformation"] = result["peak_indentation_m"] > .002
                else:
                    checks["cohesion_retained"] = result["severed_bonds"] == 0
                    checks["edge_held_above_board"] = result["minimum_edge_clearance_m"] > .30*self.cfg["meat"]["size_m"][2]
                    checks["indentation_rebounded"] = result["peak_indentation_m"] > .002 and abs(result["indentation_m"]) < .001
            result["checks"] = checks
            self.results.append(result)
            if not all(checks.values()):
                self.failures[e] = result
        if len(self.results) != self.n:
            raise RuntimeError("incomplete worlds")
        if self.failures:
            first = next(iter(self.failures))
            raise RuntimeError(f"meat-cutting validation failed in world {first}: {self.failures[first]}")
        return self.results[0]
