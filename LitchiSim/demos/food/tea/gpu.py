"""GPU motion, collision-aware emission and observations for the tea task."""

import numpy as np
from scipy.spatial.transform import Rotation
import warp as wp

from litchisim.engine.backend.custom.strain_batch import DeviceEdgeProjection
from litchisim.engine.backend.custom.patch_grip import PatchGrip

F = wp.float64
V = wp.vec3


@wp.struct
class Program:
    count: int
    cloth: int
    release: int
    dt: F
    padding: float
    pins: wp.array(dtype=int)
    pin_mass: wp.array(dtype=float)
    targets: wp.array2d(dtype=wp.vec3d)
    poses: wp.array2d(dtype=wp.transform)
    speeds: wp.array2d(dtype=wp.spatial_vector)
    mass: wp.array(dtype=float)
    inverse: wp.array(dtype=float)
    births: wp.array(dtype=F)
    sites: wp.array2d(dtype=V)
    velocity: wp.array(dtype=V)
    leaf_mass: wp.array2d(dtype=float)
    times: wp.array(dtype=F)
    emitted: wp.array(dtype=int)
    delay: wp.array(dtype=F)
    separation: wp.array(dtype=float)
    released: wp.array(dtype=int)
    stats: wp.array2d(dtype=float)
    errors: wp.array(dtype=int)
    edges: wp.array(dtype=wp.vec2i)
    lengths: wp.array(dtype=float)
    contacts: wp.array(dtype=int)
    offset: wp.array(dtype=float)


@wp.kernel
def _boundary(k: int, p: Program, poses: wp.array(dtype=wp.transform), velocity: wp.array(dtype=wp.spatial_vector)):
    e, i = wp.tid()
    j = e*p.poses.shape[1]+i
    poses[j] = p.poses[k, i]
    velocity[j] = p.speeds[k, i]


@wp.kernel
def _grasp(k: int, p: Program, q: wp.array(dtype=V), v: wp.array(dtype=V)):
    e, j = wp.tid()
    i = e*p.count+p.pins[j]
    if p.released[e] == 0:
        v[i] = V((p.targets[k, j]-wp.vec3d(q[i]))/p.dt)
        q[i] = V(p.targets[k, j])
    elif p.mass[i] == 0.0:
        p.mass[i] = p.pin_mass[j]
        p.inverse[i] = 1.0/p.pin_mass[j]



@wp.kernel
def _emit(k: int, p: Program, q: wp.array(dtype=V), v: wp.array(dtype=V),
          q1: wp.array(dtype=V), v1: wp.array(dtype=V)):
    # Accept a prefix of all due candidates. Earlier births in this step
    # count as occupied boxes. Retry from the first blocked leaf next step.
    e = wp.tid()
    base = e*p.count + p.cloth
    t = p.times[k]
    i = int(p.emitted[e])
    while i < p.births.shape[0]:
        if t < p.births[i]:
            break
        lo = p.sites[i, 0]
        hi = p.sites[i, 0]
        for a in range(1, 4):
            lo = wp.min(lo, p.sites[i, a])
            hi = wp.max(hi, p.sites[i, a])
        blocked = bool(False)
        separation = float(1.e20)
        for j in range(i):
            l = q[base+4*j]
            h = l
            for b in range(1, 4):
                l = wp.min(l, q[base+4*j+b])
                h = wp.max(h, q[base+4*j+b])
            if (h[0]+p.padding >= lo[0] and l[0]-p.padding <= hi[0]
                    and h[1]+p.padding >= lo[1] and l[1]-p.padding <= hi[1]
                    and h[2]+p.padding >= lo[2] and l[2]-p.padding <= hi[2]):
                blocked = True
                break
            separation = wp.min(separation, wp.length(wp.max(wp.max(l-hi, lo-h), V())))
        if blocked:
            break
        p.separation[e] = wp.min(p.separation[e], separation)
        p.delay[e] = wp.max(p.delay[e], t-p.births[i])
        for a in range(4):
            idx = base+4*i+a
            q[idx] = p.sites[i, a]
            q1[idx] = p.sites[i, a]
            speed = p.velocity[i] + V(p.offset[e], 0.0, 0.0)
            v[idx] = speed
            v1[idx] = speed
            p.mass[idx] = p.leaf_mass[i, a]
            p.inverse[idx] = 1.0/p.mass[idx]
        i += 1
    p.emitted[e] = i


@wp.kernel
def _count(p: Program, total: wp.array(dtype=int), ids: wp.array(dtype=wp.vec3i),
           shapes: wp.array(dtype=int), owners: wp.array(dtype=int)):
    """The first vertex exists on point, edge and face records."""
    i = wp.tid()
    if i == 0 and (total[0] < 0 or total[0] > ids.shape[0]):
        wp.atomic_max(p.errors, 0, 1)
    if i >= total[0]:
        return
    row = ids[i]
    world = row[0] // p.count
    if row[0] < 0 or world >= p.contacts.shape[0]:
        wp.atomic_max(p.errors, 0, 3)
        return
    shape = shapes[i]
    if shape < 0 or shape >= owners.shape[0]:
        wp.atomic_max(p.errors, world, 3)
        return
    if owners[shape] >= 0 and owners[shape] != world:
        wp.atomic_max(p.errors, world, 3)
        return
    for j in range(1, 3):
        if row[j] != -1 and (row[j] < 0 or row[j] // p.count != world):
            wp.atomic_max(p.errors, world, 3)
            return
    wp.atomic_add(p.contacts, world, 1)


@wp.kernel
def _peaks(total: wp.array(dtype=int), overflow: wp.array(dtype=int),
           vertices: wp.array(dtype=int), edges: wp.array(dtype=int), peaks: wp.array(dtype=int)):
    i = wp.tid()
    if i == 0:
        peaks[0] = wp.max(peaks[0], total[0])
        peaks[1] = wp.max(peaks[1], overflow[0])
    if i < vertices.shape[0] and vertices[i] > 0:
        wp.atomic_max(peaks, 2, vertices[i])
    if i < edges.shape[0] and edges[i] > 0:
        wp.atomic_max(peaks, 3, edges[i])


@wp.kernel
def _record(k: int, p: Program, q: wp.array(dtype=V), v: wp.array(dtype=V)):
    e, i = wp.tid()
    base = e*p.count
    n = p.cloth+4*p.emitted[e]
    if i == 0:
        p.stats[e, 2] = wp.max(p.stats[e, 2], float(p.contacts[e]))
    if i < p.count:
        x = q[base+i]
        speed = wp.length(v[base+i])
        if not wp.isfinite(x[0]+x[1]+x[2]+speed):
            wp.atomic_max(p.errors, e, 2)
        if i < n:
            wp.atomic_max(p.stats, e, wp.where(i < p.cloth, 0, 1), speed)
    if p.released[e] == 0 and i < p.pins.shape[0]:
        error = wp.length(wp.vec3d(q[base+p.pins[i]])-p.targets[k, i])
        wp.atomic_max(p.stats, e, 3, float(error))
    if (k+1)%10 == 0 and i < p.edges.shape[0]:
        edge = p.edges[i]
        if edge[1] < n:
            ratio = wp.length(q[base+edge[1]]-q[base+edge[0]])/p.lengths[i]
            wp.atomic_max(p.stats, e, wp.where(edge[0] < p.cloth, 4, 5), ratio)


def _trajectory(task, times):
    # Sample only prescribed, kinematic boundary inputs. Use the previous
    # pose rounded to Newton state precision to compute COM velocities.
    bodies = len(task.boundaries)
    poses = np.empty((len(times), bodies, 7))
    for k, t in enumerate(times):
        for name, j in task.boundaries.items():
            pos, quat = task.scene.pose(name, t)
            poses[k, j, :3], poses[k, j, 3:] = pos, quat
    previous = np.concatenate((task.model.body_q[:bodies].numpy()[None], poses[:-1].astype(np.float32)))
    speeds = np.empty((len(times), bodies, 6))
    for j in range(bodies):
        old, new = previous[:, j], poses[:, j]
        com = task.body_com[j]
        a, b = Rotation.from_quat(old[:, 3:]), Rotation.from_quat(new[:, 3:])
        speeds[:, j, :3] = (b.apply(com)+new[:, :3]-(a.apply(com)+old[:, :3]))/task.dt
        speeds[:, j, 3:] = (b*a.inv()).as_rotvec()/task.dt
    return poses, speeds


class DeviceTea:
    def __init__(self, task):
        self.device = task.model.device
        self.n = n = task.num_envs
        self.p = p = Program()
        p.count = len(task.all_rest)
        p.cloth = len(task.rest)
        p.dt = task.dt
        p.padding = task.cfg["collision"]["self_contact_margin_m"]+task.cfg["emission"]["clearance_m"]
        steps = int(np.ceil(task.cfg["sim"]["duration"]/task.dt))+1
        times = np.cumsum(np.full(steps, task.dt))
        source = np.array([task.source_time(t) for t in times])
        poses, velocities = _trajectory(task, source)
        # The demonstration opens the jaw at this point. A policy can
        # continue to squeeze past the nominal opening or release earlier.
        grip = task.cfg["grip"]
        opening = grip.get("open_source_time_s", task.cfg["cloth"].get("release_source_time_s"))
        p.release = len(source) if opening is None else int(np.searchsorted(source, opening))
        if task.grasp_object in task.boundaries:
            track = poses[:, task.boundaries[task.grasp_object]]
            targets = Rotation.from_quat(track[:, 3:]).as_matrix() @ task.pin_local.T
            targets = targets.transpose(0, 2, 1) + track[:, None, :3]
        else:
            targets = []
            for t in source:
                pos, rot = task.scene.pose(task.grasp_object, t)
                targets.append(Rotation.from_quat(rot).apply(task.pin_local)+pos)
        p.poses = wp.array(poses, dtype=wp.transform)
        p.speeds = wp.array(velocities, dtype=wp.spatial_vector)
        p.targets = wp.array(np.asarray(targets), dtype=wp.vec3d)
        p.times = wp.array(times, dtype=F)
        p.mass, p.inverse = task.model.particle_mass, task.model.particle_inv_mass
        p.pins = wp.array(task.pin_ids, dtype=int)
        p.pin_mass = wp.array(task.pin_mass, dtype=float)
        task.grip = grip_state = PatchGrip(
            task.model, [task.pin_ids], worlds=n, mass=[task.pin_mass],
            normal_n=grip.get("normal_n", 36.), friction=grip.get("friction", .65))
        p.released = grip_state.released
        self.projector = DeviceEdgeProjection(task.strain_limiter, n, device=self.device,
                                               inverse_mass=p.inverse, released=p.released)
        p.births = wp.array(task.birth_times, dtype=F)
        p.sites = wp.array(task.leaf_quad[None]+task.scene.arrays["tea_birth_positions_m"][:, None], dtype=V)
        p.velocity = wp.array(task.scene.arrays["tea_birth_velocities_m_s"], dtype=V)
        p.leaf_mass = wp.array(task.leaf_mass, dtype=float)
        p.emitted = wp.zeros(n, dtype=int)
        p.delay = wp.zeros(n, dtype=F)
        p.separation = wp.full(n, 1.e20, dtype=float)
        p.stats = wp.zeros((n, 6), dtype=float)
        p.contacts = wp.zeros(n, dtype=int)
        p.offset = wp.zeros(n, dtype=float)
        p.errors = wp.zeros(n, dtype=int)
        edges = task.strain_limiter.edges
        p.edges = wp.array(edges, dtype=wp.vec2i)
        lengths = np.linalg.norm(task.all_rest[edges[:, 0]]-task.all_rest[edges[:, 1]], axis=1)
        leaf = edges[:, 0] >= p.cloth
        a, b = (edges[leaf]-p.cloth).T % 4
        lengths[leaf] = np.linalg.norm(task.leaf_quad[a]-task.leaf_quad[b], axis=1)
        p.lengths = wp.array(lengths, dtype=float)
        self.initial = wp.clone(p.mass), wp.clone(p.inverse)
        self.k = 0
        self.projection = None
        self.peak = wp.zeros(4, dtype=int, device=self.device)

    def reset(self, task):
        self.k = 0
        task.time = 0.
        task.grip.reset()
        p = self.p
        wp.copy(p.mass, self.initial[0])
        wp.copy(p.inverse, self.initial[1])
        for buf in (p.released, p.delay, p.emitted, p.stats, p.contacts, p.errors, self.peak):
            buf.zero_()
        p.separation.fill_(1.e20)
        for state in (task.state_0, task.state_1):
            task.solver.reset(state)
        task.released = False
        task.emitted = task.max_contacts = 0
        task.max_emission_delay = task.max_cloth_speed = task.max_leaf_speed = task.max_pin_error = 0.
        task.max_stretch = task.max_leaf_stretch = 1.
        task.minimum_spawn_separation = np.inf

    def step(self, task, inputs=None):
        k, p = self.k, self.p
        if k >= len(p.times):
            raise RuntimeError("tea motion exhausted")
        s, other = task.state_0, task.state_1
        q, v = s.particle_q, s.particle_qd
        with wp.ScopedDevice(self.device):
            command = (inputs or {}).get("grip_normal_n")
            if command is None:
                task.grip.command.fill_(task.grip.default if k < p.release else 0.0)
            else:
                task.grip.set_force(command)
            task.grip.check(q, task.dt)
            wp.launch(_boundary, (self.n, p.poses.shape[1]), inputs=[k, p, s.body_q, s.body_qd])
            wp.launch(_grasp, (self.n, len(p.pins)), inputs=[k, p, q, v])
            wp.launch(_emit, self.n, inputs=[k, p, q, v, other.particle_q, other.particle_qd])
            task._integrate()
            if self.projection is None:
                with wp.ScopedCapture(device=self.device) as cap:
                    self.projector.project(q, v, task.dt)
                self.projection = cap.graph
            wp.capture_launch(self.projection)
            c = task.contacts
            p.contacts.zero_()
            wp.launch(_count, c.soft_contact_max, inputs=[p, c.soft_contact_count, c.soft_contact_indices,
                      c.soft_contact_shape, task.model.shape_world])
            wp.launch(_record, (self.n, max(p.count, len(p.edges))), inputs=[k, p, q, v])
        self.k += 1
        task.time += task.dt

    def audit(self, task):
        c = task.contacts
        info = task.solver.trimesh_collision_detector.collision_info
        a, b = info.vertex_colliding_triangles_count, info.edge_colliding_edges_count
        wp.launch(_peaks, max(len(a), len(b)), device=self.device, inputs=[
            c.soft_contact_count, task.solver.body_particle_contact_overflow_max, a, b, self.peak])

    def capacity(self, task):
        total, overflow, vertices, edges = map(int, self.peak.numpy())
        maximum = task.contacts.soft_contact_max
        if (total >= maximum or overflow or vertices > task.vertex_slots or edges > task.edge_slots):
            raise RuntimeError(f"tea contact storage exhausted, global {total}/{maximum}, body overflow {overflow}, "
                               f"vertex {vertices}/{task.vertex_slots}, edge {edges}/{task.edge_slots}")
        return dict(soft_peak=total, soft_capacity=maximum, body_overflow=overflow,
                    vertex_peak=vertices, vertex_slots=task.vertex_slots, edge_peak=edges, edge_slots=task.edge_slots)

    def diagnostic_rows(self):
        p = self.p
        return tuple(buf.numpy() for buf in (p.emitted, p.delay, p.separation, p.stats, p.errors, p.released))

    def observe(self, task, e=0, *, rows=None):
        if rows is None:
            rows = self.diagnostic_rows()
        emitted, delay, separation, stats, errors, released = rows
        task.released = bool(released[e])
        task.emitted = int(emitted[e])
        task.max_emission_delay = float(delay[e])
        task.minimum_spawn_separation = float(separation[e]) if task.emitted > 1 else np.inf
        speed, leaf, contacts, error, stretch, leaf_stretch = stats[e]
        task.max_cloth_speed = float(speed)
        task.max_leaf_speed = float(leaf)
        task.max_contacts = int(contacts)
        task.max_pin_error = float(error)
        task.max_stretch = max(1., float(stretch))
        task.max_leaf_stretch = max(1., float(leaf_stretch))
        if errors[e] or speed > 5 or leaf > 10:
            raise RuntimeError(f"invalid tea state or contact capacity in world {e}, speeds {speed} and {leaf}")
