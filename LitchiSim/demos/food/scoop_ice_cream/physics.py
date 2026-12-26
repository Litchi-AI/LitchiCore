"""Soft serve as one Newton implicit-MPM volume in a rigid paper cup, cut by a rigid kinematic spoon."""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation
import warp as wp

from litchisim.engine.backend.custom.device import cuda_device
from litchisim.engine.backend.newton_mpm import MPMMaterialSpec, NewtonMPMSolver, ParticleVolumeSpec

from .geometry import cup_inner_radius, cup_mesh, in_bowl_cavity, in_bowl_shell, spoon_bowl_mesh, spoon_handle_mesh


def cup_lip(cup):
    """The rolled paper lip as (major radius, centre height, tube radius) in the cup frame."""
    return cup['top_radius']-cup['wall']/2+.0004, cup['height']-.0004, .0011


@wp.kernel(enable_backward=False)
def _check_finite(x: wp.array(dtype=wp.vec3), v: wp.array(dtype=wp.vec3), failed: wp.array(dtype=int)):
    i = wp.tid()
    if not wp.isfinite(x[i]) or not wp.isfinite(v[i]):
        wp.atomic_max(failed, 0, 1)


@wp.kernel(enable_backward=False)
def _trace_rim(points: wp.array(dtype=wp.vec3), origin: wp.vec3, floor_radius: float, slope: float,
               rim: wp.vec3, cup_height: float, clearance: float,
               previous: wp.array(dtype=wp.vec2), over: wp.array(dtype=int), leak: wp.array(dtype=int)):
    """Track the outward crossing of the rolled rim at each native step.

    The rim's crown is at its major radius. Require the samples on both
    sides of that radius to clear the *top* of the bead. Re-entry inside
    the cup clears that evidence. A wall exit without proof latches.
    """
    i = wp.tid()
    p = points[i] - origin
    radius = wp.sqrt(p[0] * p[0] + p[1] * p[1])
    height = p[2]
    inner = floor_radius + slope * wp.clamp(height, 0.0, cup_height)
    prev = previous[i]
    if radius <= inner:
        over[i] = 0
    elif prev[0] <= rim[0] and radius > rim[0] and wp.min(prev[1], height) > rim[1] + rim[2]:
        over[i] = 1
    if radius > inner + clearance and height < cup_height and over[i] == 0:
        leak[i] = 1
    previous[i] = wp.vec2(radius, height)


class CupAndSpoon:
    """MPM model extension: the fixed cup and the spoon whose pose comes from ``pose(t)`` (the robot's spoon path).

    ``audit(state, t)``, when set, runs before every native substep (finite checks, spoon force history).
    """

    def __init__(self, cfg, pose):
        self.cfg, self.pose = cfg, pose
        self.time = 0.
        self.audit = None

    def add_to_builder(self, builder, newton):
        import trimesh
        cup, spoon = self.cfg['cup'], self.cfg['spoon']

        def shape(body, mesh, mu, margin):
            builder.add_shape_mesh(body, mesh=newton.Mesh(np.asarray(mesh.vertices, np.float32),
                                                          np.asarray(mesh.faces, np.int32).reshape(-1)),
                                   cfg=newton.ModelBuilder.ShapeConfig(mu=mu, margin=margin, has_particle_collision=True,
                                                                      has_shape_collision=False))
        self.cup = builder.add_body(xform=wp.transform(wp.vec3(*cup['position']), wp.quat_identity()), label='cup')
        shape(self.cup, cup_mesh(cup), cup['friction'], cup['margin'])
        major, height, minor = cup_lip(cup)
        lip = trimesh.creation.torus(major, minor, major_sections=160, minor_sections=16)
        lip.apply_translation([0., 0., height])
        shape(self.cup, lip, cup['friction'], cup['margin'])
        # A spilled particle meets the same board as the paper cup. The
        # Newton ground plane is a further 35 mm below the board surface.
        board = self.cfg['board']
        center = np.array(board['center']) - cup['position']
        plank = trimesh.creation.box(extents=board['size'])
        plank.apply_translation(center)
        shape(self.cup, plank, board['friction'], 0.)
        self.spoon = builder.add_body(label='spoon')
        shape(self.spoon, spoon_bowl_mesh(spoon), spoon['friction'], spoon['margin'])
        shape(self.spoon, spoon_handle_mesh(spoon), spoon['friction'], spoon['margin'])

    def bind(self, model, state_0, state_1):
        # Use the tray demo's prescribed-boundary convention. Compute FK
        # once at setup, including the warmup; no evolving rigid state is
        # copied back to the host for prescribed motion.
        import newton
        sim = self.cfg['sim']
        dt = sim['dt']/sim['substeps']
        frames = int(round(sim['duration']*self.cfg['render']['fps']))
        duration = max(sim['duration'], frames/self.cfg['render']['fps'])
        count = int(np.ceil(duration/sim['dt']) + round(sim['warmup_seconds']/sim['dt']))*sim['substeps'] + 1
        self.com = model.body_com.numpy()[self.spoon].astype(float)
        staging = newton.State()
        staging.body_q = state_0.body_q.to('cpu')
        staging.body_qd = state_0.body_qd.to('cpu')
        q = np.empty((count, model.body_count, 7), np.float32)
        v = np.empty((count, model.body_count, 6), np.float32)
        for i in range(count):
            self.write(staging, i*dt, dt)
            q[i], v[i] = staging.body_q.numpy(), staging.body_qd.numpy()
        self.poses = wp.array(q, dtype=wp.transform, device=model.device)
        self.velocities = wp.array(v, dtype=wp.spatial_vector, device=model.device)
        self.index = 0
        self.failed = wp.zeros(1, dtype=int, device=model.device)
        cup = self.cfg['cup']
        count = len(state_0.particle_q)
        self.over = wp.zeros(count, dtype=int, device=model.device)
        self.leak = wp.zeros(count, dtype=int, device=model.device)
        self.rim_parameters = [
            wp.vec3(*cup['position']), cup['bottom_radius']-cup['wall'],
            (cup['top_radius']-cup['bottom_radius'])/cup['height'], wp.vec3(*cup_lip(cup)),
            cup['height'], cup['margin']+self.cfg['audit']['penetration_m'],
            wp.zeros(count, dtype=wp.vec2, device=model.device), self.over, self.leak,
        ]
        self._apply_pose(state_0)
        self._apply_pose(state_1)

    def _apply_pose(self, state):
        wp.copy(state.body_q, self.poses[self.index])
        wp.copy(state.body_qd, self.velocities[self.index])

    def write(self, state, t, dt):
        T, previous = self.pose(t), self.pose(t-dt)
        q = state.body_q.numpy()
        q[self.spoon, :3] = T[:3, 3]
        q[self.spoon, 3:] = Rotation.from_matrix(T[:3, :3]).as_quat()
        state.body_q.assign(q)
        # Newton's spatial velocity is (linear velocity of the centre of mass, angular velocity).
        qd = state.body_qd.numpy()
        qd[self.spoon, :3] = (T[:3, :3] @ self.com+T[:3, 3]-previous[:3, :3] @ self.com-previous[:3, 3])/dt
        qd[self.spoon, 3:] = Rotation.from_matrix(T[:3, :3] @ previous[:3, :3].T).as_rotvec()/dt
        qd[self.cup] = 0.
        state.body_qd.assign(qd)

    def trace_rim(self, state):
        wp.launch(_trace_rim, dim=len(state.particle_q),
                  inputs=[state.particle_q, *self.rim_parameters], device=state.particle_q.device)

    def before_substep(self, state, dt):
        self.trace_rim(state)
        if self.audit is not None:
            self.audit(state, self.time)
        wp.launch(_check_finite, dim=len(state.particle_q),
                  inputs=[state.particle_q, state.particle_qd, self.failed],
                  device=state.particle_q.device)
        self.index += 1
        self.time = self.index*dt
        self._apply_pose(state)


class IceCreamMPM(NewtonMPMSolver):
    """Samples the cup fill and the tapered spiral above it on a jittered lattice."""

    cup = None
    fill = None

    @classmethod
    def apply_material(cls, model, material):
        """The shared homogeneous spec plus Newton's internal friction and Jp hardening/softening attributes.

        Set before the solver is built: Newton caches its hardening/dilatancy feature flags at construction.
        Strength scales with h = sinh(-k ln Jp) (Jp clamped to <= 1): the intact frozen network starts compacted at
        Jp0 with h(Jp0) = 1; plastic dilation (an opening crack) drives Jp to 1 and the strength to zero.
        """
        NewtonMPMSolver.apply_material(model, material)
        fill = cls.fill
        k = float(fill['hardening'])
        model.mpm.friction.fill_(float(fill['internal_friction']))
        model.mpm.hardening.fill_(k)
        model.mpm.hardening_rate.fill_(float(fill['hardening_rate']))
        model.mpm.softening_rate.fill_(float(fill['softening_rate']))
        model.mpm.dilatancy.fill_(float(fill['dilatancy']))
        if k > 0:
            model.mpm.particle_Jp.fill_(float(np.exp(-np.arcsinh(1.)/k)))

    @classmethod
    def emit_volume(cls, builder, spec, *, voxel_size, particles_per_cell, seed):
        cup, fill = cls.cup, cls.fill
        swirl = fill['swirl']
        spacing = voxel_size/particles_per_cell
        rng = np.random.default_rng(seed)
        r = cup['top_radius']
        x = np.arange(-r+spacing/2, r, spacing)
        z = np.arange(cup['floor']+spacing/2, fill['fill_height']+swirl['height']+swirl['tube_radius'], spacing)
        points = np.stack(np.meshgrid(x, x, z, indexing='ij'), axis=-1).reshape(-1, 3)
        # A quarter-spacing jitter avoids lattice-aligned shear bands; the top keeps the lid's slight unevenness.
        points += (rng.random(points.shape)-.5)*.5*spacing
        radius = np.hypot(points[:, 0], points[:, 1])
        top = fill['fill_height']+fill['top_relief']*np.cos(radius/r*np.pi)
        keep = (radius < cup_inner_radius(cup, points[:, 2])-fill['wall_gap']) & (points[:, 2] < top)
        keep &= points[:, 2] > cup['floor']+fill['wall_gap']
        # Union with an extruded, tapering helical rope (the stress-free initial volume; it then moves under native
        # MPM forces only).
        from scipy.spatial import cKDTree
        u = np.linspace(0., 1., 1200)
        theta = 2*np.pi*swirl['turns']*u
        radius = swirl['radius']*(1-u)
        centres = np.c_[radius*np.cos(theta), radius*np.sin(theta), fill['fill_height']+swirl['height']*u]
        distance, index = cKDTree(centres).query(points)
        tube = swirl['tube_radius']*(1-.82*u[index]**3)
        # A six-fluted dispensing nozzle leaves broad longitudinal ridges.
        radial_axis = np.c_[np.cos(theta), np.sin(theta), np.zeros_like(theta)]
        tangent = np.gradient(centres, axis=0)
        tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
        binormal = np.cross(tangent, radial_axis)
        binormal /= np.linalg.norm(binormal, axis=1, keepdims=True)
        normal = np.cross(binormal, tangent)
        delta = points-centres[index]
        angle = np.arctan2(np.einsum('ij,ij->i', delta, binormal[index]), np.einsum('ij,ij->i', delta, normal[index]))
        tube *= 1+swirl['flute_depth']*np.cos(6*angle)
        rope = distance < tube
        # The lowest turn meets the fill inside the cup, never the paper.
        rope &= (points[:, 2] >= cup['height']+.0015) | (
            np.hypot(points[:, 0], points[:, 1]) < cup_inner_radius(cup, points[:, 2])-fill['wall_gap'])
        points = points[keep | rope]+np.asarray(cup['position'])
        mass = spacing**3*spec.density
        builder.add_particles(pos=points.tolist(), vel=np.zeros_like(points).tolist(),
                              mass=[mass]*len(points), radius=[spacing/2]*len(points))
        return len(points)


def build_solver(cfg, pose, *, device='cuda:0'):
    sim, ice = cfg['sim'], cfg['ice_cream']
    if sim['dt'] <= 0 or sim['substeps'] < 1 or ice['density'] <= 0:
        raise ValueError('timing and density must be positive')
    wp.config.use_precompiled_headers = False
    # Resolve the two sides of thin spoon and cup walls separately before
    # Warp compiles Newton's collision kernels. This constant is process-wide.
    from newton._src.solvers.implicit_mpm import rasterized_collisions
    if not hasattr(rasterized_collisions, '_CLOSEST_POINT_NORMAL_EPSILON'):
        raise RuntimeError('This thin-wall scene requires Newton 1.7 closest-face normal control')
    rasterized_collisions._CLOSEST_POINT_NORMAL_EPSILON = wp.constant(
        min(cfg['cup']['wall'], cfg['spoon']['thickness'])/8.)
    boundary = CupAndSpoon(cfg, pose)
    # Avoid leaking material settings to a second rollout in this process.
    class ConfiguredCup(IceCreamMPM):
        cup = cfg['cup']
        fill = ice

    volume = ParticleVolumeSpec(center=tuple(cfg['cup']['position']), radius_xy=cfg['cup']['top_radius'],
                                half_height=ice['fill_height']/2, shape='cylinder', density=ice['density'])
    material = MPMMaterialSpec(**{k: ice[k] for k in MPMMaterialSpec.__dataclass_fields__ if k in ice})
    with wp.ScopedDevice(cuda_device(device)):
        solver = ConfiguredCup(volume, material, dt=sim['dt'], substeps=sim['substeps'], extensions=(boundary,),
                             **cfg['solver'])
        # Collider order can change when inserting shapes. Map adhesion
        # through the native owner indices rather than assuming an order.
        adhesion = {boundary.cup: cfg['cup']['adhesion'], boundary.spoon: cfg['spoon']['adhesion']}
        values = [adhesion.get(int(i), 0.) for i in solver.solver.collider_body_index.numpy()]
        solver.solver.setup_collider(collider_adhesion=values,
                                     body_mass=wp.zeros_like(solver.model.body_mass), body_q=solver.state_0.body_q)
    solver.boundary = boundary
    return solver


class Audit:
    """Checks on native state: finite values, particles inside the spoon steel or through the cup, spoon force."""

    def __init__(self, cfg, solver):
        self.cfg, self.solver = cfg, solver
        self._above_inside_rim = False
        self._over_rim = False

    def spoon_force(self, state, dt):
        """Native collider reaction on the spoon (N, world frame) over the last substep."""
        impulses, positions, ids = self.solver.solver.collect_collider_impulses(state)
        body_of = self.solver.solver.collider_body_index.numpy()
        ids = ids.numpy()
        impulses = impulses.numpy()
        mask = (ids >= 0) & (ids < len(body_of))
        mask[mask] = body_of[ids[mask]] == self.solver.boundary.spoon
        return impulses[mask].sum(axis=0)/dt

    def cup_counts(self, points):
        """Count observed wall exits separately from crumbs carried over the open rim."""
        cup = self.cfg['cup']
        q = points - np.asarray(cup['position'])
        z = q[:, 2]
        radial = np.hypot(q[:, 0], q[:, 1])
        inner = cup_inner_radius(cup, np.clip(z, 0, cup['height']))
        major, height, minor = cup_lip(cup)
        above = z > height + minor
        beyond_lip = radial > major + minor
        # An outward crossing is clear of the rolled lip only when both samples
        # are above its top. Returning inside clears that particle's history.
        self._over_rim = ((self._over_rim & (radial > inner)) |
                          (self._above_inside_rim & above & beyond_lip))
        self._above_inside_rim = above & ~beyond_lip
        outside = (radial > inner + cup['margin'] + self.cfg['audit']['penetration_m']) & (z < cup['height'])
        depth = radial - inner
        wall = (z > cup['floor']) & (z < cup['height']) & (depth > 0) & (depth < cup['wall'])
        lip = np.hypot(radial - major, z - height) < minor
        # Keep the old frame-only observation as a diagnostic. A particle
        # can travel more than a centimetre between two 24 Hz video frames.
        boundary = self.solver.boundary
        native_over = boundary.over.numpy().astype(bool)
        return dict(cup_escaped=int(np.count_nonzero(boundary.leak.numpy())),
                    cup_frame_unresolved=int((outside & ~self._over_rim).sum()),
                    cup_spilled_over_rim=int((outside & native_over).sum()),
                    cup_wall_overlapping=int(wall.sum()), cup_lip_overlapping=int(lip.sum()))

    def record(self, state, time):
        # Include the post-integration state, also at the final frame.
        self.solver.boundary.trace_rim(state)
        p = state.particle_q.numpy()
        v = state.particle_qd.numpy()
        if self.solver.boundary.failed.numpy()[0] or not (np.isfinite(p).all() and np.isfinite(v).all()):
            raise RuntimeError(f'nonfinite ice cream state at {time:.4f}s')
        T = self.solver.boundary.pose(time)
        local = (p-T[:3, 3]) @ T[:3, :3]
        near = np.abs(local).max(axis=1) < .08
        # Particle centres inside the actual bowl shell (not eroded by a tolerance).
        inside = in_bowl_shell(local[near], self.cfg['spoon'])
        return dict(time=float(time), spoon_penetrating=int(inside.sum()), **self.cup_counts(p),
                    max_speed=float(np.linalg.norm(v, axis=1).max()))


def scoop_measures(points, cfg, T):
    """Mass held in the spoon's bowl (native particles, spoon frame)."""
    spacing = cfg['solver']['voxel_size']/cfg['solver']['particles_per_cell']
    held = in_bowl_cavity((np.asarray(points)-T[:3, 3]) @ T[:3, :3], cfg['spoon'])
    return dict(held_particles=int(held.sum()), held_mass_g=float(held.sum()*spacing**3*cfg['ice_cream']['density']*1e3),
                finite=bool(np.isfinite(points).all()))
