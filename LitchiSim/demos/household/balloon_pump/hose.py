"""Two-ended rubber hose using Newton's elastic cable joints and VBD."""
from __future__ import annotations

import numpy as np
import warp as wp
from litchisim.engine.backend.custom.device import cuda_device


@wp.kernel
def _check_rod(q: wp.array(dtype=wp.transform), lengths: wp.array(dtype=float),
               reference: wp.array(dtype=wp.vec3), stride: int, peak: wp.array2d(dtype=float)):
    e, j = wp.tid()
    i = e * stride + j
    x = wp.transform_point(q[i], wp.vec3(0.0, 0.0, -0.5 * lengths[j]))
    y = wp.transform_point(q[i], wp.vec3(0.0, 0.0, 0.5 * lengths[j]))
    a = x
    b = y
    if j == 0:
        wp.atomic_max(peak, e, 0, wp.length(x - reference[0]))
    else:
        a = 0.5 * (x + wp.transform_point(q[i - 1], wp.vec3(0.0, 0.0, 0.5 * lengths[j - 1])))
    if j + 1 == lengths.shape[0]:
        wp.atomic_max(peak, e, 0, wp.length(y - reference[j + 1]))
        wp.atomic_max(peak, e, 3, wp.length(wp.transform_get_translation(q[i + 2]) - reference[j + 1]))
    else:
        b = 0.5 * (y + wp.transform_point(q[i + 1], wp.vec3(0.0, 0.0, -0.5 * lengths[j + 1])))
    strain = wp.abs(wp.length(b - a) / lengths[j] - 1.0)
    if not wp.isfinite(strain):
        peak[e, 1] = 1.0
    wp.atomic_max(peak, e, 1, strain)
    wp.atomic_max(peak, e, 2, -wp.min(a[2], b[2]))


def resting_centerline(start: np.ndarray, end: np.ndarray, count: int) -> np.ndarray:
    """Route a slack hose with its terminal bend above the hanging balloon."""
    start, end = np.asarray(start, dtype=float), np.asarray(end, dtype=float)
    span = end[0] - start[0]
    low_z = min(start[2], end[2]) - 0.17
    middle = np.asarray([start[0] + 0.53 * span, start[1] - 0.10, low_z])
    controls = [
        [start, start + [0.075, -0.015, 0], middle - [0.10, 0, -0.01], middle],
        [middle, middle + [0.10, 0, -0.01], end - [0.09, 0, -0.075], end],
    ]
    t = np.linspace(0, 1, 201)[:, None]
    curves = []
    for a, b, c, d in controls:
        curves.append((1-t)**3*a + 3*(1-t)**2*t*b + 3*(1-t)*t**2*c + t**3*d)
    dense = np.concatenate([curves[0], curves[1][1:]])
    distance = np.r_[0, np.cumsum(np.linalg.norm(np.diff(dense, axis=0), axis=1))]
    samples = np.linspace(0, distance[-1], count)
    return np.column_stack([np.interp(samples, distance, dense[:, axis]) for axis in range(3)]).astype(np.float32)


class FlexibleHose:
    """Simulate a hollow rubber hose with clamped ends and table contact.

    Capsule segments carry the annular wall mass. Joint stiffnesses are derived
    from EA/L and EI/L; Newton owns stretch, bend, twist and contact integration.
    The centerline curve initializes the slack routing, not a motion target.
    """

    def __init__(self, start, end, *, radius: float, dt: float, config: dict, stand=None, num_envs=1):
        import newton
        import warp as wp

        self.dt = float(dt)
        self.substeps = int(config.get('substeps', 3))
        segments = int(config.get('segments', 48))
        wall = float(config.get('wall_thickness_m', 0.0012))
        young = float(config.get('young_modulus_pa', 8.0e5))
        density = float(config.get('density_kg_m3', 1100))
        if segments < 8 or self.substeps < 1 or not 0 < wall < radius or min(young, density, self.dt) <= 0:
            raise ValueError('invalid flexible hose geometry or material')
        self.initial = resting_centerline(start, end, segments + 1)
        self.lengths = np.linalg.norm(np.diff(self.initial, axis=0), axis=1)
        self.radius = float(radius)
        inner = radius - wall
        area = np.pi * (radius**2 - inner**2)
        moment = np.pi * (radius**4 - inner**4) / 4
        segment_length = float(self.lengths.mean())
        self.material = dict(axial_stiffness_n_m=young * area / segment_length,
                             bend_stiffness_nm=young * moment / segment_length,
                             density_kg_m3=density, wall_thickness_m=wall)
        positions = [wp.vec3(*p) for p in self.initial]
        rod = newton.Rod(points=positions, radius=radius)
        quats = [wp.quat(*map(float, q)) for q in rod.quaternions]
        builder = newton.ModelBuilder()
        builder.rigid_gap = 0.001
        builder.add_ground_plane()
        shape = newton.ModelBuilder.ShapeConfig(
            # Capsule endcaps overlap neighboring segments. Compensate their
            # volume so the total mass represents the hollow rubber wall.
            density=density * (1 - (inner / radius)**2) / (1 + 4 * radius / (3 * segment_length)), mu=0.7,
            ke=5.0e4, kd=10.0,
        )
        bodies, _ = builder.add_rod(
            rod=rod, cfg=shape,
            stretch_stiffness=self.material['axial_stiffness_n_m'],
            stretch_damping=1.0, bend_stiffness=self.material['bend_stiffness_nm'],
            bend_damping=float(config.get('bend_damping_nms', 0.002)),
            label='rubber_hose',
        )
        first_anchor = builder.add_body(xform=wp.transform(positions[0], quats[0]), is_kinematic=True, label='pump_outlet')
        last_anchor = builder.add_body(xform=wp.transform(positions[-1], quats[-1]), is_kinematic=True, label='balloon_neck')
        if stand is not None:
            stand.add_colliders(builder, last_anchor, wp.transform(positions[-1], quats[-1]),
                                newton.ModelBuilder.ShapeConfig(density=0.0, mu=0.7, ke=5.0e4, kd=10.0))
        # These two clamps close constraints across the rod/anchor articulations;
        # Newton keeps loop-closing joints outside the articulation trees.
        builder.add_joint_fixed(
            parent=first_anchor, child=bodies[0],
            child_xform=wp.transform(wp.vec3(0, 0, -0.5 * float(self.lengths[0])), wp.quat_identity()),
            label='hose_pump_clamp',
        )
        builder.add_joint_fixed(
            parent=last_anchor, child=bodies[-1],
            child_xform=wp.transform(wp.vec3(0, 0, 0.5 * float(self.lengths[-1])), wp.quat_identity()),
            label='hose_balloon_clamp',
        )
        builder.color()
        if isinstance(num_envs, bool) or not isinstance(num_envs, int) or num_envs < 1:
            raise ValueError('sim.num_envs must be a positive integer')
        if list(bodies) != list(range(segments)) or last_anchor != segments + 1:
            raise ValueError('hose bodies must precede their two fixed anchors')
        device = config.get('device', 'auto')
        self.device = cuda_device('cuda:0' if device == 'auto' else device)
        self.num_envs = num_envs
        if num_envs > 1:
            batch = newton.ModelBuilder()
            batch.rigid_gap = builder.rigid_gap
            batch.replicate(builder, num_envs)
            builder = batch
        with wp.ScopedDevice(self.device):
            self.model = builder.finalize(device=self.device)
            self.solver = newton.solvers.SolverVBD(self.model, iterations=int(config.get('iterations', 12)),
                                                   rigid_body_contact_buffer_size=128)
            self.state = self.model.state()
            self.next_state = self.model.state()
            self.control = self.model.control()
            self.pipeline = newton.CollisionPipeline(self.model, rigid_contact_max=max(8192, num_envs * (segments + 6) * 4))
            self.contacts = self.pipeline.contacts()
        self.bodies = np.asarray(bodies, dtype=int)
        self.stand = stand
        self.end_anchor = last_anchor
        self.max_endpoint_error = 0.0
        self.max_segment_strain = 0.0
        self._first = self.state
        self.graphs = {}
        self._lengths = wp.array(self.lengths, dtype=float, device=self.device)
        self._reference = wp.array(self.initial, dtype=wp.vec3, device=self.device)
        self.peak = wp.zeros((num_envs, 4), dtype=float, device=self.device)
        self.settle_steps = round(float(config.get('settle_seconds', 0.8)) / self.dt)
        self._settle()

    def _settle(self):
        self.peak.zero_()
        for _ in range(self.settle_steps):
            self.step()
        self.peak.zero_()
        self.peak[:, 2:3].fill_(-1.0e6)
        self.max_endpoint_error = self.max_segment_strain = 0.0
        self.settled = self.points()

    def reset(self):
        with wp.ScopedDevice(self.device):
            self.solver.reset(self.state)
            self._settle()

    def _advance(self):
        for _ in range(self.substeps):
            self.state.clear_forces()
            self.pipeline.collide(self.state, self.contacts)
            self.solver.step(self.state, self.next_state, self.control, self.contacts, self.dt / self.substeps)
            self.state, self.next_state = self.next_state, self.state
        wp.launch(_check_rod, (self.num_envs, len(self.lengths)),
                  inputs=[self.state.body_q, self._lengths, self._reference, len(self.lengths) + 2, self.peak])

    def step(self):
        # With an odd number of substeps, the next tick starts in the other state.
        first = self.state is self._first
        if first not in self.graphs:
            with wp.ScopedDevice(self.device):
                with wp.ScopedCapture(device=self.device) as capture:
                    self._advance()
                self.graphs[first] = capture.graph
        elif self.substeps % 2:
            self.state, self.next_state = self.next_state, self.state
        wp.capture_launch(self.graphs[first])

    def points(self):
        from scipy.spatial.transform import Rotation

        poses = self.state.body_q[:len(self.lengths)].numpy()
        half_axes = Rotation.from_quat(poses[:, 3:]).apply(
            np.column_stack([np.zeros(len(poses)), np.zeros(len(poses)), 0.5 * self.lengths])
        )
        starts = poses[:, :3] - half_axes
        ends = poses[:, :3] + half_axes
        points = np.concatenate([starts[:1], 0.5 * (ends[:-1] + starts[1:]), ends[-1:]])
        if not np.isfinite(points).all():
            raise AssertionError('hose state became nonfinite')
        error = float(np.max(np.linalg.norm(points[[0, -1]] - self.initial[[0, -1]], axis=1)))
        strain = float(np.max(np.abs(np.linalg.norm(np.diff(points, axis=0), axis=1) / self.lengths - 1)))
        self.max_endpoint_error = max(self.max_endpoint_error, error)
        self.max_segment_strain = max(self.max_segment_strain, strain)
        return points.astype(np.float32)

    def verify(self):
        points = self.points()
        peak = self.peak.numpy()
        if (not np.isfinite(peak).all() or peak[:, 0].max() > 0.001 or peak[:, 1].max() > 0.05
                or peak[:, 2].max() > 0.002 - self.radius or peak[:, 3].max() > 1e-6):
            raise AssertionError(f'hose batch constraint error {peak.max(0)}')
        if self.max_endpoint_error > 0.001 or self.max_segment_strain > 0.05:
            raise AssertionError(f'hose constraints exceeded tolerance: ends={self.max_endpoint_error}, strain={self.max_segment_strain}')
        if points[:, 2].min() < self.radius - 0.002:
            raise AssertionError('hose penetrated the table')
        support = self.stand.verify(self.state.body_q[self.end_anchor:self.end_anchor+1].numpy()[0]) if self.stand is not None else None
        return dict(backend='Newton VBD elastic rod', segments=len(self.lengths),
                    length_m=float(self.lengths.sum()), minimum_z_m=float(points[:, 2].min()),
                    endpoint_error_m=self.max_endpoint_error, maximum_segment_strain=self.max_segment_strain,
                    gravity_settlement_m=float(np.max(np.linalg.norm(self.settled - self.initial, axis=1))),
                    batch_peak=peak.max(0).tolist(), device=str(self.model.device), material=self.material, support=support)
