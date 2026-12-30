"""Interpolate measured Sharpa boundaries and integrate all contact substeps on CUDA."""
import numpy as np
import warp as wp

from .device_control import _tool_pose


@wp.kernel(enable_backward=False)
def _drive(previous: wp.array(dtype=wp.transformd), target: wp.array(dtype=wp.transformd),
           center: wp.array(dtype=wp.vec3d), fraction: wp.float64, dt: wp.float64,
           pose: wp.array2d(dtype=float), velocity: wp.array2d(dtype=float)):
    i = wp.tid()
    p0 = wp.transform_get_translation(previous[i])
    p1 = wp.transform_get_translation(target[i])
    q0 = wp.normalize(wp.transform_get_rotation(previous[i]))
    q1 = wp.normalize(wp.transform_get_rotation(target[i]))
    delta = wp.normalize(q1 * wp.quat_inverse(q0))
    if delta[3] < wp.float64(0.):
        delta = -delta
    axis = wp.vec3d(delta[0], delta[1], delta[2])
    length = wp.length(axis)
    rotation = q0
    omega = wp.vec3d()
    if length > wp.float64(0.):
        axis = axis / length
        angle = wp.float64(2.) * wp.atan2(length, delta[3])
        rotation = wp.normalize(wp.quat_from_axis_angle(axis, angle * fraction) * q0)
        omega = axis * (angle / dt)
    p = p0 + (p1 - p0) * fraction
    # As in Newton, the linear velocity is that of the body's COM.
    v = (p1 - p0) / dt + wp.cross(omega, wp.quat_rotate(rotation, center[i]))
    for k in range(3):
        pose[i, k] = float(p[k])
        velocity[i, k] = float(v[k])
        velocity[i, k+3] = float(omega[k])
    for k in range(4):
        pose[i, k+3] = float(rotation[k])


@wp.kernel(enable_backward=False)
def _load(matrix: wp.array2d(dtype=wp.vec3), index: int, steps: int, out: wp.array2d(dtype=wp.float64)):
    # These matrices are small. Linear order matches the original force
    # reduction and a single thread avoids nondeterministic atomics.
    total = wp.vec3()
    magnitude = float(0.)
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            pair = matrix[i, j]
            total += pair
            magnitude += wp.length(pair)
    for k in range(3):
        out[index, k] += wp.float64(total[k] / float(steps))
    out[index, 3] += wp.float64(magnitude / float(steps))


@wp.kernel(enable_backward=False)
def _record_pose(body: wp.array(dtype=wp.transform), tool: int, stride: int,
                 out: wp.array2d(dtype=wp.float64)):
    """Keep the solved tool pose at the start of each policy integration tick."""
    e = wp.tid()
    pose = body[e * stride + tool]
    x, q = wp.transform_get_translation(pose), wp.transform_get_rotation(pose)
    for k in range(3):
        out[2 * e, k] = wp.float64(x[k])
    for k in range(4):
        out[2 * e + 1, k] = wp.float64(q[k])


@wp.kernel(enable_backward=False)
def _material_edge(body: wp.array(dtype=wp.transform), fruit: int, tool: int, origin: wp.vec3d,
                   profile: wp.array(dtype=wp.vec3d), last: wp.array(dtype=wp.vec3),
                   row: int, edges: wp.array2d(dtype=wp.vec3)):
    i = wp.tid()
    if row == 1:
        last[i] = wp.vec3(wp.transform_point(_tool_pose(body[tool]), profile[i]))
    # The native observation quantizes world positions to float32 before
    # computing relative displacements. Keep this order at the cut boundary.
    delta = last[i] - wp.transform_get_translation(body[fruit])
    q = wp.normalize(wp.quatd(wp.transform_get_rotation(body[fruit])))
    edges[row, i] = wp.vec3(wp.quat_rotate_inv(q, wp.vec3d(delta)) + origin)


@wp.kernel(enable_backward=False)
def _record_overflow(flags: wp.array(dtype=int), result: wp.array(dtype=int)):
    result[0] = result[0] | flags[0] | flags[1]


class ContactStep:
    """A new graph belongs to each immutable contact topology."""

    def __init__(self, world, poses):
        self.device = world.solver.state_0.body_q.device
        if not self.device.is_cuda:
            raise ValueError("cooperative contact requires CUDA")
        self.overflow = None
        if world.cfg.get("rl", {}).get("enabled", False):
            s = world.solver
            kind = s.solver.ObservableKind
            s.observables = s.solver.observables({kind.CONTACT_F, kind.OVERFLOW}, contacts=s.contacts)
            self.overflow = wp.zeros(1, dtype=int, device=self.device)
        self.steps = int(world.options.get("substeps", 4))
        self.names = tuple(world.driven_names)
        self.com = wp.array([world.driven_com[k] for k in self.names], dtype=wp.vec3d, device=self.device)
        self.previous = wp.array(self._pack(poses), dtype=wp.transformd, device=self.device)
        self.target = wp.empty_like(self.previous)
        self.kinematic = world.solver.kinematic_buffers(world.driven_indices)
        self.sensors = tuple(world.solver.contact_sensors)
        if len(self.sensors) != 12:
            raise ValueError("expected ten fingertips, palm and fruit sensors")
        self.loads = wp.zeros((len(self.sensors), 4), dtype=wp.float64, device=self.device)
        if not world.separated:
            self.origin = wp.vec3d(*world.initial_center)
            self.profile = wp.array(world.cut_profile, dtype=wp.vec3d, device=self.device)
            points = world.cut_profile.astype(np.float64) @ world.knife_pose[:3, :3].T + world.knife_pose[:3, 3]
            self.last = wp.array(points, dtype=wp.vec3, device=self.device)
            self.edges = wp.empty((2, len(points)), dtype=wp.vec3, device=self.device)
        self.graphs = {}
        self.warm = False

    def _pack(self, poses):
        return np.asarray([(*poses[name][0], *poses[name][1]) for name in self.names], dtype=np.float64)

    def _substeps(self, world):
        s = world.solver
        self.loads.zero_()
        obj = int(s._body_indices[world.fruit_indices[0]])
        tool = int(s._body_indices[world.knife_index])
        if not world.separated:
            wp.launch(_material_edge, len(self.profile), device=self.device, inputs=[
                s.state_0.body_q, obj, tool, self.origin, self.profile, self.last, 0, self.edges])
        for sub in range(self.steps):
            wp.launch(_drive, dim=len(self.names), device=self.device,
                      inputs=[self.previous, self.target, self.com, (sub+1)/self.steps,
                              world.dt, *self.kinematic])
            s.apply_kinematic_buffers(world.driven_indices)
            s.sync_kinematics()
            s.step()
            if self.overflow is not None:
                wp.launch(_record_overflow, 1, device=self.device,
                          inputs=[s.observables.overflow, self.overflow])
            if world.separated:
                for body in world.fruit_indices:
                    s.damp_body_velocity(
                        body,
                        linear_damping=float(world.options.get("fragment_linear_damping", .6)),
                        angular_damping=float(world.options.get("fragment_angular_damping", 1.)),
                    )
            s.update_contact_sensors()
            for i, name in enumerate(self.sensors):
                wp.launch(_load, dim=1, device=self.device,
                          inputs=[s.contact_sensors[name].force_matrix, i, self.steps, self.loads])
        if not world.separated:
            wp.launch(_material_edge, len(self.profile), device=self.device, inputs=[
                s.state_0.body_q, obj, tool, self.origin, self.profile, self.last, 1, self.edges])
        wp.copy(self.previous, self.target)

    def advance(self, world, controller):
        s = world.solver
        # Warm on the first real interval. For odd substep counts each
        # direction of the double buffer needs its own graph.
        if not self.warm:
            self._substeps(world)
            self.warm = True
        else:
            key = s.state_0.body_q.ptr
            if key not in self.graphs:
                with wp.ScopedCapture(device=self.device) as capture:
                    self._substeps(world)
                self.graphs[key] = capture.graph
            elif self.steps % 2:
                s.state_0, s.state_1 = s.state_1, s.state_0
            wp.capture_launch(self.graphs[key])
        controller.feedback(self.loads)
