"""Force-limited path drive for a blade under measured snow contact impulses."""

import numpy as np
from scipy.spatial.transform import Rotation
import warp as wp

from litchisim.engine.backend.custom.device import cuda_device


@wp.func
def _pose(track: wp.array(dtype=wp.transform), scale: float, phase: float):
    x = wp.clamp(phase * scale, 0.0, float(track.shape[0] - 1))
    k = wp.min(int(x), track.shape[0] - 2)
    a = x - float(k)
    return wp.transform(wp.lerp(wp.transform_get_translation(track[k]),
                                wp.transform_get_translation(track[k+1]), a),
                        wp.quat_slerp(wp.transform_get_rotation(track[k]),
                                      wp.transform_get_rotation(track[k+1]), a))


@wp.func
def _twist(start: wp.transform, end: wp.transform, dt: float):
    v = (wp.transform_get_translation(end) - wp.transform_get_translation(start)) / dt
    delta = wp.transform_get_rotation(end) * wp.quat_inverse(wp.transform_get_rotation(start))
    if delta[3] < 0.0:
        delta = -delta
    imag = wp.vec3(delta[0], delta[1], delta[2])
    length = wp.length(imag)
    omega = imag * (2.0 * wp.atan2(length, delta[3]) / wp.max(length, 1.0e-12) / dt)
    return wp.spatial_vector(v, omega)


@wp.kernel(enable_backward=False)
def _advance(track: wp.array(dtype=wp.transform), scale: float, dt: float, duration: float,
             stall: float, tau: float, lever: float, frozen: int,
             phase: wp.array(dtype=float), rate: wp.array(dtype=float), command: wp.array(dtype=float),
             peak: wp.array(dtype=float), linear: wp.array(dtype=wp.vec3), angular: wp.array(dtype=wp.vec3),
             body: int, q: wp.array(dtype=wp.transform), other: wp.array(dtype=wp.transform),
             v: wp.array(dtype=wp.spatial_vector), other_v: wp.array(dtype=wp.spatial_vector)):
    e = wp.tid()
    s = phase[e]
    pose = _pose(track, scale, s)
    # Generalized impulse by virtual work. Angular impulses from the grid
    # are about the world origin, not the blade origin.
    twist = _twist(pose, _pose(track, scale, s + dt), dt)
    vel = wp.spatial_top(twist)
    omega = wp.spatial_bottom(twist)
    speed = wp.sqrt(wp.dot(vel, vel) + lever * lever * wp.dot(omega, omega))
    j = linear[e]
    moment = angular[e] - wp.cross(wp.transform_get_translation(pose), j)
    along = (wp.dot(j, vel) + wp.dot(moment, omega)) / wp.max(speed, 1.0e-4)
    # Normalized force-speed curve F = stall * (command - rate).
    # Implicit damping, one-way brake and the audited speed limit.
    r = float(0.0)
    if frozen == 0 and s < duration:
        u = wp.clamp(command[e], 0.0, 1.0)
        r = wp.clamp((tau * rate[e] + dt * u + along / stall) / (tau + dt), 0.0, 1.0)
        # A zero command applies a finite holding brake. It can still slip
        # when a downhill impulse exceeds the actuator's rated static load.
        if u == 0.0:
            r = wp.clamp((tau * rate[e] + along / stall - dt) / tau, 0.0, 1.0)
        peak[e] = wp.max(peak[e], wp.abs(along) / dt)
    end = wp.min(s + r * dt, duration)
    actual = _twist(pose, _pose(track, scale, end), dt)
    # Newton advances from the beginning of the substep in project_outside.
    q[body + e] = pose
    other[body + e] = pose
    v[body + e] = actual
    other_v[body + e] = actual
    rate[e] = r
    phase[e] = end


class PathDrive:
    """One phase and motor per environment, sharing the nominal FK path."""

    def __init__(self, pose_fn, duration, params, device, worlds=1):
        self.device = cuda_device(device)
        self.n = worlds
        self.duration = float(duration)
        self.stall = float(params["stall_force_n"])
        self.tau = float(params["time_constant_s"])
        self.lever = float(params["rotation_radius_m"])
        hz = float(params["sample_hz"])
        values = self.duration, self.stall, self.tau, self.lever, hz
        if not np.isfinite(values).all() or min(values) <= 0 or worlds < 1:
            raise ValueError("positive duration, drive parameters and world count required")
        intervals = int(np.ceil(hz * self.duration))
        self.scale = intervals / self.duration
        p, R = zip(*(pose_fn(t) for t in np.linspace(0.0, self.duration, intervals+1)))
        track = np.column_stack((p, Rotation.from_matrix(np.asarray(R)).as_quat()))
        with wp.ScopedDevice(self.device):
            self.track = wp.array(track, dtype=wp.transform)
            self.phase = wp.zeros(worlds, dtype=float)
            self.rate = wp.zeros(worlds, dtype=float)
            self.command = wp.ones(worlds, dtype=float)
            self.peak = wp.zeros(worlds, dtype=float)

    def reset(self):
        self.phase.zero_()
        self.rate.zero_()
        self.command.fill_(1.0)
        self.peak.zero_()

    def set_command(self, value):
        if not isinstance(value, wp.array) or value.shape != (self.n,) or value.dtype != wp.float32 or value.device != self.device:
            raise ValueError(f"expected {self.n} float32 drive fractions on {self.device}")
        wp.copy(self.command, value)

    def advance(self, dt, frozen, linear, angular, body, state, other):
        wp.launch(_advance, self.n, device=self.device, inputs=[
            self.track, self.scale, dt, self.duration, self.stall, self.tau, self.lever, int(frozen),
            self.phase, self.rate, self.command, self.peak, linear, angular,
            body, state.body_q, other.body_q, state.body_qd, other.body_qd])


@wp.kernel(enable_backward=False)
def blade_mask(track: wp.array(dtype=wp.transform), scale: float, phase: wp.array(dtype=float),
               points: wp.array(dtype=wp.vec3), bounds: wp.vec3, mask: wp.array(dtype=int)):
    i = wp.tid()
    x = wp.transform_point(wp.transform_inverse(_pose(track, scale, phase[i // (points.shape[0] // phase.shape[0])])), points[i])
    mask[i] = int(x[0] > -bounds[0] - 0.02 and x[0] < 0.02 and wp.abs(x[1]) < 0.5 * bounds[1] + 0.02
                  and x[2] > -0.01 and x[2] < bounds[2] + 0.12)


@wp.kernel(enable_backward=False)
def _reduce(impulses: wp.array(dtype=wp.vec3), positions: wp.array(dtype=wp.vec3),
            colliders: wp.array(dtype=int), bodies: wp.array(dtype=int),
            linear: wp.array(dtype=wp.vec3), angular: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    c = colliders[i]
    if c >= 0 and c < bodies.shape[0]:
        e = bodies[c]
        if e >= 0 and e < linear.shape[0]:
            wp.atomic_add(linear, e, impulses[i])
            wp.atomic_add(angular, e, wp.cross(positions[i], impulses[i]))


class BladeLoads:
    """Reduce Newton impulses for a model with one blade body per world."""

    def __init__(self, model):
        self.device = model.device
        self.linear = wp.zeros(model.body_count, dtype=wp.vec3, device=self.device)
        self.angular = wp.zeros_like(self.linear)

    def measure(self, solver, state):
        self.linear.zero_()
        self.angular.zero_()
        j, p, c = solver.collect_collider_impulses(state)
        wp.launch(_reduce, len(j), device=self.device,
                  inputs=[j, p, c, solver.collider_body_index, self.linear, self.angular])
