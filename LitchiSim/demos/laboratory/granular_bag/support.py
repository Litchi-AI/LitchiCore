"""Support reactions for the freely suspended MPM / cloth bag."""

import numpy as np
import warp as wp


@wp.kernel(enable_backward=False)
def _centers(pins: wp.array(dtype=wp.vec3), split: int, centers: wp.array(dtype=wp.vec3)):
    side = wp.tid()
    a = wp.where(side == 0, 0, split)
    b = wp.where(side == 0, split, pins.shape[0])
    center = wp.vec3(0.0)
    for j in range(a, b):
        center += pins[j]
    centers[side] = center / float(b - a)


@wp.kernel(enable_backward=False)
def _resultant(q: wp.array(dtype=wp.vec3), v: wp.array(dtype=wp.vec3),
               previous: wp.array(dtype=wp.vec3), gravity: wp.vec3, dt: float,
               mass: wp.array(dtype=float), feedback: wp.array(dtype=wp.vec3),
               jaw: wp.array(dtype=wp.vec3), wrench: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    # F_support = dP/dt - weight - force exerted by the fill on the cloth.
    f = mass[i] * ((v[i] - previous[i]) / dt - gravity) - feedback[i]
    previous[i] = v[i]
    origin = (jaw[0] + jaw[1]) * 0.5
    wp.atomic_add(wrench, 0, f)
    wp.atomic_add(wrench, 1, wp.cross(q[i] - origin, f))


@wp.kernel(enable_backward=False)
def _distribute(wrench: wp.array(dtype=wp.vec3), jaw: wp.array(dtype=wp.vec3),
                mu: float, command: wp.array(dtype=float), released: wp.array(dtype=int),
                demand: wp.array(dtype=float), peak: wp.array(dtype=float)):
    # The pads oppose along the span. Balance the transverse force and
    # moment about its midpoint. An individual pad carries the full load
    # after its opposite lets go. Torsion about the span is unconstrained.
    span = jaw[1] - jaw[0]
    size = wp.max(wp.length(span), 1.0e-6)
    axis = span / size
    force = wrench[0] - axis * wp.dot(wrench[0], axis)
    couple = wp.cross(wrench[1], axis) / size
    left = released[0]
    right = released[1]
    for i in range(2):
        load = wp.length(0.5 * force + wp.where(i == 0, -1.0, 1.0) * couple)
        if left != 0 or right != 0:
            load = wp.length(force)
        if released[i] != 0:
            demand[i] = 0.0
        else:
            demand[i] = load
            peak[i] = wp.max(peak[i], load)
            if (not wp.isfinite(load) or not wp.isfinite(command[i]) or
                    command[i] <= 0.0 or load > mu * command[i] or size <= 1.0e-6):
                released[i] = 1


class SuspendedGrip:
    """One feedback interval of lag. Assumes no other external support."""

    def __init__(self, mass, split, spec, device):
        self.split = split
        self.device = device
        self.gravity = wp.vec3(*spec.gravity)
        self.friction = spec.grip_friction
        with wp.ScopedDevice(device):
            self.command = wp.full(2, float(spec.grip_normal_n), dtype=float)
            self.mass = wp.array(np.asarray(mass, np.float32), dtype=float)
            self.previous = wp.zeros(len(mass), dtype=wp.vec3)
            self.centers = wp.zeros(2, dtype=wp.vec3)
            self.wrench = wp.zeros(2, dtype=wp.vec3)
            self.released = wp.zeros(2, dtype=int)
            self.demand = wp.zeros(2, dtype=float)
            self.peak = wp.zeros(2, dtype=float)

    def set_force(self, value):
        if not isinstance(value, wp.array) or value.shape != (2,) or value.device != self.device or value.dtype != wp.float32:
            raise ValueError(f"expected two float32 grip normal forces on {self.device}")
        wp.copy(self.command, value)

    def check(self, state, jaw, feedback, dt):
        wp.launch(_centers, 2, device=self.device, inputs=[jaw, self.split, self.centers])
        self.wrench.zero_()
        wp.launch(_resultant, len(self.mass), device=self.device, inputs=[
            state.particle_q, state.particle_qd, self.previous, self.gravity, dt, self.mass, feedback,
            self.centers, self.wrench])
        wp.launch(_distribute, 1, device=self.device, inputs=[
            self.wrench, self.centers, self.friction, self.command, self.released, self.demand, self.peak])
