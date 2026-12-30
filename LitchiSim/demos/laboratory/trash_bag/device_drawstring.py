"""CUDA drawstring boundary for the prescribed Panda/Sharpa hands.

The route is tabulated in gather and pull angle, independent of the shot
clock. Each world integrates its own channel, hem and payload on every
film substep. Coordinates are relative to the bin's base.
"""

import numpy as np
import warp as wp

from litchisim.engine.backend.custom.device import cuda_device

from . import shot
from .drawstring import (
    BRANCH_STIFFNESS, FOLD_DOWN, FOLD_LENGTH, FOLD_OUT, FOLD_STIFFNESS,
    KNOT_DRAG, LOAD_DAMPING, LOAD_STIFFNESS,
)


@wp.struct
class Load:
    gather: float
    pitch: float
    held: int
    rise: float
    speed: float
    contents: float
    velocity: float
    pull_n: float
    sling_n: float
    support_n: float
    lip: wp.vec4  # mirrored lip x, half width, z, unloaded free length per leg
    left: wp.vec3
    right: wp.vec3


def channel_table(hem, pins):
    """Sample Route B in configuration space, including the notch's outward bend.

    The two faces are mirror images with a common opening and pitch. Only
    the measured hands, never a frame number, determine where we sample.
    """
    samples, angles = 257, 5
    centers = np.empty((samples, 2), np.float32)
    lips = np.empty((samples, angles, 4), np.float32)
    targets = np.empty((samples, angles, len(pins), 3), np.float32)
    for i, lam in enumerate(np.linspace(0., 2., samples)):
        curve = hem.route.geometry("R", lam, None, 0.)["P"]
        mid = curve[len(curve) // 2]
        centers[i] = (mid - hem.origin)[[0, 2]]
        for j, pitch in enumerate(np.linspace(0., np.pi / 2, angles)):
            if lam <= 1. and j:
                # A sliding channel has no notch deflection.
                lips[i, j], targets[i, j] = lips[i, 0], targets[i, 0]
                continue
            right = mid + [np.cos(pitch), 0., np.sin(pitch)]
            left = right * [-1., 1., 1.]
            g = hem.route.geometry("R", lam, right, 0.)
            lips[i, j, :3] = g["lipA"] - hem.origin
            lips[i, j, 3] = .5 * (shot.STRING_L0 - g["H"])
            targets[i, j] = hem.targets(lam, {"L": left, "R": right}, 0.)[pins]
    return centers, lips, targets


@wp.func
def _index(x: float, count: int):
    f = wp.clamp(x, 0.0, 1.0) * float(count - 1)
    i = wp.min(int(f), count - 2)
    return i, f - float(i)


@wp.func
def _branch(d: wp.vec3, rest: float):
    length = wp.length(d)
    tension = BRANCH_STIFFNESS * wp.max(0.0, length - rest)
    return d * (tension / wp.max(length, 1.e-8)), tension


@wp.func
def _pinch(hand: wp.vec4, velocity: wp.vec3, sign: float, held: int, lip: wp.vec4, capacity: float):
    """Reaction on the channel, opposite to drawstring.cord_load on a knot."""
    center = wp.vec3(sign * lip[0], 0.0, lip[2])
    offset = wp.vec3(sign * FOLD_OUT, 0.0, -FOLD_DOWN)
    free = center + offset
    p = wp.vec3(hand[0], hand[1], hand[2])
    error = p - free
    if capacity > 0.0 and (held != 0 or wp.length(error) <= shot.CORD_RADIUS):
        span = wp.vec3(0.0, lip[1], 0.0)
        a, ta = _branch(p - center - span, lip[3])
        b, tb = _branch(p - center + span, lip[3])
        fold = FOLD_STIFFNESS * error / (1.0 + wp.dot(error, error) / (FOLD_LENGTH * FOLD_LENGTH))
        reaction = a + b + fold + KNOT_DRAG * velocity
        # A slipping bight unloads and returns to its free fold.
        if wp.length(reaction) <= capacity:
            return p, reaction[2], ta + tb, int(1)
    return free, float(0.0), float(0.0), int(0)


@wp.func
def _vertical(s: Load, cloth: float, mass: float, slack: float, dt: float):
    """Semi-implicit drag, then project the unilateral sling and base contacts."""
    h = cloth + dt * LOAD_DAMPING
    vh = (cloth * s.speed + dt * (s.pull_n - 9.81 * cloth - LOAD_STIFFNESS * s.rise)) / h
    vc = s.velocity - 9.81 * dt
    hem = s.rise + dt * vh
    load = s.contents + dt * vc
    sling = float(0.0)
    if hem > slack + wp.max(0.0, load):
        # When taut, equal and opposite impulses remove separating speed.
        load = wp.max(0.0, (h * (hem - slack) + mass * load) / (h + mass))
        sling = h * (hem - slack - load) / (dt * dt)
        hem = load + slack
    hem = wp.max(0.0, hem)
    load = wp.max(0.0, load)
    s.speed = (hem - s.rise) / dt
    s.velocity = (load - s.contents) / dt
    s.rise = hem
    s.contents = load
    s.sling_n = sling
    s.support_n = float(0.0)
    if load == 0.0:
        s.support_n = wp.max(0.0, mass * (s.velocity - vc) / dt - sling)
    return s


@wp.kernel(enable_backward=False)
def _integrate(
    clock: wp.array(dtype=float), dt: float, controls: wp.array3d(dtype=wp.vec4),
    centers: wp.array(dtype=wp.vec2), lips: wp.array2d(dtype=wp.vec4),
    cloth: float, drag: float, pad_ke: float, slack: float,
    mass: wp.array(dtype=float), friction: wp.array(dtype=float),
    states: wp.array(dtype=Load),
):
    w = wp.tid()
    s = states[w]
    f = wp.clamp((clock[0] + dt) * float(shot.FPS), 0.0, float(controls.shape[1] - 1))
    k = wp.min(int(f), controls.shape[1] - 2)
    pull = float(0.0)
    tension = float(0.0)
    mask = int(0)
    for side in range(2):
        a = controls[w, k, side]
        b = controls[w, k + 1, side]
        hand = wp.lerp(a, b, f - float(k))
        v = (b - a) * float(shot.FPS)
        squeeze = wp.max(0.0, 2.0 * shot.CORD_RADIUS - hand[3])
        point, up, axial, caught = _pinch(
            hand, wp.vec3(v[0], v[1], v[2]), float(2 * side - 1), s.held & (1 << side),
            s.lip, friction[w] * pad_ke * squeeze,
        )
        mask = mask | (caught << side)
        if side == 0:
            s.left = point
        else:
            s.right = point
        tension += axial
        pull += up
    s.held = mask
    s.pull_n = pull
    # A sliding, non-return channel: viscous resistance balances mean
    # branch tension until the seam and folded film reach the packing limit.
    s.gather = wp.min(2.0, s.gather + dt * 0.25 * tension / drag)
    s = _vertical(s, cloth, mass[w], slack, dt)
    i, u = _index(s.gather * 0.5, lips.shape[0])
    mid = wp.lerp(centers[i], centers[i + 1], u)
    if mask != 0:
        dx = (s.right[0] - s.left[0]) * 0.5 - mid[0]
        dz = (s.right[2] + s.left[2]) * 0.5 - mid[1] - s.rise
        s.pitch = wp.atan2(wp.max(0.0, dz), wp.max(1.e-8, dx)) * (2.0 / wp.pi)
    j, vfrac = _index(s.pitch, lips.shape[1])
    lo = wp.lerp(lips[i, j], lips[i, j + 1], vfrac)
    hi = wp.lerp(lips[i + 1, j], lips[i + 1, j + 1], vfrac)
    s.lip = wp.lerp(lo, hi, u) + wp.vec4(0.0, 0.0, s.rise, 0.0)
    states[w] = s


@wp.kernel(enable_backward=False)
def _drive(
    states: wp.array(dtype=Load), targets: wp.array3d(dtype=wp.vec3), pins: wp.array(dtype=int), stride: int,
    x0: wp.array(dtype=wp.vec3), x1: wp.array(dtype=wp.vec3),
    q0: wp.array(dtype=wp.transform), q1: wp.array(dtype=wp.transform),
    v0: wp.array(dtype=wp.spatial_vector), v1: wp.array(dtype=wp.spatial_vector),
):
    w, pin = wp.tid()
    s = states[w]
    i, u = _index(s.gather * 0.5, targets.shape[0])
    j, v = _index(s.pitch, targets.shape[1])
    lo = wp.lerp(targets[i, j, pin], targets[i, j + 1, pin], v)
    hi = wp.lerp(targets[i + 1, j, pin], targets[i + 1, j + 1, pin], v)
    p = wp.lerp(lo, hi, u) + wp.vec3(0.0, 0.0, s.rise)
    idx = w * stride + pins[pin]
    x0[idx] = p
    x1[idx] = p
    if pin == 0:
        q = wp.transform(wp.vec3(0.0, 0.0, s.contents), wp.quat_identity())
        vel = wp.spatial_vector(wp.vec3(0.0, 0.0, s.velocity), wp.vec3(0.0))
        q0[w] = q
        q1[w] = q
        v0[w] = vel
        v1[w] = vel


class Drawstring:
    """Independent mutable loads and measured FK controls for each CUDA world."""

    def __init__(self, hem, vertices, pins, spec, num_envs, device):
        self.device = cuda_device(device)
        self.spec, self.n = spec, num_envs
        self.cloth = 2 * shot.BAG_W * shot.BAG_H * spec.areal_density_kg_m2
        plan = hem.route.plan
        points = np.stack([plan["sides"][side]["pinch"] for side in "LR"], axis=1) - hem.origin
        gaps = plan["arms"]["pinch_gap_m"]
        controls = np.concatenate((points, gaps[..., None]), axis=2).astype(np.float32)
        centers, lips, targets = channel_table(hem, vertices)
        initial = np.zeros(num_envs, dtype=Load.numpy_dtype())
        initial["lip"] = lips[0, 0]
        initial["left"] = [-lips[0, 0, 0] - FOLD_OUT, 0., lips[0, 0, 2] - FOLD_DOWN]
        initial["right"] = initial["left"] * [-1., 1., 1.]
        initial["support_n"] = 9.81 * spec.contents_mass_kg
        with wp.ScopedDevice(self.device):
            self.mass = wp.full(num_envs, spec.contents_mass_kg, dtype=float)
            self.friction = wp.full(num_envs, spec.grip_friction, dtype=float)
            self.controls = wp.array(np.tile(controls, (num_envs, 1, 1, 1)), dtype=wp.vec4)
            self.centers = wp.array(centers, dtype=wp.vec2)
            self.lips = wp.array(lips, dtype=wp.vec4)
            self.targets = wp.array(targets, dtype=wp.vec3)
            self.pins = wp.array(pins, dtype=int)
            self.initial = wp.array(initial, dtype=Load)
            self.state = wp.clone(self.initial)

    def integrate(self, clock, dt):
        s = self.spec
        wp.launch(_integrate, self.n, device=self.device, inputs=[
            clock, dt, self.controls, self.centers, self.lips, self.cloth, s.channel_drag_n_s,
            s.pad_stiffness_n_m, s.sling_slack_m, self.mass, self.friction, self.state,
        ])

    def drive(self, states, stride):
        a, b = states
        wp.launch(_drive, (self.n, len(self.pins)), device=self.device, inputs=[
            self.state, self.targets, self.pins, stride, a.particle_q, b.particle_q,
            a.body_q, b.body_q, a.body_qd, b.body_qd,
        ])

    def reset(self):
        wp.copy(self.state, self.initial)
