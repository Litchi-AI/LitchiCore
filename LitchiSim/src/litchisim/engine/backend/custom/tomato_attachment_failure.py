"""GPU response of compliant breakable bonds on a prescribed support.

One thread per attachment. The caller supplies the endpoint's condensed
6-by-6 stiffness and damping in the support frame. Force acts at the junction.
Newton receives the moment about the child's centre of mass. The support is
a kinematic boundary, so its actuator absorbs the opposite reaction.
"""

from __future__ import annotations

import numpy as np
import warp as wp


def tension_peel_load(force, axis, break_force_N, compression_friction):
    """Scalar reference. The axis is a unit vector from the support to the fruit."""
    tension = -float(np.dot(force, axis))
    shear = float(np.linalg.norm(force + tension * axis))
    peel = max(0.0, shear - compression_friction * max(0.0, -tension))
    return float(np.hypot(max(0.0, tension), peel) / break_force_N)


@wp.struct
class Bond:
    parent: int
    child: int
    command: int
    anchor: wp.vec3
    point: wp.vec3
    axis: wp.vec3
    rest: wp.quat
    stiffness: wp.spatial_matrix
    damping: wp.spatial_matrix
    strength: float
    friction: float


@wp.struct
class Failure:
    raw: float
    filtered: float
    overload_s: float
    detached: int
    force_N: float
    torque_Nm: float


@wp.func
def _rotvec(q: wp.quat):
    qn = wp.normalize(q)
    if qn[3] < 0.0:
        qn = -qn
    v = wp.vec3(qn[0], qn[1], qn[2])
    mag = wp.length(v)
    if mag < 1.0e-7:
        return 2.0 * v
    return v * (2.0 * wp.atan2(mag, qn[3]) / mag)


@wp.func
def _failure(
    load: float, previous: Failure, armed: int, dt: float, alpha: float, duration: float
):
    state = Failure()
    state.raw = load
    state.filtered = previous.filtered + alpha * (load - previous.filtered)
    if armed != 0 and state.filtered >= 1.0:
        state.overload_s = previous.overload_s + dt
        if state.overload_s + 1.0e-6 * duration >= duration:
            state.detached = 1
    return state


@wp.kernel
def _elastic(
    bonds: wp.array(dtype=Bond),
    q: wp.array(dtype=wp.transform),
    state: wp.array(dtype=Failure),
    elastic: wp.array(dtype=wp.spatial_vector),
):
    i = wp.tid()
    if state[i].detached != 0:
        elastic[i] = wp.spatial_vector()
        return
    b = bonds[i]
    parent = q[b.parent]
    child = q[b.child]
    rp = wp.transform_get_rotation(parent)
    rc = wp.transform_get_rotation(child)
    elastic[i] = b.stiffness * wp.spatial_vector(
        wp.quat_rotate_inv(
            rp,
            wp.transform_point(child, b.point) - wp.transform_point(parent, b.anchor),
        ),
        _rotvec(wp.quat_inverse(rp) * rc * wp.quat_inverse(b.rest)),
    )


@wp.kernel
def _solve(
    bonds: wp.array(dtype=Bond),
    q: wp.array(dtype=wp.transform),
    qd: wp.array(dtype=wp.spatial_vector),
    com: wp.array(dtype=wp.vec3),
    armed: wp.array(dtype=int),
    dt: float,
    alpha: float,
    duration: float,
    state: wp.array(dtype=Failure),
    forces: wp.array(dtype=wp.vec3),
    torques: wp.array(dtype=wp.vec3),
):
    i = wp.tid()
    b = bonds[i]
    if state[i].detached != 0:
        forces[b.command] = wp.vec3()
        torques[b.command] = wp.vec3()
        return
    parent = q[b.parent]
    child = q[b.child]
    rp = wp.transform_get_rotation(parent)
    rc = wp.transform_get_rotation(child)
    point = wp.transform_point(child, b.point)
    anchor = wp.transform_point(parent, b.anchor)
    arm = point - wp.transform_point(child, com[b.child])
    parent_arm = point - wp.transform_point(parent, com[b.parent])
    omega = wp.spatial_bottom(qd[b.child])
    parent_omega = wp.spatial_bottom(qd[b.parent])
    v = wp.spatial_top(qd[b.child]) + wp.cross(omega, arm)
    vp = wp.spatial_top(qd[b.parent]) + wp.cross(parent_omega, parent_arm)
    delta = wp.spatial_vector(
        wp.quat_rotate_inv(rp, point - anchor),
        _rotvec(wp.quat_inverse(rp) * rc * wp.quat_inverse(b.rest)),
    )
    velocity = wp.spatial_vector(
        wp.quat_rotate_inv(rp, v - vp), wp.quat_rotate_inv(rp, omega - parent_omega)
    )
    response = b.stiffness * delta + b.damping * velocity
    # The spring reaction opposes extension. Compression suppresses peeling.
    f = wp.spatial_top(response)
    axial = wp.dot(f, b.axis)
    shear = wp.length(f - axial * b.axis)
    peel = wp.max(0.0, shear - b.friction * wp.max(0.0, -axial))
    tension = wp.max(0.0, axial)
    load = wp.sqrt(tension * tension + peel * peel) / b.strength
    next_state = _failure(load, state[i], armed[i], dt, alpha, duration)
    force = -wp.quat_rotate(rp, f)
    torque = wp.cross(arm, force) - wp.quat_rotate(rp, wp.spatial_bottom(response))
    next_state.force_N = wp.length(force)
    next_state.torque_Nm = wp.length(torque)
    state[i] = next_state
    if next_state.detached != 0:
        force = wp.vec3()
        torque = wp.vec3()
    forces[b.command] = force
    torques[b.command] = torque


class AttachmentBatch:
    """Persistent device buffers for disjoint child bodies and command slots."""

    def __init__(
        self, bonds, *, device, dt, ema_s, overload_s,
        worlds=1, body_stride=None, command_stride=None,
    ):
        self.device = wp.get_device(device)
        if not self.device.is_cuda:
            raise ValueError("The production attachment path requires a CUDA device")
        if not bonds or not all(
            np.isfinite(x) and x > 0 for x in (dt, ema_s, overload_s)
        ):
            raise ValueError(
                "Expected attachments with positive finite timing parameters"
            )
        if len({b.command for b in bonds}) != len(bonds) or len(
            {b.child for b in bonds}
        ) != len(bonds):
            raise ValueError("Each bond needs a separate child and command slot")
        self.body_count = max(max(b.parent, b.child) for b in bonds) + 1
        self.command_count = max(b.command for b in bonds) + 1
        for b in bonds:
            if min(b.parent, b.child, b.command) < 0 or b.parent == b.child:
                raise ValueError("Invalid parent, child or command index")
            if (
                not b.strength > 0
                or not np.isfinite(b.strength)
                or not b.friction >= 0
                or not np.isfinite(b.friction)
            ):
                raise ValueError(
                    "Expected a positive break force and nonnegative compression friction"
                )
            if not np.isclose(np.linalg.norm(list(b.axis)), 1.0):
                raise ValueError("Each break axis must be a unit vector")
        if worlds < 1:
            raise ValueError("Expected at least one world")
        if worlds > 1:
            if (body_stride is None or body_stride < self.body_count
                    or command_stride is None or command_stride < self.command_count):
                raise ValueError("Each world needs disjoint body and command slots")
            # Offset only the immutable template at setup. Each copy gets
            # its own strength, arming flags, release and load history.
            template = wp.array(bonds, dtype=Bond, device="cpu").numpy()
            tiled = np.tile(template, (worlds, 1))
            offsets = np.arange(worlds, dtype=np.int32)[:, None]
            tiled["parent"] += offsets * body_stride
            tiled["child"] += offsets * body_stride
            tiled["command"] += offsets * command_stride
            self.body_count += (worlds - 1) * body_stride
            self.command_count += (worlds - 1) * command_stride
            bonds = tiled.ravel()
        self.bonds = wp.array(bonds, dtype=Bond, device=self.device)
        self.state = wp.zeros(len(bonds), dtype=Failure, device=self.device)
        self.armed = wp.zeros(len(bonds), dtype=int, device=self.device)
        self.elastic = wp.zeros(len(bonds), dtype=wp.spatial_vector, device=self.device)
        self.dt = dt
        self.alpha = float(-np.expm1(-dt / ema_s))
        self.duration = overload_s

    def reset(self):
        self.state.zero_()
        self.armed.zero_()
        self.elastic.zero_()

    def measure_elastic(self, q):
        """Evaluate the elastic tip response at the post-contact display pose."""
        if len(q) < self.body_count:
            raise ValueError("Attachment body index outside pose buffer")
        wp.launch(
            _elastic,
            dim=len(self.bonds),
            inputs=(self.bonds, q, self.state),
            outputs=(self.elastic,),
            device=self.device,
        )
        return self.elastic

    def step(self, q, qd, com, forces, torques):
        if min(len(q), len(qd), len(com)) < self.body_count:
            raise ValueError("Attachment body index outside rigid state")
        if min(len(forces), len(torques)) < self.command_count:
            raise ValueError("Attachment command index outside wrench buffers")
        wp.launch(
            _solve,
            dim=len(self.bonds),
            inputs=(
                self.bonds,
                q,
                qd,
                com,
                self.armed,
                self.dt,
                self.alpha,
                self.duration,
            ),
            outputs=(self.state, forces, torques),
            device=self.device,
        )
