"""Torque control for wrist goals issued by MuJoCo Warp hand sequences."""

import numpy as np
import warp as wp


@wp.struct
class Arm:
    mount: int
    actuators: wp.array(dtype=int)
    joints: wp.array(dtype=int)
    dofs: wp.array(dtype=int)
    origin: wp.vec3
    basis: wp.mat33
    gain: float
    damping: float


def bind(hand, device):
    model = hand.world.model
    joint_ids = np.array([model.joint(n).id for n in hand.drive_names])
    a = Arm()
    a.mount = hand.mount
    a.actuators = wp.array(hand.act, dtype=int, device=device)
    a.joints = wp.array(joint_ids, dtype=int, device=device)
    a.dofs = wp.array(model.jnt_dofadr[joint_ids], dtype=int, device=device)
    a.origin = wp.vec3(*hand.origin)
    a.basis = wp.mat33(*hand.basis.ravel())
    a.gain, a.damping = getattr(hand, "wrist_gains", (18000.0, 330.0))
    return a


@wp.kernel(enable_backward=False)
def effort(
    a: Arm,
    ctrl: wp.array2d(dtype=float),
    center: wp.array2d(dtype=wp.vec3),
    orientation: wp.array2d(dtype=wp.mat33),
    axis: wp.array2d(dtype=wp.vec3),
    pivot: wp.array2d(dtype=wp.vec3),
    v: wp.array2d(dtype=float),
    bias: wp.array2d(dtype=float),
    stats: wp.array2d(dtype=float),
):
    # The staged controller supplies a Cartesian request in the arm slots.
    # Replace all seven slots with motor torques before MuJoCo actuation.
    e = wp.tid()
    delta = wp.vec3()
    angle = wp.vec3()
    for k in range(3):
        delta[k] = ctrl[e, a.actuators[k]]
        angle[k] = ctrl[e, a.actuators[k + 3]]
    qx = wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), angle[0])
    qy = wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), angle[1])
    qz = wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), angle[2])
    goal = wp.quat_to_matrix(qx * qy * qz) * a.basis
    dq = wp.quat_from_matrix(goal * wp.transpose(orientation[e, a.mount]))
    if dq[3] < 0.0:
        dq = -dq
    xyz = wp.vec3(dq[0], dq[1], dq[2])
    turn = wp.normalize(xyz) * (2.0 * wp.atan2(wp.length(xyz), dq[3]))
    wrist = center[e, a.mount]
    error = a.origin + delta - wrist
    linear = wp.vec3()
    angular = wp.vec3()
    for k in range(7):
        j = a.joints[k]
        omega = axis[e, j] * v[e, a.dofs[k]]
        angular += omega
        linear += wp.cross(omega, wrist - pivot[e, j])
    f = a.gain * error - a.damping * linear
    m = 180.0 * turn - 10.0 * angular
    stats[e, 0] = wp.max(stats[e, 0], wp.length(error))
    for k in range(7):
        j = a.joints[k]
        i = a.dofs[k]
        tau = bias[e, i] + wp.dot(axis[e, j], m + wp.cross(wrist - pivot[e, j], f))
        limit = 87.0 if k < 4 else 12.0
        out = wp.clamp(tau, -limit, limit)
        ctrl[e, a.actuators[k]] = out
        stats[e, 1] = wp.max(stats[e, 1], wp.abs(out))
        stats[e, 2] = wp.max(stats[e, 2], wp.abs(v[e, i]))


def command(servo, data, num_envs, device):
    arm, stats = servo
    wp.launch(
        effort,
        num_envs,
        inputs=[
            arm,
            data.ctrl,
            data.xpos,
            data.xmat,
            data.xaxis,
            data.xanchor,
            data.qvel,
            data.qfrc_bias,
            stats,
        ],
        device=device,
    )
