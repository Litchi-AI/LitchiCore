"""Double-precision FK and damped least-squares IK for one seven-axis FR3 chain.

Targets are flange transforms in world space. The calibration and reference
angles are read at setup, in the actual workcell and mount convention.
"""

from scipy.spatial.transform import Rotation
import warp as wp

wp.set_module_options({"enable_backward": False})
D = wp.float64
Joints = wp.types.vector(length=7, dtype=D)
Jacobian = wp.types.matrix(shape=(6, 7), dtype=D)


@wp.struct
class Arm:
    anchors: wp.array(dtype=wp.vec3d)
    axes: wp.array(dtype=wp.vec3d)
    flange: wp.transformd
    reference: Joints
    lower: Joints
    upper: Joints


def arm_from_carrier(kin, side, device):
    """Snapshot one live calibration from the source FR3 MuJoCo carrier."""
    if side not in ("left", "right"):
        raise ValueError("expected a left or right arm")
    arm = Arm()
    link = getattr(kin, side + "_link8_id")
    joints = getattr(kin, "_" + side + "_joints")
    data = kin.carrier_data
    base = Rotation.from_matrix(data.xmat[link].reshape(3, 3))
    arm.flange = wp.transformd(wp.vec3d(*data.xpos[link]), wp.quatd(*base.as_quat()))
    arm.reference = Joints(*data.qpos[getattr(kin, "_" + side + "_qadr")])
    arm.lower = Joints(*getattr(kin, "_" + side + "_lo"))
    arm.upper = Joints(*getattr(kin, "_" + side + "_hi"))
    arm.anchors = wp.array(data.xanchor[joints], dtype=wp.vec3d, device=device)
    arm.axes = wp.array(data.xaxis[joints], dtype=wp.vec3d, device=device)
    return arm


@wp.func
def forward(arm: Arm, q: Joints):
    # Rotate the reference chain around the current world-space hinges.
    r = wp.quatd(D(0.0), D(0.0), D(0.0), D(1.0))
    p = wp.vec3d()
    jac = Jacobian()
    for j in range(7):
        axis = wp.quat_rotate(r, arm.axes[j])
        origin = p + wp.quat_rotate(r, arm.anchors[j])
        for i in range(3):
            jac[i, j] = origin[i]
            jac[i + 3, j] = axis[i]
        delta = wp.quat_from_axis_angle(axis, q[j] - arm.reference[j])
        p = origin + wp.quat_rotate(delta, p - origin)
        r = delta * r
    flange = wp.transformd(p, r) * arm.flange
    end = wp.transform_get_translation(flange)
    for j in range(7):
        anchor = wp.vec3d(jac[0, j], jac[1, j], jac[2, j])
        ax = wp.vec3d(jac[3, j], jac[4, j], jac[5, j])
        v = wp.cross(ax, end - anchor)
        for i in range(3):
            jac[i, j] = v[i]
    return flange, jac


@wp.func
def _damped_step(jac: Jacobian, position: wp.vec3d, rotation: wp.vec3d):
    # J^T (J J^T + damping^2 I)^-1 error, by Cholesky on the 6x6 SPD matrix.
    a = jac * wp.transpose(jac)
    x = wp.spatial_vectord(position[0], position[1], position[2], rotation[0], rotation[1], rotation[2])
    for i in range(6):
        a[i, i] += D(0.006) * D(0.006)
        for j in range(i + 1):
            v = a[i, j]
            for k in range(j):
                v -= a[i, k] * a[j, k]
            if j == i:
                a[i, i] = wp.sqrt(v)
            else:
                a[i, j] = v / a[j, j]
                x[i] -= a[i, j] * x[j]
        x[i] = x[i] / a[i, i]
    for i in range(5, -1, -1):
        for j in range(i + 1, 6):
            x[i] -= a[j, i] * x[j]
        x[i] = x[i] / a[i, i]
    return wp.transpose(jac) * x


@wp.func
def joint_max(values: Joints):
    maximum = D(0.0)
    for j in range(7):
        maximum = wp.max(wp.abs(values[j]), maximum)
    return maximum


@wp.func
def solve(arm: Arm, target: wp.transformd, seed: Joints, iterations: int):
    q = Joints()
    for j in range(7):
        q[j] = wp.clamp(seed[j], arm.lower[j], arm.upper[j])
    pos = wp.vec3d()
    rot = wp.vec3d()
    for step in range(iterations):
        flange, jac = forward(arm, q)
        pos = wp.transform_get_translation(target) - wp.transform_get_translation(flange)
        dq = wp.transform_get_rotation(target) * wp.quat_inverse(wp.transform_get_rotation(flange))
        if dq[3] < D(0.0):
            dq = -dq
        vec = wp.vec3d(dq[0], dq[1], dq[2])
        mag = wp.length(vec)
        rot = vec * (D(2.0) * wp.atan2(mag, dq[3]) / wp.max(mag, D(1.0e-25)))
        if wp.length(pos) <= D(2.e-5) and wp.length(rot) <= D(2.e-4):
            break
        delta = _damped_step(jac, pos, rot)
        scale = D(0.05) / wp.max(D(0.05), joint_max(delta))
        for j in range(7):
            q[j] = wp.clamp(q[j] + D(0.55) * scale * delta[j],
                            arm.lower[j] + D(0.002), arm.upper[j] - D(0.002))
    return q, wp.length(pos) <= D(0.015) and wp.length(rot) <= D(0.08)
