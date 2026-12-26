"""Cartesian Panda contact controller for live MuJoCo Warp kinematics."""
import numpy as np
import warp as wp

F = wp.float64
J67 = wp.types.matrix(shape=(6, 7), dtype=F)
V7 = wp.types.vector(length=7, dtype=F)


@wp.struct
class Panda:
    ee: int
    fingers: wp.vec2i
    reference: V7
    lower: V7
    upper: V7
    finger_force: F
    rotation_limit: F


@wp.struct
class Command:
    position: wp.vec3d
    rotation: wp.quatd
    opening: F


@wp.struct
class Tracking:
    error: F
    peak: F
    margin: F


def panda_spec(controller):
    c = controller
    for indices in (c.joints, c.aq, c.ad):
        if not np.array_equal(indices, np.arange(7)):
            raise ValueError("expected seven leading Panda hinge joints")
    if not np.array_equal(c.fd, c.fq) or np.any(c.fd < 7):
        raise ValueError("expected matching finger slide and dof addresses")
    spec = Panda()
    spec.ee = c.ee
    spec.fingers = wp.vec2i(*c.fd.tolist())
    spec.reference = V7(*c.reference)
    bounds = c.m.jnt_range[c.joints]
    spec.lower = V7(*bounds[:, 0])
    spec.upper = V7(*bounds[:, 1])
    spec.finger_force = c.cfg['robot']['finger_force_limit_N']
    spec.rotation_limit = c.rotation_limit or 0.
    return spec


@wp.func
def xyzw(q: wp.quat):
    """MuJoCo's wxyz storage to Warp's rotation convention."""
    return wp.normalize(wp.quatd(F(q[1]), F(q[2]), F(q[3]), F(q[0])))


@wp.func
def _project_null(jac: J67, v: V7):
    # One-sided Jacobi SVD on J^T. Orthogonalize the six row vectors
    # without normal equations, then remove the components with singular
    # value above the controller's pinv cutoff, including near singular poses.
    rows = jac
    for sweep in range(12):
        changed = int(0)
        for a in range(5):
            for b in range(a + 1, 6):
                u = F(0.)
                v2 = F(0.)
                uv = F(0.)
                for k in range(7):
                    x = rows[a, k]
                    y = rows[b, k]
                    u += x*x
                    v2 += y*y
                    uv += x*y
                if uv*uv > F(1.e-26) * u * v2:
                    changed = 1
                    z = (v2 - u) / (F(2.) * uv)
                    sign = F(1.) if z >= F(0.) else F(-1.)
                    t = sign / (wp.abs(z) + wp.sqrt(F(1.) + z*z))
                    c = F(1.) / wp.sqrt(F(1.) + t*t)
                    s = c * t
                    for k in range(7):
                        x = rows[a, k]
                        y = rows[b, k]
                        rows[a, k] = c*x - s*y
                        rows[b, k] = s*x + c*y
        if changed == 0:
            break
    norms = wp.spatial_vectord()
    largest = F(0.)
    for a in range(6):
        length2 = F(0.)
        for k in range(7):
            length2 += rows[a, k] * rows[a, k]
        norms[a] = length2
        largest = wp.max(largest, length2)
    result = v
    for a in range(6):
        if norms[a] > F(1.e-8) * largest:
            proj = F(0.)
            for k in range(7):
                proj += rows[a, k] * v[k]
            for k in range(7):
                result[k] -= rows[a, k] * (proj / norms[a])
    return result


@wp.kernel(enable_backward=False)
def control(spec: Panda, commands: wp.array(dtype=Command), anchor: wp.array2d(dtype=wp.vec3),
            axis: wp.array2d(dtype=wp.vec3), xpos: wp.array2d(dtype=wp.vec3), xquat: wp.array2d(dtype=wp.quat),
            q: wp.array2d(dtype=float), v: wp.array2d(dtype=float), bias: wp.array2d(dtype=float),
            torque: wp.array2d(dtype=float), tracking: wp.array(dtype=Tracking)):
    e = wp.tid()
    cmd = commands[e]
    t = tracking[e]
    origin = wp.vec3d(xpos[e, spec.ee])
    error = cmd.position - origin
    delta = cmd.rotation * wp.quat_inverse(xyzw(xquat[e, spec.ee]))
    if delta[3] < F(0.):
        delta = -delta
    d = wp.vec3d(delta[0], delta[1], delta[2])
    angle = F(2.) * wp.atan2(wp.length(d), delta[3])
    spin = wp.normalize(d) * angle
    t.error = wp.length(error)
    J = J67()
    posture = V7()
    linear = wp.vec3d()
    angular = wp.vec3d()
    for j in range(7):
        a = wp.vec3d(axis[e, j])
        b = wp.cross(a, origin - wp.vec3d(anchor[e, j]))
        for k in range(3):
            J[k, j] = b[k]
            J[k+3, j] = a[k]
        omega = F(v[e, j])
        linear += b * omega
        angular += a * omega
        position = F(q[e, j])
        posture[j] = F(8.) * (spec.reference[j] - position) - F(3.) * omega
        t.margin = wp.min(t.margin, wp.min(position - spec.lower[j], spec.upper[j] - position))
    force = F(3000.) * error - F(110.) * linear
    moment = F(80.) * spin - F(8.) * angular
    if spec.rotation_limit > F(0.) and wp.length(moment) > spec.rotation_limit:
        moment = wp.normalize(moment) * spec.rotation_limit
    null = _project_null(J, posture)
    for j in range(7):
        u = F(bias[e, j]) + null[j]
        for k in range(3):
            u += J[k, j] * force[k] + J[k+3, j] * moment[k]
        maximum = F(87.) if j < 4 else F(12.)
        applied = wp.clamp(u, -maximum, maximum)
        torque[e, j] = float(applied)
        t.peak = wp.max(t.peak, wp.abs(applied))
    for k in range(2):
        j = spec.fingers[k]
        effort = F(3500.) * (cmd.opening - F(q[e, j])) - F(30.) * F(v[e, j])
        torque[e, j] = float(wp.clamp(effort, -spec.finger_force, spec.finger_force))
    tracking[e] = t
