"""Tangential return of a contact-acquired, force-limited shell grip."""

import warp as wp


@wp.kernel
def slide_patch(
    q: wp.array2d[wp.vec3], tool: wp.array2d[wp.vec3], rotation: wp.array2d[wp.quat],
    preload: wp.array2d[float], count: wp.array2d[int], owner: wp.array2d[int],
    grip: wp.array2d[wp.vec3], captured: wp.array2d[int], offset: wp.array2d[wp.vec3],
    slip: wp.array2d[wp.vec3], stiffness: float, escape: float, h2: float,
):
    """Update the friction anchor at the command rate, after solving the load.

    The XPBD grip spring saturates at the pad's share of preload (mu = 1).
    Carry the excess tangential displacement forward on the spherical pad.
    Retain opening compliance and the original finite patch extent. Sliding
    must not indefinitely tow a corner that has left its capture region.
    """
    e, i = wp.tid()
    if captured[e, i] != 1:
        return
    j = owner[e, i]
    point = wp.quat_rotate_inv(rotation[e, j], q[e, i] - tool[e, j])
    anchor = offset[e, i]
    delta = point - anchor
    if wp.length(delta + slip[e, i]) > escape:
        captured[e, i] = 2
        return
    cap = preload[e, j] / float(wp.max(1, count[e, j]))
    if wp.length(grip[e, i]) < cap * h2 * 0.99999:
        return
    normal = wp.normalize(anchor)
    tangent = delta - wp.dot(normal, delta) * normal
    elastic = cap / stiffness
    excess = wp.max(0.0, 1.0 - elastic / wp.max(1.0e-12, wp.length(delta)))
    if excess > 0.0:
        new_anchor = wp.length(anchor) * wp.normalize(anchor + excess * tangent)
        slip[e, i] += new_anchor - anchor
        offset[e, i] = new_anchor
