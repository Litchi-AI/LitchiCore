"""Floating keyway loads and two-hand contact metrology."""

import warp as wp

from litchisim.engine.backend.custom.pin_tumbler import key_cut

from .handheld import SOCKET
from .keyway import PIN_PITCH, follower
from .model import TOE_DEPTH


@wp.func
def p_at(q: wp.array2d[float], e: int, i: int):
    return wp.vec3(q[e, i], q[e, i + 1], q[e, i + 2])


@wp.func
def quat_at(q: wp.array2d[float], e: int, i: int):
    return wp.quat(q[e, i + 1], q[e, i + 2], q[e, i + 3], q[e, i])


PLUG_CENTER = wp.constant(wp.vec3(*SOCKET))
# A quarter turn about X maps the blade axis +Y onto the housing axis +Z.
BOTTOM = wp.constant(wp.quat(0.7071067811865476, 0.0, 0.0, 0.7071067811865476))


@wp.kernel
def cut_forces(
    q: wp.array2d[float],
    v: wp.array2d[float],
    mismatch: wp.array[float],
    points: wp.array[wp.vec3],
    pins: wp.array2d[float],
    f: wp.array2d[float],
    feedback: wp.array2d[float],
):
    e = wp.tid()
    r = quat_at(q, e, 57)
    rk = quat_at(q, e, 67)
    turn = q[e, 61]
    barrel = r * BOTTOM * wp.quat_from_axis_angle(wp.vec3(0.0, -1.0, 0.0), turn)
    base = p_at(q, e, 54)
    origin = base + wp.quat_rotate(r, PLUG_CENTER)
    key = p_at(q, e, 64)
    tip = key + wp.quat_rotate(rk, wp.vec3(0.0, -0.006, 0.0))
    rel = wp.quat_rotate_inv(barrel, tip - origin)
    depth = rel[1] + 0.006
    axis = wp.quat_rotate(barrel, wp.vec3(0.0, 1.0, 0.0))
    face = wp.vec3(0.0, 0.0, 1.0)
    aligned = wp.dot(wp.quat_rotate(rk, face), wp.quat_rotate(barrel, face)) > 0.94
    aligned = (
        aligned and wp.dot(axis, wp.quat_rotate(rk, wp.vec3(0.0, 1.0, 0.0))) > 0.99
    )
    aligned = (
        aligned
        and wp.abs(rel[0]) < 0.0013
        and wp.abs(rel[2]) < 0.0015
        and depth < 0.0008
    )
    mis, axial = float(0.0), float(0.0)
    for i in range(5):
        x = wp.where(aligned, depth, -0.030) + float(i) * PIN_PITCH
        h = follower(points, x, mismatch[e])
        pins[e, i] = h[0]
        mis = wp.max(mis, wp.abs(h[0] - key_cut(i)))
        axial -= (0.085 + 130.0 * h[0]) * h[1]
    tau = 0.0
    if mis > 0.000125 and turn > 0.025:
        tau = wp.min(0.0, -5.2 * (turn - 0.025) - 0.025 * v[e, 60])
    f[e, 60] = tau
    # Power-conjugate reactions at a shared point. Both free translations use
    # world coordinates, rotational DoFs use their respective moving frames.
    force = axis * axial
    rt = wp.quat_rotate_inv(r, wp.cross(tip - base, -force))
    kt = wp.quat_rotate_inv(rk, wp.cross(tip - key, force))
    for j in range(3):
        f[e, 54 + j] = -force[j]
        f[e, 57 + j] = rt[j]
        f[e, 63 + j] = force[j]
        f[e, 66 + j] = kt[j]
    feedback[e, 0] = mis
    feedback[e, 1] = axial
    feedback[e, 2] = tau


@wp.kernel
def check(
    q: wp.array2d[float],
    v: wp.array2d[float],
    loads: wp.array2d[float],
    feedback: wp.array2d[float],
    stop: wp.array[int],
    events: wp.array2d[float],
    through: wp.array2d[float],
):
    e = wp.tid()
    r = quat_at(q, e, 57)
    rk = quat_at(q, e, 67)
    turn = q[e, 61]
    barrel = r * BOTTOM * wp.quat_from_axis_angle(wp.vec3(0.0, -1.0, 0.0), turn)
    base = p_at(q, e, 54)
    origin = base + wp.quat_rotate(r, PLUG_CENTER)
    key = p_at(q, e, 64)
    tip = key + wp.quat_rotate(rk, wp.vec3(0.0, -0.006, 0.0))
    rel = wp.quat_rotate_inv(barrel, tip - origin)
    through[e, 0] = rel[0]
    through[e, 1] = rel[1] + 0.006
    through[e, 2] = rel[2]
    z = wp.quat_rotate_inv(barrel, wp.quat_rotate(rk, wp.vec3(0.0, 0.0, 1.0)))
    through[e, 3] = wp.atan2(-z[0], z[2])
    through[e, 5] = q[e, 56]
    events[e, 8] = wp.max(events[e, 8], turn)
    events[e, 9] = wp.max(events[e, 9], q[e, 63])
    events[e, 10] = wp.max(events[e, 10], q[e, 62])
    pinch = loads[e, 1] > 0.5 and loads[e, 2] > 0.5
    brace = loads[e, 4] > 1.0 and loads[e, 5] > 1.0
    seated = wp.abs(through[e, 1]) < 0.0003 and feedback[e, 0] < 0.000126
    locked = q[e, 63] < 0.0008 and q[e, 62] < 0.0009 and loads[e, 7] > 0.25
    # Clearance between the open toe and the housing.
    through[e, 4] = q[e, 63] - TOE_DEPTH
    if (
        loads[e, 1] > 26.0
        or loads[e, 2] > 26.0
        or loads[e, 4] > 32.0
        or loads[e, 5] > 40.0
    ):
        stop[e] = 2
    if feedback[e, 2] < -0.105:
        stop[e] = 3
    if stop[e] != 0:
        return
    if pinch and brace and locked and through[e, 1] < -0.060:
        events[e, 0] = 1.0
    if (
        events[e, 0] > 0.5
        and pinch
        and brace
        and through[e, 1] > -0.017
        and through[e, 1] < -0.002
        and q[e, 56] > 0.14
    ):
        events[e, 1] = 1.0
    if events[e, 1] > 0.5 and seated and pinch and brace and loads[e, 3] > 0.1:
        events[e, 2] = 1.0
    if (
        events[e, 2] > 0.5
        and seated
        and pinch
        and brace
        and turn > 0.22
        and q[e, 62] > 0.0025
        and loads[e, 6] > 0.1
    ):
        events[e, 3] = 1.0
    if events[e, 3] > 0.5 and through[e, 4] > 0.010 and brace:
        events[e, 4] = 1.0
    if (
        events[e, 4] > 0.5
        and pinch
        and brace
        and through[e, 1] < -0.028
        and wp.abs(turn) < 0.085
    ):
        events[e, 5] = 1.0
    if (
        events[e, 5] > 0.5
        and through[e, 4] > 0.010
        and loads[e, 3] < 0.05
        and through[e, 1] < -0.04
    ):
        events[e, 6] = 1.0
    if (
        events[e, 5] > 0.5
        and events[e, 6] > 0.5
        and pinch
        and brace
        and through[e, 1] < -0.060
    ):
        events[e, 7] = 1.0
    events[e, 11] = wp.max(events[e, 11], wp.abs(v[e, 62]))
    events[e, 12] = wp.max(events[e, 12], q[e, 56])
    events[e, 13] = wp.max(events[e, 13], loads[e, 3])


@wp.kernel
def servo(
    index: wp.array[int],
    mode: wp.array[int],
    stop: wp.array[int],
    jac: wp.array[wp.vec3],
    through: wp.array2d[float],
    load: wp.array2d[float],
    correction: wp.array[wp.vec3],
    ref: wp.array2d[float],
):
    e = wp.tid()
    if mode[e] != 0 or stop[e] != 0:
        return
    k = index[0]
    old = correction[e]
    delta = old
    # Integrate lateral targeting error during the final approach only.
    # The controller affects motor targets, never the key or the lock.
    if k >= 1800 and k < 2210 and through[e, 1] < -0.0215:
        delta[0] = wp.clamp(
            old[0] - wp.clamp(0.012 * through[e, 0], -4.0e-6, 4.0e-6), -0.0015, 0.0015
        )
        delta[2] = wp.clamp(
            old[2] - wp.clamp(0.012 * through[e, 2], -4.0e-6, 4.0e-6), -0.0015, 0.0015
        )
    if k >= 2520 and k < 2900 and through[e, 1] > -0.00035:
        delta[1] = wp.clamp(
            old[1] + wp.clamp((1.5 - load[e, 3]) * 1.0e-6, -2.0e-6, 2.0e-6),
            -0.00025,
            0.00025,
        )
    if k >= 6110:
        delta *= 0.995
    correction[e] = delta
    for j in range(7):
        ref[e, j] += wp.dot(jac[j], delta)
        ref[e, 14 + j] += wp.dot(jac[j], delta - old) * 1000.0
