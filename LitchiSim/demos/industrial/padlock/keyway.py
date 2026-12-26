"""Contact profile shared by the machined blade, spring stack and cutaway."""

import numpy as np
import warp as wp

from litchisim.engine.backend.custom.pin_tumbler import key_cut

TIP = -0.006
PIN_PITCH = 0.0036
LAND = 0.0021
SHEAR = 0.0105
ENTRY = -0.0274


def profile():
    """Distance from first cut, height and sensitivity to a deeper third cut."""
    samples = [(-PIN_PITCH, 0.0, 0.0), (-0.62 * PIN_PITCH, 0.0012, 0.0)]
    for i in range(5):
        h = key_cut(i)
        for u in (-0.065, 0.065):
            samples.append(((i + u) * PIN_PITCH, h, float(i == 2)))
        for u in (0.46, 0.54):
            samples.append(((i + u) * PIN_PITCH, 0.00255, 0.0))
    return np.array(samples)


@wp.func
def follower(points: wp.array[wp.vec3], x: float, deeper: float):
    # Search ordered breakpoints. A pin past the tip is at its lower stop.
    if x <= points[0][0]:
        return wp.vec2(0.0, 0.0)
    # Warp requires mutable scalars for variables updated inside a dynamic loop.
    lo = int(0)  # noqa: UP018, RUF046
    hi = points.shape[0] - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if x < points[mid][0]:
            hi = mid
        else:
            lo = mid
    a = points[lo]
    b = points[hi]
    y = a[1] - a[2] * deeper
    slope = (b[1] - b[2] * deeper - y) / (b[0] - a[0])
    return wp.vec2(y + (x - a[0]) * slope, slope)


@wp.kernel
def tumblers(
    q: wp.array2d[float],
    v: wp.array2d[float],
    mismatch: wp.array[float],
    points: wp.array[wp.vec3],
    pins: wp.array2d[float],
    f: wp.array2d[float],
    feedback: wp.array2d[float],
):
    e = wp.tid()
    depth = q[e, 55]
    angle = q[e, 54]
    mis, axial = float(0.0), float(0.0)  # noqa: UP018
    for i in range(5):
        lift = follower(points, depth + float(i) * PIN_PITCH, mismatch[e])
        pins[e, i] = lift[0]
        mis = wp.max(mis, wp.abs(lift[0] - key_cut(i)))
        # Virtual work on the insertion coordinate for each pin spring.
        axial -= (0.085 + 130.0 * lift[0]) * lift[1]
    tau = 0.0
    if mis > 0.000125 and angle > 0.025:
        tau = wp.min(0.0, -5.2 * (angle - 0.025) - 0.025 * v[e, 54])
    if angle > 0.12 and depth < 0.0 and mis <= 0.000125:
        axial += wp.max(0.0, -8000.0 * depth - 7.0 * v[e, 55])
    f[e, 54] = tau
    f[e, 55] = axial
    feedback[e, 0] = mis
    feedback[e, 1] = axial
    feedback[e, 2] = tau
