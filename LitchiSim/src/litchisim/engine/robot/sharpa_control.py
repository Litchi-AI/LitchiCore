"""Batched CUDA controls for paired Panda arms with Sharpa Wave hands.

Store target joint positions then velocities for both sides. The first
seven joints of each side are arm joints. Limit diagnostics use columns
0 through 5 for arm and finger maxima and column 13 for constraint rows.
"""

import warp as wp

from .sharpa_wave import N


@wp.kernel
def effort(
    q: wp.array2d(dtype=float),
    v: wp.array2d(dtype=float),
    bias: wp.array2d(dtype=float),
    action: wp.array2d(dtype=float),
    caps: wp.array(dtype=float),
    ctrl: wp.array2d(dtype=float),
):
    e, j = wp.tid()
    n = caps.shape[0]
    k = j % (n // 2)
    kp, kd, drag = 4600.0, 135.0, 2.0
    if k == 3:
        kp, kd = 3000.0, 82.0
    elif k >= 7 and n == N:
        kp, kd, drag = 14.0, 0.16, 0.0
        if (
            k == 7
            or k == 8
            or k == 9
            or k == 10
            or k == 12
            or k == 13
            or k == 16
            or k == 17
            or k == 20
            or k == 21
            or k == 25
            or k == 26
        ):
            kp, kd = 22.0, 0.37
    elif k >= 7:
        kp, kd, drag = 7.0, 0.060, 0.0
        if k % 4 == 3 or k == 8:
            kp, kd = 10.0, 0.106
    elif k > 3:
        kp, kd = 1100.0, 26.0
    tau = (
        bias[e, j]
        + kp * (action[e, j] - q[e, j])
        + kd * (action[e, j + n] - v[e, j])
        + drag * v[e, j]
    )
    ctrl[e, j] = wp.clamp(tau, -caps[j], caps[j])


@wp.kernel
def commands(
    i: wp.array(dtype=int),
    ref: wp.array2d(dtype=float),
    spec: wp.array(dtype=wp.vec4),
    dt: float,
    active: wp.array(dtype=int),
    action: wp.array2d(dtype=float),
    target: wp.array2d(dtype=float),
):
    e, j = wp.tid()
    cfg = spec[j]
    x = ref[i[0], j]
    rate = ref[i[0], j + action.shape[1]]
    if active[e]:
        old = target[e, j]
        x = wp.clamp(
            old + wp.clamp(action[e, j], -1.0, 1.0) * cfg[2] * dt, cfg[0], cfg[1]
        )
        rate = (x - old) / dt
    target[e, j] = wp.clamp(x, cfg[0], cfg[1])
    target[e, j + action.shape[1]] = rate


@wp.kernel
def limits(
    spec: wp.array(dtype=wp.vec4),
    q: wp.array2d(dtype=float),
    v: wp.array2d(dtype=float),
    u: wp.array2d(dtype=float),
    peak: wp.array2d(dtype=float),
    rows: wp.array(dtype=int),
):
    e, j = wp.tid()
    k = 3 if j % (spec.shape[0] // 2) >= 7 else 0
    cfg = spec[j]
    wp.atomic_max(peak, e, k, wp.abs(v[e, j]) / cfg[2])
    wp.atomic_max(peak, e, k + 1, wp.abs(u[e, j]) / cfg[3])
    wp.atomic_max(peak, e, k + 2, wp.max(q[e, j] - cfg[1], cfg[0] - q[e, j]))
    if j == 0:
        wp.atomic_max(peak, e, 13, float(rows[e]))
