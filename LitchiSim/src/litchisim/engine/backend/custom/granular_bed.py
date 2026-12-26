"""Conservative dry granular bed with free tool contact on CUDA.

Cell thickness uses 0.1 micrometre integer units. Equal and opposite
transfers therefore conserve volume even when several tips share a cell.
The bed is supported from below. Contact is resolved at the current pose
of a sampled rigid tool. The returned wrench acts on its centre of mass.
"""

import numpy as np
import warp as wp

UNIT = 1.0e-7


@wp.kernel
def _sample(
    q: wp.array2d[float],
    v: wp.array2d[float],
    q0: int,
    v0: int,
    centroid: wp.vec3,
    tips: wp.array[wp.vec3],
    radius: float,
    dx: float,
    floor: float,
    dt: float,
    stiffness: float,
    friction: float,
    h: wp.array3d[int],
    flow: wp.array2d[wp.vec3i],
    wrench: wp.array2d[float],
):
    e, i = wp.tid()
    j = i // 25
    k = i % 25
    flow[e, i] = wp.vec3i(0)
    rot = wp.quat(q[e, q0 + 4], q[e, q0 + 5], q[e, q0 + 6], q[e, q0 + 3])
    r = wp.quat_rotate(rot, tips[j])
    point = wp.vec3(q[e, q0], q[e, q0 + 1], q[e, q0 + 2]) + r
    u = point[0] / dx + float(h.shape[2] - 1) * 0.5
    w = point[1] / dx + float(h.shape[1] - 1) * 0.5
    x = int(wp.round(u)) + k % 5 - 2
    y = int(wp.round(w)) + k // 5 - 2
    if x < 0 or y < 0 or x >= h.shape[2] or y >= h.shape[1]:
        return
    count = h[e, y, x]
    if count <= 0:
        return
    offset = wp.vec2(float(x) - u, float(y) - w)
    dist = wp.length(offset) * dx
    cover = wp.clamp((radius - dist) / dx + 0.5, 0.0, 1.0)
    depth = wp.min(
        float(count) * UNIT, floor + float(count) * UNIT - point[2] - 0.25 * dist
    )
    if depth <= 0.0 or cover <= 0.0:
        return
    omega = wp.quat_rotate(rot, wp.vec3(v[e, v0 + 3], v[e, v0 + 4], v[e, v0 + 5]))
    velocity = wp.vec3(v[e, v0], v[e, v0 + 1], v[e, v0 + 2]) + wp.cross(omega, r)
    tangential = wp.vec2(velocity[0], velocity[1])
    slip = tangential / wp.sqrt(wp.dot(tangential, tangential) + 0.000025)
    load = cover * dx * dx * stiffness * wp.max(0.0, depth - dt * velocity[2])
    force = wp.vec3(-friction * slip[0] * load, -friction * slip[1] * load, load)
    moment = wp.cross(r - wp.quat_rotate(rot, centroid), force)
    for a in range(3):
        wp.atomic_add(wrench, e, a, force[a])
        wp.atomic_add(wrench, e, 3 + a, moment[a])
    # Move displaced volume outside the leading face. Bound the per-tip
    # removal even for coincident tips in a dropped or overturned tool.
    outward = wp.normalize(offset + 0.58 * slip)
    aim = outward * (radius / dx + 1.15)
    xx = int(wp.round(u + aim[0]))
    yy = int(wp.round(w + aim[1]))
    if xx < 0 or yy < 0 or xx >= h.shape[2] or yy >= h.shape[1] or h[e, yy, xx] < 0:
        return
    amount = wp.min(
        count // tips.shape[0], int(cover * depth * wp.min(1.0, dt * 240.0) / UNIT)
    )
    flow[e, i] = wp.vec3i(y * h.shape[2] + x, yy * h.shape[2] + xx, amount)


@wp.kernel
def _transfer(h: wp.array3d[int], flow: wp.array2d[wp.vec3i]):
    e, i = wp.tid()
    f = flow[e, i]
    if f[2] > 0:
        n = h.shape[2]
        wp.atomic_sub(h, e, f[0] // n, f[0] % n, f[2])
        wp.atomic_add(h, e, f[1] // n, f[1] % n, f[2])


@wp.kernel
def _repose(h: wp.array3d[int], out: wp.array3d[int], limit: int):
    e, y, x = wp.tid()
    a = h[e, y, x]
    b = a
    # Four symmetric edge fluxes. Each cell can export at most 4/5
    # of its inventory. Negative cells are impermeable boundaries.
    if a >= 0 and x > 0 and x < h.shape[2] - 1 and y > 0 and y < h.shape[1] - 1:
        for i in range(4):
            other = h[
                e,
                y + (i // 2) * (2 * (i % 2) - 1),
                x + (1 - i // 2) * (2 * (i % 2) - 1),
            ]
            if other >= 0:
                diff = other - a
                moved = wp.max(0, wp.abs(diff) - limit) // 5
                b += wp.where(diff > 0, moved, -moved)
    out[e, y, x] = b


@wp.kernel
def _couple(wrench: wp.array2d[float], load: wp.array2d[wp.spatial_vector], tool: int):
    e = wp.tid()
    load[e, tool] = wp.spatial_vector(
        wrench[e, 0],
        wrench[e, 1],
        wrench[e, 2],
        wrench[e, 3],
        wrench[e, 4],
        wrench[e, 5],
    )


class GranularBed:
    """One closed, shallow bed per lane. The grid is centred on the world origin.

    Heights are thicknesses above a horizontal floor in metres, with a
    one-cell or wider inactive border. Tip offsets are lowest contact
    samples in the free body's local frame. Friction is regularised near rest.
    """

    def __init__(
        self,
        n,
        initial,
        dx,
        floor,
        tips,
        radius,
        *,
        stiffness=1.3e6,
        friction=0.76,
        repose=32.0,
    ):
        if not wp.get_device().is_cuda:
            raise ValueError("GranularBed requires CUDA")
        h = np.asarray(initial)
        if (
            h.ndim != 2
            or not np.isfinite(h).all()
            or max(h.shape) > 4096
            or h.max() > 0.08
            or min(h.shape) < 3
            or np.any(h[[0, -1]] >= 0)
            or np.any(h[:, [0, -1]] >= 0)
        ):
            raise ValueError("Expected bounded thicknesses and an inactive outer ring")
        if (
            n < 1
            or not 0.0 < radius <= 2 * dx
            or not 0.0 < repose < 90.0
            or stiffness <= 0
            or friction < 0
            or not np.isfinite([dx, radius, floor, repose, stiffness, friction]).all()
            or np.shape(tips) != (len(tips), 3)
            or not len(tips)
            or not np.isfinite(tips).all()
        ):
            raise ValueError("Invalid bed or tip parameters")
        self.n = n
        self.props = (float(radius), float(dx), float(floor))
        self.params = (float(stiffness), float(friction))
        self.limit = round(dx * np.tan(np.deg2rad(repose)) / UNIT)
        self.samples = wp.array(tips, dtype=wp.vec3)
        self.initial = wp.array(
            np.where(h < 0, -1, np.rint(h / UNIT)).astype(np.int32), dtype=int
        )
        self.height = wp.empty((n, *h.shape), dtype=int)
        self.next = wp.empty_like(self.height)
        self.flow = wp.empty((n, 25 * len(tips)), dtype=wp.vec3i)
        self.wrench = wp.zeros((n, 6), dtype=float)
        self.reset()

    def reset(self):
        wp.launch(_fill, self.height.shape, [self.initial, self.height])
        self.wrench.zero_()

    def contact(self, d, tool, q0, v0, centroid, dt):
        self.wrench.zero_()
        wp.launch(
            _sample,
            self.flow.shape,
            [
                d.qpos,
                d.qvel,
                q0,
                v0,
                centroid,
                self.samples,
                *self.props,
                dt,
                *self.params,
                self.height,
                self.flow,
                self.wrench,
            ],
        )
        wp.launch(_transfer, self.flow.shape, [self.height, self.flow])
        wp.launch(_couple, self.n, [self.wrench, d.xfrc_applied, tool])

    def relax(self):
        wp.launch(_repose, self.height.shape, [self.height, self.next, self.limit])
        wp.launch(_repose, self.height.shape, [self.next, self.height, self.limit])


@wp.kernel
def _fill(initial: wp.array2d[int], height: wp.array3d[int]):
    e, y, x = wp.tid()
    height[e, y, x] = initial[y, x]
