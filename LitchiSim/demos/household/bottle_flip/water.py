"""SPH water in an articulated workcell. Exchange wall impulses in both directions."""

import math

import numpy as np
import warp as wp

from litchisim.engine.backend.sph import _k_accel, _k_density, _k_integrate

# Shape of the wet interior in bottle coordinates (metres from the foot).
R_MM = (32.4, 32.4, 30.6, 26.7, 17.5, 12.0, 12.0)
Z_MM = (3.6, 148.0, 155.0, 161.0, 171.0, 178.0, 190.0)
COM = 0.081
FILL = 160.0e-6


@wp.kernel
def confine(
    x: wp.array(dtype=wp.vec3),
    v: wp.array(dtype=wp.vec3),
    wall: wp.array(dtype=wp.transform),
    motion: wp.array(dtype=wp.spatial_vector),
    counter: wp.array(dtype=wp.int32),
    reaction: wp.array(dtype=wp.vec3),
    profile: wp.array(dtype=wp.vec2),
    margin: float,
    dt: float,
):
    """Slip wall moving with the captured shell. Remove outward relative velocity."""
    i = wp.tid()
    k = counter[0]
    pose = wall[0]
    vel = motion[0]
    rot = wp.transform_get_rotation(pose)
    time = float(k + 1) * dt
    rot = wp.normalize(rot + (wp.quat(wp.spatial_bottom(vel), 0.0) * rot) * (time * 0.5))
    pose = wp.transform(wp.transform_get_translation(pose) + time * wp.spatial_top(vel), rot)
    p = wp.transform_point(wp.transform_inverse(pose), x[i])
    u = wp.quat_rotate_inv(
        rot,
        v[i]
        - wp.spatial_top(vel)
        - wp.cross(wp.spatial_bottom(vel), x[i] - wp.transform_get_translation(pose)),
    )
    u0 = u
    h = p[2] + 0.081
    # The base and the seal are closed.
    low = profile[0][1] + margin
    high = profile[6][1] - margin
    if h < low or h > high:
        h = wp.clamp(h, low, high)
        p[2] = h - 0.081
        s = wp.where(h == low, -1.0, 1.0)
        vn = wp.max(0.0, u[2] * s)
        u[2] -= 1.015 * vn * s
        drag = wp.min(0.15, 24.0 * dt + 0.025 * vn)
        u[0] *= 1.0 - drag
        u[1] *= 1.0 - drag
    rad = wp.sqrt(p[0] * p[0] + p[1] * p[1])
    a = profile[0][0]
    slope = float(0.0)
    if h >= profile[1][1]:
        for j in range(1, 6):
            if h >= profile[j][1]:
                slope = (profile[j + 1][0] - profile[j][0]) / (profile[j + 1][1] - profile[j][1])
                a = profile[j][0] + (h - profile[j][1]) * slope
    if rad > a - margin:
        n = wp.normalize(wp.vec3(p[0] / rad, p[1] / rad, -slope))
        vn = wp.max(wp.dot(u, n), 0.0)
        u -= n * (1.015 * vn)
        u -= (u - n * wp.dot(u, n)) * wp.min(0.16, 20.0 * dt + 0.03 * vn)
        p[0] *= (a - margin) / rad
        p[1] *= (a - margin) / rad
    if wp.length_sq(u - u0) > 0.0 or h <= low or h >= high or rad > a - margin:
        x[i] = wp.transform_point(pose, p)
        delta = wp.quat_rotate(rot, u - u0)
        v[i] = v[i] + delta
        wp.atomic_add(reaction, 0, -delta)
        wp.atomic_add(reaction, 1, -wp.cross(wp.quat_rotate(rot, p), delta))


@wp.kernel
def advance(counter: wp.array(dtype=wp.int32)):
    counter[0] += 1


def initialize(spacing):
    # Centered lattice with a small zero-mean perturbation to break grid symmetry.
    radius = math.ceil(0.0324 / spacing)
    grid = np.arange(-radius, radius + 1) * spacing
    xy = np.stack(np.meshgrid(grid, grid), -1).reshape(-1, 2)
    xy = xy[np.linalg.norm(xy, axis=1) <= 0.0324 - 0.46 * spacing]
    layers = round(FILL / (len(xy) * spacing**3))
    pos = np.column_stack(
        (
            np.tile(xy, (layers, 1)),
            0.0036 - COM + np.repeat(np.arange(layers) + 0.5, len(xy)) * spacing,
        )
    )
    rng = np.random.default_rng(20261225)
    pos += rng.uniform(-0.02, 0.02, pos.shape) * spacing
    return pos


class Water:
    """The exported wrench is the reaction to the fluid's wall impulses only."""

    def __init__(self, origin, dt, *, spacing, mu, substeps):
        cloud = initialize(spacing) + [0.0, 0.0, COM] + origin
        self.n = n = len(cloud)
        self.dt = dt
        self.mass = 998.0 * FILL / n
        self.pose = wp.zeros(1, dtype=wp.transform)
        self.motion = wp.zeros(1, dtype=wp.spatial_vector)
        profile = wp.array(0.001 * np.array([R_MM, Z_MM], dtype="f").T.copy(), dtype=wp.vec2)
        counter = wp.zeros(1, dtype=int)
        self.x = wp.array(cloud.astype("f"), dtype=wp.vec3)
        self.v = wp.zeros(n, dtype=wp.vec3)
        self.reaction = wp.zeros(2, dtype=wp.vec3)
        acc = wp.empty(n, dtype=wp.vec3)
        dens = wp.empty(n, dtype=float)
        h = 2.0 * (FILL / n) ** (1 / 3)
        norm = self.mass * 315.0 / (64.0 * math.pi * h**9)
        pnorm = -45.0 * self.mass / (math.pi * h**6)
        g = wp.vec3(0.0, 0.0, -9.81)
        grid = wp.HashGrid(40, 40, 48)
        grid.reserve(n)
        self.internal = (grid, acc, dens, profile, counter)
        sub = dt / substeps
        grid.build(self.x, h)
        wp.load_module(module=_k_density.module, device="cuda:0")
        wp.load_module(device="cuda:0")
        with wp.ScopedCapture(device="cuda:0") as cap:
            counter.zero_()
            self.reaction.zero_()
            for j in range(substeps):
                grid.build(self.x, h)
                wp.launch(_k_density, n, [grid.id, self.x, dens, h, norm])
                wp.launch(
                    _k_accel,
                    n,
                    [grid.id, self.x, self.v, dens, acc, h, 998.0, 156.0, pnorm, -pnorm * mu, g],
                )
                wp.launch(_k_integrate, n, [self.x, self.v, acc, sub])
                wp.launch(
                    confine,
                    n,
                    [
                        self.x,
                        self.v,
                        self.pose,
                        self.motion,
                        counter,
                        self.reaction,
                        profile,
                        0.52 * spacing,
                        sub,
                    ],
                )
                wp.launch(advance, 1, [counter])
        self.graph = cap.graph
        self.p = wp.empty(1, dtype=wp.transform, device="cpu", pinned=True)
        self.u = wp.empty(1, dtype=wp.spatial_vector, device="cpu", pinned=True)
        self.r = wp.empty(2, dtype=wp.vec3, device="cpu", pinned=True)
        self.pose_np = self.p.numpy().reshape(7)
        self.vel_np = self.u.numpy().reshape(6)
        self.feedback = self.r.numpy().reshape(6)
        self.stream = wp.get_stream()

    def step(self, body, vel, mat):
        self.pose_np[:3] = body[:3] + mat[:, 2] * COM
        self.pose_np[3:6] = body[4:]
        self.pose_np[6] = body[3]
        omega = mat @ vel[3:]
        self.vel_np[3:] = omega
        self.vel_np[:3] = vel[:3] + COM * (mat[:, 0] * vel[4] - mat[:, 1] * vel[3])
        wp.copy(self.pose, self.p)
        wp.copy(self.motion, self.u)
        wp.capture_launch(self.graph)
        wp.copy(self.r, self.reaction)
        wp.synchronize_stream(self.stream)
        return self.feedback * (self.mass / self.dt)


def check(points, q):
    if not np.isfinite(points).all():
        raise FloatingPointError("Nonfinite water state")
    mm = points * 1000.0
    radius = np.linalg.norm(mm[:, :, :2], axis=-1)
    clearance = np.interp(mm[:, :, 2], Z_MM, R_MM) - radius
    minimum = min(mm[:, :, 2].min() - Z_MM[0], Z_MM[-1] - mm[:, :, 2].max(), clearance.min())
    if minimum < -0.1:
        raise ValueError("Water outside the cavity")
    center = mm.mean(1)
    tops = np.percentile(mm[:, :, 2], 99, axis=1)
    return {
        "particles": int(points.shape[1]),
        "frames": len(q),
        "fill_ml": round(FILL * 1e6, 2),
        "min_wall_clearance_mm": round(float(minimum), 4),
        "centroid_axial_range_mm": [float(center[:, 2].min()), float(center[:, 2].max())],
        "highest_z99_mm": round(float(tops.max()), 3),
        "last_z99_mm": round(float(tops[-1]), 3),
        "peak_frac_over_100mm": round(float(np.mean(mm[:, :, 2] > 0.1 * 1000, axis=1).max()), 4),
        "last_centroid_mm": center[-1].tolist(),
        "last_0_2s_centroid_range_mm": np.ptp(center[-36:], axis=0).tolist(),
    }
