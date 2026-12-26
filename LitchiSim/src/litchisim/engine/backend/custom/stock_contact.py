"""Surface quadrature, strain modes and rigid motion for moving stock."""

import warp as wp

from .stock_topology import SLOTS, Solid, Volume, material, update_bounds


@wp.func
def f_contact(normal: wp.vec3, penetration: float, speed: wp.vec3, k: float, mu: float):
    vn = wp.dot(speed, normal)
    vt = speed - vn * normal
    magnitude = k * wp.max(0.0, penetration - 0.00078 * vn)
    return magnitude * (normal - vt * (mu / wp.max(0.012, wp.length(vt))))


@wp.func
def accumulate(b: Solid, j: int, r: wp.vec3, f: wp.vec3):
    wp.atomic_add(b.load, j, wp.spatial_vector(f, wp.cross(r, f)))
    wp.atomic_add(
        b.pressure,
        j,
        wp.cw_mul(wp.quat_rotate_inv(b.rot[j], r), wp.quat_rotate_inv(b.rot[j], f)),
    )


@wp.func
def sample(v: Volume, a: int, j: int, x: wp.vec3):
    # Interpolate the signed field of this component alone. Reject samples
    # outside the volume before reading off-grid stencil points.
    u = (x - v.origin) / v.pitch
    i = int(wp.floor(u[0]))
    iy = int(wp.floor(u[1]))
    m = int(wp.floor(u[2]))
    if (
        i < 0
        or iy < 0
        or m < 0
        or i >= v.dims[0] - 1
        or iy >= v.dims[1] - 1
        or m >= v.dims[2] - 1
    ):
        return -1.0, wp.vec3()
    z = v.dims[2]
    y = v.dims[1] * z
    ii = i * y + iy * z + m
    uv = u - wp.vec3(float(i), float(iy), float(m))
    # An adjacent surface can be closer than one nearest-neighbour sample.
    val = float(0.0)  # noqa: UP018
    grad = wp.vec3(0.0)
    found = int(0)  # noqa: RUF046, UP018
    for k in range(8):
        dx = k // 4
        dy = (k // 2) % 2
        dz = k % 2
        index = ii + dx * y + dy * z + dz
        value = v.phi[a, index]
        if v.owner[a, index] == j:
            found = 1
        elif value > 0.0:
            value = -v.pitch
        sx = float(2 * dx - 1)
        sy = float(2 * dy - 1)
        sz = float(2 * dz - 1)
        wx = 0.5 + sx * (uv[0] - 0.5)
        wy = 0.5 + sy * (uv[1] - 0.5)
        wz = 0.5 + sz * (uv[2] - 0.5)
        val += value * wx * wy * wz
        grad += value * wp.vec3(sx * wy * wz, wx * sy * wz, wx * wy * sz)
    if found == 0 or wp.length_sq(grad) < 1.0e-16:
        return -1.0, wp.vec3()
    return val, -wp.normalize(grad)


@wp.func
def surface_point(v: Volume, b: Solid, j: int, a: int, i: int, r: wp.vec3, phi: float):
    # Project to the zero surface only after a conservative broad-phase
    # overlap test. Each offset has magnitude bounded by a single pitch.
    y = v.dims[2]
    stride = y * v.dims[1]
    grad = wp.vec3(
        v.phi[a, i - stride] - v.phi[a, i + stride],
        v.phi[a, i - y] - v.phi[a, i + y],
        v.phi[a, i - 1] - v.phi[a, i + 1],
    )
    return r + wp.quat_rotate(b.rot[j], wp.normalize(grad) * wp.min(v.pitch, phi))


@wp.kernel
def integrate(
    b: Solid,
    dt: float,
    young: float,
    density: float,
    diagnostic: wp.array2d(dtype=float),
):
    j = wp.tid()
    mass = b.mass[j]
    if mass <= 0.0:
        return
    e = j // (2 * SLOTS)
    wrench = b.load[j] + b.edge_load[j]
    v = b.vel[j] + dt * (wp.spatial_top(wrench) / mass + wp.vec3(0.0, 0.0, -9.81))
    rot = b.rot[j]
    inertia = b.inertia[j]
    # Integrate angular momentum about the moving centre of mass.
    momentum = wp.quat_rotate(
        rot, inertia * wp.quat_rotate_inv(rot, b.spin[j])
    ) + dt * wp.spatial_bottom(wrench)
    inv = wp.inverse(inertia)
    w = wp.quat_rotate(rot, inv * wp.quat_rotate_inv(rot, momentum))
    new = wp.normalize(rot + wp.quat(w[0], w[1], w[2], 0.0) * rot * (dt * 0.5))
    b.pos[j] += dt * v
    b.vel[j] = v
    b.rot[j] = new
    b.spin[j] = wp.quat_rotate(new, inv * wp.quat_rotate_inv(new, momentum))
    # Three corotated Kelvin-Voigt normal modes, with Poisson expansion.
    stress = b.pressure[j] * (density / mass / young)
    eq = 1.32 * stress - 0.32 * wp.vec3(stress[0] + stress[1] + stress[2])
    delta = (
        wp.vec3(
            wp.clamp(eq[0], -0.08, 0.08),
            wp.clamp(eq[1], -0.08, 0.08),
            wp.clamp(eq[2], -0.08, 0.08),
        )
        - b.strain[j]
    ) * (dt / (0.014 + dt))
    b.rate[j] = delta / dt
    b.strain[j] += delta
    update_bounds(b, j)
    wp.atomic_max(diagnostic, e, 4, wp.length(v))
    wp.atomic_max(diagnostic, e, 5, wp.length(b.spin[j]))
    wp.atomic_max(diagnostic, e, 6, wp.length(b.strain[j]))
    if not wp.isfinite(b.pos[j]) or not wp.isfinite(b.spin[j]):
        diagnostic[e, 7] = 1.0


@wp.kernel
def blunt(
    v: Volume,
    b: Solid,
    tools: wp.array[wp.transform],
    span: float,
    young: float,
    weight: float,
    diagnostic: wp.array2d(dtype=float),
):
    # With fracture disabled an indenter must bear on the unbroken stock.
    # Integrate pressure along the edge instead of letting it pass through.
    j, i = wp.tid()
    a = j // SLOTS
    e = a // 2
    if v.mask[e] != 0 or b.mass[j] <= 0.0:
        return
    X = tools[2 * e]
    step = span / 128.0
    x = wp.transform_point(X, wp.vec3(0.0, step * (float(i) + 0.5) - span * 0.5, 0.0))
    depth, n = sample(v, a, j, material(b, j, x))
    if depth <= 0.0:
        return
    wp.atomic_max(diagnostic, e, 8, depth)
    f = -wp.quat_rotate(b.rot[j], n) * (young * step * depth * 10.0)
    accumulate(b, j, x - b.pos[j], f)
    arm = x - wp.transform_get_translation(X)
    wp.atomic_add(v.probe, e, 1, wp.spatial_vector(-f, wp.cross(arm, -f)) * weight)
