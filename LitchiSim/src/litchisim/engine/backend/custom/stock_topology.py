"""GPU material coordinates, measured edge sweeps and fragment mass transfer."""

import warp as wp

from .voxel_cut import sweep_distance

# Per-stock storage capacity, independent of task length or blade commands.
SLOTS = 10


@wp.struct
class Solid:
    world_min: wp.array[wp.vec3]
    world_max: wp.array[wp.vec3]
    lower: wp.array[wp.vec3]
    upper: wp.array[wp.vec3]
    pos: wp.array[wp.vec3]
    rot: wp.array[wp.quat]
    center: wp.array[wp.vec3]
    vel: wp.array[wp.vec3]
    spin: wp.array[wp.vec3]
    mass: wp.array[float]
    inertia: wp.array[wp.mat33]
    strain: wp.array[wp.vec3]
    rate: wp.array[wp.vec3]
    last: wp.array2d(dtype=wp.vec3)
    pressure: wp.array[wp.vec3]
    load: wp.array[wp.spatial_vector]
    edge_load: wp.array[wp.spatial_vector]


@wp.struct
class Volume:
    cells: wp.array[int]
    rest: wp.array[wp.vec3]
    fracture_scale: wp.array[float]
    # Material samples are stored once per stock, irrespective of fragment count.
    surface: wp.array2d[int]
    surface_count: wp.array[int]
    live: wp.array2d[int]
    rows: wp.array[int]
    remaining: wp.array[int]
    body: wp.array[float]
    phi: wp.array2d(dtype=float)
    distance: wp.array2d(dtype=float)
    owner: wp.array2d(dtype=int)
    anchor: wp.array2d(dtype=int)
    flags: wp.array2d(dtype=int)
    counts: wp.array2d(dtype=int)
    mask: wp.array[int]
    work: wp.array2d(dtype=float)
    probe: wp.array2d(dtype=wp.spatial_vector)
    origin: wp.vec3
    pitch: float
    cellmass: float
    dims: wp.vec3i
    min_size: int
    radius: float
    toughness: float


@wp.func
def relative(b: Solid, j: int, q: wp.vec3):
    u = q - b.center[j]
    return wp.quat_rotate(b.rot[j], u + wp.cw_mul(b.strain[j], u))


@wp.func
def update_bounds(b: Solid, j: int):
    # Transform the interval enclosing every point where a trilinear
    # interpolation stencil can include a retained sample of this fragment.
    lo = b.lower[j]
    hi = b.upper[j]
    r = b.rot[j]
    c = b.pos[j] + relative(b, j, (hi + lo) * 0.5)
    h = wp.cw_mul((hi - lo) * 0.5, wp.vec3(1.0) + b.strain[j])
    extent = (
        wp.abs(wp.quat_rotate(r, wp.vec3(h[0], 0.0, 0.0)))
        + wp.abs(wp.quat_rotate(r, wp.vec3(0.0, h[1], 0.0)))
        + wp.abs(wp.quat_rotate(r, wp.vec3(0.0, 0.0, h[2])))
        + wp.vec3(1.0e-6)
    )
    b.world_min[j] = c - extent
    b.world_max[j] = c + extent


@wp.func
def material(b: Solid, j: int, p: wp.vec3):
    v = wp.quat_rotate_inv(b.rot[j], p - b.pos[j])
    return b.center[j] + wp.cw_div(v, wp.vec3(1.0) + b.strain[j])


@wp.func
def velocity(b: Solid, j: int, r: wp.vec3):
    return (
        b.vel[j]
        + wp.cross(b.spin[j], r)
        + wp.quat_rotate(
            b.rot[j], wp.cw_mul(b.rate[j], wp.quat_rotate_inv(b.rot[j], r))
        )
    )


@wp.kernel
def reset_field(v: Volume):
    a, i = wp.tid()
    v.phi[a, i] = v.body[i]
    v.owner[a, i] = wp.where(v.body[i] > 0.0, a * SLOTS, -1)


@wp.kernel
def reset_nodes(v: Volume, initial: wp.array[int]):
    a, k = wp.tid()
    v.anchor[a, k] = v.cells[k]
    v.distance[a, k] = v.pitch * 2.0
    if k < initial.shape[0]:
        v.surface[a, k] = initial[k]
    if k == 0:
        v.surface_count[a] = initial.shape[0]
        v.rows[a] = a


@wp.kernel
def blade(
    v: Volume,
    b: Solid,
    before: wp.array[wp.transform],
    tip: wp.array[wp.transform],
    span: float,
    edges: wp.array3d(dtype=wp.vec3),
    forward: wp.array[wp.vec3],
):
    j = wp.tid()
    a = j // SLOTS
    e = a // 2
    if j % SLOTS == 0:
        v.flags[a, 0] = 0
    off = wp.vec3(0.0, span * 0.5, 0.0)
    far = wp.vec3(2.0)
    old = before[2 * e]
    now = tip[2 * e]
    if b.mass[j] > 0.0:
        m = material(b, j, wp.transform_point(now, -off))
        n = material(b, j, wp.transform_point(now, off))
        u = b.last[j, 0]
        w = b.last[j, 1]
        if wp.length_sq(u - w) < 1.0e-8:
            u = material(b, j, wp.transform_point(old, -off))
            w = material(b, j, wp.transform_point(old, off))
        b.last[j, 0] = m
        b.last[j, 1] = n
        axis = wp.quat_rotate_inv(
            b.rot[j], wp.transform_vector(now, wp.vec3(0.0, 0.0, -1.0))
        )
        forward[j] = axis
        if v.mask[e] != 0 and wp.max(wp.dot(m - u, axis), wp.dot(n - w, axis)) > 1.0e-8:
            edges[j, 0, 0] = u
            edges[j, 0, 1] = w
            edges[j, 1, 0] = m
            edges[j, 1, 1] = n
            return
    edges[j, 0, 0] = far
    edges[j, 0, 1] = far
    edges[j, 1, 0] = far
    edges[j, 1, 1] = far


@wp.func
def distance(v: Volume, i: int, j: int, edges: wp.array3d[wp.vec3]):
    # Reconstruct the grid sample in float32 using the same arithmetic as
    # VoxelSweeps. The independently supplied quadrature locations are used
    # for forces and need not be bit-identical to these grid centres.
    ny = v.dims[1]
    nz = v.dims[2]
    point = v.origin + v.pitch * wp.vec3(
        float(i // (ny * nz)), float((i // nz) % ny), float(i % nz)
    )
    return sweep_distance(
        point,
        edges[j, 0, 0],
        edges[j, 0, 1],
        edges[j, 1, 0],
        edges[j, 1, 1],
        v.radius,
        4,
    )


# A component may move outside its uncut stock. Keep the same per-edge
# activation rule as VoxelSweeps (any original solid sample within a pitch).
# Clip to the four-endpoint bounds before testing. Every contact point of a
# linearly interpolated segment is contained in this box.
@wp.kernel
def test_edges(
    v: Volume, edges: wp.array3d[wp.vec3], hits: wp.array[int], any_hit: wp.array[int]
):
    j, lane = wp.tid()
    lo = wp.min(
        wp.min(edges[j, 0, 0], edges[j, 0, 1]), wp.min(edges[j, 1, 0], edges[j, 1, 1])
    )
    hi = wp.max(
        wp.max(edges[j, 0, 0], edges[j, 0, 1]), wp.max(edges[j, 1, 0], edges[j, 1, 1])
    )
    if not wp.isfinite(lo) or not wp.isfinite(hi):
        wp.atomic_max(v.flags, j // SLOTS, 1, 4)
        return
    low = (lo - v.origin - wp.vec3(v.radius)) / v.pitch
    high = (hi - v.origin + wp.vec3(v.radius)) / v.pitch
    a = wp.vec3i()
    dims = wp.vec3i()
    for axis in range(3):
        a[axis] = wp.max(0, int(wp.floor(low[axis])) - 1)
        end = wp.min(v.dims[axis], int(wp.ceil(high[axis])) + 2)
        if end <= a[axis]:
            return
        dims[axis] = end - a[axis]
    for n in range(lane, dims[0] * dims[1] * dims[2], 128):
        i = (
            (
                (n // (dims[1] * dims[2]) + a[0]) * v.dims[1]
                + (n // dims[2]) % dims[1]
                + a[1]
            )
            * v.dims[2]
            + n % dims[2]
            + a[2]
        )
        if v.body[i] > 0.0 and distance(v, i, j, edges) < v.pitch:
            wp.atomic_max(hits, j, 1)
            wp.atomic_max(any_hit, 0, 1)
            return


@wp.kernel
def consume(
    v: Volume,
    b: Solid,
    edges: wp.array3d(dtype=wp.vec3),
    axis: wp.array[wp.vec3],
    hits: wp.array[int],
    tips: wp.array[wp.transform],
):
    a, k = wp.tid()
    i = v.cells[k]
    j = v.owner[a, i]
    if j < 0:
        p = v.anchor[a, k]
        if p >= 0 and v.counts[a, 1] > 0:
            part = v.owner[a, p]
            if part >= 0 and hits[part] != 0:
                # Continue the zero surface on the air side without
                # charging fracture twice.
                v.phi[a, i] = wp.min(v.phi[a, i], distance(v, i, part, edges))
        return
    if hits[j] == 0:
        return
    q = v.rest[k]
    old = v.distance[a, k]
    low = wp.min(
        wp.min(edges[j, 0, 0], edges[j, 0, 1]), wp.min(edges[j, 1, 0], edges[j, 1, 1])
    )
    high = wp.max(
        wp.max(edges[j, 0, 0], edges[j, 0, 1]), wp.max(edges[j, 1, 0], edges[j, 1, 1])
    )
    offset = wp.max(wp.vec3(), wp.max(low - q, q - high))
    limit = old + v.radius + 1.0e-5
    if wp.dot(offset, offset) > limit * limit:
        return
    d = distance(v, i, j, edges)
    if d >= old:
        return
    # Only the sharp side of the edge can remove material. Local motion includes
    # translation and rotation of BOTH the wrist and the current material body.
    m, n = edges[j, 1, 0], edges[j, 1, 1]
    frac = wp.clamp(
        wp.dot(q - m, n - m) / wp.max(wp.length_sq(n - m), 1.0e-12), 0.0, 1.0
    )
    delta = wp.lerp(m - edges[j, 0, 0], n - edges[j, 0, 1], frac)
    advance = wp.dot(delta, axis[j])
    if advance <= 1.0e-8:
        return
    # A withdrawing blade can come to rest against another wall. The first
    # inward step must pay for at most its actual indentation, never a full
    # layer that happened to enter the swept region during withdrawal.
    d = wp.max(d, wp.min(old, v.pitch) - advance)
    if d >= old:
        return
    v.distance[a, k] = d
    # The field only shrinks. Each sample enters the surface band at most
    # once, even when it is later eroded and retained as an inertial anchor.
    band = 1.04 * v.pitch
    if v.phi[a, i] > band and d <= band:
        slot = wp.atomic_add(v.surface_count, a, 1)
        v.surface[a, slot] = k
    v.phi[a, i] = wp.min(v.body[i], d)
    if old > 0.0 and d <= 0.0:
        if wp.atomic_add(v.flags, a, 0, 1) == 0:
            row = wp.atomic_add(v.remaining, 0, 1)
            v.rows[row] = a
        wp.atomic_add(v.counts, a, 0, 1)
    # Convert new kerf volume to area. Smooth over one sample thickness.
    # Charge the remainder to the crossing cell when it leaves the volume.
    h = v.pitch
    phi0 = wp.clamp(old / h, 0.0, 1.0)
    phi1 = wp.clamp(d / h, 0.0, 1.0)
    ds = phi0 - phi1
    if ds <= 0.0:
        return
    area = h * h * h / (2.0 * v.radius + h) * ds
    energy = v.toughness * area * v.fracture_scale[k]
    r = relative(b, j, wp.lerp(m, n, frac))
    travel = wp.quat_rotate(b.rot[j], delta + wp.cw_mul(b.strain[j], delta))
    force = travel * (energy / wp.max(wp.length_sq(travel), 1.0e-18))
    # Wrench and work use one common contact point, including moment arms.
    wp.atomic_add(b.edge_load, j, wp.spatial_vector(force, wp.cross(r, force)))
    e = a // 2
    point = b.pos[j] + r
    arm = point - wp.transform_get_translation(tips[2 * e])
    wp.atomic_add(v.probe, e, 0, wp.spatial_vector(-force, wp.cross(arm, -force)))
    wp.atomic_add(v.work, a, 0, energy)
    wp.atomic_add(v.work, a, 1, wp.dot(force, travel))
    wp.atomic_add(v.work, a, 2, area)


@wp.func
def row(v: Volume, r: int):
    return v.rows[v.remaining[0] - 1 - r]


@wp.kernel
def active_rows(v: Volume, scratch: wp.array2d(dtype=float)):
    r, i = wp.tid()
    scratch[r, i] = -1.0
    if r < v.remaining[0]:
        scratch[r, i] = v.phi[row(v, r), i]


@wp.kernel
def finish_chunk(v: Volume, chunk: int):
    v.remaining[0] = wp.max(v.remaining[0] - chunk, 0)


@wp.kernel
def collect_live(v: Volume, b: Solid):
    e = wp.tid()
    n = int(0)
    for slot in range(2 * SLOTS):
        j = 2 * SLOTS * e + slot
        if b.mass[j] > 0.0:
            n += 1
            v.live[e, n] = j
    v.live[e, 0] = n


@wp.func
def inherit(b: Solid, src: int, dst: int):
    b.pos[dst] = b.pos[src]
    b.rot[dst] = b.rot[src]
    b.center[dst] = b.center[src]
    b.vel[dst] = b.vel[src]
    b.spin[dst] = b.spin[src]
    b.strain[dst] = b.strain[src]
    b.rate[dst] = b.rate[src]
    b.last[dst, 0] = b.last[src, 0]
    b.last[dst, 1] = b.last[src, 1]


@wp.kernel
def assign(
    v: Volume,
    b: Solid,
    count: wp.array[int],
    pairs: wp.array2d(dtype=wp.vec2i),
    slots: wp.array2d(dtype=int),
    parents: wp.array2d(dtype=int),
):
    r = wp.tid()
    if r >= v.remaining[0]:
        return
    a = row(v, r)
    total = count[r]
    if total > SLOTS:
        v.flags[a, 1] = 2
        return
    # Preserve the largest descendant in the parent slot. GPU union-find
    # emissions are unordered, so use the minimum material index to break ties.
    used = int(0)  # noqa: RUF046, UP018
    for k in range(total):
        p = pairs[r, k]
        j = v.owner[a, p[0]]
        parents[r, k] = j
        keep = bool(True)  # noqa: UP018
        for index in range(total):
            other = pairs[r, index]
            if v.owner[a, other[0]] == j and (
                other[1] > p[1] or (other[1] == p[1] and other[0] < p[0])
            ):
                keep = False
        if keep:
            used = used | (1 << (j % SLOTS))
            slots[r, k] = j
        else:
            slots[r, k] = -1
    for k in range(total):
        if slots[r, k] < 0:
            for index in range(SLOTS):
                if (used & (1 << index)) == 0:
                    j = a * SLOTS + index
                    used = used | (1 << index)
                    inherit(b, parents[r, k], j)
                    slots[r, k] = j
                    break
    for index in range(SLOTS):
        if (used & (1 << index)) == 0:
            b.mass[a * SLOTS + index] = 0.0
    v.counts[a, 1] = total
    if total == 0:
        v.flags[a, 1] = 3


@wp.kernel
def displace(v: Volume, labels: wp.array2d(dtype=int)):
    # A knife compresses pulp to either side of a slot. Preserve its inertial
    # mass at the original material coordinates, attached to a nearby survivor
    # from the same parent. Only unresolved debris leaves the mass budget.
    r, k = wp.tid()
    if r >= v.remaining[0]:
        return
    a = row(v, r)
    if v.flags[a, 1] != 0:
        return
    p = v.anchor[a, k]
    if p < 0 or labels[r, p] >= 0:
        return
    h = v.dims[2]
    w = v.dims[1] * h
    x = p // w
    y = (p // h) % v.dims[1]
    z = p % h
    for step in range(1, 4):
        for axis in range(6):
            dim = axis // 2
            delta = step * (1 - 2 * (axis % 2))
            q = wp.vec3i(x, y, z)[dim] + delta
            if q < 0 or q >= v.dims[dim]:
                continue
            cell = p + delta * wp.vec3i(w, h, 1)[dim]
            if labels[r, cell] >= 0 and v.owner[a, cell] == v.owner[a, p]:
                v.anchor[a, k] = cell
                return
    v.anchor[a, k] = -1


@wp.func
def resolve(
    r: int,
    root: int,
    count: wp.array[int],
    pairs: wp.array2d(dtype=wp.vec2i),
    slots: wp.array2d(dtype=int),
):
    if root >= 0:
        for index in range(count[r]):
            if pairs[r, index][0] == root:
                return slots[r, index]
    return -1


@wp.kernel
def moments(
    v: Volume,
    labels: wp.array2d(dtype=int),
    count: wp.array[int],
    pairs: wp.array2d(dtype=wp.vec2i),
    slots: wp.array2d(dtype=int),
    sums: wp.array2d(dtype=int),
    inverse: wp.array[int],
    bounds: wp.array2d(dtype=int),
):
    r, xy = wp.tid()
    if r >= v.remaining[0]:
        return
    a = row(v, r)
    if v.flags[a, 1] != 0:
        return
    x = xy // v.dims[1]
    y = xy % v.dims[1]
    start = xy * v.dims[2]
    prev = int(-1)
    length = int(0)
    zz = int(0)
    zsum = int(0)
    # Flush a segment's integer moments once per run, not once per cell.
    for z in range(v.dims[2] + 1):
        j = int(-1)
        if z < v.dims[2]:
            i = start + z
            k = inverse[i]
            if k >= 0:
                root = labels[r, i]
                j = resolve(r, root, count, pairs, slots)
                v.owner[a, i] = j
                if j < 0:
                    if root >= 0:
                        v.phi[a, i] = -0.5 * v.pitch
                        wp.atomic_add(v.counts, a, 2, 1)
                    p = v.anchor[a, k]
                    if p >= 0:
                        j = resolve(r, labels[r, p], count, pairs, slots)
                        if j < 0:
                            v.anchor[a, k] = -1
        if prev != j:
            if prev >= 0:
                slot = r * SLOTS + prev % SLOTS
                wp.atomic_min(bounds, slot, 0, x)
                wp.atomic_min(bounds, slot, 1, y)
                wp.atomic_min(bounds, slot, 2, z - length)
                wp.atomic_max(bounds, slot, 3, x)
                wp.atomic_max(bounds, slot, 4, y)
                wp.atomic_max(bounds, slot, 5, z - 1)
                wp.atomic_add(sums, slot, 0, length)
                wp.atomic_add(sums, slot, 1, x * length)
                wp.atomic_add(sums, slot, 2, y * length)
                wp.atomic_add(sums, slot, 3, zsum)
                wp.atomic_add(sums, slot, 4, x * x * length)
                wp.atomic_add(sums, slot, 5, y * y * length)
                wp.atomic_add(sums, slot, 6, zz)
                wp.atomic_add(sums, slot, 7, x * y * length)
                wp.atomic_add(sums, slot, 8, y * zsum)
                wp.atomic_add(sums, slot, 9, x * zsum)
            length = 0
            zsum = 0
            zz = 0
            prev = j
        length += 1
        zz += z * z
        zsum += z


@wp.kernel
def mass_properties(
    v: Volume, b: Solid, sums: wp.array2d(dtype=int), bounds: wp.array2d(dtype=int)
):
    k = wp.tid()
    r = k // SLOTS
    if r >= v.remaining[0]:
        return
    j = row(v, r) * SLOTS + k % SLOTS
    if sums[k, 0] == 0:
        return
    # A trilinear stencil can see this fragment up to one cell beyond
    # the outermost owned sample. Include displaced mass conservatively.
    b.lower[j] = v.origin + v.pitch * wp.vec3(
        float(bounds[k, 0]) - 1.01,
        float(bounds[k, 1]) - 1.01,
        float(bounds[k, 2]) - 1.01,
    )
    b.upper[j] = v.origin + v.pitch * wp.vec3(
        float(bounds[k, 3]) + 1.01,
        float(bounds[k, 4]) + 1.01,
        float(bounds[k, 5]) + 1.01,
    )
    n = float(sums[k, 0])
    mean = wp.vec3(float(sums[k, 1]), float(sums[k, 2]), float(sums[k, 3])) / n
    center = v.origin + mean * v.pitch
    d = relative(b, j, center)
    b.vel[j] = velocity(b, j, d)
    b.pos[j] += d
    b.center[j] = center
    mass = v.cellmass * n
    b.mass[j] = mass
    xx = float(sums[k, 4]) / n - mean[0] * mean[0] + 1.0 / 12.0
    yy = float(sums[k, 5]) / n - mean[1] * mean[1] + 1.0 / 12.0
    zz = float(sums[k, 6]) / n - mean[2] * mean[2] + 1.0 / 12.0
    xy = mean[0] * mean[1] - float(sums[k, 7]) / n
    yz = mean[1] * mean[2] - float(sums[k, 8]) / n
    xz = mean[0] * mean[2] - float(sums[k, 9]) / n
    b.inertia[j] = wp.mat33(yy + zz, xy, xz, xy, xx + zz, yz, xz, yz, xx + yy) * (
        mass * v.pitch * v.pitch
    )
    update_bounds(b, j)
