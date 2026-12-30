"""Batched implicit elastoplastic strands with capsule self-contact.

One CUDA block owns one strand. Each axial Hessian is block tridiagonal.
Eliminate alternating vertices and back-substitute in reverse order. In
particular, neither the implicit objective nor the nonlinear line search
depends on the number of environments.
"""

import numpy as np
import warp as wp

from .device import cuda_device

F = wp.float64
V = wp.vec3d
M = wp.mat33d
ZERO = wp.constant(F(0.0))
ONE = wp.constant(F(1.0))
EPS = wp.constant(F(1.0e-8))


# All lanes including padding participate. The helpers require a power-of-two
# block with at least one warp. Grids launched below have no partial blocks.
@wp.func_native("__syncthreads();")
def _barrier():
    ...


@wp.func_native("""
    __shared__ double partial[32];
    int lane = threadIdx.x & 31;
    int group = threadIdx.x >> 5;
    double x = value;
    for (int i=16; i; i>>=1)
        x += __shfl_down_sync(0xffffffff, x, i);
    if (lane == 0) partial[group] = x;
    __syncthreads();
    x = lane < (blockDim.x >> 5) ? partial[lane] : 0.0;
    __syncthreads();
    for (int i=16; i; i>>=1)
        x += __shfl_down_sync(0xffffffff, x, i);
    return __shfl_sync(0xffffffff, x, 0);
""")
def _sum(value: F) -> F:
    ...


@wp.func_native("""
    __shared__ double sums[32];
    int lane = threadIdx.x & 31;
    int group = threadIdx.x >> 5;
    double x = value;
    for (int i=1; i<32; i<<=1) {
        double y = __shfl_up_sync(0xffffffff, x, i);
        if (lane >= i) x += y;
    }
    if (lane == 31) sums[group] = x;
    __syncthreads();
    double prev = 0;
    for (int i=0; i<group; ++i) prev += sums[i];
    return prev + x;
""")
def _prefix(value: F) -> F:
    ...


@wp.struct
class Material:
    mass: wp.array(dtype=F)
    initial: wp.array(dtype=F)
    volume: wp.array(dtype=F)
    radial_compression: int
    young_dt2: F
    dt: F
    bend: F
    decay: F
    retain: F
    yield_ratio: F
    flow: F
    floor: F


@wp.struct
class Fields:
    q: wp.array2d(dtype=V)
    v: wp.array2d(dtype=V)
    rest: wp.array2d(dtype=F)
    predicted: wp.array2d(dtype=V)
    target: wp.array2d(dtype=V)
    pin: wp.array2d(dtype=int)
    grip: wp.array2d(dtype=V)
    radius: wp.array2d(dtype=F)
    inv: wp.array2d(dtype=F)
    compliance: wp.array2d(dtype=F)
    stiffness: wp.array2d(dtype=F)
    shift: wp.array2d(dtype=V)
    count: wp.array2d(dtype=int)
    error: wp.array(dtype=int)
    grip_error: wp.array(dtype=F)


@wp.struct
class Blocks:
    diagonal: wp.array2d(dtype=M)
    lower: wp.array2d(dtype=M)
    upper: wp.array2d(dtype=M)
    rhs: wp.array2d(dtype=V)


@wp.kernel(enable_backward=False)
def _predict(p: Material, s: Fields, multiplier: wp.array(dtype=F)):
    e, i = wp.tid()
    n = p.initial.shape[0]
    old = s.q[e, i]
    q = old + p.dt * s.v[e, i]
    q[2] -= F(9.81) * p.dt * p.dt
    if i > 0 and i < n:
        q += p.bend * (s.q[e, i-1] + s.q[e, i+1] - F(2.0) * old)
    inv = ONE / p.mass[i]
    if s.pin[e, i] != 0:
        inv = ZERO
        q = s.grip[e, i]
    s.inv[e, i] = inv
    s.target[e, i] = q
    s.predicted[e, i] = q
    if i < n:
        length = wp.max(wp.length(s.q[e, i+1] - old), EPS)
        s.radius[e, i] = wp.sqrt(p.volume[i] / (F(3.141592653589793) * length))
        # Radial compression of a strip of projected area 2*r*L over
        # thickness 2*r gives k = E*L. Store 1/(k*dt^2) in inverse kg.
        s.compliance[e, i] = F(p.radial_compression) / (p.young_dt2 * multiplier[e] * length)
        r = s.rest[e, i]
        s.stiffness[e, i] = (p.young_dt2 * multiplier[e] * p.volume[i]
                             * wp.pow(r / p.initial[i], F(2.25)) / (r * r))


@wp.kernel(enable_backward=False)
def _assemble(p: Material, s: Fields, a: Blocks):
    e, i = wp.tid()
    identity = wp.identity(n=3, dtype=F)
    lower = M()
    upper = M()
    diag = identity
    rhs = V()
    if s.inv[e, i] > ZERO:
        q = s.predicted[e, i]
        diag = identity * p.mass[i]
        rhs = (s.target[e, i] - q) * p.mass[i]
        for j in range(2):
            other = i + j*2 - 1
            k = i + j - 1
            if k >= 0 and k < p.initial.shape[0]:
                d = s.predicted[e, other] - q
                length = wp.max(EPS, wp.length(d))
                unit = d / length
                strain = length - s.rest[e, k]
                axial = wp.outer(unit, unit)
                stiffness = s.stiffness[e, k]
                h = stiffness * (axial + (identity - axial) * (wp.max(ZERO, strain) / length))
                diag += h
                rhs += (stiffness * strain) * unit
                if s.inv[e, other] > ZERO:
                    if j == 0:
                        lower = -h
                    else:
                        upper = -h
    a.diagonal[e, i] = diag
    a.lower[e, i] = lower
    a.upper[e, i] = upper
    a.rhs[e, i] = rhs


@wp.func
def _inverse(a: M):
    # Positive definite Schur blocks. Factor LDL^T to avoid cancellation in
    # the determinant of a highly anisotropic segment near compression.
    x = ONE / a[0, 0]
    b = a[1, 0] * x
    c = a[2, 0] * x
    y = ONE / (a[1, 1] - b * a[0, 1])
    d = (a[2, 1] - c * a[0, 1]) * y
    z = ONE / (a[2, 2] - c * a[0, 2] - d * (a[1, 2] - b * a[0, 2]))
    f = d * b - c
    u = -b * y - f * d * z
    return M(x+b*b*y+f*f*z, u, f*z, u, y+d*d*z, -d*z, f*z, -d*z, z)


@wp.kernel(enable_backward=False)
def _solve(a: Blocks, n: int):
    e, lane = wp.tid()
    stride = int(1)
    while stride <= n:
        j = (lane * 2 + 1) * stride
        if j <= n:
            inv = _inverse(a.diagonal[e, j])
            a.rhs[e, j] = inv * a.rhs[e, j]
            a.lower[e, j] = inv * a.lower[e, j]
            a.upper[e, j] = inv * a.upper[e, j]
        _barrier()
        i = lane * 2 * stride
        if i <= n:
            diag = a.diagonal[e, i]
            rhs = a.rhs[e, i]
            if i >= stride:
                left = a.lower[e, i]
                diag -= left * a.upper[e, i-stride]
                rhs -= left * a.rhs[e, i-stride]
                a.lower[e, i] = -(left * a.lower[e, i-stride])
            if i + stride <= n:
                right = a.upper[e, i]
                diag -= right * a.lower[e, i+stride]
                rhs -= right * a.rhs[e, i+stride]
                a.upper[e, i] = -(right * a.upper[e, i+stride])
            a.diagonal[e, i] = diag
            a.rhs[e, i] = rhs
        _barrier()
        stride *= 2
    if lane == 0:
        a.rhs[e, 0] = _inverse(a.diagonal[e, 0]) * a.rhs[e, 0]
    while stride > 1:
        stride = stride // 2
        _barrier()
        i = (lane * 2 + 1) * stride
        if i <= n:
            rhs = a.rhs[e, i] - a.lower[e, i] * a.rhs[e, i-stride]
            if i + stride <= n:
                rhs -= a.upper[e, i] * a.rhs[e, i+stride]
            a.rhs[e, i] = rhs


@wp.kernel(enable_backward=False)
def _line(p: Material, s: Fields, a: Blocks):
    e, i = wp.tid()
    n = p.initial.shape[0]
    distance = V()
    change = V()
    delta = V()
    edge = V()
    mass = F(0.0)
    k = F(0.0)
    r = F(0.0)
    if i <= n:
        distance = s.predicted[e, i] - s.target[e, i]
        change = a.rhs[e, i]
        mass = p.mass[i]
    if i < n:
        edge = a.rhs[e, i+1] - change
        delta = s.predicted[e, i+1] - s.predicted[e, i]
        k = s.stiffness[e, i]
        r = s.rest[e, i]
    strain = wp.max(EPS, wp.length(delta)) - r
    energy = _sum(mass * wp.dot(distance, distance) + k * strain * strain)
    scale = F(1.0)
    for it in range(5):
        residual = wp.length(delta + scale * edge) - r
        x = distance + scale * change
        cost = _sum(mass * wp.dot(x, x) + k * residual * residual)
        if cost <= energy:
            if i <= n:
                s.predicted[e, i] += scale * change
            break
        scale *= F(0.5)


@wp.struct
class Contacts:
    lengths: wp.array2d(dtype=F)
    arc: wp.array2d(dtype=F)
    middle: wp.array2d(dtype=V)
    lo: wp.array2d(dtype=V)
    hi: wp.array2d(dtype=V)
    second: wp.array2d(dtype=V)


@wp.kernel(enable_backward=False)
def _bounds(s: Fields, c: Contacts, n: int):
    e, i = wp.tid()
    length = F(0.0)
    if i < n:
        a = s.predicted[e, i]
        b = s.predicted[e, i+1]
        length = wp.length(b - a)
        c.lengths[e, i] = length
        c.middle[e, i] = (a + b) * F(0.5)
    prefix = _prefix(length)
    if i < n:
        c.arc[e, i] = prefix - F(0.5) * length
    # Eight consecutive capsules per box. The per-segment sphere and
    # material-distance tests are still applied inside each box.
    if i * 8 < n:
        lo = V(F(1.0e10))
        hi = V(F(-1.0e10))
        for j in range(8):
            k = i*8 + j
            if k < n:
                p0 = s.predicted[e, k]
                p1 = s.predicted[e, k+1]
                radius = V(s.radius[e, k])
                lo = wp.min(lo, wp.min(p0, p1) - radius)
                hi = wp.max(hi, wp.max(p0, p1) + radius)
        c.lo[e, i] = lo
        c.hi[e, i] = hi


@wp.func
def closest(a: V, b: V, c: V, d: V):
    u = b-a
    v = d-c
    w = a-c
    uu = wp.dot(u, u)
    vv = wp.dot(v, v)
    uv = wp.dot(u, v)
    ud = wp.dot(u, w)
    vd = wp.dot(v, w)
    det = uu * vv - uv * uv
    s = F(0.0)
    if det > F(1.0e-18):
        s = wp.clamp((uv * vd - vv * ud) / det, ZERO, ONE)
    t = (uv * s + vd) / wp.max(vv, F(1.0e-12))
    if t < ZERO or t > ONE:
        t = wp.clamp(t, ZERO, ONE)
        s = wp.clamp((uv * t - ud) / wp.max(uu, F(1.0e-12)), ZERO, ONE)
    return s, t, w + s*u - t*v


@wp.kernel(enable_backward=False)
def _contact(s: Fields, c: Contacts, n: int):
    # Gather both ends in material order. No atomics or fixed pair capacity.
    e, k = wp.tid()
    first = V()
    second = V()
    hits = int(0)
    p = s.predicted[e, k]
    q = s.predicted[e, k+1]
    r0 = s.radius[e, k]
    lo = wp.min(p, q) - V(r0)
    hi = wp.max(p, q) + V(r0)
    arc = c.arc[e, k]
    length = c.lengths[e, k]
    mid = c.middle[e, k]
    for group in range(c.lo.shape[1]):
        l = c.lo[e, group]
        h = c.hi[e, group]
        if (hi[0] < l[0] or hi[1] < l[1] or hi[2] < l[2]
                or lo[0] > h[0] or lo[1] > h[1] or lo[2] > h[2]):
            continue
        for other in range(8*group, wp.min(n, 8*group+8)):
            if wp.abs(other-k) <= 2:
                continue
            radius = r0 + s.radius[e, other]
            half = F(0.5) * (length + c.lengths[e, other])
            if wp.abs(c.arc[e, other]-arc) <= F(1.6)*radius + half:
                continue
            if wp.length(mid-c.middle[e, other]) >= radius + half:
                continue
            i = wp.min(other, k)
            j = wp.max(other, k)
            u, v, delta = closest(s.predicted[e, i], s.predicted[e, i+1],
                                  s.predicted[e, j], s.predicted[e, j+1])
            dist = wp.length(delta)
            if dist >= radius:
                continue
            magnitude = dist
            if dist <= EPS:
                if s.compliance[e, i] == ZERO:
                    continue
                delta = (s.q[e, i] - s.q[e, j] + u * (s.q[e, i+1] - s.q[e, i])
                         - v * (s.q[e, j+1] - s.q[e, j]))
                magnitude = wp.length(delta)
                if magnitude <= EPS:
                    wp.atomic_or(s.error, e, 4)
                    continue
            w0 = ONE-u
            w1 = v-ONE
            denom = (s.inv[e, i]*w0*w0 + s.inv[e, i+1]*u*u
                     + s.inv[e, j]*w1*w1 + s.inv[e, j+1]*v*v)
            # Two deformable segments compress in series. Near a pinned
            # endpoint the movable weights can vanish, even at finite load.
            denom += s.compliance[e, i] + s.compliance[e, j]
            correction = (F(0.75)*(radius-dist)/wp.max(denom, EPS)) * (delta/magnitude)
            first += (s.inv[e, k] * wp.where(i == k, w0, w1)) * correction
            second += (s.inv[e, k+1] * wp.where(i == k, u, -v)) * correction
            hits += 1
    s.shift[e, k] = first
    c.second[e, k] = second
    s.count[e, k] = hits


@wp.kernel(enable_backward=False)
def _project(p: Material, s: Fields, c: Contacts):
    e, i = wp.tid()
    n = p.initial.shape[0]
    dx = V()
    count = int(0)
    if i < n:
        dx = s.shift[e, i]
        count = s.count[e, i]
    if i > 0:
        dx += c.second[e, i-1]
        count += s.count[e, i-1]
    old = s.predicted[e, i]
    new = old + dx / wp.sqrt(F(wp.max(1, count)))
    if s.inv[e, i] > ZERO:
        r = F(0.5) * (s.radius[e, wp.min(i, n-1)] + s.radius[e, wp.max(i-1, 0)])
        new[2] = wp.max(new[2], p.floor + r)
    s.predicted[e, i] = new
    s.target[e, i] += new - old


@wp.kernel(enable_backward=False)
def _finish(p: Material, s: Fields):
    e, i = wp.tid()
    n = p.initial.shape[0]
    q = s.predicted[e, i]
    v = p.decay * (q - s.q[e, i])
    r = F(0.5) * (s.radius[e, wp.min(i, n-1)] + s.radius[e, wp.max(0, i-1)])
    if s.inv[e, i] > ZERO and q[2] <= p.floor + r + F(1.0e-6):
        v[0] *= p.retain
        v[1] *= p.retain
    if i < n:
        length = wp.length(s.predicted[e, i+1] - q)
        s.rest[e, i] += p.flow * wp.max(ZERO, length - p.yield_ratio * s.rest[e, i])
    if not wp.isfinite(q[0]+q[1]+q[2]+v[0]+v[1]+v[2]):
        wp.atomic_or(s.error, e, 1)
    if s.pin[e, i] != 0:
        error = wp.length(s.grip[e, i]-q)
        if error > ZERO:
            wp.atomic_max(s.grip_error, e, error)
        if error >= EPS:
            wp.atomic_or(s.error, e, 2)
    s.v[e, i] = v
    s.q[e, i] = q


class StrandBatch:
    def __init__(self, strand, num_envs, dt, floor, *, device):
        if isinstance(num_envs, bool) or not isinstance(num_envs, int) or num_envs < 1:
            raise ValueError("positive integer world count required")
        if not np.isfinite(dt) or dt <= 0 or not np.isfinite(floor):
            raise ValueError("positive timestep and finite floor height required")
        if strand.n >= 1024:
            raise ValueError("one CUDA block supports at most 1023 segments per strand")
        self.device = cuda_device(device)
        self.num_envs = num_envs
        cfg = strand.cfg
        self.iterations = cfg["iterations"]
        self.n = n = strand.n
        self.width = max(32, 1 << n.bit_length())
        self.nodes = (num_envs, n+1)
        self.edges = (num_envs, n)
        self.block = (num_envs, self.width)
        # At the finest reduction level lane k handles vertices 2k and
        # 2k+1. No later level needs more lanes. Keep one block per strand.
        self.solve_width = max(32, self.width // 2)
        self.solve_block = (num_envs, self.solve_width)
        self.s = s = Fields()
        self.c = c = Contacts()
        self.a = a = Blocks()
        self.p = p = Material()
        p.dt = dt
        p.bend = cfg["bending"]
        p.floor = floor
        p.decay = np.exp(-cfg["damping_s"]*dt)/dt
        p.retain = strand.floor_velocity_retention
        p.young_dt2 = cfg["young_pa"]*dt*dt
        p.radial_compression = int(strand.radial_compression)
        p.yield_ratio = 1 + cfg["yield_strain"]
        p.flow = 1 - np.exp(-cfg["flow_s"]*dt)
        with wp.ScopedDevice(self.device):
            p.initial = wp.array(strand.initial_rest, dtype=F)
            p.mass = wp.array(strand.mass, dtype=F)
            p.volume = wp.array(strand.volume, dtype=F)
            self.young_scale = wp.ones(num_envs, dtype=F)
            self.positions = wp.array(np.tile(strand.q, (num_envs, 1, 1)), dtype=V)
            self.lengths = wp.array(np.tile(strand.rest, (num_envs, 1)), dtype=F)
            s.q = wp.clone(self.positions)
            s.rest = wp.clone(self.lengths)
            s.error = wp.zeros(num_envs, dtype=int)
            s.grip_error = wp.zeros(num_envs, dtype=F)
            for key in ("v", "predicted", "target", "grip", "shift"):
                setattr(s, key, wp.zeros(self.nodes, dtype=V))
            for key in ("pin", "count"):
                setattr(s, key, wp.zeros(self.nodes, dtype=int))
            s.inv = wp.empty(self.nodes, dtype=F)
            s.radius = wp.empty(self.edges, dtype=F)
            s.compliance = wp.empty(self.edges, dtype=F)
            s.stiffness = wp.empty(self.edges, dtype=F)
            for key in ("diagonal", "lower", "upper"):
                setattr(a, key, wp.empty(self.nodes, dtype=M))
            a.rhs = wp.empty(self.nodes, dtype=V)
            c.lengths = wp.empty(self.edges, dtype=F)
            c.arc = wp.empty(self.edges, dtype=F)
            c.middle = wp.empty(self.edges, dtype=V)
            c.second = wp.empty(self.edges, dtype=V)
            c.lo = wp.empty((num_envs, (n+7)//8), dtype=V)
            c.hi = wp.empty_like(c.lo)

    def reset(self):
        wp.copy(self.s.q, self.positions)
        wp.copy(self.s.rest, self.lengths)
        self.s.v.zero_()
        self.s.pin.zero_()
        self.s.error.zero_()
        self.s.grip_error.zero_()

    def step(self):
        p, s, a, c = self.p, self.s, self.a, self.c
        kw = dict(device=self.device)
        wp.launch(_predict, self.nodes, inputs=[p, s, self.young_scale], **kw)
        for _ in range(self.iterations):
            wp.launch(_assemble, self.nodes, inputs=[p, s, a], **kw)
            wp.launch(_solve, self.solve_block, inputs=[a, self.n], block_dim=self.solve_width, **kw)
            wp.launch(_line, self.block, inputs=[p, s, a], block_dim=self.width, **kw)
            wp.launch(_bounds, self.block, inputs=[s, c, self.n], block_dim=self.width, **kw)
            wp.launch(_contact, self.edges, inputs=[s, c, self.n], **kw)
            wp.launch(_project, self.nodes, inputs=[p, s, c], **kw)
        wp.launch(_finish, self.nodes, inputs=[p, s], **kw)
