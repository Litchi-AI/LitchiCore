"""Implicit double-precision sheet dynamics for independent CUDA meshes."""
import math

import numpy as np
import warp as wp

from . import sheet_topology as topology
from .sheet_topology import Mesh, F

V = wp.vec3d
BLOCK = 256


@wp.struct
class Operator:
    h: F
    decay: F
    young: F
    bend: F
    center: V
    rotation: wp.mat33d
    offsets: wp.array(dtype=V)
    compliance: wp.array3d(dtype=F)
    rest: wp.array2d(dtype=V)
    length: wp.array2d(dtype=F)
    spring: wp.array2d(dtype=F)
    resolved: wp.array2d(dtype=int)
    boundary: wp.array2d(dtype=wp.vec4d)
    origin: wp.array2d(dtype=V)
    before: wp.array2d(dtype=V)
    base: wp.array2d(dtype=V)
    direction: wp.array2d(dtype=V)
    rhs: wp.array2d(dtype=V)
    normal: wp.array2d(dtype=V)
    active: wp.array(dtype=int)
    retries: wp.array(dtype=int)
    again: wp.array(dtype=int)
    peak_strain: wp.array(dtype=F)
    failed: wp.array(dtype=int)


@wp.kernel(enable_backward=False)
def _clear(m: Mesh, p: Operator):
    e, i, lane = wp.tid()
    if m.changed[e] and i < m.info[e].vertices:
        for j in range(lane, m.info[e].vertices, 32):
            p.compliance[e, i, j] = F(0.)
        if lane == 0:
            uv = m.uv[e, i]
            p.rest[e, i] = p.rotation * V(uv[0], uv[1], F(0.))+p.center+p.offsets[e]


@wp.kernel(enable_backward=False)
def _assemble(m: Mesh, p: Operator):
    # Assembly order is independent of occupancy and world count. Only changed
    # domains execute this infrequent pass. Include all nine consistent mass
    # entries of each retained element, including fixed/free coupling.
    e = wp.tid()
    if not m.changed[e]:
        return
    for i in range(m.info[e].faces):
        f = m.faces[e, i]
        w = m.area[e, i]*m.density*m.thickness/(F(12.)*p.h*p.h)
        for j in range(3):
            for k in range(3):
                p.compliance[e, f[j], f[k]] += w*F(1+int(j == k))
    minimum = m.thickness*F(.5)
    frequency = p.young/m.density/(minimum*minimum)
    nominal = p.young*minimum
    for i in range(m.info[e].edges):
        ids = m.edges[e, i]
        a, b, c, d = ids[0], ids[1], ids[2], ids[3]
        u = m.uv[e, b]-m.uv[e, a]
        length = wp.length(u)
        mass = wp.min(m.mass[e, a], m.mass[e, b])
        spring = wp.min(nominal, mass*frequency)
        p.spring[e, i] = spring
        p.length[e, i] = length
        p.resolved[e, i] = int(length >= minimum and spring >= nominal*F(.999999999999))
        p.compliance[e, a, a] += spring
        p.compliance[e, b, b] += spring
        p.compliance[e, a, b] -= spring
        p.compliance[e, b, a] -= spring
        if d < 0:
            continue
        tangent = u/length
        normal = wp.vec2d(-tangent[1], tangent[0])
        vc, vd = m.uv[e, c]-m.uv[e, a], m.uv[e, d]-m.uv[e, a]
        hc, hd = wp.abs(wp.dot(vc, normal)), wp.abs(wp.dot(vd, normal))
        if wp.min(hc, hd) < F(1.e-12):
            continue
        uc, ud = wp.dot(vc, tangent)/length, wp.dot(vd, tangent)/length
        scale = wp.min(F(1.), wp.min(hc, hd)/minimum)
        stencil = scale*wp.vec4d(-(F(1.)-uc)/hc-(F(1.)-ud)/hd, -uc/hc-ud/hd, F(1.)/hc, F(1.)/hd)
        mass = wp.min(mass, wp.min(m.mass[e, c], m.mass[e, d]))
        weight = wp.min(p.bend*length/wp.max(hc+hd, minimum),
                        mass*frequency/wp.max(wp.cw_mul(stencil, stencil)))
        for j in range(4):
            for k in range(4):
                p.compliance[e, ids[j], ids[k]] += weight*stencil[j]*stencil[k]


@wp.kernel(enable_backward=False)
def _scale(m: Mesh, p: Operator):
    e, i = wp.tid()
    if not m.changed[e] or i >= m.info[e].vertices:
        return
    pos = V()
    value = F(0.)
    for j in range(m.info[e].vertices):
        a = p.compliance[e, i, j]
        if m.fixed[e, j]:
            pos += a*p.rest[e, j]
            value += a
        if m.fixed[e, i] or m.fixed[e, j]:
            a = F(int(i == j))
        else:
            a *= p.h*p.h/wp.sqrt(m.mass[e, i]*m.mass[e, j])
        p.compliance[e, i, j] = a
    p.boundary[e, i] = wp.vec4d(pos[0], pos[1], pos[2], value)


# One cooperative block per dirty world. Sparse LDL^T, then a reverse sweep
# using inv[k,j] = -sum_i L[i,k]*inv[i,j] for j>k. Only the upper triangle
# is needed until the reverse pass. Reuse the matrix for its inverse.
@wp.func_native(r"""
#if defined(__CUDA_ARCH__)
    int t=threadIdx.x, stride=matrix.shape[1];
    auto* a=matrix.data+(long long)e*stride*stride;
    __shared__ double column[2048], partial[256], diag;
    __shared__ int ids[2048], count;
    for (int phase=0;phase<2;++phase) {
        for (int step=0;step<n;++step) {
            int k=phase?n-step-1:step;
            auto* row=a+k*stride;
            if (t==0) {
                count=0;
                diag=row[k];
                if (!(diag>0.)) failed.data[e]=10;
                if (!phase) diag=1./diag;
            }
            __syncthreads();
            // A warp compacts the sparsity pattern in column order.
            if (t<32) {
                int size=0;
                for (int base=k+1;base<n;base+=32) {
                    int i=base+t;
                    double x=i<n?row[i]:0.;
                    unsigned mask=__ballot_sync(0xffffffff,x!=0.);
                    if (x!=0.) {
                        int j=size+__popc(mask&((1u<<t)-1u));
                        ids[j]=i; column[j]=x;
                        if (!phase) row[i]=x*diag;
                    }
                    size+=__popc(mask);
                }
                if (!t) count=size;
            }
            __syncthreads();
            int nnz=count;
            if (!phase) {
                if (!t) row[k]=diag;
                for (int ij=t;ij<nnz*nnz;ij+=blockDim.x) {
                    int i=ij/nnz,j=ij%nnz;
                    if (i<=j) a[ids[i]*stride+ids[j]]-=column[i]*diag*column[j];
                }
            } else {
                for (int j=k+1+t;j<n;j+=blockDim.x) {
                    double value=0.;
                    for (int l=0;l<nnz;++l) value-=column[l]*a[ids[l]*stride+j];
                    row[j]=value;
                    a[j*stride+k]=value;
                }
                __syncthreads();
                double sum=0.;
                for (int i=t;i<nnz;i+=blockDim.x) sum+=column[i]*row[ids[i]];
                partial[t]=sum;
                __syncthreads();
                if (!t) {
                    double d=diag;
                    for (int i=0;i<nnz && i<blockDim.x;++i) d-=partial[i];
                    row[k]=d;
                }
            }
            __syncthreads();
        }
    }
#endif
""")
def _inverse(matrix: wp.array3d(dtype=F), failed: wp.array(dtype=int), e: int, n: int):
    ...


@wp.kernel(enable_backward=False)
def _factor(m: Mesh, p: Operator):
    e, t = wp.tid()
    if m.changed[e]:
        _inverse(p.compliance, p.failed, e, m.info[e].vertices)


@wp.kernel(enable_backward=False)
def _unscale(m: Mesh, p: Operator):
    e, i, lane = wp.tid()
    if not m.changed[e] or i >= m.info[e].vertices:
        return
    for j in range(lane, m.info[e].vertices, 32):
        a = F(0.)
        if not m.fixed[e, i] and not m.fixed[e, j]:
            a = p.compliance[e, i, j]*p.h*p.h/wp.sqrt(m.mass[e, i]*m.mass[e, j])
        p.compliance[e, i, j] = a
        if not wp.isfinite(a):
            p.failed[e] = 10


@wp.kernel(enable_backward=False)
def _start(m: Mesh, p: Operator):
    e, c = wp.tid()
    if c == 0:
        p.active[e] = int(m.info[e].invalid == 0 and not p.failed[e])
        p.retries[e] = 0
    if c < m.info[e].vertices:
        p.before[e, c] = m.x[e, c]
    if c >= m.info[e].components or m.info[e].invalid:
        return
    center = V()
    for i in range(m.info[e].vertices):
        if m.label[e, i] == c:
            center += m.mass[e, i]*m.x[e, i]
    p.origin[e, c] = center/m.total[e, c]


@wp.kernel(enable_backward=False)
def _prepare(m: Mesh, p: Operator):
    e, i = wp.tid()
    if not p.active[e] or i >= m.info[e].vertices:
        return
    if m.fixed[e, i]:
        m.x[e, i] = p.rest[e, i]
        return
    origin = p.origin[e, m.label[e, i]]
    load = V()
    for j in range(m.row[e, i], m.row[e, i+1]):
        corner = m.incident[e, j]
        tri = corner//3
        f = m.faces[e, tri]
        w = m.area[e, tri]*m.density*m.thickness/(F(12.)*p.h*p.h)
        for k in range(3):
            a = f[k]
            y = p.before[e, a]-origin + p.h*p.decay*m.v[e, a]
            y[2] -= F(9.81)*p.h*p.h
            load += w*F(1+int(a == i))*y
    b = p.boundary[e, i]
    p.base[e, i] = load - (V(b[0], b[1], b[2])-b[3]*origin)


@wp.kernel(enable_backward=False)
def _project(m: Mesh, p: Operator):
    e, i = wp.tid()
    if p.active[e] and i < m.info[e].edges:
        ids = m.edges[e, i]
        v = m.x[e, ids[1]]-m.x[e, ids[0]]
        p.direction[e, i] = (p.spring[e, i]*p.length[e, i]/wp.max(wp.length(v), F(1.e-15)))*v


@wp.kernel(enable_backward=False)
def _rhs(m: Mesh, p: Operator):
    e, i = wp.tid()
    if not p.active[e] or i >= m.info[e].vertices:
        return
    if m.fixed[e, i]:
        p.rhs[e, i] = V()
        return
    force = p.base[e, i]
    for j in range(m.begin[e, i], m.begin[e, i+1]):
        tag = m.adjacent[e, j]
        force += F((tag%2)*2-1)*p.direction[e, tag//2]
    p.rhs[e, i] = force


@wp.func_native(r"""
#if defined(__CUDA_ARCH__)
    for (int j=16;j;j>>=1)
        for (int k=0;k<3;++k)
            v[k]+=__shfl_down_sync(0xffffffff,v[k],j);
#endif
    return v;
""")
def _warp_sum(v: V) -> V:
    ...


@wp.kernel(enable_backward=False)
def _solve(m: Mesh, p: Operator):
    e, i, lane = wp.tid()
    if not p.active[e] or i >= m.info[e].vertices or m.fixed[e, i]:
        return
    u = V()
    for j in range(lane, m.info[e].vertices, 32):
        u += p.compliance[e, i, j]*p.rhs[e, j]
    answer = _warp_sum(u)
    if lane == 0:
        m.x[e, i] = p.origin[e, m.label[e, i]]+answer


@wp.kernel(enable_backward=False)
def _normals(m: Mesh, p: Operator):
    e, i = wp.tid()
    if not p.active[e] or i >= m.info[e].vertices:
        return
    normal = V()
    for j in range(m.row[e, i], m.row[e, i+1]):
        f = m.faces[e, m.incident[e, j]//3]
        a, b, c = m.x[e, f[0]], m.x[e, f[1]], m.x[e, f[2]]
        normal += wp.cross(b-a, c-a)
    p.normal[e, i] = normal/wp.max(wp.length(normal), F(1.e-30))


@wp.kernel(enable_backward=False)
def _retry(m: Mesh, p: Operator):
    e, i = wp.tid()
    if i < m.info[e].edges and p.resolved[e, i] and p.retries[e] < 12:
        f = m.edges[e, i]
        strain = wp.abs(wp.length(m.x[e, f[0]]-m.x[e, f[1]])/p.length[e, i]-F(1.))
        if strain > F(.015) and m.info[e].invalid == 0 and not p.failed[e]:
            wp.atomic_max(p.active, e, 1)
            wp.atomic_max(p.again, 0, 1)


@wp.kernel(enable_backward=False)
def _chips(m: Mesh, p: Operator):
    # The mass-weighted closest proper rotation of planar reference points
    # is the rectangular polar factor. Compute the inverse square root of
    # its 2x2 Gram matrix analytically, including very small fragments.
    e, c = wp.tid()
    if c >= m.info[e].components or m.info[e].invalid or m.anchored[e, c]:
        return
    total = m.total[e, c]
    if total >= m.density*m.thickness*m.thickness*m.thickness:
        return
    center, ref = V(), wp.vec2d()
    for i in range(m.info[e].vertices):
        if m.label[e, i] == c:
            w = m.mass[e, i]/total
            center += w*m.x[e, i]
            ref += w*m.uv[e, i]
    u, v = V(), V()
    for i in range(m.info[e].vertices):
        if m.label[e, i] == c:
            uv = m.uv[e, i]-ref
            y = (m.mass[e, i]/total)*(m.x[e, i]-center)
            u += uv[0]*y
            v += uv[1]*y
    a, b, d = wp.dot(u, u), wp.dot(u, v), wp.dot(v, v)
    s = wp.length(wp.cross(u, v))
    if s <= F(0.):
        p.failed[e] = 11
        return
    denom = s*wp.sqrt(a+d+F(2.)*s)
    x = ((d+s)*u-b*v)/denom
    y = ((a+s)*v-b*u)/denom
    for i in range(m.info[e].vertices):
        if m.label[e, i] == c:
            uv = m.uv[e, i]-ref
            m.x[e, i] = center + uv[0]*x + uv[1]*y


@wp.kernel(enable_backward=False)
def _finish(m: Mesh, p: Operator):
    e, i = wp.tid()
    if i >= m.info[e].vertices or m.info[e].invalid:
        return
    v = (m.x[e, i]-p.before[e, i])/p.h
    if not wp.isfinite(m.x[e, i]) or not wp.isfinite(v):
        p.failed[e] = 12
    m.v[e, i] = wp.where(m.fixed[e, i] != 0, V(), v)


@wp.kernel(enable_backward=False)
def _strain(m: Mesh, p: Operator):
    e, i = wp.tid()
    if i < m.info[e].edges and p.resolved[e, i] and not m.info[e].invalid:
        f = m.edges[e, i]
        strain = wp.abs(wp.length(m.x[e, f[0]]-m.x[e, f[1]])/p.length[e, i]-F(1.))
        wp.atomic_max(p.peak_strain, e, strain)


@wp.kernel(enable_backward=False)
def _count(p: Operator):
    e = wp.tid()
    p.retries[e] += p.active[e]


@wp.kernel(enable_backward=False)
def _reset_metrics(p: Operator, mask: wp.array(dtype=bool)):
    e = wp.tid()
    if mask[e]:
        p.failed[e] = 0
        p.peak_strain[e] = F(0.)


class SheetBatch:
    """The initial mesh is immutable. Every mutable field has a world index."""

    def __init__(self, sheet, n, capacity, offsets, *, clamp_y, detached_fraction):
        if not len(sheet.uv) <= capacity <= 2048:
            raise ValueError("vertex_capacity must fit the initial sheet and be <= 2048")
        device = wp.get_device(sheet.device)
        if not device.is_cuda or n < 1:
            raise ValueError("the sheet batch requires CUDA and a positive world count")
        minimum = n*capacity**2*8
        if minimum > device.free_memory:
            raise MemoryError(f"{n} independent sheet responses require {minimum} bytes, "
                              f"only {device.free_memory} available before contact and robot storage")
        self.n, self.capacity = n, capacity
        self.shape = n, capacity
        self.all = wp.ones(n, dtype=bool)
        self.faces = wp.array(sheet.faces, dtype=wp.vec3i)
        self.start_x = wp.array(sheet.x, dtype=V)
        self.start_uv = wp.array(sheet.uv, dtype=wp.vec2d)
        self.mesh = topology.allocate(sheet, n, capacity, clamp_y, detached_fraction)
        self.op = p = Operator()
        cfg = sheet.cfg
        self.iterations = int(cfg.get("elastic_iterations", 5))
        p.offsets = wp.array(np.ascontiguousarray(offsets), dtype=V)
        p.center = V(*sheet.center)
        p.rotation = wp.mat33d(*sheet.rotation.ravel())
        p.h = sheet.h
        p.decay = math.exp(-sheet.h*cfg.get("velocity_damping_s", .5))
        p.young = cfg["young_modulus_Pa"]
        p.bend = cfg["young_modulus_Pa"]*cfg["thickness_m"]**3/(12*(1-cfg["poisson_ratio"]**2))
        p.compliance = wp.empty((n, capacity, capacity), dtype=F)
        for name in ("rest", "origin", "base", "rhs", "before", "normal"):
            setattr(p, name, wp.empty(self.shape, dtype=V))
        p.boundary = wp.empty(self.shape, dtype=wp.vec4d)
        self.edge_shape = n, 3*capacity
        p.spring = wp.empty(self.edge_shape, dtype=F)
        p.length = wp.empty(self.edge_shape, dtype=F)
        p.resolved = wp.empty(self.edge_shape, dtype=int)
        p.direction = wp.empty(self.edge_shape, dtype=V)
        p.active = wp.empty(n, dtype=int)
        p.retries = wp.empty(n, dtype=int)
        p.again = wp.empty(1, dtype=int)
        p.peak_strain = wp.zeros(n, dtype=F)
        p.failed = wp.zeros(n, dtype=int)

    def reset(self, time, mask=None):
        if mask is None:
            mask = self.all
        wp.launch(_reset_metrics, self.n, inputs=[self.op, mask])
        wp.launch(topology.restore, (self.n, max(len(self.start_x), len(self.faces))),
                  inputs=[self.mesh, self.start_uv, self.start_x, self.faces, self.op.offsets, mask])
        self.rebuild(time)

    def rebuild(self, time):
        m, p = self.mesh, self.op
        wp.launch(topology.rebuild, self.n, inputs=[m, time])
        wp.launch(_clear, (*self.shape, 32), inputs=[m, p])
        wp.launch(_assemble, self.n, inputs=[m, p])
        wp.launch(_scale, self.shape, inputs=[m, p])
        wp.launch(_factor, (self.n, BLOCK), block_dim=BLOCK, inputs=[m, p])
        wp.launch(_unscale, (*self.shape, 32), inputs=[m, p])

    def _iteration(self):
        args = [self.mesh, self.op]
        wp.launch(_project, self.edge_shape, inputs=args)
        wp.launch(_rhs, self.shape, inputs=args)
        wp.launch(_solve, (*self.shape, 32), inputs=args)

    def _contact(self, contact):
        p = self.op
        wp.launch(_normals, self.shape, inputs=[self.mesh, p])
        contact(self.mesh, p)
        p.active.zero_()
        p.again.zero_()
        wp.launch(_retry, self.edge_shape, inputs=[self.mesh, p])

    def _relax(self, contact):
        wp.launch(_count, self.n, inputs=[self.op])
        self._iteration()
        self._contact(contact)

    def step(self, contact=None):
        args = [self.mesh, self.op]
        wp.launch(_start, self.shape, inputs=args)
        wp.launch(_prepare, self.shape, inputs=args)
        for _ in range(self.iterations):
            self._iteration()
        if contact is not None:
            self._contact(contact)
            wp.capture_while(self.op.again, self._relax, contact=contact)
        wp.launch(_chips, self.shape, inputs=args)
        wp.launch(_finish, self.shape, inputs=args)

    def score(self):
        wp.launch(_strain, self.edge_shape, inputs=[self.mesh, self.op])


@wp.struct
class Summary:
    area_error: F
    drop: F
    mass: F
    unresolved: F


@wp.kernel(enable_backward=False)
def _summarize(m: Mesh, p: Operator, out: wp.array(dtype=Summary)):
    e = wp.tid()
    s = m.info[e]
    result = Summary()
    if not s.invalid:
        area = F(0.)
        for i in range(s.faces):
            area += m.area[e, i]
        result.area_error = wp.abs(area+s.removed-m.initial_area)
        weighted = F(0.)
        for i in range(s.vertices):
            result.mass += m.mass[e, i]
            if not m.anchored[e, m.label[e, i]]:
                weighted += m.mass[e, i]*(p.rest[e, i][2]-m.x[e, i][2])
        if s.detached > F(0.):
            result.drop = weighted/s.detached
        for i in range(s.components):
            if m.total[e, i] < m.density*m.thickness*m.thickness*m.thickness:
                result.unresolved += m.total[e, i]
    out[e] = result


def summary(batch):
    """Read aggregate measurements only at a requested verification boundary."""
    out = wp.empty(batch.n, dtype=Summary, device=batch.mesh.x.device)
    wp.launch(_summarize, batch.n, inputs=[batch.mesh, batch.op, out], device=out.device)
    return out.numpy()
