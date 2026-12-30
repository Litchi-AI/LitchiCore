"""Two-way contact between the evolving card and measured convex tool parts."""
import numpy as np
from scipy.spatial.transform import Rotation
import torch
import warp as wp

from litchisim.engine.backend.custom.sheet_batch import F, Mesh, Operator, V


@wp.kernel(enable_backward=False)
def _support_levels(x: wp.array(dtype=wp.vec3d), normals: wp.array(dtype=wp.vec3d),
                    free: wp.array(dtype=wp.int64), radius: wp.float64, skin: wp.float64,
                    levels: wp.array(dtype=wp.float64), hit: wp.array(dtype=wp.bool)):
    j = wp.tid()
    i = int(free[j])
    point = x[i]
    surface = wp.float64(-.01)
    if point[0] >= wp.float64(.11) and point[0] <= wp.float64(.61) and wp.abs(point[1]) <= wp.float64(.35):
        surface = wp.float64(.325)
    height = surface + radius * wp.abs(normals[i][2]) + skin
    levels[j] = height
    hit[j] = point[2] < height


def _floor_candidates(x, normals, free, radius, skin):
    """Evaluate free vertices after blade projection using the pre-contact normals."""
    levels = torch.empty(len(free), dtype=x.dtype, device=x.device)
    hit = torch.empty(len(free), dtype=torch.bool, device=x.device)
    points = wp.from_torch(x, dtype=wp.vec3d)
    wp.launch(_support_levels, len(free), device=points.device, inputs=[
        points, wp.from_torch(normals, dtype=wp.vec3d), wp.from_torch(free), radius, skin,
        wp.from_torch(levels), wp.from_torch(hit)])
    return levels, hit


@wp.struct
class Contacts:
    count: wp.array(dtype=int)
    size: wp.array(dtype=int)
    vertex: wp.array2d(dtype=int)
    body: wp.array2d(dtype=int)
    key: wp.array2d(dtype=int)
    normal: wp.array2d(dtype=V)
    depth: wp.array2d(dtype=F)
    force: wp.array2d(dtype=F)
    prior: wp.array2d(dtype=int)
    prior_size: wp.array(dtype=int)
    matrix: wp.array3d(dtype=F)
    peak: wp.array(dtype=F)
    stiffness: F
    skin: F
    radius: F


@wp.kernel(enable_backward=False)
def _contacts(m: Mesh, op: Operator, c: Contacts, ids: wp.array(dtype=int),
              lo: wp.array(dtype=V), hi: wp.array(dtype=V),
              starts: wp.array(dtype=int), planes: wp.array(dtype=wp.vec4d),
              centers: wp.array2d(dtype=wp.vec3), rotation: wp.array2d(dtype=wp.mat33),
              bodies: wp.array(dtype=int), intervals: wp.array(dtype=wp.vec2d),
              interior: wp.array(dtype=int), origin: wp.array2d(dtype=wp.vec3),
              basis: wp.array2d(dtype=wp.mat33)):
    e, k, i = wp.tid()
    if not op.active[e] or i >= m.info[e].vertices or m.fixed[e, i]:
        return
    radius, skin = c.radius, c.skin
    geom = ids[k]
    base = wp.vec3d(centers[e, geom])
    r = wp.mat33d(rotation[e, geom])
    local = wp.transpose(r) * (m.x[e, i]-base)
    for j in range(3):
        if local[j] < lo[k][j]-radius-skin or local[j] > hi[k][j]+radius+skin:
            return
    # Partition by material X in the common blade frame. Adjacent
    # wedges meet at the same cross section. The two artificial end
    # caps there must never produce equal and opposite contact loads.
    body = bodies[k]
    longitudinal = (wp.transpose(wp.mat33d(basis[e, body])) *
                    (m.x[e, i]-V(origin[e, body])))[0]
    if longitudinal < intervals[k][0] or longitudinal >= intervals[k][1]:
        return
    normal = wp.transpose(r) * op.normal[e, i]
    maximum = wp.float64(-1.e12)
    face = int(-1)
    offset = wp.float64(0.)
    for j in range(starts[k], starts[k+1]):
        if interior[j]:
            continue
        a = planes[j]
        side = wp.vec3d(a[0], a[1], a[2])
        margin = radius * wp.abs(wp.dot(normal, side)) + skin
        d = wp.dot(local, side) + a[3] - margin
        if d >= wp.float64(0.):
            return
        if d > maximum:
            maximum = d
            face = j
            offset = margin - a[3]
    if face >= 0:
        p = planes[face]
        n = r * wp.vec3d(p[0], p[1], p[2])
        slot = wp.atomic_add(c.count, e, 1)
        if slot >= c.vertex.shape[1]:
            op.failed[e] = 13
            return
        c.vertex[e, slot] = i
        c.normal[e, slot] = n
        c.body[e, slot] = bodies[k]
        c.depth[e, slot] = offset + wp.dot(base, n)-wp.dot(m.x[e, i], n)
        c.key[e, slot] = face*m.x.shape[1]+i


@wp.kernel(enable_backward=False)
def _floor(m: Mesh, op: Operator, c: Contacts):
    e, i = wp.tid()
    if not op.active[e] or i >= m.info[e].vertices or m.fixed[e, i]:
        return
    point = m.x[e, i]
    surface = F(-.01)
    if point[0] >= F(.11) and point[0] <= F(.61) and wp.abs(point[1]) <= F(.35):
        surface = F(.325)
    height = surface + c.radius*wp.abs(op.normal[e, i][2]) + c.skin
    if point[2] < height:
        slot = wp.atomic_add(c.count, e, 1)
        if slot >= c.vertex.shape[1]:
            op.failed[e] = 13
            return
        c.vertex[e, slot] = i
        c.depth[e, slot] = height-point[2]
        c.normal[e, slot] = V(F(0.), F(0.), F(1.))
        c.key[e, slot] = i


# SPD contact Schur system C_ij (n_i dot n_j) + delta_ij / stiffness.
# The block runs PCG on the active subset, then removes tensile reactions
# before admitting newly penetrated points. Support contacts must also
# be compressive, with no adhesion to the table. No variable-length
# array extraction, convergence poll or active-set decision on the host.
@wp.func_native(r"""
#if defined(__CUDA_ARCH__)
    constexpr int N=512;
    int i=threadIdx.x, n=c.count.data[e], stride=op.compliance.shape[1], start=e*N;
    if (!i && n>c.size.data[e]) c.size.data[e]=n;
    if (n==0 || n>N) return;
    auto* key=c.key.data+start;
    auto* vertex=c.vertex.data+start;
    auto* normal=c.normal.data+start;
    auto* depth=c.depth.data+start;
    auto* prior=c.prior.data+start;
    auto* a=c.matrix.data+(long long)(e%c.matrix.shape[0])*N*N;
    auto* response=op.compliance.data+(long long)e*stride*stride;
    __shared__ int order[N],active[N],match,remove,repeat;
    __shared__ double r[N],f[N],p[N],z[N],inv[N],partial[16],accum;
    // Reproducible reduction order and warm starts despite parallel compaction.
    order[i]=i;
    if (!i) match=0;
    __syncthreads();
    int length=1;
    while (length<n) length*=2;
    for (int span=2;span<=length;span*=2) {
        for (int delta=span/2;delta;delta/=2) {
            int j=i^delta;
            if (i<j && i<length) {
                int l=order[i],h=order[j];
                int kl=l<n?key[l]:0x7fffffff;
                int kh=h<n?key[h]:0x7fffffff;
                if ((kl>kh)!=bool(i&span)) {order[i]=h;order[j]=l;}
            }
            __syncthreads();
        }
    }
    int id=order[i];
    if (i<n) {
        int v=vertex[id];
        active[i]=0;
        if (!support) {
            for (int j=0;j<c.prior_size.data[e];++j) if (prior[j]==key[id]) {
                active[i]=1;
                atomicExch(&match,1);
                break;
            }
        }
        inv[i]=1./(response[v*stride+v]+1./c.stiffness);
    }
    for (int k=i;k<n*n;k+=N) {
        int l=k/n,h=k%n;
        int u=order[l],v=order[h];
        double val=response[vertex[u]*stride+vertex[v]];
        if (!support) val*=wp::dot(normal[u],normal[v]);
        a[k]=val+(l==h?1./c.stiffness:0.);
    }
    __syncthreads();
    if (i<n && !match) active[i]=depth[id]>0.;
    auto sum=[&](double x) {
        for (int j=16;j;j/=2) x+=__shfl_down_sync(0xffffffff,x,j);
        if ((i&31)==0) partial[i/32]=x;
        __syncthreads();
        if (!i) {
            double v=0.;
            for (int j=0;j<16;++j) v+=partial[j];
            accum=v;
        }
        __syncthreads();
        double total=accum;
        __syncthreads();
        return total;
    };
    auto apply=[&](double* vec) {
        double y=0.;
        for (int j=0;j<n;++j) y+=a[j*n+i]*vec[j];
        return y;
    };
    for (int it=0;it<20;++it) {
        bool live=i<n && active[i];
        f[i]=0.;
        r[i]=live?depth[id]:0.;
        p[i]=live?r[i]*inv[i]:0.;
        double rr=sum(r[i]*p[i]);
        double tol=fmax(1.e-32,rr*1.e-24);
        // Contacts on tiny cut fragments can differ in compliance by
        // ten orders of magnitude. On a stalled solve restart from
        // the measured residual. Keep the original convergence gate.
        for (int step=0;step<2048 && rr>tol;++step) {
            if (step && step%512==0) {
                r[i]=live?depth[id]-apply(f):0.;
                p[i]=live?r[i]*inv[i]:0.;
                rr=sum(r[i]*p[i]);
                if (!(rr>tol)) break;
            }
            z[i]=live?apply(p):0.;
            double curvature=sum(p[i]*z[i]);
            if (!(curvature>0.)) break;
            double alpha=rr/curvature;
            f[i]+=alpha*p[i];
            r[i]-=alpha*z[i];
            double y=live?r[i]*inv[i]:0.;
            double next=sum(r[i]*y);
            p[i]=y+(next/rr)*p[i];
            rr=next;
            __syncthreads();
        }
        if (!i) {
            remove=repeat=0;
            if (!isfinite(rr) || rr>tol*10000.) op.failed.data[e]=14;
        }
        __syncthreads();
        if (f[i]<-1.e-12) atomicExch(&remove,1);
        __syncthreads();
        if (i<n) {
            if (remove && f[i]<-1.e-12) {
                active[i]=0;
                atomicExch(&repeat,1);
            } else if (!remove && !active[i] && depth[id]-apply(f)>1.e-10) {
                active[i]=1;
                atomicExch(&repeat,1);
            }
        }
        __syncthreads();
        if (!repeat) break;
        if (!i && it==19) op.failed.data[e]=15;
    }
    if (i<n) {
        c.force.data[start+id]=fmax(0.,f[i]);
        if (!support) prior[i]=f[i]>1.e-12?key[id]:-1;
    }
    if (!i && !support) c.prior_size.data[e]=n;
#endif
""")
def _project(op: Operator, c: Contacts, e: int, support: int):
    ...


@wp.func_native("__syncthreads();")
def _barrier():
    ...


@wp.kernel(enable_backward=False)
def _solve(op: Operator, c: Contacts, support: int):
    # Temporary Schur matrices are private to resident blocks. Coefficients,
    # warm starts and the final forces always belong to individual worlds.
    block, lane = wp.tid()
    for e in range(block, c.count.shape[0], c.matrix.shape[0]):
        if op.active[e]:
            _project(op, c, e, support)
        _barrier()


@wp.kernel(enable_backward=False)
def _wrenches(m: Mesh, op: Operator, c: Contacts, bottom: int, top: int,
              centers: wp.array2d(dtype=wp.vec3), wrench: wp.array2d(dtype=wp.spatial_vector)):
    e, k = wp.tid()
    if not op.active[e]:
        return
    link = wp.where(k == 0, bottom, top)
    force, torque = V(), V()
    load = F(0.)
    count = wp.where(c.count[e] <= c.vertex.shape[1], c.count[e], 0)
    for i in range(count):
        f = c.normal[e, i]*c.force[e, i]
        load += wp.length(f)
        if c.body[e, i] == link:
            arm = m.x[e, c.vertex[e, i]]-V(centers[e, link])
            force -= f
            torque -= wp.cross(arm, f)
    wrench[e, link] = wp.spatial_vector(wp.vec3(force), wp.vec3(torque))
    if k == 0:
        c.peak[e] = wp.max(c.peak[e], load)


@wp.kernel(enable_backward=False)
def _apply(m: Mesh, op: Operator, c: Contacts):
    e, i = wp.tid()
    if not op.active[e] or i >= m.info[e].vertices or m.fixed[e, i] or c.count[e] == 0:
        return
    if c.count[e] > c.vertex.shape[1]:
        return
    # Symmetry permits contiguous reads across adjacent response rows.
    dx = V()
    for j in range(c.count[e]):
        dx += (op.compliance[e, c.vertex[e, j], i]*c.force[e, j])*c.normal[e, j]
    m.x[e, i] += dx


def contact_buffers(n):
    c = Contacts()
    c.count = wp.empty(n, dtype=int)
    c.size = wp.zeros(n, dtype=int)
    c.prior_size = wp.zeros(n, dtype=int)
    c.peak = wp.zeros(n, dtype=F)
    for name, dtype in (("vertex", int), ("body", int), ("normal", V), ("key", int),
                        ("depth", F), ("force", F), ("prior", int)):
        setattr(c, name, wp.empty((n, 512), dtype=dtype))
    c.matrix = wp.empty((min(n, 256), 512, 512), dtype=F)
    return c


def _blade_partition(card, geom, planes):
    """Keep exterior blade planes, using half-open slabs at shared sections."""
    bounds = np.tile([-np.inf, np.inf], (len(geom), 1))
    interior = []
    for k, (g, faces) in enumerate(zip(geom, planes, strict=True)):
        mask = np.zeros(len(faces), dtype=np.int32)
        name = card.model.geom(g).name
        if name.startswith("blade_collision_"):
            i = int(name.rsplit("_", 1)[1])
            q = card.model.geom_quat[g]
            axis = Rotation.from_quat(np.roll(q, -1)).as_matrix()[0]
            direction = faces[:, :3] @ axis
            if i > 0:
                bounds[k, 0] = card.edge_x[i]
                mask[direction < -0.999999] = 1
            if i+2 < len(card.edge_x):
                bounds[k, 1] = card.edge_x[i+1]
                mask[direction > 0.999999] = 1
        interior.append(mask)
    return bounds, np.concatenate(interior)


class BladeContact:
    def __init__(self, card, data):
        self.card = card
        self.data = data
        self.shape = card.batch.shape
        self.n = n = data.nworld
        self.params = c = contact_buffers(n)
        c.radius = card.cfg["thickness_m"]*.5
        c.skin = card.cfg.get("contact_margin_m", .000005)
        c.stiffness = card.cfg.get("contact_stiffness_N_m", 100.)
        geom, planes, lo, hi = zip(*card.parts, strict=True)
        bounds, interior = _blade_partition(card, geom, planes)
        self.geometry = [
            wp.array(geom, dtype=int),
            wp.array(np.stack(lo), dtype=V),
            wp.array(np.stack(hi), dtype=V),
            wp.array(np.cumsum([0, *map(len, planes)]), dtype=int),
            wp.array(np.concatenate(planes), dtype=wp.vec4d),
            data.geom_xpos, data.geom_xmat,
            wp.array(card.model.geom_bodyid[list(geom)], dtype=int),
            wp.array(bounds, dtype=wp.vec2d), wp.array(interior, dtype=int),
            data.xpos, data.xmat,
        ]

    def reset(self):
        c = self.params
        c.peak.zero_()
        c.size.zero_()
        c.prior_size.zero_()

    def __call__(self, mesh, op):
        c = self.params
        args = [mesh, op, c]
        c.count.zero_()
        wp.launch(_contacts, (self.n, len(self.geometry[0]), self.shape[1]), inputs=[*args, *self.geometry])
        wp.launch(_solve, (c.matrix.shape[0], 512), block_dim=512, inputs=[op, c, 0])
        wp.launch(_wrenches, (self.n, 2), inputs=[
            *args, self.card.bottom, self.card.top, self.data.xipos, self.data.xfrc_applied])
        wp.launch(_apply, self.shape, inputs=args)
        c.count.zero_()
        wp.launch(_floor, self.shape, inputs=args)
        wp.launch(_solve, (c.matrix.shape[0], 512), block_dim=512, inputs=[op, c, 1])
        wp.launch(_apply, self.shape, inputs=args)
