"""CUDA mesh surgery for the finite-kerf sheet.

Only worlds with paid cutting work enter this graph branch. Index changes
within one mesh are ordered, each mesh owns its entire vertex and face arena.
No edge or fragment is marked for separation at setup.
"""
import warp as wp

from .swept_area import F, Hulls, _fraction, _hulls, _support


@wp.struct
class Counts:
    vertices: int
    faces: int
    edges: int
    components: int
    changes: int
    invalid: int
    removed: F
    cleanup: F
    detached: F
    severed: F


@wp.struct
class Mesh:
    uv: wp.array2d(dtype=wp.vec2d)
    x: wp.array2d(dtype=wp.vec3d)
    v: wp.array2d(dtype=wp.vec3d)
    faces: wp.array2d(dtype=wp.vec3i)
    scratch: wp.array2d(dtype=wp.vec3i)
    provenance: wp.array2d(dtype=wp.vec2i)
    info: wp.array(dtype=Counts)
    changed: wp.array(dtype=int)
    area: wp.array2d(dtype=F)
    mass: wp.array2d(dtype=F)
    label: wp.array2d(dtype=int)
    total: wp.array2d(dtype=F)
    fixed: wp.array2d(dtype=int)
    anchored: wp.array2d(dtype=int)
    edges: wp.array2d(dtype=wp.vec4i)
    # CSR incidence of triangles and edges. The low bits encode the local corner.
    row: wp.array2d(dtype=int)
    incident: wp.array2d(dtype=int)
    begin: wp.array2d(dtype=int)
    adjacent: wp.array2d(dtype=int)
    clamp_y: F
    thickness: F
    density: F
    min_edge: F
    initial_area: F
    threshold: F


@wp.kernel(enable_backward=False)
def _measure(m: Mesh, p: Hulls):
    i, j = wp.tid()
    e = i // p.pieces
    if p.sizes[i] == 0 or j >= m.info[e].faces:
        return
    f = m.faces[e, j]
    a, b, c = m.x[e, f[0]], m.x[e, f[1]], m.x[e, f[2]]
    lo = wp.min(a, wp.min(b, c))
    hi = wp.max(a, wp.max(b, c))
    for k in range(3):
        if lo[k] > p.hi[i][k] or hi[k] < p.lo[i][k]:
            return
    amount = _fraction(p, i, a, b-a, c-a)
    if amount > F(0.):
        wp.atomic_add(p.area, i, amount*m.area[e, j])


def measure(sweep, mesh):
    p, device = sweep.hulls, sweep.device
    wp.launch(_support, p.candidates.shape, inputs=[p, sweep.active], device=device)
    wp.launch(_hulls, len(p.area), inputs=[p, sweep.active], device=device)
    wp.launch(_measure, (len(p.area), mesh.faces.shape[1]), inputs=[mesh, p], device=device)
    return p.area


# Native fixed-size local arrays for clipping and triangulation. The inner
# convex polygon Q and the parent have the same winding. Pair each directed
# parent side with its closest support vertex of Q, then fan between successive
# support vertices from the shared parent corner. This partitions the annulus
# even for a hole wholly inside the triangle. Zero-area triangles on coincident
# sides vanish. No split from the extension of a supporting plane is needed.
@wp.func_native(r"""
#if defined(__CUDA_ARCH__)
    using V = wp::vec3d;
    using U = wp::vec2d;
    using Face = wp::vec3i;
    auto& info = m.info.data[e];
    int cap = m.x.shape[1], maxf = m.faces.shape[1];
    U* uv = m.uv.data + e*cap;
    V* x = m.x.data + e*cap;
    V* v = m.v.data + e*cap;
    auto* source = m.provenance.data + e*cap;
    Face* faces = m.faces.data + e*maxf;
    Face* tmp = m.scratch.data + e*maxf;
    auto area = [&](int a, int b, int c) {
        U u = wp::sub(uv[b],uv[a]), w = wp::sub(uv[c],uv[a]);
        return 0.5*(u[0]*w[1]-u[1]*w[0]);
    };
    constexpr double eps = 1.e-9;
    double repaired=0.;
    for (int piece=0; piece<sections; ++piece) {
        int h = e*p.pieces + piece;
        if (p.area.data[h]<1.e-15) continue;
        int nv=info.vertices, nf=0;
        double expected=0., actual=0.;
        for (int j=0; j<info.faces; ++j) {
            Face f = faces[j];
            if (nf>=maxf) return 2;
            bool miss = false;
            for (int k=0;k<3;++k) {
                double a=x[f[0]][k], b=x[f[1]][k], c=x[f[2]][k];
                if (fmin(a,fmin(b,c))>p.hi.data[h][k] || fmax(a,fmax(b,c))<p.lo.data[h][k])
                    miss=true;
            }
            if (miss) { tmp[nf++]=f; continue; }
            V poly[32], work[32];
            poly[0]=V(1.,0.,0.); poly[1]=V(0.,1.,0.); poly[2]=V(0.,0.,1.);
            int size=3;
            for (int t=0;t<p.sizes.data[h] && size>=3;++t) {
                auto plane = p.planes.data[h*p.planes.shape[1]+t];
                V n(plane[0],plane[1],plane[2]), dist;
                for (int k=0;k<3;++k) dist[k]=wp::dot(n,x[f[k]])-plane[3];
                int count=0;
                V last=poly[size-1];
                double d=wp::dot(last,dist);
                for (int k=0;k<size;++k) {
                    V q=poly[k];
                    double r=wp::dot(q,dist);
                    if ((d<0 && r>0) || (d>0 && r<0)) {
                        if (count>=32) return 3;
                        work[count++]=wp::add(last,wp::sub(q,last)*(d/(d-r)));
                    }
                    if (r<=0) {
                        if (count>=32) return 3;
                        work[count++]=q;
                    }
                    last=q; d=r;
                }
                size=count;
                for (int k=0;k<size;++k) poly[k]=work[k];
            }
            double fraction=0.;
            for (int k=1;k+1<size;++k) {
                V a=wp::sub(poly[k],poly[0]), b=wp::sub(poly[k+1],poly[0]);
                fraction+=a[1]*b[2]-a[2]*b[1];
            }
            double old=area(f[0],f[1],f[2]);
            if (fraction*old<=1.e-18) { tmp[nf++]=f; continue; }
            expected+=fraction*old;
            actual+=old;
            int ids[32], support[3]={0,0,0};
            for (int k=0;k<size;++k) {
                V w=poly[k];
                U q=wp::add(wp::add(uv[f[0]]*w[0],uv[f[1]]*w[1]),uv[f[2]]*w[2]);
                int id=-1, z=0;
                for (int r=0;r<3;++r) {
                    if (w[r]<w[z]) z=r;
                    if (wp::length(wp::sub(q,uv[f[r]]))<eps) id=f[r];
                    if (w[r]<poly[support[r]][r]) support[r]=k;
                }
                // Provenance is the old topological edge or this parent face.
                // Two crack banks with identical UV coordinates remain distinct.
                int a=-1,b=j;
                if (id<0 && w[z]<1.e-9) {
                    int l=(z+1)%3, r=(z+2)%3;
                    if (f[l]>f[r]) {int t=r; r=l; l=t;}
                    a=f[l]; b=f[r];
                    w[z]=0.; w[r]=w[r]/(w[l]+w[r]); w[l]=1.-w[r];
                    q=wp::add(uv[a]*w[l],uv[b]*w[r]);
                }
                for (int i=info.vertices;i<nv && id<0;++i)
                    if (source[i][0]==a && source[i][1]==b && wp::length(wp::sub(uv[i],q))<eps) id=i;
                if (id<0) {
                    if (nv>=cap) return 1;
                    id=nv++;
                    source[id]=wp::vec2i(a,b);
                    uv[id]=q;
                    x[id]=wp::add(wp::add(x[f[0]]*w[0],x[f[1]]*w[1]),x[f[2]]*w[2]);
                    v[id]=wp::add(wp::add(v[f[0]]*w[0],v[f[1]]*w[1]),v[f[2]]*w[2]);
                }
                ids[k]=id;
            }
            int walked=0;
            for (int r=0;r<3;++r) {
                int a=f[(r+1)%3], b=f[(r+2)%3], k=support[r];
                double ar=area(a,b,ids[k]);
                if (ar>1.e-16) {
                    if (nf>=maxf) return 2;
                    tmp[nf++]=Face(a,b,ids[k]); actual-=ar;
                }
                while (k!=support[(r+1)%3]) {
                    int next=(k+1)%size;
                    ar=area(b,ids[next],ids[k]);
                    if (ar>1.e-16) {
                        if (nf>=maxf) return 2;
                        tmp[nf++]=Face(b,ids[next],ids[k]); actual-=ar;
                    }
                    k=next; ++walked;
                }
            }
            if (walked!=size) return 4;
        }
        if (actual<=0.) {
            if (fabs(actual-expected)>1.e-10) return 4;
            continue;
        }
        // Reuse the old incidence scratch only after a real change. The
        // following rebuild recreates all three arrays. Every retained
        // triangle is CCW in UV. Equal directed edges therefore indicate
        // neighbours on the same side, including near-coincident slivers
        // at a cut join. As in the reference, keep the larger on each side.
        int* head=m.row.data+e*(cap+1);
        int* link=m.incident.data+e*(3*maxf);
        int* drop=m.adjacent.data+e*(3*maxf);
        for (int i=0;i<nv;++i) head[i]=-1;
        for (int i=0;i<nf;++i) {
            drop[i]=0;
            Face u=tmp[i];
            for (int k=0;k<3;++k) {
                int a=u[k], b=u[(k+1)%3];
                for (int t=head[a];t!=-1;t=link[t]) {
                    int j=t/3;
                    Face w=tmp[j];
                    if (w[(t+1)%3]!=b) continue;
                    double ai=area(u[0],u[1],u[2]), aj=area(w[0],w[1],w[2]);
                    drop[ai<=aj ? i : j]=1;
                }
                link[3*i+k]=head[a];
                head[a]=3*i+k;
            }
        }
        int kept=0;
        for (int i=0;i<nf;++i) {
            Face u=tmp[i];
            if (drop[i]) {
                double sliver=area(u[0],u[1],u[2]);
                repaired+=sliver;
                if (repaired>1.e-10) return 7;
                actual+=sliver;
            } else tmp[kept++]=u;
        }
        nf=kept;
        if (fabs(actual-expected)>1.e-10) return 4;
        if (!nf) return 5;
        info.faces=nf;
        info.vertices=nv;
        info.removed+=actual;
        info.cleanup+=actual-expected;
        ++info.changes;
        for (int j=0;j<nf;++j) faces[j]=tmp[j];
    }
#endif
    return 0;
""")
def _subtract(m: Mesh, p: Hulls, e: int, sections: int) -> int:
    ...


@wp.kernel(enable_backward=False)
def subtract(m: Mesh, p: Hulls, pending: wp.array(dtype=int), sections: int,
             debit: wp.array(dtype=F)):
    e = wp.tid()
    m.changed[e] = 0
    debit[e] = F(0.)
    if pending[e] == 0 or m.info[e].invalid != 0:
        return
    old = m.info[e].removed
    status = _subtract(m, p, e, sections)
    if status:
        m.info[e].invalid = status
        return
    debit[e] = m.info[e].removed-old
    m.changed[e] = int(debit[e] > F(0.))


# Local numbering, incidence and component labels are rebuilt only on changes.
# Scratch space is reused first for the collapse map, then for union-find.
@wp.func_native(r"""
#if defined(__CUDA_ARCH__)
    int cap=m.x.shape[1], maxf=m.faces.shape[1];
    auto& s=m.info.data[e];
    auto* uv=m.uv.data+e*cap;
    auto* x=m.x.data+e*cap;
    auto* v=m.v.data+e*cap;
    auto* face=m.faces.data+e*maxf;
    auto* edge=m.edges.data+e*3*cap;
    auto* label=m.label.data+e*cap;
    auto* fixed=m.fixed.data+e*cap;
    auto* border=m.anchored.data+e*cap;
    auto* row=m.row.data+e*(cap+1);
    auto* inc=m.incident.data+e*3*maxf;
    auto* begin=m.begin.data+e*(cap+1);
    auto* adj=m.adjacent.data+e*6*cap;
    auto* mass=m.mass.data+e*cap;
    auto* total=m.total.data+e*cap;
    auto* area=m.area.data+e*maxf;
    auto twice=[&](int a, int b, int c) {
        auto u=wp::sub(uv[b],uv[a]), w=wp::sub(uv[c],uv[a]);
        return u[0]*w[1]-u[1]*w[0];
    };
    for (int pass=0;pass<=8;++pass) {
        for (int i=0;i<s.vertices;++i) label[i]=-1;
        for (int j=0;j<s.faces;++j) for (int k=0;k<3;++k) label[face[j][k]]=0;
        int n=0;
        for (int i=0;i<s.vertices;++i) {
            if (label[i]<0) continue;
            label[i]=n;
            x[n]=x[i]; v[n]=v[i]; uv[n]=uv[i];
            row[n]=begin[n]=border[n]=0;
            ++n;
        }
        s.vertices=n;
        for (int j=0;j<s.faces;++j) for (int k=0;k<3;++k) {
            int a=label[face[j][k]];
            face[j][k]=a; ++row[a];
        }
        row[n]=3*s.faces;
        for (int i=1;i<n;++i) row[i]+=row[i-1];
        for (int j=0;j<s.faces;++j) for (int k=0;k<3;++k)
            inc[--row[face[j][k]]]=j*3+k;
        int ne=0;
        for (int a=0;a<n;++a) {
            int first=ne;
            for (int j=row[a];j<row[a+1];++j) {
                auto f=face[inc[j]/3];
                int k=inc[j]%3;
                for (int t=1;t<3;++t) {
                    int b=f[(k+t)%3], c=f[(k+3-t)%3];
                    if (a>=b) continue;
                    int id=first;
                    while (id<ne && edge[id][1]!=b) ++id;
                    if (id==ne) {
                        if (ne>=3*cap) return 6;
                        ++begin[a]; ++begin[b];
                        edge[ne++]=wp::vec4i(a,b,c,-1);
                    } else {
                        if (edge[id][3]!=-1 || twice(a,b,c)*twice(a,b,edge[id][2])>=0.) return 7;
                        edge[id][3]=c;
                    }
                }
            }
        }
        s.edges=ne;
        begin[n]=2*ne;
        for (int i=1;i<n;++i) begin[i]+=begin[i-1];
        for (int i=0;i<ne;++i) {
            int a=edge[i][0], b=edge[i][1];
            adj[--begin[a]]=2*i; adj[--begin[b]]=2*i+1;
            if (edge[i][3]<0) border[a]=border[b]=1;
        }
        if (pass==8) break;
        for (int i=0;i<n;++i) { label[i]=i; fixed[i]=0; }
        bool changed=false;
        auto neighbor=[&](int j) {return edge[adj[j]/2][1-adj[j]%2];};
        for (int i=0;i<ne;++i) {
            int a=edge[i][0], b=edge[i][1];
            if (fixed[a] || fixed[b] || (border[a] && border[b]) ||
                    wp::length(wp::sub(uv[a],uv[b]))>=m.min_edge) continue;
            int shared=0;
            for (int j=begin[a];j<begin[a+1];++j)
                for (int k=begin[b];k<begin[b+1];++k)
                    shared+=neighbor(j)==neighbor(k);
            if (shared!=2) continue;
            int keep=border[b]?b:a, drop=border[b]?a:b;
            bool valid=true;
            for (int j=row[drop];j<row[drop+1];++j) {
                auto f=face[inc[j]/3];
                int k=inc[j]%3, r=f[(k+1)%3], t=f[(k+2)%3];
                if (r!=keep && t!=keep && twice(keep,r,t)<1.e-20) valid=false;
            }
            if (!valid) continue;
            label[drop]=keep; changed=true;
            for (int j=begin[a];j<begin[a+1];++j) fixed[neighbor(j)]=1;
            for (int j=begin[b];j<begin[b+1];++j) fixed[neighbor(j)]=1;
        }
        if (!changed) break;
        int nf=0;
        for (int j=0;j<s.faces;++j) {
            auto f=face[j];
            int a=label[f[0]], b=label[f[1]], c=label[f[2]];
            if (a!=b && b!=c && a!=c) face[nf++]=wp::vec3i(a,b,c);
        }
        s.faces=nf;
    }
    int n=s.vertices;
    for (int i=0;i<n;++i) {
        mass[i]=total[i]=0.; label[i]=i;
        fixed[i]=(uv[i][1]>=m.clamp_y); border[i]=0;
    }
    double remaining=0.;
    for (int j=0;j<s.faces;++j) {
        auto f=face[j];
        double a=0.5*twice(f[0],f[1],f[2]);
        if (!(a>0.)) return 8;
        area[j]=a; remaining+=a;
        for (int k=0;k<3;++k) mass[f[k]]+=a*m.density*m.thickness/3.;
    }
    if (fabs(remaining+s.removed-m.initial_area)>1.e-10) return 9;
    for (int i=0;i<s.edges;++i) {
        int a=edge[i][0], b=edge[i][1];
        while (label[a]!=a) a=label[a];
        while (label[b]!=b) b=label[b];
        if (a!=b) label[a>b?a:b]=a<b?a:b;
    }
    s.components=0;
    for (int i=0;i<n;++i) {
        int c=label[i]==i?s.components++:label[label[i]];
        label[i]=c; total[c]+=mass[i]; border[c]|=fixed[i];
    }
    s.detached=0.;
    for (int i=0;i<s.components;++i) if (!border[i]) s.detached+=total[i];
    if (s.detached>=m.threshold && s.severed<0.) s.severed=time;
#endif
    return 0;
""")
def _index(m: Mesh, e: int, time: F) -> int:
    ...


@wp.kernel(enable_backward=False)
def rebuild(m: Mesh, time: wp.array(dtype=float)):
    e = wp.tid()
    if m.changed[e]:
        status = _index(m, e, F(time[e]))
        if status:
            m.info[e].invalid = status
            m.changed[e] = 0


@wp.kernel(enable_backward=False)
def restore(m: Mesh, uv: wp.array(dtype=wp.vec2d), x: wp.array(dtype=wp.vec3d),
            faces: wp.array(dtype=wp.vec3i), offsets: wp.array(dtype=wp.vec3d),
            mask: wp.array(dtype=bool)):
    e, i = wp.tid()
    if not mask[e]:
        if i == 0:
            m.changed[e] = 0
        return
    if i == 0:
        s = Counts()
        s.vertices = uv.shape[0]
        s.faces = faces.shape[0]
        s.severed = F(-1.)
        m.info[e] = s
        m.changed[e] = 1
    if i < uv.shape[0]:
        m.uv[e, i] = uv[i]
        m.x[e, i] = x[i]+offsets[e]
        m.v[e, i] = wp.vec3d()
    if i < faces.shape[0]:
        m.faces[e, i] = faces[i]


def allocate(sheet, n, capacity, clamp_y, detached_fraction):
    m = Mesh()
    m.clamp_y = clamp_y
    m.initial_area = sheet.initial_area
    m.density = sheet.cfg["density_kg_m3"]
    m.thickness = sheet.cfg["thickness_m"]
    m.min_edge = sheet.cfg.get("minimum_interior_edge_m", sheet.cfg["mesh_pitch_m"]*.08)
    m.threshold = detached_fraction * sheet.initial_mass
    m.info = wp.empty(n, dtype=Counts)
    m.changed = wp.empty(n, dtype=int)
    for name, kind, size in (
        ("uv", wp.vec2d, capacity), ("x", wp.vec3d, capacity), ("v", wp.vec3d, capacity),
        ("provenance", wp.vec2i, capacity), ("mass", F, capacity), ("fixed", int, capacity),
        ("label", int, capacity), ("total", F, capacity), ("anchored", int, capacity),
        ("row", int, capacity+1), ("begin", int, capacity+1), ("faces", wp.vec3i, 2*capacity),
        ("scratch", wp.vec3i, 2*capacity), ("area", F, 2*capacity), ("edges", wp.vec4i, 3*capacity),
        ("adjacent", int, 6*capacity), ("incident", int, 6*capacity),
    ):
        setattr(m, name, wp.empty((n, size), dtype=kind))
    return m
