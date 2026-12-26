"""GPU closed-column vertex/surface penalty contact for layered fracture.

Broad phase refits a device BVH. Signed distance uses oriented closed column
boundaries, including newly exposed sides; no CPU fragment reconstruction.
Contacts add equal/opposite nodal forces and a PSD distance tangent to FEM.
This is sampled vertex/face contact, not exact edge/edge CCD. Conservative
Newton step sizes and a small time step are required for thin fragments.
"""
import math
import numpy as np
import warp as wp

D=wp.float64


@wp.func
def closest(a:wp.vec3d,b:wp.vec3d,c:wp.vec3d,p:wp.vec3d):
    ab=b-a;ac=c-a;ap=p-a;d1=wp.dot(ab,ap);d2=wp.dot(ac,ap)
    if d1<=D(0.) and d2<=D(0.):return wp.vec3d(D(1.),D(0.),D(0.))
    bp=p-b;d3=wp.dot(ab,bp);d4=wp.dot(ac,bp)
    if d3>=D(0.) and d4<=d3:return wp.vec3d(D(0.),D(1.),D(0.))
    vc=d1*d4-d3*d2
    if vc<=D(0.) and d1>=D(0.) and d3<=D(0.):
        v=d1/wp.max(d1-d3,D(1e-30));return wp.vec3d(D(1.)-v,v,D(0.))
    cp=p-c;d5=wp.dot(ab,cp);d6=wp.dot(ac,cp)
    if d6>=D(0.) and d5<=d6:return wp.vec3d(D(0.),D(0.),D(1.))
    vb=d5*d2-d1*d6
    if vb<=D(0.) and d2>=D(0.) and d6<=D(0.):
        w=d2/wp.max(d2-d6,D(1e-30));return wp.vec3d(D(1.)-w,D(0.),w)
    va=d3*d6-d5*d4
    if va<=D(0.) and d4-d3>=D(0.) and d5-d6>=D(0.):
        w=(d4-d3)/wp.max(d4-d3+d5-d6,D(1e-30));return wp.vec3d(D(0.),D(1.)-w,w)
    denominator=wp.max(va+vb+vc,D(1e-30));v=vb/denominator;w=vc/denominator
    return wp.vec3d(D(1.)-v-w,v,w)


@wp.func
def angle(a:wp.vec3d,b:wp.vec3d,c:wp.vec3d,p:wp.vec3d):
    x=a-p;y=b-p;z=c-p;nx=wp.length(x);ny=wp.length(y);nz=wp.length(z)
    denominator=nx*ny*nz+wp.dot(x,y)*nz+wp.dot(y,z)*nx+wp.dot(z,x)*ny
    return D(2.)*wp.atan2(wp.dot(x,wp.cross(y,z)),denominator)


@wp.func
def inside(q:wp.array[wp.vec3d],p:wp.vec3d,faces:wp.array[wp.vec3i],column:int,face_count:int):
    winding=D(0.)
    for k in range(face_count):
        ids=faces[column*face_count+k];winding=winding+angle(q[ids[0]],q[ids[1]],q[ids[2]],p)
    return wp.abs(winding)>D(6.283185307179586)


@wp.func
def geometry(q:wp.array[wp.vec3d],ids:wp.vec4i,site_ids:wp.array[wp.vec3i],site_N:wp.array[wp.vec3d],faces:wp.array[wp.vec3i],column:int,face_count:int):
    source=site_ids[ids[0]];S=site_N[ids[0]];p=S[0]*q[source[0]]+S[1]*q[source[1]]+S[2]*q[source[2]];a=q[ids[1]];b=q[ids[2]];c=q[ids[3]];N=closest(a,b,c,p)
    delta=p-N[0]*a-N[1]*b-N[2]*c;distance=wp.length(delta);normal=wp.vec3d(D(0.));sign=D(1.)
    if inside(q,p,faces,column,face_count):sign=D(-1.)
    if distance>D(1e-12):normal=sign*delta/distance
    else:
        normal=wp.cross(b-a,c-a);normal=normal/wp.max(wp.length(normal),D(1e-30))
    return sign*distance,normal,N


@wp.kernel
def _bounds(q:wp.array[wp.vec3d],nodes:int,lower:wp.array[wp.vec3],upper:wp.array[wp.vec3]):
    column=wp.tid();lo=wp.vec3d(D(1e20));hi=wp.vec3d(D(-1e20))
    for i in range(nodes):lo=wp.min(lo,q[column*nodes+i]);hi=wp.max(hi,q[column*nodes+i])
    lower[column]=wp.vec3(float(lo[0])-1e-6,float(lo[1])-1e-6,float(lo[2])-1e-6)
    upper[column]=wp.vec3(float(hi[0])+1e-6,float(hi[1])+1e-6,float(hi[2])+1e-6)


@wp.kernel
def _break_vertices(damage:wp.array[D],edge:wp.array[int],endpoints:wp.array[wp.vec2i],broken:wp.array[int]):
    i=wp.tid()
    if damage[i]>=D(.999999):
        ids=endpoints[edge[i]];wp.atomic_max(broken,ids[0],1);wp.atomic_max(broken,ids[1],1)


@wp.kernel
def _find(q:wp.array[wp.vec3d],site_ids:wp.array[wp.vec3i],site_N:wp.array[wp.vec3d],owners:wp.array[int],bvh:wp.uint64,faces:wp.array[wp.vec3i],face_count:int,nodes:int,columns:int,
          shared:wp.array[int],broken:wp.array[int],margin:D,band:D,slots:int,
          pair:wp.array[wp.vec4i],target:wp.array[int],clearance:wp.array[D],count:wp.array[int],errors:wp.array[int]):
    i=wp.tid();source=site_ids[i];S=site_N[i];p=S[0]*q[source[0]]+S[1]*q[source[1]]+S[2]*q[source[2]];query_point=wp.vec3(float(p[0]),float(p[1]),float(p[2]));r=float(band)
    query=wp.bvh_query_aabb(bvh,query_point-wp.vec3(r),query_point+wp.vec3(r));other=int(0);used=int(0);owner=owners[i]
    while wp.bvh_query_next(query,other):
        if other==owner:continue
        common=shared[owner*columns+other]
        if common>=0 and broken[common]==0:continue
        best=D(1e30);selected=int(-1)
        for k in range(face_count):
            ids=faces[other*face_count+k];a=q[ids[0]];b=q[ids[1]];c=q[ids[2]];N=closest(a,b,c,p)
            d=p-N[0]*a-N[1]*b-N[2]*c;distance=wp.dot(d,d)
            if distance<best:best=distance;selected=other*face_count+k
        if best<=band*band or inside(q,p,faces,other,face_count):
            if used<slots:
                ids=faces[selected];index=i*slots+used;pair[index]=wp.vec4i(i,ids[0],ids[1],ids[2]);target[index]=other
                value=margin
                if common>=0:value=D(0.)
                clearance[index]=value;used=used+1
            else:wp.atomic_max(errors,0,4)
    count[i]=used


@wp.kernel
def _terms(q:wp.array[wp.vec3d],site_ids:wp.array[wp.vec3i],site_N:wp.array[wp.vec3d],faces:wp.array[wp.vec3i],face_count:int,pairs:wp.array[wp.vec4i],target:wp.array[int],
           clearance:wp.array[D],count:wp.array[int],slots:int,area:wp.array[D],stiffness:D,
           normal:wp.array[wp.vec3d],bary:wp.array[wp.vec3d],coefficient:wp.array[D],gap:wp.array[D],
           gradient:wp.array[wp.vec3d],diagonal:wp.array[wp.mat33d],active:wp.array[int],active_count:wp.array[int],errors:wp.array[int]):
    k=wp.tid();coefficient[k]=D(0.);gap[k]=D(0.)
    if k%slots>=count[k//slots]:return
    ids=pairs[k];distance,n,N=geometry(q,ids,site_ids,site_N,faces,target[k],face_count);g=distance-clearance[k];gap[k]=wp.min(distance,D(0.))
    normal[k]=n;bary[k]=N
    if g<D(-1e-12):
        value=stiffness*area[ids[0]];coefficient[k]=value
        index=wp.atomic_add(active_count,0,1)
        if index<active.shape[0]:active[index]=k
        else:wp.atomic_max(errors,0,5)
        force=value*g*n;H=value*wp.outer(n,n)
        source=site_ids[ids[0]];S=site_N[ids[0]]
        for c in range(3):
            wp.atomic_add(gradient,source[c],S[c]*force);wp.atomic_add(diagonal,source[c],S[c]*S[c]*H)
        for c in range(3):
            wp.atomic_add(gradient,ids[c+1],-N[c]*force);wp.atomic_add(diagonal,ids[c+1],N[c]*N[c]*H)


@wp.func
def add_principal(ids:wp.vec3i,N:wp.vec3d,H:wp.mat33d,nodes:int,extra:wp.array[D]):
    size=3*nodes;column=ids[0]//nodes;offset=column*size*size
    for i in range(3):
        for j in range(3):
            if ids[i]!=ids[j]:
                row=3*(ids[i]%nodes);col=3*(ids[j]%nodes)
                for a in range(3):
                    for b in range(3):wp.atomic_add(extra,offset+(row+a)*size+col+b,N[i]*N[j]*H[a,b])

@wp.kernel
def _principal(pair:wp.array[wp.vec4i],samples:wp.array[wp.vec3i],weights:wp.array[wp.vec3d],normal:wp.array[wp.vec3d],
               bary:wp.array[wp.vec3d],coefficient:wp.array[D],active:wp.array[int],count:wp.array[int],nodes:int,extra:wp.array[D]):
    i=wp.tid()
    if i>=count[0]:return
    k=active[i];ids=pair[k];H=coefficient[k]*wp.outer(normal[k],normal[k])
    add_principal(samples[ids[0]],weights[ids[0]],H,nodes,extra)
    add_principal(wp.vec3i(ids[1],ids[2],ids[3]),bary[k],H,nodes,extra)

@wp.kernel
def _residual(g:wp.array[wp.vec3d],H:wp.array[wp.mat33d],fixed:wp.array[int],gradient:wp.array[wp.vec3d],rhs:wp.array[wp.vec3d],inverse:wp.array[wp.mat33d]):
    i=wp.tid();gradient[i]=gradient[i]+g[i]
    if fixed[i]==0:rhs[i]=-gradient[i];inverse[i]=wp.inverse(wp.inverse(inverse[i])+H[i])


@wp.kernel
def _action(u:wp.array[wp.vec3d],site_ids:wp.array[wp.vec3i],site_N:wp.array[wp.vec3d],pair:wp.array[wp.vec4i],normal:wp.array[wp.vec3d],bary:wp.array[wp.vec3d],coefficient:wp.array[D],
            fixed:wp.array[int],out:wp.array[wp.vec3d],state:wp.array[D],active:wp.array[int],active_count:wp.array[int]):
    if state[7]==D(0.):return
    index=wp.tid()
    if index>=active_count[0]:return
    k=active[index];K=coefficient[k]
    if K>D(0.):
        ids=pair[k];N=bary[k];n=normal[k];source=site_ids[ids[0]];S=site_N[ids[0]];d=S[0]*u[source[0]]+S[1]*u[source[1]]+S[2]*u[source[2]]-N[0]*u[ids[1]]-N[1]*u[ids[2]]-N[2]*u[ids[3]]
        force=K*wp.dot(n,d)*n
        for c in range(3):
            if fixed[source[c]]==0:wp.atomic_add(out,source[c],S[c]*force)
        for c in range(3):
            if fixed[ids[c+1]]==0:wp.atomic_add(out,ids[c+1],-N[c]*force)


@wp.kernel
def _energy(q:wp.array[wp.vec3d],site_ids:wp.array[wp.vec3i],site_N:wp.array[wp.vec3d],faces:wp.array[wp.vec3i],face_count:int,pair:wp.array[wp.vec4i],target:wp.array[int],
            clearance:wp.array[D],count:wp.array[int],slots:int,area:wp.array[D],stiffness:D,energy:wp.array[D],search:wp.array[D]):
    if search[2]!=D(0.):return
    k=wp.tid()
    if k%slots>=count[k//slots]:return
    ids=pair[k];distance,n,N=geometry(q,ids,site_ids,site_N,faces,target[k],face_count);g=wp.min(distance-clearance[k],D(0.))
    wp.atomic_add(energy,0,D(.5)*stiffness*area[ids[0]]*g*g)


class ColumnContact:
    """Closed per-column boundaries with GPU BVH and finite capacity checks."""
    def __init__(self,model,*,margin_m=5e-5,stiffness_pa_m=3e9,slots=32):
        if any(not math.isfinite(v) or v<0 for v in [margin_m,stiffness_pa_m]) or type(slots)!=int or slots<1:raise ValueError('valid nonnegative contact parameters and positive capacity required')
        self.model=model;self.margin=float(margin_m);self.stiffness=float(stiffness_pa_m);self.slots=slots
        t=model.topology;self.nodes=t['node_ids'].shape[1]*3;self.columns=len(t['node_ids']);boundaries=[]
        for col in range(self.columns):
            incidence={}
            for tet in t['tetra'][t['tet_cell']==col]:
                for f in ((1,2,3),(0,3,2),(0,1,3),(0,2,1)):
                    ids=tuple(int(tet[c]) for c in f);incidence.setdefault(tuple(sorted(ids)),[]).append(ids)
            boundaries.append([rows[0] for rows in incidence.values() if len(rows)==1])
        sizes={len(x) for x in boundaries}
        if len(sizes)!=1:raise ValueError('uniform column boundary topology required')
        self.face_count=sizes.pop();faces=np.array(boundaries,np.int32).reshape(-1,3)
        points=t['rest'][faces];areas=np.linalg.norm(np.cross(points[:,1]-points[:,0],points[:,2]-points[:,0]),axis=1)/2
        samples=[];sample_N=[];sample_area=[];owners=[]
        for col,rows in enumerate(boundaries):
            node_area={};edge_area={}
            for row,A in zip(rows,areas[col*self.face_count:(col+1)*self.face_count]):
                for v in row:node_area[v]=node_area.get(v,0.)+A/9
                for i,j in ((0,1),(1,2),(2,0)):
                    edge=tuple(sorted((row[i],row[j])));edge_area[edge]=edge_area.get(edge,0.)+A/9
                samples.append(row);sample_N.append([1/3]*3);sample_area.append(A/3);owners.append(col)
            for node,A in node_area.items():samples.append([node]*3);sample_N.append([1.,0.,0.]);sample_area.append(A);owners.append(col)
            for (a,b),A in edge_area.items():samples.append([a,b,b]);sample_N.append([.5,.5,0.]);sample_area.append(A);owners.append(col)
        # Canonical geometric identities include all duplicated column nodes.
        _,vertex=np.unique(t['rest'][t['outer_faces']].reshape(-1,3),axis=0,return_inverse=True);vertex=vertex.reshape(-1,3)
        shared=np.full((self.columns,self.columns),-1,np.int32);fans={}
        for col,ids in enumerate(vertex):
            for v in ids:fans.setdefault(int(v),[]).append(col)
        for v,cols in fans.items():shared[np.ix_(cols,cols)]=v
        edge_vertices=np.array([np.intersect1d(vertex[a],vertex[b]) for a,b in t['edge_faces']],np.int32).reshape(-1,2)
        def arr(x,dtype):return wp.array(x,dtype=dtype,device=model.device)
        def zeros(n,dtype):return wp.zeros(n,dtype=dtype,device=model.device)
        self.faces=arr(faces,wp.vec3i);self.site_ids=arr(samples,wp.vec3i);self.site_N=arr(sample_N,wp.vec3d);self.owners=arr(owners,int);self.area=arr(sample_area,D);self.shared=arr(shared.ravel(),int);self.edge_vertices=arr(edge_vertices,wp.vec2i)
        self.edges=arr(t['cohesive_edge'],int);self.broken=zeros(len(fans),int)
        rest=t['rest'].reshape(self.columns,self.nodes,3);self.lower=arr(rest.min(1).astype(np.float32)-1e-6,wp.vec3);self.upper=arr(rest.max(1).astype(np.float32)+1e-6,wp.vec3)
        self.bvh=wp.Bvh(self.lower,self.upper);capacity=len(samples)*slots
        self.pairs=zeros(capacity,wp.vec4i);self.target=zeros(capacity,int);self.clearance=zeros(capacity,D);self.count=zeros(len(samples),int)
        self.normal=zeros(capacity,wp.vec3d);self.bary=zeros(capacity,wp.vec3d);self.coefficient=zeros(capacity,D);self.gap=zeros(capacity,D)
        self.gradient=zeros(len(model.q),wp.vec3d);self.diagonal=zeros(len(model.q),wp.mat33d)
        self.active=zeros(min(capacity,65536),int);self.active_count=zeros(1,int);self.ccd_condition=zeros(1,int)

    def terms(self):
        m=self.model;launch=m._launch;self.broken.zero_();self.gradient.zero_();self.diagonal.zero_();self.active_count.zero_()
        launch(_break_vertices,len(m.damage),[m.damage,self.edges,self.edge_vertices,self.broken])
        launch(_bounds,self.columns,[m.q,self.nodes,self.lower,self.upper]);self.bvh.refit()
        launch(_find,len(self.site_ids),[m.q,self.site_ids,self.site_N,self.owners,self.bvh.id,self.faces,self.face_count,self.nodes,self.columns,self.shared,self.broken,
            self.margin,self.margin+2*m.maximum_newton_step,self.slots,self.pairs,self.target,self.clearance,self.count,m.errors])
        launch(_terms,len(self.pairs),[m.q,self.site_ids,self.site_N,self.faces,self.face_count,self.pairs,self.target,self.clearance,self.count,self.slots,
            self.area,self.stiffness,self.normal,self.bary,self.coefficient,self.gap,self.gradient,self.diagonal,self.active,self.active_count,m.errors])
        launch(_principal,len(self.active),[self.pairs,self.site_ids,self.site_N,self.normal,self.bary,self.coefficient,self.active,self.active_count,self.nodes,m.column_extra])

    def residual(self):
        m=self.model;m._launch(_residual,len(m.q),[self.gradient,self.diagonal,m.fixed,m.gradient,m.rhs,m.inverse_diagonal])

    def action(self):
        m=self.model;m._launch(_action,len(self.active),[m.p,self.site_ids,self.site_N,self.pairs,self.normal,self.bary,self.coefficient,m.fixed,m.Ap,m.state,self.active,self.active_count])

    def energy(self,q):
        m=self.model;m._launch(_energy,len(self.pairs),[q,self.site_ids,self.site_N,self.faces,self.face_count,self.pairs,self.target,self.clearance,self.count,
            self.slots,self.area,self.stiffness,m.energy,m.search])
        from .layered_fem import flag
        self.ccd_condition.zero_();m._launch(flag,len(q),[m.q,q,max(2*m.maximum_newton_step,self.margin*2,1e-5),self.ccd_condition,m.search])
        if m._capturing:wp.capture_if(self.ccd_condition,self._swept,q=q)
        else:self._swept(q)

    def _swept(self,q):
        from .layered_fem import swept_bounds,columns
        m=self.model;m._launch(swept_bounds,self.columns,[m.q,q,self.nodes,float(self.margin),self.lower,self.upper]);self.bvh.refit()
        m._launch(columns,len(self.site_ids),[m.q,q,self.site_ids,self.site_N,self.owners,self.nodes,self.columns,self.bvh.id,self.faces,
            self.face_count,self.shared,self.broken,self.ccd_condition,m.energy])

    def reading(self):
        return dict(sampled_contact_points=int(self.active_count.numpy()[0]),maximum_sample_penetration_m=float(-self.gap.numpy().min(initial=0.)),
            contact_capacity_per_vertex=self.slots,model='closed-column signed vertex/face penalty, GPU BVH',
            limitations=['vertices, edge midpoints and face centroids; translation sweep guards; exact rotating edge/edge CCD absent','thin-contact Newton-step and time-step limits required'])
