"""Implicit contact against closed static meshes, queried on the GPU."""
import math
import numpy as np
import warp as wp
from .layered_contact import closest,_residual,add_principal

D=wp.float64


@wp.func
def in_contact_bounds(
    q: wp.array[wp.vec3d], ids: wp.vec3i, weights: wp.vec3d,
    rotation: wp.mat33d, offset: wp.vec3d, lower: wp.vec3d, upper: wp.vec3d,
):
    point = rotation * (weights[0] * q[ids[0]] + weights[1] * q[ids[1]] + weights[2] * q[ids[2]]) + offset
    return (point[0] >= lower[0] and point[0] <= upper[0]
            and point[1] >= lower[1] and point[1] <= upper[1]
            and point[2] >= lower[2] and point[2] <= upper[2])


@wp.func
def geometry(q:wp.array[wp.vec3d],ids:wp.vec3i,N:wp.vec3d,rotation:wp.mat33d,offset:wp.vec3d,
             mesh:wp.uint64,bvh:wp.uint64,vertices:wp.array[wp.vec3d],faces:wp.array[wp.vec3i],vertex_normal:wp.array[wp.vec3d],edge_normal:wp.array[wp.vec3d],band:D,padding:float):
    point=rotation*(N[0]*q[ids[0]]+N[1]*q[ids[1]]+N[2]*q[ids[2]])+offset
    query=wp.mesh_query_point_sign_winding_number(mesh,wp.vec3(float(point[0]),float(point[1]),float(point[2])),float(1e6))
    distance=D(1e6);normal=wp.vec3d(D(0.))
    if query.result:
        selected=query.face;f=faces[selected];a=vertices[f[0]];b=vertices[f[1]];c=vertices[f[2]];bary=closest(a,b,c,point)
        difference=point-bary[0]*a-bary[1]*b-bary[2]*c;best=wp.dot(difference,difference)
        # The float mesh query seeds a conservative candidate radius only.
        # Its selected face can jump at float-coordinate rounding boundaries.
        # Near active contact, find the actual F64 nearest triangle in a BVH
        # whose padded bounds contain the original F64 geometry.
        if query.sign<0. or best<band*band:
            p=wp.vec3(float(point[0]),float(point[1]),float(point[2]));radius=float(wp.sqrt(best))+padding
            candidates=wp.bvh_query_aabb(bvh,p-wp.vec3(radius),p+wp.vec3(radius));index=int(0)
            while wp.bvh_query_next(candidates,index):
                ids2=faces[index];v0=vertices[ids2[0]];v1=vertices[ids2[1]];v2=vertices[ids2[2]];weights=closest(v0,v1,v2,point)
                d=point-weights[0]*v0-weights[1]*v1-weights[2]*v2;value=wp.dot(d,d)
                if value<best:best=value;selected=index;bary=weights
            f=faces[selected];a=vertices[f[0]];b=vertices[f[1]];c=vertices[f[2]]
        delta=point-bary[0]*a-bary[1]*b-bary[2]*c;length=wp.length(delta);sign=D(query.sign);distance=sign*length
        if query.sign<0. or best<band*band:
            pseudo=wp.cross(b-a,c-a);eps=D(1e-10)
            if bary[0]>=D(1.)-eps:pseudo=vertex_normal[f[0]]
            elif bary[1]>=D(1.)-eps:pseudo=vertex_normal[f[1]]
            elif bary[2]>=D(1.)-eps:pseudo=vertex_normal[f[2]]
            elif bary[0]<=eps:pseudo=edge_normal[3*selected]
            elif bary[1]<=eps:pseudo=edge_normal[3*selected+1]
            elif bary[2]<=eps:pseudo=edge_normal[3*selected+2]
            sign=D(1.)
            if wp.dot(delta,pseudo)<D(0.):sign=D(-1.)
            distance=sign*length
        if length>D(1e-12):normal=sign*delta/length
        else:
            normal=wp.cross(b-a,c-a);normal=normal/wp.max(wp.length(normal),D(1e-30))
    return distance,wp.transpose(rotation)*normal


@wp.kernel
def _terms(q:wp.array[wp.vec3d],samples:wp.array[wp.vec3i],weights:wp.array[wp.vec3d],area:wp.array[D],
           rotation:wp.array[wp.mat33d],offset:wp.array[wp.vec3d],mesh:wp.uint64,bvh:wp.uint64,vertices:wp.array[wp.vec3d],faces:wp.array[wp.vec3i],vertex_normal:wp.array[wp.vec3d],edge_normal:wp.array[wp.vec3d],band:D,padding:float,
           margin:D,stiffness:D,lower:wp.vec3d,upper:wp.vec3d,normal:wp.array[wp.vec3d],coefficient:wp.array[D],gap:wp.array[D],gradient:wp.array[wp.vec3d],diagonal:wp.array[wp.mat33d]):
    i=wp.tid();ids=samples[i];N=weights[i]
    coefficient[i]=D(0.);gap[i]=D(0.)
    if not in_contact_bounds(q,ids,N,rotation[0],offset[0],lower,upper):
        return
    distance,n=geometry(q,ids,N,rotation[0],offset[0],mesh,bvh,vertices,faces,vertex_normal,edge_normal,band,padding)
    g=distance-margin;normal[i]=n;gap[i]=wp.min(distance,D(0.))
    if g<D(-1e-12):
        k=stiffness*area[i];coefficient[i]=k;force=k*g*n;H=k*wp.outer(n,n)
        for c in range(3):wp.atomic_add(gradient,ids[c],N[c]*force);wp.atomic_add(diagonal,ids[c],N[c]*N[c]*H)


@wp.kernel
def _principal(samples:wp.array[wp.vec3i],weights:wp.array[wp.vec3d],normal:wp.array[wp.vec3d],coefficient:wp.array[D],nodes:int,extra:wp.array[D]):
    i=wp.tid()
    if coefficient[i]>D(0.):add_principal(samples[i],weights[i],coefficient[i]*wp.outer(normal[i],normal[i]),nodes,extra)

@wp.kernel
def _action(u:wp.array[wp.vec3d],samples:wp.array[wp.vec3i],weights:wp.array[wp.vec3d],normal:wp.array[wp.vec3d],coefficient:wp.array[D],
            fixed:wp.array[int],out:wp.array[wp.vec3d],state:wp.array[D]):
    if state[7]==D(0.):return
    i=wp.tid();k=coefficient[i]
    if k>D(0.):
        ids=samples[i];N=weights[i];n=normal[i];delta=N[0]*u[ids[0]]+N[1]*u[ids[1]]+N[2]*u[ids[2]];force=k*wp.dot(delta,n)*n
        for c in range(3):
            if fixed[ids[c]]==0:wp.atomic_add(out,ids[c],N[c]*force)


@wp.kernel
def _energy(q:wp.array[wp.vec3d],samples:wp.array[wp.vec3i],weights:wp.array[wp.vec3d],area:wp.array[D],
            rotation:wp.array[wp.mat33d],offset:wp.array[wp.vec3d],mesh:wp.uint64,bvh:wp.uint64,vertices:wp.array[wp.vec3d],faces:wp.array[wp.vec3i],vertex_normal:wp.array[wp.vec3d],edge_normal:wp.array[wp.vec3d],band:D,padding:float,
            margin:D,stiffness:D,lower:wp.vec3d,upper:wp.vec3d,energy:wp.array[D],search:wp.array[D]):
    if search[2]!=D(0.):return
    i=wp.tid()
    if not in_contact_bounds(q,samples[i],weights[i],rotation[0],offset[0],lower,upper):
        return
    distance,n=geometry(q,samples[i],weights[i],rotation[0],offset[0],mesh,bvh,vertices,faces,vertex_normal,edge_normal,band,padding)
    g=wp.min(distance-margin,D(0.));wp.atomic_add(energy,0,D(.5)*stiffness*area[i]*g*g)


class StaticMeshContact:
    def __init__(self,model,samples,vertices,faces,*,margin_m=2e-5,stiffness_pa_m=3e9,name="static geometry"):
        import trimesh
        vertices=np.asarray(vertices,np.float64);faces=np.asarray(faces,np.int32)
        mesh=trimesh.Trimesh(vertices,faces,process=False)
        if not mesh.is_watertight or not mesh.is_winding_consistent or mesh.volume<=0:raise ValueError('closed outward-oriented static collision mesh required')
        if any(not math.isfinite(v) or v<0 for v in [margin_m,stiffness_pa_m]):raise ValueError('finite nonnegative static contact coefficients required')
        self.name=str(name);self.model=model;self.samples=samples.site_ids;self.weights=samples.site_N;self.area=samples.area
        self.margin=float(margin_m);self.stiffness=float(stiffness_pa_m)
        def arr(a,dtype):return wp.array(a,dtype=dtype,device=model.device)
        def zeros(n,dtype):return wp.zeros(n,dtype=dtype,device=model.device)
        self.vertices=arr(vertices,wp.vec3d);self.faces=arr(faces,wp.vec3i)
        self.mesh=wp.Mesh(points=arr(vertices.astype(np.float32),wp.vec3),indices=arr(faces.ravel(),int),support_winding_number=True)
        triangles=vertices[faces];normals=np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0]);length=np.linalg.norm(normals,axis=1)
        if not np.isfinite(triangles).all() or np.any(length<=0.):raise ValueError('finite nondegenerate static triangles required')
        normals/=length[:,None]
        vertex_normal=np.zeros_like(vertices);edge_normals={}
        for corner in range(3):
            a=triangles[:,(corner+1)%3]-triangles[:,corner];c=triangles[:,(corner+2)%3]-triangles[:,corner]
            angle=np.arccos(np.clip(np.einsum('ij,ij->i',a,c)/(np.linalg.norm(a,axis=1)*np.linalg.norm(c,axis=1)),-1.,1.))
            np.add.at(vertex_normal,faces[:,corner],angle[:,None]*normals)
        for f,n in zip(faces,normals):
            for corner in range(3):
                edge=tuple(sorted((int(f[(corner+1)%3]),int(f[(corner+2)%3]))));edge_normals[edge]=edge_normals.get(edge,np.zeros(3))+n
        edges=np.array([edge_normals[tuple(sorted((int(f[(c+1)%3]),int(f[(c+2)%3]))))] for f in faces for c in range(3)])
        self.vertex_normal=arr(vertex_normal,wp.vec3d);self.edge_normal=arr(edges,wp.vec3d)
        self.padding=float(1e-6*max(1.,np.abs(vertices).max()));self.band=self.margin+2*model.maximum_newton_step+self.padding
        self.contact_lower=wp.vec3d(vertices.min(0)-self.margin-self.padding)
        self.contact_upper=wp.vec3d(vertices.max(0)+self.margin+self.padding)
        self.lower=arr((triangles.min(1)-self.padding).astype(np.float32),wp.vec3);self.upper=arr((triangles.max(1)+self.padding).astype(np.float32),wp.vec3)
        self.bvh=wp.Bvh(self.lower,self.upper)
        self.rotation=arr(np.eye(3)[None],wp.mat33d);self.offset=zeros(1,wp.vec3d)
        self.normal=zeros(len(self.samples),wp.vec3d);self.coefficient=zeros(len(self.samples),D);self.gap=zeros(len(self.samples),D)
        self.gradient=zeros(len(model.q),wp.vec3d);self.diagonal=zeros(len(model.q),wp.mat33d);self.ccd_condition=zeros(1,int)

    def _args(self,q):return [q,self.samples,self.weights,self.area,self.rotation,self.offset,self.mesh.id,self.bvh.id,self.vertices,self.faces,self.vertex_normal,self.edge_normal,self.band,self.padding,self.margin,self.stiffness,self.contact_lower,self.contact_upper]

    def terms(self):
        self.gradient.zero_();self.diagonal.zero_();self.model._launch(_terms,len(self.samples),self._args(self.model.q)+[self.normal,self.coefficient,self.gap,self.gradient,self.diagonal])
        m=self.model;m._launch(_principal,len(self.samples),[self.samples,self.weights,self.normal,self.coefficient,m.topology['node_ids'].shape[1]*3,m.column_extra])

    def residual(self):
        m=self.model;m._launch(_residual,len(m.q),[self.gradient,self.diagonal,m.fixed,m.gradient,m.rhs,m.inverse_diagonal])

    def action(self):
        m=self.model;m._launch(_action,len(self.samples),[m.p,self.samples,self.weights,self.normal,self.coefficient,m.fixed,m.Ap,m.state])

    def energy(self,q):
        m=self.model;m._launch(_energy,len(self.samples),self._args(q)+[m.energy,m.search])
        from .layered_fem import flag
        self.ccd_condition.zero_();m._launch(flag,len(q),[m.q,q,max(2*m.maximum_newton_step,self.margin*2,1e-5),self.ccd_condition,m.search])
        if m._capturing:wp.capture_if(self.ccd_condition,self._swept,q=q)
        else:self._swept(q)

    def _swept(self,q):
        from .layered_fem import static_mesh
        m=self.model;m._launch(static_mesh,len(self.samples),[m.q,q,self.samples,self.weights,self.rotation,self.offset,self.mesh.id,self.bvh.id,
            self.vertices,self.faces,self.vertex_normal,self.edge_normal,self.band,self.padding,self.ccd_condition,m.energy])

    def reading(self):
        return dict(target=self.name,sampled_contact_points=int(np.sum(self.coefficient.numpy()>0)),maximum_sample_penetration_m=float(-self.gap.numpy().min(initial=0.)),
            model='GPU closed mesh contact; F64 nearest triangle refinement and angle-weighted pseudonormal sign')


class Contacts:
    def __init__(self,*mechanisms):self.mechanisms=mechanisms
    def terms(self):
        for m in self.mechanisms:m.terms()
    def residual(self):
        for m in self.mechanisms:m.residual()
    def action(self):
        for m in self.mechanisms:m.action()
    def energy(self,q):
        for m in self.mechanisms:m.energy(q)
    def reading(self):return [m.reading() for m in self.mechanisms]
