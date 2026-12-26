"""CPU display-mesh winding audit; never repairs meshes or edits particles.

The near-surface float64 refinement follows the independently verified
all-ID diagnostic used for the recorded native surface comparison.
"""
import math
import time

import numpy as np
import trimesh
import warp as wp


@wp.kernel
def _classify(mesh:wp.uint64,points:wp.array[wp.vec3],inside:wp.array[wp.int32],distance:wp.array[float],valid:wp.array[wp.int32]):
    i=wp.tid()
    result=wp.mesh_query_point_sign_winding_number(mesh,points[i],1.e6,2.,.5)
    valid[i]=wp.where(result.result,1,0)
    inside[i]=wp.where(result.result and result.sign<0.,1,0)
    if result.result:
        closest=wp.mesh_eval_position(mesh,result.face,result.u,result.v)
        distance[i]=wp.length(points[i]-closest)


def _exact_winding(triangles,point):
    a,b,c=(triangles[:,j]-point for j in range(3))
    la=np.linalg.norm(a,axis=1);lb=np.linalg.norm(b,axis=1);lc=np.linalg.norm(c,axis=1)
    numerator=np.einsum('ij,ij->i',a,np.cross(b,c))
    denominator=la*lb*lc+np.einsum('ij,ij->i',a,b)*lc+np.einsum('ij,ij->i',b,c)*la+np.einsum('ij,ij->i',c,a)*lb
    return math.fsum((2*np.arctan2(numerator,denominator)).tolist())/(4*math.pi)


def _exact_distance(triangles,point):
    a=triangles[:,0];u=triangles[:,1]-a;v=triangles[:,2]-a;p=point-a
    uu=np.einsum('ij,ij->i',u,u);vv=np.einsum('ij,ij->i',v,v);uv=np.einsum('ij,ij->i',u,v)
    pu=np.einsum('ij,ij->i',p,u);pv=np.einsum('ij,ij->i',p,v);det=uu*vv-uv*uv
    valid=det>0
    alpha=np.divide(pu*vv-pv*uv,det,out=np.zeros_like(det),where=valid)
    beta=np.divide(pv*uu-pu*uv,det,out=np.zeros_like(det),where=valid)
    interior=valid&(alpha>=0)&(beta>=0)&(alpha+beta<=1)
    projected=a+alpha[:,None]*u+beta[:,None]*v
    best=np.where(interior,np.sum((point-projected)**2,axis=1),np.inf)
    for j,k in ((0,1),(1,2),(2,0)):
        start=triangles[:,j];edge=triangles[:,k]-start;length2=np.sum(edge*edge,axis=1)
        t=np.divide(np.sum((point-start)*edge,axis=1),length2,out=np.zeros_like(length2),where=length2>0)
        closest=start+np.clip(t,0,1)[:,None]*edge
        best=np.minimum(best,np.sum((point-closest)**2,axis=1))
    return float(np.sqrt(best.min()))


def audit_mesh(vertices,faces,points,ids,*,rest_volume_m3):
    """Return all IDs partitioned into inside/outside/ambiguous, without edits.

    The eight-ULP shell triggers independent float64 refinement; it does not
    grant coverage. Invalid queries block display export. Exact boundaries stay
    ambiguous, and outside centers stay outside; these classifications do not
    change physical admission. This helper measures display geometry only.
    """
    started=time.perf_counter()
    v=np.asarray(vertices);f=np.asarray(faces);q=np.asarray(points);ids=np.asarray(ids)
    if v.ndim!=2 or v.shape[1]!=3 or not len(v) or f.ndim!=2 or f.shape[1]!=3 or not len(f):raise ValueError('triangle mesh required')
    if q.shape!=(len(ids),3) or not len(q) or len(np.unique(ids))!=len(ids):raise ValueError('all unique stable IDs and centers required')
    if not np.issubdtype(f.dtype,np.integer) or f.min()<0 or f.max()>=len(v):raise ValueError('invalid triangle indices')
    if not np.isfinite(v).all() or not np.isfinite(q).all() or not math.isfinite(rest_volume_m3) or rest_volume_m3<=0:raise ValueError('finite geometry and positive reference volume required')
    mesh=trimesh.Trimesh(v,f,process=False)
    watertight=bool(mesh.is_watertight);consistent=bool(mesh.is_winding_consistent);volume=float(mesh.volume)
    geometry_valid=watertight and consistent and volume>0
    classification=np.full(len(ids),-1,np.int8)  # -1 ambiguous,0 outside,1 inside
    exact=[]
    nearest_distance=np.full(len(q),np.inf,dtype=np.float64)
    scale=float(max(np.abs(v).max(),np.abs(q).max()))
    shell=float(8*np.spacing(np.float32(scale)))
    exact_surface_epsilon=float(64*np.finfo(np.float64).eps*max(1.,scale))
    if geometry_valid:
        native_mesh=wp.Mesh(points=wp.array(v,dtype=wp.vec3,device='cpu'),
            indices=wp.array(f.reshape(-1),dtype=wp.int32,device='cpu'),
            support_winding_number=True,bvh_constructor='sah')
        native_q=wp.array(q,dtype=wp.vec3,device='cpu')
        inside=wp.empty(len(q),dtype=int,device='cpu');valid=wp.empty(len(q),dtype=int,device='cpu')
        distance=wp.full(len(q),float('inf'),dtype=float,device='cpu')
        wp.launch(_classify,dim=len(q),inputs=[native_mesh.id,native_q],outputs=[inside,distance,valid],device='cpu')
        candidate=inside.numpy();ok=valid.numpy().astype(bool);d=distance.numpy()
        nearest_distance[:]=d
        classification[ok]=candidate[ok]
        triangles=v.astype(np.float64)[f]
        for i in np.flatnonzero(ok&(d<=shell)):
            point=q[i].astype(np.float64)
            w=_exact_winding(triangles,point);closest=_exact_distance(triangles,point)
            ambiguous=closest<=exact_surface_epsilon or abs(w-.5)<=1.e-10 or abs(w-round(w))>1.e-8
            classification[i]=-1 if ambiguous else int(w>.5)
            exact.append(dict(id=int(ids[i]),float64_winding=w,nearest_distance_m=closest,
                              classification='ambiguous' if ambiguous else ('inside' if w>.5 else 'outside')))
    else:
        ok=np.zeros(len(q),bool)
    inside_ids=ids[classification==1].tolist();outside_ids=ids[classification==0].tolist();ambiguous_ids=ids[classification<0].tolist()
    outside_distance=nearest_distance[classification==0]
    valid_distance=np.isfinite(nearest_distance)&(nearest_distance>=0.)
    outside_stats=None
    if len(outside_distance) and np.isfinite(outside_distance).all():
        quantiles=np.quantile(outside_distance,[0.,.5,.9,.99,1.])
        outside_stats=dict(zip(('min','p50','p90','p99','max'),quantiles.tolist()))
    return dict(particle_count=len(ids),inside_count=len(inside_ids),outside_count=len(outside_ids),ambiguous_count=len(ambiguous_ids),
        inside_ids=inside_ids,outside_ids=outside_ids,ambiguous_ids=ambiguous_ids,
        outside_nearest_surface_distance_m=outside_distance.tolist(),
        outside_nearest_surface_distance_stats_m=outside_stats,
        nearest_distance_boundary='Warp CPU float32 nearest-triangle distances aligned with outside_ids; near-surface float64 refinement is recorded separately; no distance threshold grants coverage',
        center_coverage_policy='observation_only',
        invalid_native_distance_ids=ids[ok&~valid_distance].tolist(),
        exact_refined_ids=[r['id'] for r in exact],exact_refinement=exact,
        invalid_native_query_ids=ids[~ok].tolist(),
        watertight=watertight,winding_consistent=consistent,signed_surface_volume_m3=volume,
        rest_volume_m3=float(rest_volume_m3),surface_volume_ratio=abs(volume)/rest_volume_m3,
        geometry_valid=geometry_valid,all_centers_inside=bool(len(inside_ids)==len(ids) and geometry_valid),
        float32_refinement_shell_m=shell,float64_surface_epsilon_m=exact_surface_epsilon,
        CPU_only=True,elapsed_s=time.perf_counter()-started,
        native_admission_evaluated=False,quality_boundary='display geometry only; outside and ambiguous IDs never count as covered',
        method='Warp CPU winding with float64 all-triangle refinement in the eight-ULP shell')
