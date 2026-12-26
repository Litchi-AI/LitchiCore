"""GPU-only lumped pad contact and bounded sticky grip for the lychee FEM.

This task approximation uses outer-node area quadrature, sphere pads and
contact-acquired Huber springs. It is not Coulomb friction or dynamic hands.
"""
import math
import numpy as np
import warp as wp
from litchisim.engine.backend.custom.layered_fem import DeviceLayeredFEM,_identity

D=wp.float64


@wp.kernel
def _capture(q:wp.array[wp.vec3d],area:wp.array[D],pads:wp.array[wp.vec4d],rot:wp.array[wp.mat33d],
             phase:wp.array[int],band:D,max_slip:D,owner:wp.array[int],local:wp.array[wp.vec3d],
             total:wp.array[D],count:wp.array[int],slipped:wp.array[int]):
    i=wp.tid()
    if area[i]<=D(0.):return
    j=owner[i]
    if j>=0:
        s=pads[j];center=wp.vec3d(s[0],s[1],s[2]);error=wp.length(q[i]-center-rot[j]*local[i])
        if phase[j]==3:owner[i]=-1;j=-1
        elif error>max_slip:owner[i]=-1;wp.atomic_add(slipped,j,1);j=-1
    if j<0:
        best=D(1e10)
        for k in range(pads.shape[0]):
            s=pads[k];gap=wp.length(q[i]-wp.vec3d(s[0],s[1],s[2]))-s[3]
            if phase[k]==1 and s[3]>D(0.) and gap<=band and wp.abs(gap)<best:best=wp.abs(gap);j=k
        if j>=0:
            s=pads[j];owner[i]=j;local[i]=wp.transpose(rot[j])*(q[i]-wp.vec3d(s[0],s[1],s[2]))
    if j>=0:wp.atomic_add(total,j,area[i]);wp.atomic_add(count,j,1)


@wp.func
def _pad_terms(i:int,p:wp.vec3d,area:wp.array[D],pads:wp.array[wp.vec4d],rot:wp.array[wp.mat33d],
               owner:wp.array[int],local:wp.array[wp.vec3d],total:wp.array[D],limit:wp.array[D],grip_scale:wp.array[D],
               grip_k:D,contact_k:D):
    g=wp.vec3d(D(0.));H=wp.mat33d(D(0.));energy=D(0.)
    if area[i]>D(0.):
        for j in range(pads.shape[0]):
            s=pads[j];d=p-wp.vec3d(s[0],s[1],s[2]);distance=wp.length(d)
            penetration=wp.min(distance-s[3],D(0.))
            if s[3]>D(0.) and penetration<D(0.):
                normal=d/wp.max(distance,D(1e-12));k=contact_k*area[i]
                g=g+k*penetration*normal;H=H+k*wp.outer(normal,normal);energy=energy+D(.5)*k*penetration*penetration
        j=owner[i]
        if j>=0 and total[j]>D(0.):
            s=pads[j];d=p-wp.vec3d(s[0],s[1],s[2])-rot[j]*local[i];distance=wp.length(d)
            weight=area[i]/total[j]*grip_scale[j];k=grip_k*weight;cap=limit[j]*weight
            if k>D(0.) and cap>D(0.):
                effective=wp.min(k,cap/wp.max(distance,D(1e-20)))
                g=g+effective*d;H=H+effective*_identity()
                if k*distance<=cap:energy=energy+D(.5)*k*distance*distance
                else:energy=energy+cap*distance-D(.5)*cap*cap/k
    return g,H,energy


@wp.kernel
def _terms(q:wp.array[wp.vec3d],area:wp.array[D],pads:wp.array[wp.vec4d],rot:wp.array[wp.mat33d],owner:wp.array[int],
           local:wp.array[wp.vec3d],total:wp.array[D],limit:wp.array[D],grip_scale:wp.array[D],grip_k:D,contact_k:D,
           gradient:wp.array[wp.vec3d],diagonal:wp.array[wp.mat33d]):
    i=wp.tid();g,H,E=_pad_terms(i,q[i],area,pads,rot,owner,local,total,limit,grip_scale,grip_k,contact_k)
    gradient[i]=g;diagonal[i]=H


@wp.kernel
def _add_residual(extra:wp.array[wp.vec3d],H:wp.array[wp.mat33d],fixed:wp.array[int],gradient:wp.array[wp.vec3d],
                  rhs:wp.array[wp.vec3d],inverse:wp.array[wp.mat33d]):
    i=wp.tid();gradient[i]=gradient[i]+extra[i]
    if fixed[i]==0:rhs[i]=-gradient[i];inverse[i]=wp.inverse(wp.inverse(inverse[i])+H[i])


@wp.kernel
def _action(u:wp.array[wp.vec3d],H:wp.array[wp.mat33d],fixed:wp.array[int],out:wp.array[wp.vec3d],state:wp.array[D]):
    if state[7]!=D(0.):
        i=wp.tid()
        if fixed[i]==0:out[i]=out[i]+H[i]*u[i]


@wp.kernel
def _energy(q:wp.array[wp.vec3d],area:wp.array[D],pads:wp.array[wp.vec4d],rot:wp.array[wp.mat33d],owner:wp.array[int],
            local:wp.array[wp.vec3d],total:wp.array[D],limit:wp.array[D],grip_scale:wp.array[D],grip_k:D,contact_k:D,
            energy:wp.array[D],search:wp.array[D]):
    if search[2]==D(0.):
        i=wp.tid();g,H,E=_pad_terms(i,q[i],area,pads,rot,owner,local,total,limit,grip_scale,grip_k,contact_k)
        wp.atomic_add(energy,0,E)


@wp.kernel
def _metrics(q:wp.array[wp.vec3d],area:wp.array[D],pads:wp.array[wp.vec4d],rot:wp.array[wp.mat33d],owner:wp.array[int],
             local:wp.array[wp.vec3d],total:wp.array[D],limit:wp.array[D],grip_scale:wp.array[D],grip_k:D,contact_k:D,
             grip_force:wp.array[D],normal_force:wp.array[D],max_error:wp.array[D]):
    i=wp.tid()
    if area[i]<=D(0.):return
    for k in range(pads.shape[0]):
        s=pads[k];distance=wp.length(q[i]-wp.vec3d(s[0],s[1],s[2]))
        if s[3]>D(0.):wp.atomic_add(normal_force,k,contact_k*area[i]*wp.max(s[3]-distance,D(0.)))
    j=owner[i]
    if j>=0 and total[j]>D(0.):
        s=pads[j];error=wp.length(q[i]-wp.vec3d(s[0],s[1],s[2])-rot[j]*local[i]);weight=area[i]/total[j]
        wp.atomic_add(grip_force,j,grip_scale[j]*weight*wp.min(grip_k*error,limit[j]));wp.atomic_max(max_error,j,error)


class LayeredPadFEM(DeviceLayeredFEM):
    """Scene-specific GPU coupling, using the existing FEM implicit loop."""
    def __init__(self,*args,pad_count=4,grip_stiffness_n_m=1500.,force_limits_n=None,
                 capture_band_m=.0004,maximum_grip_slip_m=.01,**kwargs):
        if type(pad_count)!=int or pad_count<1:raise ValueError('positive pad count required')
        values=[grip_stiffness_n_m,capture_band_m,maximum_grip_slip_m]
        limits=np.asarray(force_limits_n if force_limits_n is not None else [4.]*pad_count,float)
        if limits.shape!=(pad_count,) or not np.isfinite(limits).all() or np.any(limits<0) or any(not math.isfinite(v) or v<0 for v in values):
            raise ValueError('finite nonnegative grip parameters and one force limit per pad required')
        super().__init__(*args,**kwargs)
        self.grip_stiffness=float(grip_stiffness_n_m);self.capture_band=float(capture_band_m);self.maximum_grip_slip=float(maximum_grip_slip_m)
        def arr(a,dtype):return wp.array(a,dtype=dtype,device=self.device)
        def zeros(n,dtype):return wp.zeros(n,dtype=dtype,device=self.device)
        t=self.topology;ids=t['outer_faces'];r=t['rest'];areas=np.linalg.norm(np.cross(r[ids[:,1]]-r[ids[:,0]],r[ids[:,2]]-r[ids[:,0]]),axis=1)/6
        weights=np.zeros(len(r));weights[ids.ravel()]=np.repeat(areas,3)
        self.pad_area=arr(weights,D);self.pads=zeros(pad_count,wp.vec4d);self.pad_rotation=arr(np.tile(np.eye(3),(pad_count,1,1)),wp.mat33d)
        self.pad_phase=zeros(pad_count,int);self.grip_owner=arr(np.full(len(r),-1,np.int32),int);self.grip_local=zeros(len(r),wp.vec3d)
        self.grip_area=zeros(pad_count,D);self.grip_count=zeros(pad_count,int);self.grip_slipped=zeros(pad_count,int);self.force_limits=arr(limits,D)
        self.grip_scale=arr(np.ones(pad_count),D)
        self.pad_gradient=zeros(len(r),wp.vec3d);self.pad_diagonal=zeros(len(r),wp.mat33d)
        self.grip_force=zeros(pad_count,D);self.normal_force=zeros(pad_count,D);self.grip_error=zeros(pad_count,D)

    def _pad_args(self,q):
        return [q,self.pad_area,self.pads,self.pad_rotation,self.grip_owner,self.grip_local,self.grip_area,self.force_limits,self.grip_scale,self.grip_stiffness,self.contact_stiffness]

    def _terms(self):
        super()._terms();self._launch(_terms,len(self.q),self._pad_args(self.q)+[self.pad_gradient,self.pad_diagonal])

    def _residual(self):
        super()._residual();self._launch(_add_residual,len(self.q),[self.pad_gradient,self.pad_diagonal,self.fixed,self.gradient,self.rhs,self.inverse_diagonal])

    def _action(self):
        super()._action();self._launch(_action,len(self.q),[self.p,self.pad_diagonal,self.fixed,self.Ap,self.state])

    def _potential(self,q):
        super()._potential(q);self._launch(_energy,len(q),self._pad_args(q)+[self.energy,self.search])

    def _advance(self):
        self.grip_area.zero_();self.grip_count.zero_()
        self._launch(_capture,len(self.q),[self.q,self.pad_area,self.pads,self.pad_rotation,self.pad_phase,self.capture_band,
            self.maximum_grip_slip,self.grip_owner,self.grip_local,self.grip_area,self.grip_count,self.grip_slipped])
        super()._advance()
        self.grip_force.zero_();self.normal_force.zero_();self.grip_error.zero_()
        self._launch(_metrics,len(self.q),self._pad_args(self.q)+[self.grip_force,self.normal_force,self.grip_error])

    def reading(self):
        r=super().reading();r.update(captured_by_pad=self.grip_count.numpy().tolist(),grip_force_by_pad_n=self.grip_force.numpy().tolist(),
            contact_force_by_pad_n=self.normal_force.numpy().tolist(),grip_error_by_pad_m=self.grip_error.numpy().tolist(),
            slipped_nodes_by_pad=self.grip_slipped.numpy().tolist(),force_limits_n=self.force_limits.numpy().tolist(),grip_scale_by_pad=self.grip_scale.numpy().tolist(),
            grip_model='contact-acquired finite-force Huber springs; not Coulomb friction',contact_quadrature='lumped outer-node area')
        return r
