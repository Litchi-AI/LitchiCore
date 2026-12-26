"""Variational translation-mode coarse correction for disconnected stiff solids.

The tetrahedra and constitutive model stay unchanged. A uniform translation
has zero elastic energy; minimizing the same inertia/contact energy in this
three-dimensional subspace accelerates the local vertex sweeps. It introduces
no hand attachment, target fruit pose or extra contact force.
"""
import warp as wp
import newton
import numpy as np
import math
from newton._src.solvers.vbd.rigid_vbd_kernels import _eval_soft_ef_contact


@wp.kernel
def _inertia_mode(q:wp.array[wp.vec3],inertia:wp.array[wp.vec3],mass:wp.array[float],groups:wp.array[int],dt:float,
                  enabled:wp.array[int],g:wp.array[wp.vec3],H:wp.array[wp.mat33]):
    i=wp.tid()
    if enabled[0] > 0 and groups[i] >= 0:
        group=groups[i];weight=mass[i]/(dt*dt)
        wp.atomic_add(g,group,weight*(inertia[i]-q[i]))
        wp.atomic_add(H,group,wp.diag(wp.vec3(weight)))


@wp.kernel
def _contact_mode(count:wp.array[int],indices:wp.array[wp.vec3i],bary:wp.array[wp.vec3],
    q:wp.array[wp.vec3],qprev:wp.array[wp.vec3],radius:wp.array[float],ke:wp.array[float],kd:wp.array[float],mu:wp.array[float],
    shape_body:wp.array[int],body_q:wp.array[wp.transform],body_prev:wp.array[wp.transform],body_qd:wp.array[wp.spatial_vector],body_com:wp.array[wp.vec3],
    shapes:wp.array[int],body_pos:wp.array[wp.vec3],body_vel:wp.array[wp.vec3],normals:wp.array[wp.vec3],margins:wp.array[float],dt:float,groups:wp.array[int],enabled:wp.array[int],friction_epsilon:float,
    g:wp.array[wp.vec3],H:wp.array[wp.mat33]):
    i=wp.tid()
    if i<count[0] and enabled[0] > 0:
        f,h,p=_eval_soft_ef_contact(i,indices[i],bary[i],q,qprev,radius,ke[i],kd[i],mu[i],friction_epsilon,shape_body,body_q,body_prev,body_qd,body_com,shapes,body_pos,body_vel,normals,margins,dt,False)
        group=groups[indices[i][0]]
        if group >= 0:
            wp.atomic_add(g,group,f);wp.atomic_add(H,group,h)


@wp.kernel
def _apply_mode(q:wp.array[wp.vec3],anchor:wp.array[wp.vec3],displacement:wp.array[wp.vec3],groups:wp.array[int],
                 g:wp.array[wp.vec3],H:wp.array[wp.mat33],enabled:wp.array[int],relaxation:float,max_translation:float):
    i=wp.tid()
    if enabled[0] > 0 and groups[i] >= 0:
        group=groups[i];delta=relaxation*(wp.inverse(H[group])*g[group]);length=wp.length(delta)
        if length>max_translation:delta=delta*(max_translation/length)
        q[i]=q[i]+delta;displacement[i]=q[i]-anchor[i]


class ComponentCoarseVBD(newton.solvers.SolverVBD):
    """Accelerate disconnected solids without changing their elastic energy.

    Supply one component ID per particle (dense IDs 0..N-1; -1 opts out).
    Every element and rigid-soft contact stencil must lie in one component.
    Enable only when components have no live cross-component constraints.
    ``coarse_enabled`` is a persistent one-int Warp array, safe for graph replay.
    This adapter uses Newton 1.7's private VBD contact/iteration APIs.
    """
    def __init__(self, model, *, component_ids, coarse_enabled=None,
                 relaxation=0.5, max_translation_m=0.001, **kwargs):
        ids = np.asarray(component_ids)
        if ids.shape != (model.particle_count,) or not np.issubdtype(ids.dtype, np.integer) or np.any(ids < -1):
            raise ValueError('component_ids must be one integer >= -1 per particle')
        active = np.unique(ids[ids >= 0])
        if len(active) == 0 or not np.array_equal(active, np.arange(len(active))):
            raise ValueError('active component IDs must be dense from zero')
        masses = model.particle_mass.numpy()
        if np.any(~np.isfinite(masses[ids >= 0])) or np.any(masses[ids >= 0] <= 0):
            raise ValueError('coarse components require positive-mass free particles')
        if not math.isfinite(relaxation) or not 0 < relaxation <= 1 or not math.isfinite(max_translation_m) or max_translation_m <= 0:
            raise ValueError('invalid coarse relaxation or translation limit')
        if coarse_enabled is not None and (coarse_enabled.shape != (1,) or coarse_enabled.dtype != wp.int32 or coarse_enabled.device != model.device):
            raise ValueError('coarse_enabled must be a one-int Warp array on the model device')
        if kwargs.get("rigid_soft_contact_use_log_barrier", False) or kwargs.get("integrate_with_external_rigid_solver", False):
            raise ValueError("coarse VBD requires penalty contacts and solver-owned rigid poses")
        super().__init__(model, **kwargs)
        self.component_ids = wp.array(ids.astype(np.int32), dtype=int, device=model.device)
        self.coarse_enabled = coarse_enabled if coarse_enabled is not None else wp.ones(1, dtype=int, device=model.device)
        self.relaxation = float(relaxation)
        self.max_translation_m = float(max_translation_m)
        self.mode_force = wp.zeros(len(active), dtype=wp.vec3, device=model.device)
        self.mode_hessian = wp.zeros(len(active), dtype=wp.mat33, device=model.device)

    def _solve_particle_iteration(self,state_in,state_out,contacts,dt,world_residual=None):
        super()._solve_particle_iteration(state_in,state_out,contacts,dt,world_residual)
        self.mode_force.zero_();self.mode_hessian.zero_();m=self.model;c=contacts
        wp.launch(_inertia_mode,m.particle_count,inputs=[state_in.particle_q,self.inertia,m.particle_mass,self.component_ids,dt,self.coarse_enabled,self.mode_force,self.mode_hessian],device=self.device)
        if c is not None:
            wp.launch(_contact_mode,c.soft_contact_max,inputs=[c.soft_contact_count,c.soft_contact_indices,c.soft_contact_barycentric,state_in.particle_q,self.particle_q_prev,m.particle_radius,self.body_particle_contact_material_ke,self.body_particle_contact_material_kd,self.body_particle_contact_material_mu,m.shape_body,state_in.body_q,(self.body_q_prev if m.body_count else None),state_in.body_qd,m.body_com,c.soft_contact_shape,c.soft_contact_body_pos,c.soft_contact_body_vel,c.soft_contact_normal,m.shape_margin,dt,self.component_ids,self.coarse_enabled,self.friction_epsilon,self.mode_force,self.mode_hessian],device=self.device)
        wp.launch(_apply_mode,m.particle_count,inputs=[state_in.particle_q,self.pos_prev_collision_detection,self.particle_displacements,self.component_ids,self.mode_force,self.mode_hessian,self.coarse_enabled,self.relaxation,self.max_translation_m],device=self.device)
        self._penetration_free_truncation(state_in, contacts)
