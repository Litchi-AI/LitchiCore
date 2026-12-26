"""Newton shell dynamics with area-weighted irreversible adhesion and grip springs."""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation
from litchisim.engine.backend.newton_deformable_surface import (
    NewtonDeformableSurfaceSolver, DeformableSurfaceMaterial,
    SurfaceAttachmentSpec, MeshColliderSpec,
)
from litchisim.engine.backend.custom.strain import EdgeStrainLimiter
from litchisim.engine.backend.custom.compliant_grip import CompliantGrip,CompliantGripParameters
from litchisim.assets.portable_scene import surface_normals


def boundary_vertices(faces):
    edges=np.sort(np.concatenate([faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]]),axis=1)
    edges,counts=np.unique(edges,axis=0,return_counts=True)
    return np.unique(edges[counts==1])


class PeelTask:
    def __init__(self, scene, cfg, *, core, shell, grip_groups, root_ids, bond_ids,
                 surface_grip=None,tab_ids=None):
        self.scene=scene;self.cfg=cfg;self.core=core;self.shell=shell;self.time=0.
        self.control_start=float(cfg.get('control_start_time_s',0.))
        self.dt=float(cfg['sim']['dt']);self.rest,self.faces=scene.mesh(shell)
        self.roots=np.asarray(root_ids,dtype=np.int32)
        self.bonds=np.asarray(bond_ids,dtype=np.int32)
        self.grips=grip_groups
        self.surface_grip=surface_grip;self.grip_events=[];self.ever_captured=False
        grip_ids=(np.asarray(tab_ids,np.int32) if surface_grip else
                  np.unique(np.concatenate([g[0] for g in self.grips])))
        self.grip_capture=(CompliantGrip(grip_ids,len(self.rest),CompliantGripParameters()) if surface_grip else None)
        self.active_grip_mask=np.zeros(len(grip_ids),bool) if surface_grip else np.ones(len(grip_ids),bool)
        self.grip_strength=1.
        self.bonds=np.setdiff1d(self.bonds,np.union1d(self.roots,grip_ids))
        if not len(self.bonds):raise ValueError('the shell needs damageable bonds')
        self.ids=np.r_[self.bonds,grip_ids].astype(np.int32)
        areas=np.zeros(len(self.rest));tri=self.rest[self.faces]
        face_area=np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)*.5
        np.add.at(areas,self.faces.ravel(),np.repeat(face_area/3,3))
        material=cfg['material'];self.areas=areas[self.bonds]
        self.k0=self.areas*float(material['adhesion_stiffness_Pa_m'])
        self.delta0=float(material['peak_traction_Pa'])/float(material['adhesion_stiffness_Pa_m'])
        self.deltaf=2*float(material['fracture_energy_J_m2'])/float(material['peak_traction_Pa'])
        if not 0<self.delta0<self.deltaf:raise ValueError('cohesive failure separation must exceed peak separation')
        self.stiffness=np.r_[self.k0,np.full(len(grip_ids),float(cfg['grip']['stiffness_N_m']))].astype(np.float32)
        self.damage=np.zeros(len(self.bonds));self.maximum_opening=np.zeros(len(self.bonds))
        self.bond_normals=surface_normals(self.rest,self.faces)[self.bonds]
        self.grip_ids=grip_ids;self.offsets=[]
        for ids,rig,bone in self.grips:
            p,q=scene.control(rig,bone,0)
            self.offsets.append(Rotation.from_quat(q).inv().apply(self.rest[ids]-p))
        self.colliders=[]
        collider_names=[core,*cfg['collision']['environment']]
        if surface_grip:collider_names+=list(surface_grip['pads'])
        for name in dict.fromkeys(collider_names):
            v,f=scene.mesh(name)
            if name==core and core=='xiangjiaopi':
                # The composite display also contains an open outer skin.
                # Only the closed flesh component defines the core collider.
                from scipy.sparse import coo_matrix
                from scipy.sparse.csgraph import connected_components
                edge=np.concatenate([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]])
                graph=coo_matrix((np.ones(len(edge)),(edge[:,0],edge[:,1])),shape=(len(v),len(v)))
                _,labels=connected_components(graph,directed=False)
                largest=np.argmax(np.bincount(labels));f=f[np.all(labels[f]==largest,axis=1)]
            self.colliders.append(MeshColliderSpec(name,v,f,(0,0,0),kinematic=True))
        mat=DeformableSurfaceMaterial(
            area_density_kg_m2=material['area_density_kg_m2'],stretch_stiffness=material['stretch_stiffness'],
            area_stiffness=material['stretch_stiffness'],triangle_damping=.001,
            bending_stiffness=material['bending_stiffness'],bending_damping=.0001,
            particle_radius_m=material['radius_m'],contact_stiffness=50000.,contact_damping=100.,
            friction=.55,anchor_relative_damping_s=float(material.get('anchor_relative_damping_s',8.)) if len(self.roots) else 0.)
        # Broken springs must exert neither elastic nor viscous traction.
        attachments=SurfaceAttachmentSpec(self.ids,self.rest[self.ids],self.stiffness,np.zeros(len(self.ids)))
        self.solver=NewtonDeformableSurfaceSolver(self.rest,self.faces,self.roots,
            initial_position=(0,0,0),initial_quaternion_xyzw=(0,0,0,1),colliders=self.colliders,
            material=mat,dt=self.dt,substeps=cfg['sim']['substeps'],iterations=cfg['sim']['iterations'],
            attachments=attachments,self_contact=True,self_contact_rest_exclusion_radius_m=3*mat.particle_radius_m,
            use_capture=cfg['sim'].get('cuda_graphs',True))
        self.max_contacts=0;self.max_root_error=0.;self.minimum_damage_increment=0.
        self.max_stretch=1.;self.mass_kg=float(self.solver.model.particle_mass.numpy().sum())
        self.minimum_height=float(self.rest[:,2].min())
        edges=np.unique(np.sort(np.concatenate([self.faces[:,[0,1]],self.faces[:,[1,2]],self.faces[:,[2,0]]]),axis=1),axis=0)
        self.edges=edges;self.rest_lengths=np.linalg.norm(self.rest[edges[:,1]]-self.rest[edges[:,0]],axis=1)
        self.strain_limiter=EdgeStrainLimiter(self.rest,self.faces,self.roots,max_ratio=1.2,iterations=40)

    def targets(self,t):
        drive_time=self.control_start+(0 if self.cfg.get('stationary_grip',False) else t)
        target=self.scene.transform(self.core,self.rest[self.ids],drive_time)
        if self.grip_capture is not None:
            points=self.solver.vertices_world();velocity=self.solver.state_0.particle_qd.numpy()[:len(self.rest)]
            thumb,index=[self.scene.transform(name,self.scene.mesh(name)[0],drive_time) for name in self.surface_grip['pads']]
            palm=self.scene.control(*self.surface_grip['palm'],drive_time)
            result=self.grip_capture.step(points,velocity,thumb,index,*palm,self.dt)
            self.active_grip_mask=np.isin(self.grip_ids,self.grip_capture.active_ids) if result.thumb_active else np.zeros(len(self.grip_ids),bool)
            self.grip_strength=result.pinch_strength
            self.ever_captured=self.ever_captured or result.captured
            if result.event:self.grip_events.append({'time_s':t,'event':result.event,'shared_gap_m':result.shared_patch_gap_m})
            if result.thumb_active:
                positions=Rotation.from_quat(palm[1]).apply(self.grip_capture.local_offsets)+palm[0]
                mapping={int(i):p for i,p in zip(self.grip_capture.active_ids,positions)}
                for k,i in enumerate(self.grip_ids):
                    if int(i) in mapping:target[len(self.bonds)+k]=mapping[int(i)]
            return target
        grip_target={}
        for (ids,rig,bone),offsets in zip(self.grips,self.offsets):
            p,q=self.scene.control(rig,bone,drive_time)
            points=Rotation.from_quat(q).apply(offsets)+p
            for i,point in zip(ids,points):grip_target[int(i)]=point
        for k,i in enumerate(self.grip_ids):target[len(self.bonds)+k]=grip_target[int(i)]
        return target

    def step(self,t,inputs):
        del t,inputs
        next_time=self.time+self.dt
        drive_time=self.control_start+(0 if self.cfg.get('stationary_grip',False) else next_time)
        self.solver.set_anchor_pose(*self.scene.pose(self.core,drive_time))
        for collider in self.colliders:self.solver.set_collider_pose(collider.name,*self.scene.pose(collider.name,drive_time))
        target=self.targets(next_time);self.solver.set_attachment_positions_world(target)
        released=not self.cfg.get('stationary_grip',False) and next_time>=float(self.cfg['grip'].get('release_time_s',1e30))
        stiffness=self.stiffness.copy();stiffness[:len(self.bonds)]*=1-self.damage
        stiffness[len(self.bonds):]*=self.active_grip_mask*self.grip_strength
        grip_gap=np.linalg.norm(self.solver.vertices_world()[self.grip_ids]-target[len(self.bonds):],axis=1)
        # A finite grasp loses traction under overreach instead of stretching
        # the sheet to a prescribed hand position at arbitrary force.
        force_cap=3./max(int(self.active_grip_mask.sum()),1)
        stiffness[len(self.bonds):]*=np.minimum(1,force_cap/np.maximum(stiffness[len(self.bonds):]*grip_gap,1e-12))
        if released:stiffness[len(self.bonds):]=0
        self.solver.set_attachment_stiffness(stiffness);self.solver.step();self.time=next_time
        points=self.solver.vertices_world()
        projected=self.strain_limiter.project(points)
        velocity=self.solver.state_0.particle_qd.numpy()[:len(self.rest)].copy()
        self.solver.set_surface_state_world(projected,velocity+(projected-points)/self.dt)
        points=projected
        self.minimum_height=min(self.minimum_height,float(points[:,2].min()))
        separation=points[self.bonds]-target[:len(self.bonds)]
        normals=Rotation.from_quat(self.scene.pose(self.core,drive_time)[1]).apply(self.bond_normals)
        normal_gap=np.einsum('ij,ij->i',separation,normals)
        tangent=separation-normal_gap[:,None]*normals
        opening=np.sqrt(np.maximum(normal_gap,0)**2+.5*np.einsum('ij,ij->i',tangent,tangent))
        self.maximum_opening=np.maximum(self.maximum_opening,opening)
        x=self.maximum_opening
        # Bilinear traction-separation law: elastic below delta0; softening
        # thereafter. Damage is driven by displacement and cannot heal.
        damage=np.where(x<=self.delta0,0,np.clip(self.deltaf*(x-self.delta0)/np.maximum(x*(self.deltaf-self.delta0),1e-20),0,1))
        self.minimum_damage_increment=min(self.minimum_damage_increment,float(np.min(damage-self.damage)))
        self.damage=np.maximum(self.damage,damage)
        self.max_contacts=max(self.max_contacts,int(self.solver.contacts.soft_contact_count.numpy()[0]))
        if len(self.roots):
            target_roots=self.scene.transform(self.core,self.rest[self.roots],drive_time)
            self.max_root_error=max(self.max_root_error,float(np.linalg.norm(points[self.roots]-target_roots,axis=1).max()))
        if round(self.time/self.dt)%10==0:
            ratio=np.linalg.norm(points[self.edges[:,1]]-points[self.edges[:,0]],axis=1)/self.rest_lengths
            self.max_stretch=max(self.max_stretch,float(ratio.max()))
        if not np.isfinite(points).all():raise RuntimeError('nonfinite Newton shell state')

    def register(self,frontend):self.scene.register(frontend)

    def snapshot(self,frontend,t):
        points=self.solver.vertices_world();view_time=self.control_start+(0 if self.cfg.get('stationary_grip',False) else t)
        self.scene.snapshot(frontend,view_time,{self.shell:points})
        if self.cfg['render'].get('auto_frame',False):
            core=self.scene.transform(self.core,self.scene.mesh(self.core)[0],view_time)
            cloud=np.vstack([core,points]);center=(cloud.min(0)+cloud.max(0))/2
            C=self.scene.arrays['camera'][0];R=C[:3,:3]
            camera=self.scene.meta['camera'];width,height=camera['resolution']
            tan_x=camera['horizontal_aperture']/(2*camera['lens']);tan_y=tan_x*height/width
            local=(cloud-center)@R
            distance=max(float(self.cfg['render'].get('minimum_camera_distance_m',.06)),float(local[:,2].max()+1.3*max(np.abs(local[:,0]).max()/tan_x,np.abs(local[:,1]).max()/tan_y)))
            if not hasattr(self,'_camera_center'):
                self._camera_center=center;self._camera_distance=distance;self._camera_time=t
            alpha=1-np.exp(-max(t-self._camera_time,0)/.12)
            self._camera_center+=alpha*(center-self._camera_center);self._camera_distance+=alpha*(distance-self._camera_distance);self._camera_time=t
            frontend.update_camera_pose('source',self._camera_center+R[:,2]*self._camera_distance,Rotation.from_matrix(R).as_quat())
        frontend.update_scalar('peel/broken_fraction',float(np.mean(self.damage>=.999)))

    def verify(self):
        points=self.solver.vertices_world();broken=float(np.sum(self.areas*(self.damage>=.999))/self.areas.sum())
        complete=self.time>=self.scene.duration-self.control_start-self.dt/2
        result=dict(physics='Newton SolverVBD',time_s=self.time,complete=complete,
            finite=bool(np.isfinite(points).all()),broken_area_fraction=broken,
            maximum_damage=float(self.damage.max()),maximum_opening_m=float(self.maximum_opening.max()),
            minimum_surface_height_m=self.minimum_height,
            damage_irreversibility_min=self.minimum_damage_increment,max_root_error_m=self.max_root_error,
            max_edge_stretch_ratio=self.max_stretch,max_rigid_soft_contacts=self.max_contacts,mass_kg=self.mass_kg,
            source_sha256=self.scene.meta['source']['sha256'])
        if self.grip_capture is not None:result.update(grip_captured=self.ever_captured,grip_events=self.grip_events)
        if not result['finite'] or self.minimum_damage_increment < -1e-8 or self.max_root_error>.0005 or self.max_stretch>2:
            raise RuntimeError(f'invalid native peel solve: {result}')
        if self.minimum_height<float(self.cfg['verification'].get('minimum_surface_height_m',-np.inf)):
            raise RuntimeError(f'the shell escaped its workcell: {result}')
        if complete and not self.cfg.get('stationary_grip',False) and broken<float(self.cfg['verification']['minimum_broken_fraction']):
            raise RuntimeError(f'the shell did not separate: {result}')
        if complete and self.grip_capture is not None and not self.cfg.get('stationary_grip',False) and not self.ever_captured:
            raise RuntimeError(f'the two-finger grip did not capture the tab: {result}')
        return result
