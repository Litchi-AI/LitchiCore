"""Scanned layered rind in the original lychee robot scene.

Rigid actors follow the original commands. The FEM evolves in the prescribed
fruit frame with GPU inertial coordinate transport. Effective flesh support
and kinematic hands remain task simplifications.
"""
import copy
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
import trimesh
import yaml
from litchisim.assets.portable_scene import PortableScene,surface_normals
from litchisim.engine.backend.custom.layered_fem_mesh import RindLayer
from litchisim.engine.runner import DemoSetup
from .fracture_assets import FaceLocalRenderBinding
from .layered_assets import load_layered_scan
from litchisim.engine.backend.custom.device import cuda_device
from .layered_scene_device import LayeredPadFEM
from . import layered_motion
import warp as wp

ROOT=Path(__file__).resolve().parents[3]
BOWL_LYCHEES=tuple(f'lychee.{number:03d}' for number in range(15,21))


@wp.kernel
def _record_residual(value:wp.array[wp.float64],maximum:wp.array[wp.float64]):
    wp.atomic_max(maximum,0,value[0])


@wp.kernel
def _record_history(value:wp.array[wp.float64],jacobian:wp.array[wp.float64],maximum:wp.array[wp.float64],minimum:wp.array[wp.float64],counts:wp.array[int],target:wp.float64):
    i=wp.tid()
    wp.atomic_min(minimum,0,jacobian[i])
    if i==0:
        wp.atomic_max(maximum,0,value[0]);counts[0]=counts[0]+1
        if value[0]>target*target:counts[1]=counts[1]+1


@wp.kernel
def _record_gap(gap:wp.array[wp.float64],maximum:wp.array[wp.float64],index:int):
    i=wp.tid()
    if gap[i]<wp.float64(0.):wp.atomic_min(maximum,index,gap[i])


@wp.kernel
def _record_active_gap(gap:wp.array[wp.float64],active:wp.array[int],count:wp.array[int],maximum:wp.array[wp.float64],index:int):
    i=wp.tid()
    if i<count[0]:wp.atomic_min(maximum,index,gap[active[i]])


def fit_scan(scene,parameters):
    directory = Path(parameters['asset_dir'])
    if not directory.is_absolute() and not directory.is_dir():
        directory = ROOT / directory
    a=load_layered_scan(directory.resolve(),subdivisions=parameters['subdivisions'],thickness_m=parameters['thickness_m'])
    obj=scene.objects['ke'];v,f=scene.mesh('ke');rind=np.array(['rind' in n for n in obj['materials']])
    selected=rind[scene.arrays[obj['prefix']+'_materials']]
    envelope=np.concatenate([v[np.unique(f[selected])],scene.mesh('ke.001')[0]])
    lower=envelope.min(0);upper=envelope.max(0);center=(lower+upper)/2
    rotation=Rotation.from_euler('x',90,degrees=True)
    raw=rotation.apply(a['outer']);scale=(upper-lower)/np.ptp(raw,axis=0);offset=(raw.min(0)+raw.max(0))/2
    outer=(raw-offset)*scale;render=(rotation.apply(a['render_vertices'])-offset)*scale+center
    fraction=parameters['thickness_m']/np.linalg.norm(outer,axis=1).mean()
    positions=(1.-fraction*np.array([0.,.5,1.]))[:,None,None]*outer[None]+center
    a.update(outer=outer+center,positions=positions,render_vertices=render,center=center,
        binding=FaceLocalRenderBinding(outer+center,a['faces'],render,a['render_faces']),
        shape_fit='positive affine AABB fit to held rind; no convex hull; homothetic inner layers',axis_scale=scale.tolist())
    physical=trimesh.Trimesh(a['outer'],a['faces'],process=False)
    visual=trimesh.Trimesh(render,a['render_faces'],process=False)
    distance=trimesh.proximity.closest_point(physical,render)[1]
    outward_error=trimesh.proximity.closest_point(visual,a['outer'])[1]
    normal_thickness=np.einsum('ij,ij->i',(positions[0,a['faces']]-positions[-1,a['faces']]).mean(1),physical.face_normals)
    source_geometry=a['geometry_diagnostics']
    a['geometry_diagnostics']=dict(physical_triangles=len(a['faces']),source_before_fit=source_geometry,
        source_to_physical_p95_m=float(np.quantile(distance,.95)),source_to_physical_max_m=float(distance.max()),
        outer_sample_error_max_m=float(outward_error.max()),normal_thickness_min_m=float(normal_thickness.min()),
        normal_thickness_max_m=float(normal_thickness.max()),mean_radial_thickness_m=float(parameters['thickness_m']),
        expected_volume_m3=float(physical.volume*(1.-(1.-fraction)**3)),
        inner_surface_assumption='homothetic layers after scene fit; not measured tissue')
    return a


class LayeredSceneLychee:
    def __init__(self,cfg):
        device = cuda_device(cfg.get("device", "cuda:0"))
        defaults=yaml.safe_load(Path(__file__).with_suffix('.yaml').read_text())
        self.cfg=copy.deepcopy(cfg);self.parameters=defaults['layered_scene']|cfg.get('layered_scene',{})
        p=self.parameters;self.scene=PortableScene(ROOT/'data/runtime/lychee/scene.npz');self.asset=fit_scan(self.scene,p)
        self.dt=float(cfg['sim']['dt']);self.time=0.;a=self.asset;self.substeps=cfg['sim'].get('substeps',1)
        if type(self.substeps)!=int or self.substeps<1:raise ValueError('positive integer substeps required')
        self.refined_substeps=cfg['sim'].get('refined_substeps',self.substeps)
        if type(self.refined_substeps)!=int or self.refined_substeps<1:
            raise ValueError('positive integer refined_substeps required')
        self.release_ramp=float(p.get('release_ramp_s',0.))
        if not np.isfinite(self.release_ramp) or self.release_ramp<0.:
            raise ValueError('release_ramp_s must be finite and nonnegative')
        self.release_start=p['release_s']-self.release_ramp
        self.refined_start=float(cfg['sim'].get('refined_start_s',self.release_start))
        if not np.isfinite(self.refined_start) or self.refined_start<0.:
            raise ValueError('refined_start_s must be finite and nonnegative')
        self.last_substeps=self.substeps
        contacts=[c for c in self.scene.meta['anchors']['contacts'] if c['id'].startswith(('support_','peel_'))]
        self.pad_ids=[c['id'] for c in contacts];self.pad_names=[c['pad']['object'] for c in contacts]
        surface=trimesh.Trimesh(a['outer'],a['faces'],process=False)
        centers=[];gaps=[];calibrations=[]
        for name in self.pad_names:
            vertices,_=self.scene.mesh(name);closest,distance,face=trimesh.proximity.closest_point(surface,vertices)
            ids=np.argsort(distance)[:12];point=closest[ids].mean(0);normal=surface.face_normals[face[ids]].mean(0);normal/=np.linalg.norm(normal)
            center=point+normal*(p['pad_radius_m']-p['pad_inset_m'])
            centers.append(center);gaps.append(float(distance[ids].mean()))
            calibrations.append(float(np.linalg.norm(point-vertices[ids].mean(0))))
        if max(calibrations)>p['maximum_proxy_calibration_m']:raise ValueError('scan/pad fit exceeds allowed proxy calibration; inspect geometry')
        self.pad_centers=np.array(centers);self.initial_pad_gap=gaps;self.proxy_calibration=calibrations
        limits=[p['support_force_limit_n'] if n.startswith('support_') else p['peel_force_limit_n'] for n in self.pad_ids]
        materials=[RindLayer(**m) for m in p['materials']]
        self.solver=LayeredPadFEM(a['positions'],a['faces'],materials,device=device,dt=self.dt/self.substeps,
            nonlinear_iterations=int(cfg['sim']['iterations']),pcg_iterations=int(cfg['sim']['pcg_iterations']),
            damage_rounds=int(cfg['sim']['damage_rounds']),damping=p['damping'],
            preconditioner=cfg['sim'].get('preconditioner','column'),conditional_graph=cfg['sim'].get('conditional_graph',True),
            nonlinear_tolerance_n=cfg['sim'].get('nonlinear_tolerance_n',1e-5),
            relative_tolerance=cfg['sim'].get('pcg_relative_tolerance',1e-4),
            absolute_tolerance=cfg['sim'].get('absolute_tolerance_n',1e-9),
            trust_regularization=cfg['sim'].get('trust_regularization',True),
            rigid_coarse=cfg['sim'].get('rigid_coarse',True),
            line_search_steps=int(cfg['sim']['line_search_steps']),maximum_newton_step_m=p['maximum_newton_step_m'],
            contact_stiffness_pa_m=p['contact_stiffness_pa_m'],foundation_stiffness_pa_m=0. if p.get('flesh_contact',False) else p['foundation_stiffness_pa_m'],
            adhesion_stiffness_pa_m=p['adhesion_stiffness_pa_m'],adhesion_peak_pa=p['adhesion_peak_pa'],adhesion_energy_j_m2=p['adhesion_energy_j_m2'],
            pad_count=len(contacts),force_limits_n=limits,grip_stiffness_n_m=p['grip_stiffness_n_m'],
            capture_band_m=p['capture_band_m'],maximum_grip_slip_m=p['maximum_grip_slip_m'])
        self.self_contact=None;self.environment=None;self.flesh_contact=None
        if p.get('self_contact',False) or p.get('environment_contact',False) or p.get('flesh_contact',False):
            from litchisim.engine.backend.custom.layered_contact import ColumnContact
            from litchisim.engine.backend.custom.layered_environment import StaticMeshContact,Contacts
            samples=ColumnContact(self.solver,margin_m=p.get('contact_margin_m',5e-5),stiffness_pa_m=p.get('fragment_contact_stiffness_pa_m',1e11))
            mechanisms=[]
            if p.get('self_contact',False):self.self_contact=samples;mechanisms.append(samples)
            if p.get('environment_contact',False):
                vertices=[];faces=[];count=0
                for name in p.get('static_collision_objects',['bowl.002','Extruded.001']):
                    v,f=self.scene.mesh(name);v=self.scene.transform(name,v,0.)
                    mesh=trimesh.Trimesh(v,f,process=False)
                    if mesh.volume<0:f=f[:,::-1]
                    vertices.append(v);faces.append(f+count);count+=len(v)
                self.environment=StaticMeshContact(self.solver,samples,np.concatenate(vertices),np.concatenate(faces),
                    margin_m=p.get('contact_margin_m',5e-5),stiffness_pa_m=p.get('fragment_contact_stiffness_pa_m',1e11),name='original bowl and table')
                mechanisms.append(self.environment)
            if p.get('flesh_contact',False):
                flesh=a['center']+.97*(a['positions'][-1]-a['center'])
                self.flesh_contact=StaticMeshContact(self.solver,samples,flesh,a['faces'],margin_m=p.get('contact_margin_m',5e-5),
                    stiffness_pa_m=p.get('fragment_contact_stiffness_pa_m',1e11),name='effective flesh')
                mechanisms.append(self.flesh_contact)
            self.solver.contact=Contacts(*mechanisms)
        self.solver.macro_residual_squared=wp.zeros(1,dtype=wp.float64,device=self.solver.device)
        count=len(self.solver.contact.mechanisms) if self.solver.contact is not None else 0
        self.solver.macro_penetration=wp.zeros(count,dtype=wp.float64,device=self.solver.device)
        self.solver.run_residual_squared=wp.zeros(1,dtype=wp.float64,device=self.solver.device)
        self.solver.run_minimum_jacobian=wp.array([1.],dtype=wp.float64,device=self.solver.device)
        self.solver.run_step_counts=wp.zeros(2,dtype=int,device=self.solver.device)
        self.solver.run_penetration=wp.zeros(count,dtype=wp.float64,device=self.solver.device)
        self.motion = layered_motion.prepare(self)
        self.sample = 0
        layered_motion.drive(self, self.sample)

    def step_subdivisions(self, time_s):
        return self.refined_substeps if time_s + self.dt > self.refined_start + 1.e-10 else self.substeps

    def step(self,t,inputs):
        del t,inputs
        m=self.solver;m.macro_residual_squared.zero_();m.macro_penetration.zero_()
        # A macro step that intersects unloading uses the finer integration interval.
        self.last_substeps = self.step_subdivisions(self.time)
        m.set_step_size(self.dt/self.last_substeps)
        for _ in range(self.last_substeps):
            self.sample += 1
            layered_motion.drive(self, self.sample)
            m.step()
            self.time = m.time
            wp.launch(_record_residual,1,inputs=[m.nl_norm,m.macro_residual_squared],device=m.device)
            wp.launch(_record_history,len(m.tet),inputs=[m.nl_norm,m.jacobian,m.run_residual_squared,m.run_minimum_jacobian,m.run_step_counts,wp.float64(.001)],device=m.device)
            if m.contact is not None:
                for i,c in enumerate(m.contact.mechanisms):
                    for output in (m.macro_penetration,m.run_penetration):
                        if hasattr(c,'active'):wp.launch(_record_active_gap,len(c.active),inputs=[c.gap,c.active,c.active_count,output,i],device=m.device)
                        else:wp.launch(_record_gap,len(c.gap),inputs=[c.gap,output,i],device=m.device)

    def _surface(self):
        t=self.solver.topology;damage=self.solver.damage.numpy();q=self.solver.q.numpy()
        edge=np.zeros(len(t['edge_faces']));mask=t['cohesive_layer']==0
        np.maximum.at(edge,t['cohesive_edge'][mask],damage[mask])
        outer,normals=self.asset['binding'].evaluate(q[t['outer_faces']].reshape(-1,3),edge>=1.-1e-6)
        inner=q[t['inner_faces']].reshape(-1,3);faces=np.arange(len(inner)).reshape(-1,3)
        # Actual volume side faces become visible after failure. This is a
        # fixed-capacity display approximation for partially failed faces.
        quads=t['quad_faces'];failed=damage.reshape(-1,4).max(1)>=1.-1e-6
        walls=q[quads[:,[0,1,2,0,2,3,4,6,5,4,7,6]]].copy()
        walls[~failed]=walls[~failed,:1];walls=walls.reshape(-1,3)
        return outer,normals,inner,surface_normals(inner,faces),walls

    def _register_bowl_lychees(self, frontend, albedo):
        a = self.asset
        faces = a['render_faces']
        # Index the scan by position and UV together to keep its texture seams.
        corners = np.column_stack((faces.ravel(), a['uv']))
        uv_vertices, indices = np.unique(corners, axis=0, return_inverse=True)
        scan_indices = uv_vertices[:, 0].astype(int)
        triangles = indices.reshape(-1, 3)
        points, normals, batch_faces = [], [], []
        for index, name in enumerate(BOWL_LYCHEES):
            original, _ = self.scene.mesh(name)
            original = self.scene.transform(name, original, 0.)
            yaw = Rotation.from_euler('z', 60. * index, degrees=True)
            scan = yaw.apply(a['render_vertices'] - a['center'])
            normalized = (scan - scan.min(axis=0)) / np.ptp(scan, axis=0)
            fitted = original.min(axis=0) + normalized * np.ptp(original, axis=0)
            points.append(fitted[scan_indices])
            normals.append(surface_normals(fitted, faces)[scan_indices])
            batch_faces.append(triangles + index * len(uv_vertices))
        frontend.add_mesh('bowl_lychees', np.concatenate(points), np.concatenate(batch_faces),
                          color=(.65, .20, .16), solid=True, normals=np.concatenate(normals),
                          texcoords=np.tile(uv_vertices[:, 1:], (len(BOWL_LYCHEES), 1)),
                          albedo_texture=albedo)
        frontend.update_pose('bowl_lychees', np.zeros(3), np.array([0., 0., 0., 1.]))
        frontend.set_source_metadata('bowl_lychees', {
            'pbr': a['material'],
            'source': a['provenance'],
            'replaces': list(BOWL_LYCHEES),
            'visual_only': True,
        })

    def register(self,frontend):
        self.scene.register(frontend,exclude=('ke','ke.001',*BOWL_LYCHEES));a=self.asset
        with Image.open(a['material']['texture']) as texture:
            albedo=np.array(texture.convert('RGB'))
        self._register_bowl_lychees(frontend, albedo)
        outer,normals,inner,inner_normals,walls=self._surface()
        faces=np.arange(len(outer)).reshape(-1,3);self.inner_faces=np.arange(len(inner)).reshape(-1,3);self.wall_faces=np.arange(len(walls)).reshape(-1,3)
        frontend.add_deformable_mesh('layered_rind_outer',outer,faces,color=(1.,1.,1.),solid=True,normals=normals,
            texcoords=a['uv'],albedo_texture=albedo)
        frontend.set_source_metadata('layered_rind_outer',{'pbr':a['material'],'source':a['provenance'],
            'render_binding':'original UV; physical face-local transport; failed outer connections split'})
        frontend.add_deformable_mesh('layered_rind_inner',inner,self.inner_faces,color=(.74,.65,.58),solid=True,normals=inner_normals)
        frontend.add_deformable_mesh('layered_rind_walls',walls,self.wall_faces,color=(.69,.56,.46),solid=True,normals=surface_normals(walls,self.wall_faces))
        flesh=a['center']+.97*(a['positions'][-1]-a['center'])
        frontend.add_mesh('layered_flesh',flesh,a['faces'],color=(.91,.88,.78),solid=True,normals=surface_normals(flesh,a['faces']))
        frontend.set_source_metadata('layered_flesh',{'pbr':{'color':[.91,.88,.78,1.],'roughness':.5},'geometry':'closed fixed effective substrate, not volumetric flesh'})
        camera=self.scene.meta['camera'];width,height=camera['resolution'];focal=camera['lens']*width/camera['horizontal_aperture']
        frontend.add_camera('layered_closeup',width=width,height=height,intrinsic_matrix=np.array([[focal,0,width/2],[0,focal,height/2],[0,0,1]]),
            horizontal_aperture=camera['horizontal_aperture'],vertical_aperture=camera['horizontal_aperture']*height/width,
            focal_length=camera['lens'],clipping_range_m=(.001,100),pose_convention='opengl')

    def snapshot(self,frontend,t):
        self.scene.snapshot(frontend,t);outer,normals,inner,inner_normals,walls=self._surface()
        frontend.update_mesh('layered_rind_outer',outer,normals=normals);frontend.update_mesh('layered_rind_inner',inner,normals=inner_normals)
        frontend.update_mesh('layered_rind_walls',walls,normals=surface_normals(walls,self.wall_faces))
        pose=self.scene.pose('ke',t)
        for name in ('layered_rind_outer','layered_rind_inner','layered_rind_walls','layered_flesh'):frontend.update_pose(name,*pose)
        camera=self.scene.arrays['camera'][0];rotation=camera[:3,:3];p,q=pose;center=Rotation.from_quat(q).apply(self.asset['center'])+p
        frontend.update_camera_pose('layered_closeup',center+rotation[:,2]*self.parameters['closeup_distance_m'],Rotation.from_matrix(rotation).as_quat())
        frontend.update_scalar('layered_rind/failed_points',float(np.sum(self.solver.damage.numpy()>=1.-1e-6)))

    def verify(self):
        r=self.solver.reading()
        r.update(last_substep_residual_l2_n=r['residual_l2_n'],substeps=self.last_substeps,internal_dt_s=self.solver.dt)
        r['residual_l2_n']=float(np.sqrt(self.solver.macro_residual_squared.numpy()[0]))
        counts=self.solver.run_step_counts.numpy()
        r.update(maximum_run_residual_l2_n=float(np.sqrt(self.solver.run_residual_squared.numpy()[0])),
            minimum_run_jacobian=float(self.solver.run_minimum_jacobian.numpy()[0]),
            internal_steps_completed=int(counts[0]),internal_steps_above_residual_target=int(counts[1]),
            maximum_run_sample_penetration_m=(-self.solver.run_penetration.numpy()).tolist())
        if not r['finite'] or r['error_code']!=0 or r['minimum_jacobian']<=0:raise RuntimeError('invalid layered source-scene solve')
        r.update(model='scanned layered FEM in original robot scene',pad_ids=self.pad_ids,initial_pad_gap_m=self.initial_pad_gap,
            proxy_calibration_m=self.proxy_calibration,geometry=self.asset['geometry_diagnostics'],shape_fit=self.asset['shape_fit'],
            fitted_axis_scale=self.asset['axis_scale'],original_uv_preserved=True,calibrated_lychee=False,task_completion_claim=False,
            simplifications=['prescribed robot and effective fruit support; inertial world state preserved by GPU frame transport','effective fixed flesh support',
                'four compliant sphere pads; bounded sticky grip, not Coulomb friction','coarse mechanical mesh with high-resolution visual transport',
                'sampled column-boundary and closed static mesh contact; exact edge/edge CCD absent' if self.solver.contact is not None else 'collision disabled'])
        r.update(free_force_residual_target_n=.001,
            force_balance_resolved_at_checkpoint=bool(r['residual_l2_n']<=.001 and r['failed_searches']==0),
            force_balance_resolved_for_run=bool(counts[0]>0 and counts[1]==0 and r['failed_searches']==0),
            quantitative_force_claim=False)
        return r


def build(cfg):
    task=LayeredSceneLychee(cfg)
    return DemoSetup(dt=task.dt,duration=float(cfg['sim']['duration']),every=cfg['render']['every'],step=task.step,
        register=task.register,snapshot=task.snapshot,verify=task.verify,runtime_backend=_SceneBackend(task))


class _SceneBackend:
    def __init__(self,task):self.task=task;self.dt=task.dt
    def step(self):self.task.step(self.task.time,{})
    def __getattr__(self,name):return getattr(self.task.solver,name)
