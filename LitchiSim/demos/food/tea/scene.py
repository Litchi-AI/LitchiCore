"""Newton VBD cloth bag and emitted flexible tea-leaf membranes."""
from pathlib import Path
import hashlib
import json
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.spatial import cKDTree
import warp as wp
from litchisim.assets.portable_scene import PortableScene,surface_normals
from litchisim.engine.backend.custom.strain import EdgeStrainLimiter
from litchisim.engine.backend.custom.device import cuda_device
from litchisim.engine.frontend import HeadlessFrontend
from .gpu import DeviceTea
from .liner import center_rig, liner, register_liner

ROOT=Path(__file__).resolve().parents[3]


class TeaTask:
    def __init__(self,cfg):
        import newton
        self.cfg=cfg;self.time=0.;self.dt=float(cfg['sim']['dt'])
        self.scene=PortableScene(ROOT/'data/runtime/tea/scene.npz')
        with np.load(ROOT/'data/runtime/tea/physics.npz',allow_pickle=False) as data:self.cup={k:data[k].copy() for k in data.files}
        pot,faces=self.scene.mesh('Kitchen_1 _005');metadata=json.loads(self.cup['metadata'].tobytes())
        if hashlib.sha256(pot.tobytes()+faces.tobytes()).hexdigest()!=metadata['geometry_sha256']:raise ValueError('tea cavity profile does not match source geometry')
        scale=float(cfg['scene_scale'])
        if not np.isfinite(scale) or scale<=0:raise ValueError('tea scene scale must be positive and finite')
        # Resize the complete workcell together: actors, cameras, collisions,
        # emission and display bindings retain the same metric relationship.
        for key,value in self.scene.arrays.items():
            if key.endswith(('_vertices','_offset_coefficients')) or key in {'tea_birth_positions_m','tea_birth_velocities_m_s'}:value*=scale
            elif key in {'transforms','controls','camera'} and value.size:value[..., :3,3]*=scale
        for key in self.cup:
            if key!='metadata':self.cup[key]*=scale
        timing=cfg['timeline'];self.source_start=float(timing['source_start_s']);self.source_end=float(timing['source_end_s'])
        self.pour_start=float(timing['pour_start_s']);self.pour_end=float(timing['pour_end_s']);self.pour_scale=float(timing['pour_time_scale'])
        self.birth_times=self.scene.arrays['tea_birth_times_s'].copy()
        self.birth_times-=self.source_start
        self.birth_times+=np.clip(self.scene.arrays['tea_birth_times_s']-self.pour_start,0,self.pour_end-self.pour_start)*(self.pour_scale-1)
        center_rig(self.scene)
        self.top = self.scene.pose('Kitchen_1 _005', self.source_start)[0].copy()
        self.top[:2] += self.cup['cavity_center_xy']
        self.top[2] += self.cup['cavity_heights'][-1]
        self.rest, self.faces, cuff, self.tex, self.lip, self.ring = liner(self.scene, self.top, scale/.25)
        self.grasp_object = cfg['grip']['object']
        hand=self.scene.transform(self.grasp_object,self.scene.mesh(self.grasp_object)[0],self.source_start)
        distances,_=cKDTree(hand).query(self.rest[cuff]);order=np.argsort(distances)[:int(cfg['grip']['vertex_count'])]
        if distances[order].max()>cfg['grip']['maximum_capture_gap_m']:raise ValueError('tea cloth grasp is outside the actual hand')
        self.pin_ids=cuff[order];p,q=self.scene.pose(self.grasp_object,self.source_start)
        self.pin_local=Rotation.from_quat(q).inv().apply(self.rest[self.pin_ids]-p)
        self.max_pin_error=0.;self.max_cloth_speed=0.
        self.emitted=0;self.max_contacts=0;self.max_stretch=1.;self.max_leaf_stretch=1.;self.max_leaf_speed=0.
        self.max_emission_delay=0.;self.minimum_spawn_separation=np.inf;self.released=False
        self.leaf_v=self.scene.arrays['tea_leaf_vertices'].astype(np.float32)
        self.leaf_f=self.scene.arrays['tea_leaf_faces']
        lo=self.leaf_v.min(0);hi=self.leaf_v.max(0)
        self.leaf_quad=np.array([[lo[0],lo[1],0],[hi[0],lo[1],0],[hi[0],hi[1],0],[lo[0],hi[1],0]],np.float32)
        self.quad_faces=np.array([[0,1,2],[0,2,3]],np.int32)
        uv=(self.leaf_v[:,:2]-lo[:2])/(hi[:2]-lo[:2]);u,v=uv.T
        self.leaf_weights=np.stack([(1-u)*(1-v),u*(1-v),u*v,(1-u)*v],axis=1)
        self.leaf_depth=(self.leaf_v[:,2]-(lo[2]+hi[2])/2)/(hi[2]-lo[2])*cfg['leaves']['display_thickness_m']
        self.leaf_edges=np.array([[0,1],[1,2],[2,3],[3,0],[0,2]])
        self.leaf_edge_lengths=np.linalg.norm(self.leaf_quad[self.leaf_edges[:,0]]-self.leaf_quad[self.leaf_edges[:,1]],axis=1)
        builder=newton.ModelBuilder();builder.gravity=(0,0,-9.81)
        builder.soft_contact_ke=float(cfg['collision']['particle_contact_stiffness_N_m'])
        builder.soft_contact_kd=float(cfg['collision']['particle_contact_damping_N_s_m'])
        def add_surface(vertices,faces,material):
            builder.add_cloth_mesh(pos=wp.vec3(0,0,0),rot=wp.quat_identity(),scale=1.,vel=wp.vec3(0,0,0),
                vertices=vertices.tolist(),indices=faces.ravel().tolist(),density=material['area_density_kg_m2'],
                tri_ke=material['stretch_stiffness'],tri_ka=material['stretch_stiffness'],tri_kd=material['triangle_damping'],
                edge_ke=material['bending_stiffness'],edge_kd=material['bending_damping'],particle_radius=material['radius_m'],validate_mesh=False)
        add_surface(self.rest,self.faces,cfg['cloth'])
        # Folded and stitched panels have a turned cuff at rest.
        self.cloth_mass=float(sum(builder.particle_mass))
        leaf_ids=[]
        for position in self.scene.arrays['tea_birth_positions_m']:
            first=len(builder.particle_q);add_surface(self.leaf_quad+position,self.quad_faces,cfg['leaves'])
            leaf_ids.append(np.arange(first,first+4,dtype=np.int32))
        self.leaf_ids=np.asarray(leaf_ids);self.leaf_mass=np.asarray(builder.particle_mass)[self.leaf_ids].copy()
        self.pin_mass=np.asarray(builder.particle_mass)[self.pin_ids].copy()
        self.boundaries={}
        for name in cfg['collision']['meshes']:
            vertices,faces=self.scene.mesh(name)
            mesh=newton.Mesh(vertices.astype(np.float32),faces.ravel().astype(np.int32),compute_inertia=False,is_solid=True)
            band=cfg['collision']['sdf_band_m']
            mesh.build_sdf(max_resolution=int(cfg['collision']['sdf_resolution']),margin=band,narrow_band_range=(-band,band),cache_dir=cfg['collision']['cache_dir'])
            position,orientation=self.scene.pose(name,self.source_start)
            body=builder.add_body(xform=wp.transform(wp.vec3(*position),wp.quat(*orientation)),is_kinematic=True,label=name)
            material=newton.ModelBuilder.ShapeConfig(density=1000.,ke=50000.,kd=100.,mu=.65,gap=cfg['collision']['shape_gap_m'],has_particle_collision=True)
            material.configure_sdf(force_sdf=True);builder.add_shape_mesh(body=body,mesh=mesh,cfg=material,label=name)
            self.boundaries[name]=body
        # Color the complete fixed topology before freezing future leaves.
        builder.color()
        for index in np.r_[self.pin_ids,self.leaf_ids.ravel()]:builder.particle_mass[int(index)]=0.
        self.all_rest=np.asarray(builder.particle_q,dtype=np.float32);self.all_faces=np.asarray(builder.tri_indices,dtype=np.int32).reshape(-1,3)
        self.num_envs = n = cfg["sim"].get("num_envs", 1)
        if type(n) is not int or n < 1:
            raise ValueError("positive integer world count required")
        self.stride = builder.particle_count
        # Preserve all candidates. Materialize only active contacts, checking
        # each substep for overflow, including steps replayed in CUDA graphs.
        self.vertex_slots, self.edge_slots = 32, 64
        # The loaded strainer can exceed 11k simultaneous contacts per
        # world, well after the opening frames. Keep a per-world budget
        # in the shared surface pool and check every native substep.
        surface_budget = 16384 * n
        slots = 2*n*max(self.vertex_slots*self.stride, self.edge_slots*builder.edge_count)
        if max(slots, surface_budget) > np.iinfo(np.int32).max:
            raise ValueError(f"{n} tea worlds require {slots} int32 self-contact entries, beyond signed indexing")
        if n > 1:
            batch = newton.ModelBuilder()
            batch.replicate(builder, n)
            builder = batch
        self.model=builder.finalize()
        self.body_com=self.model.body_com.numpy()
        # Rest strain matrices were built at the birth geometry. Parking only
        # initial positions keeps inactive sheets outside the workcell and
        # separates their rest-contact exclusion neighborhoods.
        positions=self.model.particle_q.numpy()
        parking=np.column_stack((2+np.arange(len(self.leaf_ids))*.1,np.full(len(self.leaf_ids),5.),np.full(len(self.leaf_ids),1.)))
        for world in range(self.num_envs):
            positions[world*self.stride+self.leaf_ids]=self.leaf_quad[None,:,:]+parking[:,None,:]
        self.model.particle_q.assign(positions)
        self.solver=newton.solvers.SolverVBD(self.model,iterations=int(cfg['sim']['iterations']),
            particle_vertex_contact_buffer_size=self.vertex_slots,particle_edge_contact_buffer_size=self.edge_slots,
            particle_enable_self_contact=True,particle_self_contact_margin=cfg['collision']['self_contact_margin_m'],
            particle_self_contact_gap=cfg['collision']['self_contact_gap_m'],particle_rest_shape_contact_exclusion_radius=cfg['collision']['rest_exclusion_m'],
            rigid_compliant_alm=True,rigid_body_contact_buffer_size=64,rigid_body_particle_contact_buffer_size=8192)
        self.state_0=self.model.state();self.state_1=self.model.state();self.control=self.model.control()
        self.pipeline=newton.CollisionPipeline(self.model,broad_phase='explicit',
            shape_pairs_filtered=wp.empty(0,dtype=wp.vec2i,device=self.model.device),rigid_contact_max=0,
            soft_contact_max=surface_budget if n > 1 else None,
            enable_rigid_soft_full_surface_contact=True,soft_contact_gap=cfg['collision']['soft_contact_gap_m'])
        self.contacts=self.pipeline.contacts()
        self.edges=np.unique(np.sort(np.concatenate([self.faces[:,[0,1]],self.faces[:,[1,2]],self.faces[:,[2,0]]]),axis=1),axis=0)
        self.edge_lengths=np.linalg.norm(self.rest[self.edges[:,0]]-self.rest[self.edges[:,1]],axis=1)
        self.strain_limiter=EdgeStrainLimiter(self.all_rest,self.all_faces,self.pin_ids,max_ratio=cfg['cloth']['maximum_edge_stretch'],iterations=40)
        self._capture_warmed=False;self._step_graph=None
        if cfg['sim']['substeps']%2:raise ValueError('paired integration requires even substeps')

        self.gpu = DeviceTea(self)

    def _integrate_pair(self):
        for _ in range(2):
            self.state_0.clear_forces();self.pipeline.collide(self.state_0,self.contacts)
            self.solver.step(self.state_0,self.state_1,self.control,self.contacts,self.dt/self.cfg['sim']['substeps'])
            self.gpu.audit(self)
            self.state_0,self.state_1=self.state_1,self.state_0

    def _integrate(self):
        for _ in range(int(self.cfg['sim']['substeps'])//2):
            if not self.cfg['sim'].get('cuda_graphs',True) or not self.model.device.is_cuda:self._integrate_pair()
            elif not self._capture_warmed:self._integrate_pair();self._capture_warmed=True
            else:
                if self._step_graph is None:
                    with wp.ScopedCapture(device=self.model.device) as capture:self._integrate_pair()
                    self._step_graph=capture.graph
                wp.capture_launch(self._step_graph)

    def leaf_positions(self, world=0):
        self.gpu.observe(self, world)
        points=self.state_0.particle_q[world*self.stride:(world+1)*self.stride].numpy()[self.leaf_ids[:self.emitted]]
        return self._centers(points)

    def _centers(self, points):
        weights=self.leaf_mass[:self.emitted]/self.leaf_mass[:self.emitted].sum(1,keepdims=True)
        return np.sum(points*weights[:,:,None],axis=1)

    def source_time(self,time_s):
        time_s+=self.source_start
        if time_s<=self.pour_start:return min(time_s,self.source_end)
        end=self.pour_start+(self.pour_end-self.pour_start)*self.pour_scale
        if time_s<=end:return min(self.pour_start+(time_s-self.pour_start)/self.pour_scale,self.source_end)
        return min(time_s-(self.pour_end-self.pour_start)*(self.pour_scale-1),self.source_end)

    def reset(self):
        with wp.ScopedDevice(self.model.device):
            self.gpu.reset(self)

    def step(self,t,inputs):
        self.gpu.step(self, inputs)

    def register(self,frontend):
        self.scene.register(frontend, exclude=('模拟',))
        register_liner(self, frontend)
        for i in range(len(self.leaf_ids)):frontend.add_deformable_mesh(f'tea_{i}',self.leaf_v,self.leaf_f,color=(.18,.12,.035),solid=True)

    def snapshot(self,frontend,t):
        if isinstance(frontend, HeadlessFrontend):
            return
        self.gpu.observe(self)
        q=self.state_0.particle_q[:self.stride].numpy();self.scene.snapshot(frontend, self.source_time(t))
        cloth = q[:len(self.rest)]
        ids = self.faces.ravel()
        frontend.update_mesh('cotton_filter', cloth[ids], normals=surface_normals(cloth,self.faces)[ids])
        frontend.update_pose('cotton_filter', np.zeros(3), np.array([0., 0., 0., 1.]))
        corners=q[self.leaf_ids];normal=np.cross(corners[:,1]-corners[:,0],corners[:,3]-corners[:,0]);normal/=np.maximum(np.linalg.norm(normal,axis=1,keepdims=True),1e-12)
        vertices=np.einsum('vc,ncd->nvd',self.leaf_weights,corners)+normal[:,None,:]*self.leaf_depth[None,:,None]
        for i,points in enumerate(vertices):
            frontend.update_mesh(f'tea_{i}',points,normals=surface_normals(points,self.leaf_f));frontend.update_pose(f'tea_{i}',np.zeros(3),np.array([0.,0.,0.,1.]))
        frontend.update_scalar('tea/emitted',self.emitted)

    def verify(self):
        q = self.state_0.particle_q.numpy().reshape(self.num_envs, self.stride, 3)
        return self.verify_batch(self.gpu.diagnostic_rows(), q)

    def verify_batch(self, rows, q):
        self.results = []
        self.failures = {}
        usage = self.gpu.capacity(self)
        for world in range(len(q)):
            try:
                self.gpu.observe(self, world, rows=rows)
                self.results.append(self._verify(q[world]))
            except RuntimeError as exc:
                self.failures[world] = str(exc)
        if self.failures:
            raise RuntimeError(f"failed {len(self.failures)} tea worlds, first failure {next(iter(self.failures.items()))}")
        self.gpu.observe(self, rows=rows)
        return dict(self.results[0], contact_storage=usage)

    def _verify(self, q):
        positions=self._centers(q[self.leaf_ids[:self.emitted]])
        p,rotation=self.scene.pose('Kitchen_1 _005',self.source_time(self.time))
        profile=self.cup;heights=profile['cavity_heights'];radii=profile['cavity_radii']
        def contained(points,padding):
            if not len(points):return np.zeros(0,dtype=bool)
            local=Rotation.from_quat(rotation).inv().apply(points-p);radius=np.linalg.norm(local[:,:2]-profile['cavity_center_xy'],axis=1)
            inside=local[:,2]>=float(profile['floor_position'][2]+profile['floor_half_height'])-padding
            inside&=local[:,2]<=heights[-1]+padding;inside&=radius<=np.interp(local[:,2],heights,radii)+padding
            return inside
        complete=self.source_time(self.time)>=self.source_end-self.dt/2
        result=dict(physics='Newton SolverVBD cloth and tea-leaf membranes',time_s=self.time,source_time_s=self.source_time(self.time),complete=complete,finite=bool(np.isfinite(q).all()),emitted=self.emitted,
            max_leaf_speed_m_s=self.max_leaf_speed,max_emission_delay_s=self.max_emission_delay,
            max_cloth_speed_m_s=self.max_cloth_speed,grip_vertex_count=len(self.pin_ids),max_grip_error_m=self.max_pin_error,cloth_mass_kg=self.cloth_mass,
            minimum_spawn_separation_m=float(self.minimum_spawn_separation) if np.isfinite(self.minimum_spawn_separation) else None,
            retained_fraction=float(contained(positions,self.cfg['leaves']['radius_m']).mean()) if self.emitted else None,
            cloth_retained_fraction=float(contained(q[:len(self.rest)],self.cfg['cloth']['radius_m']).mean()),
            max_edge_stretch_ratio=self.max_stretch,max_leaf_edge_stretch_ratio=self.max_leaf_stretch,max_rigid_soft_contacts=self.max_contacts,
            total_leaf_mass_kg=float(self.leaf_mass.sum()),cloth_centroid_displacement_m=float(np.linalg.norm(q[:len(self.rest)].mean(0)-self.rest.mean(0))),source_sha256=self.scene.meta['source']['sha256'])
        hem = q[self.lip + 5*self.ring:self.lip + 6*self.ring] - self.top
        radii_m = np.linalg.norm(hem[:, :2], axis=1)
        result.update(hem_outside_fraction=float((radii_m > .118 * self.cfg['scene_scale']/.25).mean()),
                      hem_drop_range_m=[float(-hem[:,2].max()), float(-hem[:,2].min())],
                      grip_released=bool(self.released))
        if complete and (result['hem_outside_fraction'] < .95 or not self.released):
            raise RuntimeError(f"strainer slipped off the rim or remained held: {result}")
        if not result['finite'] or max(self.max_stretch,self.max_leaf_stretch)>2 or self.max_pin_error>1e-5:raise RuntimeError(f'invalid native tea state: {result}')
        if complete and (self.emitted!=500 or result['retained_fraction']<.9 or result['cloth_retained_fraction']<.8 or self.max_contacts==0):raise RuntimeError(f'tea task did not complete: {result}')
        return result


def build(cfg):
    from litchisim.engine.runner import DemoSetup
    with wp.ScopedDevice(cuda_device(cfg['sim'].get('device',cfg.get('device','cuda:0')))):
        task=TeaTask(cfg)
    return DemoSetup(dt=task.dt,duration=float(cfg['sim']['duration']),every=cfg['render']['every'],step=task.step,register=task.register,snapshot=task.snapshot,verify=task.verify,runtime_backend=task)
