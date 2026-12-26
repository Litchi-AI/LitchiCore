"""Dry articulated-contact preflight for the supplied dual FR3/O30i assembly.

This is deliberately separate from the historical kinematic thermal diagnostic.
Only joints have actuators; cups and the imager are free rigid bodies. It is not
an MPM coupling implementation or a validated grasp/pouring policy.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path

import newton
import numpy as np
from scipy.spatial.transform import Rotation
import trimesh
import warp as wp

from litchisim.engine.backend import host_mjcf as mjcf
from litchisim.engine.backend.newton_mjcf import read_state
from .robot import BartenderRobot, _origin


DEFAULT_CONFIG = {
    "dt_s": 1.0 / 240.0,
    "arm_kp": 400.0, "arm_kd": 40.0,
    "hand_kp": 3.0, "hand_kd": 0.1,
    "friction": 0.6,
    "cup": {"bottom_radius_m": 0.027, "top_radius_m": 0.040,
            "height_m": 0.160, "wall_m": 0.001, "mass_kg": 0.18,
            "segments": 48},
    "source_position_m": [0.53, 0.12, 0.05],
    "receiver_position_m": [0.53, -0.04, 0.005],
    "receiver_cup": {"mass_kg": 0.18, "friction": 0.6, "yaw_rad": 0.0},
    "camera_position_m": [0.40, -0.27, 0.025],
    "camera_mass_kg": 0.35,
    "table_top_m": 0.0,
}


def _wp_pose(matrix):
    return wp.transform(np.asarray(matrix[:3, 3], np.float32),
                        Rotation.from_matrix(matrix[:3, :3]).as_quat().astype(np.float32))


def _mesh_inertia(mesh, mass):
    """Provisional solid-hull inertia, scaled to the supplied USD mass."""
    hull = mesh.convex_hull
    return np.asarray(hull.moment_inertia) * (float(mass) / hull.mass)


def _hand_inertia(tree, name):
    element = next(link for link in tree.xml.findall('link') if link.get('name') == name)
    inertial = element.find('inertial')
    if inertial is None:
        raise ValueError(f'Supplied hand link lacks inertia: {name}')
    mass = float(inertial.find('mass').get('value'))
    origin = _origin(inertial.find('origin'))
    a = inertial.find('inertia').attrib
    inertia = np.array([[float(a['ixx']), float(a['ixy']), float(a['ixz'])],
                        [float(a['ixy']), float(a['iyy']), float(a['iyz'])],
                        [float(a['ixz']), float(a['iyz']), float(a['izz'])]])
    return mass, origin[:3, 3], origin[:3, :3] @ inertia @ origin[:3, :3].T


class ContactPreflight:
    """One native rigid scene; IK computes targets, never overwrites step state."""

    def __init__(self, asset_root, device='cuda:0', dt=None, config=None, collider_cache=None):
        from pxr import Usd, UsdPhysics
        if not wp.get_device(device).is_cuda:
            raise ValueError('This preflight requires a CUDA device for Newton')
        self.config = deepcopy(DEFAULT_CONFIG if config is None else config)
        self.dt = float(self.config['dt_s'] if dt is None else dt)
        if not np.isfinite(self.dt) or self.dt <= 0:
            raise ValueError('dt must be finite and positive')
        self.time_s = 0.0
        self.robot = BartenderRobot(asset_root)
        for side, q in self.config.get('initial_arm_q', {}).items():
            self.robot.set_arm_q(side, q)
        for side, q in self.config.get('initial_hand_q', {}).items():
            self.robot.set_hand_q(side, q)
        self.collider_overrides = {}
        if collider_cache is not None:
            from .collision_geometry import load_collider_cache
            originals = {m.name: (m.vertices, m.indices) for m in self.robot._meshes}
            self.collider_overrides = load_collider_cache(collider_cache, originals)
        self.visuals = []
        self.bodies = {}
        self.scalar_joints = {}
        self.passive_joint_names = []
        self.arm_indices, self.hand_indices = {}, {}
        self.joint_limits, self.velocity_limits = {}, {}
        self.provenance = {'arm_inertia': 'supplied USD mass/COM; solid visual-hull inertia estimate',
                           'hand_inertia': 'supplied URDF inertial tensors',
                           'robot_colliders': 'full source-vertex convex hulls or reviewed convex parts; no 64-vertex compiler reduction; requires contact/penetration validation',
                           'cup_and_camera': 'video-informed shape classes; dimensions, masses, friction and drives are unmeasured priors',
                           'hand_hardware_mapping': 'unverified; 20 model coordinates per side; URDF zero-effort ring_mcp_roll is passive here, not given an invented motor',
                           'liquid': 'absent: dry mechanics preflight only'}
        if collider_cache is not None:
            import hashlib
            self.provenance['collision_cache'] = {
                'path': str(Path(collider_cache).resolve()),
                'sha256': hashlib.sha256(Path(collider_cache).read_bytes()).hexdigest(),
                'replaced_visual_names': sorted(self.collider_overrides),
                'semantics': 'source-bound convex parts; original visuals and all contact filters unchanged',
            }
        b = newton.ModelBuilder()
        newton.solvers.SolverMuJoCo.register_custom_attributes(b)
        self.shape_cfg = newton.ModelBuilder.ShapeConfig(density=0.0, mu=self.config['friction'],
                                                        margin=0.0, gap=0.0)
        stage = Usd.Stage.Open(str(Path(asset_root) / 'work_scene/bartending_dual_o30i_reference.usda'))
        mesh_map = {(m.side, m.hand, m.link): m for m in self.robot._meshes if m.side}
        for side in ('left', 'right'):
            first = b.joint_count
            for hand, tree in ((False, self.robot.arm), (True, self.robot.hands[side])):
                poses = self.robot._hand_poses[side] if hand else self.robot._arm_poses[side]
                for name in tree.links:
                    visual = mesh_map.get((side, hand, name))
                    mesh = (trimesh.Trimesh(visual.vertices, visual.indices, process=False)
                            if visual is not None else None)
                    if hand:
                        mass, com, inertia = _hand_inertia(tree, name)
                    else:
                        api = UsdPhysics.MassAPI(stage.GetPrimAtPath(f'/World/{side}_fr3/fr3/{name}'))
                        mass = float(api.GetMassAttr().Get() or 0.0) if api else 0.0
                        com = np.array(api.GetCenterOfMassAttr().Get()) if api and mass else np.zeros(3)
                        inertia = _mesh_inertia(mesh, mass) if mass and mesh is not None else np.zeros((3, 3))
                    body = b.add_link(xform=_wp_pose(poses[name]), mass=mass, com=com,
                                      inertia=inertia, lock_inertia=True,
                                      label=f'{side}/{"hand" if hand else "arm"}/{name}')
                    self.bodies[(side, hand, name)] = body
                    if mesh is not None:
                        parts = self.collider_overrides.get(visual.name, [(visual.vertices, visual.indices)])
                        for part, (vertices, faces) in enumerate(parts):
                            b.add_shape_mesh(body, mesh=newton.Mesh(vertices, faces.flatten(), maxhullvert=len(vertices)),
                                             cfg=self.shape_cfg, label=f'{visual.name}/collision_{part}')
                        self.visuals.append((visual.name, body, mesh, visual.color))
                root = self.bodies[(side, hand, tree.root)]
                if hand:
                    b.add_joint_fixed(self.bodies[(side, False, 'fr3_link8')], root,
                                      parent_xform=_wp_pose(self.robot._mount[side]), label=f'{side}/hand_mount')
                else:
                    b.add_joint_fixed(-1, root, parent_xform=_wp_pose(self.robot._base[side]), label=f'{side}/base_mount')
                ordered = []
                def visit(parent):
                    for joint in tree.joints:
                        if joint[0] == parent:
                            ordered.append(joint)
                            visit(joint[1])
                visit(tree.root)
                if len(ordered) != len(tree.joints):
                    raise ValueError('Disconnected supplied robot joint tree')
                indices = np.empty(len(tree.joint_names), dtype=int)
                for parent, child, origin, axis, index in ordered:
                    args = dict(parent=self.bodies[(side, hand, parent)], child=self.bodies[(side, hand, child)],
                                parent_xform=_wp_pose(origin))
                    if index is None:
                        b.add_joint_fixed(**args, label=f'{side}/{child}/fixed')
                        continue
                    name = tree.joint_names[index]
                    xml = next(j for j in tree.xml.findall('joint') if j.get('name') == name)
                    limits = xml.find('limit')
                    effort = float(limits.get('effort'))
                    active = effort > 0
                    if not active:
                        self.passive_joint_names.append(f'{side}/{name}')
                    j = b.add_joint_revolute(**args, axis=axis, label=f'{side}/{name}',
                        target_ke=self.config['hand_kp' if hand else 'arm_kp'] if active else 0.0,
                        target_kd=self.config['hand_kd' if hand else 'arm_kd'] if active else 0.0,
                        limit_lower=tree.lower[index], limit_upper=tree.upper[index],
                        effort_limit=effort if active else None,
                        velocity_limit=float(limits.get('velocity')) if active else None,
                        actuator_mode=newton.JointTargetMode.POSITION_VELOCITY if active else newton.JointTargetMode.NONE)
                    qindex = b.joint_q_start[j]
                    indices[index] = qindex
                    b.joint_q[qindex] = float(self.robot.hand_q(side)[index] if hand else self.robot.arm_q(side)[index])
                    self.scalar_joints[f'{side}/{name}'] = qindex
                    self.joint_limits[qindex] = (tree.lower[index], tree.upper[index])
                    self.velocity_limits[qindex] = float(limits.get('velocity'))
                (self.hand_indices if hand else self.arm_indices)[side] = indices
            b.add_articulation(list(range(first, b.joint_count)), label=f'{side}_fr3_o30i')
        for m in self.robot._meshes:
            if m.side is None:
                mesh = trimesh.Trimesh(m.vertices, m.indices, process=False)
                b.add_shape_mesh(-1, mesh=newton.Mesh(m.vertices, m.indices.flatten(), maxhullvert=len(m.vertices)), cfg=self.shape_cfg, label=m.name)
                self.visuals.append((m.name, -1, mesh, m.color))
        self.objects = {}
        for name, position in [('source_cup', self.config['source_position_m']),
                               ('receiver_cup', self.config['receiver_position_m'])]:
            self._add_cup(b, name, position)
        if self.config.get('include_handheld_camera', True):
            self._add_camera(b)
        table = trimesh.creation.box(extents=[1.10, 1.0, 0.04])
        table.apply_translation([0.40, 0.0, self.config['table_top_m'] - 0.02])
        self._add_mesh(b, 'table', -1, table, (0.40, 0.42, 0.44))
        with wp.ScopedDevice(device):
            self.model = b.finalize()
            self.model.set_gravity((0., 0., -9.81))
            self.solver = newton.solvers.SolverMuJoCo(self.model, use_mujoco_cpu=False,
                solver='newton', integrator='implicitfast', iterations=80, ls_iterations=30,
                nconmax=4096, njmax=8192, update_data_interval=1)
            self.state = self.model.state(); self.next_state = self.model.state(); self.control = self.model.control()
            newton.eval_fk(self.model, self.state.joint_q, self.state.joint_qd, self.state)
        self.targets = self.state.joint_q.numpy().copy()
        self.control.joint_target_q.assign(self.targets)
        self.drive_start = self.targets.copy()
        self.command_start_s = 0.0
        self.command_duration_s = self.dt
        self.initial_q = self.state.joint_q.numpy().copy()
        self.initial_body_q = self.state.body_q.numpy().copy()
        self.contacts_history = [self.contact_record()]
        self.command_history = []

    def _add_mesh(self, builder, name, body, mesh, color, *, shape_cfg=None):
        builder.add_shape_mesh(body, mesh=newton.Mesh(np.asarray(mesh.vertices, np.float32),
                               np.asarray(mesh.faces, np.int32).flatten(), maxhullvert=len(mesh.vertices)),
                               cfg=self.shape_cfg if shape_cfg is None else shape_cfg,
                               label=name)
        self.visuals.append((name, body, mesh, color))

    def _add_cup(self, b, name, position):
        c = deepcopy(self.config['cup'])
        yaw = 0.0
        friction = float(self.config['friction'])
        if name == 'receiver_cup':
            receiver = self.config.get('receiver_cup', {})
            if not isinstance(receiver, dict):
                raise ValueError('receiver_cup must be an object')
            c['mass_kg'] = receiver.get('mass_kg', c['mass_kg'])
            friction = float(receiver.get('friction', friction))
            yaw = float(receiver.get('yaw_rad', 0.0))
        mass = float(c['mass_kg'])
        if (not np.isfinite([mass, friction, yaw]).all() or mass <= 0.0
                or friction < 0.0):
            raise ValueError('cup mass/friction/yaw must be finite and physical')
        h=c['height_m']; r0=c['bottom_radius_m'];r1=c['top_radius_m'];w=c['wall_m']
        inertia=np.diag([mass*(3*r1*r1+h*h)/12]*2 + [mass*r1*r1])
        orientation = wp.quat(0.0, 0.0, np.sin(0.5*yaw), np.cos(0.5*yaw))
        body=b.add_body(xform=wp.transform(position, orientation), mass=mass,
                        com=[0,0,h/2], inertia=inertia, lock_inertia=True, label=name)
        self.objects[name]=body
        cup_shape_cfg = newton.ModelBuilder.ShapeConfig(
            density=0.0, mu=friction, margin=0.0, gap=0.0
        )
        # Convex wall wedges preserve the open cavity; a single convex cup hull would seal it.
        for i in range(c['segments']):
            a0=2*np.pi*i/c['segments'];a1=2*np.pi*(i+1)/c['segments']
            v=[[r*np.cos(a),r*np.sin(a),z] for z,r in [(0,r0-w),(0,r0),(h,r1-w),(h,r1)] for a in [a0,a1]]
            mesh=trimesh.convex.convex_hull(np.asarray(v))
            self._add_mesh(
                b, f'{name}/wall_{i:02d}', body, mesh, (0.62,0.65,0.67),
                shape_cfg=cup_shape_cfg,
            )
        mesh=trimesh.creation.cylinder(radius=r0, height=w, sections=c['segments'])
        mesh.apply_translation([0,0,w/2]);self._add_mesh(
            b, f'{name}/bottom', body, mesh, (0.62,0.65,0.67),
            shape_cfg=cup_shape_cfg,
        )

    def _add_camera(self,b):
        mass=self.config['camera_mass_kg']
        body=b.add_body(xform=wp.transform(self.config['camera_position_m'],wp.quat_identity()),mass=mass,
                        com=[0,0,0.09],inertia=np.diag([0.0015,0.0015,0.0004]),lock_inertia=True,label='thermal_camera')
        self.objects['thermal_camera']=body
        for name,size,pos,color in [('grip',[0.038,0.043,0.115],[0,0,0.0575],(0.10,0.10,0.11)),
             ('housing',[0.095,0.060,0.090],[0,-0.010,0.155],(0.16,0.17,0.18)),
             ('screen',[0.073,0.004,0.073],[0,-0.042,0.155],(0.025,0.035,0.045)),
             ('top_button',[0.052,0.025,0.008],[0,-0.014,0.204],(0.65,0.025,0.02))]:
            mesh=trimesh.creation.box(extents=size);mesh.apply_translation(pos)
            self._add_mesh(b,f'thermal_camera/{name}',body,mesh,color)

    def command(self, flange_targets, hand_targets, *, control_dt_s):
        """Atomic two-arm Cartesian IK + per-joint hand position targets.

        IK seeds use measured arm positions. The only mutation is drive targets;
        floating object coordinates and measured robot coordinates are untouched.
        """
        dt=float(control_dt_s)
        if not np.isfinite(dt) or dt<=0 or set(flange_targets)!={'left','right'} or set(hand_targets)!={'left','right'}:
            raise ValueError('Both arms/hands and positive control_dt_s are required')
        measured=self.state.joint_q.numpy()
        targets=self.targets.copy()
        for side in ('left','right'):
            ai=self.arm_indices[side];hi=self.hand_indices[side]
            seed=np.clip(measured[ai],self.robot.arm.lower,self.robot.arm.upper)
            ik=self.robot.solve_ik(side,flange_targets[side],np.eye(4),seed=seed,
                position_tolerance_m=0.001,rotation_tolerance_rad=0.01,
                joint_step_limit_rad=min(self.velocity_limits[i] for i in ai)*dt)
            if not ik.success:
                raise ValueError(f'{side} end-effector target is unreachable in this control interval')
            hand=self.robot.hands[side].validate_q(hand_targets[side])
            limits=np.array([self.velocity_limits[i] for i in hi])*dt
            if np.any(np.abs(hand-self.targets[hi])>limits+1e-8):
                raise ValueError(f'{side} hand target exceeds declared joint velocity limits')
            targets[ai]=ik.joint_positions;targets[hi]=hand
        drive_start = self.control.joint_target_q.numpy().copy()
        for index, speed in self.velocity_limits.items():
            if abs(targets[index] - drive_start[index]) > speed * dt + 1e-8:
                raise ValueError('Joint goal exceeds the drive target velocity limit')
        self.targets=targets
        self.drive_start=drive_start
        self.command_start_s=self.time_s
        self.command_duration_s=dt
        self.command_history.append({'time_s': self.time_s, 'control_dt_s': dt,
                                     'flange_targets': {s: np.asarray(t).tolist() for s,t in flange_targets.items()},
                                     'hand_targets': {s: np.asarray(t).tolist() for s,t in hand_targets.items()}})

    def contact_record(self):
        m, d = self.solver.mj_model, self.solver.mj_data
        rows = []
        for i, contact in enumerate(d.contact[:d.ncon]):
            wrench = np.zeros(6)
            mjcf.contact_force(m, d, i, wrench)
            rows.append({'body_names': [m.body(int(m.geom_bodyid[g])).name for g in contact.geom],
                         'distance_m': float(contact.dist), 'position_world_m': contact.pos.tolist(),
                         'frame': contact.frame.reshape(3,3).tolist(), 'wrench_contact_frame': wrench.tolist()})
        return {'state_time_s': self.time_s, 'solver_interval_start_s': max(0.0,self.time_s-self.dt),
                'timing': 'initial state at reset, otherwise contacts used by the preceding Newton step',
                'contacts': rows}

    def step(self):
        fraction = min(1.0, (self.time_s + self.dt - self.command_start_s) / self.command_duration_s)
        self.control.joint_target_q.assign(self.drive_start + fraction * (self.targets - self.drive_start))
        self.state.clear_forces()
        self.solver.step(self.state,self.next_state,self.control,None,self.dt)
        read_state(self.solver, self.solver.mj_data)
        self.state,self.next_state=self.next_state,self.state
        self.time_s+=self.dt
        self.contacts_history.append(self.contact_record())

    def record(self):
        return {'time_s':self.time_s,'joint_q':self.state.joint_q.numpy().copy(),
                'joint_qd':self.state.joint_qd.numpy().copy(),'body_q':self.state.body_q.numpy().copy(),
                'joint_target_q':self.control.joint_target_q.numpy().copy(),
                'joint_goal_q':self.targets.copy(),
                'native_raw_actuator_force':self.solver.mj_data.actuator_force.copy(),
                'native_applied_joint_force':self.solver.mj_data.qfrc_actuator.copy()}

    def register(self,frontend):
        for name,body,mesh,color in self.visuals:
            frontend.add_mesh(name,np.asarray(mesh.vertices,np.float32),np.asarray(mesh.faces,np.int32),color=color,solid=True)

    def snapshot(self,frontend,time_s=None):
        poses=self.state.body_q.numpy()
        for name,body,mesh,color in self.visuals:
            pose=np.array([0,0,0,0,0,0,1]) if body<0 else poses[body]
            frontend.update_pose(name,pose[:3],pose[3:])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--asset-root',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--steps',type=int,default=240)
    parser.add_argument('--device',default='cuda:0')
    parser.add_argument('--ovrtx-bundle',type=Path)
    parser.add_argument('--collider-cache',type=Path,help='Source-bound convex parts manifest; original visuals remain unchanged')
    parser.add_argument('--exercise-commands',action='store_true',help='Small end-effector and hand-joint drive probe; not a pouring controller')
    args=parser.parse_args()
    if args.steps<1:parser.error('--steps must be positive')
    args.out.mkdir(parents=True,exist_ok=False)
    scene=ContactPreflight(args.asset_root,device=args.device,collider_cache=args.collider_cache)
    frontend=None
    if args.ovrtx_bundle:
        from .render_contact_preflight import create_capture
        frontend=create_capture(args.ovrtx_bundle,fps=30);scene.register(frontend)
    if args.exercise_commands:
        flange={s:scene.robot.flange_pose(s) for s in ('left','right')}
        hands={s:scene.robot.hand_q(s) for s in ('left','right')}
        for side in ('left','right'):
            flange[side][:3,3]+=np.array([0.002,0.0,0.002])
            tree=scene.robot.hands[side]
            for k,name in enumerate(tree.joint_names):
                if f'{side}/{name}' not in scene.passive_joint_names:
                    hands[side][k]=np.clip(hands[side][k]+0.02,tree.lower[k],tree.upper[k])
        scene.command(flange,hands,control_dt_s=0.1)
    records=[]
    failure=None
    try:
        for i in range(args.steps+1):
            records.append(scene.record())
            if frontend is not None and (i%8==0 or i==args.steps):
                scene.snapshot(frontend);frontend.frame(scene.time_s)
            if i<args.steps:scene.step()
    except Exception as error:
        failure=error
    finally:
        if frontend is not None:
            try:
                frontend.close()
            except Exception as error:
                if failure is None:
                    failure=error
    arrays={key:np.stack([r[key] for r in records]) for key in records[0]}
    np.savez_compressed(args.out/'state.npz',**arrays)
    (args.out/'contacts.json').write_text(json.dumps(scene.contacts_history,allow_nan=False)+'\n')
    (args.out/'commands.json').write_text(json.dumps(scene.command_history,allow_nan=False)+'\n')
    contact_rows=[c for frame in scene.contacts_history for c in frame['contacts']]
    report={'scope':'dry native contact/actuation preflight; not grasp, MPM, RL or real alignment acceptance',
            'finite':all(np.isfinite(a).all() for a in arrays.values()),
            'requested_steps':args.steps,'recorded_states':len(records),'execution_complete':failure is None,
            'failure':None if failure is None else {'type':type(failure).__name__,'message':str(failure)},
            'duration_s':float(arrays['time_s'][-1]),'scalar_joint_names':list(scene.scalar_joints),
            'passive_joint_names':scene.passive_joint_names,
            'actuated_joint_names':[n for n in scene.scalar_joints if n not in scene.passive_joint_names],
            'command_count':len(scene.command_history),
            'actual_velocity_limit_enforced':False,
            'velocity_limit_scope':'Substep-interpolated drive target slew only; SolverMuJoCo does not enforce actual joint velocity limits',
            'contact_samples':len(contact_rows),
            'minimum_contact_distance_m':min((c['distance_m'] for c in contact_rows),default=None),
            'max_actual_joint_speed_rad_s':float(np.max(np.abs(arrays['joint_qd'][:,:54]))),
            'max_applied_joint_force_nm':float(np.max(np.abs(arrays['native_applied_joint_force'][1:])) if len(records)>1 else 0.0),
            'force_sampling':'initial row precedes control synchronization; post-step rows hold applied qfrc_actuator',
            'initial_max_penetration_m':max((-r['distance_m'] for r in scene.contacts_history[0]['contacts']),default=0.0),
            'objects':scene.objects,'config':scene.config,'provenance':scene.provenance,
            'object_displacement_m':{n:(arrays['body_q'][-1,b,:3]-arrays['body_q'][0,b,:3]).tolist() for n,b in scene.objects.items()},
            'physical_execution_eligibility':{'status':'diagnostic_only','reasons':['unvalidated contact grasps','no liquid load coupling','unmeasured model parameters']}}
    (args.out/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps(report,indent=2))
    if failure is not None:raise failure
    if not report['finite']:raise RuntimeError('Nonfinite native contact preflight')


if __name__=='__main__':main()
