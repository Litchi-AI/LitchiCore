"""Dry contact grasp runtime using the Newton-built model and Newton's CUDA solver.

Independent MjData instances share immutable geometry. No prescribed cup motion,
object attachment, force helper, fluid surrogate, or learned reset is inserted.
"""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import hashlib
from pathlib import Path
import numpy as np
import mujoco

from litchisim.engine.backend import host_mjcf as mjcf
from .contact_preflight import ContactPreflight
from .camera_rig import FixedCameraRig, SurfaceCameraObservation


class DryGraspRuntime:
    def __init__(self, config, num_envs):
        self.config = deepcopy(config)
        self.num_envs = int(num_envs)
        if self.num_envs < 1:
            raise ValueError('num_envs must be positive')
        physics = deepcopy(config['physics'])
        if physics.get('include_handheld_camera', True):
            raise ValueError('Fixed-camera grasp requires include_handheld_camera: false')
        self.scene = ContactPreflight(config['asset_root'], config=physics,
                                      collider_cache=config['collider_cache'])
        self.model = self.scene.solver.mj_model
        m = self.model
        m.opt.timestep = self.scene.dt
        # The current exported thin-wall scene loses valid geom pairs in
        # MuJoCo's midphase. Retain broadphase and exact narrowphase, avoiding
        # only that incorrect intermediate rejection (native regression).
        if config.get('disable_midphase', False):
            m.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_MIDPHASE)
        # Explicit task contact compliance, distinct from grasp assistance.
        # Preserve geometry, friction, actuation and effort limits.
        contact_time = config.get('contact_time_constant_s')
        if contact_time is not None:
            contact_time = float(contact_time)
            if not np.isfinite(contact_time) or contact_time < 2 * self.scene.dt:
                raise ValueError('contact_time_constant_s must be at least two physics steps')
            impedance = float(config.get('contact_impedance', .99))
            if not np.isfinite(impedance) or not .0001 <= impedance <= .9999:
                raise ValueError('contact_impedance must lie in [.0001,.9999]')
            m.geom_solref[:] = [contact_time, 1.0]
            m.geom_solimp[:, :2] = impedance
        self.control_dt_s = float(config.get('control_dt_s', 0.05))
        self.substeps = round(self.control_dt_s / self.scene.dt)
        if self.substeps < 1 or abs(self.substeps*self.scene.dt-self.control_dt_s) > 1e-9:
            raise ValueError('control_dt_s must contain complete physics steps')
        self.joint_names = list(self.scene.scalar_joints)
        self.joint_ids = np.array([m.joint(n.replace('/', '_')).id for n in self.joint_names])
        self.q_indices = m.jnt_qposadr[self.joint_ids]
        self.v_indices = m.jnt_dofadr[self.joint_ids]
        self.arm_joints = np.array([m.joint('left_'+n).id for n in self.scene.robot.arm.joint_names])
        self.arm_q = m.jnt_qposadr[self.arm_joints]
        self.arm_v = m.jnt_dofadr[self.arm_joints]
        self.hand_names = [n for n in self.scene.robot.hands['left'].joint_names
                           if 'left/'+n not in self.scene.passive_joint_names]
        self.hand_joints = np.array([m.joint('left_'+n).id for n in self.hand_names])
        self.hand_q = m.jnt_qposadr[self.hand_joints]
        self.hand_v = m.jnt_dofadr[self.hand_joints]
        self.action_size = 6 + len(self.hand_names)
        self.actuator_joint = m.actuator_trnid[:, 0].copy()
        if np.any(m.actuator_gear[:, 0] != 1) or np.any(m.actuator_trntype != mujoco.mjtTrn.mjTRN_JOINT):
            raise ValueError('Only native unit-gear joint drives are supported')
        self.position_actuator = m.actuator_biasprm[:, 1] != 0
        self.actuator_q = m.jnt_qposadr[self.actuator_joint]
        self.arm_actuator = self.position_actuator & np.isin(self.actuator_joint, self.arm_joints)
        self.gravity_compensation = bool(config.get('arm_gravity_compensation', False))
        self.arm_speed = np.array([self.scene.velocity_limits[self.scene.scalar_joints['left/'+n]]
                                   for n in self.scene.robot.arm.joint_names])
        self.hand_speed = np.array([self.scene.velocity_limits[self.scene.scalar_joints['left/'+n]]
                                    for n in self.hand_names])
        self.tcp_body = m.body('left_arm_fr3_link8').id
        self.palm_body = m.body('left_hand_hand_base_link').id
        self.cup_body = m.body('source_cup').id
        self.receiver_body = m.body('receiver_cup').id
        self.left_hand_bodies = {i for i in range(m.nbody) if m.body(i).name.startswith('left_hand_')}
        self.robot_bodies = {
            i for i in range(m.nbody)
            if m.body(i).name.startswith(('left_', 'right_'))
        }
        self.tip_bodies = [m.body('left_hand_'+n+'_distal').id for n in ('thumb','index','middle','ring','pinky')]
        self.visual_body_ids = np.array([m.body(label.replace('/','_')).id for label in self.scene.model.body_label])
        self.data = [mujoco.MjData(m) for _ in range(self.num_envs)]
        # qpos0 is MuJoCo's reference pose, not the supplied scene reset.
        self.scene.solver._update_mjc_data(self.scene.solver.mj_data, self.scene.model, self.scene.state)
        self.initial_qpos = self.scene.solver.mj_data.qpos.copy()
        self.pregrasp_state = self._load_pregrasp_state(config.get('pregrasp_state'))
        self.targets = np.tile(self.initial_qpos, (self.num_envs,1))
        self.initial_height = np.zeros(self.num_envs)
        self.initial_receiver_pose = np.zeros((self.num_envs, 7))
        self.times = np.zeros(self.num_envs)
        self.last_min_distance = np.zeros(self.num_envs)
        self.last_min_pair = [("","") for _ in range(self.num_envs)]
        self.last_external_cup_wrench = np.zeros((self.num_envs, 6))
        self.last_external_receiver_wrench = np.zeros((self.num_envs, 6))
        self.observer = SurfaceCameraObservation(self.scene.visuals, rig=FixedCameraRig(config.get('camera')),
            device=config.get('sensor_device','cuda:0'), surface_temperature_c=float(config.get('surface_temperature_c',25.0)))
        self.pool = ThreadPoolExecutor(max_workers=self.num_envs) if self.num_envs > 1 else None
        self.reset()

    def _load_pregrasp_state(self, spec):
        """Load one source-bound, independently checkable physical reset."""
        if spec is None:
            return None
        if not isinstance(spec, dict) or set(spec) != {'path', 'sha256', 'frame'}:
            raise ValueError('pregrasp_state requires exactly path, sha256 and frame')
        path = Path(spec['path']).expanduser().resolve()
        expected = str(spec['sha256']).lower()
        if len(expected) != 64 or any(c not in '0123456789abcdef' for c in expected):
            raise ValueError('pregrasp_state sha256 must be 64 lowercase hex characters')
        with path.open('rb') as stream:
            actual = hashlib.file_digest(stream, 'sha256').hexdigest()
        if actual != expected:
            raise ValueError(f'pregrasp_state hash mismatch: expected {expected}, got {actual}')
        frame = int(spec['frame'])
        with np.load(path, allow_pickle=False) as trace:
            required = {'joint_q', 'drive_targets', 'cup_pose', 'stable',
                        'cup_hand_contact_count', 'cup_hand_normal_force',
                        'cup_table_contact_count', 'cup_table_normal_force',
                        'cup_non_grasp_contact_count', 'cup_non_grasp_normal_force',
                        'minimum_contact_distance_m'}
            missing = required.difference(trace.files)
            if missing:
                raise ValueError(f'pregrasp_state missing fields: {sorted(missing)}')
            if frame < 0 or frame >= len(trace['joint_q']):
                raise ValueError('pregrasp_state frame is out of range')
            row = {name: np.array(trace[name][frame], copy=True) for name in required}
        if row['joint_q'].shape != self.q_indices.shape or row['drive_targets'].shape != self.q_indices.shape:
            raise ValueError('pregrasp_state robot coordinate width does not match this model')
        if row['cup_pose'].shape != (7,) or not all(np.isfinite(row[name]).all()
                                                    for name in ('joint_q', 'drive_targets', 'cup_pose')):
            raise ValueError('pregrasp_state contains invalid coordinates')
        penetration_limit = float(self.config.get('pregrasp_max_penetration_m', 0.0005))
        if (not bool(row['stable']) or int(row['cup_hand_contact_count']) < 1
                or float(row['cup_hand_normal_force']) <= 0.0
                or int(row['cup_table_contact_count']) != 0
                or float(row['cup_table_normal_force']) > 0.0
                or int(row['cup_non_grasp_contact_count']) != 0
                or float(row['cup_non_grasp_normal_force']) > 0.0
                or float(row['minimum_contact_distance_m']) < -penetration_limit):
            raise ValueError('pregrasp_state frame is not a stable unsupported grasp')
        return {'path': str(path), 'sha256': actual, 'frame': frame,
                'joint_q': row['joint_q'].astype(np.float64),
                'drive_targets': row['drive_targets'].astype(np.float64),
                'cup_pose': row['cup_pose'].astype(np.float64),
                'max_penetration_m': penetration_limit}

    def _apply_pregrasp_state(self, d):
        state = self.pregrasp_state
        d.qpos[:] = self.initial_qpos
        target = self.initial_qpos.copy()
        if state is None:
            return target
        d.qpos[self.q_indices] = state['joint_q']
        target[self.q_indices] = state['drive_targets']
        noise = float(self.config.get('pregrasp_target_noise_rad', 0.0))
        seed = self.config.get('pregrasp_target_noise_seed', 0)
        if (not np.isfinite(noise) or noise < 0.0
                or isinstance(seed, bool) or not isinstance(seed, int) or seed < 0):
            raise ValueError('pregrasp target noise requires a nonnegative scale and integer seed')
        if noise:
            rng = np.random.default_rng(np.random.SeedSequence([seed, 30803]))
            target[self.q_indices] += rng.uniform(
                -noise, noise, self.q_indices.shape
            )
            target[self.q_indices] = np.clip(
                target[self.q_indices], self.model.jnt_range[self.joint_ids, 0],
                self.model.jnt_range[self.joint_ids, 1])
        joint = int(self.model.body_jntadr[self.cup_body])
        if self.model.jnt_type[joint] != mujoco.mjtJoint.mjJNT_FREE:
            raise RuntimeError('source cup must retain a free joint')
        address = int(self.model.jnt_qposadr[joint])
        center = state['cup_pose'][:3]
        x, y, z, w = state['cup_pose'][3:]
        local_z = np.array([2*(x*z+w*y), 2*(y*z-w*x), 1-2*(x*x+y*y)])
        origin = center - .5*float(self.scene.config['cup']['height_m'])*local_z
        d.qpos[address:address+7] = np.r_[origin, w, x, y, z]
        return target

    def _validate_pregrasp_physics(self, d):
        if self.pregrasp_state is None:
            return
        hand = table = other = 0
        minimum = 0.0
        for contact in d.contact[:d.ncon]:
            ids = {int(self.model.geom_bodyid[g]) for g in contact.geom}
            minimum = min(minimum, float(contact.dist))
            if self.cup_body not in ids:
                continue
            if ids & self.left_hand_bodies:
                hand += 1
            else:
                other += 1
            if 0 in ids:
                table += 1
        if hand < 1 or table or other or minimum < -self.pregrasp_state['max_penetration_m']:
            raise RuntimeError('pregrasp reset failed native unsupported-contact validation')

    def _drive(self, d, goal):
        d.ctrl[:] = np.where(self.position_actuator, goal[self.actuator_q], 0.0)
        if self.gravity_compensation:
            # Robot-joint model compensation through the same effort-limited
            # actuator; no force is applied to the cup or a floating body.
            a = self.arm_actuator
            dofs = self.model.jnt_dofadr[self.actuator_joint[a]]
            d.ctrl[a] += d.qfrc_bias[dofs] / self.model.actuator_gainprm[a,0]

    def _body_poses(self, d):
        ids = self.visual_body_ids
        return np.concatenate((d.xpos[ids], d.xquat[ids][:,[1,2,3,0]]),axis=1).astype(np.float32)

    def reset(self, indices=None):
        ids = range(self.num_envs) if indices is None else [int(i) for i in indices]
        for i in ids:
            if not 0 <= i < self.num_envs:
                raise IndexError('world index out of range')
            d = self.data[i]
            mujoco.mj_resetData(self.model,d)
            self.targets[i] = self._apply_pregrasp_state(d)
            d.qvel[:] = 0.0
            self._drive(d,self.targets[i])
            mjcf.evaluate(self.model,d)
            self.last_min_distance[i],self.last_min_pair[i] = self._minimum_contact(d)
            for _ in range(round(float(self.config.get('reset_settle_s',0.1))/self.scene.dt)):
                self._drive(d,self.targets[i]);mjcf.advance(self.model,d)
                distance,pair = self._minimum_contact(d)
                if distance < self.last_min_distance[i]:
                    self.last_min_distance[i],self.last_min_pair[i] = distance,pair
            mjcf.evaluate(self.model,d)
            distance,pair = self._minimum_contact(d)
            if distance < self.last_min_distance[i]:
                self.last_min_distance[i],self.last_min_pair[i] = distance,pair
            self._validate_pregrasp_physics(d)
            self.initial_height[i] = self._cup_pose(d)[2]
            self.initial_receiver_pose[i] = self._cup_pose(
                d, self.receiver_body
            )
            self.times[i] = 0.0
            self.last_external_cup_wrench[i] = 0.0
            self.last_external_receiver_wrench[i] = 0.0
        return self.snapshots()

    def _minimum_contact(self,d):
        if not d.ncon:
            return 0.0,('', '')
        k=int(np.argmin(d.contact.dist[:d.ncon]));c=d.contact[k]
        return min(0.,float(c.dist)),tuple(self.model.body(int(self.model.geom_bodyid[g])).name for g in c.geom)

    def _cup_pose(self,d,body=None):
        body = self.cup_body if body is None else int(body)
        p = d.xpos[body]+d.xmat[body].reshape(3,3)@np.array([0,0,self.scene.config['cup']['height_m']/2])
        return np.r_[p,d.xquat[body][[1,2,3,0]]]

    def _step_one(self, item):
        i, action, cup_wrench, receiver_wrench = item
        m,d = self.model,self.data[i]
        start = self.targets[i].copy();goal = start.copy()
        jp,jr = np.zeros((3,m.nv)),np.zeros((3,m.nv))
        mujoco.mj_jacBody(m,d,jp,jr,self.tcp_body)
        jac = np.vstack((jp[:,self.arm_v],jr[:,self.arm_v]))
        twist = action[:6]*np.array([self.config.get('linear_speed_m_s',.05)]*3+[self.config.get('angular_speed_rad_s',.3)]*3)
        velocity = jac.T@np.linalg.solve(jac@jac.T+float(self.config.get('ik_damping',.03))**2*np.eye(6),twist)
        # Differential IK changes actuator targets only. Joint slew and authored
        # ranges apply before physics; no cup pose or measured q is overwritten.
        velocity = np.clip(velocity,-self.arm_speed,self.arm_speed)
        goal[self.arm_q] = np.clip(start[self.arm_q]+velocity*self.control_dt_s,
            m.jnt_range[self.arm_joints,0],m.jnt_range[self.arm_joints,1])
        goal[self.hand_q] = np.clip(start[self.hand_q]+action[6:]*self.hand_speed*self.control_dt_s,
            m.jnt_range[self.hand_joints,0],m.jnt_range[self.hand_joints,1])
        self.last_min_distance[i],self.last_min_pair[i] = self._minimum_contact(d)
        for k in range(self.substeps):
            self._drive(d,start+(k+1)/self.substeps*(goal-start))
            d.xfrc_applied[self.cup_body] = cup_wrench
            d.xfrc_applied[self.receiver_body] = receiver_wrench
            mjcf.advance(m,d)
            distance,pair=self._minimum_contact(d)
            if distance < self.last_min_distance[i]:
                self.last_min_distance[i],self.last_min_pair[i]=distance,pair
        d.xfrc_applied[self.cup_body] = 0.0
        d.xfrc_applied[self.receiver_body] = 0.0
        mjcf.evaluate(m,d)
        distance,pair = self._minimum_contact(d)
        if distance < self.last_min_distance[i]:
            self.last_min_distance[i],self.last_min_pair[i] = distance,pair
        self.targets[i] = goal
        self.times[i] += self.control_dt_s
        self.last_external_cup_wrench[i] = cup_wrench
        self.last_external_receiver_wrench[i] = receiver_wrench
        if not np.isfinite(d.qpos).all() or not np.isfinite(d.qvel).all():
            raise FloatingPointError('Nonfinite native grasp state')
        if np.any(d.xfrc_applied) or np.any(d.qfrc_applied):
            raise RuntimeError('Unexpected external physical force in dry grasp')

    def step(self, actions, cup_wrenches=None, receiver_wrenches=None):
        actions=np.asarray(actions,dtype=np.float64)
        if actions.shape != (self.num_envs,self.action_size) or not np.isfinite(actions).all():
            raise ValueError('Expected finite [world, action] commands')
        commands=np.clip(actions,-1,1)
        wrenches = (np.zeros((self.num_envs, 6)) if cup_wrenches is None
                    else np.asarray(cup_wrenches, dtype=np.float64))
        if wrenches.shape != (self.num_envs, 6) or not np.isfinite(wrenches).all():
            raise ValueError('Expected finite [world, 6] cup wrenches')
        receiver = (
            np.zeros((self.num_envs, 6)) if receiver_wrenches is None
            else np.asarray(receiver_wrenches, dtype=np.float64)
        )
        if receiver.shape != (self.num_envs, 6) or not np.isfinite(receiver).all():
            raise ValueError('Expected finite [world, 6] receiver wrenches')
        items=[
            (i, commands[i], wrenches[i], receiver[i])
            for i in range(self.num_envs)
        ]
        if self.pool is None:
            for item in items:self._step_one(item)
        else:
            list(self.pool.map(self._step_one,items))
        return self.snapshots()

    def snapshots(self):
        result=[]
        for i,d in enumerate(self.data):
            body_poses=self._body_poses(d)
            obs=self.observer.update(body_poses,time_s=float(self.times[i]))
            hand_force=table_force=other_force=0.;hand_count=table_count=other_count=0
            receiver_table_force=receiver_illegal_force=0.
            receiver_table_count=receiver_illegal_count=0
            receiver_minimum=0.0
            minimum=float(self.last_min_distance[i])
            for k,c in enumerate(d.contact[:d.ncon]):
                ids={int(self.model.geom_bodyid[g]) for g in c.geom}
                minimum=min(minimum,float(c.dist))
                force=np.zeros(6);mjcf.contact_force(self.model,d,k,force)
                normal=max(0.,float(force[0]))
                if self.cup_body in ids:
                    if ids & self.left_hand_bodies:
                        hand_count+=1;hand_force+=normal
                    if not ids & self.left_hand_bodies:
                        other_count+=1;other_force+=normal
                    if 0 in ids:
                        table_count+=1;table_force+=normal
                if self.receiver_body in ids:
                    receiver_minimum=min(receiver_minimum,float(c.dist))
                    counterparts=ids-{self.receiver_body}
                    if 0 in counterparts:
                        receiver_table_count+=1;receiver_table_force+=normal
                    if any(body != 0 for body in counterparts):
                        receiver_illegal_count+=1
                        receiver_illegal_force+=normal
            palm=d.xpos[self.palm_body]+d.xmat[self.palm_body].reshape(3,3)@np.array([.065,0,.10])
            velocity=np.zeros(6);mujoco.mj_objectVelocity(self.model,d,mujoco.mjtObj.mjOBJ_BODY,self.cup_body,velocity,0)
            receiver_velocity=np.zeros(6);mujoco.mj_objectVelocity(
                self.model,d,mujoco.mjtObj.mjOBJ_BODY,self.receiver_body,
                receiver_velocity,0
            )
            obs.update(joint_q=d.qpos[self.q_indices].copy(),joint_qd=d.qvel[self.v_indices].copy(),
                cup_pose=self._cup_pose(d),cup_velocity=np.r_[velocity[3:],velocity[:3]],
                receiver_pose=self._cup_pose(d,self.receiver_body),
                receiver_velocity=np.r_[receiver_velocity[3:],receiver_velocity[:3]],
                initial_receiver_pose=self.initial_receiver_pose[i].copy(),
                hand_pose=np.r_[palm,d.xquat[self.palm_body][[1,2,3,0]]],
                fingertip_positions=d.xpos[self.tip_bodies].copy(),
                cup_hand_contact_count=hand_count,cup_hand_normal_force=hand_force,
                cup_table_contact_count=table_count,cup_table_normal_force=table_force,
                cup_non_grasp_contact_count=other_count,cup_non_grasp_normal_force=other_force,
                initial_cup_height=float(self.initial_height[i]),minimum_contact_distance_m=minimum,
                minimum_contact_pair=np.array(self.last_min_pair[i]),
                receiver_table_contact_count=receiver_table_count,
                receiver_table_normal_force=receiver_table_force,
                receiver_illegal_contact_count=receiver_illegal_count,
                receiver_illegal_normal_force=receiver_illegal_force,
                receiver_minimum_contact_distance_m=receiver_minimum,
                body_poses=body_poses,drive_targets=self.targets[i,self.q_indices].copy(),
                applied_joint_force=d.qfrc_actuator[self.v_indices].copy(),
                external_cup_wrench_world=self.last_external_cup_wrench[i].copy(),
                external_receiver_wrench_world=
                    self.last_external_receiver_wrench[i].copy())
            result.append(obs)
        return result

    def close(self):
        if self.pool is not None:self.pool.shutdown(wait=True)
        if hasattr(self.observer,'close'):self.observer.close()
