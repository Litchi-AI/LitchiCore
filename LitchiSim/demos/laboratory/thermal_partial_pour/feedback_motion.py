"""Task-local online control. No simulator stepping, policy or evaluator here."""
from dataclasses import dataclass
import math
import numpy as np
from scipy.spatial.transform import Rotation
from demos.laboratory.thermal_partial_pour.config import PourMotionConfig, checked_transform
from demos.laboratory.thermal_partial_pour.robot_motion import optical_pose


@dataclass(frozen=True)
class FeedbackLimits:
    control_dt_s: float = .1
    tilt_rate_deg_s: float = 20.
    sweep_speed_m_s: float = .01
    sweep_limit_m: float = .004
    joint_speed_limit_rad_s: float = 1.5

    def __post_init__(self):
        if not all(math.isfinite(x) and x > 0 for x in vars(self).values()):
            raise ValueError('feedback limits must be positive and finite')
        if not .02 <= self.control_dt_s <= .2:
            raise ValueError('feedback interval must lie in [.02,.2] seconds')


class FeedbackRobotPourMotion:
    """Three normalized actions: tilt rate, spout world-X rate, spout world-Y rate.

    The nominal cup path is the same fraction-parameterized path as the scripted
    controller. Sweep is a bounded translation of its lip position. One joint
    segment is committed at a time after IK/limit checks. It remains kinematic.
    """
    def __init__(self, robot, cfg):
        self.robot, self.cfg = robot, cfg
        r = cfg['robot']; self.control = PourMotionConfig(**r['pour'])
        if self.control.spout_sweep_radius_m > 0:
            raise ValueError('feedback spout sweep must come from actions, not a scripted timed sweep')
        if self.control.max_tilt_degrees <= 0:
            raise ValueError('feedback mode needs positive maximum tilt')
        self.limits = FeedbackLimits(**r.get('feedback', {}))
        physics_dt = float(cfg['sim']['dt'])
        if not math.isfinite(physics_dt) or physics_dt <= 0:
            raise ValueError('physics dt must be positive and finite')
        self.control_steps = round(self.limits.control_dt_s / physics_dt)
        if self.control_steps < 1 or abs(self.control_steps * physics_dt - self.limits.control_dt_s) > 1e-9:
            raise ValueError('feedback interval must be an integer number of physics steps')
        self.flange_from_cup = checked_transform(
            r['attachments']['left_flange_from_cup'], 'cup attachment'
        )
        for side,q in r.get('hand_preshape_rad',{}).items():
            robot.set_hand_q(side,q)
        c = cfg['sensors']['thermal_camera']
        self.camera_mount = c.get('mount', 'right_hand')
        if self.camera_mount == 'right_hand':
            self.flange_from_camera = checked_transform(
                r['attachments']['right_flange_from_camera'], 'camera attachment'
            )
            self.fixed_camera_pose = None
        elif self.camera_mount == 'fixed_robot_body':
            from .camera_rig import FixedCameraRig
            self.flange_from_camera = None
            self.fixed_camera_pose = FixedCameraRig(
                c.get('fixed_rig'), world_from_body=robot.world_from_root
            ).world_from_camera('thermal')
        else:
            raise ValueError(
                'feedback robot requires thermal camera mount right_hand or fixed_robot_body'
            )
        targets = {'left':self._target_pose(0.,np.zeros(2))}
        if self.camera_mount == 'right_hand':
            targets['right'] = optical_pose(c['position'],c['look_target'])
        seeds = r.get('arm_seed',{})
        initial = {}; initial_errors = {}
        solution = robot.solve_ik(
            'left', targets['left'], self.flange_from_cup, seed=seeds.get('left')
        )
        if not solution.success:
            raise ValueError('left initial tool IK failed')
        initial['left'] = robot.arm.validate_q(solution.joint_positions)
        initial_errors['left'] = (
            float(solution.position_error_m), float(solution.rotation_error_rad)
        )
        if self.camera_mount == 'right_hand':
            solution = robot.solve_ik(
                'right', targets['right'], self.flange_from_camera,
                seed=seeds.get('right')
            )
            if not solution.success:
                raise ValueError('right initial tool IK failed')
            initial['right'] = robot.arm.validate_q(solution.joint_positions)
        else:
            initial['right'] = robot.arm.validate_q(
                robot.arm_q('right') if seeds.get('right') is None
                else seeds['right']
            )
        self.arm_q = {};self.time_s=0.;self.segment_start_s=0.;self.segment_end_s=0.
        self.q_start=initial['left'].copy();self.q_end=initial['left'].copy();self.right_q=initial['right'].copy()
        self.target_end=targets['left'].copy()
        self.target_errors=initial_errors['left']
        self.fraction=0.;self.sweep_m=np.zeros(2);self.last_action=np.zeros(3)
        self.commands=[];self.has_tilted=False;self.return_end_s=None;self.rejections=0;self.max_position_error_m=0.;self.max_rotation_error_rad=0.
        self.set_time(0.)

    def _target_pose(self, fraction, sweep):
        pose=np.eye(4)
        pose[:3,:3]=Rotation.from_euler('y',fraction*self.control.max_tilt_degrees,degrees=True).as_matrix()
        pose[:3,3]=np.asarray(self.control.initial_position_zup)+fraction*np.asarray(self.control.pour_offset_m)
        if self.control.spout_target_zup is not None:
            start, end = self.control.spout_blend_angles_degrees
            blend = float(np.clip((fraction*self.control.max_tilt_degrees-start)/(end-start), 0., 1.))
            blend = blend*blend*(3.-2.*blend)
            anchored = (np.asarray(self.control.spout_target_zup)
                        - pose[:3,:3] @ np.asarray(self.control.spout_local_point_m))
            pose[:3,3] = (1.-blend)*pose[:3,3] + blend*anchored
        pose[:2,3]+=sweep
        return pose

    def queue_action(self, action, time_s):
        """Validate and commit the next policy interval. Failed IK does not commit."""
        a=np.asarray(action,dtype=float);t=float(time_s)
        if a.shape!=(3,) or not np.isfinite(a).all() or np.any(np.abs(a)>1):
            raise ValueError('feedback action must be three finite values in [-1,1]')
        if not math.isfinite(t) or abs(t-self.segment_end_s)>1e-8:
            raise ValueError('queue one action at the preceding segment endpoint')
        dt=self.limits.control_dt_s
        fraction=float(np.clip(self.fraction+a[0]*self.limits.tilt_rate_deg_s*dt/self.control.max_tilt_degrees,0.,1.))
        # Do not let roundoff after a non-saturating return keep a positive
        # fraction and clear the completed-return marker on later zero actions.
        if fraction <= 1e-12:
            fraction = 0.
        elif 1. - fraction <= 1e-12:
            fraction = 1.
        sweep=np.clip(self.sweep_m+a[1:]*self.limits.sweep_speed_m_s*dt,-self.limits.sweep_limit_m,self.limits.sweep_limit_m)
        target=self._target_pose(fraction,sweep)
        if np.allclose(target, self.target_end, rtol=0., atol=1e-12):
            # The preceding accepted endpoint already satisfies pose tolerance.
            # Refining it can move the redundant arm even during a zero action.
            candidate=self.q_end.copy()
            position_error, rotation_error=self.target_errors
            ik_resolution='held_target'
        else:
            result=self.robot.solve_ik(
                'left',target,self.flange_from_cup,seed=self.q_end.copy(),
                joint_step_limit_rad=self.limits.joint_speed_limit_rad_s*dt/1.5)
            if not result.success:
                self.rejections+=1
                raise ValueError(f'feedback tool IK rejected at {t:.3f}s: position={result.position_error_m:.6f}m rotation={result.rotation_error_rad:.6f}rad')
            candidate=self.robot.arm.validate_q(result.joint_positions)
            position_error=float(result.position_error_m)
            rotation_error=float(result.rotation_error_rad)
            ik_resolution='bounded_ik'
        # Cubic smoothstep has a peak derivative of 1.5 on its unit interval.
        speed=1.5*np.max(np.abs(candidate-self.q_end))/dt
        if speed>self.limits.joint_speed_limit_rad_s+1e-9:
            self.rejections+=1
            raise ValueError('feedback IK branch exceeds declared joint-speed limit')
        self.segment_start_s=t;self.segment_end_s=t+dt;self.q_start=self.q_end.copy();self.q_end=candidate.copy()
        self.target_end=target.copy();self.target_errors=(position_error,rotation_error)
        if fraction>0:
            self.has_tilted=True;self.return_end_s=None
        elif self.fraction>0 and self.has_tilted:
            self.return_end_s=t+dt
        self.fraction=fraction;self.sweep_m=sweep.copy();self.last_action=a.copy()
        self.max_position_error_m=max(self.max_position_error_m,position_error)
        self.max_rotation_error_rad=max(self.max_rotation_error_rad,rotation_error)
        self.commands.append({'ik_resolution':ik_resolution,'time_s':t,'action':a.tolist(),'fraction_target':fraction,'sweep_target_m':sweep.tolist(),
                              'left_joint_target_rad':candidate.tolist(),'peak_joint_speed_bound_rad_s':float(speed)})

    def set_time(self,time_s):
        t=float(time_s)
        if not math.isfinite(t) or t<self.segment_start_s-1e-8 or t>self.segment_end_s+1e-8:
            raise ValueError('feedback sample lies outside its committed interval')
        duration=self.segment_end_s-self.segment_start_s
        u=0. if duration==0 else float(np.clip((t-self.segment_start_s)/duration,0.,1.))
        blend=u*u*(3-2*u);q=self.q_start+blend*(self.q_end-self.q_start)
        self.robot.set_arm_q('left',q);self.robot.set_arm_q('right',self.right_q)
        self.arm_q={'left':q.copy(),'right':self.right_q.copy()};self.time_s=t

    def cup_pose(self):
        return self.robot.flange_pose('left')@self.flange_from_cup

    def camera_pose(self):
        if self.camera_mount == 'fixed_robot_body':
            return self.fixed_camera_pose.copy()
        return self.robot.flange_pose('right')@self.flange_from_camera

    def sample(self,time_s):
        self.set_time(time_s);pose=self.cup_pose();basis=Rotation.from_euler('x',90,degrees=True).as_matrix()
        return (basis.T@pose[:3,3]).astype(np.float32),Rotation.from_matrix(basis.T@pose[:3,:3]@basis).as_quat().astype(np.float32)

    def motion_complete(self):
        # Completion of a commanded return, never success of the thermal task.
        return bool(self.has_tilted and self.return_end_s is not None and self.time_s>=self.return_end_s-1e-8
                    and self.fraction<=1e-9 and np.max(np.abs(self.arm_q['left']-self.q_end))<=1e-4)

    def evidence(self):
        return {'controller':'surface_feedback_supplied_robot_fk','command_count':len(self.commands),
                'max_ik_position_error_m':self.max_position_error_m,'max_ik_rotation_error_rad':self.max_rotation_error_rad,
                'control_dt_s':self.limits.control_dt_s,'rejected_commands':self.rejections,
                'initial_grasp':'prescribed rigid attachment; force closure and grasp acquisition unvalidated',
                'camera_mount':self.camera_mount,
                'hand_roles':{
                    'left':'source_cup',
                    'right':(
                        'thermal_gun_camera'
                        if self.camera_mount=='right_hand' else 'held_idle'
                    ),
                },
                'motion_completion':'commanded upright return, independent of task evaluator'}
