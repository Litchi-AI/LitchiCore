"""The dual-FR3 workcell with the official left and right Sharpa Wave; the right hand scoops with a spoon.

Spoon trajectory (the physics boundary): the right arm is solved by IK for the keyed path (choreography.py) every
``robot.ik_sample_s`` with the reference TCP-to-spoon transform ``spoon_path.tcp_spoon``; the joint samples are
low-passed and spline-interpolated, and the spoon pose is their FK times that transform.
Displayed right arm: re-solved at every video frame so that the whole-hand grip (``robot.right_hand``: finger joints
and TCP-to-spoon transform) holds exactly those spoon poses. The idle left arm rests clear of the cup.
"""
from __future__ import annotations

import mujoco
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from demos.household.courier_bag.tools.previz_robot import DualWaveKinematics

from .choreography import SpoonPath


def pose7(T):
    return np.r_[T[:3, 3], Rotation.from_matrix(T[:3, :3]).as_quat()]


def matrix(pose):
    T = np.eye(4)
    T[:3, :3] = Rotation.from_quat(pose[3:]).as_matrix()
    T[:3, 3] = pose[:3]
    return T


def rigid(rows, name):
    T = np.asarray(rows, float)
    if T.shape != (4, 4) or not np.allclose(T[:3, :3].T @ T[:3, :3], np.eye(3), atol=1e-5):
        raise ValueError(f'{name} must be a rigid 4x4 transform')
    return T


class ScoopRobot:
    def __init__(self, cfg):
        self.cfg = cfg
        rc = cfg['robot']
        self.kin = kin = DualWaveKinematics(rc)
        self.left_q = np.asarray(rc['left_rest_q'], float)
        if self._margin(self.left_q, 'left') < .15:
            raise ValueError('left rest pose must remain 15 percent inside joint limits')
        # A relaxed partial curl of the idle left hand from the shared hand profiles.
        self.left_hand_q = .75*kin.profile_q('OPEN')+.25*kin.profile_q('SLICE_GRASP')
        self.right_hand_q = np.asarray(rc['right_hand']['q'], float)
        kin.set_dual_hand_q(self.left_hand_q, self.right_hand_q)
        self.tcp_spoon = rigid(rc['right_hand']['tcp_spoon'], 'robot.right_hand.tcp_spoon')
        self.path_tcp_spoon = rigid(cfg['spoon_path']['tcp_spoon'], 'spoon_path.tcp_spoon')

        self.path = path = SpoonPath(cfg)
        step = rc['ik_sample_s']
        samples = np.arange(path.t0, path.t1+step/2, step)
        qs = self._solve_arm([path.pose(t) for t in samples], self.path_tcp_spoon, samples)
        # The joint-limit barrier can kink the samples: low-pass them; path_error_m reports the resulting deviation.
        qs = gaussian_filter1d(qs, rc['joint_smoothing_s']/step, axis=0, mode='nearest')
        self.path_spline = CubicSpline(samples, qs, axis=0, bc_type='clamped')

        fps = cfg['render']['fps']
        self.times = path.t0+np.arange(int(round((path.t1-path.t0)*fps))+1)/fps
        self.right_qs = self._solve_arm([self.spoon_pose(t) for t in self.times], self.tcp_spoon, self.times)
        self.spline = CubicSpline(self.times, self.right_qs, axis=0)

    # arm IK
    def _margin(self, q, side='right'):
        lo, hi = (self.kin._right_lo, self.kin._right_hi) if side == 'right' else (self.kin._left_lo, self.kin._left_hi)
        f = (q-lo)/(hi-lo)
        return float(min(f.min(), 1-f.max()))

    def _anchor(self, tcp):
        """Deterministic multi-start IK: the reachable solution with the widest joint-limit margin."""
        kin, rc = self.kin, self.cfg['robot']
        rng = np.random.default_rng(3)
        lo, hi = kin._right_lo, kin._right_hi
        seeds = [np.asarray(rc['right_seed_q'], float)]
        seeds += [lo+(hi-lo)*(.2+.6*rng.random(7)) for _ in range(rc['ik_restarts'])]
        best, best_margin = None, -np.inf
        for seed in seeds:
            try:
                q = kin.solve_right_tcp(pose7(tcp), seed, max_iterations=900)
            except RuntimeError:
                continue
            if self._margin(q) > best_margin:
                best, best_margin = q, self._margin(q)
        if best is None:
            raise RuntimeError('right FR3 target pose is unreachable')
        return best

    def _posture_ik(self, tcp, seed, nominal):
        """Arm IK using the redundancy: stay near ``nominal`` (the elbow-up anchor) and inside the joint-limit band."""
        kin, rc = self.kin, self.cfg['robot']
        hand_rotation = Rotation.from_matrix(tcp[:3, :3])
        target_p = tcp[:3, 3]-hand_rotation.apply((0., 0., .0695))
        # the hand frames sit on link8 turned by pi about z (dual_sharpa / workcell kinematics)
        target_R = hand_rotation*Rotation.from_rotvec((0., 0., np.pi))
        qadr, body, lo, hi = kin._right_qadr, kin.right_link8_id, kin._right_lo, kin._right_hi
        data = kin.carrier_data
        weight, band = rc['ik_posture_weight'], rc['ik_limit_band']

        def residual(q):
            data.qpos[qadr] = q
            mujoco.mj_kinematics(kin.carrier, data)
            R = Rotation.from_matrix(data.xmat[body].reshape(3, 3))
            f = (q-lo)/(hi-lo)
            return np.r_[(data.xpos[body]-target_p)*100., (target_R*R.inv()).as_rotvec()*10., weight*(q-nominal),
                         5.*np.maximum(0., np.abs(f-.5)-(.5-band))]
        lower, upper = lo+.151*(hi-lo), hi-.151*(hi-lo)
        fit = least_squares(residual, np.clip(seed, lower+1e-6, upper-1e-6), bounds=(lower, upper),
                            xtol=1e-10, ftol=1e-10, max_nfev=300)
        error = residual(fit.x)
        if np.linalg.norm(error[:3])/100. > 5e-4 or np.linalg.norm(error[3:6])/10. > 5e-3:
            raise RuntimeError(f'right FR3 posture IK missed its target: {np.linalg.norm(error[:3])/100.:.5f} m, '
                               f'{np.linalg.norm(error[3:6])/10.:.5f} rad, target {target_p.tolist()}')
        return fit.x

    def _solve_arm(self, spoon_poses, tcp_spoon, times):
        """Right-arm joints holding ``spoon_poses`` with ``tcp_spoon``: anchored at ``robot.ik_anchor_s``, then
        continued sample by sample in both directions."""
        inv = np.linalg.inv(tcp_spoon)
        tcps = [S @ inv for S in spoon_poses]
        k = int(np.argmin(np.abs(times-self.cfg['robot']['ik_anchor_s'])))
        qs = [None]*len(tcps)
        anchor = self._anchor(tcps[k])
        qs[k] = self._posture_ik(tcps[k], anchor, anchor)
        for order in (range(k+1, len(tcps)), range(k-1, -1, -1)):
            seed = qs[k]
            for i in order:
                seed = self._posture_ik(tcps[i], seed, qs[k])
                qs[i] = seed.copy()
        return np.asarray(qs)

    # trajectories
    def spoon_pose(self, t):
        """The spoon's world pose (4x4) at path time ``t``."""
        x = self.path_spline.x
        self.kin.set_dual_arm_q(self.left_q, self.path_spline(np.clip(t, x[0], x[-1])))
        return matrix(self.kin.right_tcp_pose()) @ self.path_tcp_spoon

    def right_q(self, t):
        """Displayed right-arm joints at path time ``t``."""
        return self.spline(np.clip(t, self.times[0], self.times[-1]))

    def set_time(self, t):
        self.kin.set_dual_arm_q(self.left_q, self.right_q(t))

    # QA
    def limits(self):
        kin = self.kin
        lo, hi = kin._right_lo, kin._right_hi
        dense = np.arange(self.times[0], self.times[-1], 1/240)
        frac = (self.spline(dense)-lo)/(hi-lo)
        qd = self.spline(dense, 1)
        qdd = self.spline(dense, 2)
        left = (self.left_q-kin._left_lo)/(kin._left_hi-kin._left_lo)
        elbow, wrist = kin._body_id(kin.carrier, 'right_fr3v2_link4'), kin._body_id(kin.carrier, 'right_fr3v2_link6')
        lift, grip_error = [], []
        for t, q in zip(self.times, self.right_qs):
            spoon = self.spoon_pose(t)
            kin.set_dual_arm_q(self.left_q, q)
            grip_error.append(np.linalg.norm((matrix(kin.right_tcp_pose()) @ self.tcp_spoon-spoon)[:3, 3]))
            lift.append(kin.carrier_data.xpos[elbow, 2]-kin.carrier_data.xpos[wrist, 2])
        return dict(right_limit_fraction_min=float(frac.min()), right_limit_fraction_max=float(frac.max()),
                    joint_fraction_range=np.round(np.stack([frac.min(0), frac.max(0)]), 3).tolist(),
                    left_limit_fraction_min=float(left.min()), left_limit_fraction_max=float(left.max()),
                    max_joint_speed=np.abs(qd).max(axis=0).round(3).tolist(),
                    max_joint_accel=np.abs(qdd).max(axis=0).round(2).tolist(),
                    path_error_m=float(max(np.linalg.norm(self.spoon_pose(t)[:3, 3]-self.path.pose(t)[:3, 3])
                                           for t in dense[::24])),
                    grip_error_m=float(max(grip_error)), right_elbow_above_wrist_min_m=float(min(lift)))
