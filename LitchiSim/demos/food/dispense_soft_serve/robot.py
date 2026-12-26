"""The dual-FR3 workcell with the official left and right Sharpa Wave: the left hand carries the cup, the right hand
presses the draw lever.

Left: the cup's keyed path (``choreography.cup_keys`` plus the ring-laying circles) is held through the wrap grip
(``robot.left_hand``); the arm is solved by posture IK every ``robot.ik_sample_s`` and spline-interpolated, and the
cup pose the physics uses is that FK times the grip transform. Right: the index/middle pad midpoint follows a path
defined on the lever (hover, touch the knob top, press it along its arc to the stop with a small commanded overlap,
hold, lift off, retreat); the lever itself moves only through contact (lever.py).
"""
from __future__ import annotations

import mujoco
import numpy as np
import trimesh
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from demos.household.courier_bag.tools.previz_robot import DualWaveKinematics

from .lever import knob_top, lever_frame

TCP = (0., 0., .0695)


def matrix(pose):
    T = np.eye(4)
    T[:3, :3] = Rotation.from_quat(pose[3:]).as_matrix()
    T[:3, 3] = pose[:3]
    return T


def pose7(T):
    return np.r_[T[:3, 3], Rotation.from_matrix(T[:3, :3]).as_quat()]


def ease(x):
    x = np.clip(x, 0., 1.)
    return x**3*(10-15*x+6*x*x)


class SoftServeRobot:
    def __init__(self, cfg):
        self.cfg = cfg
        rc = cfg['robot']
        self.kin = kin = DualWaveKinematics(rc)
        self.left_hand_q = np.asarray(rc['left_hand']['q'], float)
        self.right_hand_q = kin.mirror_q(kin.profile_q(rc['right_hand']['profile']))
        kin.set_dual_hand_q(self.left_hand_q, self.right_hand_q)
        self.tcp_cup = np.asarray(rc['left_hand']['tcp_cup'], float)
        ch = cfg['choreography']
        self.t1 = float(cfg['sim']['duration'])
        keys = np.asarray(ch['cup_keys'], float)
        self.cup_curve = PchipInterpolator(keys[:, 0], keys[:, 1:], axis=0)
        self.cup_t = (keys[0, 0], keys[-1, 0])
        self._press_setup()
        step = rc['ik_sample_s']
        samples = np.arange(0., self.t1+step/2, step)
        left = self._solve('left', [self.cup_target(t) @ np.linalg.inv(self.tcp_cup) for t in samples], samples)
        # Low-pass the left joint samples (the cup pose the physics uses is their FK, so no path is broken).
        left = gaussian_filter1d(left, rc['joint_smoothing_s']/step, axis=0, mode='nearest')
        self.left_spline = CubicSpline(samples, left, axis=0)
        self.right_spline = CubicSpline(samples, self._solve('right', [self.press_tcp(t) for t in samples], samples),
                                        axis=0)

    # ------------------------------------------------------------------ targets
    def cup_target(self, t):
        """Planned cup pose (base centre, world) at shot time t: keys plus the ring-laying circles."""
        x, y, z, yaw = self.cup_curve(np.clip(t, *self.cup_t))
        c = self.cfg['choreography']['circles']
        u = (t-c['start'])/(c['end']-c['start'])
        if 0 < u < 1:
            # The cup centre circles the cap's axis so the rope lays rings: the radius eases in, then shrinks to zero
            # at the end of the hold (a cone of stacked rings).
            r = c['radius']*ease(u/c['ramp'])*(1-u)
            a = 2*np.pi*c['turns']*u
            x, y = x+r*np.cos(a), y+r*np.sin(a)
        T = np.eye(4)
        T[:3, :3] = Rotation.from_euler('z', yaw, degrees=True).as_matrix()
        T[:3, 3] = [x, y, z]
        return T

    def _press_setup(self):
        rc, cfg = self.cfg['robot']['right_hand'], self.cfg
        yaw = np.deg2rad(rc['finger_yaw_deg'])
        f = np.array([np.cos(yaw), np.sin(yaw), 0.])  # horizontal heading of the fingers
        p = np.deg2rad(rc['pitch_deg'])
        down = np.array([0., 0., -1.])
        z = np.cos(p)*f+np.sin(p)*down
        x = np.cos(p)*down-np.sin(p)*f                # palm normal: the pads face down onto the knob
        self.press_R = np.c_[x, np.cross(z, x), z]
        # The press point (TCP frame): midpoint of the index and middle elastomer pads' extreme surface points against
        # the knob top's normal, i.e. where they first touch the knob.
        kin = self.kin
        kin.set_right_hand_root_from_tcp(np.r_[0., 0., 0., Rotation.from_matrix(self.press_R).as_quat()])
        points = []
        pads = {s.name.split('/')[1].rsplit('_', 1)[0]: s for s in kin.solids()
                if s.side == 'right' and s.kind == 'hand'}
        for finger in ('index', 'middle'):
            solid = pads[f'right_{finger}_elastomer']
            pos, quat = kin.right_hand_geom_pose(solid.source_id)
            v = Rotation.from_quat(quat).apply(solid.vertices)+pos
            points.append(v[np.argmin(v @ lever_frame(cfg)[:, 2])])
        self.pad_local = self.press_R.T @ (.5*(points[0]+points[1]))
        kin.sync_hands_to_arms()
        self.travel = np.deg2rad(cfg['choreography']['press']['press_deg'])

    def pad_target(self, t):
        """Planned index/middle pad midpoint (world) at shot time t."""
        ch, cfg = self.cfg['choreography']['press'], self.cfg
        pre = self.cfg['robot']['right_hand']['preload_m']
        top0 = knob_top(cfg, 0.)
        hover = top0+[0., 0., ch['hover_m']]
        start = np.asarray(ch['start'], float)
        if t <= ch['hover']:
            return start+(hover-start)*ease(t/ch['hover'])
        if t <= ch['touch']:
            return hover+(top0-hover)*ease((t-ch['hover'])/(ch['touch']-ch['hover']))
        if t <= ch['release']:
            angle = self.travel*ease((t-ch['touch'])/(ch['down']-ch['touch']))
            R = lever_frame(cfg) @ Rotation.from_rotvec([0., angle, 0.]).as_matrix()
            overlap = pre*ease((t-ch['touch'])/(ch['down']-ch['touch']))
            return knob_top(cfg, angle)-overlap*R[:, 2]
        bottom = knob_top(cfg, self.travel)-pre*(lever_frame(cfg) @
                                                 Rotation.from_rotvec([0., self.travel, 0.]).as_matrix())[:, 2]
        lifted = bottom+np.asarray(ch['lift_offset'], float)
        t_lift = ch['release']+ch['lift_s']
        if t <= t_lift:
            return bottom+(lifted-bottom)*ease((t-ch['release'])/ch['lift_s'])
        rest = np.asarray(ch['retreat'], float)
        return lifted+(rest-lifted)*ease((t-t_lift)/(ch['retreat_end']-t_lift))

    def press_tcp(self, t):
        T = np.eye(4)
        T[:3, :3] = self.press_R
        T[:3, 3] = self.pad_target(t)-self.press_R @ self.pad_local
        return T

    # ------------------------------------------------------------------ IK
    def _arm(self, side):
        return (*self.kin.arm_coordinates(side), *self.kin.arm_joint_limits(side))

    def margin(self, q, side):
        _, _, lo, hi = self._arm(side)
        f = (q-lo)/(hi-lo)
        return float(min(f.min(), 1-f.max()))

    def _anchor(self, side, tcp):
        kin, rc = self.kin, self.cfg['robot']
        rng = np.random.default_rng(3)
        _, _, lo, hi = self._arm(side)
        seed0 = np.asarray(rc['left_rest_q' if side == 'left' else 'right_seed_q'], float)
        solve = kin.solve_left_tcp if side == 'left' else kin.solve_right_tcp
        best, best_margin = None, -np.inf
        for seed in [seed0]+[lo+(hi-lo)*(.2+.6*rng.random(7)) for _ in range(rc['ik_restarts'])]:
            try:
                q = solve(pose7(tcp), seed, max_iterations=900)
            except RuntimeError:
                continue
            if self._elbow_up(side, q) and self.margin(q, side) > best_margin:
                best, best_margin = q, self.margin(q, side)
        if best is None:
            raise RuntimeError(f'{side} FR3 target pose is unreachable')
        return best

    def _elbow_up(self, side, q):
        kin = self.kin
        qadr, *_ = self._arm(side)
        kin.carrier_data.qpos[qadr] = q
        mujoco.mj_kinematics(kin.carrier, kin.carrier_data)
        elbow = kin.carrier.body(f'{side}_fr3v2_link4').id
        wrist = kin.carrier.body(f'{side}_fr3v2_link6').id
        return kin.carrier_data.xpos[elbow, 2] > kin.carrier_data.xpos[wrist, 2]

    def _posture_ik(self, side, tcp, seed, nominal):
        kin, rc = self.kin, self.cfg['robot']
        qadr, body, lo, hi = self._arm(side)
        hand_rotation = Rotation.from_matrix(tcp[:3, :3])
        target_p = tcp[:3, 3]-hand_rotation.apply(TCP)
        target_R = hand_rotation*Rotation.from_rotvec((0., 0., np.pi))
        data = kin.carrier_data
        weight, band = rc['ik_posture_weight'], rc['ik_limit_band']
        elbow, wrist = kin.carrier.body(f'{side}_fr3v2_link4').id, kin.carrier.body(f'{side}_fr3v2_link6').id

        def residual(q):
            data.qpos[qadr] = q
            mujoco.mj_kinematics(kin.carrier, data)
            R = Rotation.from_matrix(data.xmat[body].reshape(3, 3))
            f = (q-lo)/(hi-lo)
            # Elbow-up working shape: the elbow stays at least 2 cm above the wrist.
            low = max(0., data.xpos[wrist, 2]+.02-data.xpos[elbow, 2])
            return np.r_[(data.xpos[body]-target_p)*100., (target_R*R.inv()).as_rotvec()*10., weight*(q-nominal),
                         5.*np.maximum(0., np.abs(f-.5)-(.5-band)), 20.*low]
        lower, upper = lo+.151*(hi-lo), hi-.151*(hi-lo)
        fit = least_squares(residual, np.clip(seed, lower+1e-6, upper-1e-6), bounds=(lower, upper),
                            xtol=1e-10, ftol=1e-10, max_nfev=300)
        error = residual(fit.x)
        # The physics uses the FK of the solved joints, so a small miss only bends the planned path.
        if np.linalg.norm(error[:3])/100. > 4e-3 or np.linalg.norm(error[3:6])/10. > 2e-2:
            raise RuntimeError(f'{side} FR3 posture IK missed its target: {np.linalg.norm(error[:3])/100.:.5f} m, '
                               f'{np.linalg.norm(error[3:6])/10.:.5f} rad, target {target_p.tolist()}')
        return fit.x

    def _solve(self, side, tcps, times):
        k = int(np.argmin(np.abs(times-self.cfg['choreography']['ik_anchor_s'])))
        qs = [None]*len(tcps)
        anchor = self._anchor(side, tcps[k])
        qs[k] = self._posture_ik(side, tcps[k], anchor, anchor)
        for order in (range(k+1, len(tcps)), range(k-1, -1, -1)):
            seed = qs[k]
            for i in order:
                seed = self._posture_ik(side, tcps[i], seed, qs[k])
                qs[i] = seed.copy()
        return np.asarray(qs)

    # ------------------------------------------------------------------ trajectories
    def arm_q(self, t):
        t = float(np.clip(t, 0., self.t1))
        return self.left_spline(t), self.right_spline(t)

    def set_time(self, t):
        left, right = self.arm_q(t)
        self.kin.set_dual_arm_q(left, right)

    def cup_pose(self, t):
        """The cup's world pose (4x4) held by the left hand at shot time t (arm FK times the grip)."""
        self.set_time(t)
        return matrix(self.kin.left_tcp_pose()) @ self.tcp_cup

    def left_hand_hulls(self):
        """Convex hulls (solid frame) of the official left-hand collision meshes, the hand's MPM colliders."""
        self._left_solids = [s for s in self.kin.solids() if s.side == 'left' and s.kind == 'hand']
        return [trimesh.convex.convex_hull(s.vertices) for s in self._left_solids]

    def left_hand_poses(self, t):
        """World poses (4x4) of the left-hand collision solids at shot time t (arm FK)."""
        self.set_time(t)
        out = []
        for s in self._left_solids:
            R, p = self.kin.solid_pose(s)
            T = np.eye(4)
            T[:3, :3], T[:3, 3] = R, p
            out.append(T)
        return out

    def limits(self):
        kin = self.kin
        dense = np.arange(0., self.t1, 1/240)
        out = {}
        for side, spline in (('left', self.left_spline), ('right', self.right_spline)):
            _, _, lo, hi = self._arm(side)
            frac = (spline(dense)-lo)/(hi-lo)
            out[side] = dict(limit_fraction_min=float(frac.min()), limit_fraction_max=float(frac.max()),
                             max_joint_speed=np.abs(spline(dense, 1)).max(axis=0).round(3).tolist(),
                             max_joint_accel=np.abs(spline(dense, 2)).max(axis=0).round(2).tolist(),
                             max_accel_time_s=float(dense[np.abs(spline(dense, 2)).max(axis=1).argmax()]),
                             elbow_up=bool(all(self._elbow_up(side, q) for q in spline(dense[::24]))))
        cup_err = max(np.linalg.norm(self.cup_pose(t)[:3, 3]-self.cup_target(t)[:3, 3]) for t in dense[::12])
        pad_err = []
        for t in dense[::12]:
            self.set_time(t)
            T = matrix(kin.right_tcp_pose())
            pad_err.append(np.linalg.norm(T[:3, :3] @ self.pad_local+T[:3, 3]-self.pad_target(t)))
        out.update(cup_path_error_m=float(cup_err), pad_path_error_m=float(max(pad_err)))
        return out
