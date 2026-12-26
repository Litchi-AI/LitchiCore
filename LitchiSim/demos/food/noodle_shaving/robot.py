"""Panda FK drives the same shaving edge used by the cut and the preview."""

import xml.etree.ElementTree as ET

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
import trimesh

from litchisim.engine.robot.panda_contact import assemble
from litchisim.engine.robot.panda import EE_LINK, PandaURDF, transform_from_xyz_yaw

from .geometry import edge_polyline, shaver_mesh, unit


def smooth(x):
    u = np.clip(x, 0, 1)
    return u*u*(3-2*u)


class Strokes:
    def __init__(self, spec, dough):
        self.spec = spec
        self.dough = dough
        self.approach = spec['approach_s']
        self.shave = spec['shave_s']
        self.follow = spec['follow_s']
        self.return_time = spec['return_s']
        self.cycle = self.approach + self.shave + self.follow + self.return_time
        self.x0 = spec['entry_x_m']
        self.x1 = dough.length/2+.017
        self.paths = np.asarray(spec['strokes_m'])
        self.park_y = spec.get('park_y_m')

    def pose(self, time):
        d, s = self.dough, self.spec
        elapsed = max(0., time-s['start_s'])
        index = min(int(elapsed/self.cycle), len(self.paths)-1)
        phase = elapsed-index*self.cycle
        first_y, last_y = self.paths[index]

        def depth(x, y):
            return d.top(x, y)-s['depth_m']

        entry = np.array([self.x0, first_y, depth(self.x0, first_y)+s['reset_lift_m']])
        if phase < self.approach:
            point = entry.copy()
            point[2] -= s['reset_lift_m']*smooth(phase/self.approach)
            return d.world(point), index
        elif phase < self.approach+self.shave:
            u = (phase-self.approach)/self.shave
            progress = smooth(u)
            x = self.x0 + (self.x1-self.x0)*progress
            y = first_y+(last_y-first_y)*progress
            return d.world([x, y, depth(x, y)]), index
        else:
            finish = np.array([self.x1, last_y, depth(self.x1, last_y)])
            raised = finish + [.012, .0, .90*s['reset_lift_m']]
            follow = finish + [.075, .0, 1.14*s['reset_lift_m']]
            after_shave = phase-self.approach-self.shave
            if after_shave < self.follow:
                progress = after_shave/self.follow
                if progress < .56:
                    point = finish + smooth(progress/.56)*(raised-finish)
                else:
                    point = raised + smooth((progress-.56)/.44)*(follow-raised)
            elif index+1 < len(self.paths) or self.park_y is not None:
                other_lane = self.paths[index+1, 0] if index+1 < len(self.paths) else self.park_y
                other = np.array([self.x0, other_lane,
                    depth(self.x0, other_lane)+s['reset_lift_m']])
                point = follow + smooth((after_shave-self.follow)/self.return_time)*(other-follow)
            else:
                point = follow
        return d.world(point), -1


class ShavingArm:
    offset = np.array([0.0, 0.0, .112])

    def __init__(self, cfg, strokes):
        spec = cfg['robot']
        self.urdf = PandaURDF(spec['urdf'])
        self.opening = spec['finger_opening_m']
        self.base = transform_from_xyz_yaw(spec['base_m'], np.deg2rad(spec['yaw_deg']))
        dough_frame = strokes.dough.frame
        approach = unit(.65*dough_frame[:, 0]-.76*dough_frame[:, 2])
        y = dough_frame[:, 1]
        self.wrist = np.column_stack((np.cross(y, approach), y, approach))
        self.blade_in_wrist = self.wrist.T @ dough_frame
        self.times = np.linspace(0.0, cfg['sim']['duration'], round(cfg['sim']['duration']*40)+1)
        self.joints = []
        self.max_position_error = 0.0
        self.max_angle_error = 0.0
        q = np.array(spec['rest_q_rad'])
        lower, upper = self.urdf.lower+1e-6, self.urdf.upper-1e-6
        for time in self.times:
            tip, _ = strokes.pose(time)
            target = tip-self.wrist @ self.offset
            seed = q.copy()

            def residual(joints):
                pose = self.urdf.fk(joints, self.opening, self.base)[EE_LINK]
                return np.r_[25*(pose[:3, 3]-target),
                    Rotation.from_matrix(self.wrist @ pose[:3, :3].T).as_rotvec(), .01*(joints-seed)]

            fit = least_squares(residual, np.clip(q, lower, upper), bounds=(lower, upper),
                max_nfev=70, ftol=1e-7, xtol=1e-7, gtol=1e-7)
            q = fit.x
            error = residual(q)[:6]
            self.max_position_error = max(self.max_position_error, float(np.linalg.norm(error[:3])/25))
            self.max_angle_error = max(self.max_angle_error, float(np.linalg.norm(error[3:])))
            if self.max_position_error > .001 or self.max_angle_error > .018:
                raise ValueError(f'Panda cannot reach the shaving edge at t={time:.3f}s: {error}')
            self.joints.append(q.copy())
        self.joints = np.asarray(self.joints)

        root = ET.Element('mujoco')
        ET.SubElement(root, 'asset')
        ET.SubElement(root, 'worldbody')
        self.visuals = assemble(root, {'assets': {'robot': spec['urdf']},
            'robot': {'base_position': spec['base_m'], 'contact_friction': .6}})
        self.blade = shaver_mesh()
        self.blade.vertices = self.blade.vertices @ self.blade_in_wrist.T + self.offset
        self.edge_in_wrist = edge_polyline() @ self.blade_in_wrist.T + self.offset
        handle = trimesh.creation.capsule(radius=.0105, height=.058, count=[16, 24])
        handle.apply_translation([0, 0, .011])
        self.handle = handle
        heel = self.offset + self.blade_in_wrist @ [-.042, 0, .014]
        self.shank = trimesh.creation.cylinder(radius=.0038, sections=20, segment=[[0, 0, .033], heel])

    def poses(self, time):
        joints = np.array([np.interp(time, self.times, self.joints[:, i]) for i in range(7)])
        return self.urdf.fk(joints, self.opening, self.base)

    def edge(self, poses):
        wrist = poses[EE_LINK]
        return wrist[:3, 3] + wrist[:3, :3] @ self.offset

    def cutting_edge(self, poses):
        wrist = poses[EE_LINK]
        return self.edge_in_wrist @ wrist[:3, :3].T + wrist[:3, 3]
