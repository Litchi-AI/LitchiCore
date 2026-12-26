"""Native Panda, attached mop shaft and a swivelling contact-probed mop head."""
from __future__ import annotations

import math
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares

from litchisim.engine.robot.panda_contact import Controller, assemble, text
from .film import SurfaceFilm


def smooth(x):
    u = np.clip(x, 0., 1.)
    return u*u*u*(10-15*u+6*u*u)


class MoppingWorld:
    def __init__(self, cfg):
        self.cfg = cfg
        self.dt = float(cfg['sim']['dt'])
        self.substeps = int(cfg['sim']['substeps'])
        self.film = SurfaceFilm(cfg)
        self.pad = cfg['mop']
        self.task = cfg['task']
        self.rotation = Rotation.from_euler('y', -self.pad['lean_deg'], degrees=True).as_matrix() @ np.diag([1., -1., -1.])
        self.shaft_offset = self.rotation @ [0, 0, self.pad['shaft_length_m']]
        self.segments = []
        start = np.array([self.task['x_m'][0], self.task['lanes_y_m'][0]])
        previous = start.copy()
        time = float(self.task['approach_s'])
        index = 0
        for repeat in range(int(self.task['passes'])):
            lanes = self.task['lanes_y_m'] if repeat % 2 == 0 else list(reversed(self.task['lanes_y_m']))
            for y in lanes:
                x0, x1 = self.task['x_m'] if index % 2 == 0 else list(reversed(self.task['x_m']))
                beginning, end = np.array([x0, y]), np.array([x1, y])
                if np.linalg.norm(previous-beginning) > 1e-6:
                    self.segments.append((time, time+self.task['shift_s'], previous, beginning, 'shift'))
                    time += self.task['shift_s']
                self.segments.append((time, time+self.task['stroke_s'], beginning, end, 'wipe'))
                time += self.task['stroke_s']
                previous = end
                index += 1
        self.end_time = time
        self.last_xy = previous
        if (self.dt <= 0 or self.substeps < 1 or self.pad['shaft_length_m'] <= 0
                or not np.isfinite([self.dt, self.end_time]).all()):
            raise ValueError('positive finite timing and mop dimensions are required')
        root = ET.Element('mujoco', model='household_mopping')
        ET.SubElement(root, 'compiler', angle='radian', autolimits='true', balanceinertia='true')
        ET.SubElement(root, 'option', timestep=str(self.dt/self.substeps), gravity='0 0 -9.81',
                      integrator='implicitfast', solver='Newton', iterations='60', tolerance='1e-9', cone='elliptic')
        default = ET.SubElement(root, 'default')
        ET.SubElement(default, 'geom', solref='.006 1', solimp='.90 .98 .002',
                      friction='.4 .0001 .00001', margin='.00005', condim='3')
        ET.SubElement(root, 'asset')
        world = ET.SubElement(root, 'worldbody')
        ET.SubElement(world, 'geom', name='floor', type='plane', size='4 4 .05', contype='2', conaffinity='5')
        # Household furniture is outside the wiping workspace, but its solid
        # collision envelopes remain fixtures in the native world.
        ET.SubElement(world, 'geom', name='sofa_fixture', type='box', pos='-.35 1.40 .38',
                      size='.85 .36 .36', contype='2', conaffinity='5')
        ET.SubElement(world, 'geom', name='cabinet_fixture', type='box', pos='1.85 1.22 .46',
                      size='.26 .65 .46', contype='2', conaffinity='5')
        self.parts = assemble(root, cfg)
        ee = next(b for b in root.iter('body') if b.get('name') == 'panda_grasptarget')
        shaft = ET.SubElement(ee, 'body', name='mop_shaft')
        length = self.pad['shaft_length_m']
        ET.SubElement(shaft, 'geom', name='shaft', type='capsule', fromto=text([0, 0, -.13, 0, 0, length-.02]),
                      size='.009', mass='.18', contype='4', conaffinity='2')
        q = Rotation.from_matrix(self.rotation.T).as_quat()
        head = ET.SubElement(shaft, 'body', name='mop_head', pos=text([0, 0, length]), quat=text(q[[3, 0, 1, 2]]))
        mass = self.pad['head_mass_kg']
        width, long = self.pad['width_m'], self.pad['length_m']
        ET.SubElement(head, 'inertial', pos='0 0 .012', mass=str(mass),
                      diaginertia=text([mass*(long**2+.025**2)/12, mass*(width**2+.025**2)/12,
                                        mass*(width**2+long**2)/12]))
        for name, axis in (('mop_pitch', '0 1 0'), ('mop_roll', '1 0 0')):
            ET.SubElement(head, 'joint', name=name, type='hinge', axis=axis, range='-.65 .65',
                          pos='0 0 .025', stiffness='.03', damping='.03', frictionloss='.0001')
        ET.SubElement(head, 'geom', name='mop_backing', type='box', size=text([width/2, long/2, .008]),
                      pos='0 0 .019', mass='0', contype='4', conaffinity='2')
        contact = ET.SubElement(root, 'contact')
        self.cell_positions = []
        radius = self.pad['cell_radius_m']
        for ix in range(self.film.nx):
            for iy in range(self.film.ny):
                pos = [(ix+.5)*width/self.film.nx-width/2, (iy+.5)*long/self.film.ny-long/2, radius]
                index = len(self.cell_positions)
                self.cell_positions.append(pos)
                ET.SubElement(head, 'geom', name=f'mop_cell_{index}', type='sphere', size=str(radius),
                              pos=text(pos), mass='0', contype='4', conaffinity='2')
                ET.SubElement(contact, 'pair', name=f'floor_cell_{index}', geom1='floor', geom2=f'mop_cell_{index}',
                              condim='3', friction=text([self.pad['dry_friction']]*2+[.0001, .00001, .00001]),
                              solref='.0224 1', solimp='.3 .95 .002 .5 2')
        self.model_xml = ET.tostring(root, encoding='unicode')
        self.model = mujoco.MjModel.from_xml_string(self.model_xml)
        self.data = mujoco.MjData(self.model)
        self.head = self.model.body('mop_head').id
        self.shaft = self.model.body('mop_shaft').id
        self.floor_geom = self.model.geom('floor').id
        self.cell_geoms = np.array([self.model.geom(f'mop_cell_{i}').id for i in range(self.film.cells)])
        self.geom_to_cell = {g: i for i, g in enumerate(self.cell_geoms)}
        self.pairs = np.array([self.model.pair(f'floor_cell_{i}').id for i in range(self.film.cells)])
        self.controller = Controller(self.model, self.data, cfg)
        self.controller.initialize(*self.target(0))
        planning_model = mujoco.MjModel.from_xml_string(self.model_xml)
        planning_model.jnt_range[self.controller.joints, 0] += .10
        planning_model.jnt_range[self.controller.joints, 1] -= .10
        scratch = mujoco.MjData(planning_model)
        planner = Controller(planning_model, scratch, cfg)
        posture = self.controller.reference.copy()
        seed = posture.copy()
        bounds = planning_model.jnt_range[planner.joints]
        times = np.linspace(0, self.end_time+self.task['lift_s']+.8,
                            math.ceil((self.end_time+self.task['lift_s']+.8)*25)+1)
        references = []
        for time_s in times:
            position, rotation, _ = self.target(time_s)
            def residual(q):
                scratch.qpos[planner.aq] = q
                mujoco.mj_kinematics(planning_model, scratch)
                pose = np.r_[10*(scratch.xpos[planner.ee]-position),
                    Rotation.from_matrix(rotation@scratch.xmat[planner.ee].reshape(3, 3).T).as_rotvec()]
                return np.r_[pose, .001*(q-posture)]
            best = least_squares(residual, np.clip(seed, bounds[:, 0]+1e-8, bounds[:, 1]-1e-8),
                                 bounds=(bounds[:, 0], bounds[:, 1]), max_nfev=120)
            if np.linalg.norm(best.fun[:6]) > .004:
                for alternate in (posture, (bounds[:, 0]+bounds[:, 1])/2):
                    candidate = least_squares(residual, np.clip(alternate, bounds[:, 0]+1e-8, bounds[:, 1]-1e-8),
                        bounds=(bounds[:, 0], bounds[:, 1]), max_nfev=300)
                    if np.linalg.norm(candidate.fun[:6]) < np.linalg.norm(best.fun[:6]):
                        best = candidate
            if np.linalg.norm(best.fun[:6]) > .004:
                raise ValueError(f'unreachable mopping reference at {time_s:.3f}s: {best.fun[:6]}')
            reference = best.x.copy()
            seed = reference
            limits = self.model.jnt_range[planner.joints]
            if np.min(np.minimum(reference-limits[:, 0], limits[:, 1]-reference)) < .08:
                raise ValueError(f'mopping reference at {time_s:.3f}s approaches a robot joint limit')
            references.append(reference)
        self.reference_spline = CubicSpline(times, references, bc_type=((1, np.zeros(7)), (1, np.zeros(7))))
        self.previous_position = self.data.xpos[self.head].copy()
        self.last_forces = np.zeros(self.film.cells)
        self.time_contact_s = 0.0
        self.peak_normal_N = self.max_penetration_m = self.max_tracking_error_m = 0.0
        self.minimum_joint_margin_rad = math.inf
        self.trace = []
        from .gpu import MopDynamics
        self.gpu = MopDynamics(self)

    def head_target(self, time_s):
        xy = np.array([self.task['x_m'][0], self.task['lanes_y_m'][0]], float)
        hover = float(self.task['hover_m'])
        press = -float(self.task['press_depth_m'])
        if time_s < self.task['approach_s']:
            z = hover+(press-hover)*smooth(time_s/self.task['approach_s'])
        elif time_s >= self.end_time:
            xy = self.last_xy.copy()
            z = press+(hover-press)*smooth((time_s-self.end_time)/self.task['lift_s'])
        else:
            z = press
            for start, end, a, b, kind in self.segments:
                if start <= time_s <= end:
                    xy = a+(b-a)*smooth((time_s-start)/(end-start))
                    break
        if not self.task['contact_enabled']:
            z = hover
        return np.array([*xy, z])

    def target(self, time_s):
        head = self.head_target(time_s)
        u = np.clip((head[0]-self.task['x_m'][0])/(self.task['x_m'][1]-self.task['x_m'][0]), 0, 1)
        lower, upper = self.pad.get('lean_range_deg', [self.pad['lean_deg']]*2)
        rotation = Rotation.from_euler('y', -(lower+(upper-lower)*u), degrees=True).as_matrix() @ np.diag([1., -1., -1.])
        return head-rotation@[0, 0, self.pad['shaft_length_m']], rotation, .018

    def step(self):
        self.gpu.step()

    def reset(self):
        self.gpu.reset()
        self.peak_normal_N = self.max_penetration_m = self.max_tracking_error_m = 0.0
        self.minimum_joint_margin_rad = math.inf
        self.time_contact_s = 0.0
        self.trace.clear()
        self.gpu.observe()

    def observe(self):
        self.gpu.observe()
        position = self.previous_position
        normal = float(self.last_forces.sum())
        if self.trace and self.trace[-1]["time_s"] == self.data.time:
            return
        self.trace.append(dict(time_s=float(self.data.time), normal_force_N=normal,
                               active_contact_cells=int(np.count_nonzero(self.last_forces > .001)),
                               head_x_m=float(position[0]), head_y_m=float(position[1]),
                               head_z_m=float(position[2]), **self.film.metrics()))

    def verify(self):
        self.observe()
        self.gpu.validate()
        complete = self.data.time >= self.end_time+self.task['lift_s']+.3
        checks = dict(finite=bool(np.isfinite(self.data.qpos).all()),
                      liquid_balance=self.film.max_water_error < 1e-10,
                      pigment_balance=self.film.max_dirt_error < 1e-10,
                      penetration=self.max_penetration_m < .003,
                      joint_limits=self.minimum_joint_margin_rad > -.01,
                      tracking=self.max_tracking_error_m < .035)
        if complete and self.task['contact_enabled'] and self.task['absorption_enabled']:
            checks.update(removed=self.film.metrics()['removed_fraction'] >= self.task['minimum_removed_fraction'],
                          mop_loaded=float(self.film.dirt_load.sum()) > .5*self.film.initial_dirt,
                          contact=self.time_contact_s > 2.)
        result = dict(status='passed' if all(checks.values()) else 'failed', complete=bool(complete),
                      checks=checks, peak_normal_N=self.peak_normal_N, contact_time_s=self.time_contact_s,
                      maximum_penetration_m=self.max_penetration_m, maximum_tracking_error_m=self.max_tracking_error_m,
                      minimum_joint_margin_rad=self.minimum_joint_margin_rad, **self.film.metrics())
        if not all(checks.values()):
            raise RuntimeError(f'mopping verification failed: {result}')
        return result
