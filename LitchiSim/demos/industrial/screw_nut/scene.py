"""Contact-driven nut threading with native Panda dynamics and passive lead."""
from __future__ import annotations

import math
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

from litchisim.engine.backend import host_mjcf as mjcf
from litchisim.engine.runner import DemoSetup
from .robot import Controller, assemble, text


def smooth(value):
    u = np.clip(value, 0., 1.)
    return u*u*u*(10-15*u+6*u*u)


class NutThreadingWorld:
    def __init__(self, cfg):
        self.cfg, self.spec = cfg, cfg['task']
        self.dt = float(cfg['sim']['dt'])
        self.substeps = int(cfg['sim']['substeps'])
        self.pitch = float(self.spec['thread_pitch_m'])
        self.period = float(self.spec['stroke_duration_s'])
        self.strokes = int(self.spec['strokes'])
        self.angle = math.radians(self.spec['stroke_angle_deg'])
        if (not np.isfinite([self.dt, self.pitch, self.period, self.angle]).all() or
            min(self.dt, self.pitch, self.period, self.angle) <= 0 or self.substeps < 1 or self.strokes < 1):
            raise ValueError('positive finite timing, pitch, stroke count and angle are required')
        if not math.isclose(self.angle/(math.pi/3), round(self.angle/(math.pi/3)), abs_tol=1e-8):
            raise ValueError('hex-nut regrasp requires a multiple of 60 degrees')
        self.axis = np.asarray(self.spec['bolt_origin'], float)
        self.center_z = float(self.spec['nut_center_z'])
        self.cache = Path(cfg['assets']['cache_dir']).resolve()
        self.cache.mkdir(parents=True, exist_ok=True)
        root = ET.Element('mujoco', model='panda_nut_threading')
        ET.SubElement(root, 'compiler', angle='radian', autolimits='true', balanceinertia='true')
        ET.SubElement(root, 'option', timestep=str(self.dt/self.substeps), gravity='0 0 -9.81',
                      integrator='implicitfast', solver='Newton', iterations='80', tolerance='1e-10', cone='elliptic')
        default = ET.SubElement(root, 'default')
        ET.SubElement(default, 'geom', friction='.9 .0001 .00001', solref='.008 1', solimp='.95 .99 .001',
                      margin='.00005', condim='3')
        assets, world = ET.SubElement(root, 'asset'), ET.SubElement(root, 'worldbody')
        self.parts = assemble(root, cfg)
        bolt = trimesh.load(cfg['assets']['bolt'], force='mesh', process=False)
        nut = trimesh.load(cfg['assets']['nut'], force='mesh', process=False)
        # Source nut is authored at z=.028; use its geometrical centre locally.
        nut.vertices -= [0, 0, .028]
        nutpath = self.cache/'nut_local.obj'
        nut.export(nutpath)
        ET.SubElement(assets, 'mesh', name='nut_mesh', file=str(nutpath))
        body = ET.SubElement(world, 'body', name='nut', pos=text([*self.axis[:2], self.center_z]),
                             euler=text([0, 0, self.angle/2]))
        ET.SubElement(body, 'inertial', pos='0 0 0', mass='.06357', diaginertia='.000008 .000008 .000012')
        ET.SubElement(body, 'joint', name='nut_spin', type='hinge', axis='0 0 1',
                      damping='.0005', frictionloss=str(self.spec['thread_friction_Nm']),
                      solreffriction='.002 1', solimpfriction='.999 .9999 .0001')
        ET.SubElement(body, 'joint', name='nut_feed', type='slide', axis='0 0 1', damping='.1')
        # Outer hull contacts only robot geoms. The passive joint represents
        # aligned, already engaged threads; it has no angular/axial actuator.
        ET.SubElement(body, 'geom', name='nut_contact', type='mesh', mesh='nut_mesh',
                      mass='0', contype='2', conaffinity='1')
        eq = ET.SubElement(root, 'equality')
        ET.SubElement(eq, 'joint', joint1='nut_spin', joint2='nut_feed',
                      polycoef=text([0, 2*math.pi/self.pitch, 0, 0, 0]),
                      solref='.004 1', solimp='.9999 .9999 .0001')
        # Explicit fixtures: a pedestal and bolt head held by a clamp.
        table = trimesh.creation.box([1.05, .8, .035])
        table.apply_translation([.22, 0, .0175])
        pedestal = trimesh.creation.box([.10, .10, self.axis[2]-.035])
        pedestal.apply_translation([*self.axis[:2], (.035+self.axis[2])/2])
        self.static = [('table', table, (.18, .23, .27)),
                       ('fixture', pedestal, (.29, .32, .36)),
                       ('bolt', bolt, (.36, .39, .43))]
        ET.SubElement(world, 'geom', name='table_contact', type='box', pos='.22 0 .0175',
                      size='.525 .4 .0175', contype='2', conaffinity='1')
        ET.SubElement(world, 'geom', name='fixture_contact', type='box',
                      pos=text([*self.axis[:2], (.035+self.axis[2])/2]),
                      size=text([.05, .05, (self.axis[2]-.035)/2]), contype='2', conaffinity='1')
        self.model_path = self.cache/'scene.xml'
        ET.ElementTree(root).write(self.model_path)
        self.model = mujoco.MjModel.from_xml_path(str(self.model_path))
        self.data = mujoco.MjData(self.model)
        self.nut = self.model.body('nut').id
        self.spin_q = int(self.model.joint('nut_spin').qposadr[0])
        self.feed_q = int(self.model.joint('nut_feed').qposadr[0])
        self.controller = Controller(self.model, self.data, cfg)
        self.controller.initialize(*self.target(0)[:3])
        self.nut_mesh = nut
        self.trace = []
        self.peak_force = 0.
        self.contact_samples = 0
        self.worst_tracking = 0.
        self.max_thread_error = 0.
        self.max_penetration = 0.
        self.minimum_limit_margin = math.inf

    def target(self, time_s):
        cycle_time = max(0., time_s-.8)
        cycle = min(int(cycle_time/self.period), self.strokes-1)
        u = np.clip(cycle_time/self.period-cycle, 0, 1)
        # settle/close, turn, open, retract, return, approach; all continuous.
        yaw = self.angle/2
        opening, lift = .032, 0.
        if time_s < .8:
            lift = .035*(1-smooth(time_s/.8))
        elif cycle_time < self.strokes*self.period:
            if u < .15:
                opening = .032-(.032-.018)*smooth(u/.15)
            elif u < .47:
                opening = .018
                yaw -= self.angle*smooth((u-.15)/.32)
            elif u < .55:
                yaw -= self.angle
                opening = .018+.014*smooth((u-.47)/.08)
            elif u < .65:
                yaw -= self.angle
                lift = .025*smooth((u-.55)/.10)
            elif u < .90:
                yaw -= self.angle*(1-smooth((u-.65)/.25))
                lift = .025
            else:
                lift = .025*(1-smooth((u-.90)/.10))
        else:
            lift = .055*smooth((cycle_time-self.strokes*self.period)/.8)
        if not self.spec.get('grip_enabled', True):
            opening = .038
        if not self.spec.get('turn_enabled', True):
            yaw = self.angle/2
        # Measured feed sets grasp height. There is no nut pose assignment.
        z = self.center_z + float(self.data.qpos[self.feed_q]) if hasattr(self, 'data') else self.center_z
        position = np.array([*self.axis[:2], z-.0196+lift])
        rotation = Rotation.from_euler('z', yaw+math.pi/2).as_matrix() @ np.diag([1., -1., -1.])
        return position, rotation, opening, cycle, u

    def observations(self):
        m, d = self.model, self.data
        force, fingers = 0., set()
        scratch = np.zeros(6)
        for contact_id, contact in enumerate(d.contact):
            b1, b2 = m.geom_bodyid[contact.geom1], m.geom_bodyid[contact.geom2]
            if self.nut not in (b1, b2):
                continue
            other = b2 if b1 == self.nut else b1
            if 'finger' not in m.body(other).name:
                continue
            mjcf.contact_force(m, d, contact_id, scratch)
            force += float(scratch[0])
            fingers.add(other)
            self.max_penetration = max(self.max_penetration, max(0., -float(contact.dist)))
        self.peak_force = max(self.peak_force, force)
        self.contact_samples += int(len(fingers) == 2)
        spin, feed = float(d.qpos[self.spin_q]), float(d.qpos[self.feed_q])
        self.max_thread_error = max(self.max_thread_error, abs(feed-self.pitch*spin/(2*math.pi)))
        q = d.qpos[self.controller.aq]
        limits = m.jnt_range[self.controller.joints]
        self.minimum_limit_margin = min(self.minimum_limit_margin, float(np.min(np.minimum(q-limits[:, 0], limits[:, 1]-q))))
        return dict(time_s=float(d.time), nut_angle_rad=spin, nut_turns=-spin/(2*math.pi),
                    descent_m=-feed, thread_error_m=feed-self.pitch*spin/(2*math.pi),
                    grip_force_N=force, fingers_in_contact=len(fingers),
                    position_error_m=self.worst_tracking)

    def step(self):
        for _ in range(self.substeps):
            self.data.qfrc_applied[:] = 0
            target = self.target(float(self.data.time))
            error = self.controller.apply(*target[:3])
            self.worst_tracking = max(self.worst_tracking, error)
            mjcf.advance(self.model, self.data)
            if not np.isfinite(self.data.qpos).all() or self.data.warning.number.any():
                raise RuntimeError('native simulation produced a warning or nonfinite state')
        self.trace.append(self.observations())

    def verify(self):
        final = self.trace[-1] if self.trace else self.observations()
        complete = self.data.time >= .8+self.strokes*self.period+.8-1e-5
        expected = self.strokes*self.angle/(2*math.pi)
        checks = dict(finite=bool(np.isfinite(self.data.qpos).all()),
                      thread_error=self.max_thread_error < 2e-5,
                      joint_limits=self.minimum_limit_margin > -.005,
                      contact_penetration=self.max_penetration < .001,
                      grasp_tracking=self.worst_tracking < .015)
        if complete and self.spec.get('grip_enabled', True) and self.spec.get('turn_enabled', True):
            checks['completed_turns'] = .85*expected < final['nut_turns'] < 1.1*expected
            checks['bilateral_contact'] = self.contact_samples > 100
            hold = [s['nut_turns'] for s in self.trace if s['time_s'] > .8+self.strokes*self.period+.3]
            checks['released_hold'] = bool(hold) and max(hold)-min(hold) < .005
        result = dict(**final, complete=complete, checks=checks,
                      peak_contact_force_N=self.peak_force, max_thread_error_m=self.max_thread_error,
                      max_penetration_m=self.max_penetration, minimum_joint_limit_margin_rad=self.minimum_limit_margin,
                      peak_arm_torque_Nm=self.controller.peak_torque)
        if not all(checks.values()):
            raise RuntimeError(f'nut-threading verification failed: {result}')
        return result

    def register(self, frontend):
        for name, _, vertices, faces, colors in self.parts:
            frontend.add_mesh(name, vertices, faces, color=(.78, .80, .82), vertex_colors=colors, solid=True)
        for name, mesh, color in self.static:
            frontend.add_mesh(name, mesh.vertices, mesh.faces, color=color, solid=True)
        frontend.add_mesh('nut', self.nut_mesh.vertices, self.nut_mesh.faces, color=(.60, .63, .66), solid=True)
        for name in ('panda_leftfinger', 'panda_rightfinger'):
            geom = self.model.geom(name+'_pad')
            pad = trimesh.creation.box(2*self.model.geom_size[geom.id])
            frontend.add_mesh(name+'_pad', pad.vertices, pad.faces, color=(.045, .055, .065), solid=True)

    def snapshot(self, frontend, time_s):
        del time_s
        # Newton integration leaves Cartesian caches at the preceding state; refresh them.
        mjcf.kinematics(self.model, self.data)
        for name, body, *_ in self.parts:
            index = self.model.body(body).id
            q = self.data.xquat[index]
            frontend.update_pose(name, self.data.xpos[index], q[[1, 2, 3, 0]])
        for name, _, _ in self.static:
            frontend.update_pose(name, self.axis if name == 'bolt' else np.zeros(3), [0, 0, 0, 1])
        q = self.data.xquat[self.nut]
        frontend.update_pose('nut', self.data.xpos[self.nut], q[[1, 2, 3, 0]])
        for name in ('panda_leftfinger', 'panda_rightfinger'):
            index = self.model.geom(name+'_pad').id
            frontend.update_pose(name+'_pad', self.data.geom_xpos[index],
                                 Rotation.from_matrix(self.data.geom_xmat[index].reshape(3, 3)).as_quat())
        # Refreshing kinematics rebuilds contacts without solving their forces.
        # Report the last solved sample without counting contacts a second time.
        if self.trace:
            for name, value in self.trace[-1].items():
                frontend.update_scalar(name, value)


def build(cfg):
    world = NutThreadingWorld(cfg)
    return DemoSetup(dt=world.dt, duration=float(cfg['sim']['duration']), every=int(cfg['render']['every']),
                     register=world.register, snapshot=world.snapshot, step=lambda t, inputs: world.step(),
                     verify=world.verify, runtime_backend=world)
