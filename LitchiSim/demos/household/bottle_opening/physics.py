"""Native rigid cap, passive screw lead, liner preload and breakable bridges."""
from __future__ import annotations

import math
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from litchisim.engine.backend import host_mjcf as mjcf
from .bridges import BridgeMaterial, CohesiveBridges


def text(values):
    return ' '.join(str(float(value)) for value in values)


def smooth(value):
    u = np.clip(value, 0., 1.)
    return u*u*u*(10-15*u+6*u*u)


class BottleOpeningWorld:
    """A robot drives the cap solely through rigid jaw/cap contact.

    Axis-aligned threads are an initially engaged, passive helical constraint.
    Their axial overlap, rather than a timestamp, releases all six cap DOFs.
    The retained band and bottle are held by an explicit fixed bottle fixture.
    """

    def __init__(self, cfg):
        self.cfg = cfg
        self.dt = float(cfg['sim']['dt'])
        self.substeps = cfg['sim']['substeps']
        self.task = cfg['task']
        self.bottle = cfg['bottle']
        self.pitch = float(self.task['thread_pitch_m'])
        self.engagement = float(self.task['engaged_turns']) * self.pitch
        self.angle = math.radians(self.task['stroke_angle_deg'])
        self.period = float(self.task['stroke_duration_s'])
        self.axis = np.asarray(self.bottle['position_xy_m'], dtype=float)
        positive = [self.dt, self.pitch, self.engagement, self.angle, self.period,
                    self.bottle['cap_mass_kg'], self.bottle['cap_radius_m'], self.bottle['cap_height_m'],
                    cfg['seal']['compression_m'], cfg['seal']['stiffness_N_m'],
                    cfg['seal']['effective_radius_m'], self.task['final_lift_m']]
        if (not np.isfinite(positive).all() or min(positive) <= 0
                or not isinstance(self.substeps, int) or self.substeps < 1
                or self.axis.shape != (2,) or not np.isfinite(self.axis).all()
                or cfg['seal']['friction_coefficient'] < 0 or self.task['running_friction_Nm'] < 0
                or self.task['strokes'] < 1):
            raise ValueError('finite positive dimensions/timing, integer substeps and nonnegative friction are required')
        self.bridges = CohesiveBridges(BridgeMaterial(**cfg['bridges']))
        root = ET.Element('mujoco', model='bottle_opening')
        ET.SubElement(root, 'compiler', angle='radian', autolimits='true', balanceinertia='true')
        ET.SubElement(root, 'option', timestep=str(self.dt/self.substeps), gravity='0 0 -9.81',
                      integrator='implicitfast', solver='Newton', iterations='80', tolerance='1e-10', cone='elliptic')
        default = ET.SubElement(root, 'default')
        ET.SubElement(default, 'geom', friction='1.1 .0001 .00001', condim='3',
                      solref='.002 1', solimp='.95 .99 .001', margin='.00002')
        ET.SubElement(root, 'asset')
        world = ET.SubElement(root, 'worldbody')
        self.parts = []
        self.controller = None
        robot_enabled = cfg['robot']['enabled']
        if robot_enabled:
            from litchisim.engine.robot.panda_contact import assemble
            self.parts = assemble(root, cfg)
        ET.SubElement(world, 'geom', name='table_contact', type='box', pos='.22 0 .0175',
                      size='.525 .4 .0175', contype='2', conaffinity='1')
        bottle = ET.SubElement(world, 'body', name='bottle_fixture', pos=text([*self.axis, 0]))
        ET.SubElement(bottle, 'geom', name='bottle_body_contact', type='cylinder',
                      size='.032 .070', pos='0 0 .105', contype='2', conaffinity='1')
        ET.SubElement(bottle, 'geom', name='bottle_neck_contact', type='cylinder',
                      size=text([self.bottle.get('neck_radius_m', .0135),
                                 (self.bottle.get('neck_top_z_m', .222)-self.bottle.get('neck_bottom_z_m', .198))/2]),
                      pos=text([0, 0, (self.bottle.get('neck_top_z_m', .222)+self.bottle.get('neck_bottom_z_m', .198))/2]),
                      contype='2', conaffinity='5')
        center = float(self.bottle['cap_center_z_m'])
        radius, height, mass = (self.bottle[k] for k in ('cap_radius_m', 'cap_height_m', 'cap_mass_kg'))
        wall = self.bottle.get('cap_wall_m', .0025)
        lid = self.bottle.get('cap_lid_m', .0025)
        cap = ET.SubElement(world, 'body', name='cap', pos=text([*self.axis, center]))
        inertia_z = mass * (radius**2+(radius-wall)**2)/2
        inertia_xy = inertia_z/2+mass*height**2/12
        ET.SubElement(cap, 'inertial', pos='0 0 0', mass=str(mass),
                      diaginertia=text([inertia_xy, inertia_xy, inertia_z]))
        for name, axis in (('cap_x', '1 0 0'), ('cap_y', '0 1 0'), ('cap_feed', '0 0 1')):
            ET.SubElement(cap, 'joint', name=name, type='slide', axis=axis, damping='.005')
        for name, axis in (('cap_spin', '0 0 1'), ('cap_roll', '1 0 0'), ('cap_pitch', '0 1 0')):
            ET.SubElement(cap, 'joint', name=name, type='hinge', axis=axis, damping='.00005',
                          frictionloss=str(self.task['running_friction_Nm']) if name == 'cap_spin' else '0',
                          solreffriction='.002 1', solimpfriction='.999 .9999 .0001')
        # Convex shell panels retain the open bore; a single convex cylinder
        # would incorrectly fill the cap cavity during the final lift.
        count = 32
        for i in range(count):
            phi = i*2*math.pi/count
            mid = radius-wall/2
            ET.SubElement(cap, 'geom', name=f'cap_wall_{i}', type='box',
                          size=text([wall/2, mid*math.tan(math.pi/count), height/2]),
                          pos=text([mid*math.cos(phi), mid*math.sin(phi), 0]),
                          euler=text([0, 0, phi]), mass='0', contype='4', conaffinity='3')
        ET.SubElement(cap, 'geom', name='cap_lid', type='cylinder', size=text([radius, lid/2]),
                      pos=text([0, 0, height/2-lid/2]), mass='0', contype='4', conaffinity='3')
        eq = ET.SubElement(root, 'equality')
        for joint in ('cap_x', 'cap_y', 'cap_roll', 'cap_pitch'):
            ET.SubElement(eq, 'joint', name='guide_'+joint, joint1=joint,
                          polycoef='0 0 0 0 0', solref='.0005 1', solimp='.9999 .9999 .0001')
        ET.SubElement(eq, 'joint', name='thread_lead', joint1='cap_spin', joint2='cap_feed',
                      polycoef=text([0, 2*math.pi/self.pitch, 0, 0, 0]),
                      solref='.0005 1', solimp='.9999 .9999 .0001')
        self.model_xml = ET.tostring(root, encoding='unicode')
        self.model = mujoco.MjModel.from_xml_string(self.model_xml)
        self.data = mujoco.MjData(self.model)
        self.cap = self.model.body('cap').id
        self.fixed_bottle = self.model.body('bottle_fixture').id
        self.spin_q = int(self.model.joint('cap_spin').qposadr[0])
        self.spin_dof = int(self.model.joint('cap_spin').dofadr[0])
        self.feed_q = int(self.model.joint('cap_feed').qposadr[0])
        self.feed_dof = int(self.model.joint('cap_feed').dofadr[0])
        p = self.bridges.material
        azimuth = np.arange(p.count)*2*math.pi/p.count
        self.cap_anchors = np.column_stack((p.radius_m*np.cos(azimuth), p.radius_m*np.sin(azimuth),
                                             np.full(p.count, -height/2)))
        self.band_anchors = self.cap_anchors + [*self.axis, center-p.rest_length_m]
        self.released = False
        self.release_time_s = None
        self.bridge_break_time_s = None
        self.release_height = 0.0
        self.release_position = np.zeros(3)
        self.release_rotation = np.eye(3)
        self.finish_time_s = None
        self.finish_rotation = np.eye(3)
        self.release_pose_jump = 0.0
        self.bridge_torque_Nm = self.seal_torque_Nm = self.grip_torque_Nm = 0.0
        self.peak_bridge_torque_Nm = self.peak_prebreak_contact_torque_Nm = 0.0
        self.max_thread_error_m = self.max_penetration_m = self.max_tracking_error_m = 0.0
        self.peak_penetration_contact = None
        self.bilateral_contact_samples = 0
        self.trace = []
        self.events = []
        mjcf.kinematics(self.model, self.data)
        if robot_enabled:
            from litchisim.engine.robot.panda_contact import Controller
            self.controller = Controller(self.model, self.data, cfg)
            self.controller.initialize(*self.target(0))
        self.initial_cap_pose = np.r_[self.data.xpos[self.cap], self.data.xquat[self.cap]].copy()

    def bridge_points(self):
        top = self.cap_anchors @ self.data.xmat[self.cap].reshape(3, 3).T + self.data.xpos[self.cap]
        return self.band_anchors, top

    def target(self, time_s):
        opening, lift, yaw = .035, 0.0, -self.angle/2
        z = self.bottle['cap_center_z_m'] + float(self.data.qpos[self.feed_q]) - .0196
        if self.released:
            lift = self.task['final_lift_m'] * smooth((time_s-self.release_time_s-.15)/1.8)
            position = self.release_position + [0, 0, lift]
            return position, self.release_rotation, .010
        if self.finish_time_s is not None:
            extra = .35*smooth((time_s-self.finish_time_s)/.8)
            rotation = Rotation.from_euler('z', extra).as_matrix() @ self.finish_rotation
            return np.array([*self.axis, z]), rotation, .010
        if time_s < .8:
            lift = .040*(1-smooth(time_s/.8))
        else:
            cycle = max(0, min(int((time_s-.8)/self.period), self.task['strokes']-1))
            u = np.clip((time_s-.8)/self.period-cycle, 0, 1)
            if u < .13:
                opening = .035-.025*smooth(u/.13)
            elif u < .58:
                opening = .010
                yaw += self.angle*smooth((u-.13)/.45)
            elif u < .65:
                opening = .010+.025*smooth((u-.58)/.07)
                yaw += self.angle
            elif u < .73:
                yaw += self.angle
                lift = .030*smooth((u-.65)/.08)
            elif u < .93:
                yaw += self.angle*(1-smooth((u-.73)/.20))
                lift = .030
            else:
                lift = .030*(1-smooth((u-.93)/.07))
        if not self.task.get('grip_enabled', True):
            opening = .040
        if not self.task.get('turn_enabled', True):
            yaw = -self.angle/2
        rotation = Rotation.from_euler('z', yaw+math.pi/2).as_matrix() @ np.diag([1., -1., -1.])
        return np.array([*self.axis, z+lift]), rotation, opening

    def _passive_forces(self):
        m, d = self.model, self.data
        bottom, top = self.bridge_points()
        displacement = top-bottom-np.array([0, 0, self.bridges.material.rest_length_m])
        forces = self.bridges.forces(displacement)
        for point, force in zip(top, forces):
            mujoco.mj_applyFT(m, d, force, np.zeros(3), point, self.cap, d.qfrc_applied)
            # The opposite reaction acts on the explicitly clamped bottle.
            mujoco.mj_applyFT(m, d, -force, np.zeros(3), point, self.fixed_bottle, d.qfrc_applied)
        self.bridge_torque_Nm = float(-np.cross(top-d.xpos[self.cap], forces)[:, 2].sum())
        self.peak_bridge_torque_Nm = max(self.peak_bridge_torque_Nm, abs(self.bridge_torque_Nm))
        rise = float(d.qpos[self.feed_q])
        seal = self.cfg['seal']
        compression = max(0.0, seal['compression_m']-rise) if not self.released else 0.0
        normal = seal['stiffness_N_m']*compression
        d.qfrc_applied[self.feed_dof] += normal
        self.seal_torque_Nm = seal['friction_coefficient']*normal*seal['effective_radius_m']
        m.dof_frictionloss[self.spin_dof] = (self.task['running_friction_Nm'] + self.seal_torque_Nm
                                                if not self.released else 0.0)

    def _events(self):
        d = self.data
        if self.bridge_break_time_s is None and self.bridges.broken_count == self.bridges.material.count:
            self.bridge_break_time_s = float(d.time)
            self.events.append(dict(event='all_bridges_broken', time_s=float(d.time),
                                    cap_angle_rad=float(d.qpos[self.spin_q]),
                                    fracture_energy_J=float(self.bridges.dissipated_energy.sum())))
        remaining = self.engagement-float(d.qpos[self.feed_q])
        if (self.controller is not None and not self.released and self.finish_time_s is None
                and self.task['turn_enabled'] and self.task['grip_enabled']
                and 0 < remaining < .18*self.pitch/(2*math.pi)
                and self.trace and self.trace[-1]['fingers_in_contact'] == 2):
            self.finish_rotation = self.target(float(d.time))[1].copy()
            self.finish_time_s = float(d.time)
            self.events.append(dict(event='final_turn_requested', time_s=float(d.time), remaining_lead_m=remaining))
        if not self.released and float(d.qpos[self.feed_q]) >= self.engagement:
            if self.bridges.broken_count != self.bridges.material.count:
                raise RuntimeError('thread disengaged before the tamper bridges separated')
            before = d.qpos.copy()
            d.eq_active[:] = False
            self.released = True
            self.release_time_s = float(d.time)
            self.release_height = float(d.xpos[self.cap, 2])
            if self.controller is not None:
                self.release_position = d.xpos[self.controller.ee].copy()
                self.release_rotation = d.xmat[self.controller.ee].reshape(3, 3).copy()
            self.release_pose_jump = float(np.max(np.abs(d.qpos-before)))
            self.events.append(dict(event='thread_disengaged', time_s=float(d.time),
                                    rise_m=float(d.qpos[self.feed_q]), pose_jump=self.release_pose_jump))

    def _contacts(self):
        m, d = self.model, self.data
        fingers = set()
        force_N, torque = 0.0, 0.0
        scratch = np.zeros(6)
        for i, contact in enumerate(d.contact):
            b1, b2 = m.geom_bodyid[contact.geom1], m.geom_bodyid[contact.geom2]
            if self.cap not in (b1, b2):
                continue
            penetration = max(0.0, -float(contact.dist))
            if penetration > self.max_penetration_m:
                self.max_penetration_m = penetration
                self.peak_penetration_contact = dict(time_s=float(d.time),
                    geom1=m.geom(contact.geom1).name, geom2=m.geom(contact.geom2).name,
                    penetration_m=penetration)
            other = b2 if b1 == self.cap else b1
            if 'finger' not in m.body(other).name:
                continue
            mjcf.contact_force(m, d, i, scratch)
            force_world = contact.frame.reshape(3, 3).T @ scratch[:3]
            if b1 == self.cap:
                force_world = -force_world
            torque += np.cross(contact.pos-d.xpos[self.cap], force_world)[2]
            force_N += float(scratch[0])
            fingers.add(other)
        self.grip_torque_Nm = float(torque)
        self.bilateral_contact_samples += int(len(fingers) == 2)
        if self.bridge_break_time_s is None:
            self.peak_prebreak_contact_torque_Nm = max(self.peak_prebreak_contact_torque_Nm, abs(torque))
        return force_N, len(fingers)

    def observations(self):
        force, fingers = self._contacts()
        spin, rise = (float(self.data.qpos[i]) for i in (self.spin_q, self.feed_q))
        residual = rise-self.pitch*spin/(2*math.pi)
        if not self.released:
            self.max_thread_error_m = max(self.max_thread_error_m, abs(residual))
        robot_yaw = (float(Rotation.from_matrix(self.data.xmat[self.controller.ee].reshape(3, 3)).as_euler('xyz')[2])
                     if self.controller is not None else 0.0)
        return dict(time_s=float(self.data.time), cap_angle_rad=spin, cap_turns=spin/(2*math.pi), wrist_yaw_rad=robot_yaw,
                    rise_m=rise, broken_bridges=self.bridges.broken_count,
                    bridge_damage_mean=float(self.bridges.damage.mean()),
                    bridge_torque_Nm=self.bridge_torque_Nm, seal_friction_Nm=self.seal_torque_Nm,
                    contact_torque_Nm=self.grip_torque_Nm, grip_force_N=force, fingers_in_contact=fingers,
                    fracture_energy_J=float(self.bridges.dissipated_energy.sum()),
                    thread_error_m=residual if not self.released else 0.0, thread_engaged=not self.released)

    def step(self, *, bench_torque_Nm=0.0, bench_lift_N=0.0):
        if self.controller is not None and (bench_torque_Nm or bench_lift_N):
            raise ValueError('direct cap loads are restricted to robot-disabled mechanism tests')
        for _ in range(self.substeps):
            d = self.data
            d.qfrc_applied[:] = 0
            self._passive_forces()
            if self.controller is not None:
                error = self.controller.apply(*self.target(float(d.time)))
                self.max_tracking_error_m = max(self.max_tracking_error_m, error)
            else:
                torque = (bench_torque_Nm(float(d.time), float(d.qpos[self.spin_q]), float(d.qvel[self.spin_dof]))
                          if callable(bench_torque_Nm) else bench_torque_Nm)
                if not np.isfinite(torque):
                    raise ValueError('bench torque must be finite')
                d.qfrc_applied[self.spin_dof] += torque
                d.qfrc_applied[self.feed_dof] += bench_lift_N
            mjcf.advance(self.model, d, refresh=True)
            if not np.isfinite(d.qpos).all() or not np.isfinite(d.qvel).all() or d.warning.number.any():
                raise RuntimeError('native cap simulation produced a warning or nonfinite state')
            self._events()
        self.trace.append(self.observations())

    def verify(self):
        final = self.observations()
        complete = bool(self.released and self.data.time >= self.release_time_s+2.8)
        checks = dict(finite=bool(np.isfinite(self.data.qpos).all() and np.isfinite(self.data.qvel).all()),
                      thread_residual=self.max_thread_error_m < 4e-5,
                      contact_penetration=self.max_penetration_m < .001,
                      release_continuity=self.release_pose_jump == 0.0,
                      fracture_budget=float(self.bridges.dissipated_energy.sum()) <=
                          self.bridges.material.count*self.bridges.material.fracture_energy_J*(1+1e-9))
        driven = self.controller is not None and self.task['grip_enabled'] and self.task['turn_enabled']
        if driven and (complete or self.data.time >= .8+self.task['strokes']*self.period):
            checks.update(all_bridges_broken=self.bridges.broken_count == self.bridges.material.count,
                          threads_disengaged=self.released,
                          cap_removed=final['rise_m'] > .040,
                          retained_grasp=final['fingers_in_contact'] == 2,
                          bilateral_grasp=self.bilateral_contact_samples > 50,
                          grasp_tracking=self.max_tracking_error_m < .020)
        result = dict(**final, complete=complete, checks=checks, events=self.events,
                      peak_bridge_torque_Nm=self.peak_bridge_torque_Nm,
                      peak_prebreak_contact_torque_Nm=self.peak_prebreak_contact_torque_Nm,
                      maximum_thread_error_m=self.max_thread_error_m,
                      maximum_penetration_m=self.max_penetration_m,
                      peak_penetration_contact=self.peak_penetration_contact,
                      maximum_tracking_error_m=self.max_tracking_error_m)
        if not all(checks.values()):
            raise RuntimeError(f'bottle-opening verification failed: {result}')
        return result
