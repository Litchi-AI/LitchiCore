"""Shared native contact-driven Panda assembly from the attributed source URDF."""
from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
import trimesh

from litchisim.engine.backend import host_mjcf as mjcf


def text(values):
    return ' '.join(str(float(x)) for x in values)


def thread_joint(equality, turn, travel, lead, *, solref, solimp, name=None):
    """Couple two passive joints on an already engaged thread.

    One revolution of the hinge advances the slide by signed lead (m).
    The caller provides contact, drive, thread drag and stops. MuJoCo
    Warp solves the joint equality together with the other constraints.
    """
    if not np.isfinite(lead) or lead == 0:
        raise ValueError("Expected a finite nonzero lead in metres per revolution")
    attrs = {} if name is None else {"name": name}
    return ET.SubElement(
        equality,
        "joint",
        **attrs,
        joint1=turn,
        joint2=travel,
        polycoef=text([0, 2 * np.pi / lead, 0, 0, 0]),
        solref=solref,
        solimp=solimp,
    )


def origin(node):
    xyz, quat = np.zeros(3), np.array([1., 0, 0, 0])
    if node is not None:
        xyz = np.fromstring(node.get('xyz', '0 0 0'), sep=' ')
        q = Rotation.from_euler('xyz', np.fromstring(node.get('rpy', '0 0 0'), sep=' ')).as_quat()
        quat = q[[3, 0, 1, 2]]
    return dict(pos=text(xyz), quat=text(quat))


def assemble(root, cfg, *, arm_only=False):
    """Preserve source transforms, inertials, limits and collision meshes."""
    path = Path(cfg['assets']['robot']).resolve()
    urdf = ET.parse(path).getroot()
    links = {link.get('name'): link for link in urdf.findall('link')}
    children = {}
    for joint in urdf.findall('joint'):
        children.setdefault(joint.find('parent').get('link'), []).append(joint)
    assets, world = root.find('asset'), root.find('worldbody')
    visuals = []
    def visit(name, parent, joint=None):
        attrs = dict(name=name, **(origin(joint.find('origin')) if joint is not None else
                                  dict(pos=text(cfg['robot']['base_position']))))
        body = ET.SubElement(parent, 'body', attrs)
        if joint is not None and joint.get('type') != 'fixed':
            limit = joint.find('limit')
            ET.SubElement(body, 'joint', name=joint.get('name'),
                          type='slide' if joint.get('type') == 'prismatic' else 'hinge',
                          axis=joint.find('axis').get('xyz'), range=f"{limit.get('lower')} {limit.get('upper')}",
                          damping='2' if joint.get('type') == 'revolute' else '8', armature='.01')
        link = links[name]
        inertial = link.find('inertial')
        if inertial is not None and float(inertial.find('mass').get('value')) > 0:
            inertia = inertial.find('inertia')
            # The source URDF uses diagonal isotropic inertias.
            ET.SubElement(body, 'inertial', **origin(inertial.find('origin')),
                          mass=inertial.find('mass').get('value'),
                          diaginertia=' '.join(inertia.get(key) for key in ('ixx', 'iyy', 'izz')))
        for kind in ('collision', 'visual'):
            for i, item in enumerate(link.findall(kind)):
                node = item.find('geometry/mesh')
                if node is None:
                    continue
                meshpath = path.parent / node.get('filename').removeprefix('package://')
                meshname = f'{name}_{kind}_{i}'
                if kind == 'collision':
                    ET.SubElement(assets, 'mesh', name=meshname, file=str(meshpath))
                    ET.SubElement(body, 'geom', name=meshname, type='mesh', mesh=meshname,
                                  **origin(item.find('origin')), contype='1', conaffinity='2', mass='0')
                else:
                    mesh = trimesh.load(meshpath, force='mesh', process=False)
                    transform = origin(item.find('origin'))
                    xyz = np.fromstring(transform['pos'], sep=' ')
                    q = np.fromstring(transform['quat'], sep=' ')
                    R = Rotation.from_quat(q[[1, 2, 3, 0]]).as_matrix()
                    colors = np.asarray(mesh.visual.to_color().vertex_colors if mesh.visual.kind == 'texture'
                                        else mesh.visual.vertex_colors, dtype=np.float32)[:, :3]/255
                    visuals.append((meshname, name, np.asarray(mesh.vertices) @ R.T + xyz,
                                    np.asarray(mesh.faces), colors))
        # Rubber inserts are real rigid geoms attached to the dynamic jaws.
        if name in ('panda_leftfinger', 'panda_rightfinger'):
            sign = 1 if name == 'panda_leftfinger' else -1
            ET.SubElement(body, 'geom', name=name+'_pad', type='box', size='.010 .003 .009',
                          pos=text([0, -sign*.003, .027]), mass='.003',
                          contype='1', conaffinity='2', friction=text([cfg['robot']['contact_friction'], .0001, .00001]))
        if arm_only and name == "panda_link8":
            return
        for child in children.get(name, []):
            visit(child.find('child').get('link'), body, child)
    visit('panda_link0', world)
    return visuals


class Controller:
    def __init__(self, model, data, cfg):
        self.m, self.d, self.cfg = model, data, cfg
        self.joints = np.array([model.joint(f'panda_joint{i}').id for i in range(1, 8)])
        self.aq, self.ad = model.jnt_qposadr[self.joints], model.jnt_dofadr[self.joints]
        fj = np.array([model.joint(f'panda_finger_joint{i}').id for i in (1, 2)])
        self.fq, self.fd = model.jnt_qposadr[fj], model.jnt_dofadr[fj]
        self.ee = model.body('panda_grasptarget').id
        self.jp = np.zeros((3, model.nv))
        self.jr = self.jp.copy()
        self.reference = np.asarray(cfg['robot']['rest_q'], float)
        self.peak_torque = 0.
        self.rotation_limit = cfg['robot'].get('rotation_torque_limit_Nm')
        if self.rotation_limit is not None and (not np.isfinite(self.rotation_limit) or self.rotation_limit <= 0):
            raise ValueError('rotation torque limit must be finite and positive')

    def initialize(self, position, rotation, opening):
        scratch = mujoco.MjData(self.m)
        def residual(q):
            scratch.qpos[self.aq] = q
            mujoco.mj_kinematics(self.m, scratch)
            return np.r_[10*(scratch.xpos[self.ee]-position),
                         Rotation.from_matrix(rotation @ scratch.xmat[self.ee].reshape(3, 3).T).as_rotvec()]
        bounds = self.m.jnt_range[self.joints]
        best = least_squares(residual, self.reference, bounds=(bounds[:, 0], bounds[:, 1]), max_nfev=500)
        if np.linalg.norm(best.fun) > .005:
            raise ValueError(f'unreachable Panda grasp: {best.fun}')
        self.reference = best.x.copy()
        self.d.qpos[self.aq] = best.x
        self.d.qpos[self.fq] = opening
        mjcf.kinematics(self.m, self.d)

    def apply(self, position, rotation, opening):
        m, d = self.m, self.d
        mujoco.mj_jacBody(m, d, self.jp, self.jr, self.ee)
        J = np.vstack((self.jp[:, self.ad], self.jr[:, self.ad]))
        error = np.r_[position-d.xpos[self.ee],
                      Rotation.from_matrix(rotation @ d.xmat[self.ee].reshape(3, 3).T).as_rotvec()]
        wrench = np.array([3000]*3+[80]*3)*error - np.array([110]*3+[8]*3)*(J @ d.qvel[self.ad])
        if self.rotation_limit is not None:
            wrench[3:] *= min(1.0, self.rotation_limit / max(float(np.linalg.norm(wrench[3:])), 1e-30))
        null = np.eye(7)-np.linalg.pinv(J, rcond=1e-4) @ J
        torque = d.qfrc_bias[self.ad]+J.T @ wrench+null @ (8*(self.reference-d.qpos[self.aq])-3*d.qvel[self.ad])
        limits = np.array([87]*4+[12]*3)
        d.qfrc_applied[self.ad] = np.clip(torque, -limits, limits)
        limit = self.cfg['robot']['finger_force_limit_N']
        d.qfrc_applied[self.fd] = np.clip(3500*(opening-d.qpos[self.fq])-30*d.qvel[self.fd], -limit, limit)
        self.peak_torque = max(self.peak_torque, float(np.max(np.abs(d.qfrc_applied[self.ad]))))
        return float(np.linalg.norm(error[:3]))
