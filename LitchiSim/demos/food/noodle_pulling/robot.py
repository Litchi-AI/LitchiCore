"""Reach-checked Panda poses for the two padded grips."""

import xml.etree.ElementTree as ET

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
import trimesh

from litchisim.engine.robot.panda_contact import assemble
from litchisim.engine.robot.panda import EE_LINK, PandaURDF, transform_from_xyz_yaw


class Arm:
    def __init__(self, cfg, side):
        self.name = ('left', 'right')[side]
        self.urdf = PandaURDF(cfg['urdf'])
        self.base = transform_from_xyz_yaw(cfg['bases_m'][side], np.deg2rad(cfg['yaw_deg'][side]))
        self.nominal = np.diag([-1.,1.,-1.])
        self.yaw_preference = np.deg2rad(cfg.get('grip_yaw_deg',[0,0])[side])
        self.joints = np.array([0., -.5, 0., -2.0, 0., 1.8, .70, self.yaw_preference])
        self.position_error = 0.
        self.angle_error = 0.
        root = ET.Element('mujoco')
        ET.SubElement(root, 'asset')
        ET.SubElement(root, 'worldbody')
        self.meshes = assemble(root, {'assets': {'robot': cfg['urdf']},
            'robot': {'base_position': cfg['bases_m'][side], 'contact_friction': .65}})
        self.pad = trimesh.creation.box([.116 if side == 0 else .082, .008, .082])

    def register(self, frontend):
        for name, _, vertices, faces, colors in self.meshes:
            frontend.add_mesh(self.name+'_'+name, vertices, faces, color=(.82,.83,.84),
                              vertex_colors=colors, solid=True)
        for name in ('lower', 'upper'):
            frontend.add_mesh(self.name+'_'+name, self.pad.vertices, self.pad.faces,
                              color=(.105,.120,.126), solid=True)

    def solve(self, position, gap):
        """Solve the arm joints for a grip position and return the jaw opening."""
        lower = np.r_[self.urdf.lower+1e-5, -1.18]
        upper = np.r_[self.urdf.upper-1e-5, 1.18]
        opening = float(np.clip(gap-.003, .001, .038))
        seed = self.joints.copy()

        def residual(joints):
            pose = self.urdf.fk(joints[:7], opening, self.base)[EE_LINK]
            rotation = Rotation.from_euler('z', joints[7]).as_matrix() @ self.nominal
            return np.r_[20*(pose[:3, 3]-position),
                Rotation.from_matrix(rotation @ pose[:3,:3].T).as_rotvec(),
                .017*(joints-seed), .022*(joints[7]-self.yaw_preference)]

        fit = least_squares(residual, np.clip(seed, lower, upper), bounds=(lower, upper),
            max_nfev=75, ftol=1e-6, gtol=1e-6, xtol=1e-6)
        position_error = float(np.linalg.norm(fit.fun[:3])/20)
        angle_error = float(np.linalg.norm(fit.fun[3:6]))
        if position_error > .003 or angle_error > .065:
            raise RuntimeError(f'{self.name} Panda could not reach {position}: {position_error:.4f} m, {angle_error:.3f} rad')
        self.position_error = max(self.position_error, position_error)
        self.angle_error = max(self.angle_error, angle_error)
        self.joints = fit.x
        return opening

    def snapshot(self, frontend, position, gap):
        opening = self.solve(position, gap)
        poses = self.urdf.fk(self.joints[:7], opening, self.base)
        for name, link, *_ in self.meshes:
            pose = poses[link]
            frontend.update_pose(self.name+'_'+name, pose[:3,3], Rotation.from_matrix(pose[:3,:3]).as_quat())
        pose = poses[EE_LINK]
        orientation = Rotation.from_matrix(pose[:3,:3]).as_quat()
        for name, sign in (('lower',-1), ('upper',1)):
            pad = pose[:3,3]+pose[:3,:3] @ [0, sign*(gap+.004), -.004]
            frontend.update_pose(self.name+'_'+name, pad, orientation)
