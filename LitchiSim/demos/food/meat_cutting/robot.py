"""Reach-checked Panda kinematics for the fixed-grasp cutting fixture."""

from xml.etree import ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation
import trimesh

from litchisim.engine.robot.panda import ARM_JOINTS, EE_LINK, PandaURDF, transform_from_xyz_yaw
from litchisim.engine.robot.panda_contact import assemble

from .geometry import HANDLE_CENTER, HANDLE_RADIUS


class KnifeGrip:
    """The padded parallel jaws are already clamped onto the cylindrical handle."""

    # Panda Z points down. The opposed pads close along the blade normal (X).
    orientation = np.array([[0., 1., 0.], [1., 0., 0.], [0., 0., -1.]])
    pad_thickness = .007

    def __init__(self, cfg):
        spec = cfg["robot"]
        self.urdf = PandaURDF(spec["urdf"])
        self.base = transform_from_xyz_yaw(spec["base_m"], np.deg2rad(spec["yaw_deg"]))
        self.opening = HANDLE_RADIUS + self.pad_thickness
        self.seed = np.asarray(spec["rest_q_rad"], float)
        self.axes = np.asarray([self.urdf.joints[n].axis for n in ARM_JOINTS])
        self.links = [self.urdf.joints[n].child for n in ARM_JOINTS]
        self.command_error = 0.
        self.grip_error = 0.
        self.joints = self.seed.copy()
        self.spec = spec
        links = ET.parse(spec["urdf"]).getroot()
        self.mass = sum(float(links.find(f"link[@name='{name}']/inertial/mass").get("value"))
                        for name in ("panda_hand", "panda_leftfinger", "panda_rightfinger"))

    def solve(self, tip, seed):
        """Warm-start full-pose IK with analytical joint screw axes and box limits."""
        q = seed.copy()
        for _ in range(36):
            poses = self.urdf.fk(q, self.opening, self.base)
            pose = poses[EE_LINK]
            center = pose[:3, 3]
            pos = tip + HANDLE_CENTER - center
            rot = Rotation.from_matrix(self.orientation @ pose[:3, :3].T).as_rotvec()
            if np.linalg.norm(pos) < 2.e-7 and np.linalg.norm(rot) < 2.e-6:
                return q, poses
            joints = np.asarray([poses[link] for link in self.links])
            axes = np.einsum("ijk,ik->ij", joints[:, :3, :3], self.axes)
            jac = np.vstack((np.cross(axes, center - joints[:, :3, 3]).T, axes.T))
            delta = jac.T @ np.linalg.solve(jac @ jac.T + 1.e-6*np.eye(6), np.r_[pos, rot])
            delta *= min(1., .25/max(np.max(np.abs(delta)), 1.e-8))
            q = np.clip(q + delta, self.urdf.lower, self.urdf.upper)
        raise ValueError(f"Panda cannot place the clamped knife at {tip}: {pos}, {rot}")

    def commands(self, paths):
        """Feed the drive reachable edge positions obtained from the robot joints."""
        out = np.empty_like(paths)
        solved = {}
        for mode in range(paths.shape[1]):
            q = self.seed
            for i, target in enumerate(paths[:, mode]):
                key = tuple(target)
                if key not in solved:
                    joints, poses = self.solve(target, q)
                    grip = poses[EE_LINK]
                    edge = grip[:3, 3] - grip[:3, :3] @ self.orientation.T @ HANDLE_CENTER
                    self.command_error = max(self.command_error, float(np.linalg.norm(edge-target)))
                    solved[key] = joints, edge
                q, out[i, mode] = solved[key]
        return out

    def register(self, frontend):
        root = ET.fromstring("<mujoco><asset/><worldbody/></mujoco>")
        self.meshes = assemble(root, {"assets": {"robot": self.spec["urdf"]},
                                      "robot": {"base_position": self.spec["base_m"],
                                                "contact_friction": .8}})
        for name, _, vertices, faces, colors in self.meshes:
            frontend.add_mesh(name, vertices, faces, color=(.84, .85, .84),
                              vertex_colors=colors, solid=True)
        pad = trimesh.creation.box([.064, self.pad_thickness, .018])
        for name in ("left_pad", "right_pad"):
            frontend.add_mesh(name, pad.vertices, pad.faces, color=(.082, .094, .10), solid=True)

    def snapshot(self, frontend, tip):
        self.joints, poses = self.solve(tip, self.joints)
        for name, link, *_ in self.meshes:
            pose = poses[link]
            frontend.update_pose(name, pose[:3, 3], Rotation.from_matrix(pose[:3, :3]).as_quat())
        grasp = poses[EE_LINK]
        error = np.linalg.norm(grasp[:3, 3] - tip - HANDLE_CENTER)
        self.grip_error = max(self.grip_error, float(error))
        for sign, name in ((1, "left_pad"), (-1, "right_pad")):
            offset = sign*(HANDLE_RADIUS + self.pad_thickness/2)
            center = grasp[:3, 3] + grasp[:3, :3] @ [0., offset, 0.]
            frontend.update_pose(name, center, Rotation.from_matrix(grasp[:3, :3]).as_quat())
