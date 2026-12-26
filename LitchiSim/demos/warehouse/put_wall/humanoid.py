"""Joint-limited G1 grasp and foot IK with two official Wuji hands."""

from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
import trimesh

from .dexterity import WRIST_REST, WujiHand, seal_offset


_ARM = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow",
        "wrist_roll", "wrist_pitch", "wrist_yaw")
_LEG = ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")


class DexterousG1:
    def __init__(self, path, hands):
        self.path = Path(path).expanduser().resolve()
        if not self.path.is_file():
            raise FileNotFoundError(
                f"G1 MJCF missing at {self.path}. Set assets.robot to g1_29dof_with_hand.xml."
            )
        self.model = mujoco.MjModel.from_xml_path(str(self.path))
        self.data = mujoco.MjData(self.model)
        self.wrist = self.model.body("right_wrist_yaw_link").id
        self.left_wrist = self.model.body("left_wrist_yaw_link").id
        self.right = WujiHand(hands / "right_with_mount.xml", "right")
        self.left = WujiHand(hands / "left_with_mount.xml", "left")
        self.seal = seal_offset()
        self.closure = 0.
        self.carton_grip = 0.
        joints = ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"]
        joints += [f"right_{name}_joint" for name in _ARM]
        ids = [self.model.joint(name).id for name in joints]
        self.arm_q = self.model.jnt_qposadr[ids]
        self.arm_v = self.model.jnt_dofadr[ids]
        self.lower, self.upper = self.model.jnt_range[ids].T.copy()
        self.lower[:3] = np.maximum(self.lower[:3], [-.78, -.20, -.28])
        self.upper[:3] = np.minimum(self.upper[:3], [.78, .20, .48])
        self.nominal = np.array([0., 0., .09, -.54, -.19, .13, .83, .48, 0., .02])
        # Keep the free forearm by the hip even as the right-arm IK turns the waist.
        self.data.qpos[self._position_indices([f"left_{j}_joint" for j in _ARM])] = [
            .45, .25, .18, 1.02, -.08, .03, .04
        ]
        for side in ("left", "right"):
            legs = ("hip_pitch", "knee", "ankle_pitch")
            self.data.qpos[self._position_indices([f"{side}_{j}_joint" for j in legs])] = [
                -.13, .25, -.12
            ]
        self.data.qpos[self.arm_q] = self.nominal
        mujoco.mj_kinematics(self.model, self.data)
        self.body_parts = self._visuals()
        self.parts = self.body_parts + self.right.parts + self.left.parts
        feet = [part for part in self.body_parts if "ankle_roll" in part[0]]
        sole = min(np.min(vertices @ self.rotation(body).T + self.data.xpos[body], axis=0)[2]
                   for _, body, vertices, _, _ in feet)
        self.data.qpos[2] += .002 - sole
        self.base_height = float(self.data.qpos[2])
        self.jp = np.zeros((3, self.model.nv))
        self.jr = self.jp.copy()
        self.arm = None
        self.max_error = 0.
        self.max_rotation_error = 0.
        self.max_foot_error = 0.
        self._leg_info = []
        mujoco.mj_kinematics(self.model, self.data)
        for side in ("left", "right"):
            foot = self.model.body(side + "_ankle_roll_link").id
            ids = [self.model.joint(f"{side}_{joint}_joint").id for joint in _LEG]
            q, v = self.model.jnt_qposadr[ids], self.model.jnt_dofadr[ids]
            self._leg_info.append((foot, q, v, self.model.jnt_range[ids].T.copy(),
                                   self.data.xpos[foot].copy(), self.rotation(foot).copy()))

    def _position_indices(self, names):
        return [self.model.jnt_qposadr[self.model.joint(name).id] for name in names]

    def _visuals(self):
        root = ET.parse(self.path).getroot()
        directory = self.path.parent / root.find("compiler").get("meshdir", "")
        files = {mesh.get("name"): directory / mesh.get("file") for mesh in root.findall("asset/mesh")}
        result = []
        for link in root.findall(".//body"):
            body = self.model.body(link.get("name")).id
            for geom in link.findall("geom"):
                name = geom.get("mesh")
                if geom.get("group") != "1" or not name or "_hand_" in name:
                    continue
                mesh = trimesh.load_mesh(files[name], process=True)
                position = np.fromstring(geom.get("pos", "0 0 0"), sep=" ")
                q = np.fromstring(geom.get("quat", "1 0 0 0"), sep=" ")
                vertices = Rotation.from_quat(q[[1, 2, 3, 0]]).apply(mesh.vertices) + position
                rgba = np.fromstring(geom.get("rgba", ".7 .7 .7 1"), sep=" ")
                result.append((name, body, vertices.astype(np.float32), mesh.faces.astype(np.int32), rgba[:3]))
        return result

    def rotation(self, body):
        return self.data.xmat[body].reshape(3, 3)

    @property
    def pinch(self):
        return self.data.xpos[self.wrist] + self.rotation(self.wrist) @ self.seal

    @property
    def tool(self):
        return self.pinch, Rotation.from_matrix(self.rotation(self.wrist) @ WRIST_REST.T).as_quat()

    def stance(self, base_y, dz, foot_y, foot_height):
        self.data.qpos[1] = base_y
        self.data.qpos[2] = self.base_height + dz
        for i, (foot, qadrs, vadrs, limits, home, rotation) in enumerate(self._leg_info):
            target = home + [0, foot_y[i], foot_height[i]]
            initial = self.data.qpos[qadrs].copy()

            def error(values):
                self.data.qpos[qadrs] = values
                mujoco.mj_kinematics(self.model, self.data)
                mujoco.mj_comPos(self.model, self.data)
                orientation = Rotation.from_matrix(self.rotation(foot) @ rotation.T).as_rotvec()
                return np.r_[10 * (self.data.xpos[foot] - target), .65 * orientation]

            def jacobian(_q):
                mujoco.mj_jacBody(self.model, self.data, self.jp, self.jr, foot)
                return np.vstack((10 * self.jp[:, vadrs], .65 * self.jr[:, vadrs]))

            fit = least_squares(error, initial, jac=jacobian, bounds=limits, max_nfev=16,
                                ftol=2e-7, xtol=2e-7, gtol=2e-7)
            residual = error(fit.x)
            gap = float(np.linalg.norm(residual[:3]) / 10)
            self.max_foot_error = max(self.max_foot_error, gap)
            if gap > .007 or np.linalg.norm(residual[3:]) > .055:
                raise RuntimeError(f"swing/stance foot IK exceeded tolerance by {gap:.4f} m")

    def solve(self, target, closure, pitch=0., carton_grip=0.):
        previous = self.nominal if self.arm is None else self.arm
        follow_weight = 0. if self.arm is None else .018
        self.closure = closure
        self.carton_grip = carton_grip
        wrist_target = Rotation.from_euler("y", pitch).as_matrix() @ WRIST_REST
        weights = np.array([.034, .082, .064, .012, .020, .012, .010, .014, .012, .012])

        def set_arm(q):
            self.data.qpos[self.arm_q] = q
            mujoco.mj_kinematics(self.model, self.data)
            mujoco.mj_comPos(self.model, self.data)

        def residual(q):
            set_arm(q)
            wrist_error = Rotation.from_matrix(self.rotation(self.wrist) @ wrist_target.T).as_rotvec()
            return np.r_[12 * (self.pinch - target), .65 * wrist_error,
                         weights * (q - self.nominal), follow_weight * (q - previous)]

        def jacobian(_q):
            mujoco.mj_jac(self.model, self.data, self.jp, self.jr, self.pinch, self.wrist)
            return np.vstack((12 * self.jp[:, self.arm_v], .65 * self.jr[:, self.arm_v],
                              np.diag(weights), np.eye(len(self.arm_q)) * follow_weight))

        result = least_squares(residual, previous, jac=jacobian, bounds=(self.lower, self.upper),
                               max_nfev=22, ftol=2e-6, xtol=2e-6, gtol=2e-6)
        self.arm = result.x
        set_arm(self.arm)
        error = float(np.linalg.norm(self.pinch - target))
        angle = float(Rotation.from_matrix(self.rotation(self.wrist) @ wrist_target.T).magnitude())
        self.max_error = max(self.max_error, error)
        self.max_rotation_error = max(self.max_rotation_error, angle)
        if error > .018 or angle > .22:
            raise RuntimeError(f"G1 pinch cannot reach {np.round(target, 3)}: {error:.3f} m / {angle:.3f} rad")

    def visual_poses(self):
        body = [(self.data.xpos[part].copy(), self.data.xquat[part][[1, 2, 3, 0]])
                for _, part, *_ in self.body_parts]
        left = self.left.poses(self.data.xpos[self.left_wrist], self.rotation(self.left_wrist), 0.)
        return body + self.hand_poses() + left

    def hand_poses(self):
        return self.right.poses(self.data.xpos[self.wrist], self.rotation(self.wrist),
                                self.closure, self.carton_grip)
