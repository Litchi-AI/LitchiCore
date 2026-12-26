"""Panda and Sharpa Wave workcells with aligned MJCF and visual geometry."""

import xml.etree.ElementTree as ET
from dataclasses import dataclass

import mujoco as mj
import numpy as np
import trimesh
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from litchisim.engine.backend import host_mjcf as mjcf
from . import sharpa_wave


@dataclass
class Part:
    body: int
    vertices: np.ndarray
    faces: np.ndarray
    finish: str

    def points(self, data):
        return (
            self.vertices @ data.xmat[self.body].reshape(3, 3).T + data.xpos[self.body]
        )


SIDES = ("left", "right")
FINISH = {
    "Graphite": (0.055, 0.07, 0.083),
    "Ceramic": (0.72, 0.76, 0.80),
    "Pad": (0.16, 0.20, 0.24),
}


def assemble(bases, height, decorate=None):
    """Mount two seven-axis arms, 22 joints per hand. Props follow joints 0..57."""
    xml = ET.fromstring(
        '<mujoco><compiler angle="radian"/><asset/><worldbody/><contact/><actuator/></mujoco>'
    )
    world, arm_meshes, hand_meshes, speeds = sharpa_wave.workcell(xml, bases)
    for root, base in zip(world, bases, strict=True):
        root.set("pos", sharpa_wave.text([*base[:2], height]))
    ET.SubElement(
        xml,
        "option",
        timestep=str(1 / 1920),
        integrator="implicitfast",
        cone="elliptic",
        impratio="60",
        iterations="60",
        tolerance="1e-11",
    )
    if decorate is not None:
        decorate(xml)
    model = mj.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))
    parts = []
    for side in range(2):
        for _, name, vertices, faces, colors in arm_meshes:
            if not name.startswith("panda_link"):
                continue
            # Preserve the dark inserts on the light housing.
            dark = colors[faces].mean(axis=(1, 2)) < 0.42
            if name in ("panda_link0", "panda_link7"):
                dark[:] = True
            for mask, finish in ((dark, "Graphite"), (~dark, "Ceramic")):
                if np.any(mask):
                    parts.append(
                        Part(
                            model.body(f"a{side}_{name}").id,
                            vertices,
                            faces[mask],
                            finish,
                        )
                    )
    hands = []
    for name, file, pos, q in hand_meshes:
        mesh = trimesh.load(file, force="mesh")
        vertices = Rotation.from_quat(q[[1, 2, 3, 0]]).apply(mesh.vertices) + pos
        if "elastomer" in file.name:
            finish = "Pad"
        elif name.endswith(("_VL", "_MP")) or "flange" in file.name:
            finish = "Graphite"
        else:
            finish = "Ceramic"
        hands.append(Part(model.body(name).id, vertices, mesh.faces, finish))
    return model, parts + hands, hands, np.array(speeds)


def contact_frame(model, data, hands, side):
    """Find opposed points on the complete distal meshes in the flange frame."""
    wrist = data.body(f"a{side}_panda_link8")
    tips = []
    for digit in ("thumb", "index"):
        body = model.body(f"{SIDES[side]}_{digit}_DP").id
        points = np.vstack([part.points(data) for part in hands if part.body == body])
        tips.append((points - wrist.xpos) @ wrist.xmat.reshape(3, 3))
    distances, ids = cKDTree(tips[0]).query(tips[1])
    j = np.argmin(distances)
    thumb, index = tips[0][ids[j]], tips[1][j]
    normal = (index - thumb) / distances[j]
    tangent = np.array([1.0, 0.0, 0.0]) - normal[0] * normal
    tangent /= np.linalg.norm(tangent)
    return (
        (thumb + index) / 2,
        np.column_stack([tangent, np.cross(normal, tangent), normal]),
        distances[j],
    )


def solve_wrist(model, data, side, position, orientation):
    """Compute a bounded Cartesian target in a scratch model state."""
    joints = slice(side * 29, side * 29 + 7)
    flange = data.body(f"a{side}_panda_link8")
    jacobian = np.zeros((6, model.nv))
    limits = model.jnt_range[joints] + [0.01, -0.01]
    for _ in range(60):
        mj.mj_kinematics(model, data)
        mj.mj_comPos(model, data)
        error = np.r_[
            position - flange.xpos,
            Rotation.from_matrix(orientation @ flange.xmat.reshape(3, 3).T).as_rotvec(),
        ]
        if np.linalg.norm(error) < 1e-7:
            return
        mj.mj_jacBody(model, data, jacobian[:3], jacobian[3:], flange.id)
        j = jacobian[:, joints]
        dq = j.T @ np.linalg.solve(j @ j.T + 1e-5 * np.eye(6), error)
        q = data.qpos[joints] + dq * min(1.0, 0.18 / (abs(dq).max() + 1e-12))
        data.qpos[joints] = np.clip(q, *limits.T)
    raise RuntimeError(f"unreachable wrist target {position}")


class Servo:
    """Rate and position tracking with bias compensation and bounded effort.

    The two motor arrays follow model order. Free object coordinates are
    never commanded. Additional grasp preload is a joint torque, in N m.
    """

    def __init__(self, model, speeds):
        self.model = model
        self.data = mj.MjData(model)
        self.speeds = speeds
        self.limit = model.actuator_ctrlrange[:, 1]
        kp = np.r_[[5400, 5200, 4900, 4000, 1700, 1450, 820], np.repeat(34.0, 22)]
        kp[[11, 14, 15, 18, 19, 22, 23, 24, 27, 28]] = 24.0
        kd = np.r_[
            [130, 155, 104, 95, 24, 24, 12],
            1.8 * np.sqrt(kp[7:] * model.dof_armature[7:29]),
        ]
        self.kp, self.kd = np.tile(kp, 2), np.tile(kd, 2)
        self.preload = np.zeros(58)
        self.maximum = np.zeros(3)

    def reset(self, rest):
        mj.mj_resetData(self.model, self.data)
        self.data.qpos[:58] = rest
        self.maximum.fill(0.0)
        mjcf.kinematics(self.model, self.data)

    def step(self, target, velocity):
        d = self.data
        error = target - d.qpos[:58]
        effort = d.qfrc_bias[:58] + self.kp * error + self.kd * (velocity - d.qvel[:58])
        d.ctrl[:] = np.clip(effort + self.preload, -self.limit, self.limit)
        mjcf.advance(self.model, d)
        self.maximum = np.maximum(
            self.maximum,
            [
                np.max(np.abs(d.ctrl) / self.limit),
                np.max(np.abs(d.qvel[:58]) / self.speeds),
                np.max(np.abs(error)),
            ],
        )

    def report(self):
        torque, speed, tracking = self.maximum.tolist()
        return {
            "motors": self.model.nu,
            "peak_torque_fraction": torque,
            "peak_speed_fraction": speed,
            "max_joint_error_rad": tracking,
            "motor_dt_s": self.model.opt.timestep,
        }
