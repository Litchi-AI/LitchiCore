"""Native FR3/Sharpa assembly, following the manual-screwdriver composition.

Robot assets remain in their original directories with their attribution.
Only robot joints receive controller torques; the tool is a separate body.
"""

from __future__ import annotations

import copy
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from litchisim.engine.backend import host_mjcf as mjcf


def text(values):
    return " ".join(str(float(x)) for x in values)


def assemble(cfg, timestep):
    carrier_path = Path(cfg["robot"]["arm_mjcf"]).resolve()
    hand_path = Path(cfg["robot"]["hand_mjcf"]).resolve()
    carrier = ET.parse(carrier_path).getroot()
    hand = ET.parse(hand_path).getroot()
    root = ET.Element("mujoco", model="scissors_cutting")
    ET.SubElement(root, "compiler", angle="radian", autolimits="true", balanceinertia="true")
    ET.SubElement(root, "option", timestep=str(timestep), gravity="0 0 -9.81",
                  integrator="implicitfast", solver="Newton", iterations="70",
                  tolerance="1e-9", cone="elliptic", impratio="10")
    default = ET.SubElement(root, "default")
    ET.SubElement(default, "joint", damping=".15", armature=".005")
    ET.SubElement(default, "geom", friction="1.2 .003 .0001", solref=".02 1",
                  solimp=".8 .95 .002", margin=".00005", condim="4")
    armclass = ET.SubElement(default, "default", {"class": "arm_hinge"})
    ET.SubElement(armclass, "joint", damping="1", armature=".03")
    meshclass = ET.SubElement(default, "default", {"class": "mesh_geom"})
    ET.SubElement(meshclass, "geom", type="mesh", group="1", density="1800",
                  contype="1", conaffinity="15", rgba=".8 .82 .85 1")
    for item in hand.find("default"):
        default.append(copy.deepcopy(item))
    assets = ET.SubElement(root, "asset")
    for item in carrier.find("asset"):
        if item.get("name", "").startswith("fr3v2_collision_"):
            clone = copy.deepcopy(item)
            clone.set("file", str((carrier_path.parent / item.get("file")).resolve()))
            assets.append(clone)
    meshdir = hand_path.parent / hand.find("compiler").get("meshdir", "")
    for item in hand.find("asset"):
        clone = copy.deepcopy(item)
        clone.set("file", str((meshdir / item.get("file")).resolve()))
        assets.append(clone)
    world = ET.SubElement(root, "worldbody")
    arm = copy.deepcopy(carrier.find(".//body[@name='left_fr3v2_link0']"))
    arm.set("pos", text(cfg["robot"]["base_position"]))
    flange = arm.find(".//body[@name='left_fr3v2_hand']")
    for child in list(flange):
        flange.remove(child)
    wave = copy.deepcopy(hand.find("worldbody/body"))
    # Same rigid flange attachment as other FR3/Sharpa demos.
    flange.append(wave)
    hand_names = [j.get("name") for j in wave.iter("joint")]
    for geom in wave.iter("geom"):
        if geom.get("contype", "1") != "0":
            geom.set("contype", "1")
            geom.set("conaffinity", "15")
            geom.set("friction", "1.5 .003 .0001")
            geom.set("solref", ".02 1")
        geom.set("mass", "0")  # vendor inertials already define each link
    world.append(arm)
    contact = ET.SubElement(root, "contact")
    parents = {child: parent for parent in arm.iter() for child in parent}
    for body in arm.iter("body"):
        if not any(int(g.get("contype", "1")) for g in body.findall("geom")):
            continue
        ancestor = parents.get(body)
        while ancestor is not None and ancestor.tag == "body":
            if any(int(g.get("contype", "1")) for g in ancestor.findall("geom")):
                ET.SubElement(contact, "exclude", body1=body.get("name"), body2=ancestor.get("name"))
                break
            ancestor = parents.get(ancestor)
    return root, hand_names


class RobotController:
    def __init__(self, model, data, hand_names, cfg):
        self.model, self.data, self.cfg = model, data, cfg
        self.palm = model.body("right_hand_C_MC").id
        self.arm_joints = np.array([model.joint(f"left_fr3v2_joint{i}").id for i in range(1, 8)])
        self.hand_joints = np.array([model.joint(name).id for name in hand_names])
        self.aq, self.ad = model.jnt_qposadr[self.arm_joints], model.jnt_dofadr[self.arm_joints]
        self.hq, self.hd = model.jnt_qposadr[self.hand_joints], model.jnt_dofadr[self.hand_joints]
        self.jp = np.zeros((3, model.nv))
        self.jr = self.jp.copy()
        self.reference = np.zeros(7)
        self.maximum_torque = 0.0

    def initialize(self, position, rotation, fingers):
        scratch = mujoco.MjData(self.model)
        scratch.qpos[:] = self.data.qpos
        scratch.qpos[self.hq] = fingers
        def error(q):
            scratch.qpos[self.aq] = q
            mujoco.mj_kinematics(self.model, scratch)
            return np.r_[10 * (scratch.xpos[self.palm] - position),
                         Rotation.from_matrix(rotation @ scratch.xmat[self.palm].reshape(3, 3).T).as_rotvec()]
        bounds = self.model.jnt_range[self.arm_joints]
        best = None
        for seed in ([0, -.4, 0, -2.1, 0, 1.7, .7], [.5, .3, -.5, -1.8, 0, 2, -.8],
                     [-.5, .7, .5, -2.2, .5, 2, .5], [1, -.8, -.5, -2.4, -1.5, 2, -1]):
            result = least_squares(error, np.clip(seed, bounds[:, 0]+.001, bounds[:, 1]-.001),
                                   bounds=(bounds[:, 0], bounds[:, 1]), max_nfev=350)
            if best is None or np.linalg.norm(result.fun) < np.linalg.norm(best.fun):
                best = result
            if np.linalg.norm(result.fun) < .002:
                break
        if np.linalg.norm(best.fun) > .02:
            raise ValueError(f"unreachable scissors grasp pose: {best.fun}")
        self.reference = best.x.copy()
        self.data.qpos[self.aq] = best.x
        self.data.qpos[self.hq] = fingers
        mjcf.kinematics(self.model, self.data)

    def apply(self, position, rotation, fingers, enabled=True):
        m, d = self.model, self.data
        mujoco.mj_jacBody(m, d, self.jp, self.jr, self.palm)
        J = np.vstack((self.jp[:, self.ad], self.jr[:, self.ad]))
        error = np.r_[position-d.xpos[self.palm],
                      Rotation.from_matrix(rotation @ d.xmat[self.palm].reshape(3, 3).T).as_rotvec()]
        wrench = np.array([2500]*3+[60]*3)*error - np.array([90]*3+[6]*3)*(J @ d.qvel[self.ad])
        null = np.eye(7) - np.linalg.pinv(J, rcond=1e-4) @ J
        torque = d.qfrc_bias[self.ad] + J.T @ wrench + null @ (
            12*(self.reference-d.qpos[self.aq])-3*d.qvel[self.ad])
        limits = np.array([87]*4+[12]*3)
        d.qfrc_applied[self.ad] = np.clip(torque, -limits, limits)
        bounds = m.jnt_range[self.hand_joints]
        fingers = np.clip(fingers, bounds[:, 0], bounds[:, 1])
        finger_torque = (self.cfg.get("finger_kp", 10)*(fingers-d.qpos[self.hq])
                         - self.cfg.get("finger_kd", .2)*d.qvel[self.hd]+d.qfrc_bias[self.hd])
        limit = float(self.cfg.get("finger_torque_limit_Nm", 1.2))
        d.qfrc_applied[self.hd] = np.clip(finger_torque, -limit, limit) if enabled else 0
        self.maximum_torque = max(self.maximum_torque, float(np.max(np.abs(d.qfrc_applied[self.hd]))))
        return float(np.linalg.norm(error[:3]))
