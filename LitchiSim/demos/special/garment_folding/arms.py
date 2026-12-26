"""Torque-controlled Panda arms with grasped or wrist-mounted textile tools."""

import xml.etree.ElementTree as ET
from itertools import pairwise
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from litchisim.engine.robot import panda_grasp as hand
from litchisim.engine.robot.panda_contact import assemble, text

URDF = (
    Path(__file__).resolve().parents[3] / "data/runtime/robots/franka_panda/panda.urdf"
)
HOME = [0.0, -0.45, 0.0, -2.32, 0.0, 1.87, 0.7854]
BASE = (-0.125, 0.615)
HEIGHT = 0.127


REACH = 0.274
PAD = 0.087
STROKE = 0.020
GRASPS = np.array([[0.120, 0.0, 0.112], [0.120, 0.0, 0.112]])
INSERT_BASE = (BASE[0] + REACH, BASE[1])


def build(dt, insert=False, *, dex=False):
    root = ET.fromstring(f"""
    <mujoco model="Sewing room">
      <compiler angle="radian" autolimits="true"/>
      <option timestep="{dt}" integrator="implicitfast" iterations="12" ls_iterations="6">
        <flag eulerdamp="enable"/>
      </option>
      <asset/>
      <worldbody>
        <geom name="worktop" pos="-.12 0 -.023" type="box" size=".83 .76 .023"
              contype="4" conaffinity="3"/>
      </worldbody>
      <actuator/>
    </mujoco>
    """)
    limits = [
        j.find("limit")
        for j in ET.parse(URDF).findall("joint")
        if j.get("type") == "revolute"
    ]
    visuals = assemble(
        root,
        {
            "assets": {"robot": URDF},
            "robot": {"base_position": [0, 0, 0], "contact_friction": 0.8},
        },
    )
    world = root.find("worldbody")
    template = world.find("body")
    world.remove(template)
    socket = template.find(".//body[@name='panda_link8']")
    socket.remove(socket.find("body"))
    base = INSERT_BASE if insert else BASE
    if dex:
        if not insert:
            raise ValueError("Dexterous heads use the board fixture")
        base = (BASE[0] + GRASPS[0, 0], BASE[1])
    for a, sign in enumerate([-1, 1]):
        arm = ET.fromstring(ET.tostring(template))
        arm.set("pos", text([base[0], sign * base[1], 0]))
        arm.set("quat", text([2**-0.5, 0, 0, -sign * 2**-0.5]))
        for el in arm.iter():
            if el.get("name"):
                el.set("name", f"a{a}_" + el.get("name"))
            if el.tag == "geom":
                el.set("contype", str(1 << a))
                el.set("conaffinity", "7")
        socket = arm.find(f".//body[@name='a{a}_panda_link8']")
        if insert:
            # Offset the spindle to give the textile heads room to turn the hem.
            # The rigid tool uses the composite inertia of its three collision parts.
            axis = sign * REACH
            for kind, size, pos, mass in (
                ("cylinder", ".033 .05", [0, 0, 0.05], 0.165),
                ("box", text([0.012, REACH / 2, 0.006]), [0, axis / 2, 0.106], 0.084),
                ("box", text([0.017, PAD, 0.012]), [0, axis, HEIGHT - 0.012], 0.167),
            ):
                ET.SubElement(
                    socket,
                    "geom",
                    type=kind,
                    size=size,
                    pos=text(pos),
                    mass=str(mass),
                    contype=str(1 << a),
                    conaffinity="7",
                )
            ET.SubElement(
                socket,
                "site",
                name=f"sole{a}",
                pos=text([0, axis, HEIGHT]),
                size=".002",
            )
        else:
            ET.SubElement(
                socket,
                "inertial",
                pos="0 0 .069",
                mass=".36",
                diaginertia=".00067 .00057 .00039",
            )
            ET.SubElement(
                socket,
                "geom",
                type="cylinder",
                size=".035 .039",
                pos="0 0 .039",
                contype=str(1 << a),
                conaffinity="7",
            )
            ET.SubElement(
                socket,
                "geom",
                type="box",
                size=".017 .043 .0245",
                pos="0 0 .1025",
                contype=str(1 << a),
                conaffinity="7",
            )
            ET.SubElement(
                socket, "site", name=f"sole{a}", pos=text([0, 0, HEIGHT]), size=".002"
            )
        for j, limit in enumerate(limits):
            u = float(limit.get("effort"))
            ET.SubElement(
                root.find("actuator"),
                "motor",
                joint=f"a{a}_panda_joint{j + 1}",
                ctrlrange=text([-u, u]),
            )
        world.append(arm)
    if dex:

        def prepare(tool, a):
            for shape in tool.findall("geom")[:-1]:
                tool.remove(shape)
            hand.part(
                tool,
                f"strut{a}",
                "box",
                [0.060, 0.0, 0.032],
                [0.072, 0.010, 0.008],
                1 << a,
                7,
                mass=".056",
            )
            hand.part(
                tool,
                f"neck{a}",
                "cylinder",
                [0.12, 0.0, 0.045],
                [0.014, 0.014],
                1 << a,
                7,
                mass=".024",
            )

        orient = [
            Rotation.from_euler("z", -sgn * np.pi / 2).as_matrix()
            @ np.diag([1.0, -1.0, -1.0])
            for sgn in (-1, 1)
        ]
        art = hand.hand_tools(root, orient, GRASPS, [0.0, 0.0], prepare)
        visuals = (visuals, art)
    m = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    if dex:
        m.dof_armature[hand.JOINTS] = np.tile(
            [0.18, 0.18, 0.16, 0.114, 0.044, 0.044, 0.038], 2
        )
    speeds = np.tile([float(limit.get("velocity")) for limit in limits], 2)
    return m, visuals, speeds


def waypoint(t, lift, pickup, insert=False, *, tuck=0.078):
    """Symmetric pick, turn, release and transfer in metres. No cloth state is prescribed."""
    extra = max(0.0, lift - 0.233) * 3.0
    keys = [
        (0.0, 0.132, 0.294, 0.137, 0),
        (0.80, 0.132, 0.294, 0.00495, 0),
        (1.0, 0.132, 0.294, 0.00495, 1),
        (1.80, 0.129, 0.194, 0.112, 1),
        (2.60, 0.133, tuck, 0.029, 1),
        (2.76, 0.133, tuck, 0.029, 0),
        (3.32, 0.133, tuck, 0.115, 0),
        (4.80, -0.235, 0.113, 0.105, 0),
        (5.42, -0.235, 0.113, 0.00495, 0),
        (5.61, -0.235, 0.113, 0.00495, 1),
        (6.87, -0.017, 0.112, 0.216, 1),
        (8.15, 0.221, 0.113, 0.032, 1),
        (8.30, 0.221, 0.113, 0.032, 0),
        (8.81, 0.186, 0.112, 0.106, 0),
        (9.31, 0.107, 0.105, 0.069, 0),
        (9.85, 0.107, 0.105, pickup, 0),
        (10.0, 0.107, 0.105, pickup, 1),
        (10.81 + extra, 0.107, 0.105, lift, 1),
        (13.2 - extra, -0.405, 0.105, lift, 1),
        (14.0, -0.455, 0.105, 0.042, 1),
        (14.17, -0.455, 0.105, 0.042, 0),
        (14.96, -0.455, 0.104, 0.181, 0),
        (15.6, -0.342, 0.21, 0.22, 0),
    ]
    if insert:
        keys = keys[:7] + [
            (4.80, -0.19, 0.113, 0.105, 0),
            (5.42, -0.19, 0.113, 0.00495, 0),
            (5.61, -0.19, 0.113, 0.00495, 1),
            (6.87, 0.038, 0.112, 0.216, 1),
            (8.15, 0.270, 0.113, 0.032, 1),
            (8.30, 0.270, 0.113, 0.032, 0),
            (8.81, 0.186, 0.112, 0.106, 0),
            (9.31, 0.127, 0.118, 0.069, 0),
            (9.85, 0.127, 0.118, pickup, 0),
            (10.0, 0.127, 0.118, pickup, 1),
            (10.91, 0.127, 0.118, lift, 1),
            (13.28, -0.431, 0.118, lift, 1),
            (14.15, -0.438, 0.118, 0.044, 1),
            (14.34, -0.438, 0.118, 0.044, 0),
            (15.13, -0.438, 0.118, 0.169, 0),
            (15.97, -0.334, 0.217, 0.20, 0),
        ]
    for k0, k1 in pairwise(keys):
        if t <= k1[0]:
            a = (t - k0[0]) / (k1[0] - k0[0])
            f = a**3 * (10 + a * (-15 + 6 * a))
            break
    else:
        f = 1.0
    x, y, z, extend = np.array(k0[1:]) * (1 - f) + np.array(k1[1:]) * f
    return np.array([[x, -y, z], [x, y, z]]), extend


def plan(m, seconds, hz=30, lift=0.233, pickup=0.0145, insert=False):
    """Offline DLS inverse kinematics for targets only, with a free redundant joint."""
    d = mj.MjData(m)
    dex = m.nq > 14
    order = hand.JOINTS if dex else slice(None)
    stride = 27 if dex else 7
    d.qpos[order] = HOME * 2
    targets = []
    jac = np.zeros((6, m.nv))
    desired = [None, None]
    for a, side in enumerate([-1, 1]):
        desired[a] = Rotation.from_euler("z", -side * np.pi / 2).as_matrix() @ np.diag(
            [1, -1, -1]
        )
    # Clear the board edges with the dexterous textile heads before regripping.
    tuck = 0.064 if dex and insert else 0.078
    for frame in range(round(seconds * hz) + 1):
        pos, extend = waypoint(frame / hz, lift, pickup, insert, tuck=tuck)
        for _ in range(50):
            mj.mj_kinematics(m, d)
            mj.mj_comPos(m, d)
            worst = 0.0
            for a in range(2):
                link = m.body(f"a{a}_panda_link8").id
                rot = d.xmat[link].reshape(3, 3)
                p = d.xpos[link] + rot @ (
                    m.body(f"palm{a}").pos if dex else m.site_pos[a]
                )
                err = np.r_[
                    pos[a] - p, Rotation.from_matrix(desired[a] @ rot.T).as_rotvec()
                ]
                worst = max(worst, np.linalg.norm(err))
                mj.mj_jac(m, d, jac[:3], jac[3:], p, link)
                sl = slice(a * stride, a * stride + 7)
                j = jac[:, sl]
                delta = j.T @ np.linalg.solve(j @ j.T + 1e-5 * np.eye(6), err)
                d.qpos[sl] += delta * min(1.0, 0.22 / (1e-9 + abs(delta).max()))
                d.qpos[sl] = np.clip(d.qpos[sl], *(m.jnt_range[sl] + [0.003, -0.003]).T)
            if worst < 1.0e-6:
                break
        if worst > 1.0e-4:
            raise ValueError(f"IK residual {worst:.6f} at {frame / hz} s: {d.qpos}")
        targets.append([*d.qpos[order], extend])
    # Joint seven rotates the flange about the tool axis. Align the long edge of the
    # sole with the hem for this pass, then return it lengthwise for the transfer.
    path = np.asarray(targets)

    def rotate(start, end):
        u = np.clip((np.arange(len(path)) / hz - start) / (end - start), 0.0, 1.0)
        return u**3 * (10.0 + u * (-15.0 + 6.0 * u))

    if insert:
        return path
    yaw = (rotate(2.95, 5.18) - rotate(8.36, 9.78)) * np.pi / 2.0
    path[:, 6] -= yaw
    path[:, 13] += yaw
    return path
