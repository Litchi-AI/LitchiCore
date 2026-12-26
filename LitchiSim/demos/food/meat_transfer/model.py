"""Torque driven Panda / Wuji pair and a single floating cleaver."""

import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from litchisim.engine.robot import panda_grasp as hand
from litchisim.engine.robot.panda_contact import assemble, text
from litchisim.engine.robot.panda_pair import PANDA_URDF as URDF

BASE = ((-0.157, 0.644, -np.pi / 2), (0.582, -0.038, np.pi))
HEIGHT = 0.012
BOARD = (-0.011788634855164558, -0.041588186577619174, 0.163)
BOWL = (-0.27601941218580756, 0.022410035263671628)
FLOOR = -0.106
RIM = 0.11207283788340246
BED = 0.07124180676656384
WALL = 0.12855056296130143
SPAN = 0.182
WIDTH = 0.107
GRIP = np.array([0.027, 0.175, 0.08])


def ry(angle):
    return Rotation.from_euler("y", angle, degrees=True).as_matrix()


TWIST = ry(42.0)
ORIENT = [
    Rotation.from_euler("z", yaw).as_matrix() @ np.diag([1.0, -1.0, -1.0])
    for x, y, yaw in BASE
]


def wedge():
    from scipy.spatial import ConvexHull

    v = np.array(
        [
            (x, y, z)
            for y in (-0.5 * SPAN, 0.5 * SPAN)
            for x, z in (
                (-0.00008, 0.0),
                (0.00008, 0.0),
                (0.0021, 0.016),
                (0.0021, WIDTH),
                (-0.00028, WIDTH),
            )
        ]
    )
    hull = ConvexHull(v)
    t = hull.simplices.copy()
    a, b, c = v[t].transpose(1, 0, 2)
    flip = (np.cross(b - a, c - a) * hull.equations[:, :3]).sum(1) < 0.0
    t[flip, 1:3] = t[flip, 2:0:-1]
    return v, t


def fingers(m):
    pose = hand.finger_targets(m)
    rest = hand.OPEN.copy()
    rest[:4] = [-0.22, 0.54, 0.40, 0.26]
    rest[4:] = np.tile([0.3, 0.0, 0.28, 0.1], 4)
    pose[0, 20:] = 0.0
    pose[1, 20:] = np.clip(rest, *(m.jnt_range[hand.DIGITS[20:]] + [0.001, -0.001]).T)
    return pose


def build(dt=0.002):
    root = ET.fromstring(f"""<mujoco model="Butcher station">
    <compiler angle="radian" autolimits="true"/>
    <option timestep="{dt}" integrator="implicitfast" iterations="22" ls_iterations="45" impratio="14" cone="elliptic"/>
    <default><geom solref=".004 1" solimp=".94 .99 .0005"/></default>
    <asset/><worldbody/><actuator/></mujoco>""")
    world = root.find("worldbody")
    main = assemble(
        root,
        {
            "assets": {"robot": URDF},
            "robot": {"base_position": [0.0] * 3, "contact_friction": 0.8},
        },
    )
    template = world.find("body")
    world.remove(template)
    socket = template.find(".//body[@name='panda_link8']")
    socket.remove(socket.find("body"))
    art = {}
    limits = [
        j.find("limit")
        for j in ET.parse(URDF).findall("joint")
        if j.get("type") == "revolute"
    ]
    for a, (x, y, yaw) in enumerate(BASE):
        arm = ET.fromstring(ET.tostring(template))
        arm.set("pos", text([x, y, HEIGHT]))
        arm.set("quat", hand.quat(Rotation.from_euler("z", yaw).as_matrix()))
        for el in arm.iter():
            if el.get("name"):
                el.set("name", f"a{a}_" + el.get("name"))
            if el.tag == "geom":
                el.set("contype", str(1 << a))
                el.set("conaffinity", "7")
        for k, lim in enumerate(limits):
            cap = float(lim.get("effort"))
            ET.SubElement(
                root.find("actuator"),
                "motor",
                joint=f"a{a}_panda_joint{k + 1}",
                ctrlrange=text([-cap, cap]),
            )
        link = arm.find(f".//body[@name='a{a}_panda_link8']")
        palm = hand.attach(
            root, link, a, ORIENT[a], np.zeros(3), 0.0 if a else -np.pi / 2, art
        )
        if a:
            for g in palm.findall("geom"):
                palm.remove(g)
            mount = palm.find("body")
            mount.set("pos", "0 0 0")
            mount.set("quat", "1 0 0 0")
            palm.set("pos", text(-ORIENT[a].T @ [0.0, 0.0, 0.050]))
            hand.part(
                palm,
                "rest1_mount",
                "box",
                [0.0, 0.0, 0.024],
                [0.019, 0.019, 0.025],
                64,
                5,
                mass=".08",
            )
        else:
            # Polished edge guides allow the released knife to slip out of the palm.
            for pad in palm.findall("geom"):
                if pad.get("name", "").startswith(("rest0_lip", "rest0_end")):
                    pad.attrib.update(priority="1", friction=".08 .0001 .00001")
        world.append(arm)

    def counter(n, k, p, h, **attrs):
        ET.SubElement(
            world,
            "geom",
            name=n,
            type=k,
            pos=text(p),
            size=text(h),
            contype="4",
            conaffinity="227",
            **attrs,
        )

    counter(
        "block",
        "cylinder",
        [*BOARD[:2], FLOOR * 0.5],
        [BOARD[2], -FLOOR * 0.5],
        friction=".18 .001 .00005",
    )
    counter("counter", "box", [0.0, 0.0, FLOOR - 0.018], [0.88, 0.84, 0.018])
    for j in range(16):
        a = j * np.pi / 8
        counter(
            f"rim{j}",
            "capsule",
            [*BOWL, FLOOR + WALL] + np.array([RIM * np.cos(a), RIM * np.sin(a), 0.0]),
            [0.003, 0.027],
            quat=hand.quat(Rotation.from_euler("ZX", [a, np.pi / 2]).as_matrix()),
        )
    tool = ET.SubElement(world, "body", name="cleaver")
    ET.SubElement(tool, "freejoint", name="knife")
    ET.SubElement(tool, "site", name="edge", size=".001")
    v, f = wedge()
    ET.SubElement(
        root.find("asset"),
        "mesh",
        name="blade",
        vertex=text(v.ravel()),
        face=" ".join(str(j) for j in f.ravel()),
    )
    ET.SubElement(
        tool,
        "geom",
        type="mesh",
        mesh="blade",
        mass=".146",
        name="steel",
        contype="8",
        conaffinity="103",
        friction=".14 .001 .0001",
    )

    def part(n, pos, h, mass, rot=TWIST):
        hand.part(
            tool,
            "handle0_" + n,
            "box",
            pos,
            h,
            128,
            127,
            quat=hand.quat(rot),
            mass=str(mass),
        )

    part("bar", GRIP, [0.014, 0.054, 0.012], 0.074)
    part("pommel", GRIP + [0.0, 0.061, -0.007], [0.008, 0.007, 0.005], 0.021)
    part("ferrule", GRIP - [0.0, 0.061, 0.007], [0.008, 0.007, 0.005], 0.014)
    part("tang", [0.014, 0.098, 0.075], [0.015, 0.009, 0.005], 0.018, np.eye(3))
    ET.SubElement(tool, "site", name="heel", size=".001", pos="0 .091 0")
    m = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    m.dof_armature[hand.JOINTS] = np.tile(
        [0.18, 0.18, 0.16, 0.114, 0.044, 0.044, 0.038], 2
    )
    return m, (main, art), np.tile([float(j.get("velocity")) for j in limits], 2)
