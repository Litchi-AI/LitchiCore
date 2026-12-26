"""Panda arms with two opposed Wuji hands on raised bases."""

import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from litchisim.engine.robot import panda_grasp as hand
from litchisim.engine.robot.panda_contact import assemble, text

URDF = (
    Path(__file__).resolve().parents[3] / "data/runtime/robots/franka_panda/panda.urdf"
)
BASE = [(-0.59, -0.115, 0.0), (0.59, 0.115, np.pi)]
PLINTH = 0.30
ORIENT = [
    Rotation.from_euler("z", b[2]).as_matrix() @ np.diag([1.0, -1.0, -1.0])
    for b in BASE
]
CARTON = 4
FINGERS = 99
# Opposed tactile faces fitted on each Wuji distal mesh at the pinch.
OPEN = (
    [
        0.5085559,
        -0.2427653,
        1.4760206,
        -0.3273835,
        -0.4746026,
        0.1688876,
        1.9819131,
        0.9622424,
    ],
    [
        0.5192125,
        -0.2978559,
        1.4740961,
        -0.2727877,
        -0.473534,
        0.1706078,
        1.9814695,
        0.962279,
    ],
)
CLOSED = (
    [
        0.2497006,
        0.0693278,
        1.451233,
        -0.2650417,
        -0.2285061,
        0.2023275,
        2.0052343,
        0.9203482,
    ],
    [
        0.3019944,
        -0.0020545,
        1.4491612,
        -0.2601463,
        -0.2275187,
        0.2044221,
        2.0045763,
        0.9203642,
    ],
)


def targets(m):
    pose = np.empty((2, 40))
    for a in range(2):
        start = 20 * a
        pose[:, start : start + 8] = OPEN[a], CLOSED[a]
        pose[:, start + 8 : start + 20] = np.tile([1.32, 0.085, 1.48, 1.04], 3)
        # Clear the thumb during the initial spread and the right regrasp.
        pose[:, start + 8 : start + 12] = [1.36134, 0.16453, 1.78023, 0.96908]
        pose[:, start + 17] = 0.197
    return np.clip(pose, *(m.jnt_range[hand.DIGITS] + [0.001, -0.001]).T)


def add(parent, name, kind, p, h, group, mask, mass=0.0, mu=0.45, **attrs):
    return ET.SubElement(
        parent,
        "geom",
        name=name,
        type=kind,
        pos=text(p),
        size=text(h),
        contype=str(group),
        conaffinity=str(mask),
        mass=str(mass),
        friction=text([mu, 0.0005, 0.00005]),
        **attrs,
    )


def pad_geometry(root, palm, art, side):
    # The distal shell and the pressure sensor share a local frame. Use
    # support points from both surfaces, including the inclined working face.
    import trimesh as tm

    i = np.arange(2048)
    z = (i + 0.5) * 2.0 / len(i) - 1.0
    r = np.sqrt(1.0 - z * z)
    a = i * np.pi * (3.0 - np.sqrt(5.0))
    normals = np.stack([r * np.cos(a), r * np.sin(a), z])
    for digit in (side + "_thumb", side + "_index_finger"):
        name = digit + "_distal"
        data = np.vstack(
            [
                tm.load_mesh(art[digit + s]).vertices
                for s in ("_distal", "_tip_sensor_frame")
            ]
        )
        ends = np.unique((data @ normals).argmax(axis=0))
        ET.SubElement(
            root.find("asset"), "mesh", name=name, vertex=text(data[ends].ravel())
        )
        g = palm.find(f".//geom[@name='skin_{name}']")
        g.attrib.pop("fromto")
        g.attrib.pop("size")
        g.set("type", "mesh")
        g.set("mesh", name)


def robots(root, world):
    model = assemble(
        root,
        {
            "assets": {"robot": URDF},
            "robot": {"base_position": [0.0, 0.0, 0.0], "contact_friction": 0.8},
        },
    )
    template = world.find("body")
    world.remove(template)
    socket = template.find(".//body[@name='panda_link8']")
    socket.remove(socket.find("body"))
    art = {}
    for a, (x, y, yaw) in enumerate(BASE):
        arm = ET.fromstring(ET.tostring(template))
        arm.set("pos", text([x, y, PLINTH]))
        arm.set("quat", hand.quat(Rotation.from_euler("z", yaw).as_matrix()))
        for el in arm.iter():
            if el.get("name"):
                el.set("name", f"a{a}_" + el.get("name"))
            if el.tag == "geom":
                el.set("contype", str(1 << a))
                el.set("conaffinity", str(31))
        for k in range(7):
            cap = 87 if k < 4 else 12
            ET.SubElement(
                root.find("actuator"),
                "motor",
                joint=f"a{a}_panda_joint{k + 1}",
                ctrlrange=f"{-cap} {cap}",
            )
        link = arm.find(f".//body[@name='a{a}_panda_link8']")
        palm = hand.attach(root, link, a, ORIENT[a], np.zeros(3), 0.0, art)
        pad_geometry(root, palm, art, ("l", "r")[a])
        sign = 1.0 if a else -1.0
        rot = Rotation.from_euler(
            "ZX", [-90.0 - sign * 77.0, -sign * 52.0], degrees=True
        ).as_matrix()
        origin = -rot @ np.array([0.017, 0.0318 * sign, -0.140])
        for g in palm.findall("geom"):
            palm.remove(g)
        mount = palm.find("body")
        mount.set("pos", text(origin))
        mount.set("quat", hand.quat(rot))
        palm.set("pos", text(-ORIENT[a].T @ (origin + [0.0, 0.0, 0.042])))
        hand.part(
            palm,
            f"rest{a}_mount",
            "box",
            origin + [0.0, 0.0, 0.022],
            [0.018, 0.018, 0.021],
            32 << a,
            127 ^ (32 << a) ^ (1 << a),
            mass=".068",
        )
        world.append(arm)
    return model, art


def build(dt=0.001):
    root = ET.fromstring(f"""<mujoco model="Carton knot">
    <compiler angle="radian" autolimits="true"/>
    <option timestep="{dt}" integrator="implicitfast" iterations="28" ls_iterations="48" impratio="35" cone="elliptic"/>
    <default><geom solref=".003 1" solimp=".94 .99 .0005"/></default>
    <asset/><worldbody/><actuator/></mujoco>""")
    world = root.find("worldbody")
    visual = robots(root, world)
    add(world, "bench", "box", [0.0, 0.0, -0.022], [0.92, 0.6, 0.022], CARTON, FINGERS)
    m = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    m.dof_armature[hand.JOINTS] = np.tile(
        [0.18, 0.18, 0.16, 0.114, 0.044, 0.044, 0.038], 2
    )
    speeds = [
        float(j.find("limit").get("velocity"))
        for j in ET.parse(URDF).findall("joint")
        if j.get("type") == "revolute"
    ]
    return m, visual, np.tile(speeds, 2)
