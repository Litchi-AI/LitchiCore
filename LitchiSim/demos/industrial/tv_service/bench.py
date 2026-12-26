"""Service fixtures, passive workpieces and two URDF Panda manipulators."""

import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from litchisim.engine.robot import panda_grasp as hand
from litchisim.engine.robot.panda_contact import assemble, text, thread_joint

ROBOT = (
    Path(__file__).resolve().parents[3] / "data/runtime/robots/franka_panda/panda.urdf"
)
ARMATURE = [0.18, 0.18, 0.16, 0.114, 0.044, 0.044, 0.038]
# Coordinates in the workpiece frame. At zero angle the service face is up.
BRACKETS = [[-0.133, -0.045, 0.038], [0.133, -0.045, 0.038]]
PADS = np.array(
    [
        [-0.087, -0.069, 0.007],
        [0.086, -0.069, 0.007],
        [-0.092, -0.052, -0.007],
        [0.079, -0.052, -0.007],
    ]
)
PROBE = np.array([-0.020, -0.020, -0.075])
TIP = 0.0016
PITCH = 0.0015
TRAVEL = 0.0030
HEAD = 0.003


# Each tool frame is coincident with the centre of the eye or the free bit tip.
def layout(tv):
    if tv:
        return (
            [(-0.766, -0.045, 0.0), (0.166, 0.572, -np.pi / 2)],
            np.array([0.0, 0.145, 0.057]),
            np.array([-0.329, -0.237, 0.0]),
        )
    return (
        [(-0.646, -0.045, 0.0), (0.576, 0.054, np.pi)],
        np.array([0.0, 0.0, 0.162]),
        np.array([-0.201, -0.108, 0.0]),
    )


def geom(parent, name, kind, pos, size, group, mask, mass=0.0, **kw):
    return ET.SubElement(
        parent,
        "geom",
        name=name,
        type=kind,
        pos=text(pos),
        size=text(size),
        contype=str(group),
        conaffinity=str(mask),
        mass=str(mass),
        **kw,
    )


def body(parent, name, pos=(0, 0, 0)):
    return ET.SubElement(parent, "body", name=name, pos=text(pos))


def quat(a):
    return text(Rotation.from_matrix(a).as_quat()[[3, 0, 1, 2]])


def grip(tv, a):
    if tv:
        return np.array([-0.052, 0.0, 0.106] if a == 0 else [0.0, 0.0, 0.183])
    return np.array([-0.049, 0.0, 0.105] if a == 0 else [0.0, 0.0, 0.126])


def tool(link, a, R, tv, world, root, art):
    G = grip(tv, a)
    palm = hand.attach(root, link, a, R, G, 0.0, art)
    if tv and a == 0:
        # The long eye transmits an overturning moment around the handle.
        # Two additional firm pads support the centre of the palm rail.
        for j, side in enumerate([-1.0, 1.0]):
            pad = hand.part(
                palm,
                f"rest0_brace{j}",
                "sphere",
                G + [0.0, side * 0.011, 0.017],
                [0.005],
                32,
                94,
                mass=".003",
                priority="1",
            )
            pad.set("solref", ".0028 1")
            pad.set("solimp", ".94 .99 .0006")
    mount = body(world, f"tool{a}")
    ET.SubElement(mount, "freejoint", name=f"free{a}")
    hand.handle(mount, a, G)
    ET.SubElement(mount, "site", name=f"tcp{a}", size=".001")

    def shape(name, t, center, size, mass, **kw):
        return geom(mount, name, t, center, size, 1 << a, 31, mass, **kw)

    if a == 0:
        shape("socket", "cylinder", [-0.048, 0.0, 0.043], [0.013, 0.008], 0.016)
        shape("fork", "box", [-0.024, 0.0, 0.036], [0.034, 0.010, 0.009], 0.031)
        for k, sign in enumerate([-1, 1]):
            shape(
                f"eye{k}",
                "box",
                [0.0, sign * 0.014, 0.0],
                [0.011, 0.0034, 0.018],
                0.010,
                friction=".14 .0001 .0001",
            )
            shape(
                f"eye{k + 2}",
                "box",
                [0.0, 0.0, sign * 0.014],
                [0.011, 0.0106, 0.0034],
                0.010,
                friction=".14 .0001 .0001",
            )
        shape("bridge", "box", [0.0, 0.0, 0.022], [0.011, 0.008, 0.005], 0.012)
    if not tv:
        base = PROBE if a == 0 else np.zeros(3)
        h = 0.076 if a == 0 else 0.075
        shape(
            f"pen{a}",
            "cylinder",
            base + [0.0, 0.0, h * 0.5 + 0.018],
            [0.008, h * 0.5 - 0.012],
            0.058,
        )
        pin = body(mount, f"spring{a}", base)
        ET.SubElement(
            pin,
            "joint",
            name=f"stroke{a}",
            type="slide",
            axis="0 0 1",
            range="0 .007",
            stiffness="550",
            damping="4.2",
            armature=".0025",
            solreflimit=".003 1",
        )
        geom(
            pin,
            f"needle{a}",
            "capsule",
            [0.0, 0.0, 0.020],
            [0.0011, 0.0188],
            1 << a,
            31,
            0.003,
        )
        geom(
            pin,
            f"tip{a}",
            "sphere",
            [0.0, 0.0, 0.0],
            [TIP],
            1 << a,
            31,
            0.001,
            friction=".25 .0001 .0001",
            priority="2",
            solref=".009 1.3",
            solimp=".8 .95 .0009",
        )
        if a == 0:
            shape("boss", "box", [-0.026, -0.013, 0.030], [0.016, 0.015, 0.013], 0.018)
        else:
            shape("coupler", "cylinder", [0.0, 0.0, 0.064], [0.016, 0.009], 0.021)
    elif a == 1:
        shape("driver", "cylinder", [0.0, 0.0, 0.101], [0.021, 0.026], 0.094)
        shape("chuck", "cylinder", [0.0, 0.0, 0.069], [0.014, 0.014], 0.037)

        spindle = body(mount, "spindle")
        ET.SubElement(
            spindle,
            "joint",
            name="compression",
            type="slide",
            axis="0 0 1",
            range="0 .014",
            stiffness="780",
            damping="10",
            armature=".002",
            solreflimit=".003 1",
        )
        ET.SubElement(
            spindle,
            "joint",
            name="rotor",
            type="hinge",
            axis="0 0 1",
            damping=".00015",
            armature=".000045",
        )
        geom(
            spindle,
            "bit",
            "box",
            [0.0, 0.0, 0.0015],
            [0.00425, 0.00072, 0.0015],
            2,
            31,
            0.004,
            friction=".18 .0001 .0001",
            solref=".002 1",
            solimp=".97 .995 .0005",
        )
        geom(
            spindle,
            "shank",
            "cylinder",
            [0.0, 0.0, 0.031],
            [0.0026, 0.0278],
            2,
            31,
            0.031,
        )


def panel(root, world, pivot, pin, tv):
    p = body(world, "work", pivot)
    ET.SubElement(
        p,
        "joint",
        name="swivel",
        type="hinge",
        axis="1 0 0",
        range=text([-np.pi / (2 if tv else 1), 0.0]),
        damping=".54" if tv else ".16",
        armature=".004",
        frictionloss=".095" if tv else ".075",
        stiffness=".86" if tv else "0",
        springref="-1.5707963" if tv else "0",
        solreflimit=".004 1",
        solreffriction=".005 1",
    )
    # Force transmission through an actual roller inside the open-sided eye.
    geom(
        p,
        "roller",
        "sphere",
        pin,
        [0.010],
        4,
        3,
        0.012,
        friction=".14 .0001 .0001",
        solref=".004 1",
    )
    if not tv:
        geom(p, "pcb", "box", [0, 0, 0], [0.16, 0.126, 0.002], 4, 11, 0.27)
        for i, x in enumerate([-0.065, 0.063]):
            geom(
                p,
                f"sink{i}",
                "box",
                [x, 0.012, 0.020],
                [0.010, 0.090, 0.018],
                4,
                11,
                0.045,
            )
        for i, (x, y) in enumerate(
            [(-0.119, 0.026), (0.115, 0.026), (0.0, 0.034), (0.0, -0.052)]
        ):
            geom(
                p,
                f"inductor{i}",
                "cylinder",
                [x, y, 0.017],
                [0.026, 0.015],
                4,
                11,
                0.043,
            )
        for i, pos in enumerate(PADS):
            geom(
                p,
                f"pad{i}",
                "box",
                pos - [0.0, 0.0, np.sign(pos[2]) * 0.0025],
                [0.005, 0.005, 0.0025],
                4,
                3,
                0.001,
                solref=".004 1",
                friction=".25 .0001 .0001",
            )
        return
    geom(p, "display", "box", [0.0, -0.151, 0.0], [0.288, 0.169, 0.012], 4, 11, 0.95)
    geom(p, "back", "box", [0.0, -0.107, 0.022], [0.25, 0.105, 0.010], 4, 11, 0.26)
    geom(
        world,
        "mat",
        "box",
        [0.0, -0.064, 0.0225],
        [0.304, 0.155, 0.0225],
        8,
        7,
        solref=".006 1",
    )
    equality = ET.SubElement(root, "equality")
    for k, loc in enumerate(BRACKETS):
        loc = np.array(loc)
        geom(
            p,
            f"bracket{k}",
            "box",
            loc - [0.0, 0.0, 0.003],
            [0.035, 0.022, 0.003],
            4,
            3,
            0.019,
        )
        # Two rails form an open slot. The captive screws have no actuators.
        bolt = body(p, f"screw{k}", loc + [0.0, 0.0, TRAVEL])
        ET.SubElement(
            bolt,
            "joint",
            name=f"slide{k}",
            type="slide",
            axis="0 0 1",
            range=text([-TRAVEL, 0.00012]),
            armature=".055",
            damping="3",
            solreflimit=".002 1",
            solimplimit=".999 .9999 .0001",
        )
        ET.SubElement(
            bolt,
            "joint",
            name=f"turn{k}",
            type="hinge",
            axis="0 0 1",
            frictionloss=".003",
            damping=".00015",
            armature=".000005",
            solreffriction=".002 1",
            solimpfriction=".999 .9999 .0001",
        )
        thread_joint(
            equality,
            f"turn{k}",
            f"slide{k}",
            PITCH,
            name=f"thread{k}",
            solref=".002 1",
            solimp=".99999 .99999 .0001",
        )
        kw = {
            "solref": ".002 1",
            "solimp": ".97 .995 .0005",
            "friction": ".18 .0001 .0001",
        }
        geom(
            bolt,
            f"bed{k}",
            "cylinder",
            [0.0, 0.0, 0.00045],
            [0.0066, 0.00045],
            16,
            3,
            0.006,
            **kw,
        )
        for b, sgn in enumerate([-1, 1]):
            geom(
                bolt,
                f"slot{k}_{b}",
                "box",
                [0.0, sgn * 0.00333, 0.00195],
                [0.0048, 0.00198, 0.00105],
                16,
                3,
                0.002,
                **kw,
            )


def build(tv, dt):
    root = ET.fromstring(f"""<mujoco model="Service bench">
    <compiler angle="radian" autolimits="true"/>
    <option timestep="{dt}" integrator="implicitfast" iterations="20" ls_iterations="48" impratio="5"><flag eulerdamp="enable"/></option>
    <default><geom solref=".005 1" solimp=".93 .995 .0006" friction=".56 .0001 .0001"/></default>
    <asset/><worldbody/><actuator/></mujoco>""")
    visuals = assemble(
        root,
        {
            "assets": {"robot": ROBOT},
            "robot": {"base_position": [0, 0, 0], "contact_friction": 0.8},
        },
    )
    world = root.find("worldbody")
    template = world.find("body")
    world.remove(template)
    end = template.find(".//body[@name='panda_link8']")
    end.remove(end.find("body"))
    bases, pivot, pin = layout(tv)
    geom(world, "desk", "box", [0.0, 0.0, -0.025], [0.92, 0.732, 0.025], 8, 7)
    rotations = []
    art = {}
    free = ET.Element("tools")
    for a, (x, y, yaw) in enumerate(bases):
        arm = ET.fromstring(ET.tostring(template))
        arm.set("pos", text([x, y, 0.0]))
        z = Rotation.from_euler("z", yaw).as_matrix()
        arm.set("quat", quat(z))
        rotations.append(z @ np.diag([1.0, -1.0, -1.0]))
        for node in arm.iter():
            if node.get("name"):
                node.set("name", f"a{a}_" + node.get("name"))
            if node.tag == "geom":
                node.set("contype", str(1 << a))
                node.set("conaffinity", "31")
        for k in range(7):
            cap = 87 if k < 4 else 12
            ET.SubElement(
                root.find("actuator"),
                "motor",
                joint=f"a{a}_panda_joint{k + 1}",
                ctrlrange=f"{-cap} {cap}",
            )
        tool(
            arm.find(f".//body[@name='a{a}_panda_link8']"),
            a,
            rotations[a],
            tv,
            free,
            root,
            art,
        )
        world.append(arm)
    world.extend(free)
    if tv:
        ET.SubElement(
            root.find("actuator"), "motor", joint="rotor", ctrlrange="-.043 .043"
        )
    panel(root, world, pivot, pin, tv)
    m = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    m.dof_armature[hand.JOINTS] = np.tile(ARMATURE, 2)
    speeds = [
        float(j.find("limit").get("velocity"))
        for j in ET.parse(ROBOT).findall("joint")
        if j.get("type") == "revolute"
    ]
    return m, (visuals, art), np.tile(speeds, 2), rotations
