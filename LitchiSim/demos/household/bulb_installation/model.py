"""Bimanual benchtop workcell. All loads enter through contacts or passive joints."""

import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from litchisim.engine.robot.panda_contact import assemble, text, thread_joint
from litchisim.engine.robot.panda_pair import PANDA_URDF as PANDA
from litchisim.engine.robot.sharpa_wave import hand, quat, rot

BASE = ((-0.4, -0.57, 0.0), (0.55, -0.22, np.pi))
PLANE = 0.067
GRIP = 0.053
GLOBE = 0.155
SOCKET = np.array([-0.115, 0.104, 0.0])
LEAD = 0.004
SPAN = 0.009
LENGTH = 0.016
# Two turns from initial engagement to the annular bearing face.
LIP = 0.100
SEAT = 2.0 * LEAD
SHOULDER = GLOBE - LIP - SEAT
BEAD = 0.011
BEAD_Y = 0.00285
FOLLOWER_Y = 0.00468
RADIUS = 0.00150
CAM_DEPTH = 0.0089
FPS = 25

# Assembly starts in the right hand. HELD is the lens grip center after
# seating. Before turning, the left hand has another SEAT of thread to feed.
TILT = 1.43
HELD = np.array([0.04, -0.085, 0.195])
AXIS = rot("y", -TILT)


def fixture(world):
    """Slotted test outlet with two independent spring contacts."""
    p = SOCKET

    def section(part, x, y, z, w, h, d):
        ET.SubElement(
            world,
            "geom",
            name="outlet" + part,
            type="box",
            pos=text(p + [x, y, z + PLANE]),
            size=text([w, h, d]),
            contype="4",
            conaffinity="27",
            solref=".0045 1",
            solimp=".95 .99 .001",
            friction=".26 .001 .0001",
        )

    section("_foot", 0, 0, -(PLANE + 0.019) / 2, 0.046, 0.042, (PLANE - 0.019) / 2)
    section("_center", 0, 0, -0.0095, 0.0045, 0.042, 0.0095)
    for i, s in enumerate((-1, 1)):
        section("_wall" + str(i), s * 0.02975, 0, -0.0095, 0.01625, 0.042, 0.0095)
        for j, v in enumerate((-1, 1)):
            section(
                "_edge" + str(i) + str(j),
                s * SPAN,
                v * 0.02475,
                -0.0095,
                0.0045,
                0.01725,
                0.0095,
            )
        # Independent, short-travel spring contacts at the bottoms of both slots.
        terminal = ET.SubElement(
            world,
            "body",
            name=f"contact{i}",
            pos=text(p + [s * SPAN, 0, PLANE - LENGTH - 0.00051]),
        )
        ET.SubElement(
            terminal,
            "joint",
            name=f"deflection{i}",
            type="slide",
            axis="0 0 1",
            range="-.001 .0002",
            stiffness="2250",
            damping="6",
        )
        ET.SubElement(
            terminal,
            "geom",
            name=f"outlet_terminal{i}",
            type="box",
            size=".0044 .0074 .001",
            mass=".012",
            contype="4",
            conaffinity="27",
            solref=".005 1",
            solimp=".94 .99 .001",
            friction=".34 .001 .0001",
        )


def detents(world, stiffness):
    """Four spring-loaded noses ride over opposing beads on the blades."""
    for i, side in enumerate((-1, 1)):
        for j, sign in enumerate((-1, 1)):
            offset = [side * SPAN, sign * FOLLOWER_Y, PLANE - CAM_DEPTH]
            spring = ET.SubElement(
                world, "body", name=f"clip{i}{j}", pos=text(SOCKET + offset)
            )
            ET.SubElement(
                spring,
                "joint",
                name=f"flex{i}{j}",
                type="slide",
                axis=text([0, sign, 0]),
                range="-.00005 .0038",
                stiffness=str(stiffness),
                damping="2.0",
            )
            # The guide and pocket are recessed in the wall. Only blades and
            # their beads engage the moving noses. Zero stiffness removes them.
            ET.SubElement(
                spring,
                "geom",
                name=f"outlet_clip{i}{j}",
                type="capsule",
                fromto="-.0027 0 0 .0027 0 0",
                size=str(RADIUS),
                mass=".005",
                contype="32" if stiffness else "0",
                conaffinity="16" if stiffness else "0",
                solref=".0045 1",
                solimp=".95 .99 .001",
                priority="3",
                friction=".075 .001 .0001",
            )


def lamp(root, travel, drag, detent):
    world = root.find("worldbody")

    adapter = ET.SubElement(
        world,
        "body",
        name="adapter",
        pos=text(HELD - AXIS[:, 2] * (GLOBE - SEAT)),
        quat=quat(AXIS @ rot("z", 0.65)),
    )
    ET.SubElement(adapter, "freejoint", name="plug")

    def solid(b, name, kind, p, size, mass):
        ET.SubElement(
            b,
            "geom",
            name=name,
            type=kind,
            pos=text(p),
            size=text(size),
            mass=str(mass),
            contype="16" if b is adapter else "8",
            conaffinity="7",
            solref=".005 1",
            solimp=".95 .99 .001",
            friction=".4 .001 .0001",
        )

    solid(adapter, "housing", "cylinder", [0, 0, 0.05], [0.023, LIP / 2], 0.082)
    for i, s in enumerate((-1, 1)):
        solid(
            adapter,
            "pin" + str(i),
            "box",
            [s * SPAN, 0, -LENGTH / 2],
            [0.0012, 0.003, LENGTH / 2],
            0.0028,
        )
        for j, sign in enumerate((-1, 1)):
            solid(
                adapter,
                f"bead{i}{j}",
                "sphere",
                [s * SPAN, sign * BEAD_Y, -BEAD],
                [RADIUS],
                0.00010,
            )
    bulb = ET.SubElement(adapter, "body", name="bulb", pos=text([0, 0, GLOBE]))
    ET.SubElement(
        bulb,
        "joint",
        name="tighten",
        type="hinge",
        axis="0 0 -1",
        damping=".001",
        armature=".00012",
        frictionloss=str(drag),
        solreffriction=".004 1",
        solimpfriction=".999 .9999 .0001",
        range=text([-1.2, travel]),
        solreflimit=".005 1",
        solimplimit=".99 .999 .001",
    )
    ET.SubElement(
        bulb,
        "joint",
        name="advance",
        type="slide",
        axis="0 0 -1",
        damping=".1",
        range=text([-0.002, SEAT]),
        solreflimit=".005 1",
        solimplimit=".99 .999 .001",
    )
    # Axial stop at the housing lip, coupled to the screw lead. The core
    # extends into the bore even at the initial (partially engaged) pose.
    solid(bulb, "collar", "cylinder", [0, 0, -0.040], [0.013, 0.021], 0.014)
    solid(
        bulb, "shoulder", "cylinder", [0, 0, -SHOULDER + 0.002], [0.020, 0.002], 0.004
    )
    solid(bulb, "grip", "cylinder", [0, 0, -0.001], [0.027, 0.021], 0.026)
    solid(bulb, "lens", "sphere", [0, 0, 0.019], [0.0265], 0.017)
    # Same passive revolute/prismatic lead as screw_nut. The parent is free.
    thread_joint(
        root.find("equality"),
        "tighten",
        "advance",
        LEAD,
        solref=".0045 1",
        solimp=".9999 .9999 .0001",
    )
    fixture(world)
    detents(world, detent)


def fit_pads(world):
    """Local DP centres and radii in metres for this opposed grasp.

    The left thumb loads the elastomer on the lamp. The right thumb
    bears against the housing on its side. Use separate support points
    for the two directions and keep the shared hand model unchanged.
    """
    pads = {
        "left_thumb_DP": ((0.022, 0, 0), 0.00631, 0.00595),
        "left_index_DP": ((0.0198, 0, 0), 0.00799, 0.00769),
        "left_middle_DP": ((0.0198, 0, 0), 0.0074, 0.0071),
        "left_ring_DP": ((0.0198, 0, 0), 0.00693, 0.00663),
        "left_pinky_DP": ((0.0198, 0, 0), 0.00705, 0.00675),
        "right_thumb_DP": ((0.023, -0.00329, -0.00138), 0.00862, 0.00832),
        "right_index_DP": ((0.0198, 0, 0), 0.00641, 0.00611),
        "right_middle_DP": ((0.0198, 0, 0), 0.0064, 0.0061),
        "right_ring_DP": ((0.0198, 0, 0), 0.00623, 0.00593),
        "right_pinky_DP": ((0.0198, 0, 0), 0.0062, 0.0059),
    }
    for name, (center, radius, shaft) in pads.items():
        tip = world.find(f".//geom[@name='{name}_pad']")
        tip.set("pos", text(center))
        tip.set("size", str(radius))
        world.find(f".//geom[@name='{name}_skin']").set("size", str(shaft))


def build(dt, travel=4 * np.pi, drag=0.009, detent=2400.0):
    # Reduce tangential drift under the sustained one-hand load between strokes.
    xml = ET.fromstring(f"""<mujoco model="Bulb installation">
    <compiler angle="radian" autolimits="true"/>
    <option timestep="{dt}" integrator="implicitfast" cone="elliptic" impratio="150" iterations="32" ls_iterations="64"/>
    <default/><asset/><worldbody>
    <geom name="desk" type="box" size=".92 .62 .025" pos="0 0 -.025" contype="4" conaffinity="27"/>
    </worldbody><actuator/><contact/><equality/></mujoco>""")
    art = assemble(
        xml,
        {
            "assets": {"robot": PANDA},
            "robot": {"base_position": [0, 0, 0], "contact_friction": 0.8},
        },
    )
    world = xml.find("worldbody")
    template = world.find("body")
    world.remove(template)
    wrist = template.find(".//body[@name='panda_link8']")
    wrist.remove(wrist.find("body"))
    limits = [
        j.find("limit")
        for j in ET.parse(PANDA).findall("joint")
        if j.get("type") == "revolute"
    ]
    speeds, gloves = [], []
    for a, (x, y, angle) in enumerate(BASE):
        arm = ET.fromstring(ET.tostring(template))
        arm.set("pos", text([x, y, 0.0]))
        arm.set("quat", quat(rot("z", angle)))
        for el in arm.iter():
            if el.get("name"):
                el.set("name", f"a{a}_" + el.get("name"))
            if el.tag == "geom":
                el.set("contype", str(1 << a))
                el.set("conaffinity", "31")
        for j, lim in enumerate(limits):
            u = float(lim.get("effort"))
            ET.SubElement(
                xml.find("actuator"),
                "motor",
                joint=f"a{a}_panda_joint{j + 1}",
                ctrlrange=text([-u, u]),
            )
            speeds.append(float(lim.get("velocity")))
        hand(xml, arm.find(f".//body[@name='a{a}_panda_link8']"), a, gloves, speeds)
        world.append(arm)

    fit_pads(world)
    lamp(xml, travel, drag, detent)
    m = mj.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))
    for i in (0, 29):
        m.dof_armature[i : i + 7] = [0.18, 0.18, 0.16, 0.114, 0.044, 0.044, 0.038]
    return m, (art, gloves), np.array(speeds)
