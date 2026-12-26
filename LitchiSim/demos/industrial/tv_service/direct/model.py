"""Two torque-controlled Panda and Sharpa Wave arms, a passive free television, a desk and a pad."""

import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from litchisim.engine.robot import sharpa_wave as wave
from litchisim.engine.robot.panda_contact import text, thread_joint

BASE = [(-0.805, 0.225, 0.0), (0.805, 0.225, np.pi)]
# Coordinates are in the workpiece frame. The local origin is the panel center.
S = 0.288
H = 0.169
F = 0.012
ZPAD = 0.064
P0 = np.array([0.0, 0.163, H + 0.00015])
P1 = np.array([0.0, -0.065, ZPAD + F])


def box(parent, name, p, h, mass, group, friction=1.0, ref=0.005):
    return ET.SubElement(
        parent,
        "geom",
        name=name,
        type="box",
        pos=text(p),
        size=text(h),
        mass=str(mass),
        contype=str(group),
        conaffinity="31",
        friction=text([friction, 0.002, 0.0001]),
        solref=text([ref, 1]),
        solimp=".94 .99 .001",
    )


# Free electric driver with a driven spindle and a passive captive screw.
DOCK = np.array([0.407, -0.305, 0.022])
HANDLE = 0.137
HOLE = np.array([0.108, -0.124, 0.018])


def install(xml, world, tv, mask):
    def geom(p, n, pos, size, mass, typ="box", friction=0.55, solref=0.004):
        return ET.SubElement(
            p,
            "geom",
            name=n,
            contype="16",
            conaffinity="31",
            pos=text(pos),
            size=text(size),
            mass=str(mass),
            type=typ,
            friction=text([friction, 0.001, 0.0001]),
            solref=text([solref, 1]),
            solimp=".97 .995 .0005",
        )

    for side in [-1, 1]:
        box(
            world,
            "rack" + str(side),
            DOCK + [0.0, 0.024 * side, 0.015],
            [0.042, 0.013, 0.037],
            0,
            8,
            0.98,
            0.006,
        )
    box(tv, "bracket", HOLE - [0, 0, 0.003], [0.035, 0.022, 0.003], 0.019, 4)
    screw = ET.SubElement(tv, "body", name="screw", pos=text(HOLE + [0, 0, 0.003]))
    ET.SubElement(
        screw,
        "joint",
        name="feed",
        type="slide",
        axis="0 0 1",
        range="-.003 .00012",
        armature=".055",
        damping="3",
        solreflimit=".002 1",
        solimplimit=".999 .9999 .0001",
    )
    ET.SubElement(
        screw,
        "joint",
        name="turn",
        type="hinge",
        axis="0 0 1",
        armature=".000005",
        damping=".00015",
        frictionloss=".003",
        solreffriction=".002 1",
        solimpfriction=".999 .9999 .0001",
    )
    thread_joint(
        ET.SubElement(xml, "equality"),
        "turn",
        "feed",
        0.0015,
        name="thread",
        solref=".002 1",
        solimp=".99999 .99999 .0001",
    )
    geom(screw, "bed", [0.0, 0.0, 0.00045], [0.0066, 0.00045], 0.006, "cylinder", 0.18, 0.002)
    for s in [-1, 1]:
        geom(
            screw,
            "slot" + str(s),
            [0.0, s * 0.00333, 0.00195],
            [0.0048, 0.00198, 0.00105],
            0.002,
            "box",
            0.18,
            0.002,
        )
    mount = ET.SubElement(world, "body", name="driver", pos=text(DOCK + [0, 0, 0.0001]))
    ET.SubElement(mount, "freejoint", name="tool")
    geom(mount, "collar", [0.0, 0.0, 0.055], [0.021, 0.024, 0.003], 0.023, "box", 1.01, 0.006)
    geom(mount, "motor", [0.0, 0.0, 0.075], [0.019, 0.017], 0.081, "cylinder")
    geom(mount, "chuck", [0.0, 0.0, 0.049], [0.008, 0.003], 0.019, "cylinder")
    geom(mount, "keel", [-0.012, 0.0, 0.091], [0.023, 0.011, 0.004], 0.011)
    geom(mount, "backstrap", [-0.03, 0.0, 0.111], [0.005, 0.011, 0.018], 0.012)
    geom(
        mount,
        "handle",
        [-0.009, 0.0, HANDLE - 0.000175],
        [0.026, 0.047, 0.012175],
        0.042,
        "box",
        1.21,
        0.005,
    )
    spindle = ET.SubElement(mount, "body", name="spindle")
    ET.SubElement(
        spindle,
        "joint",
        name="stroke",
        type="slide",
        axis="0 0 1",
        range="0 .014",
        stiffness="770",
        damping="9",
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
    geom(spindle, "bit", [0.0, 0.0, 0.0015], [0.00425, 0.00072, 0.0015], 0.004, "box", 0.18, 0.002)
    geom(spindle, "shank", [0.0, 0.0, 0.02465], [0.0026, 0.02155], 0.024, "cylinder")
    ET.SubElement(xml.find("actuator"), "motor", joint="rotor", ctrlrange="-.043 .043")


def build(dt=0.001, mass=1.2, base=BASE, yaw=(0.0, 0.0), friction=1.29):
    xml = ET.fromstring(f"""<mujoco model="Carry">
 <compiler angle="radian" autolimits="true"/>
 <option timestep="{dt}" integrator="implicitfast" cone="elliptic" impratio="25" iterations="22" ls_iterations="64"/>
 <asset/><worldbody/><actuator/><contact/></mujoco>""")
    world, model, gloves, speeds = wave.workcell(xml, base)
    for a, b in enumerate(world.findall("body")):
        x, y, _ = base[a]
        b.set("pos", text([x, y, 0.0]))
        palm = b.find(f".//body[@name='a{a}_panda_link8']/body")
        palm.set("quat", wave.quat(wave.rz(yaw[a])))
        for g in palm.iter("geom"):
            g.set("friction", text([friction, 0.002, 0.0001]))
        # Fit the official distal visual patch in the distal link frame at the intended contact normal.
        # Tangency uses the measured most exposed vertex minus the radius along its normal.
        for finger, pad in zip(
            wave.DIGITS,
            [
                (0.024569, -0.001323, 0.001808 * (1 - 2 * a)),
                (0.019076, -0.002074, 0.000195 * (1 - 2 * a)),
                (0.019056, -0.002055, -0.000054 * (1 - 2 * a)),
                (0.019098, -0.002088, -0.000193 * (1 - 2 * a)),
                (0.018886, -0.001908, -0.000256 * (1 - 2 * a)),
            ],
        ):
            geom = palm.find(f".//geom[@name='{wave.SIDES[a]}_{finger}_DP_pad']")
            geom.set("pos", text(pad))
    box(world, "desk", [0, 0, -0.025], [0.94, 0.744, 0.025], 0, 8)
    box(world, "mat", [0.0, P1[1], ZPAD * 0.5], [0.207, 0.157, ZPAD * 0.5], 0, 8, 1.16, 0.008)
    tv = ET.SubElement(world, "body", name="work", pos=text(P0), quat=wave.quat(wave.rx(-90.0)))
    ET.SubElement(tv, "freejoint", name="television")
    box(tv, "display", [0, 0, -0.000175], [S, H, F + 0.000175], 0.78 * mass, 4)
    box(tv, "rear_step", [0, 0.044, 0.018], [0.255, 0.1105, 0.006], 0.12 * mass, 4)
    box(tv, "rear", [0, 0.044, 0.028], [0.25, 0.105, 0.004], 0.08 * mass, 4)
    box(tv, "cover", [0, 0.032, 0.036], [0.0735, 0.0775, 0.004], 0.02 * mass, 4)
    install(xml, world, tv, 31)
    m = mj.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))
    for i in (0, 29):
        m.dof_armature[i : i + 7] = [0.18, 0.18, 0.16, 0.114, 0.044, 0.044, 0.038]
    assert m.nq == 76 and m.nv == 74 and m.nu == 59 and m.neq == 1
    return m, (model, gloves), np.array(speeds), xml
