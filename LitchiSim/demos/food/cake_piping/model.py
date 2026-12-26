"""Colliding hand, cream bag with a movable wall, cradle and free turntable."""

import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from litchisim.engine.robot.panda_contact import text
from litchisim.engine.robot.sharpa_wave import N as N
from litchisim.engine.robot.sharpa_wave import pitch, quat, workcell

BASE = ((-0.579, -0.345, 0.0), (0.550, 0.305, np.pi))
FPS = 25
PARK = np.array([-0.268, -0.196, 0.128])
RAD = 0.077
DECK = 0.096
BOARD = 0.003
BOARD_ROT = np.array(
    [[0.965925826, -0.258819045, 0.0], [0.258819045, 0.965925826, 0.0], [0.0, 0.0, 1.0]]
)
HEIGHT = 0.086
BASE_Z = DECK + BOARD
RIM = 0.170
NOSE = 0.149
BAG = N
WALL = N + 7
BEARING = N + 8
THROW = 0.012
REST_Z = 0.012
AREA = 0.00187


def build(dt, drag=0.00084):
    xml = ET.fromstring(f"""<mujoco model="Pastry turntable">
    <compiler angle="radian" autolimits="true"/>
    <option timestep="{dt}" integrator="implicitfast" cone="elliptic" impratio="9" iterations="40" ls_iterations="60"/>
    <asset/><worldbody/><actuator/><contact/></mujoco>""")
    w, visual, art, speeds = workcell(xml, BASE)

    def geom(parent, name, p, h, m=None, kind="box", rot=None, mu=0.65):
        props = {
            "name": name,
            "type": kind,
            "pos": text(p),
            "size": text(h),
            "contype": "8" if m else "4",
            "conaffinity": "31",
            "friction": text([mu, 0.0005, 0.00008]),
            "solref": ".0045 1",
            "solimp": ".95 .99 .001",
        }
        if rot is not None:
            props["quat"] = quat(rot)
        if m is not None:
            props["mass"] = str(m)
        ET.SubElement(parent, "geom", **props)

    geom(w, "table", [0, 0, -0.022], [0.50, 0.355, 0.022])
    geom(w, "pedestal", [0.0, 0.0, 0.037], [0.083, 0.037], kind="cylinder")
    for s in [-1, 1]:
        pos = PARK + [s * 0.065, 0, -REST_Z - 0.00005]
        geom(
            w,
            "rest" + str(s),
            [pos[0], pos[1], pos[2] * 0.5],
            [0.005, 0.018, pos[2] * 0.5],
        )
    b = ET.SubElement(w, "body", name="bag", pos=text(PARK))
    ET.SubElement(b, "freejoint", name="bag")
    geom(b, "bag_top", [0, 0, 0.006], [0.073, 0.014, 0.006], 0.057)
    geom(b, "bag_grip", [0.0435, 0, -0.006], [0.0295, 0.014, 0.006], 0.012)
    geom(b, "bag_end", [-0.065, 0, -0.006], [0.008, 0.014, 0.006], 0.009)
    geom(b, "bag_taper", [0.089, 0, 0], [0.012, 0.016], 0.015, "cylinder", pitch(90))
    geom(b, "bag_neck", [0.117, 0, 0], [0.008, 0.012], 0.009, "cylinder", pitch(90))
    geom(b, "bag_nozzle", [0.139, 0, 0], [0.004, 0.010], 0.005, "cylinder", pitch(90))
    geom(b, "bag_tail", [-0.083, 0, 0], [0.012, 0.010], 0.009, "cylinder", pitch(90))
    pad = ET.SubElement(b, "body", name="wall")
    ET.SubElement(
        pad,
        "joint",
        name="collapse",
        type="slide",
        axis="0 0 1",
        range=text([0, THROW]),
        stiffness="90",
        damping="6.0",
        armature=".008",
        solreflimit=".004 1",
    )
    geom(pad, "skin", [-0.0215, 0, -0.016], [0.0345, 0.014, 0.002], 0.017)
    disc = ET.SubElement(w, "body", name="turntable", pos=text([0, 0, DECK]))
    ET.SubElement(
        disc, "joint", name="bearing", type="hinge", axis="0 0 1", damping=str(drag)
    )
    geom(disc, "rim", [0, 0, -0.008], [RIM, 0.008], 0.66, "cylinder")
    geom(
        disc,
        "board",
        [0, 0, BOARD * 0.5],
        [0.10962, 0.10962, BOARD * 0.5],
        0.057,
        rot=BOARD_ROT,
    )
    geom(
        disc,
        "cake",
        [0, 0, BOARD + 0.5 * HEIGHT],
        [RAD, 0.5 * HEIGHT],
        0.580,
        "cylinder",
    )
    m = mj.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))
    for j in (0, 29):
        m.dof_armature[j : j + 7] = [0.18, 0.18, 0.16, 0.114, 0.09, 0.065, 0.06]
    assert (m.nu, m.nq, m.nv) == (N, N + 9, N + 8)
    return m, (visual, art), np.array(speeds)
