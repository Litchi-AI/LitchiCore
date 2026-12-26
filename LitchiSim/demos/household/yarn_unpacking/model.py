"""A free canvas carrier with hinged folds, squashable skeins and loose ends."""

import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from litchisim.engine.robot.panda_contact import text

from .wuji import N, workcell

BASE = ((-0.532, -0.205, 0.0), (0.510, 0.158, np.pi))
FPS = 25
BAG = np.array([0.0, -0.130, 0.00015])
W, H = 0.174, 0.139
SEAM = 0.037
FLOOR = 0.006
TOP = FLOOR + 2 * SEAM
SPAN = 0.014
ANGLES = (0.0, 0.81, 1.69, 2.05, 2.62, 3.18, 3.05, 3.30, 3.15, 3.05, 3.14)
LINKS = len(ANGLES)
LENGTH = (1.0, 1.03, 0.74, 0.92)
SOURCE = np.array(
    [[(-1) ** (j + 1) * 0.086, -0.074 if j < 2 else -0.186, 0.03135] for j in range(4)]
)
DEST = np.array(
    [
        [-0.088, 0.246, 0.0265],
        [0.093, 0.238, 0.0265],
        [-0.108, 0.123, 0.0265],
        [0.069, 0.126, 0.0265],
    ]
)
SIDES = ("front", "back", "left", "right")


def make_bag(world):
    bag = ET.SubElement(world, "body", name="tote", pos=text(BAG))
    ET.SubElement(bag, "freejoint", name="bag")

    def panel(body, n, p, h, m):
        ET.SubElement(
            body,
            "geom",
            name="bag_" + n,
            type="box",
            pos=text(p),
            size=text(h),
            mass=str(m),
            contype="8",
            conaffinity="31",
            solref=".005 1",
            friction=".76 .0009 .0001",
        )

    panel(bag, "base", [0, 0, 0.003], [W, H, 0.003], 0.16)
    for i, side in enumerate(SIDES):
        s = 2 * (i % 2) - 1
        front = i < 2
        axis = [-s, 0, 0] if front else [0, s, 0]
        half = [W - 0.003, 0.0017, SEAM / 2] if front else [0.0017, H - 0.003, SEAM / 2]
        pos = [0, s * H, FLOOR] if front else [s * W, 0, FLOOR]
        b = bag
        for k in range(2):
            name = side + str(k)
            b = ET.SubElement(b, "body", name=name, pos=text(pos))
            ET.SubElement(
                b,
                "joint",
                name=name,
                axis=text(axis),
                range="-.30 .84",
                stiffness=str((0.21, 0.11)[k]),
                damping=str((0.008, 0.004)[k]),
                armature=".00003",
            )
            panel(b, name, [0, 0, SEAM / 2], half, 0.014 if front else 0.010)
            pos = [0, 0, SEAM]
        if front:
            loop = ET.SubElement(
                b, "body", name=side + "_loop", pos=text([0, s * 0.006, SEAM - 0.006])
            )
            ET.SubElement(
                loop,
                "joint",
                name=side + "_loop",
                axis=text([-s, 0, 0]),
                range="-1.6 .03",
                stiffness=".012",
                damping=".0011",
                armature=".000008",
                springref="-.23",
            )
            for d in [-1, 1]:
                panel(
                    loop,
                    side + "_strap" + str(d),
                    [d * 0.058, 0, -0.027],
                    [0.006, 0.0016, 0.027],
                    0.002,
                )
            panel(loop, side + "_loop", [0, 0, -0.054], [0.064, 0.0016, 0.006], 0.003)


def make_skein(world, i, stiffness):
    name = f"yarn{i}"
    body = ET.SubElement(world, "body", name=name, pos=text(SOURCE[i]))
    ET.SubElement(body, "freejoint", name=name)
    size = LENGTH[i]

    def course(b, part, y, z, half, r, m):
        half *= size
        m *= size
        ET.SubElement(
            b,
            "geom",
            name=name + "_" + part,
            type="capsule",
            fromto=text([-half, y, z, half, y, z]),
            size=str(r),
            mass=str(m),
            contype="16",
            conaffinity="31",
            solref=".006 1",
            solimp=".78 .97 .002",
            friction=".9 .0006 .0001",
        )

    course(body, "heart", 0, 0, 0.029, 0.023, 0.022)
    for s in (-1, 1):
        course(body, "base" + str(s), s * 0.009, -0.014, 0.033, 0.011, 0.006)
        edge = name + "_fold" + str(s)
        layer = ET.SubElement(body, "body", name=edge)
        ET.SubElement(
            layer,
            "joint",
            name=edge,
            type="slide",
            axis=text([0, -s, 0]),
            range="-.001 .007",
            stiffness=str(stiffness),
            damping="2.9",
            armature=".004",
            solreflimit=".003 1",
        )
        course(layer, "side" + str(s), s * 0.014, 0, 0.034, 0.016, 0.009)
    # The end belongs to the skein. Only its root is fixed in the winding.
    # Each segment rotates freely relative to the preceding segment.
    s = 2 * (i % 2) - 1
    dy = -1 if i < 2 else 1
    pos = np.array([s * (0.022 + 0.029 * size), 0.0, 0.002])
    for j, theta in enumerate(ANGLES):
        stem = f"end{i}_{j}"
        b = ET.SubElement(body, "body", name=stem, pos=text(pos))
        ET.SubElement(
            b,
            "joint",
            type="ball",
            name=stem,
            damping=".000015",
            stiffness=".000066",
            armature=".00000022",
        )
        drop = (0.006, 0.007, 0.006, 0.004)[j] if j < 4 else 0.0
        length = np.sqrt(SPAN**2 - drop**2)
        pos = np.array([s * length * np.cos(theta), dy * length * np.sin(theta), -drop])
        ET.SubElement(
            b,
            "geom",
            name=stem,
            type="capsule",
            fromto=text(np.r_[np.zeros(3), pos]),
            size=".0023",
            mass=".00026",
            contype="16",
            conaffinity="31",
            solref=".0036 1",
            friction=".7 .0001 .00005",
        )
        body = b


def build(dt, stiffness=1150.0):
    xml = ET.fromstring(f"""<mujoco model="Yarn desk">
    <compiler angle="radian" autolimits="true"/>
    <option timestep="{dt}" integrator="implicitfast" cone="elliptic" impratio="7" iterations="35" ls_iterations="55"/>
    <asset/><worldbody>
    <geom type="box" name="counter" size=".92 .63 .024" pos="0 0 -.042" contype="4" conaffinity="31"/>
    <geom type="box" name="desk" size=".455 .572 .009" pos="0 0 -.009" contype="4" conaffinity="31" solref=".0045 1" friction=".84 .001 .0001"/>
    <geom type="box" name="display" size=".260 .010 .144" pos="0 .564 .215" contype="4" conaffinity="31"/>
    </worldbody><actuator/><contact/></mujoco>""")
    world, visual, art, speeds = workcell(xml, BASE)
    make_bag(world)
    for i in range(4):
        make_skein(world, i, stiffness)
        ET.SubElement(
            xml.find("contact"),
            "exclude",
            body1=f"yarn{i}_fold-1",
            body2=f"yarn{i}_fold1",
        )
    m = mj.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))
    for j in (0, 27):
        m.dof_armature[j : j + 7] = [0.18, 0.18, 0.16, 0.114, 0.090, 0.065, 0.060]
    assert m.nu == N
    return m, (visual, art), np.array(speeds)
