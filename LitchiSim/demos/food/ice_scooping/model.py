"""A free bin, open scoop, open tumbler and individually colliding ice."""

import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from litchisim.engine.robot.panda_contact import text
from litchisim.engine.robot.sharpa_wave import N as N
from litchisim.engine.robot.sharpa_wave import pitch, quat, rz, workcell

from .settings import LAYOUT, OFFSET, ROBOT

BASE = (ROBOT, (0.68, 0.432, np.pi))
TRAY = np.array([0.0, 0.037, 0.0001])
CUP = np.array([-0.258, -0.047, 0.0001])
SCOOP = np.array([0.177, 0.21, 0.0001])
SCOOP_GRIP = np.array([0.202, 0.0, 0.078])
WALL = 0.151
LENGTH = 0.133
RIM = 0.04212
ICE = 0.010
COUNT = len(LAYOUT)
FPS = 25


def build(dt, friction=0.085):
    xml = ET.fromstring(f"""<mujoco model="Ice counter">
    <compiler angle="radian" autolimits="true"/>
    <option timestep="{dt}" integrator="implicitfast" cone="elliptic" impratio="8" iterations="50" ls_iterations="64"/>
    <asset/><worldbody>
    <geom type="box" name="counter" size=".94 .78 .024" pos="0 0 -.042" contype="4" conaffinity="31"/>
    <geom type="box" name="worktop" size=".475 .34 .009" pos="0 0 -.009" contype="4" conaffinity="31" solref=".0045 1"/>
    </worldbody><actuator/><contact/></mujoco>""")
    world, visual, art, speeds = workcell(xml, BASE)

    # Left flange clocking angle about the mounting face.
    world.find(".//body[@name='left_hand_C_MC']").set(
        "quat", quat(rz((90 + OFFSET) * np.pi / 180))
    )

    def free(name, p):
        b = ET.SubElement(world, "body", name=name, pos=text(p))
        if name == "scoop":
            b.set(
                "quat", quat(Rotation.from_euler("z", -29.0, degrees=True).as_matrix())
            )
        ET.SubElement(b, "freejoint", name=name)
        return b

    def part(b, name, p, h, m, rot=None, kind="box", mu=0.45, ice=False):
        kw = {
            "name": b.get("name") + "_" + name,
            "type": kind,
            "pos": text(p),
            "size": text(h),
            "mass": str(m),
            "contype": "16" if ice else "8",
            "conaffinity": "31",
            "friction": text([mu, 0.0005, 0.00005]),
            "solref": ".0028 1" if ice else ".0045 1",
            "solimp": ".95 .99 .001",
            "priority": "1" if ice else "0",
        }
        if rot is not None:
            kw["quat"] = quat(rot)
        ET.SubElement(b, "geom", **kw)

    tray, cup, scoop = [
        free(n, p) for n, p in zip(("tray", "cup", "scoop"), (TRAY, CUP, SCOOP))
    ]
    part(scoop, "grip", SCOOP_GRIP, [0.067, 0.014, 0.012], 0.021)
    part(tray, "base", [0, 0, 0.003], [0.156, 0.105, 0.003], 0.184, mu=0.84)
    for s in [-1, 1]:
        part(tray, f"end{s}", [s * 0.1535, 0, 0.030], [0.0025, 0.105, 0.024], 0.022)
        part(tray, f"side{s}", [0, s * 0.1025, 0.030], [0.151, 0.0025, 0.024], 0.032)
    for i, (y, w, h) in enumerate(
        [
            (0.0, 0.055, 0.019),
            (0.029, 0.048, 0.010),
            (-0.029, 0.048, 0.010),
            (0.047, 0.033, 0.008),
            (-0.047, 0.033, 0.008),
        ]
    ):
        part(
            cup,
            "base" + str(i),
            [0, y * 0.78, 0.006],
            [w * 0.78, h * 0.78, 0.006],
            0.010,
        )
    for i in range(16):
        rot = rz(np.pi * i / 8)
        part(
            cup,
            "wall" + str(i),
            rot @ [0.0565 * 0.78, 0, 0.057],
            [0.0025 * 0.78, 0.01143 * 0.78, 0.051],
            0.002,
            rot,
        )
    # The forward bevel is thinner than the main pan. All ice rides on the
    # actual collision faces, including the inclined entry.
    part(scoop, "lip", [0.009, 0, 0.00127], [0.009, 0.042, 0.00046], 0.003, pitch(-5.2))
    part(scoop, "floor", [0.0755, 0, 0.00125], [0.0575, 0.042, 0.00125], 0.034)
    part(scoop, "back", [0.1315, 0, 0.023], [0.0015, 0.042, 0.021], 0.008)
    for s in [-1, 1]:
        part(
            scoop,
            "side" + str(s),
            [0.074, s * 0.0405, 0.014],
            [0.059, 0.0015, 0.012],
            0.009,
        )
    part(scoop, "neck", [0.134, 0, 0.055], [0.005, 0.012, 0.032], 0.007)
    for i, (x, y, angle) in enumerate(LAYOUT):
        b = free("ice" + str(i), TRAY + [x / 1000, y / 1000, 0.01635])
        b.set("quat", quat(rz(angle * np.pi / 180)))
        # Round the two lower edges to let a metal-thin lip wedge under a
        # cube without an artificial lift force. Total mass is 7.3 grams.
        part(
            b,
            "core",
            [0, 0, 0.0017],
            [0.010, 0.010, 0.0083],
            0.0057,
            mu=friction,
            ice=True,
        )
        for s in (-1, 1):
            part(
                b,
                "skid" + str(s),
                [s * 0.006, 0, -0.006],
                [0.004, 0.006],
                0.0008,
                Rotation.from_euler("x", np.pi / 2).as_matrix(),
                "capsule",
                friction,
                True,
            )
    m = mj.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))
    for j in (0, 29):
        m.dof_armature[j : j + 7] = [0.18, 0.18, 0.16, 0.114, 0.090, 0.065, 0.060]
    assert m.nu == N and m.nq == N + 7 * (3 + COUNT)
    return m, (visual, art), np.array(speeds)
