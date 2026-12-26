"""Right-handed stamp set. The picked block has six unactuated degrees of freedom."""

import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from litchisim.engine.robot import panda_grasp as hand
from litchisim.engine.robot.panda_contact import text
from litchisim.engine.robot.panda_precision import assemble_hand

ROWS, COLS = 346, 224
CELL = 0.001
DT = 0.002
BASE = (0.319, -0.502, np.arctan2(0.502, -0.319))
ORIENT = Rotation.from_euler("z", BASE[2]).as_matrix() @ np.diag([1.0, -1.0, -1.0])
REST = np.array([0.049, 0.025, 0.007])
PAD = np.array([-0.2185, -0.0786, 0.013])
PAGE = np.array([0.210, -0.047, 0.005])  # pressure target
LEAF = np.array([0.355, 0.031, 0.005])
PADROT = np.deg2rad(35.15)
YAW = np.deg2rad(-31.5)
CR, SR = float(np.cos(YAW)), float(np.sin(YAW))
UV = np.array([[CR, -SR], [SR, CR]])
HALF = np.array([0.024, 0.014, 0.028])
ANGLE = np.arange(6) * np.pi / 3.0
MOTIF = np.array(
    [[0.010 * x, 0.010 * y] for x, y in zip(np.cos(ANGLE), np.sin(ANGLE))]
    + [[0.0, 0.0]]
)

# Centre, length, width, height (mm), yaw in degrees. Shorter blocks leave the thumb and pinky room.
RACK = [
    (-61, 88, 35, 40, 43, -3),
    (-23, 88, 33, 39, 45, 3),
    (15, 89, 35, 38, 43, -2),
    (56, 94, 37, 22, 18, 2),
    (-61, 46, 35, 37, 38, 4),
    (-23, 52, 32, 28, 38, -1),
    (10, 48, 28, 31, 22, -4),
    (-61, 5, 35, 38, 40, -4),
    (-22, 11, 32, 32, 22, 5),
    (-61, -40, 35, 40, 36, 4),
    (-18, -44, 36, 36, 40, -6),
    (25, -45, 37, 29, 31, -18),
    (64, -45, 29, 33, 37, 3),
    (-58, -88, 40, 39, 38, -5),
    (-11, -88, 43, 34, 34, 6),
    (51, -88, 47, 38, 41, -4),
]


def stencil():
    """One sample per square millimetre of the seven rubber faces."""
    out = []
    for j in range(7):
        points = []
        for x in range(-6, 7):
            for y in range(-6, 7):
                if j == 6:
                    inside = x * x + y * y <= 3.4**2
                    theta = 0.0
                else:
                    inside = max(abs(x) - 2.7, 0.0) ** 2 + y * y <= 2.5**2
                    theta = ANGLE[j]
                if inside:
                    c, s = np.cos(theta), np.sin(theta)
                    points.append(
                        [
                            (c * x - s * y) * CELL,
                            (s * x + c * y) * CELL,
                            -(0.0034 if j == 6 else 0.0025),
                        ]
                    )
        out.append(points)
    offsets = np.cumsum([0] + [len(row) for row in out], dtype=np.int32)
    return np.vstack(out), offsets


def build():
    root = ET.fromstring(f"""<mujoco model="Block printing">
    <compiler angle="radian" autolimits="true"/>
    <option timestep="{DT}" integrator="implicitfast" iterations="20" ls_iterations="40" impratio="12" cone="elliptic"/>
    <default><geom solref=".004 1" solimp=".95 .992 .0006"/></default>
    <asset/><worldbody/><actuator/></mujoco>""")
    world = root.find("worldbody")
    art, speeds = assemble_hand(root, BASE, ORIENT)

    def support(name, pos, half, angle=0.0):
        basis = Rotation.from_euler("z", angle).as_matrix()
        hand.part(
            world,
            name,
            "box",
            np.array(pos) - [0, 0, half[2]],
            half,
            4,
            194,
            quat=hand.quat(basis),
        )

    support("table", [0.0, 0.0, 0.0], [0.81, 0.72, 0.021])
    support("tray", [0.0, 0.0, 0.007], [0.085, 0.115, 0.0035])
    for k, (x, y, w, h, z, t) in enumerate(RACK):
        support(
            f"spare{k}",
            [x / 1000, y / 1000, 0.007 + z / 1000],
            [w / 2000, h / 2000, z / 2000],
            np.deg2rad(t),
        )
    for k, side in enumerate((-1.0, 1.0)):
        support(f"rail{k}", [side * 0.083, 0.0, 0.039], [0.002, 0.115, 0.016])
    support("back", [0.0, 0.113, 0.039], [0.081, 0.002, 0.016])
    support("front", [0.0, -0.113, 0.039], [0.081, 0.002, 0.016])
    support("red_pad", PAD, [0.0285, 0.0285, 0.0065], PADROT)
    support("paper", LEAF, [COLS * 0.0005, ROWS * 0.0005, 0.0025], YAW)
    block = ET.SubElement(world, "body", name="stamp", pos=text(REST))
    ET.SubElement(block, "freejoint", name="wood")
    hand.part(
        block,
        "woodblock",
        "box",
        [0.0, 0.0, 0.007 + HALF[2]],
        HALF,
        128,
        70,
        mass=".044",
    )
    hand.part(
        block,
        "rubber",
        "box",
        [0.0, 0.0, 0.0057],
        [0.023, 0.013, 0.0013],
        128,
        70,
        mass=".006",
    )
    for i, (x, y) in enumerate(MOTIF):
        a = "relief_" + str(i)
        if i < 6:
            geom = hand.part(
                block,
                a,
                "capsule",
                [x, y, 0.0025],
                [0.0025, 0.0027],
                128,
                70,
                quat=hand.quat(
                    Rotation.from_euler("ZY", [ANGLE[i], np.pi / 2]).as_matrix()
                ),
                mass=".00024",
            )
        else:
            geom = hand.part(
                block, a, "sphere", [0.0, 0.0, 0.0034], [0.0034], 128, 70, mass=".00032"
            )
        geom.attrib.update(
            solref=".009 1",
            solimp=".52 .92 .002",
            priority="2",
            friction=".72 .001 .0001",
        )
    m = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    m.dof_armature[:7] = [0.18, 0.18, 0.16, 0.114, 0.044, 0.044, 0.038]
    return m, art, speeds
