"""Free beech rake, two garden stones and an open, sand-filled tray."""

import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
from litchisim.engine.robot.panda_contact import text
from litchisim.engine.robot.panda_grasp import part, quat
from scipy.spatial.transform import Rotation

from litchisim.engine.robot.panda_precision import assemble_hand, reference

DT = 0.002
FPS = 25
SECONDS = 6.4
N = 20
BASE = (0.0, 0.53, -np.pi / 2)
ORIENT = Rotation.from_euler("z", BASE[2]).as_matrix() @ np.diag([1.0, -1.0, -1.0])
TOP = 0.019
FLOOR = 0.004
RADIUS = 0.113
STONES = ((-0.029, 0.053, 0.017), (0.006, -0.037, 0.014))
PITCH = 0.009
TEETH = np.arange(-2, 3) * PITCH
TOOL = np.array([0.111, 0.0, 0.042])
OFFSET = np.array([0.0, 0.019, 0.036])
REST = np.array([0.010, 0.014, TOP + 0.030]) + TOOL
SHANK = Rotation.from_euler("y", -np.arctan(0.27)).as_matrix()

# Fit the distal pads to the sloping sides of the 19 mm shaft.
SEATED = np.array(
    [
        0.746326,
        -1.319558,
        1.108417,
        1.122271,
        0.793875,
        -0.173959,
        1.141697,
        0.855274,
        0.976756,
        -0.004023,
        0.921543,
        0.784687,
        0.888353,
        0.080070,
        0.840684,
        0.730942,
        0.809538,
        0.122127,
        0.695322,
        0.655466,
    ]
)
OPEN = np.array(
    [
        0.710238,
        -1.484,
        0.908359,
        1.323040,
        0.654073,
        -0.139315,
        1.059965,
        0.833162,
        0.845807,
        -0.006669,
        0.854490,
        0.765922,
        0.776274,
        0.050579,
        0.758507,
        0.696554,
        0.717167,
        0.067771,
        0.592672,
        0.595852,
    ]
)
CLOSED = np.array(
    [
        0.751041,
        -1.257609,
        1.100588,
        1.100470,
        0.825885,
        -0.180812,
        1.153711,
        0.856197,
        1.006227,
        -0.003500,
        0.931136,
        0.785312,
        0.913996,
        0.086046,
        0.853723,
        0.734801,
        0.831122,
        0.133187,
        0.713,
        0.664363,
    ]
)
CLOSED = SEATED + 0.63 * (CLOSED - SEATED)


def build():
    root = ET.fromstring(f"""<mujoco model="Tabletop sand garden">
    <compiler angle="radian" autolimits="true"/>
    <option timestep="{DT}" integrator="implicitfast" iterations="20" ls_iterations="40" impratio="12" cone="elliptic"/>
    <default><geom solref=".004 1" solimp=".95 .992 .0006"/></default>
    <asset/><worldbody/><actuator/></mujoco>""")
    art, speeds = assemble_hand(root, BASE, ORIENT)
    world = root.find("worldbody")
    part(world, "table", "box", [0, 0, -0.025], [0.58, 0.395, 0.025], 4, 194)
    part(world, "dish", "cylinder", [0, 0, FLOOR / 2], [RADIUS, FLOOR / 2], 4, 194)
    for j, angle in enumerate(np.arange(24) * np.pi / 12):
        axis = Rotation.from_euler("z", angle).as_matrix()
        part(
            world,
            f"rim{j}",
            "box",
            axis @ [RADIUS + 0.002, 0, 0.011],
            [0.002, 0.0155, 0.011],
            4,
            194,
            quat=quat(axis),
        )
    for j, (x, y, r) in enumerate(STONES):
        part(world, f"rock{j}", "sphere", [x, y, TOP + 0.001], [r], 4, 194)
    tool = ET.SubElement(world, "body", name="rake", pos=text(REST))
    ET.SubElement(tool, "freejoint", name="tool")
    core = part(
        tool,
        "shaft",
        "box",
        [0, 0, 0],
        [0.055, 0.0095, 0.0095],
        128,
        70,
        quat=quat(SHANK),
        mass=".019",
    )
    core.attrib.update(condim="6", friction="1.2 .004 .0025", priority="2")
    part(
        tool,
        "stem",
        "capsule",
        SHANK @ [-0.080, 0, 0],
        [0.004, 0.036],
        128,
        70,
        quat=quat(SHANK @ Rotation.from_euler("y", np.pi / 2).as_matrix()),
        mass=".002",
    )
    part(
        tool,
        "comb",
        "box",
        -TOOL + [0, 0, 0.012],
        [0.0038, 0.022, 0.0037],
        128,
        70,
        mass=".0016",
    )
    for j, y in enumerate(TEETH):
        part(
            tool,
            f"tine{j}",
            "capsule",
            -TOOL + [0, y, 0.005],
            [0.0015, 0.0035],
            128,
            70,
            mass=".000085",
        )
    m = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    m.dof_armature[:7] = [0.18, 0.18, 0.16, 0.114, 0.044, 0.044, 0.038]
    return m, art, speeds


def plan(m, seconds=SECONDS, depth=0.003, drop=False, shift=0.0):
    h = TOP - depth

    def point(t, x, y, z):
        return (t, np.array([x, y + shift, z]) + TOOL)

    keys = [
        (0.0, REST),
        point(0.36, 0.010, 0.014, TOP + 0.016),
        point(0.85, 0.010, 0.014, h),
        point(2.38, 0.087, 0.036, h),
        point(2.78, 0.087, 0.036, TOP + 0.025),
        point(3.65, 0.034, -0.019, TOP + 0.025),
        point(4.12, 0.034, -0.019, h),
        point(5.43, 0.090, -0.031, h),
        point(5.91, 0.090, -0.031, TOP + 0.023),
        point(SECONDS, 0.116, -0.033, TOP + 0.044),
    ]
    arm = reference(m, keys, ORIENT, OFFSET, seconds, FPS, DT)
    t = np.arange(len(arm)) * DT
    grip = np.ones_like(t)
    if drop:
        grip *= np.clip((0.46 - t) / 0.18, 0, 1)
    return np.column_stack((arm, grip))
