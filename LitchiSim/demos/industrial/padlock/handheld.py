"""Two independent floating objects with a physical mortise and opposing grasps."""

import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from litchisim.engine.backend import host_mjcf as mjcf
from litchisim.engine.robot import panda_grasp as hand
from litchisim.engine.robot.panda_contact import text

from .keyway import ENTRY
from .model import (
    BODY,
    BOW,
    CORE,
    FINGERS,
    KEY,
    ORIENT,
    ROD,
    TOOTH_SCALE,
    add,
    sub,
    targets,
)
from .motion import blend

# Contact configuration. Positions and offsets are expressed in the case basis.
TOUCH_LEFT = np.array(
    [1.071281, 0.011531, 0.326581, 0.387343, -0.204301, 0.426988, 1.455040, 0.868110]
)
TOUCH_RIGHT = np.array(
    [
        0.5437261,
        -1.3541854,
        1.0948033,
        1.4618027,
        0.7268069,
        -0.1942753,
        1.1852741,
        0.8732062,
        0.8697599,
        -0.0910188,
        1.0586884,
        0.854531,
        0.641798,
        -0.0450278,
        0.9162468,
        0.713267,
        0.8430743,
        -0.0681065,
        0.29009,
        0.3813498,
    ]
)
DISTAL_ENDS = {
    "r_thumb_distal": [-6.235e-05, -0.00333907, -0.02377336],
    "r_index_finger_distal": [0.00022593, -0.00409786, -0.01768395],
    "r_middle_finger_distal": [8.959e-05, -0.00396427, -0.01762536],
}
RIGHT_CONTACTS = np.array(
    [
        [-0.0290029, 0.013, 0.0590045],
        [-0.0290031, -0.013, 0.0485003],
        [-0.0290032, -0.013, 0.0695],
    ]
)
# In the floating housing, +Z runs from the bottom face toward the shackle.
# Blade, plug and tumbler coordinates keep their original +Y insertion axis.
SOCKET = np.array([-0.035, 0.0, 0.063])
MOUNT = Rotation.from_euler("x", np.pi / 2).as_matrix()
PRESENT = MOUNT.T
CASE_AT = np.array([0.045, -0.075, 0.223])
KEY_AT = np.array([-0.022, -0.122, -0.018])
WRIST = np.array([0.003, 0.021, 0.078])
NECK = 0.003
PINCH = BOW + [0.00235, -NECK, 0.0046]
DURATION = 8.4


def free_assembly(root, world):
    # The right hand closes directly against smooth parallel faces. No palm stop.
    palm = world.find(".//body[@name='palm1']")
    rot = Rotation.from_euler("y", np.pi / 2).as_matrix()
    basis, origin = hand.frame(1)
    origin = rot @ origin
    mount = palm.find("body")
    mount.set("pos", text(origin))
    mount.set("quat", hand.quat(rot @ basis))
    for g in list(palm.findall("geom")):
        palm.remove(g)
    palm.set("pos", text(-ORIENT[1].T @ (origin + [0.0, 0.0, 0.054])))
    hand.part(
        palm,
        "rest1_mount",
        "box",
        origin + [0, 0, 0.029],
        [0.018, 0.018, 0.025],
        64,
        61,
        mass=".082",
    )
    root.find("option").set("iterations", "42")
    root.find("option").set("impratio", "32")
    # Distal capsule ends fitted to the pressure pads and finger shells in
    # the opposing pose, preserving each manufacturer's joint frame.
    for name, end in DISTAL_ENDS.items():
        world.find(f".//geom[@name='skin_{name}']").set("fromto", text([0, 0, 0, *end]))
    for g in world.iter("geom"):
        if g.get("name", "").endswith("_distal"):
            g.set("condim", "4")
            g.set("friction", "1.4 .004 .0001")
            g.set("solref", ".002 1")
            g.set("solimp", ".97 .998 .00035")
    # Four rounded taxel supports on each distal skin, in link-local coordinates.
    for name, centres in [
        (
            "l_thumb_distal",
            [
                [0.40445, 2.90524, -25.8823],
                [-2.33897, 0.61986, -23.31117],
                [-1.36232, 6.66308, -24.42725],
                [-4.10574, 4.37770, -21.85613],
            ],
        ),
        (
            "l_index_finger_distal",
            [
                [-3.17948, 5.24921, -19.61414],
                [-3.07470, 1.16759, -17.97418],
                [1.11335, 4.98626, -20.54285],
                [1.21813, 0.90465, -18.90290],
            ],
        ),
    ]:
        link = world.find(f".//body[@name='{name}']")
        old = link.find("geom")
        link.remove(old)
        for j, xyz in enumerate(centres):
            ET.SubElement(
                link,
                "geom",
                **(
                    old.attrib
                    | dict(
                        name=f"skin_{name}_{j}",
                        type="sphere",
                        size=".006",
                        pos=text(np.array(xyz) * 0.001),
                        friction="1.45 .0015 .0001",
                        mesh="",
                    )
                ),
            )
        for geom in link.findall("geom"):
            geom.attrib.pop("mesh")
    world.remove(world.find("geom[@name='foot']"))
    desk = world.find("geom[@name='desk']")
    desk.set("contype", "4096")
    desk.set("conaffinity", str(FINGERS | BODY | ROD | KEY | CORE))
    case = sub(world, "housing", CASE_AT)
    case.set("quat", hand.quat(PRESENT))
    ET.SubElement(case, "freejoint", name="lock")
    box = world.find("geom[@name='case']")
    world.remove(box)
    case.append(box)
    box.set("mass", ".114")
    box.set("conaffinity", str(FINGERS))

    # Leave a 24 mm opening in the bottom for the plug. Only the key
    # collides with this shell, the fingers still load the broad faces.
    for i, side in enumerate((-1, 1)):
        add(
            case,
            f"wall{i}",
            "box",
            [-0.035 + side * 0.0185, 0, 0.059],
            [0.0065, 0.013, 0.021],
            8192,
            KEY,
        )
        add(
            case,
            f"edge{i}",
            "box",
            [-0.035, side * 0.0125, 0.059],
            [0.012, 0.0005, 0.021],
            8192,
            KEY,
        )
    add(case, "backstop", "box", [-0.035, 0, 0.072], [0.012, 0.012, 0.008], 8192, KEY)
    for name in ("plug", "bolt", "shackle"):
        node = world.find(f"body[@name='{name}']")
        world.remove(node)
        case.append(node)
    plug = case.find("body[@name='plug']")
    plug.set("pos", text(SOCKET))
    plug.set("quat", hand.quat(MOUNT))
    # The eccentric sweeps the XY plane. The bolt still slides along -X.
    follower = case.find(".//geom[@name='follower']")
    follower.set("pos", text(SOCKET + TOOTH_SCALE * np.array([-0.0054, -0.012, 0.0])))
    follower.set("size", text(TOOTH_SCALE * np.array([0.002, 0.010, 0.004])))
    key = plug.find("body[@name='key']")
    plug.remove(key)
    key.remove(key.find("joint"))
    key.set("pos", text(CASE_AT + PRESENT @ (SOCKET + MOUNT @ KEY_AT)))
    key.set("quat", hand.quat(PRESENT @ MOUNT))
    ET.SubElement(key, "freejoint", name="free_key")
    world.append(key)
    for g in key.findall("geom"):
        n = g.get("name")
        p = np.fromstring(g.get("pos"), sep=" ")
        if n == "blade":
            p[1] = (ENTRY - 0.006) * 0.5
            g.set("size", text([0.0012, (-0.006 - ENTRY) * 0.5, 0.0044]))
        elif n == "shoulder":
            p[1] = ENTRY - 0.005 - NECK / 2
            g.set("size", text([0.00145, 0.005 + NECK / 2, 0.00635]))
        else:
            p[1] -= NECK
        g.set("pos", text(p))
        g.set("conaffinity", str(FINGERS | ROD))
    # Smooth the two long blade edges instead of asking a thin box pair
    # to carry a large moment at the mouth. Keep box inertia and the shoulder.
    for name in ("blade", "shoulder"):
        box = key.find(f"geom[@name='{name}']")
        box.attrib.update(contype="0", conaffinity="0")
        half, span, height = np.fromstring(box.get("size"), sep=" ")
        middle = np.fromstring(box.get("pos"), sep=" ")[1]
        for j, s in enumerate((-1.0, 0.0, 1.0)):
            add(
                key,
                f"{name}_{j}",
                "capsule",
                [0, middle, s * (height - half)],
                [half, span - half],
                KEY,
                FINGERS | ROD,
                mu=0.17,
                quat=".707107 .707107 0 0",
            )
    # Four mortise walls transfer torque to the independently hinged plug.
    for j, s in enumerate([-1.0, 1.0]):
        for n, x, z, w, h in [
            ("cheek", 0.0068 * s, 0.0, 0.0052, 0.012),
            ("track", 0.0, 0.0085 * s, 0.0016, 0.0035),
        ]:
            add(
                plug,
                f"{n}{j}",
                "box",
                [x, (ENTRY - 0.004) * 0.5, z],
                [w, (-ENTRY - 0.004) * 0.5, h],
                CORE,
                KEY,
                mu=0.18,
                solref=".002 1",
                solimp=".96 .994 .0003",
            )


def hold(m, d):
    import mujoco as mj

    pose = targets(m)
    d.qpos[7:27] = pose[1, :20]
    d.qpos[7:15] = TOUCH_LEFT
    d.qpos[34:54] = TOUCH_RIGHT
    mjcf.kinematics(m, d)
    # Load both contacts in each pinch using the hand's local Jacobian.
    jp = np.zeros((3, m.nv))
    effort = np.zeros(m.nv)
    for side in (0, 1):
        for k, name in enumerate(("thumb", "index_finger", "middle_finger")):
            if k >= 2 + side:
                break
            digit = ("r_" if side else "l_") + name + "_distal"
            b = m.body(digit).id
            if side:
                p = CASE_AT + PRESENT @ RIGHT_CONTACTS[k]
                f = PRESENT @ np.array([0.0, [-12.0, 6.0, 6.0][k], 0.0])
            else:
                point = KEY_AT + BOW + [0.0018 * (-1.0) ** k, -NECK, 0]
                p = CASE_AT + PRESENT @ (SOCKET + MOUNT @ point)
                f = PRESENT @ MOUNT @ np.array([-9.0 if k == 0 else 9.0, 0.0, 0.0])
            mj.mj_jac(m, d, jp, None, p, b)
            effort += jp.T @ f
    pose[1] = d.qpos[hand.DIGITS] + effort[hand.DIGITS] / np.tile(
        [20.0, 9.0, 9.0, 9.0], 10
    )
    return np.clip(pose, *(m.jnt_range[hand.DIGITS] + [0.001, -0.001]).T)


def command(t, turn=0.84, seat=0.0006, hold=1.0, pinch=1.0, tilt=0.20):
    swivel = blend(t, 0.24, 1.25)
    p = CASE_AT + np.array([-0.034, 0.019, 0.057]) * swivel
    yaw = Rotation.from_euler("z", 0.075 * swivel).as_matrix()
    angle = turn * (blend(t, 2.85, 4.0) - blend(t, 4.18, 5.30))
    rot = Rotation.from_euler("y", -angle).as_matrix()
    approach = blend(t, 0.30, 1.82)
    depth = -0.033 + (0.033 + seat) * (blend(t, 1.82, 2.73) - blend(t, 5.45, 6.30))
    offset = (1 - approach) * KEY_AT + approach * np.array([0.0003, depth, -0.001])
    offset += np.array([-0.016, -0.069, 0.012]) * blend(t, 6.30, 7.15)
    case = yaw @ PRESENT
    keyway = case @ MOUNT
    left = p + case @ SOCKET + keyway @ (offset + rot @ PINCH)
    swing = blend(t, 6.4, 7.85)
    hand_rot = case @ Rotation.from_euler("x", -tilt * swing).as_matrix()
    right = p + case @ WRIST
    reach = Rotation.from_euler("XZ", [0.195, np.pi * 0.5]).as_matrix()
    return np.array([left, right]), [keyway @ rot @ reach, hand_rot], [pinch, hold]


def approach_jac(m, path):
    """Linearize wrist position around the reference approach, at setup."""
    import mujoco as mj

    d = mj.MjData(m)
    d.qpos[hand.JOINTS] = path[1820, :14]
    mj.mj_kinematics(m, d)
    mj.mj_comPos(m, d)
    b = m.body("palm0").id
    jac = np.zeros((6, m.nv))
    mj.mj_jac(m, d, jac[:3], jac[3:], d.xpos[b], b)
    return (
        np.linalg.pinv(jac[:, :7])[:, :3]
        @ Rotation.from_euler("z", 0.075).as_matrix()
        @ PRESENT
        @ MOUNT
    )
