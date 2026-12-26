"""Sharpa Wave contact geometry and two opposing Panda arms.

Assembly and damped least-squares IK run at setup. Commands, feedback and
effort limits during simulation live in sharpa_control.
"""

import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from litchisim.core.demo_registry import repository_root

from .panda_contact import assemble, text
from .panda_pair import PANDA_URDF

ROOT = repository_root()
ROBOTS = ROOT / "data/runtime/robots"
LEFT = ROBOTS / "sharpa_wave_official/wave_01/left_sharpa_wave"
RIGHT = ROBOTS.parent / "sharpa_scissors/right_sharpa_wave/meshes"
SIDES = ("left", "right")
DIGITS = ("thumb", "index", "middle", "ring", "pinky")
MOUNT = (np.pi, 0.0)
N = 58
BAR = (0.099, 0.122)
ANGLE = 47.11861


def rot(axis, t):
    return Rotation.from_euler(axis, t).as_matrix()


def quat(r):
    return text(Rotation.from_matrix(r).as_quat()[[3, 0, 1, 2]])


def hand(root, mount, a, art, speeds, *, yaw=None):
    """Sharpa Wave left model and the repository's mirrored right variant."""
    source = (
        LEFT / "left_sharpa_wave_with_flange.xml"
        if a == 0
        else ROOT / "demos/household/courier_bag/mjcf/right_sharpa_wave_with_flange.xml"
    )
    doc = ET.parse(source)
    files = {}
    for node in doc.findall("asset/mesh"):
        file = node.get("file")
        path = RIGHT / file if a and (RIGHT / file).exists() else LEFT / "meshes" / file
        files[node.get("name")] = path
    palm = doc.find("worldbody/body")
    palm.set("quat", quat(rot("z", MOUNT[a] if yaw is None else yaw)))
    mount.append(palm)
    if a == 0:
        root.find("default").extend(doc.findall("default/default"))
    for body in palm.iter("body"):
        name = body.get("name")
        for g in list(body.findall("geom")):
            if g.get("contype") == "0":
                art.append(
                    (
                        name,
                        files[g.get("mesh")],
                        np.fromstring(g.get("pos", "0 0 0"), sep=" "),
                        np.fromstring(g.get("quat", "1 0 0 0"), sep=" "),
                    )
                )
            body.remove(g)
        j = body.find("joint")
        if j is not None:
            cap = 1.0 if j.get("name").endswith(("_PIP", "_IP", "_DIP")) else 3.0
            ET.SubElement(
                root.find("actuator"),
                "motor",
                joint=j.get("name"),
                ctrlrange=text([-cap, cap]),
            )
            speeds.append(8.0)
        kw = {
            "name": name + "_skin",
            "contype": str(1 << a),
            "conaffinity": "31",
            "friction": "1.1 .001 .0001",
            "solref": ".006 1",
            "solimp": ".88 .97 .001",
            "priority": "2",
        }
        end = name.split("_")[-1]
        if body is palm:
            ET.SubElement(
                body, "geom", type="box", size=".020 .038 .041", pos="0 0 .062", **kw
            )
        elif end == "DP":
            thumb = "thumb" in name
            x = 0.022 if thumb else 0.0198
            # Preserve the rounded tip and split off the shaft. The analytic
            # sphere/cylinder pair avoids spurious deep GJK contacts on the rim.
            radius = ".009" if thumb else ".008"
            ET.SubElement(
                body,
                "geom",
                type="capsule",
                fromto=text([0.0, 0.0, 0.0, x - 0.006, 0.0, 0.0]),
                size=radius,
                **kw,
            )
            ET.SubElement(
                body,
                "geom",
                type="sphere",
                pos=text([x, 0.0, 0.0]),
                size=radius,
                **(kw | {"name": name + "_pad"}),
            )
        elif end in ("PP", "MP", "MC") and "pinky_MC" not in name:
            vector = np.fromstring(body.find("body").get("pos"), sep=" ")
            ET.SubElement(
                body,
                "geom",
                type="capsule",
                fromto=text(np.r_[np.zeros(3), vector]),
                size=".010" if "thumb" in name else ".0079",
                **kw,
            )
    # The MCP and CMC bearings each span two revolute axes.
    for body in palm.iter("body"):
        for child in body.findall("body/body"):
            if child.get("name").endswith(("_PP", "_MC")):
                ET.SubElement(
                    root.find("contact"),
                    "exclude",
                    body1=body.get("name"),
                    body2=child.get("name"),
                )


def rx(deg):
    return Rotation.from_euler("x", deg, degrees=True).as_matrix()


def rz(rad):
    return Rotation.from_euler("z", rad).as_matrix()


def flange(a):
    return rz(a * np.pi) @ np.diag([1.0, -1.0, -1.0])


def workcell(xml, base):
    """Attach the two actuated arms and hands to an existing MJCF world."""
    visual = assemble(
        xml,
        {
            "assets": {"robot": PANDA_URDF},
            "robot": {"base_position": [0, 0, 0], "contact_friction": 0.8},
        },
    )
    world = xml.find("worldbody")
    template = world.find("body")
    world.remove(template)
    socket = template.find(".//body[@name='panda_link8']")
    socket.remove(socket.find("body"))
    limits = [
        j.find("limit")
        for j in ET.parse(PANDA_URDF).findall("joint")
        if j.get("type") == "revolute"
    ]
    ET.SubElement(xml, "default")
    art = []
    speeds = []
    for a, (x, y, angle) in enumerate(base):
        arm = ET.fromstring(ET.tostring(template))
        arm.set("pos", text([x, y, -0.018]))
        arm.set("quat", quat(rz(angle)))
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
        link = arm.find(f".//body[@name='a{a}_panda_link8']")
        hand(xml, link, a, art, speeds, yaw=np.pi / 2)
        # Preserve the table tasks' dry pad friction. Wet contact scales it at run time.
        for g in link.iter("geom"):
            if g.get("name", "").endswith(("_pad", "_skin")):
                g.set("friction", "1.45 .002 .00015")
        world.append(arm)
    return world, visual, art, speeds


# Joint-space fit to a 28 by 24 mm bar in Sharpa Wave model order.
# The same joint angles apply to the mirrored mechanism.
GRASP = np.array(
    [
        0.16332,
        -0.086718,
        1.3703,
        0.048767,
        0.663897,
        -0.02337,
        -0.069925,
        1.708479,
        0.695284,
        0.037676,
        0.035955,
        1.7193,
        0.715809,
        -0.054354,
        0.048942,
        1.621887,
        0.797076,
        0.2358,
        -0.148533,
        0.28148,
        1.406402,
        1.127117,
    ]
)
OPEN = GRASP.copy()
OPEN[:5] = [0.46, -0.26, 0.82, -0.11, 0.36]
OPEN[5:17] = np.tile([-0.14, 0.0, 0.59, 0.35], 3)
OPEN[17:] = [0.08, -0.14, 0.0, 0.52, 0.35]
REST = OPEN.copy()
REST[:5] = [0.86, -0.24, 0.57, -0.1, 0.46]
REST[5:17] = np.tile([0.19, 0.0, 0.76, 0.47], 3)
REST[17:] = [0.11, 0.2, 0.0, 0.78, 0.55]
CLOSED = GRASP.copy()
CLOSED[:5] += [0.0, 0.025, -0.004, 0.017, 0.001]
CLOSED[5:17] += np.tile([0.018, 0.0, 0.014, 0.025], 3)
CLOSED[18:] += [0.015, 0.0, 0.011, 0.024]


def grip(a, y, z, q, yaw=0.0, extra=0.0):
    sign = 2 * a - 1
    p = np.array([0.0, y, z + BAR[a] + extra]) + rz(yaw) @ np.array(
        [-0.00427224, sign * 0.08507046, 0.11779774]
    )
    r = rz(yaw) @ rx(-sign * ANGLE)
    return np.r_[p, Rotation.from_matrix(r).as_rotvec(), q]


def pitch(deg):
    return Rotation.from_euler("y", deg, degrees=True).as_matrix()


def target(a, v):
    p, r = v[:3], pitch(v[3])
    g = grip(a, 0.0, 0.0, v[4:])
    x = p + r @ (g[:3] - [0.0, 0.0, BAR[a]])
    mat = r @ Rotation.from_rotvec(g[3:6]).as_matrix() @ flange(a)
    return x, mat, g[6:]


def solve(m, d, jac, a, v):
    """Fit an arm pose to a pitched bar and set its 22 finger joints."""
    x, mat, f = target(a, v)
    l = m.body(f"a{a}_panda_link8").id
    s = slice(29 * a, 29 * a + 7)
    d.qpos[s.stop : s.stop + 22] = f
    for _ in range(70):
        mj.mj_kinematics(m, d)
        mj.mj_comPos(m, d)
        err = np.r_[
            x - d.xpos[l],
            Rotation.from_matrix(mat @ d.xmat[l].reshape(3, 3).T).as_rotvec(),
        ]
        if np.linalg.norm(err) < 1.0e-6:
            break
        mj.mj_jacBody(m, d, jac[:3], jac[3:], l)
        j = jac[:, s]
        delta = j.T @ np.linalg.solve(j @ j.T + 1.0e-5 * np.eye(6), err)
        d.qpos[s] = np.clip(
            d.qpos[s] + delta * min(1.0, 0.22 / (abs(delta).max() + 1.0e-9)),
            *(m.jnt_range[s] + [0.004, -0.004]).T,
        )
    return np.linalg.norm(err)
