"""Wuji Hand 2 workcell and the original skein grasp frame."""

import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from demos.food.dough_shaping.arms import URDF, quat
from litchisim.engine.robot.dexterous_hand import ASSETS, DIGITS
from litchisim.engine.robot.panda_contact import assemble, text

SIDES = ("left", "right")
BASE = ((-0.503, -0.144, 0.0), (0.503, 0.144, np.pi))
BAR = (0.099, 0.122)
ANGLE = 48.66
N = 54
SITE_RADIUS = (0.0096, 0.0083, 0.0083, 0.0083, 0.0083)


# Fingertip centers from the unscaled distal sensor skins, in link coordinates.
def pad(side, i):
    return np.array(
        [0.0, (0.0009 if side else -0.0009), -0.0205 if i == 0 else -0.0176]
    )


def rx(deg):
    return Rotation.from_euler("x", deg, degrees=True).as_matrix()


def rz(rad):
    return Rotation.from_euler("z", rad).as_matrix()


def flange(a):
    return rz(BASE[a][2]) @ np.diag([1.0, -1.0, -1.0])


def add_hand(xml, mount, a, mask, artwork):
    side = SIDES[a]
    path = ASSETS / f"{side}_with_mount.xml"
    if path.stat().st_size < 1024:
        raise ValueError(
            "Fetch the Wuji Hand 2 assets with litchisim demo assets yarn-unpacking --fetch"
        )
    doc = ET.parse(path)
    folder = path.parent / doc.find("compiler").get("meshdir")
    files = {v.get("name"): folder / v.get("file") for v in doc.findall("asset/mesh")}
    root = doc.find("worldbody/body")
    root.set("quat", quat(flange(a).T))
    mount.append(root)
    # The original bodies, joint limits, inertias and torque limits remain active.
    # Capsule end points follow the imported phalanx lengths.
    for body in root.iter("body"):
        name = body.get("name")
        for geom in list(body.findall("geom")):
            if geom.get("group") == "1":
                artwork[name] = files[geom.get("mesh")].resolve()
            body.remove(geom)
        for site in list(body.findall("site")):
            body.remove(site)
        joint = body.find("joint")
        if joint is not None:
            joint.attrib.setdefault("armature", "0.0002")
            limit = joint.get("actuatorfrcrange")
            ET.SubElement(
                xml.find("actuator"), "motor", joint=joint.get("name"), ctrlrange=limit
            )
        opts = {
            "contype": str(mask),
            "conaffinity": "31",
            "name": name + "_pad",
            "friction": "1.45 .002 .00015",
            "solref": ".0065 1",
            "solimp": ".84 .96 .001",
            "priority": "2",
        }
        if name.endswith("_mount"):
            ET.SubElement(
                body, "geom", type="cylinder", size=".028 .015", pos="0 0 -.015", **opts
            )
        elif name.endswith("_wrist"):
            ET.SubElement(
                body,
                "geom",
                type="box",
                size=".037 .014 .033",
                pos="-.006 0 -.038",
                **opts,
            )
        elif "sensor_frame" not in name:
            finger = next(k for k, label in enumerate(DIGITS) if label in name)
            if name.endswith("distal"):
                end = pad(a, finger)
                r = SITE_RADIUS[finger]
            else:
                child = body.find("body")
                end = np.fromstring(child.get("pos"), sep=" ")
                r = 0.009 if finger == 0 else 0.0076
            ET.SubElement(
                body,
                "geom",
                type="capsule",
                size=str(r),
                fromto=text(np.r_[np.zeros(3), end]),
                **opts,
            )
    # Adjacent knuckles and the two-axis MCP assemblies share bearing space.
    contact = xml.find("contact")
    for body in root.iter("body"):
        for b in body.findall("body/body"):
            if body.get("name").endswith(("proximal", "wrist", "mount")):
                ET.SubElement(
                    contact, "exclude", body1=body.get("name"), body2=b.get("name")
                )


def workcell(xml, base):
    """Attach the two actuated arms and hands to an existing MJCF world."""
    visual = assemble(
        xml,
        {
            "assets": {"robot": URDF},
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
        for j in ET.parse(URDF).findall("joint")
        if j.get("type") == "revolute"
    ]
    art = {}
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
        add_hand(xml, link, a, 1 << a, art)
        speeds.extend([9.0] * 20)
        world.append(arm)
    return world, visual, art, speeds


# The grasp coordinates use the Wuji mount frame. No tool pose is written
# during the rollout. These offsets only generate arm and finger references.
def grip(a, y, z, q, yaw=0.0, extra=0.0):
    sign = 2 * a - 1
    p = np.array([0.0, y, z + BAR[a] + extra]) + rz(yaw) @ np.array(
        [0.0, sign * 0.07697, 0.09687]
    )
    q = q.copy()
    q[1] -= 0.039 if a else 0.0
    r = rz(yaw) @ rx(-sign * ANGLE)
    tilt = Rotation.from_euler("y", -0.97, degrees=True).as_matrix()
    r = tilt @ r
    p = (tilt @ (p - [0.0, y, z + BAR[a]])) + [0.0, y, z + BAR[a]]
    return np.r_[p, Rotation.from_matrix(r).as_rotvec(), q]
