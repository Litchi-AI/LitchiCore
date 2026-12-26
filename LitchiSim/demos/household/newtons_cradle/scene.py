"""A free-standing five-ball desk cradle. All lengths in metres."""

from xml.etree import ElementTree as et

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from demos.industrial.insole_trimming import geometry as g

RAD = 0.019
L = 0.164
Z = 0.138
GAP = 0.00018
X = np.arange(-2, 3) * (RAD * 2 + GAP)
SPAN = 0.220
DEPTH = 0.068
TOP = Z + L
EYE = RAD + 0.0012
CORD = np.hypot(L - EYE, DEPTH)
HZ = 3000
MASS = 4 * np.pi * RAD**3 / 3 * 7800
E = g.element


def model(base=(0.345, 0.52, 0)):
    root = g.pair(1 / HZ)
    root.find("option").attrib.update(
        iterations="32", tolerance="1e-10", jacobian="sparse", impratio="6"
    )
    w = root.find("worldbody")
    for side, position, angle in [
        ("left", [-0.481, -0.372, 0], np.pi / 2),
        ("right", base, np.arctan2(-base[1], -base[0])),
    ]:
        body = w.find(f"body[@name='{side}_fr3v2_link0']")
        body.set("pos", g.text(position))
        body.set(
            "quat", g.text(Rotation.from_euler("z", angle).as_quat(scalar_first=True))
        )

    def part(parent, name, kind, size, mass, **kw):
        E(
            parent,
            "geom",
            name=name,
            type=kind,
            size=size,
            mass=mass,
            friction=[0.55, 0.00013, 0.00001],
            solref=[0.002, 1],
            solimp=[0.965, 0.996, 0.00024],
            margin=0,
            **kw,
        )

    part(w, "table", "box", [0.87, 0.65, 0.025], 0, pos=[0, 0, -0.025])
    b = E(w, "body", name="stand", pos=[0, 0, 0.00001])
    E(b, "freejoint", name="stand")
    part(
        b,
        "plinth",
        "box",
        [SPAN + 0.022, DEPTH + 0.022, 0.011],
        1.20,
        pos=[0, 0, 0.026],
    )
    part(
        b,
        "reveal",
        "box",
        [SPAN + 0.017, DEPTH + 0.017, 0.005],
        0.48,
        pos=[0, 0, 0.010],
    )
    for y in [-DEPTH, DEPTH]:
        part(
            b,
            f"beam_{y}",
            "capsule",
            0.0045,
            0.089,
            fromto=[-SPAN, y, TOP, SPAN, y, TOP],
        )
        for x in [-SPAN, SPAN]:
            part(
                b,
                f"post_{x}_{y}",
                "capsule",
                0.0045,
                0.056,
                fromto=[x, y, 0.037, x, y, TOP],
            )
            part(
                b,
                f"foot_{x}_{y}",
                "cylinder",
                [0.0125, 0.0025],
                0.005,
                pos=[x, y, 0.0025],
            )
    threads = E(root, "tendon")
    for i, x in enumerate(X):
        ball = E(w, "body", name=f"ball{i}", pos=[x, 0, Z])
        E(ball, "freejoint", name=f"bob{i}")
        part(
            ball, f"steel{i}", "sphere", RAD, MASS, contype=2, conaffinity=1, priority=1
        )
        ball.find("geom").set("friction", ".25 .00013 .00001")
        E(ball, "site", name=f"eye{i}", pos=[0, 0, EYE], size=0.00065)
        for side in (-1, 1):
            name = f"loop_{i}_{side}"
            E(b, "site", name=name, pos=[x, side * DEPTH, TOP], size=0.0006)
            cable = E(
                threads,
                "spatial",
                name=name,
                limited="true",
                range=[0, CORD],
                solreflimit=[0.0016, 1],
                solimplimit=[0.963, 0.993, 0.00015],
                width=0.0004,
            )
            E(cable, "site", site=name)
            E(cable, "site", site=f"eye{i}")
    m = mj.MjModel.from_xml_string(et.tostring(root, encoding="unicode"))
    m.dof_damping[-30:] = np.tile([0.014] * 3 + [0.000012] * 3, 5)
    return m
