"""Dual Franka FR3 / Sharpa Wave, free footwear blank and spring shears."""

import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from demos.industrial.scissors_cutting.robot import assemble, text

DATA = Path(__file__).resolve().parents[3] / "data/runtime"
ARM = DATA / "robots/dual_fr3_linker_l20/model.collision.xml"
LEFT = (
    DATA
    / "robots/sharpa_wave_official/wave_01/left_sharpa_wave/left_sharpa_wave_with_flange.xml"
)
RIGHT = DATA / "sharpa_scissors/right_sharpa_wave/right_sharpa_wave.xml"
L0 = np.array([-0.119, 0.015, 0.010])
R0 = np.array([0.170, -0.108, 0.011])
BASES = [[-0.119, -0.505, 0], [0.666, -0.108, 0]]

# Pad support plane fit at the distal phalanges in the official hand FK.
OPEN = np.array(
    [
        1.5944,
        -0.2473,
        0.2548,
        0.0267,
        0.6878,
        0.0672,
        0.004,
        0.7734,
        0.5497,
        0.0598,
        0,
        0.8249,
        0.6096,
        0.0917,
        -0.0038,
        0.7087,
        0.47,
        0.02,
        0.1964,
        -0.0045,
        0.3915,
        0.5397,
    ]
)
PINCH = np.array(
    [
        1.5911,
        -0.1881,
        0.3006,
        0.0284,
        0.5992,
        0.1129,
        0.0042,
        0.8414,
        0.6071,
        0.1139,
        0,
        0.8913,
        0.6399,
        0.1269,
        -0.004,
        0.7795,
        0.5587,
        0.02,
        0.1687,
        -0.0035,
        0.6219,
        0.481,
    ]
)
GRIP = np.array(
    [
        1.5953,
        -0.1413,
        0.3017,
        0.027,
        0.5554,
        0.1514,
        0.0043,
        0.8758,
        0.6228,
        0.1546,
        0,
        0.9326,
        0.6289,
        0.1599,
        -0.0041,
        0.8175,
        0.5849,
        0.02,
        0.1876,
        -0.0028,
        0.6704,
        0.5355,
    ]
)
SHUT = np.array(
    [
        1.6114,
        -0.0216,
        0.2387,
        0.0042,
        0.4972,
        0.2434,
        0.0044,
        0.9402,
        0.5945,
        0.2563,
        0,
        0.9828,
        0.6008,
        0.2448,
        -0.0043,
        0.8814,
        0.5846,
        0.02,
        0.2555,
        -0.0012,
        0.7327,
        0.6062,
    ]
)


def rot(axis, angle):
    return Rotation.from_euler(axis, angle).as_matrix()


def element(parent, tag, **attrs):
    converted = {
        k: str(v) if np.isscalar(v) else text(np.ravel(v)) for k, v in attrs.items()
    }
    return ET.SubElement(parent, tag, **converted)


def pair(dt):
    roots = []
    for i, path in enumerate((LEFT, RIGHT)):
        cfg = {"robot": {"arm_mjcf": ARM, "hand_mjcf": path, "base_position": BASES[i]}}
        root, _ = assemble(cfg, dt)
        root.find("worldbody/body").set(
            "quat",
            text(
                Rotation.from_euler("z", [np.pi / 2, np.pi][i]).as_quat(
                    scalar_first=True
                )
            ),
        )
        # Clock the fixed flange by a quarter turn to keep wrist roll within travel.
        root.find(".//body[@name='left_fr3v2_hand']").set(
            "quat",
            text(Rotation.from_euler("z", -3 * np.pi / 4).as_quat(scalar_first=True)),
        )
        if i:
            for el in root.iter():
                for key in ("name", "body1", "body2", "mesh"):
                    if key in el.attrib:
                        value = el.get(key).replace("left_fr3", "right_fr3")
                        if value in ("MCP_VL", "thumb_elastomer", "elastomer"):
                            value = "rh_" + value
                        el.set(key, value)
        roots.append(root)
    root, rd = roots
    for mesh in rd.find("asset"):
        if not mesh.get("name").startswith("fr3v2"):
            root.find("asset").append(mesh)
    root.find("worldbody").extend(rd.find("worldbody"))
    root.find("contact").extend(rd.find("contact"))
    root.find("option").attrib.update(iterations="35", tolerance="1e-8", impratio="25")
    for g in root.iter("geom"):
        if g.get("contype", "1") != "0":
            g.set("solref", ".004 1")
            g.set("friction", "1.0 .0018 .0001")
            g.set("solimp", ".95 .99 .0008")
            g.set("margin", "0")
    return root


def sole(root, world, shift=0, split=None):
    p = L0 + [0, shift, 0.00015]
    body = element(world, "body", name="insole", pos=p)
    element(body, "freejoint", name="blank")
    # Thickness is tapered from 20 mm at the heel to 4 mm at the toe.
    profile = (
        np.array(
            [
                [-108, 1, 0, 10],
                [-105, 14, 0, 10],
                [-95, 26, 0, 10],
                [-80, 32, 0, 10],
                [-65, 33, 0, 10],
                [-43, 30, 0, 10],
                [43, 30, 0, 10],
                [66, 41, 0, 6],
                [100, 47, 1, 2],
                [131, 46, 3, 2],
                [148, 40, 5, 2],
                [164, 24, 7, 2],
                [171, 10, 8, 2],
                [173, 1, 8, 2],
            ]
        )
        * 0.001
    )
    nodes = []
    for i, (a, b) in enumerate(((0, 5), (5, 6), (6, 7), (7, 8), (8, 13))):
        points = [
            [x, o + s * w, 2 * h * t - 0.010]
            for x, w, o, h in profile[a : b + 1]
            for s in (-1, 1)
            for t in (0, 1)
        ]
        nodes.append(np.array(points))
    if split is not None:
        nodes[-1:] = split
    for i, points in enumerate(nodes):
        if i >= 5:
            points = points - points.mean(axis=0)
            body = element(world, "body", name=f"offcut_{i - 5}", pos=p)
            element(body, "freejoint", name=f"discard_{i - 5}")
        name = f"foam_{i}"
        element(root.find("asset"), "mesh", name=name, vertex=points)
        element(
            body,
            "geom",
            type="mesh",
            mesh=name,
            name=name,
            density=148,
            rgba=".16 .56 .65 1",
        )


def snips(root, world):
    pivot = R0 + [0, 0.075, 0.00015]
    base = element(world, "body", pos=pivot, name="snips")
    element(base, "freejoint", name="shears")
    lever = element(base, "body", name="lever")
    # Torsion spring opens the two halves against the open stop.
    element(
        lever,
        "joint",
        type="hinge",
        name="hinge",
        axis=[0, 0, 1],
        range=[0, 0.296],
        stiffness=0.56,
        springref=-0.43,
        armature=0,
        damping=0.003,
        frictionloss=0.005,
        margin=0,
        solreflimit=".002 1",
    )
    for i, part in enumerate([base, lever]):
        s = 1 - 2 * i
        element(
            part,
            "geom",
            type="box",
            pos=[s * 0.024, -0.075, 0],
            size=[0.006, 0.043, 0.011],
            mass=0.024,
            rgba=".9 .32 .06 1",
            name=f"grip_{i}",
            # Rubber grips carry a finite twisting moment over the fingertip patch.
            # The second friction coefficient has units of metres.
            friction=[1.0, 0.0045, 0.0001],
        )
        element(
            part,
            "geom",
            type="capsule",
            fromto=[0, 0, s * 0.002, s * 0.024, -0.034, 0],
            size=0.0035,
            mass=0.009,
            rgba=".32 .34 .36 1",
        )
        element(
            part,
            "geom",
            type="cylinder",
            pos=[0, 0, s * 0.002],
            size=[0.006, 0.002],
            mass=0.002,
            rgba=".56 .58 .58 1",
        )
        # Shear edges extend in opposite directions from the handles.
        b = np.array(
            [
                [s * (-0.148 * y + 0.00075 - u), y, s * z]
                for y, w in [(0.002, 0.006), (0.089, 0.002)]
                for u in (0, w)
                for z in (0.00003, 0.002)
            ]
        )
        name = f"blade_{i}"
        element(root.find("asset"), "mesh", name=name, vertex=b)
        element(
            part,
            "geom",
            type="mesh",
            mesh=name,
            mass=0.008,
            rgba=".58 .62 .63 1",
            name=name,
            friction=".35 .001 .0001",
        )


def build(dt=0.001, shift=0, split=None):
    root = pair(dt)
    world = root.find("worldbody")
    # The worktop is stiff relative to the finger pads. Resolve its contacts
    # uniformly across both intact objects, fragments and robot links.
    element(
        world,
        "geom",
        type="box",
        name="table",
        size=[0.87, 0.74, 0.03],
        pos=[0, 0, -0.03],
        rgba=".58 .46 .34 1",
        priority=1,
        solref=[0.001, 1],
        solimp=[0.985, 0.999, 0.0003, 0.5, 2],
    )
    snips(root, world)
    sole(root, world, shift, split)
    return mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


def palm(side, point, orient):
    # x is across the grip, z points towards the table.
    basis = orient @ rot("z", [-np.pi / 2, 0][side]) @ np.diag([1, -1, -1])
    R = basis @ rot("y", -0.9)
    offset = basis @ [-0.058, 0, 0.1415]
    if side == 0:
        offset += R[:, 2] * 0.0295
    return point - offset, R


class IK:
    def __init__(self, m, side):
        self.m = m
        self.side = side
        self.d = mj.MjData(m)
        self.wrist = m.body(("left", "right")[side] + "_hand_C_MC").id
        self.joints = slice(29 * side, 29 * side + 7)
        self.limits = m.jnt_range[self.joints].T

    def solve(self, point, orient, q0=None):
        m, d, w = self.m, self.d, self.wrist
        target, R = palm(self.side, point, orient)
        if q0 is None:
            q0 = np.array([0, 0.2, 0, -2.2, 0, 3.2, -0.785])

        def fun(q):
            d.qpos[self.joints] = q
            mj.mj_kinematics(m, d)
            err = Rotation.from_matrix(R @ d.xmat[w].reshape(3, 3).T).as_rotvec()
            return np.r_[10 * (d.xpos[w] - target), err, 0.003 * (q - q0)]

        res = least_squares(fun, q0, bounds=self.limits, max_nfev=30)
        if np.linalg.norm(res.fun[:6]) > 0.003:
            raise RuntimeError(f"out of reach {self.side} {res.fun[:6]} {res.x}")
        return res.x
