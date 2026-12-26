"""Griddle and wooden spreader have six free coordinates each."""

from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from demos.household.watercolor.scene import TILT
from demos.industrial.insole_trimming import geometry as g

M = 0.001
E = g.element
RAD = 166.0
TOP = 66.0
CENTER = np.array([0.0, 0.0, TOP])
LENGTH = 152.0
HALF = LENGTH * M / 2
THICK = 5.5
EDGE = np.array([-109.0, 0.0, -13.0])
START = np.array([-46.0, 5.0, 25.0, -0.32])


def orient(a):
    return g.rot("z", a) @ g.rot("y", -TILT)


def make(hz=3000, *, start=START, station=None):
    root = g.pair(1 / hz)
    root.find("option").set("jacobian", "sparse")
    world = root.find("worldbody")
    base = world.find("body[@name='left_fr3v2_link0']")
    base.set(
        "pos", g.text([-0.495, -0.35, 0] if station is None else [-0.405, -0.242, 0])
    )
    base.set("quat", g.text(Rotation.from_euler("z", 0.61).as_quat(scalar_first=True)))
    world.find("body[@name='right_fr3v2_link0']").set("pos", g.text([0.557, -0.108, 0]))

    def obj(name, pos, r):
        b = E(
            world,
            "body",
            name=name,
            pos=pos * M,
            quat=Rotation.from_matrix(r).as_quat(scalar_first=True),
        )
        E(b, "freejoint", name=name)
        return b

    def part(b, name, p, half, mass, kind="box", mu=0.58, **kw):
        E(
            b,
            "geom",
            name=name,
            pos=np.array(p) * M,
            size=np.array(half) * M,
            type=kind,
            mass=mass * M,
            friction=[mu, 0.00035, 0.00002],
            solref=[0.0014, 1],
            solimp=[0.97, 0.998, 0.0003],
            margin=0,
            **kw,
        )

    part(world, "table", [0, 0, -30], [840, 690, 30], 0)
    stove = obj("griddle", CENTER, np.eye(3))
    a = np.arange(144) * np.pi / 72
    ring = RAD * np.c_[np.cos(a), np.sin(a)]
    points = np.vstack([np.c_[ring, np.full(len(a), z)] for z in (-6.0, 6.0)])
    E(root.find("asset"), "mesh", name="disk", vertex=(points * M).ravel())
    part(stove, "iron", [0, 0, -6], [RAD, 6], 2350, "mesh", mesh="disk")
    part(stove, "case", [0, 0, -34], [158, 22], 1120, "cylinder")
    for i in range(4):
        x, y = 115 * np.array([np.cos(i * 1.57 + 0.78), np.sin(i * 1.57 + 0.78)])
        part(stove, f"foot{i}", [x, y, -61], [12, 5], 16, "cylinder", 0.85)
    for s, label in [(-1, "left"), (1, "right")]:
        part(stove, label + "grip", [s * 195, 0, -28], [14, 54, 9], 61)
        for j in [-1, 1]:
            part(stove, label + str(j), [s * 169, j * 44, -30], [20, 8, 6], 22)
    r = orient(start[3])
    b = obj("spreader", CENTER + start[:3] - r @ EDGE, r)
    part(b, "grip", [3, 0, 0], [49, 6.25, 5.9], 8.6, mu=0.86)
    part(b, "butt", [78, 0, 0], [5.2, 26], 2.95, "cylinder", euler=[0, np.pi / 2, 0])
    part(
        b, "shaft", [-72.5, 0, 0], [5.3, 26.5], 3.4, "cylinder", euler=[0, np.pi / 2, 0]
    )
    rotation = g.rot("y", TILT)
    part(
        b,
        "blade",
        EDGE + rotation[:, 2] * 10,
        [THICK / 2, LENGTH / 2, 10],
        7.4,
        euler=[0, TILT, 0],
        mu=0.28,
    )
    if station is not None:
        station(obj, part)
    m = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    assert (
        m.nq == (72 if station is None else 86)
        and m.neq == m.nu == m.nmocap == 0
        and not m.dof_armature[58:].any()
    )
    return m
