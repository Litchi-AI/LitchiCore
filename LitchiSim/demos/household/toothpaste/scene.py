"""Two independent FR3s, a loose brush, soft squeeze panel and open tube."""

import xml.etree.ElementTree as et

import mujoco as mj
import numpy as np

from demos.industrial.insole_trimming import geometry as g

E = g.element
M = 0.001
TIP = 94.0
HEAD = -114.0
TOP = 14.0
TUBE = [-148.0, 5.0, 13.04]
BRUSH = [151.0, -23.0, 10.04]
LID = [-56.0, 81.0, 0.05]
CUP = [142.0, 162.0, 0.05]
TRAVEL = 0.007
HOLE = 0.00255


def make(dt, shift=0):
    root = g.pair(dt)
    root.find("option").set("jacobian", "sparse")
    world = root.find("worldbody")

    def obj(name, xyz):
        body = E(world, "body", name=name, pos=np.array(xyz) * M)
        E(body, "freejoint", name=name)
        return body

    def solid(body, name, pos, half, grams, kind="box", **kw):
        return E(
            body,
            "geom",
            name=name,
            pos=np.array(pos) * M,
            size=np.array(half) * M,
            type=kind,
            mass=grams * 0.001,
            friction=[0.5, 0.0006, 0.00004],
            solref=[0.0014, 1],
            solimp=[0.966, 0.997, 0.0004],
            **kw,
        )

    solid(world, "table", [0, 0, -30], [870, 740, 30], 0)
    tube = obj("tube", TUBE)
    solid(tube, "barrel", [13, 4, 0], [53, 15, 10], 35)
    solid(tube, "belly", [13, 0, 0], [52, 13, 13], 27)
    solid(tube, "crimp", [-49, 0, 0], [10, 18, 4], 3)
    solid(tube, "shoulder", [69, 0, 0], [9, 15, 11], 8)
    solid(tube, "neck", [79, 0, 0], [9, 3], 2, "cylinder", euler=[0, np.pi / 2, 0])
    solid(tube, "mouth", [88, 0, 0], [5.6, 6], 1, "cylinder", euler=[0, np.pi / 2, 0])
    wall = E(tube, "body", name="wall")
    E(
        wall,
        "joint",
        name="compression",
        type="slide",
        axis=[0, 1, 0],
        range=[0, TRAVEL],
        stiffness=600,
        damping=2.3,
        armature=0,
        frictionloss=0,
        solreflimit=[0.001, 1],
        solimplimit=[0.975, 0.995, 0.0002],
    )
    solid(wall, "panel", [0, -17, 0], [39, 2, 9], 6)
    brush = obj("brush", np.array(BRUSH) + [shift / M, 0, 0])
    solid(brush, "handle", [3, 0, 0], [49, 10, 9], 19)
    solid(brush, "foot", [5, 0, -9.5], [44, 6, 0.5], 0.85)
    solid(brush, "end", [56, 0, 0], [7, 8, 8], 1.2)
    solid(brush, "shank", [-72.5, 0, 0], [28.5, 4.5, 4], 3.6)
    solid(brush, "head", [HEAD, 0, 0], [15.5, 6.5, 2.5], 1.4)
    # Inertia only. The beam envelope in the material pass owns tuft contact.
    solid(
        brush,
        "tuft_mass",
        [HEAD, 0, (TOP + 2.5) / 2],
        [14, 6, (TOP - 2.5) / 2],
        0.85,
        contype=0,
        conaffinity=0,
    )
    cap = obj("cap", LID)
    solid(cap, "lid", [0, 0, 7], [9.6, 7], 2.8, "cylinder")
    cup = obj("cup", CUP)
    solid(cup, "tumbler", [0, 0, 53], [36, 53], 112, "cylinder")
    m = mj.MjModel.from_xml_string(et.tostring(root, encoding="unicode"))
    if m.neq or m.nu or m.nmocap or np.any(m.dof_armature[58:]) or m.nq != 87:
        raise ValueError("Expected four loose objects and a passive squeeze wall")
    return m
