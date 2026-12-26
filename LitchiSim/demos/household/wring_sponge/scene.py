"""Dry foam, tabletop and freestanding enamel basin. SI units."""

import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from demos.industrial.insole_trimming import geometry as g

E = g.element
PICK = [0.0, 0.125, 0.029]
BOWL = [0.0, -0.108, 0.0]
N = 4, 8, 3
SPACING = 0.018, 0.020, 0.021
R = 0.008
DRY_YOUNG = 4850.0
DRY_MU = 1.05
BED = 0.008
RIM = 0.1205
DEPTH = 0.047
FLOW_HZ = 500
FPS = 25


def model(hz=2000, young=DRY_YOUNG, mass=0.033):
    doc = g.pair(1 / hz)
    # A squeezed tetrahedral sponge produces many candidate face contacts
    # with the hand and rim, even when few survive the narrow phase.
    E(doc, "size", nconmax=4096)
    doc.find("option").attrib.update(
        jacobian="sparse",
        iterations="24",
        tolerance="1e-8",
        impratio="15",
        integrator="Euler",
    )
    world = doc.find("worldbody")
    for side, base in zip(("left", "right"), ([-0.52, -0.43, 0], [0.558, 0, 0])):
        world.find(f"body[@name='{side}_fr3v2_link0']").set("pos", g.text(base))
    E(
        world,
        "geom",
        type="box",
        name="table",
        size=[0.837, 0.645, 0.022],
        pos=[0, 0, -0.022],
        contype=1,
        conaffinity=15,
    )
    bowl = E(world, "body", name="basin", pos=BOWL)
    E(bowl, "freejoint", name="basin_xyz")
    E(
        bowl,
        "geom",
        type="cylinder",
        size=[0.123, 0.004],
        pos=[0, 0, 0.004],
        mass=0.57,
        name="foot",
        friction=[0.76, 0.001, 0.0001],
        solref=[0.003, 1],
    )
    for i in range(28):
        t = i * np.pi / 14
        E(
            bowl,
            "geom",
            type="box",
            size=[0.0025, 0.0144, 0.035],
            pos=[0.123 * np.cos(t), 0.123 * np.sin(t), 0.04],
            mass=0.012,
            euler=[0, 0, t],
        )
    doc.find("default/joint").attrib.update(damping="0", armature="0")
    flex = E(
        world,
        "flexcomp",
        name="sponge",
        type="grid",
        dim=3,
        count=" ".join(map(str, N)),
        spacing=SPACING,
        radius=R,
        pos=PICK,
        mass=mass,
    )
    E(
        flex,
        "contact",
        contype=2,
        conaffinity=1,
        priority=2,
        selfcollide="none",
        solref=[0.0024, 1],
        solimp=[0.88, 0.98, 0.0006],
        friction=[DRY_MU, 0.0005, 0.00005],
        condim=3,
    )
    E(flex, "elasticity", young=young, poisson=0.10, damping=0.00095)
    return mj.MjModel.from_xml_string(ET.tostring(doc, encoding="unicode"))
