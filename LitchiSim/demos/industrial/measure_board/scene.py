"""Free stock, tape case, lip and thick carpenter pencil on two FR3 arms."""

from xml.etree import ElementTree as et

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from demos.household.watercolor.scene import R0
from demos.industrial.insole_trimming import geometry as g

E = g.element
M = 0.001
L, W, T = 365.0, 98.0, 33.0
END = 202.0
Y = 12.0
EDGE = END - 200.0
BOX = np.array([END - 38.75, Y, T + 34.1])
WOOD = np.array([END - 0.5 * L, Y, T * 0.5])
TIP = 91.0
PARK = np.array([201.0, 169.0, 91.0])
PORT = np.array([37.5, 0, -28.5])
FREE = 0.002
R = 0.00091


def model(hz=2000, offset=0.0, spring=1.0, mu=0.67):
    root = g.pair(1 / hz)
    root.find("option").attrib.update(
        jacobian="sparse", iterations="42", impratio="18", tolerance="1e-9"
    )
    world = root.find("worldbody")
    for side, base in zip(
        ("left", "right"), ([-0.022, -0.424, 0], [0.596, -0.005, 0]), strict=True
    ):
        world.find(f"body[@name='{side}_fr3v2_link0']").set("pos", g.text(base))

    def free(name, p, r=None):
        if r is None:
            r = np.eye(3)
        b = E(
            world,
            "body",
            name=name,
            pos=M * p,
            quat=np.roll(Rotation.from_matrix(r).as_quat(), 1),
        )
        E(b, "freejoint", name=name)
        return b

    def part(b, name, p, sz, mass, kind="box", friction=0.45, **kw):
        E(
            b,
            "geom",
            name=name,
            pos=M * np.array(p),
            size=M * np.array(sz),
            mass=mass * M,
            type=kind,
            friction=[friction, 0.0002, 0.00002],
            solref=[0.0014, 1],
            solimp=[0.978, 0.998, 0.0003],
            **kw,
        )

    part(world, "table", [0, 0, -25], [840, 680, 25], 0, friction=mu)
    stock = free("stock", WOOD + [offset, 0, 0])
    part(stock, "wood", [0, 0, 0], [L / 2, W / 2, T / 2], 709, friction=0.35)
    case = free("case", BOX)
    part(case, "housing", [0, 0, 0], [36, 24.5, 34], 139, friction=0.62)
    part(case, "nose", [36, 0, -26], [1.5, 13, 6.5], 2)
    # One physical outlet. The tape chord can turn and extend relative to it.
    tip = E(case, "body", name="blade", pos=M * PORT)
    for key, axis, k, d in [
        ("yaw", [0, 0, 1], 6.0, 0.015),
        ("pitch", [0, 1, 0], 0.0, 0.0028),
    ]:
        E(
            tip,
            "joint",
            name=key,
            type="hinge",
            axis=axis,
            limited="true",
            range=[-0.42, 0.42],
            stiffness=k,
            damping=d,
            armature=0.000004,
        )
    E(
        tip,
        "joint",
        name="payout",
        type="slide",
        axis=[1, 0, 0],
        range=[0, 0.50],
        limited="true",
        armature=0.011,
        damping=0.52,
        frictionloss=0.048,
        stiffness=1.15 * spring,
        springref=-0.56,
        solreflimit=[0.0016, 1],
        solimplimit=[0.99, 0.999, 0.0001],
    )
    part(tip, "lip", [2.56, 0, -7], [0.56, 11.7, 8.1], 2.45, friction=0.37)
    part(tip, "strap_end", [-4.5, 0, 0.52], [7.1, 10.4, 0.54], 1.55, friction=0.3)
    pencil = free("pencil", PARK + TIP * R0[:, 0], R0)
    part(pencil, "shaft", [0, 0, 0], [72, 6.25, 5.9], 11.9, friction=0.8)
    part(pencil, "wood_tip", [-78.5, 0, 0], [6.5, 2.2, 2.2], 0.57)
    part(
        pencil,
        "lead",
        [-TIP + R * 1000, 0, 0],
        [R * 1000],
        0.39,
        "sphere",
        friction=0.43,
    )
    m = mj.MjModel.from_xml_string(et.tostring(root, encoding="unicode"))
    assert m.nq == 82 and m.nmocap == m.neq == m.nu == 0
    return m


def frame(d, j):
    return d.xpos[j], d.xmat[j].reshape(3, 3)
