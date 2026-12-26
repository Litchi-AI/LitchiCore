"""A full 88-note weighted digital piano on a workbench. SI units."""

import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from demos.industrial.insole_trimming import geometry as g

E = g.element
PITCH = 0.1651 / 7
WHITE = [j for j in range(21, 109) if j % 12 in [0, 2, 4, 5, 7, 9, 11]]
Z = 0.102
PIVOT = 0.225
DIP = 0.00985
NOTES = range(21, 109)


def xof(j):
    if j in WHITE:
        return PITCH * (WHITE.index(j) - 25.5)
    return xof(j - 1) + PITCH / 2


def caps(j):
    """Joined key cap in millimetres, above a concealed balance rail."""
    w = PITCH * 1000
    if j not in WHITE:
        return [(0, 105, 5.4, 12.6, 106, 14)]
    left = -w / 2 + (0.55 if j - 1 in WHITE or j == 21 else 7.0)
    right = w / 2 - (0.55 if j + 1 in WHITE or j == 108 else 7.0)
    return [
        (0, 25.6, -8.9, w - 0.98, 51.2, 17.8),
        ((left + right) / 2, 105.5, -8.9, right - left, 108.6, 17.8),
    ]


def model(hz=2000, shift=0.0, bx=0.49, by=-0.42, yaw=0.75):
    doc = g.pair(1 / hz)
    doc.find("option").attrib.update(
        jacobian="sparse", iterations="30", tolerance="1e-9"
    )
    world = doc.find("worldbody")
    for s, name in enumerate(("left", "right")):
        base = world.find(f"body[@name='{name}_fr3v2_link0']")
        base.set("pos", g.text([bx * (2 * s - 1), by, 0]))
        base.set(
            "quat",
            g.text(
                Rotation.from_euler("z", yaw if not s else np.pi - yaw).as_quat(
                    scalar_first=True
                )
            ),
        )

    def box(b, name, p, d, mass=0.0, a=8, c=1, mu=0.58):
        return E(
            b,
            "geom",
            type="box",
            name=name,
            pos=p,
            size=np.array(d) * 0.5,
            mass=mass,
            friction=[mu, 0.0003, 0.00005],
            priority=1,
            contype=a,
            conaffinity=c,
            solref=[0.0048, 1.02] if a == 2 else [0.00165, 1.02],
            solimp=[0.38, 0.92, 0.0012] if a == 2 else [0.95, 0.993, 0.00037],
            margin=0.0,
        )

    box(world, "table", [0, -0.053, -0.025], [1.72, 1.16, 0.05], a=1, c=9, mu=0.82)
    body = E(world, "body", name="piano", pos=[shift, 0, 0])
    E(body, "freejoint", name="instrument")
    box(body, "base", [0, 0.203, 0.033], [1.38, 0.442, 0.055], 22.0)
    box(body, "console", [0, 0.294, 0.128], [1.375, 0.251, 0.135], 19.0)
    box(body, "lip", [0, -0.01, 0.063], [1.228, 0.016, 0.016], 0.53)
    for s in [-1, 1]:
        box(
            body, "cheek" + str(s), [s * 0.652, 0.076, 0.087], [0.074, 0.188, 0.06], 1.2
        )
        for j, y in enumerate((0.019, 0.388)):
            box(
                body,
                f"foot{s}_{j}",
                [s * 0.575, y, 0.00275],
                [0.052, 0.037, 0.0055],
                0.02,
                mu=0.89,
            )
    # A real single-sided contact at the rear of each key drives a separate hammer lever.
    # The balance pin and hammer axle are fixed relative to the free enclosure.
    for j in NOTES:
        key = E(body, "body", name=f"key{j}", pos=[xof(j), PIVOT, Z])
        E(
            key,
            "joint",
            type="hinge",
            name=f"press{j}",
            axis=[1, 0, 0],
            limited="true",
            range=[0, DIP / PIVOT],
            damping=0.017,
            solreflimit=[0.00155, 1.05],
            solimplimit=[0.985, 0.998, 0.00025],
        )
        E(
            key,
            "inertial",
            pos=[0, 0.005, -0.014],
            mass=0.073,
            diaginertia=[0.00092, 0.00001, 0.00092],
        )
        for n, part in enumerate(caps(j)):
            x, y, z, w, l, h = np.array(part) * 0.001
            box(key, f"top{j}_{n}", [x, y - PIVOT, z], [w, l, h], a=2)
        box(
            key,
            f"capstan{j}",
            [0, 0.085, -0.0025],
            [0.008, 0.006, 0.005],
            a=16,
            c=32,
            mu=0.12,
        )
    for j in NOTES:
        hammer = E(
            body, "body", name=f"hammer{j}", pos=[xof(j), PIVOT + 0.035, Z + 0.00406]
        )
        E(
            hammer,
            "joint",
            name=f"fly{j}",
            type="hinge",
            axis=[1, 0, 0],
            limited="true",
            range=[0, 0.0748],
            damping=0.0042,
            solreflimit=[0.00155, 1.05],
            solimplimit=[0.98, 0.998, 0.0002],
        )
        mass = 0.057 - (j - 21) * 0.000155
        E(
            hammer,
            "inertial",
            pos=[0, 0.109, 0],
            mass=mass,
            diaginertia=[0.000048, 0.000005, 0.000048],
        )
        box(
            hammer,
            f"heel{j}",
            [0, 0.050, 0],
            [0.008, 0.013, 0.008],
            a=32,
            c=16,
            mu=0.12,
        )
    m = mj.MjModel.from_xml_string(ET.tostring(doc, encoding="unicode"))
    assert m.nq == 241 and m.nmocap == m.neq == m.nu == 0
    return m
