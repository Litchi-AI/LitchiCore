"""A full-size pool table, five free balls and a tapered cue. Layout in mm."""

from xml.etree import ElementTree as et

import mujoco as mj
import numpy as np

from demos.industrial.insole_trimming import geometry as g
from demos.industrial.pull_nail.scene import quat

E = g.element
M = 0.001
LEN = 1270.0
R = 28.575
WHITE = np.array([485.0, -160.0, R])
TEN = np.array([1055.0, -131.0, R])
SPOTS = {
    "white": WHITE,
    "ten": TEN,
    "three": np.array([252.0, -51.0, R]),
    "eleven": np.array([284.0, 21.0, R]),
    "four": np.array([191.0, 191.0, R]),
}
PITCH = 0.14384
GAP = 64.0
REAR = 1160.0
RAD = 7.25


def basis(angle=0, pitch=PITCH):
    return g.rot("z", angle) @ g.rot("y", pitch)


def nose(angle=0, pitch=PITCH, offset=0):
    A = basis(angle, pitch)
    return WHITE + [0, 0, offset] - A[:, 0] * (R + GAP)


def table(root):
    world = root.find("worldbody")

    def box(name, p, sz, **kw):
        E(
            world,
            "geom",
            name=name,
            type="box",
            pos=np.array(p) * M,
            size=np.array(sz) * M,
            **kw,
        )

    box("bed", [LEN / 2, 0, -22], [LEN / 2, LEN - 59, 22])
    for sign in [-1, 1]:
        box(f"end{sign}", [LEN / 2, sign * (LEN - 29.5), -22], [LEN / 2 - 60, 29.5, 22])
        for x in (0, LEN):
            s = 1 if x else -1
            y = sign * (LEN - 82 + 64) * 0.5
            box(f"rail{x}{sign}", [x + s * 65, y, 19], [64, (LEN - 82 - 64) / 2, 19])
            E(
                world,
                "geom",
                type="capsule",
                name=f"nose{x}{sign}",
                fromto=M
                * np.array(
                    [x + s * 5, sign * 69, 36, x + s * 5, sign * (LEN - 87), 36]
                ),
                size=0.005,
            )
        box(f"head{sign}", [LEN * 0.5, sign * (LEN + 61), 19], [LEN * 0.5 - 82, 60, 19])
        E(
            world,
            "geom",
            name=f"rim{sign}",
            type="capsule",
            fromto=M
            * np.array([87, sign * (LEN + 5), 36, LEN - 87, sign * (LEN + 5), 36]),
            size=0.005,
        )
    for x, s in [(0, -1), (LEN, 1)]:
        box(f"cup{x}", [x + 45 * s, 0, -132], [70, 75, 7])
        box(f"liner{x}", [x + 102 * s, 0, -39], [7, 65, 84])
        for sign in (-1, 1):
            box(f"jaw{x}{sign}", [x + 47 * s, sign * 63, -46], [47, 5, 82])


def model(
    hz=8000, angle=0, pitch=PITCH, offset=0, handle=15.8, bases=None, spin=0.00044
):
    root = g.pair(1.0 / hz)
    root.find("option").attrib.update(
        iterations="32",
        tolerance="1e-9",
        jacobian="sparse",
        impratio="6",
        ccd_tolerance="1e-9",
    )
    world = root.find("worldbody")
    if bases is None:
        bases = [[-360, 400, 0, -1.27], [-820, -510, 0, 1.3034]]
    for side, (x, y, z, yaw) in zip(["left", "right"], bases, strict=True):
        body = world.find(f"body[@name='{side}_fr3v2_link0']")
        body.set("pos", g.text(M * np.array([x, y, z])))
        body.set("quat", g.text(quat(g.rot("z", yaw))))
    table(root)
    contact = root.find("contact")

    def pair(i, j, tc, damp, mu, roll=0.0):
        E(
            contact,
            "pair",
            geom1=i,
            geom2=j,
            condim=6 if roll else 3,
            solref=[tc, damp],
            solimp=[0.985, 0.998, 0.00025],
            friction=[mu, mu, 0.00085, roll, roll],
        )

    A = basis(angle, pitch)
    stick = E(
        world, "body", name="cue", pos=M * nose(angle, pitch, offset), quat=quat(A)
    )
    E(stick, "freejoint", name="cue")

    def segment(name, p0, p1, r, mass, mu):
        E(
            stick,
            "geom",
            name=name,
            type="capsule",
            fromto=M * np.array([-p0, 0, 0, -p1, 0, 0]),
            size=M * r,
            mass=mass,
            priority=1,
            friction=[mu, 0.00064, 0.00002],
            solref=[0.005 if name == "wood" else 0.002, 1],
            solimp=[0.962, 0.998, 0.00025],
        )

    E(
        stick,
        "geom",
        type="sphere",
        name="tip",
        pos=[-0.0063, 0, 0],
        size=0.0063,
        mass=0.002,
        friction=[0.6, 0.0001, 0.00001],
    )
    segment("wood", 14, 762, RAD, 0.115, 0.084)
    segment("fore", 772, 945, 11.75, 0.105, 0.24)
    segment("wrap", 955, 1442, handle, 0.325, 0.98)
    for j, (name, p) in enumerate(SPOTS.items()):
        b = E(world, "body", name=name, pos=p * M)
        E(b, "freejoint", name=name)
        E(
            b,
            "geom",
            type="sphere",
            name=name,
            size=R * M,
            mass=0.17,
            priority=1,
            friction=[0.19, 0.00007, 0.00001],
            solref=[0.003, 0.45],
            solimp=[0.985, 0.998, 0.00025],
        )
        for other in list(SPOTS)[:j]:
            pair(name, other, 0.017, 0.020, 0.045)
        for g0 in world.findall("geom"):
            tag = g0.get("name")
            if tag.startswith(("bed", "end")):
                pair(name, tag, 0.0025, 0.25, 0.20, spin)
            elif tag.startswith(("rail", "nose", "head", "rim")):
                pair(name, tag, 0.0045, 0.10, 0.16)
            else:
                pair(name, tag, 0.002, 0.82, 0.45, 0.001)
        pair(name, "tip", 0.0045, 0.113, 0.60)
    return mj.MjModel.from_xml_string(et.tostring(root, encoding="unicode"))
