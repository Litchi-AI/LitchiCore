"""A loose postcard, half-pans in their tray and a free round paintbrush."""

import xml.etree.ElementTree as et

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from demos.industrial.insole_trimming import geometry as g

M = 0.001
E = g.element
SIZE = [246, 210, 0.72]
PAPER = np.array([0.0, -31.0, SIZE[2] / 2])
TRAY = np.array([56.0, 134.0, 5.5])
WELLS = np.array(
    [[(i - 4.5) * 19.7, (j - 2) * 19.7, 6.5] for j in range(5) for i in range(10)]
)
ROSE = 6
CUP = [-143, 181, 0]
RAG = [-108, 107, 0]
TOWEL = [181.0, 42.0, 0.0]
# In the grasp frame, z is upwards and +x runs from the hair to the handle.
TILT = 0.701
R0 = g.rot("z", -0.32) @ g.rot("y", -TILT)
TIP = 93.0
ROOT = 74.0
START = np.array([67.0, -28.0, 34.0])
OFFSET = np.array([0.0, -0.065, 4.6])
FREE = ["brush", "paper", "tray", "cup", "blotter"]


def make(dt, pattern="swatch"):
    root = g.pair(dt)
    root.find("option").set("jacobian", "sparse")
    world = root.find("worldbody")

    def obj(name, pos, mat=None):
        if mat is None:
            mat = np.eye(3)
        b = E(
            world,
            "body",
            name=name,
            pos=np.array(pos) * M,
            quat=np.roll(Rotation.from_matrix(mat).as_quat(), 1),
        )
        E(b, "freejoint", name=name)
        return b

    def geom(b, name, p, half, mass, kind="box", mu=0.54, **kwargs):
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
            **kwargs,
        )

    geom(world, "table", [0, 0, -30], [840, 690, 30], 0)
    b = obj("brush", START + R0[:, 0] * TIP, R0)
    # Lacquered, slightly faceted central grip, narrower tail and round ferrule.
    geom(b, "grip", [3, 0, 0], [49, 6.25, 5.9], 7.35, mu=0.78)
    for name, x, half, r, mass in [
        ("tail", 72, 20, 4.8, 1.65),
        ("ferrule", -60, 14, 4.4, 1.55),
    ]:
        geom(b, name, [x, 0, 0], [r, half], mass, "cylinder", euler=[0, np.pi / 2, 0])
    geom(b, "hair_mass", [-81, 0, 0], [7, 3, 3], 0.41, contype=0, conaffinity=0)
    geom(obj("paper", PAPER), "stock", [0, 0, 0], np.array(SIZE) * 0.5, 18.3)
    b = obj("tray", TRAY)
    geom(b, "palette", [0, 0, 0], [103, 54, 5.5], 179.0)
    for j, p in enumerate(WELLS):
        geom(b, f"well{j}", p - [0, 0, 0.5], [8.25, 0.5], 1.8, "cylinder")
    geom(obj("cup", CUP), "rinse", [0, 0, 44], [35, 44], 138, "cylinder")
    geom(
        obj("blotter", TOWEL if pattern == "garden" else RAG, g.rot("z", 0.086)),
        "tissue",
        [0, 0, 1.5],
        [47, 26, 1.5],
        5.2,
    )
    m = mj.MjModel.from_xml_string(et.tostring(root, encoding="unicode"))
    assert (
        m.neq == m.nu == m.nmocap == 0
        and m.nq == 58 + 7 * len(FREE)
        and not m.dof_armature[58:].any()
    )
    return m
