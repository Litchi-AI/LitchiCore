"""Free mallet, hollow ceramic bank and pocket change. Design in mm."""

from xml.etree import ElementTree as et

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from demos.industrial.pull_nail.scene import GRAB, WIDTH, E, M, g, quat

from .vessel import FEATURES, intact, relief

CENTER = np.array([-48.0, 0.0, 72.1])
MONEY = 30
RADIUS = 10.2
HEAD = [(-46, 23), (-44.0, 25), (-39.0, 25.4), (40.0, 25.4), (46.0, 25), (48.0, 23)]


def model(hz=6000, parts=None):
    if parts is None:
        parts = {0: intact()}
    root = g.pair(1.0 / hz)
    root.find("option").attrib.update(
        iterations="32",
        tolerance="1e-9",
        jacobian="sparse",
        impratio="7",
        ccd_tolerance="1e-9",
    )
    world = root.find("worldbody")
    for side, base in zip(
        ["left", "right"], [[-0.481, -0.372, 0], [-0.24, 0.54, 0]], strict=True
    ):
        world.find(f"body[@name='{side}_fr3v2_link0']").set("pos", g.text(base))

    world.find("body[@name='right_fr3v2_link0']").set(
        "quat", g.text(quat(g.rot("z", np.arctan2(-0.54, 0.24))))
    )

    def free(name, p):
        b = E(world, "body", name=name, pos=np.array(p) * M)
        E(b, "freejoint", name=name)
        return b

    def part(b, name, p, sz, mass, kind="box", mu=0.48, **extra):
        E(
            b,
            "geom",
            name=name,
            pos=np.array(p) * M,
            size=M * np.array(sz),
            type=kind,
            mass=mass * 0.001,
            friction=[mu, 0.00012, 0.00001],
            solref=[0.00125, 1],
            solimp=[0.965, 0.997, 0.00018],
            margin=0,
            **extra,
        )

    part(world, "table", [0, 0, -25], [870, 650, 25], 0, mu=0.265)
    # Moulded hard-rubber head on a waisted hickory handle.
    tool = free("hammer", [0, 0, 200])
    phase = np.arange(40) * np.pi / 20
    head = np.vstack(
        [
            np.c_[np.full_like(phase, x), r * np.cos(phase), 29.5 + r * np.sin(phase)]
            for x, r in HEAD
        ]
    )
    E(root.find("asset"), "mesh", name="rubber", vertex=head * M)
    part(tool, "face", [0, 0, 0], [1], 260.0, "mesh", 0.64, mesh="rubber")
    part(tool, "shaft", [0, 0, 106], [10.2, 8.6, 56], 58.0, mu=0.46)
    part(tool, "handle", [0, 0, GRAB], [17.8, WIDTH, 57.0], 72.0, mu=1.20)

    face = tool.find("geom[@name='face']")
    face.attrib.update(priority="1", solref=".0016 1", solimp=".50 .975 .00112")

    grip = tool.find("geom[@name='handle']")
    grip.attrib.update(
        priority="1",
        solref=".0042 1",
        solimp=".86 .98 .0013",
        condim="4",
        friction="1.2 .001 .00003",
    )

    def solid(b, name, kind, mass, **kw):
        E(
            b,
            "geom",
            name=name,
            type=kind,
            mass=mass * M,
            condim=4,
            friction=[0.22, 0.00014, 0.00003],
            solref=[0.00065, 0.51],
            solimp=[0.959, 0.997, 0.00025],
            margin=0,
            **kw,
        )

    for ident, piece in parts.items():
        name = f"shell{ident}"
        b = free(name, CENTER + piece.com)
        A = piece.inertia
        E(
            b,
            "inertial",
            pos=piece.com * 0.0,
            mass=piece.mass,
            fullinertia=A[[0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]],
        )
        for j, hull in enumerate(piece.hulls()):
            key = f"{name}_{j}"
            E(root.find("asset"), "mesh", name=key, vertex=(hull - piece.com) * M)
            solid(b, key, "mesh", 0.0, mesh=key)
        for j in piece.trim:
            label, p, r, _ = FEATURES[j]
            key = label + str(j)
            E(
                root.find("asset"),
                "mesh",
                name=key,
                vertex=(relief(p, r) - piece.com) * M,
            )
            solid(b, key, "mesh", 0.0, mesh=key)

    a = np.arange(24) * np.pi / 12
    wheel = np.vstack(
        [
            np.c_[r * np.cos(a), r * np.sin(a), np.full_like(a, z)]
            for r, z in [
                (RADIUS - 0.25, -1.15),
                (RADIUS, -0.92),
                (RADIUS, 0.92),
                (RADIUS - 0.25, 1.15),
            ]
        ]
    )
    E(root.find("asset"), "mesh", name="money", vertex=wheel * M)
    for n in range(MONEY):
        a = (n % 6) * np.pi / 3 + 0.29 + (n // 6) * 0.17
        radius = 25.0 + 3.0 * np.cos(n * 2.7)
        p = [radius * np.cos(a), radius * 1.2 * np.sin(a), -32.0 + 7.7 * (n // 6)]
        b = free(f"coin{n}", CENTER + p)
        rot = Rotation.from_euler("ZYZ", [a, -0.15 + 0.09 * np.cos(n), 1.71 * n])
        b.set("quat", g.text(quat(rot.as_matrix())))
        solid(b, f"money{n}", "mesh", 5.1, mesh="money")

    m = mj.MjModel.from_xml_string(et.tostring(root, encoding="unicode"))
    assert m.nq == 65 + 7 * (len(parts) + MONEY) and m.neq == m.nmocap == 0
    return m
