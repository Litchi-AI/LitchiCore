"""Free timber, nail and claw hammer. Design dimensions in millimetres."""

import itertools
from xml.etree import ElementTree as et

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from demos.industrial.insole_trimming import geometry as g
from demos.industrial.measure_board.scene import L, M, T, W

E = g.element
NAIL = -48.0
BORE = 1.69
DEPTH = 15.0
HEIGHT = 32.0
WIDTH = 16.4
GRAB = 219.0
START = np.array([38.0, 0, T + 0.08])
PRONG = np.array(
    [
        [-58, 10.1, 12.2, 4.9, 10.8],
        [-49, 7.3, 11.7, 3.10, 11.6],
        [-34, 3.6, 11.45, 1.64, 12.1],
        [-20, 1.6, 11.8, 0.04, 12.6],
    ]
)
CHEEK = np.array(
    [
        [-20, 1.6, 11.8, 12.6],
        [-11, 0.15, 22.0, 13.1],
        [-5, 0, 27.0, 13.4],
        [1, 0, 29.0, 13.5],
        [8, 0.7, 30.0, 13.5],
        [15, 2.7, 31.0, 13.3],
        [21, 5.0, 30.0, 12.1],
        [26, 8.7, 29.7, 9.3],
    ]
)


def quat(rot):
    return np.roll(Rotation.from_matrix(rot).as_quat(), 1)


def fork(a, b, sign):
    return np.array(
        [
            [x, sign * y, z]
            for x, lo, hi, inner, outer in (a, b)
            for z in (lo, hi)
            for y in (inner, outer)
        ]
    )


def cheek(a, b):
    return np.array(
        [[x, y, z] for x, lo, hi, w in (a, b) for z in (lo, hi) for y in (-w, w)]
    )


def model(hz=4000, offset=0.0, depth=DEPTH, bearing=0.09, rolling=0.00008):
    root = g.pair(1.0 / hz)
    root.find("option").attrib.update(
        iterations="42",
        tolerance="1e-9",
        jacobian="sparse",
        impratio="7",
        # Match the native float32 convex penetration tolerance (0.1 um).
        # Nanometre refinement can exhaust the EPA horizon at flat contacts.
        ccd_tolerance="1e-7",
    )
    world = root.find("worldbody")
    for side, base in zip(
        ["left", "right"], [[-0.481, -0.372, 0], [0.634, 0.052, 0]], strict=True
    ):
        world.find(f"body[@name='{side}_fr3v2_link0']").set("pos", g.text(base))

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

    part(world, "table", [0, 0, -25], [870, 650, 25], 0, mu=0.81)
    stock = free("stock", [0, offset, T * 0.5])
    r = BORE
    for i, (x0, x1, y0, y1) in enumerate(
        [
            (-L / 2, NAIL - r, -W / 2, W / 2),
            (NAIL + r, L / 2, -W / 2, W / 2),
            (NAIL - r, NAIL + r, -W / 2, -r),
            (NAIL - r, NAIL + r, r, W / 2),
        ]
    ):
        part(
            stock,
            "wood" + str(i),
            [(x0 + x1) / 2, (y0 + y1) / 2, 0],
            [(x1 - x0) / 2, (y1 - y0) / 2, T / 2],
            730.0 * (x1 - x0) * (y1 - y0) / (L * W),
            mu=0.39,
        )
    nail = free("nail", [NAIL, offset, T - depth])
    part(
        nail,
        "shank",
        [0, 0, HEIGHT * 0.5],
        [1.5, HEIGHT * 0.5 - 1.5],
        4.2,
        "capsule",
        0.22,
    )
    for i in range(4):
        for geom, mu in [("shank", bearing), ("head", 0.39)]:
            E(
                root.find("contact"),
                "pair",
                geom1=geom,
                geom2="wood" + str(i),
                condim=6,
                friction=[mu, mu, 0.00016, rolling, rolling],
                solref=[0.0011, 1],
                solimp=[0.97, 0.997, 0.00016],
                margin=0,
            )
    ang = np.arange(32) * np.pi / 16.0
    cap = np.vstack(
        [
            np.c_[r * np.cos(ang), r * np.sin(ang), np.full(len(ang), z + HEIGHT)]
            for z, r in [(0.0, 5.0), (0.24, 5.25), (1.39, 5.25), (1.70, 4.83)]
        ]
    )
    E(root.find("asset"), "mesh", name="disc", vertex=cap * M)
    part(nail, "head", [0, 0, 0], [1.0], 1.13, "mesh", 0.21, mesh="disc")
    tool = free("hammer", START)

    def steel(name, verts, mass):
        E(root.find("asset"), "mesh", name=name, vertex=verts * M)
        part(tool, name, [0, 0, 0], [1], mass, "mesh", 0.28, mesh=name)

    for j, (a, b) in enumerate(itertools.pairwise(PRONG)):
        for sign in [-1, 1]:
            steel(f"tine{j}_{sign + 1}", fork(a, b, sign), [3, 6, 11][j])
    for j, (a, b) in enumerate(itertools.pairwise(CHEEK)):
        steel("rock" + str(j), cheek(a, b), [11, 18, 22, 24, 23, 15, 9][j])
    part(
        tool,
        "neck",
        [30.0, 0, 23.5],
        [9.0, 9.0],
        23.0,
        "cylinder",
        quat=quat(g.rot("y", np.pi / 2)),
    )
    part(
        tool,
        "face",
        [42.0, 0, 29.5],
        [12.8, 6.0],
        38.0,
        "cylinder",
        quat=quat(g.rot("y", np.pi / 2)),
    )
    part(tool, "shaft", [0, 0, 94], [9.7, 7.4, 75], 67)
    part(tool, "handle", [0, 0, GRAB], [17.8, WIDTH, 57.0], 72, mu=1.20)
    # Steel on steel responds faster than the generic wood and tool
    # contacts. Keep the same friction and impedance as the mixed pair.
    E(
        root.find("contact"),
        "pair",
        geom1="head",
        geom2="face",
        condim=3,
        friction=[0.28, 0.28, 0.00012, 0.00001, 0.00001],
        solref=[0.00075, 1],
        solimp=[0.965, 0.997, 0.00018],
        margin=0,
    )
    m = mj.MjModel.from_xml_string(et.tostring(root, encoding="unicode"))
    assert m.nq == 79 and m.nv == 76 and m.neq == m.nmocap == 0
    return m
