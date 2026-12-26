"""A loose vase and three free cut roses. Layout and profiles in millimetres."""

import itertools
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from demos.industrial.insole_trimming import geometry as g
from litchisim.engine.backend.custom.beam import SupportedBeam

from .lamina import BLOOM, STEM, attach, filters

E = g.element
M = 0.001
VASE = np.array([77.0, 103.0, 0.0])
START = np.array([-74.0, -67.0, 45.0])
N = 10
STEP = 34.0
RADIUS = 3.8
NECK = 172.0
FLOOR = 10.0
WALL = 4.0
PROFILE = [(7, 49), (45, 54), (123, 35), (156, 33), (NECK, 38)]
FACETS = 28
# Cut end, initial tangent and length. Two stems already lean across the mouth.
ROSES = [
    (START, [0, 0, 1], STEP),
    (VASE + [29.1, -30, 14], [-0.34, 0.28, 1], 31.0),
    (VASE + [-37, -19, 14], [0.36, 0.25, 1], 34.0),
]


def spring(length, young_pa):
    r = RADIUS * M
    area = np.pi * r * r
    shear = 0.9 * young_pa * area / (2 * 1.34)
    beam = SupportedBeam(
        [0, length, 2 * length],
        (0, 2),
        bending_rigidity_nm2=young_pa * area * r * r / 4,
        shear_rigidity_n=shear,
    )
    mid = beam.solve([0, 0.01, 0]).deflection_m[1]
    return 0.01 * length**2 / (4 * mid)


def part(parent, name, kind, pos, sz, mass, **kw):
    return E(
        parent,
        "geom",
        name=name,
        type=kind,
        pos=np.array(pos) * M,
        size=np.array(sz) * M,
        mass=mass * M,
        solref=[0.0016, 1],
        solimp=[0.96, 0.997, 0.00045],
        friction=[0.60, 0.00035, 0.00003],
        margin=0,
        **kw,
    )


def loose(world, name, xyz, R=None):
    if R is None:
        R = np.eye(3)
    b = E(
        world,
        "body",
        name=name,
        pos=xyz * M,
        quat=Rotation.from_matrix(R).as_quat(scalar_first=True),
    )
    E(b, "freejoint", name=name)
    return b


def vase(w):
    body = loose(w, "vase", VASE)
    part(body, "floor", "cylinder", [0, 0, FLOOR / 2], [49, FLOOR / 2], 162.0)
    for j, ((z, r), (h, s)) in enumerate(itertools.pairwise(PROFILE)):
        tilt = np.arctan2(s - r, h - z)
        for i in range(FACETS):
            angle = 2 * np.pi * i / FACETS
            mat = g.rot("z", angle) @ g.rot("y", tilt)
            center = g.rot("z", angle) @ [(r + s - WALL) / 2, 0, (z + h) / 2]
            part(
                body,
                f"wall{j}_{i}",
                "box",
                center,
                [
                    WALL / 2,
                    max(r, s) * np.tan(np.pi / FACETS),
                    np.hypot(s - r, h - z) / 2 + 0.1,
                ],
                (h - z) * 1.52 / FACETS,
                quat=Rotation.from_matrix(mat).as_quat(scalar_first=True),
            )


def flower(w, i, pose, young_pa, asset, scale):
    xyz, direction, ds = pose
    R = Rotation.align_vectors([direction], [[0, 0, 1]])[0].as_matrix()
    b = loose(w, f"stem{i}_0", xyz, R)
    k = spring(ds * M, young_pa)
    stem = []
    for j in range(N):
        if j:
            b = E(b, "body", name=f"stem{i}_{j}", pos=[0, 0, ds * M])
            for axis in (0, 1):
                E(
                    b,
                    "joint",
                    name=f"bend{i}_{j}_{axis}",
                    type="hinge",
                    axis=np.eye(3)[axis],
                    damping=0.006,
                    stiffness=k,
                    armature=0,
                    limited="false",
                )
        stem.append(b)
        part(
            b,
            f"stalk{i}_{j}",
            "capsule",
            [0, 0, ds / 2],
            [RADIUS, ds / 2],
            np.pi * RADIUS**2 * ds * 0.00079,
            **filters(i, STEM),
        )
    budget = 11.4 - attach(asset, stem, i, ds, scale)
    assert budget > 0
    part(b, f"head{i}", "sphere", [0, 0, ds + 15], [6.0], budget, **filters(i, BLOOM))


def make(hz=2500, young_pa=165.0e6, scale=1.0):
    root = g.pair(1 / hz)
    root.find("option").set("jacobian", "sparse")
    w = root.find("worldbody")
    part(w, "table", "box", [0, 0, -30], [840, 690, 30], 0)
    vase(w)
    for i, pose in enumerate(ROSES):
        flower(w, i, pose, young_pa, root.find("asset"), scale)
    m = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    assert m.neq == m.nu == m.nmocap == 0 and not np.any(m.dof_armature[58:])
    return m
