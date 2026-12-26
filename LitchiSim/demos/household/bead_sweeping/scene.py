"""Free dustpan, brush with flexible tufts, and loose beads. Dimensions in mm."""

import xml.etree.ElementTree as et

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from demos.industrial.insole_trimming import geometry as g
from litchisim.engine.backend.custom.beam import SupportedBeam

E = g.element
MM = 0.001
LIP = -24
DEPTH = 114
WIDTH = 94
ROUND = 25
WALL = 2.4
GRASP = LIP - DEPTH - 55
PICK = 183
STRIPS = 10
PITCH = 12
LENGTH = 27
N = 44
R = 4.6
PROFILE = [(3.15, -3.1), (4.2, -2.43), (R, -1.32), (R, 1.32), (4.2, 2.43), (3.15, 3.1)]
FLOOR = 1.8
RAMP = 18
TOE = 0.16
CREST = 2.3
START = 72 + 2 * STRIPS
SPLAY = np.deg2rad(15)


def bending(young):
    """Condense a cantilever bundle's first lateral displacement into its tip slide."""
    radius = 0.14 * MM
    area = 1080 * np.pi * radius**2
    ei = young * area * radius**2 / 4
    kga = (5 / 6) * young * area / (2 * (1 + 0.38))
    # The support-to-centre half under a unit central load carries 0.5 N.
    span = np.linspace(-LENGTH, LENGTH, 25) * MM
    beam = SupportedBeam(span, (0, 24), bending_rigidity_nm2=ei, shear_rigidity_n=kga)
    response = beam.point_load_response(np.zeros(25), 12)
    return 0.5 / response.compliance, 1 - response.unit.deflection_m[
        12:
    ] / response.compliance


def scatter(seed):
    rng = np.random.default_rng(seed)
    cloud = []
    for _ in range(10000):
        x, y = rng.normal([57, 1], [46, 39])
        if (
            -6 < x < 134
            and abs(y) < 63
            and all((x - a) ** 2 + (y - b) ** 2 > (2 * R + 1.1) ** 2 for a, b in cloud)
        ):
            cloud.append((x, y))
            if len(cloud) == N:
                return np.asarray(cloud)
    raise RuntimeError("Could not place nonintersecting beads")


def ramp():
    return np.array(
        [
            [x, y, z]
            for x, h in [(-RAMP, CREST), (0, TOE)]
            for y in [-WIDTH, WIDTH]
            for z in [0, h]
        ]
    )


def walls():
    # Tapered rails from the mouth to the rear return.
    for sign in [-1, 1]:
        yield np.array(
            [
                [x, sign * y, z]
                for x, h in [(ROUND - DEPTH, 26.2), (-5, 5.5)]
                for y in [WIDTH - WALL, WIDTH]
                for z in [0, h]
            ]
        )


def corner(side, t, r):
    return [ROUND - DEPTH - r * np.cos(t), side * (WIDTH - ROUND + r * np.sin(t))]


def height(x):
    return 5.5 - 20.7 * (x + 5) / (DEPTH - ROUND - 5)


def corners():
    for side in (-1, 1):
        for a in range(4):
            edges = [
                corner(side, k * np.pi / 8, r)
                for k in [a, a + 1]
                for r in [ROUND - WALL, ROUND]
            ]
            yield np.array([[x, y, z] for x, y in edges for z in [0, height(x)]])


def tray():
    for side in (-1, 1):
        for x, y in [[-RAMP, side * WIDTH]] + [
            corner(side, k * np.pi / 8, ROUND) for k in range(5)
        ]:
            for z in [0, FLOOR]:
                yield [x, y, z]


def make(dt, seed=7, young=1.8e9):
    root = g.pair(dt)
    root.find("option").set("jacobian", "sparse")
    world = root.find("worldbody")

    def solid(body, name, xyz, size, grams, **kw):
        props = {
            "name": name,
            "type": "box",
            "pos": np.array(xyz) * MM,
            "size": np.array(size) * MM,
            "mass": grams * MM,
            "friction": [0.44, 0.0004, 0.00003],
            "solref": [0.0013, 1],
            "solimp": [0.965, 0.997, 0.00032],
        }
        return E(body, "geom", **{**props, **kw})

    def convex(body, name, points, grams):
        E(root.find("asset"), "mesh", name=name, vertex=points * MM)
        E(
            body,
            "geom",
            name=name,
            type="mesh",
            mesh=name,
            mass=grams * MM,
            friction=[0.52, 0.00035, 0.00003],
            solref=[0.0013, 1],
            solimp=[0.965, 0.997, 0.00032],
        )

    def free(name, xyz, **kwargs):
        obj = E(world, "body", name=name, pos=np.asarray(xyz) * MM, **kwargs)
        E(obj, "freejoint", name=name)
        return obj

    solid(
        world,
        "table",
        [0, 0, -30],
        [870, 740, 30],
        0,
        priority=1,
        friction=[0.53, 0.0004, 0.00003],
    )
    pan = free("pan", [LIP, 0, 0.04])
    convex(pan, "tray", np.array(list(tray())), 29)
    convex(pan, "lip", ramp(), 4)
    for i, vertices in enumerate(walls()):
        convex(pan, f"wall{i}", vertices, 4.0)
    for i, vertices in enumerate(corners()):
        convex(pan, f"fillet{i}", vertices, 0.45)
    solid(pan, "back", [-DEPTH + WALL / 2, 0, 16], [WALL / 2, WIDTH - ROUND, 16], 10)
    solid(pan, "grip", [-DEPTH - 58, 0, 18], [58, 23, 14], 30)
    brush = free("brush", [PICK, 0, 0.04])
    solid(brush, "head", [0, 0, LENGTH + 15], [23, 62, 15], 61)
    k, _ = bending(young)
    for j in range(STRIPS):
        y = (j - (STRIPS - 1) / 2) * PITCH
        name = "tuft" + str(j)
        tip = E(brush, "body", name=name, pos=[0, y * MM, 0])
        # Opposing splay in each bundle cancels the cross term. Resolve
        # transverse compliance into the sweep and support directions.
        for suffix, axis, weight in [
            ("", [1, 0, 0], np.cos(SPLAY) ** 2),
            ("_z", [0, 0, 1], np.sin(SPLAY) ** 2),
        ]:
            stiff = k / weight
            E(
                tip,
                "joint",
                name=name + suffix,
                type="slide",
                axis=axis,
                stiffness=stiff,
                armature=0,
                frictionloss=0,
                damping=0.74 * np.sqrt(0.00165 * stiff),
            )
        solid(tip, name, [0, 0, 6], [17, PITCH / 2 - 0.1, 6], 1.65)
    angles = np.arange(20) * np.pi / 10
    shape = np.array(
        [[r * np.cos(t), r * np.sin(t), z] for r, z in PROFILE for t in angles]
    )
    E(root.find("asset"), "mesh", name="barrel", vertex=shape * MM)
    rots = Rotation.random(N, random_state=61).as_quat(scalar_first=True)
    for i, (x, y) in enumerate(scatter(seed)):
        name = "bead" + str(i)
        z = -(
            shape @ Rotation.from_quat(rots[i], scalar_first=True).as_matrix()[2]
        ).min()
        bead = free(name, [x, y, z + 0.03], quat=rots[i])
        E(
            bead,
            "geom",
            name=name,
            type="mesh",
            mesh="barrel",
            mass=0.00031,
            priority=2,
            condim=3,
            friction=[0.28, 0.00024, 0.00003],
            solref=[0.0015, 1],
            solimp=[0.956, 0.993, 0.00027],
        )
    m = mj.MjModel.from_xml_string(et.tostring(root, encoding="unicode"))
    if m.neq or m.nu or np.any(m.dof_armature[58:]) or m.nq != START + N * 7:
        raise RuntimeError(
            "Expected two robots, two free tools with elastic tips and loose beads"
        )
    return m
