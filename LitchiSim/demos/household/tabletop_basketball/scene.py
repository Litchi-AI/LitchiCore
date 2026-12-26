"""A free tabletop basketball court, spring lever, backboard and loose ball."""

from xml.etree import ElementTree as et

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from demos.industrial.insole_trimming import geometry as g
from litchisim.engine.backend.custom.beam import SupportedBeam

E = g.element
HZ = 6000
PIVOT = np.array([0.042, 0, 0.067])
CUP = np.array([0.095, 0, 0.044])
TAB = np.array([0.156, 0, 0.046])
RAD = 0.021
MASS = 0.009
HOOP = np.array([-0.151, 0, 0.229])
RIM = 0.053
BOARD = -0.231
BACK = -0.251
FRONT = 0.031
SLOPE = 0.146
W = 0.111
LEAF = 0.056
WIDTH = 0.022
GAUGE = 0.00038


def deck(x):
    return 0.031 + (FRONT - x) * SLOPE


def spring(young=192e9):
    # Half the symmetric central load bends each cantilever.
    beam = SupportedBeam(
        np.linspace(-LEAF, LEAF, 33),
        (0, 32),
        bending_rigidity_nm2=young * WIDTH * GAUGE**3 / 12,
        shear_rigidity_n=5 / 6 * young / (2 * 1.3) * WIDTH * GAUGE,
    )
    answer = beam.point_load_response(np.zeros(33), 16)
    return 0.5 / answer.compliance, 1 - answer.unit.deflection_m[
        16:
    ] / answer.compliance


def compression(angle):
    return np.maximum(0, LEAF * np.sin(angle) + 0.002)


def quat(axis, angle):
    return Rotation.from_euler(axis, angle).as_quat(scalar_first=True)


def circle(center, r, n):
    t = np.arange(n) * np.pi * 2 / n
    return center + np.c_[r * np.cos(t), r * np.sin(t), t * 0]


def model(base=(0.501, 0.416, 0), net=None):
    root = g.pair(1 / HZ)
    root.find("option").attrib.update(
        iterations="30", tolerance="1e-9", jacobian="sparse", impratio="5"
    )
    w = root.find("worldbody")
    for side, pos, a in [
        ("left", [-0.717, -0.510, 0], np.pi / 2),
        ("right", base, np.arctan2(-base[1], 0.18 - base[0])),
    ]:
        b = w.find(f"body[@name='{side}_fr3v2_link0']")
        b.set("pos", g.text(pos))
        b.set("quat", g.text(quat("z", a)))

    def part(b, name, pos, sz, mass, kind="box", **kw):
        return E(
            b,
            "geom",
            name=name,
            pos=pos,
            size=sz,
            type=kind,
            mass=mass,
            friction=[0.54, 0.00016, 0.0001],
            margin=0,
            solref=[0.0016, 1],
            solimp=[0.95, 0.991, 0.0002],
            **kw,
        )

    def loop(b, name, p, r, radius, n, mass):
        pts = circle(p, r, n)
        for j, (a, c) in enumerate(zip(pts, np.roll(pts, -1, axis=0), strict=True)):
            E(
                b,
                "geom",
                name=name + str(j),
                type="capsule",
                fromto=np.r_[a, c],
                size=radius,
                mass=mass / n,
                friction=[0.56, 0.0001, 0.0001],
                solref=[0.001, 1],
                solimp=[0.93, 0.992, 0.0002],
                margin=0,
            )

    part(w, "table", [0, 0, -0.025], [0.87, 0.65, 0.025], 0)
    cabinet = E(w, "body", name="court", pos=[0, 0, 0.00001])
    E(cabinet, "freejoint", name="court")
    part(cabinet, "tray", [-0.051, 0, 0.012], [0.21, W + 0.01, 0.008], 0.52)
    part(cabinet, "nose", [0.193, 0, 0.012], [0.061, 0.060, 0.008], 0.073)
    mid = (BACK + FRONT) / 2
    part(
        cabinet,
        "floor",
        [mid, 0, deck(mid) - 0.004],
        [0.5 * (FRONT - BACK) * np.hypot(1, SLOPE), W, 0.004],
        0.108,
        quat=quat("y", np.arctan(SLOPE)),
    )
    part(cabinet, "return", [FRONT, 0, 0.043], [0.003, W, 0.022], 0.019)
    part(cabinet, "backboard", [BOARD, 0, 0.204], [0.006, W, 0.145], 0.128)
    for s in [-1, 1]:
        part(
            cabinet,
            f"wall{s}",
            [mid, s * (W + 0.004), 0.070],
            [0.143, 0.004, 0.05],
            0.045,
        )
        for x in [-0.223, 0.134]:
            part(
                cabinet,
                f"foot{x}_{s}",
                [x, s * 0.101, 0.002],
                [0.012, 0.012, 0.002],
                0.003,
            )
    loop(cabinet, "rim", HOOP, RIM, 0.003, 32, 0.015)
    part(
        cabinet,
        "neck",
        [(BOARD + HOOP[0] - RIM) / 2, 0, HOOP[2] - 0.001],
        [(HOOP[0] - RIM - BOARD) / 2, 0.014, 0.003],
        0.006,
    )
    lever = E(cabinet, "body", name="lever", pos=PIVOT)
    E(
        lever,
        "joint",
        name="lever",
        type="hinge",
        axis=[0, 1, 0],
        range=[-0.012, 0.40],
        limited="true",
        armature=0,
        damping=0.0012,
        solreflimit=[0.00068, 1],
        solimplimit=[0.975, 0.998, 0.0004],
    )
    part(
        lever,
        "arm",
        [0.048, 0, 0.016],
        [0.052, 0.012, 0.0035],
        0.004,
        quat=quat("y", -0.415),
    )
    part(lever, "paddle", [0.131, 0, 0.040], [0.039, 0.012, 0.003], 0.002)
    part(lever, "button", TAB, [0.018, 0.016, 0.004], 0.0025)
    part(lever, "bowl", CUP - [0, 0, 0.0025], [0.025, 0.0025], 0.003, "cylinder")
    loop(lever, "lip", CUP + [0, 0, 0.005], 0.018, 0.0024, 18, 0.0014)
    if net is not None:
        net.add(root, cabinet)
    ball = E(w, "body", name="ball", pos=PIVOT + CUP + [0, 0, RAD + 0.00018])
    E(ball, "freejoint", name="ball")
    body = part(
        ball,
        "orange",
        [0, 0, 0],
        RAD,
        MASS,
        "sphere",
        priority=2,
        condim=6,
        conaffinity=17,
    )
    body.attrib.update(
        solref=".00125 .245", solimp=".80 .982 .00065", friction=".47 .000085 .00027"
    )
    return mj.MjModel.from_xml_string(et.tostring(root, encoding="unicode"))
