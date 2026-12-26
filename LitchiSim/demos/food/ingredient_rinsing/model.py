"""A fixed tap over a steel sink with two rest rails and a removable open dish."""

import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from litchisim.engine.robot.panda_contact import text
from litchisim.engine.robot.sharpa_wave import N, workcell

BASE = ((-0.305, -0.685, 0.0), (0.275, 0.395, np.pi + 0.3))
FPS = 25
REST_Z = 0.027
TRAY = np.array([-0.095, -0.103, REST_Z + 0.0001])
TAP = np.array([0.0, 0.073, 0.398])
TAP_YAW = np.deg2rad(26.0)
TAP_AXIS = np.array([np.cos(TAP_YAW), np.sin(TAP_YAW), 0.0])
REACH = 0.315
STEM = TAP + REACH * TAP_AXIS
RX, RY = 0.108, 0.054
RAD = 0.0245
HALF = 0.0065
# Estimated effective density, including the air spaces in the flesh.
DENSITY = 925
SLICE_MASS = DENSITY * np.pi * RAD**2 * (2.0 * HALF)
FLOOR = 0.006
START_Z = FLOOR + HALF + 0.0003
ROUND = np.array([[0.02, -0.013, START_Z], [0.072, -0.024, START_Z]])
RIM = 0.046
DRAIN = -0.118
DIVIDER = -0.032
STRAINERS = (-0.226, 0.040)


def slice_hull():
    # Convex bevels match the slight rounding of both cut edges.
    ring = np.arange(40) * (2.0 * np.pi / 40)
    rim = np.column_stack((np.cos(ring), np.sin(ring)))
    layers = [
        (RAD - 0.0007, -HALF),
        (RAD, -HALF + 0.0007),
        (RAD, HALF - 0.0007),
        (RAD - 0.0007, HALF),
    ]
    vertices = np.vstack([np.c_[r * rim, np.full(len(ring), z)] for r, z in layers])
    return vertices


def build(dt):
    xml = ET.fromstring(f"""<mujoco model="Rinsing">
    <compiler angle="radian" autolimits="true"/>
    <option timestep="{dt}" integrator="implicitfast" cone="elliptic" impratio="8" iterations="45" ls_iterations="60"/>
    <asset/><worldbody/><actuator/><contact/></mujoco>""")
    world, visual, art, speeds = workcell(xml, BASE)

    def geom(parent, name, p, h, m=None, kind="box", mu=0.55, food=False, euler=None):
        props = {
            "name": name,
            "type": kind,
            "pos": text(p),
            "contype": "16" if food else ("8" if m else "4"),
            "conaffinity": "31",
            "friction": text([mu, 0.0006, 0.00008]),
            "solref": ".0045 1",
            "solimp": ".95 .99 .001",
            "priority": "1" if food else "0",
        }
        if food:
            props["mesh"] = "slice_hull"
        else:
            props["size"] = text(h)
        if euler is not None:
            props["euler"] = text(euler)
        if m is not None:
            props["mass"] = str(m)
        ET.SubElement(parent, "geom", **props)

    geom(world, "sink_floor", [0.0, 0.0, DRAIN - 0.008], [0.218, 0.286, 0.008])
    for s in (-1, 1):
        geom(
            world,
            f"sink_rest{s}",
            [TRAY[0] + 0.085 * s, TRAY[1], REST_Z - 0.008],
            [0.009, 0.049, 0.008],
        )
        geom(world, f"sink_end{s}", [0.454 * s, 0, -0.073], [0.236, 0.65, 0.073])
        geom(world, f"sink_side{s}", [0, 0.374 * s, -0.073], [0.218, 0.088, 0.073])
    # Low centre rim between the draining board and the wash bowl.
    geom(world, "sink_divider", [0.0, DIVIDER, -0.065], [0.217, 0.022, 0.053])
    geom(world, "tap_stem", [*STEM[:2], 0.216], [0.016, 0.216], kind="cylinder")
    geom(
        world,
        "tap_arm",
        TAP + 0.5 * REACH * TAP_AXIS + [0, 0, 0.034],
        [REACH * 0.5 + 0.012, 0.012, 0.012],
        euler=[0, 0, TAP_YAW],
    )
    geom(world, "tap_spout", TAP + [0, 0, 0.014], [0.012, 0.014], kind="cylinder")

    def free(name, pos):
        b = ET.SubElement(world, "body", name=name, pos=text(pos))
        ET.SubElement(b, "freejoint", name=name)
        return b

    b = free("dish", TRAY)
    geom(b, "dish_base", [0, 0, 0.003], [RX + 0.004, RY + 0.004, 0.003], 0.086, mu=0.74)
    for s in (-1, 1):
        geom(
            b,
            f"dish_end{s}",
            [s * (RX + 0.002), 0, 0.026],
            [0.002, RY + 0.004, 0.020],
            0.011,
        )
        geom(
            b, f"dish_wall{s}", [0, s * (RY + 0.002), 0.026], [RX, 0.002, 0.020], 0.016
        )
    vertices = slice_hull()
    ET.SubElement(
        xml.find("asset"), "mesh", name="slice_hull", vertex=text(vertices.ravel())
    )
    for j, p in enumerate(ROUND):
        b = free(f"round{j}", TRAY + p)
        geom(
            b,
            f"round{j}",
            [0.0, 0.0, 0.0],
            None,
            SLICE_MASS,
            "mesh",
            0.205,
            True,
        )
    m = mj.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))
    for j in (0, 29):
        m.dof_armature[j : j + 7] = [0.18, 0.18, 0.16, 0.114, 0.09, 0.065, 0.06]
    assert (m.nu, m.nq, m.nv) == (N, N + 21, N + 18)
    return m, (visual, art), np.array(speeds)
