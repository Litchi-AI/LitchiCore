"""Two Sharpa Wave hands sharing a free rolling pin. The knife stays on the board."""

import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from litchisim.engine.robot.panda_contact import text
from litchisim.engine.robot.sharpa_wave import (
    BAR,
    CLOSED,
    GRASP,
    OPEN,
    grip,
    quat,
    rz,
    workcell,
)

from .hands import solve

BOARD = (0.375, 0.233, 0.009)
RADIUS = 0.022
SPAN = 0.082
BLADE = 0.085

BASE = ((-0.467, -0.387, 0.805), (0.467, -0.387, np.pi - 0.805))
PARK = (-0.025, 0.15)
LEVEL = (0.045, 0.004)
SECONDS = 8.32
APPROACH = SECONDS + 1.0  # No pinch stage.
HAND = 0.160
HEXT = 0.277
CX, CY = 0.035, 0.134
EDGE = (0.316, 0.144, 0.003)
BANK = Rotation.from_euler("x", 19.0, degrees=True).as_matrix()
THETA = np.deg2rad(107.0)


def add_tool(world, a, yaw):
    name = ("pin", "blade")[a]
    body = ET.SubElement(
        world, "body", name=name, pos=text(EDGE if a else [0.0, PARK[0], LEVEL[0]])
    )
    for k, ax in enumerate(("1 0 0", "0 1 0", "0 0 1") * 2):
        ET.SubElement(
            body,
            "joint",
            name=name + str(k),
            axis=ax,
            type="slide" if k < 3 else "hinge",
        )
    rot = rz(THETA) @ Rotation.from_euler("x", np.pi / 2).as_matrix() if a else BANK
    ET.SubElement(body, "site", name="edge" + str(a), quat=quat(rot), size=".001")

    def geo(label, kind, p, h, mass, basis=np.eye(3)):
        ET.SubElement(
            body,
            "geom",
            name=label,
            type=kind,
            pos=text(rot @ p),
            size=text(h),
            quat=quat(rot @ basis),
            mass=str(mass),
            contype=str(8 << a),
            conaffinity="31",
            solref=".0045 1",
            solimp=".95 .99 .001",
            friction=".4 .001 .0001",
        )

    if not a:
        geo(
            "pin_roller",
            "cylinder",
            [0, 0, 0],
            [RADIUS, SPAN],
            0.174,
            Rotation.from_euler("y", np.pi / 2).as_matrix(),
        )
        for j, sign in enumerate([-1, 1]):
            c = (SPAN + HEXT) * 0.5
            geo(
                ("pin_handle", "pin_right")[j],
                "box",
                [sign * c, 0.0, 0.0],
                [c - SPAN, 0.014, 0.012],
                0.08,
            )
    else:
        geo("blade_steel", "box", [0, 0, 0.038], [BLADE, 0.0028, 0.038], 0.32)
        geo(
            "blade_handle", "box", [-0.143, 0.004, 0.023], [0.058, 0.0068, 0.014], 0.089
        )


def build(dt, yaw=0.0):
    xml = ET.fromstring(f"""<mujoco model="Pastry board"><compiler angle="radian" autolimits="true"/>
    <option timestep="{dt}" integrator="implicitfast" iterations="14" ls_iterations="64" cone="elliptic" impratio="6">
      <flag nativeccd="disable"/>
    </option>
    <asset/><worldbody>
    <geom type="box" name="counter" size=".84 .79 .025" pos="0 0 -.043" contype="4" conaffinity="27"/>
    <geom type="box" name="board" size="{text(BOARD)}" pos="{text([CX, CY, -BOARD[2]])}" contype="4" conaffinity="27" solref=".0045 1"/>
    </worldbody><actuator/><contact/></mujoco>""")
    world, visual, art, speeds = workcell(xml, BASE)
    for a in range(2):
        add_tool(world, a, yaw)
    m = mj.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))
    for j in [0, 29]:
        m.dof_armature[j : j + 7] = [0.18, 0.18, 0.16, 0.114, 0.044, 0.044, 0.038]
    return m, (visual, art), np.array(speeds)


def tracks(gap, depth, yaw, offset, close, ungrasp=False):
    # These 25 Hz targets drive wrist IK. Neither the roller nor the dough is keyed.
    path = np.loadtxt(
        Path(__file__).with_name("rolling.csv"), delimiter=",", skiprows=1
    )
    path[:, 3] += gap - 0.0085
    paths = [[], []]
    for a in (0, 1):

        def add(t, y=PARK[0], z=LEVEL[0], q=CLOSED, x=0.0, az=0.0):
            zz = az + (np.pi if a else 0)
            obj = grip(a, 0.0, z - BAR[a], OPEN if ungrasp else q, zz)
            obj[:3] += np.array([x, y, 0.0]) + rz(az) @ [(-1, 1)[a] * HAND, 0, 0]
            # Represent the mirrored wrist relative to its fixed tool mount.
            if a:
                obj[3:6] = Rotation.from_matrix(
                    Rotation.from_rotvec(obj[3:6]).as_matrix() @ rz(np.pi)
                ).as_rotvec()
            M = rz(az) @ BANK @ rz(-az)
            center = np.array([x, y, z])
            obj[:3] = center + M @ (obj[:3] - center)
            obj[3:6] = Rotation.from_matrix(
                M @ Rotation.from_rotvec(obj[3:6]).as_matrix()
            ).as_rotvec()
            if t >= 0.999:
                k = min(len(path) - 1, int(round((t - 1.0) / 0.04)))
                tilt = path[k, 4]
                T = (
                    rz(az)
                    @ Rotation.from_euler("y", tilt, degrees=True).as_matrix()
                    @ rz(-az)
                )
                obj[:3] = center + T @ (obj[:3] - center)
                obj[3:6] = Rotation.from_matrix(
                    T @ Rotation.from_rotvec(obj[3:6]).as_matrix()
                ).as_rotvec()
            paths[a].append((t, obj))

        add(0.0, q=GRASP)
        add(0.28)
        add(0.58, -0.025, 0.039)
        for i, (y, x, az, z, _) in enumerate(path):
            add(1.0 + i * 0.04, y, z, x=x, az=az)
        add(SECONDS, y, z, x=x, az=az)
    return paths


def plan(m, hz, **params):
    initial = (
        [-1.7229, -0.93352, 1.81543, -2.27169, 2.12165, 2.04301, -0.34871],
        [1.7229, -0.93352, -1.81543, -2.27169, -2.12165, 2.04301, -1.22209],
    )
    return solve(m, hz, tracks(**params), SECONDS, initial=initial, rolling=True)
