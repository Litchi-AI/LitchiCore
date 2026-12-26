"""Two Sharpa Wave hands, two unactuated six-DOF pastry tools and IK."""

import itertools
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.spatial.transform import Rotation

from litchisim.engine.robot.panda_contact import text
from litchisim.engine.robot.panda_pair import HOME
from litchisim.engine.robot.sharpa_wave import (
    BAR,
    CLOSED,
    GRASP,
    OPEN,
    REST,
    N,
    flange,
    grip,
    quat,
    rz,
    workcell,
)

from .arms import BLADE, BOARD, RADIUS, SPAN

BASE = ((-0.503, -0.144, 0.0), (0.503, 0.144, np.pi))
PARK = (-0.188, 0.188)
LEVEL = (RADIUS, 0.00008)
HALF = (0.077, 0.014, 0.012)
APPROACH = 20.8
SECONDS = 26.0


def add_tool(world, a, yaw):
    # Three translations and three rotations, with no controller, spring
    # or kinematic link to a hand. Outboard feet support the parked tool.
    name = ("pin", "blade")[a]
    body = ET.SubElement(world, "body", name=name, pos=text([0.0, PARK[a], LEVEL[a]]))
    for axis, letter in [
        ("1 0 0", "across"),
        ("0 1 0", "slide"),
        ("0 0 1", "lift"),
    ]:
        ET.SubElement(
            body,
            "joint",
            name=name + "_" + letter,
            axis=axis,
            type="slide",
        )
    for axis, letter in [("1 0 0", "roll"), ("0 1 0", "pitch"), ("0 0 1", "yaw")]:
        ET.SubElement(
            body,
            "joint",
            name=name + "_" + letter,
            axis=axis,
            type="hinge",
            pos=text([0.0, 0.0, BAR[a] * 0.46]),
        )
    rot = rz(yaw if a else 0.0)
    ET.SubElement(body, "site", name="edge" + str(a), quat=quat(rot), size=".001")

    def geom(part, kind, p, size, mass, vertical=True):
        r = rot if vertical else rot @ Rotation.from_euler("y", np.pi / 2).as_matrix()
        ET.SubElement(
            body,
            "geom",
            name=name + "_" + part,
            type=kind,
            pos=text(rot @ p),
            quat=quat(r),
            size=text(size),
            mass=str(mass),
            contype=str(8 << a),
            conaffinity="31",
            solref=".0045 1",
            solimp=".95 .99 .001",
            friction=".28 .001 .0001",
        )

    geom("handle", "box", [0, 0, BAR[a]], HALF, 0.068)
    for side in (-1, 1):
        geom(
            "leg" + str(side),
            "box",
            [side * 0.071, 0, (BAR[a] + 0.041) * 0.5],
            [0.005, 0.006, (BAR[a] - 0.041) * 0.5],
            0.014,
        )
    for i in (-1, 1):
        geom(
            "foot" + str(i),
            "box",
            [i * 0.112, 0.0, 0.002 - LEVEL[a] + 0.00005],
            [0.004, 0.010, 0.002],
            0.011,
        )
        upper = 0.058 if a else 0.0
        geom(
            "brace" + str(i),
            "box",
            [i * 0.112, 0.0, 0.5 * (upper - LEVEL[a] + 0.003)],
            [0.0035, 0.005, 0.5 * (upper + LEVEL[a] - 0.003)],
            0.008,
        )
        if a:
            geom(
                "rim" + str(i),
                "box",
                [i * 0.104, 0.0, 0.055],
                [0.008, 0.005, 0.003],
                0.003,
            )
    if not a:
        geom("roller", "cylinder", [0, 0, 0], [RADIUS, SPAN], 0.174, False)
        for side in (-1, 1):
            geom(
                "fork" + str(side),
                "box",
                [side * 0.113, 0, 0.023],
                [0.004, 0.006, 0.027],
                0.012,
            )
        geom("bridge", "box", [0, 0, 0.045], [0.116, 0.006, 0.004], 0.026)
    else:
        geom("steel", "box", [0, 0, 0.031], [BLADE, 0.0018, 0.031], 0.136)


def build(dt, yaw=0.0):
    xml = ET.fromstring(f"""<mujoco model="Pastry board"><compiler angle="radian" autolimits="true"/>
    <option timestep="{dt}" integrator="implicitfast" iterations="14" ls_iterations="64" cone="elliptic" impratio="6">
      <flag nativeccd="disable"/>
    </option>
    <asset/><worldbody>
    <geom type="box" name="counter" size=".84 .79 .025" pos="0 0 -.043" contype="4" conaffinity="27"/>
    <geom type="box" name="board" size="{text(BOARD)}" pos="0 0 -.009" contype="4" conaffinity="27" solref=".0045 1"/>
    </worldbody><actuator/><contact/></mujoco>""")
    world, visual, art, speeds = workcell(xml, BASE)
    for a in range(2):
        add_tool(world, a, yaw)
    m = mj.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))
    for j in [0, 29]:
        m.dof_armature[j : j + 7] = [0.18, 0.18, 0.16, 0.114, 0.044, 0.044, 0.038]
    return m, (visual, art), np.array(speeds)


def pinch(half, offset=0.0, raise_by=0.0):
    # Half span and flange translation in mm, Euler angles in degrees.
    table = np.array(
        [
            [
                16.0,
                -58.579551,
                10.653718,
                3.18312,
                -32.389854,
                95.41564,
                167.465761,
                0.929555,
                0.193726,
                0.035481,
                -0.265038,
                0.03,
                0.450705,
                -0.3191,
                0.892259,
                0.03,
            ],
            [
                23.0,
                -54.708243,
                10.085121,
                3.513989,
                -33.139736,
                86.894099,
                173.331213,
                0.982555,
                0.069039,
                0.153019,
                -0.142607,
                0.03,
                0.3302,
                -0.3191,
                0.914818,
                0.03,
            ],
            [
                30.0,
                -53.408412,
                9.252633,
                3.007778,
                -34.024679,
                84.288161,
                174.794079,
                1.027987,
                -0.040931,
                0.245319,
                -0.059369,
                0.03,
                0.253999,
                -0.309318,
                0.842646,
                0.151524,
            ],
            [
                40.0,
                -52.446737,
                7.982937,
                3.057172,
                -36.132661,
                79.942641,
                174.905955,
                1.094105,
                -0.196037,
                0.3286,
                0.031486,
                0.069945,
                0.181428,
                -0.280191,
                0.750274,
                0.290553,
            ],
            [
                49.0,
                -52.645083,
                8.520579,
                6.191958,
                -37.885329,
                74.09754,
                174.427695,
                1.11268,
                -0.3191,
                0.304406,
                0.052821,
                0.181871,
                0.164094,
                -0.227123,
                0.681992,
                0.362933,
            ],
        ]
    )
    t = PchipInterpolator(table[:, 0], table[:, 1:])(half * 1000.0)
    return np.r_[
        t[3:6] * 0.001 + [0.0, offset, raise_by],
        Rotation.from_euler("xyz", t[:3], degrees=True).as_rotvec(),
        t[6:],
        np.tile([0.65, 0.0, 1.54, 1.07], 2),
        [0.08, 0.6, 0.185, 1.42, 1.00],
    ]


def tracks(gap, depth, yaw, offset, close, ungrasp=False):
    paths = [[], []]
    for a, begin, end in [(0, 0.0, 9.62), (1, 10.8, 18.60)]:
        path = paths[a]

        def add(t, y=PARK[a], z=LEVEL[a], q=CLOSED, extra=0.0, path=path, a=a):
            path.append(
                (t, grip(a, y, z, OPEN if ungrasp else q, yaw if a else 0.0, extra))
            )

        if a:
            add(0.0, q=REST, extra=0.186)
            add(9.32, q=REST, extra=0.186)
        add(begin, q=OPEN, extra=0.086)
        add(begin + 0.56, q=OPEN)
        add(begin + 0.92, q=GRASP)
        add(begin + 1.15)
        add(begin + 1.53, z=0.067)
        if not a:
            for t, y, z in [
                (2.15, -0.033, 0.065),
                (2.55, -0.033, RADIUS + gap + 0.005),
                (3.08, 0.021, RADIUS + gap + 0.002),
                (3.31, 0.029, 0.045),
                (3.56, 0.029, RADIUS + gap + 0.003),
                (4.06, -0.027, RADIUS + gap + 0.002),
                (4.36, -0.121, 0.042),
                (4.65, -0.121, RADIUS + gap + 0.003),
            ]:
                add(t, y, z)
            for j, y in enumerate([0.122, -0.122, 0.122, -0.122]):
                add(5.72 + j * 1.09, y, RADIUS + gap + 0.002 * max(2 - j, 0))
            add(9.27, -0.136, 0.053)
        else:
            for j, sign in enumerate([1.0, -1.0]):
                t = 13.28 + j * 2.18
                y = offset + sign * 0.0335
                for dt, delta, z in [
                    (-0.45, 0.0, 0.070),
                    (0.0, 0.0, 0.025),
                    (0.48, 0.0, depth - 0.0017),
                    (0.62, 0.0, depth - 0.0017),
                    (1.01, sign * 0.036, max(depth, 0.0014)),
                    (1.28, sign * 0.024, 0.066),
                ]:
                    add(t + dt, y + delta, z)
                    if dt <= 0.62:
                        # Compensate for transverse grip compliance during an
                        # oblique descent. Only the wrist target is adjusted.
                        allowance = 0.0035 * np.clip(yaw / 0.15, -1.0, 1.0)
                        path[-1][1][:3] += rz(yaw) @ [0.0, allowance, 0.0]
            add(17.49, 0.075, 0.072)
            add(18.22, PARK[a], 0.064)
        add(end, extra=-0.0003)
        add(end + 0.21, q=GRASP)
        add(end + 0.58, q=OPEN)
        add(end + 1.08, q=OPEN, extra=0.101)
        if not a:
            add(11.5, q=REST, extra=0.145)
        else:
            for t, h, z in [
                (APPROACH, 0.049, 0.099),
                (21.62, 0.049, 0.0),
                (21.96, max(0.040, close), 0.0),
                (22.30, max(0.030, close), 0.0),
                (22.62, max(0.023, close), 0.0),
                (23.04, close, 0.0),
                (23.36, close, 0.0035),
                (23.64, min(0.049, close + 0.009), 0.005),
                (24.2, max(0.040, close), 0.080),
                (25.0, 0.049, 0.15),
            ]:
                path.append((t, pinch(h, offset, z)))
        path.append((SECONDS, path[-1][1]))
    return paths


def plan(m, hz, **params):
    return solve(m, hz, tracks(**params), SECONDS, initial=(HOME, HOME))


def solve(m, hz, paths, seconds, *, initial, rolling=False):
    """Solve both arm paths, using a mirrored mount for the shared roller."""
    d = mj.MjData(m)
    d.qpos[:7], d.qpos[29:36] = initial
    jac = np.zeros((6, m.nv))
    grid = []
    corrections = []
    for t in np.arange(round(seconds * 50) + 1) / 50:
        targets = []
        for path in paths:
            for (t0, p), (t1, v) in itertools.pairwise(path):
                if t <= t1:
                    u = np.clip((t - t0) / (t1 - t0), 0.0, 1.0)
                    if not rolling or t1 - t0 >= 0.065:
                        u = u * u * (3.0 - 2.0 * u)
                    targets.append(p + (v - p) * u)
                    break
        for _ in range(80):
            mj.mj_kinematics(m, d)
            mj.mj_comPos(m, d)
            maxerr = 0.0
            for a, target in enumerate(targets):
                i = m.body(f"a{a}_panda_link8").id
                r = d.xmat[i].reshape(3, 3)
                p = d.xpos[i]
                err = np.r_[
                    target[:3] - p,
                    Rotation.from_matrix(
                        Rotation.from_rotvec(target[3:6]).as_matrix()
                        @ flange(0 if rolling else a)
                        @ r.T
                    ).as_rotvec(),
                ]
                maxerr = max(maxerr, np.linalg.norm(err))
                mj.mj_jac(m, d, jac[:3], jac[3:], p, i)
                sl = slice(a * 29, a * 29 + 7)
                j = jac[:, sl]
                delta = j.T @ np.linalg.solve(j @ j.T + 1.0e-5 * np.eye(6), err)
                d.qpos[sl] += delta * min(1.0, 0.22 / (abs(delta).max() + 1.0e-9))
                d.qpos[sl] = np.clip(d.qpos[sl], *(m.jnt_range[sl] + [0.003, -0.003]).T)
                d.qpos[sl.stop : sl.stop + 22] = target[6:]
            if maxerr < 1.0e-6:
                break
        if maxerr > 1.0e-4:
            raise ValueError(f"IK {maxerr:.6f} at {t}s: {d.qpos[:7]} {d.qpos[29:36]}")
        # Translational part of the right wrist inverse Jacobian. Blend in
        # the measured sheet offset during descent, then back out after lift.
        gain = np.clip((t - APPROACH) / 0.67, 0.0, 1.0) * np.clip(
            (25.0 - t) / 0.75, 0.0, 1.0
        )
        gain = gain * gain * (3.0 - 2.0 * gain)
        corrections.append(
            gain * (j.T @ np.linalg.inv(j @ j.T + 1.0e-5 * np.eye(6)))[:, :2]
        )
        grid.append(d.qpos[:N].copy())
    ref = CubicSpline(np.arange(len(grid)) / 50.0, grid)
    t = np.arange(round(seconds * hz)) / hz
    adapt = CubicSpline(np.arange(len(grid)) / 50.0, corrections)
    return np.column_stack((ref(t), ref(t, 1))), np.concatenate(
        [adapt(t), adapt(t, 1)], axis=1
    )
