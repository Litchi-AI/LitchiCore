"""Two independent Panda chains with a roller, a cleaver and opposing crimp tools."""

import itertools
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation

from litchisim.engine.robot.panda_contact import assemble, text
from litchisim.engine.robot.panda_pair import HOME
from litchisim.engine.robot.panda_pair import PANDA_URDF as URDF
from litchisim.engine.robot.sharpa_wave import quat

BASE = ((-0.615, -0.045, 0.0), (0.615, 0.045, np.pi))
OFFSETS = np.array([[0.153, 0.0, -0.143], [-0.153, 0.0, -0.160]])
ORIENT = [
    Rotation.from_euler("z", p[2]).as_matrix() @ np.diag([1.0, -1.0, -1.0])
    for p in BASE
]
BOARD = (0.309, 0.232, 0.009)
FPS = 25
RADIUS = 0.020
SPAN = 0.108
BLADE = 0.102
ANGLE = np.deg2rad(46.0)
TOES = np.array([[0.0, 0.094, 0.018], [0.0, -0.094, 0.034]])
TIP = 0.007
PAD = 0.0034
LENGTH = 0.031
AXES = np.array(
    [Rotation.from_euler("x", a).apply([0.0, 0.0, LENGTH]) for a in (ANGLE, -ANGLE)]
)
KNEAD = 2.4
PINCH_APPROACH = 11.76 + KNEAD
SECONDS = 17.0 + KNEAD


def stations(a):
    x, _y, z = -OFFSETS[a]
    yield "cylinder", [x, 0.0, z - 0.039], [0.030, 0.039], 0.192, "chuck"
    if a == 0:
        yield "box", [x, 0.0, 0.034], [0.012, 0.014, 0.039], 0.067, "support"
        yield "axle", [-0.129, 0.0, 0.0], [0.007, 0.024], 0.046, "spindle"
        yield "axle", [0.0, 0.0, 0.0], [RADIUS, SPAN], 0.174, "barrel"
    else:
        yield "box", [x, 0.0, 0.064], [0.015, 0.014, 0.025], 0.056, "support"
        yield "box", [0.127, 0.0, 0.053], [0.043, 0.012, 0.011], 0.065, "grip"
        yield "box", [0.0, 0.0, 0.031], [BLADE, 0.0018, 0.031], 0.136, "knife"
    end = TOES[a] + AXES[a]
    post = np.array([x, 0.0, z - 0.061])
    corner = np.array([x, end[1], end[2]])
    for p, q, name, r in [
        (post, corner, "branch", 0.007),
        (corner, end, "beam", 0.006),
        (end, TOES[a], "jaw", TIP),
    ]:
        if name == "jaw":
            for j, sign in enumerate((-1.0, 1.0)):
                off = np.array([sign * PAD, 0.0, 0.0])
                yield "capsule", np.r_[p + off, q + off], [r], 0.017, name + str(j)
        else:
            yield "capsule", np.r_[p, q], [r], 0.034, name


def build(dt):
    xml = ET.fromstring(f"""<mujoco model="Noodle bench">
    <compiler angle="radian" autolimits="true" />
    <option timestep="{dt}" integrator="implicitfast" iterations="12" ls_iterations="24"><flag eulerdamp="enable"/></option>
    <asset/><worldbody>
    <geom type="box" name="counter" size=".84 .79 .025" pos="0 0 -.043" contype="4" conaffinity="3"/>
    <geom type="box" name="board" size="{text(BOARD)}" pos="0 0 -.009" contype="4" conaffinity="3"/>
    </worldbody><actuator/></mujoco>""")
    limits = [
        j.find("limit")
        for j in ET.parse(URDF).findall("joint")
        if j.get("type") == "revolute"
    ]
    visuals = assemble(
        xml,
        {
            "assets": {"robot": URDF},
            "robot": {"base_position": [0, 0, 0], "contact_friction": 0.8},
        },
    )
    world = xml.find("worldbody")
    template = world.find("body")
    world.remove(template)
    socket = template.find(".//body[@name='panda_link8']")
    socket.remove(socket.find("body"))
    for a, (x, y, yaw) in enumerate(BASE):
        arm = ET.fromstring(ET.tostring(template))
        arm.set("pos", text([x, y, -0.018]))
        arm.set("quat", quat(Rotation.from_euler("z", yaw).as_matrix()))
        for el in arm.iter():
            if el.get("name"):
                el.set("name", f"a{a}_" + el.get("name"))
            if el.tag == "geom":
                el.set("contype", str(1 << a))
                el.set("conaffinity", "7")
        link = arm.find(f".//body[@name='a{a}_panda_link8']")
        r = ORIENT[a]

        def point(xyz, r=r, a=a):
            return text(r.T @ (OFFSETS[a] + xyz))

        ET.SubElement(
            link,
            "site",
            name=f"tool{a}",
            pos=point([0, 0, 0]),
            quat=quat(r.T),
            size=".002",
        )
        for kind, center, size, mass, name in stations(a):
            attrs = {"pos": point(center[:3]), "quat": quat(r.T)}
            if kind == "axle":
                kind = "cylinder"
                attrs["quat"] = quat(
                    r.T @ Rotation.from_euler("y", np.pi / 2).as_matrix()
                )
            if kind == "capsule":
                attrs = {"fromto": point(center[:3]) + " " + point(center[3:])}
            ET.SubElement(
                link,
                "geom",
                type=kind,
                size=text(size),
                name=f"a{a}_{name}",
                mass=str(mass),
                contype=str(1 << a),
                conaffinity="7",
                **attrs,
            )
        for j, lim in enumerate(limits):
            u = float(lim.get("effort"))
            ET.SubElement(
                xml.find("actuator"),
                "motor",
                joint=f"a{a}_panda_joint{j + 1}",
                ctrlrange=text([-u, u]),
            )
        world.append(arm)
    m = mj.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))
    m.dof_armature[:] = np.tile([0.18, 0.18, 0.16, 0.114, 0.044, 0.044, 0.038], 2)
    return m, visuals, np.tile([float(limit.get("velocity")) for limit in limits], 2)


def tracks(gap, depth, yaw, offset, close):
    # The reference directs only joint targets. Knife position, spin and contact
    # are integrated states. Retreat outward with the flat of the blade.
    left = [
        (0.0, 0.0, -0.121, 0.076, 0.0, 0.0),
        (0.70, 0.0, -0.121, RADIUS + gap + 0.004, 0.0, 0.0),
    ]
    for i, y in enumerate((0.122, -0.122, 0.122, -0.122)):
        left.append(
            (1.92 + i * 1.22, 0.0, y, RADIUS + gap + max(2 - i, 0) * 0.002, 0.0, 0.0)
        )
    left += [
        (6.16, -0.010, -0.134, 0.083, 0.0, 0.0),
        (6.94, -0.165, -0.116, 0.109, 0.0, 0.0),
    ]
    right = [
        (0.0, 0.179, 0.138, 0.113, 0.0, 0.0),
        (5.68, 0.179, 0.138, 0.113, 0.0, 0.0),
    ]
    for j, sign in enumerate((1.0, -1.0)):
        y = offset + sign * 0.0365
        t = 7.10 + j * 2.18
        for dt, x, dy, z in [
            (-0.49, -0.009, 0.0, 0.077),
            (0.0, -0.009, 0.0, 0.025),
            (0.48, 0.008, 0.0, depth),
            (0.55, 0.010, 0.0, depth),
            (0.96, 0.010, sign * 0.024, max(depth, 0.0018)),
            (1.28, 0.010, sign * 0.024, 0.061),
        ]:
            right.append(
                (t + dt, x * np.cos(yaw), y + dy + x * np.sin(yaw), z, 0.0, yaw)
            )
    for a, path in enumerate((left, right)):
        sign = 1.0 if a == 0 else -1.0
        tilt = -sign * ANGLE
        shift = Rotation.from_euler("x", tilt).apply(TOES[a])
        if a == 0:
            path.append((10.56, -0.148, -0.158, 0.109, -0.65, 0.0))
        for t, half, h in [
            (PINCH_APPROACH - KNEAD, 0.048, 0.080),
            (12.38, 0.048, TIP + 0.00092),
            (13.47, close, TIP + 0.00092),
            (13.90, close, TIP + 0.0036),
            (14.24, close + 0.009, TIP + 0.005),
            (14.82, 0.038, 0.078),
            (15.87, 0.129, 0.086),
        ]:
            p = (
                np.array([-0.151 * sign if t > 15.0 else 0.0, offset - sign * half, h])
                - shift
            )
            path.append((t, *p, tilt, 0.0))
        path.append((SECONDS - KNEAD, *path[-1][1:]))
    knead = [
        (0.0, 0.0, -0.033, 0.070, 0.0, 0.0),
        (0.40, 0.0, -0.033, RADIUS + gap + 0.006, 0.0, 0.0),
        (0.93, 0.0, 0.021, RADIUS + gap + 0.003, 0.0, 0.0),
        (1.16, 0.0, 0.029, 0.045, 0.0, 0.0),
        (1.41, 0.0, 0.029, RADIUS + gap + 0.004, 0.0, 0.0),
        (1.91, 0.0, -0.027, RADIUS + gap + 0.003, 0.0, 0.0),
        (2.15, 0.0, -0.057, 0.044, 0.0, 0.0),
    ]

    def shift(track):
        return [(t + KNEAD, *q) for t, *q in track]

    return knead + shift(left[1:]), [right[0]] + shift(right[1:])


def waypoint(path, t):
    for p, q in itertools.pairwise(path):
        if t <= q[0]:
            u = np.clip((t - p[0]) / (q[0] - p[0]), 0.0, 1.0)
            v = np.array(p[1:]) + (np.array(q[1:]) - p[1:]) * u * u * (3.0 - 2.0 * u)
            return v[:3], Rotation.from_euler("xz", v[3:]).as_matrix()
    raise ValueError("Time exceeds plan")


def plan(m, hz, **params):
    d = mj.MjData(m)
    d.qpos[:] = HOME * 2
    jac = np.zeros((6, m.nv))
    grid = []
    paths = tracks(**params)
    for t in np.arange(round(SECONDS * 50) + 1) / 50:
        targets = [waypoint(path, t) for path in paths]
        for _ in range(60):
            mj.mj_kinematics(m, d)
            mj.mj_comPos(m, d)
            maxerr = 0.0
            for a in range(2):
                target, rotation = targets[a]
                i = m.body(f"a{a}_panda_link8").id
                r = d.xmat[i].reshape(3, 3)
                p = d.xpos[i] + r @ m.site_pos[a]
                err = np.r_[
                    target - p,
                    Rotation.from_matrix(rotation @ ORIENT[a] @ r.T).as_rotvec(),
                ]
                maxerr = max(maxerr, np.linalg.norm(err))
                mj.mj_jac(m, d, jac[:3], jac[3:], p, i)
                sl = slice(a * 7, a * 7 + 7)
                j = jac[:, sl]
                delta = j.T @ np.linalg.solve(j @ j.T + 1.0e-5 * np.eye(6), err)
                d.qpos[sl] += delta * min(1.0, 0.22 / (abs(delta).max() + 1.0e-9))
                d.qpos[sl] = np.clip(d.qpos[sl], *(m.jnt_range[sl] + [0.003, -0.003]).T)
            if maxerr < 1.0e-6:
                break
        if maxerr > 1.0e-4:
            raise ValueError(f"IK {maxerr:.6f} at {t}s: {d.qpos}")
        grid.append(d.qpos.copy())
    ref = CubicSpline(np.arange(len(grid)) / 50.0, grid)
    t = np.arange(round(SECONDS * hz)) / hz
    return np.column_stack((ref(t), ref(t, 1)))
