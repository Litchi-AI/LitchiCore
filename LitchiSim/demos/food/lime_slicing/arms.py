"""Two independent Panda chains with a rigid blade and a compliant contact shoe."""

import itertools
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation

from litchisim.engine.robot import panda_grasp as hand
from litchisim.engine.robot.panda_contact import assemble, text
from litchisim.engine.robot.panda_pair import HOME
from litchisim.engine.robot.panda_pair import PANDA_URDF as URDF

from .geometry import CENTERS, GRIP, wedge

# Controller references only. No material sites or cut planes are allocated here.
PASSES = (np.arange(-3, 1) * 0.0085 - 0.006, np.arange(-5, 1) * 0.007 + 0.0035)

BASE = ((-0.086, 0.616, -np.pi / 2), (0.615, -0.024, np.pi))
GRASPS = np.array([[0.0, 0.145, 0.121], [0.119, 0.0, 0.105]])
OFFSETS = np.array([[0.0, -0.137, -0.154], [-0.112, 0.0, -0.143]])
ORIENT = [
    Rotation.from_euler("z", p[2]).as_matrix() @ np.diag([1.0, -1.0, -1.0])
    for p in BASE
]
PAD = [
    ((0.0, 0.0, 0.006), (0.010, 0.040, 0.006)),
    ((0.0056, -0.03640, -0.015), (0.007, 0.004, 0.021)),
    ((0.0056, 0.03640, -0.015), (0.007, 0.004, 0.021)),
    ((0.032, 0.0, -0.019), (0.004, 0.016, 0.023)),
    ((0.015, 0.0, 0.009), (0.019, 0.012, 0.004)),
]
BOARD = (0.238, 0.179, 0.009)
FPS = 25
CYCLE = 1.40
SWITCH = 1.0 + CYCLE * len(PASSES[0])
START = [1.0, SWITCH + 1.72]
SECONDS = START[1] + len(PASSES[1]) * CYCLE + 1.0


def quat(rot):
    return text(Rotation.from_matrix(rot).as_quat()[[3, 0, 1, 2]])


def build(dt, *, dex=False, configure=None):
    xml = ET.fromstring(f"""<mujoco model="Produce station">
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

        def add(kind, xyz, mass, link=link, a=a, point=point, r=r, **kw):
            ET.SubElement(
                link,
                "geom",
                type=kind,
                pos=point(xyz),
                quat=quat(r.T),
                mass=str(mass),
                contype=str(1 << a),
                conaffinity="7",
                **kw,
            )

        ET.SubElement(
            link,
            "site",
            name=f"tool{a}",
            pos=point([0, 0, 0]),
            quat=quat(r.T),
            size=".002",
        )
        if a == 0:
            v, f = wedge()
            ET.SubElement(
                xml.find("asset"),
                "mesh",
                name="edge",
                vertex=text(v.ravel()),
                face=" ".join(str(k) for k in f.ravel()),
            )
            add("mesh", [0, 0, 0], 0.099, mesh="edge", name="edge_geom")
            add("box", [0, 0.139, 0.046], 0.083, size=".013 .050 .012")
            add("cylinder", [0, 0.137, 0.103], 0.21, size=".029 .051")
        else:
            add("cylinder", [0.112, 0, 0.0915], 0.195, size=".029 .0515")
            add("box", [0.056, 0, 0.034], 0.115, size=".067 .013 .008")
            add("box", [0, 0, 0.019], 0.036, size=".008 .011 .009")
            for pos, half in PAD:
                add("box", pos, 0.015, size=text(half))
        for j, lim in enumerate(limits):
            u = float(lim.get("effort"))
            ET.SubElement(
                xml.find("actuator"),
                "motor",
                joint=f"a{a}_panda_joint{j + 1}",
                ctrlrange=text([-u, u]),
            )
        world.append(arm)
    if dex:

        def prepare(tool, a):
            tool.remove(tool.find("geom[@type='cylinder']"))
            g = GRASPS[a]
            hand.part(
                tool,
                f"neck{a}",
                "cylinder",
                g - [0.0, 0.0, 0.071],
                [0.013, 0.016],
                1 << a,
                7,
                mass=".029",
            )

        art = hand.hand_tools(xml, ORIENT, GRASPS, [-np.pi / 2, 0.0], prepare)
        visuals = (visuals, art)
    if configure is not None:
        configure(xml)
    m = mj.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))
    m.dof_armature[hand.JOINTS if dex else slice(None)] = np.tile(
        [0.18, 0.18, 0.16, 0.114, 0.044, 0.044, 0.038], 2
    )
    return m, visuals, np.tile([float(limit.get("velocity")) for limit in limits], 2)


def poses(t, depth, hold, peel):
    def mix(left, r, u):
        u = np.clip(u, 0.0, 1.0)
        return left + (r - left) * u * u * (3.0 - 2.0 * u)

    def sample(knots):
        for p, q in itertools.pairwise(knots):
            if t <= q[0]:
                return mix(np.array(p[1:]), np.array(q[1:]), (t - p[0]) / (q[0] - p[0]))
        return np.array(knots[-1][1:])

    (x, y), (x1, y1) = CENTERS
    a = x + GRIP
    b = x1 + GRIP
    shoe = sample(
        [
            (0.0, a, y, 0.119),
            (0.86, a, y, hold),
            (SWITCH, a, y, hold),
            (SWITCH + 0.4, a, y, 0.116),
            (SWITCH + 1.22, b, y1, 0.116),
            (START[1] - 0.05, b, y1, hold),
            (SECONDS - 0.94, b, y1, hold),
            (SECONDS - 0.2, b, y1, 0.119),
        ]
    )
    path = [(0.0, x + PASSES[0][0], y - 0.016, 0.085)]
    for k, planes in enumerate(PASSES):
        cx, cy = CENTERS[k]
        for j, h in enumerate(planes):
            u = START[k] + j * CYCLE
            path.extend(
                [
                    (u, cx + h, cy - 0.016, 0.071),
                    (u + 0.50, cx + h, cy + 0.018, depth),
                    (u + 0.57, cx + h, cy + 0.020, depth),
                    (u + 0.74, cx + h, cy + 0.020, max(0.022, depth)),
                    (u + 0.94, cx + h - peel, cy + 0.015, max(0.031, depth)),
                    (u + 1.17, cx + h - peel, cy - 0.006, 0.079),
                ]
            )
        if k == 0:
            path.extend(
                [
                    (SWITCH + 0.26, cx + planes[-1] - 0.018, cy, 0.086),
                    (START[1] - 0.36, x1 + PASSES[1][0], y1 - 0.012, 0.092),
                ]
            )
    path.append((SECONDS - 0.2, x1 + PASSES[1][-1], y1 + 0.034, 0.113))
    return np.stack([sample(path), shoe])


def plan(m, hz, seconds, depth, hold, peel, yaw=0.0, tilt=0.0, shift=0.0):
    # Yaw rotates the edge in the board plane. Tilt changes the face inclination
    # and the matching draw path so the knife can follow its own bevel.
    cut = Rotation.from_euler("ZY", [yaw, tilt], degrees=True).as_matrix()
    orientations = (cut @ ORIENT[0], ORIENT[1])

    def path(t):
        target = poses(t, depth, hold, peel)
        switch = np.clip(
            (t - SWITCH - 0.26) / (START[1] - 0.36 - SWITCH - 0.26), 0.0, 1.0
        )
        origin = np.r_[
            CENTERS[0] + (CENTERS[1] - CENTERS[0]) * switch**2 * (3.0 - 2.0 * switch),
            0.026,
        ]
        # Change the direction of each draw around a point in the fruit.
        ref = target[0].copy()
        xoff = np.tan(np.radians(tilt)) * (ref[2] - origin[2])
        target[0, :2] += np.array([shift + xoff, 0.0]) + (ref[1] - origin[1]) * (
            cut[:2, 1] - np.array([0.0, 1.0])
        )
        return target, orientations

    return tracking(m, hz, seconds, path)


def tracking(m, hz, seconds, path):
    """Fit Panda setpoints to a sequence of Cartesian frames at setup."""
    d = mj.MjData(m)
    dex = m.nq > 14
    order = hand.JOINTS if dex else slice(None)
    stride = 27 if dex else 7
    d.qpos[order] = HOME * 2
    jac = np.zeros((6, m.nv))
    grid = []
    corrections = []
    for t in np.arange(round(seconds * 50) + 1) / 50:
        target, orientations = path(t)
        for _ in range(60):
            mj.mj_kinematics(m, d)
            mj.mj_comPos(m, d)
            maxerr = 0.0
            for a in range(2):
                i = m.body(f"a{a}_panda_link8").id
                r = d.xmat[i].reshape(3, 3)
                p = d.xpos[i] + r @ (m.body(f"palm{a}").pos if dex else m.site_pos[a])
                err = np.r_[
                    target[a] - p,
                    Rotation.from_matrix(orientations[a] @ r.T).as_rotvec(),
                ]
                maxerr = max(maxerr, np.linalg.norm(err))
                mj.mj_jac(m, d, jac[:3], jac[3:], p, i)
                sl = slice(a * stride, a * stride + 7)
                j = jac[:, sl]
                delta = j.T @ np.linalg.solve(j @ j.T + 1.0e-5 * np.eye(6), err)
                d.qpos[sl] += delta * min(1.0, 0.22 / (abs(delta).max() + 1.0e-9))
                d.qpos[sl] = np.clip(d.qpos[sl], *(m.jnt_range[sl] + [0.003, -0.003]).T)
            if maxerr < 1.0e-6:
                break
        if maxerr > 1.0e-4:
            raise ValueError(f"IK {maxerr:.6f} at {t}s: {d.qpos}")
        grid.append(d.qpos[order].copy())
        # Local horizontal Jacobian inverse supplies small Cartesian corrections
        # without running IK or reading a live state back to the CPU.
        offset_gain = []
        for a in range(2):
            mj.mj_jac(m, d, jac[:3], jac[3:], target[a], m.body(f"a{a}_panda_link8").id)
            offset_gain.append(
                np.linalg.pinv(jac[:, a * stride : a * stride + 7])[:, :2]
            )
        corrections.append(np.vstack(offset_gain))
    ref = CubicSpline(np.arange(len(grid)) / 50.0, grid)
    t = np.arange(round(seconds * hz)) / hz
    gain = CubicSpline(np.arange(len(grid)) / 50.0, corrections)
    return np.column_stack((ref(t), ref(t, 1))), gain(t)
