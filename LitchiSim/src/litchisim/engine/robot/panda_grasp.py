"""Two articulated Wuji Hand 2 grasps for the Panda contact workcells.

The palm shoe bears on a transverse bar. The underside is open. Finger
pressure supports the tool against gravity. Each tool has a free joint.
"""

import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
import warp as wp
from scipy.spatial.transform import Rotation

from litchisim.engine.backend import host_mjcf as mjcf
from .dexterous_hand import ASSETS
from .panda_contact import text

SIDES = ("left", "right")
# Opposed postures in the manufacturer frames. Angles obtained by fitting
# the pad centres to the two long edges of the handle (radians).
PRELOAD = np.array(
    [
        [
            0.0413,
            -1.1659,
            1.2147,
            1.569,
            1.3065,
            -0.2529,
            1.2615,
            0.9602,
            1.4215,
            0.0539,
            1.0796,
            0.9624,
            1.2073,
            0.2134,
            1.27,
            0.9277,
            0.9315,
            0.3624,
            1.4449,
            0.7422,
        ],
        [
            0.0623,
            -1.2132,
            1.2099,
            1.569,
            1.3066,
            -0.2525,
            1.2604,
            0.96,
            1.4217,
            0.054,
            1.0788,
            0.9613,
            1.2075,
            0.2133,
            1.2691,
            0.9269,
            0.9526,
            0.369,
            1.4423,
            0.7445,
        ],
    ]
)
FLEX = np.tile(np.array([0.018, 0.0, 0.038, 0.029]), 5)
FLEX[:4] = [-0.008, -0.008, 0.035, 0.0]
OPEN = np.tile([0.28, 0.0, 0.45, 0.25], 5)
OPEN[:4] = [0.0, -1.3, 0.72, 0.4]
JOINTS = np.r_[0:7, 27:34]
DIGITS = np.r_[7:27, 34:54]
HEIGHT = 0.118


def quat(r):
    return text(Rotation.from_matrix(r).as_quat()[[3, 0, 1, 2]])


def frame(a, yaw=0.0):
    side = 1.0 if a else -1.0
    basis = Rotation.from_euler("ZX", [yaw, -side * np.pi / 2]).as_matrix()
    return basis, -basis @ np.array([0.0, side * 0.036, -0.072])


def part(parent, name, kind, loc, size, group, mask, **attrs):
    return ET.SubElement(
        parent,
        "geom",
        name=name,
        type=kind,
        pos=text(loc),
        size=text(size),
        contype=str(group),
        conaffinity=str(mask),
        solref=".004 1",
        solimp=".9 .985 .0007",
        friction="1.25 .002 .0001",
        **attrs,
    )


def attach(root, link, a, orient, grip, yaw, art):
    """Add 20 independently motorized joints and a shallow, open palm rest."""
    side = SIDES[a]
    basis, origin = frame(a, yaw)
    palm = ET.SubElement(
        link,
        "body",
        name=f"palm{a}",
        pos=text(orient.T @ (-grip - [0, 0, HEIGHT])),
        quat=quat(orient.T),
    )
    doc = ET.parse(ASSETS / f"{side}_with_mount.xml")
    files = {
        g.get("name"): (
            ASSETS / doc.find("compiler").get("meshdir") / g.get("file")
        ).resolve()
        for g in doc.findall("asset/mesh")
    }
    mount = doc.find("worldbody/body")
    mount.set("pos", text(grip + origin))
    mount.set("quat", quat(basis))
    palm.append(mount)
    # The same digital joint frames drive the skin meshes and collision links.
    group = 32 << a
    mask = 127 ^ group ^ (1 << a)
    for linkbody in mount.iter("body"):
        name = linkbody.get("name")
        for g in linkbody.findall("geom"):
            if g.get("group") == "1":
                art[name] = files[g.get("mesh")]
            linkbody.remove(g)
        for site in linkbody.findall("site"):
            linkbody.remove(site)
        joint = linkbody.find("joint")
        if joint is None:
            continue
        joint.set(
            "armature",
            ".00045"
            if float(root.find("option").get("timestep")) > 0.0011
            else ".0002",
        )
        joint.set("damping", ".016")
        ET.SubElement(
            root.find("actuator"),
            "motor",
            joint=joint.get("name"),
            ctrlrange=joint.get("actuatorfrcrange"),
        )
        distal = name.endswith("distal")
        end = (
            np.array([0.0, 0.0, -0.019])
            if distal
            else np.fromstring(linkbody.find("body").get("pos"), sep=" ")
        )
        radius = 0.008 if distal else 0.0073
        ET.SubElement(
            linkbody,
            "geom",
            name="skin_" + name,
            type="capsule",
            fromto=text(np.r_[np.zeros(3), end]),
            size=str(radius),
            friction="1.3 .001 .0001",
            contype=str(group),
            conaffinity=str(mask),
            solref=".003 1",
            solimp=".95 .995 .0005",
            mass="0",
        )
    angles = Rotation.from_euler("z", yaw).as_matrix()

    def box(n, p, h, m):
        part(
            palm,
            f"rest{a}_{n}",
            "box",
            grip + angles @ p,
            h,
            group,
            mask,
            quat=quat(angles),
            mass=str(m),
        )

    # Four rounded contact pads and side stops prevent the thin near-parallel
    # box contacts from switching to a spurious deep face during rotation.
    def pad(n, p, r, m):
        part(
            palm,
            f"rest{a}_{n}",
            "sphere",
            grip + angles @ p,
            [r],
            group,
            mask,
            mass=str(m),
        )

    for k, b in enumerate([-1, 1]):
        for j, side in enumerate([-1, 1]):
            pad(f"seat{k}_{j}", [side * 0.047, b * 0.009, 0.017], 0.005, 0.0055)
            pad(f"lip{k}_{j}", [side * 0.047, b * 0.0166, 0.0065], 0.0025, 0.002)
            pad(f"end{k}_{j}", [b * 0.0566, side * 0.009, 0.0065], 0.0025, 0.002)
    box("cap", [0.0, 0.0, 0.021], [0.055, 0.016, 0.003], 0.006)
    box(
        "mount",
        [0.0, origin[1] if yaw == 0.0 else (-0.072 if not a else 0.072), 0.080],
        [0.019, 0.022, 0.043],
        0.062,
    )
    box(
        "link", [0.0, (-0.036 if not a else 0.036), 0.109], [0.018, 0.038, 0.010], 0.038
    )
    return palm


def handle(tool, a, grip, yaw=0.0):
    """Free T-handle with an open gap below the bar for the curled fingertips."""
    r = Rotation.from_euler("z", yaw).as_matrix()

    def box(n, p, h, m):
        part(
            tool,
            f"handle{a}_{n}",
            "box",
            grip + r @ p,
            h,
            128 << a,
            127,
            quat=quat(r),
            mass=str(m),
        )

    box("bar", [0.0, 0.0, 0.0], [0.054, 0.014, 0.012], 0.060)
    for k, b in enumerate([-1, 1]):
        box(f"end{k}", [b * 0.065, 0.0, -0.006], [0.011, 0.008, 0.005], 0.009)
        box(f"post{k}", [b * 0.074, 0.0, -0.030], [0.004, 0.008, 0.025], 0.010)
    box("base", [0.0, 0.0, -0.056], [0.078, 0.009, 0.005], 0.027)


def set_grip(q):
    q[DIGITS] = PRELOAD.ravel()


def finger_targets(m):
    lo, hi = m.jnt_range[DIGITS].T
    return np.stack(
        [
            np.clip(OPEN.tolist() * 2, lo + 0.001, hi - 0.001),
            np.clip((PRELOAD + FLEX).ravel(), lo + 0.001, hi - 0.001),
        ]
    )


@wp.kernel
def actuate(
    q: wp.array2d[float],
    v: wp.array2d[float],
    bias: wp.array2d[float],
    ref: wp.array2d[float],
    pose: wp.array2d[float],
    grip: wp.array2d[float],
    bounds: wp.array[wp.vec2],
    trim: wp.array2d[float],
    joint_range: wp.array[wp.vec2],
    ctrl: wp.array2d[float],
):
    e, i = wp.tid()
    a = i // 27
    k = i % 27
    error = 0.0
    kd = 0.0
    if k < 7:
        j = a * 7 + k
        kp = wp.where(k < 3, 4600.0, wp.where(k == 3, 3000.0, 1100.0))
        kd = wp.where(k < 3, 135.0, wp.where(k == 3, 82.0, 26.0))
        error = kp * (ref[e, j] - q[e, i]) + kd * ref[e, j + 14] + 2.0 * v[e, i]
    else:
        j = a * 20 + k - 7
        target = wp.lerp(pose[0, j], pose[1, j], grip[e, a])
        target = wp.clamp(target + trim[e, j], joint_range[j][0], joint_range[j][1])
        kp = wp.where(j % 4 == 0, 20.0, 9.0)
        kd = wp.where(j % 4 == 0, 0.17, 0.082)
        error = kp * (target - q[e, i])
    ctrl[e, i] = wp.clamp(error - kd * v[e, i] + bias[e, i], bounds[i][0], bounds[i][1])


def hand_tools(root, orient, grips, yaws, prepare):
    """Move the terminal geometry into independent tool frames. The site
    orientations are unchanged in world coordinates at the nominal grasp.
    """
    art = {}
    world = root.find("worldbody")
    root.find("option").attrib.update(iterations="20", ls_iterations="48", impratio="5")
    motors = root.find("actuator")
    existing = list(motors)
    for motor in existing:
        motors.remove(motor)
    for a in range(2):
        motors.extend(existing[7 * a : 7 * a + 7])
        socket = world.find(f".//body[@name='a{a}_panda_link8']")
        tool = ET.SubElement(world, "body", name=f"tool_body{a}")
        ET.SubElement(tool, "freejoint", name=f"free{a}")
        site = socket.find("site")
        origin = np.fromstring(site.get("pos"), sep=" ")
        r = orient[a]
        for element in list(socket):
            if element.tag not in ("site", "geom"):
                continue
            socket.remove(element)
            element.set(
                "pos", text(r @ (np.fromstring(element.get("pos"), sep=" ") - origin))
            )
            element.set("quat", quat(np.eye(3) if element.get("quat") else r))
            tool.append(element)
        prepare(tool, a)
        attach(root, socket, a, r, grips[a], yaws[a], art)
        handle(tool, a, grips[a], yaws[a])
    return art


def initialize(m, d, x, dex):
    if dex:
        d.qpos[JOINTS] = x
        set_grip(d.qpos)
        mj.mj_kinematics(m, d)
        for a in range(2):
            i = m.body(f"palm{a}").id
            d.qpos[54 + 7 * a : 61 + 7 * a] = np.r_[d.xpos[i], d.xquat[i]]
    else:
        d.qpos[:] = x
    mjcf.kinematics(m, d)


def classify(m):
    result = np.zeros((m.ngeom, m.ngeom), np.int32)
    for i in range(m.ngeom):
        name = m.geom(i).name
        for a in range(2):
            if not name.startswith(f"handle{a}_"):
                continue
            for j in range(m.ngeom):
                other = m.geom(j).name
                if other.startswith("skin_" + ("r" if a else "l") + "_"):
                    result[i, j] = result[j, i] = 1 + a
                if other.startswith(f"rest{a}_"):
                    result[i, j] = result[j, i] = 3 + a
    return result


@wp.kernel
def summarize(
    n: wp.array[int],
    classes: wp.array2d[int],
    world: wp.array[int],
    pair: wp.array[wp.vec2i],
    dist: wp.array[float],
    forces: wp.array[wp.spatial_vector],
    load: wp.array2d[float],
    bad: wp.array[int],
):
    i = wp.tid()
    if i >= n[0] or dist[i] >= 0.0:
        return
    e = world[i]
    k = classes[pair[i][0], pair[i][1]]
    if k > 0:
        wp.atomic_add(load, e, k - 1, wp.length(wp.spatial_top(forces[i])))
    elif k == 0:
        wp.atomic_max(bad, e, 1)


@wp.kernel
def gather(
    q: wp.array2d[float],
    v: wp.array2d[float],
    ctrl: wp.array2d[float],
    qa: wp.array2d[float],
    va: wp.array2d[float],
    ua: wp.array2d[float],
):
    e, i = wp.tid()
    j = i // 7 * 27 + i % 7
    qa[e, i] = q[e, j]
    va[e, i] = v[e, j]
    ua[e, i] = ctrl[e, j]


class Grasp:
    """Bridge to the original two-arm servo, using only live GPU buffers."""

    def __init__(self, m, arm, allow=None):
        n = arm.num_envs
        self.arm = arm
        self.q, self.v, self.u = [wp.zeros((n, 14), dtype=float) for _ in range(3)]
        self.pose = wp.array(finger_targets(m), dtype=float)
        self.trim = wp.zeros((n, 40), dtype=float)
        self.joint_range = wp.array(m.jnt_range[DIGITS], dtype=wp.vec2)
        self.bounds = wp.array(m.actuator_ctrlrange, dtype=wp.vec2)
        self.grip = wp.ones((n, 2), dtype=float)
        self.load = wp.zeros((n, 4), dtype=float)
        self.bad = wp.zeros(n, dtype=int)
        table = classify(m)
        if allow is not None:
            i, j = allow
            table[i, j] = table[j, i] = -1
        self.groups = wp.array(table, dtype=int)
        self.ids = wp.array(np.arange(arm.data.naconmax, dtype=np.int32), dtype=int)
        self.forces = wp.zeros(arm.data.naconmax, dtype=wp.spatial_vector)
        self.sample()

    def sample(self):
        d = self.arm.data
        wp.launch(
            gather, self.q.shape, [d.qpos, d.qvel, d.ctrl, self.q, self.v, self.u]
        )

    def step(self, action):
        d = self.arm.data
        wp.launch(
            actuate,
            (self.arm.num_envs, 54),
            [
                d.qpos,
                d.qvel,
                d.qfrc_bias,
                action,
                self.pose,
                self.grip,
                self.bounds,
                self.trim,
                self.joint_range,
                d.ctrl,
            ],
        )

    def observe(self):
        d = self.arm.data
        self.sample()
        self.load.zero_()
        self.arm.contact_forces(self.ids, True, self.forces)
        wp.launch(
            summarize,
            d.naconmax,
            [
                d.nacon,
                self.groups,
                d.contact.worldid,
                d.contact.geom,
                d.contact.dist,
                self.forces,
                self.load,
                self.bad,
            ],
        )

    def reset(self):
        self.load.zero_()
        self.grip.fill_(1.0)
        self.trim.zero_()
        self.bad.zero_()
        self.sample()


def coupled_pose(m, d, q, v):
    """Restore the last rigid contact pose, including floating quaternions."""
    d.qpos[:] = q
    mj.mj_integratePos(m, d.qpos, np.asarray(v, np.float64), -m.opt.timestep)
    mjcf.kinematics(m, d)


def trim_targets(view, commands):
    """Per-joint offsets from the grasp synergy in radians, left then right."""
    if commands is None:
        if view is not None:
            view.zero_()
        return
    if (
        view is None
        or commands.shape != view.shape
        or commands.device != view.device
        or commands.dtype != view.dtype
    ):
        raise ValueError("Use a float32 (worlds, 40) tensor on the hand GPU")
    view.copy_(commands.clamp(-0.35, 0.35))
