"""Key, spring bolt and shackle geometry for the free padlock and its bench variant."""

import itertools
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from litchisim.engine.robot import panda_grasp as hand
from litchisim.engine.robot.panda_contact import assemble, text

URDF = (
    Path(__file__).resolve().parents[3] / "data/runtime/robots/franka_panda/panda.urdf"
)
BASE = [(-0.603, -0.316, 0.0), (0.742, 0.050, np.pi)]
ORIENT = [
    Rotation.from_euler("z", b[2]).as_matrix() @ np.diag([1.0, -1.0, -1.0])
    for b in BASE
]
TOP = 0.099
SPAN = 0.070
LIFT = 0.053
RISE = 0.041
WIRE = 0.0048
CROWN = TOP + RISE + SPAN / 2 + WIRE
AXIS = np.array([-0.035, 0.0, 0.056])
BOW = np.array([0.0, -0.048, 0.0])
HALF = 0.0018
PITCH = 0.038
WOOD_Z = TOP + 0.016
BORE = 0.010
GRIP = 0.151
THICK = 0.014
# contype bits separate rigid families. The case is held in the bench stand.
ARMS = 3
DIGITS = 96
BODY = 4
PLANK = 8
ROD = 16
CORE = 128
BOLT = 256
TOOTH = 512
CAM = 1024
KEY = 2048
FINGERS = ARMS | DIGITS
PINCH = np.array(
    [
        [0.8453, -0.1104, 0.5638, 0.5973, -0.3489, 0.4613, 1.373, 0.8605],
        [1.1303, 0.0793, 0.2187, 0.2983, -0.1906, 0.4834, 1.5072, 0.8924],
    ]
)

# Spread the two outer fingers while preserving the right pad's height.
PINKY_DELTA = np.array([0.024, -0.00801])


def targets(m):
    poses = hand.finger_targets(m)
    poses[:, :8] = PINCH
    poses[:, 8:20] = np.tile([1.32, 0.085, 1.48, 1.04], 3)
    poses[:, 17] = 0.197
    poses[1, 37:39] += PINKY_DELTA
    return np.clip(poses, *(m.jnt_range[hand.DIGITS] + [0.001, -0.001]).T)


def sub(parent, name, xyz):
    return ET.SubElement(parent, "body", name=name, pos=text(xyz))


def add(parent, name, kind, p, h, group, mask, mass=0.0, mu=0.45, **attrs):
    return ET.SubElement(
        parent,
        "geom",
        name=name,
        type=kind,
        pos=text(p),
        size=text(h),
        contype=str(group),
        conaffinity=str(mask),
        mass=str(mass),
        friction=text([mu, 0.0005, 0.00005]),
        **attrs,
    )


def slider(parent, name, axis, bounds, **kwargs):
    return ET.SubElement(
        parent,
        "joint",
        name=name,
        type="slide",
        axis=text(axis),
        range=text(bounds),
        solreflimit=".002 1",
        solimplimit=".98 .999 .0003",
        **kwargs,
    )


def pad_geometry(root, palm, art):
    # The distal shell and the pressure sensor share a local frame. Use
    # support points from both surfaces, including the inclined working face.
    import trimesh as tm

    i = np.arange(2048)
    z = (i + 0.5) * 2.0 / len(i) - 1.0
    r = np.sqrt(1.0 - z * z)
    a = i * np.pi * (3.0 - np.sqrt(5.0))
    normals = np.stack([r * np.cos(a), r * np.sin(a), z])
    for digit in ("l_thumb", "l_index_finger"):
        name = digit + "_distal"
        data = np.vstack(
            [
                tm.load_mesh(art[digit + s]).vertices
                for s in ("_distal", "_tip_sensor_frame")
            ]
        )
        ends = np.unique((data @ normals).argmax(axis=0))
        ET.SubElement(
            root.find("asset"), "mesh", name=name, vertex=text(data[ends].ravel())
        )
        g = palm.find(f".//geom[@name='skin_{name}']")
        g.attrib.pop("fromto")
        g.attrib.pop("size")
        g.set("type", "mesh")
        g.set("mesh", name)


def robots(root, world):
    model = assemble(
        root,
        {
            "assets": {"robot": URDF},
            "robot": {"base_position": [0.0, 0.0, 0.0], "contact_friction": 0.8},
        },
    )
    template = world.find("body")
    world.remove(template)
    socket = template.find(".//body[@name='panda_link8']")
    socket.remove(socket.find("body"))
    art = {}
    for a, (x, y, yaw) in enumerate(BASE):
        arm = ET.fromstring(ET.tostring(template))
        arm.set("pos", text([x, y, 0.0]))
        arm.set("quat", hand.quat(Rotation.from_euler("z", yaw).as_matrix()))
        for el in arm.iter():
            if el.get("name"):
                el.set("name", f"a{a}_" + el.get("name"))
            if el.tag == "geom":
                el.set("contype", str(1 << a))
                el.set("conaffinity", str(31 | KEY))
        for k in range(7):
            cap = 87 if k < 4 else 12
            ET.SubElement(
                root.find("actuator"),
                "motor",
                joint=f"a{a}_panda_joint{k + 1}",
                ctrlrange=f"{-cap} {cap}",
            )
        link = arm.find(f".//body[@name='a{a}_panda_link8']")
        palm = hand.attach(root, link, a, ORIENT[a], np.zeros(3), 0.0, art)
        if a == 0:
            pad_geometry(root, palm, art)
            # Orient the left thumb and index across the two faces of the bow.
            rot = Rotation.from_euler("x", 52.0, degrees=True).as_matrix()
            origin = -rot @ np.array([0.017, -0.0318, -0.140])
            for g in palm.findall("geom"):
                palm.remove(g)
            mount = palm.find("body")
            mount.set("pos", text(origin))
            mount.set("quat", hand.quat(rot))
            palm.set("pos", text(-ORIENT[a].T @ (origin + [0.0, 0.0, 0.042])))
            hand.part(
                palm,
                "rest0_mount",
                "box",
                origin + [0.0, 0.0, 0.022],
                [0.018, 0.018, 0.021],
                32,
                94,
                mass=".068",
            )
        else:
            # The right palm closes on the solid tail of the wooden strip.
            # The tail continues past the palm, so remove the end stops.
            for g in list(palm.findall("geom")):
                if g.get("name").startswith("rest1_end"):
                    palm.remove(g)
        world.append(arm)
    return model, art


# The portable lock has a narrower bow and shorter stroke than the bench jig.
SMALL_TOP = 0.080
SMALL_SPAN = 0.035
SMALL_RISE = 0.032
SMALL_WIRE = 0.00315
SMALL_LIFT = 0.024
TOE = -0.035 - SMALL_SPAN / 2
TOOTH_SCALE = 0.62
TOE_DEPTH = 0.018 * TOOTH_SCALE


def mechanism(root, world, bench):
    top = TOP if bench else SMALL_TOP
    span = SPAN if bench else SMALL_SPAN
    rise = RISE if bench else SMALL_RISE
    wire = WIRE if bench else SMALL_WIRE
    scale = 1.0 if bench else TOOTH_SCALE
    toe = 0.0 if bench else TOE
    add(
        world,
        "case",
        "box",
        [-SPAN / 2, 0.0, 0.059],
        [0.050, 0.022, TOP - 0.059] if bench else [0.025, 0.013, 0.021],
        BODY,
        FINGERS | PLANK,
    )
    add(
        world,
        "desk",
        "box",
        [0.0, 0.0, -0.02],
        [0.857, 0.675, 0.02],
        BODY,
        FINGERS | PLANK,
    )
    add(
        world,
        "foot",
        "box",
        [-0.035, 0.0, 0.0095],
        [0.066, 0.043, 0.0095],
        BODY,
        FINGERS | PLANK,
    )
    plug = sub(world, "plug", AXIS)
    ET.SubElement(
        plug,
        "joint",
        name="turn",
        axis="0 -1 0",
        type="hinge",
        range="-.025 .99",
        armature=".00011",
        stiffness=".034",
        damping=".004",
        frictionloss=".0005",
        solreflimit=".003 1",
    )
    add(
        plug,
        "eccentric",
        "sphere",
        [0.0, 0.0, 0.014 * scale],
        [0.003 * scale],
        CAM,
        BOLT,
        0.005 * scale,
        0.13,
    )
    add(
        plug,
        "barrel",
        "cylinder",
        [0.0, -0.015, 0.0],
        [0.012, 0.012],
        CORE,
        0,
        0.029,
        quat=".707107 .707107 0 0",
    )
    key = sub(plug, "key", [0.0, 0.0, 0.0])
    slider(
        key,
        "insertion",
        [0, 1, 0],
        [-0.019, 0.0],
        armature=".012",
        damping="1.3",
        frictionloss=".37",
        solreffriction=".002 1",
        solimpfriction=".99 .999 .0001",
    )
    # A thin bow with two rails and an open key-ring eye. The opposite
    # faces transfer twist and the shoulder bottoms at the plug face.
    add(
        key,
        "blade",
        "box",
        [0.0, -0.020, 0.0],
        [0.0012, 0.014, 0.0045],
        KEY,
        FINGERS,
        0.005,
    )
    add(
        key,
        "shoulder",
        "box",
        [0.0, -0.035, 0.0],
        [0.0016, 0.002, 0.007],
        KEY,
        FINGERS,
        0.001,
    )
    add(
        key,
        "bow",
        "box",
        [0.0, -0.046, 0.0],
        [HALF, 0.009, 0.014],
        KEY,
        FINGERS,
        0.011,
        1.12,
    )
    for j, s in enumerate([-1.0, 1.0]):
        add(
            key,
            f"eye{j}",
            "box",
            [0.0, -0.061, s * 0.009],
            [HALF, 0.006, 0.0042],
            KEY,
            FINGERS,
            0.002,
        )
    add(
        key,
        "rim",
        "box",
        [0.0, -0.068, 0.0],
        [HALF, 0.0015, 0.009],
        KEY,
        FINGERS,
        0.001,
    )
    bolt = sub(world, "bolt", [0.0, 0.0, 0.0])
    slider(
        bolt,
        "throw",
        [-1, 0, 0],
        [0.0, 0.014],
        armature=".004",
        damping=".86",
        stiffness="195",
        springref="-.0026",
    )
    add(
        bolt,
        "follower",
        "box",
        [-0.0404, 0.0, 0.068],
        [0.002, 0.004, 0.010],
        BOLT,
        CAM,
        0.006,
        0.12,
    )
    add(
        bolt,
        "dog",
        "sphere",
        [toe - 0.0015 * scale, 0.0, top - 0.006 * scale],
        [0.0026 * scale],
        BOLT,
        TOOTH,
        0.004,
        0.12,
    )
    u = sub(world, "shackle", [toe, 0.0, top])
    if not bench:
        u.set("quat", "0 0 0 1")
    slider(
        u,
        "lift",
        [0, 0, 1],
        [0.0, LIFT if bench else SMALL_LIFT],
        stiffness="56",
        springref=".079" if bench else ".041",
        damping="3.4" if bench else "1.85",
        armature=".004",
    )
    # The underside of the tooth cams the bolt aside on closure.
    profile = np.array(
        [
            [-0.0046, -0.0088],
            [0.0046, -0.0088],
            [0.0046, -0.018],
            [0.0035, -0.018],
            [-0.0046, -0.0105],
        ]
    )
    v = np.array([[x, y, z] for y in (-0.0034, 0.0034) for x, z in profile])
    ET.SubElement(
        root.find("asset"), "mesh", name="bevel", vertex=text((v * scale).ravel())
    )
    add(
        u,
        "catch",
        "mesh",
        [0.0, 0.0, 0.0],
        [1.0],
        TOOTH,
        BOLT | PLANK,
        0.004,
        0.12,
        mesh="bevel",
    )
    add(
        u,
        "stem",
        "capsule",
        [0.0028 * scale, 0.0, -0.007 * scale],
        [0.0017 * scale, 0.0038 * scale],
        ROD,
        FINGERS | PLANK,
        0.002,
    )
    for j, x in enumerate([0.0, -span]):
        low = -0.001 if j == 0 else (-0.063 if bench else -0.034)
        add(
            u,
            "nose" if j == 0 else "guide",
            "capsule",
            [x, 0.0, (rise + low) / 2],
            [wire, (rise - low) / 2],
            ROD,
            FINGERS | PLANK,
            (0.014 if j == 0 else 0.033) * scale**2,
            0.2,
        )
    arc = np.linspace(0.0, np.pi, 13)
    arc = np.c_[
        span / 2 * (np.cos(arc) - 1.0),
        np.zeros(len(arc)),
        rise + span / 2 * np.sin(arc),
    ]
    for i, (p, q) in enumerate(itertools.pairwise(arc)):
        ET.SubElement(
            u,
            "geom",
            type="capsule",
            name=f"crown{i}",
            fromto=text(np.r_[p, q]),
            size=str(wire),
            contype=str(ROD),
            conaffinity=str(FINGERS | PLANK),
            mass=str(0.0024 * scale**2),
            friction=".49 .0002 .0001",
        )


def plank(world):
    p = sub(world, "strip", [0.0, 0.0, WOOD_Z])
    ET.SubElement(p, "freejoint", name="wood")

    def block(n, xy, size, **attrs):
        add(
            p,
            n,
            "box",
            [*xy, 0.0],
            size,
            PLANK,
            ROD | TOOTH | FINGERS | BODY,
            0.002,
            mu=0.55,
            **attrs,
        )

    for j, s in enumerate([-1.0, 1.0]):
        block(f"rail{j}", [0.0405, s * 0.0135], [0.0575, 0.0035, THICK * 0.5])
    for j, (a, b) in enumerate(
        [
            (-0.017, -BORE),
            (BORE, PITCH - BORE),
            (PITCH + BORE, 2 * PITCH - BORE),
            (2 * PITCH + BORE, 0.097),
        ]
    ):
        block(f"land{j}", [(a + b) * 0.5, 0.0], [(b - a) * 0.5, 0.010, THICK * 0.5])
    for j in range(3):
        for b, ang in enumerate(np.arange(4) * np.pi / 2 + np.pi / 4):
            d = BORE + 0.002
            block(
                f"rim{j}_{b}",
                [j * PITCH + d * np.cos(ang), d * np.sin(ang)],
                [0.002, 0.00424, THICK * 0.5],
                quat=hand.quat(Rotation.from_euler("z", ang).as_matrix()),
            )
    add(
        p,
        "tail",
        "box",
        [GRIP, 0.0, 0.0],
        [0.054, 0.014, 0.012],
        PLANK,
        ROD | FINGERS | BODY,
        0.032,
        mu=1.2,
    )


def build(dt=0.001, *, bench=False):
    root = ET.fromstring(f"""<mujoco model="Padlock">
    <compiler angle="radian" autolimits="true"/>
    <option timestep="{dt}" integrator="implicitfast" iterations="20" ls_iterations="48" impratio="5"/>
    <default><geom solref=".003 1" solimp=".94 .99 .0005"/></default>
    <asset/><worldbody/><actuator/></mujoco>""")
    world = root.find("worldbody")
    visual = robots(root, world)
    mechanism(root, world, bench)
    if bench:
        plank(world)
    else:
        from .handheld import free_assembly

        free_assembly(root, world)
    m = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    m.dof_armature[hand.JOINTS] = np.tile(
        [0.18, 0.18, 0.16, 0.114, 0.044, 0.044, 0.038], 2
    )
    speeds = [
        float(j.find("limit").get("velocity"))
        for j in ET.parse(URDF).findall("joint")
        if j.get("type") == "revolute"
    ]
    return m, visual, np.tile(speeds, 2)
