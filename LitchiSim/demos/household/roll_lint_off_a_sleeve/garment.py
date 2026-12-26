"""A tapered sweater sleeve carried by the wearer's forearm and a free adhesive roller."""

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
import trimesh

MOUNT = np.array([0.0, -0.113, 0.131])
RADIUS = 0.026
WIDTH = 0.098
HANDLE = 0.085


def surface(y, angle):
    u = y / 0.244
    return np.array(
        [(0.030 + 0.017 * u) * np.sin(angle), y, 0.13 * y + (0.027 + 0.014 * u) * np.cos(angle)]
    )


def knit(color=(43.0, 48.0, 49.0)):
    y, x = np.mgrid[:512, :512]
    stitch = np.sin(2 * np.pi * (x / 7.0 + 0.33 * np.cos(2 * np.pi * y / 12.0))) + 0.60 * np.cos(
        2 * np.pi * y / 6.0
    )
    dye = 2.8 * stitch + np.random.default_rng(523).normal(0.0, 1.25, x.shape)
    return np.uint8(np.clip(np.asarray(color) + dye[:, :, None], 0, 255))


def add_sleeve(spec, arm):
    ys = np.array([-0.004, 0.014, 0.067, 0.155, 0.231, 0.244])
    count = 48
    rings = np.array([surface(y, a) for y in ys for a in np.arange(count) * 2 * np.pi / count])
    faces = []
    for j in range(len(ys) - 1):
        for i in range(count):
            a = j * count + i
            b = j * count + (i + 1) % count
            faces.extend(((a, b, b + count), (a, b + count, a + count)))
    for i in range(1, count - 1):
        faces.extend(
            (
                (0, i + 1, i),
                ((len(ys) - 1) * count, (len(ys) - 1) * count + i, (len(ys) - 1) * count + i + 1),
            )
        )
    mesh = trimesh.Trimesh(rings, np.array(faces), process=False)
    mesh.fix_normals()
    spec.add_mesh(name="sleeve_shape", uservert=mesh.vertices.ravel(), userface=mesh.faces.ravel())
    arm.add_geom(
        name="sleeve",
        type=mujoco.mjtGeom.mjGEOM_MESH,
        meshname="sleeve_shape",
        mass=0.24,
        condim=4,
        rgba=[0.15, 0.18, 0.18, 0],
        friction=[0.76, 0.001, 0.00005],
        solref=[0.013, 1.0],
    )
    arm.add_geom(
        name="cuff",
        type=mujoco.mjtGeom.mjGEOM_ELLIPSOID,
        pos=[0.0, 0.004, 0.001],
        size=[0.031, 0.012, 0.0279],
        mass=0.009,
        rgba=[0.13, 0.15, 0.15, 1],
    )
    arm.add_geom(
        name="upper_sleeve",
        type=mujoco.mjtGeom.mjGEOM_CAPSULE,
        fromto=[0, 0.241, 0.032, -0.014, 0.328, 0.202],
        size=[0.043, 0, 0],
        mass=0.16,
        rgba=[0.14, 0.16, 0.16, 1],
    )


def add_roller(spec, center):
    tool = spec.worldbody.add_body(name="tool", pos=center)
    tool.add_freejoint()
    axis = Rotation.from_euler("y", 90, degrees=True).as_quat(scalar_first=True)
    tool.add_geom(
        name="handle",
        type=mujoco.mjtGeom.mjGEOM_CAPSULE,
        fromto=[0.061, 0, 0, 0.13, 0, 0],
        size=[0.0103, 0, 0],
        mass=0.042,
        rgba=[0.13, 0.21, 0.22, 1],
        condim=4,
    )
    tool.add_geom(
        name="spindle",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=[0.049, 0, 0],
        quat=axis,
        size=[0.005, 0.012, 0],
        mass=0.006,
        rgba=[0.65, 0.67, 0.61, 1],
    )
    roll = tool.add_body(name="barrel")
    roll.add_joint(
        name="bearing",
        type=mujoco.mjtJoint.mjJNT_HINGE,
        axis=[1, 0, 0],
        damping=0.000016,
        frictionloss=0.000035,
    )
    roll.add_geom(
        name="adhesive",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        quat=axis,
        size=[RADIUS, WIDTH / 2, 0],
        mass=0.033,
        rgba=[0.89, 0.88, 0.79, 1],
        condim=4,
        friction=[0.84, 0.001, 0.00003],
    )
    for i, x in enumerate((-0.0494, 0.0494)):
        roll.add_geom(
            name=f"core_{i}",
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            pos=[x, 0, 0],
            quat=axis,
            size=[0.013, 0.00055, 0],
            mass=0.0018,
            rgba=[0.49, 0.43, 0.30, 1],
        )
        roll.add_geom(
            name=f"bore_{i}",
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            pos=[x + (-1 if i == 0 else 1) * 0.00064, 0, 0],
            quat=axis,
            size=[0.0058, 0.00015, 0],
            mass=0,
            contype=0,
            conaffinity=0,
            rgba=[0.19, 0.20, 0.17, 1],
        )
