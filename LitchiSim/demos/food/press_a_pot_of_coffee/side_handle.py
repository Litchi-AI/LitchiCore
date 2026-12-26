"""Swept walnut loop, anchored to the steel bands opposite the spout."""

import mujoco
import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

from .appearance import add_detail


def mount(spec, pot):
    path = [[0.043, 0.018], [0.067, 0.018]]
    for theta in np.linspace(0, np.pi / 2, 6):
        path.append([0.075 + 0.020 * np.sin(theta), 0.038 - 0.020 * np.cos(theta)])
    for theta in np.linspace(0, np.pi / 2, 6):
        path.append([0.075 + 0.020 * np.cos(theta), 0.102 + 0.020 * np.sin(theta)])
    path.extend([[0.067, 0.122], [0.043, 0.122]])
    points = np.array(path)
    tangent = np.gradient(points, axis=0)
    tangent /= np.linalg.norm(tangent, axis=1)[:, None]
    normal = np.c_[tangent[:, 1], -tangent[:, 0]]
    k = 32
    angle = np.arange(k) * 2 * np.pi / k
    a, b = np.cos(angle), np.sin(angle)
    dx = 0.008 * np.sign(a) * abs(a) ** 0.52
    y = 0.011 * np.sign(b) * abs(b) ** 0.52
    xz = points[:, None, :] + normal[:, None, :] * dx[None, :, None]
    v = np.stack((xz[:, :, 0], np.broadcast_to(y, xz.shape[:2]), xz[:, :, 1]), axis=2)
    i = np.arange(k * (len(points) - 1))
    j = i - i % k + (i + 1) % k
    cap = np.c_[np.zeros(k - 2, int), np.arange(1, k - 1), np.arange(2, k)]
    tri = np.vstack(
        (
            np.c_[i, j, j + k],
            np.c_[i, j + k, i + k],
            cap,
            cap[:, ::-1] + k * (len(points) - 1),
        )
    )
    mesh = trimesh.Trimesh(v.reshape(-1, 3), tri, process=False)
    mesh.fix_normals()
    add_detail(spec, pot, "walnut_handle", mesh, [0.44, 0.24, 0.097])
    lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    for i, span in enumerate(lengths):
        u, w = points[i : i + 2]
        mid = 0.5 * (u + w)
        angle = np.arctan2((w - u)[0], (w - u)[1])
        pot.add_geom(
            name=f"arch_{i}",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[mid[0], 0.0, mid[1]],
            size=[0.008, 0.0105, span * 0.5],
            mass=0.036 * span / lengths.sum(),
            rgba=[0.0, 0.0, 0.0, 0.0],
            quat=Rotation.from_euler("y", angle).as_quat(scalar_first=True),
            friction=[1.27, 0.007, 0.00015],
            condim=4,
            priority=1,
            solref=[0.003, 1.0],
            solimp=[0.987, 0.999, 0.00023, 0.5, 2.0],
        )
    for i, z in enumerate([0.018, 0.122]):
        pot.add_geom(
            name=f"lug_{i}",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[0.048, 0.0, z],
            size=[0.008, 0.0116, 0.0084],
            mass=0.005,
            rgba=[0.51, 0.53, 0.52, 1.0],
        )
        pot.add_geom(
            name=f"pin_{i}",
            type=mujoco.mjtGeom.mjGEOM_CAPSULE,
            fromto=[0.050, -0.0115, z, 0.050, 0.0115, z],
            size=[0.0036, 0.0, 0.0],
            mass=0.001,
            rgba=[0.65, 0.65, 0.63, 1.0],
        )
