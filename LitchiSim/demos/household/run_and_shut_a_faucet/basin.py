"""A deck-mounted kitchen tap over an enamel sink with a real drain opening."""

import mujoco
import numpy as np
import trimesh

from demos.food.meat_cutting.materials import wood_texture
from demos.food.press_a_pot_of_coffee.composition import slate


def countertop():
    stone = slate().astype(float)
    return np.uint8(np.clip(stone * [0.94, 0.86, 0.80] + [22, 21, 20], 0, 255))


NOZZLE = np.array([0.0, -0.059, 0.158])
DRAIN_Z = -0.088
METAL = {"metallic": 0.83, "roughness": 0.22}


ENAMEL_PROFILE = [
    (0.010, DRAIN_Z),
    (0.022, -0.087),
    (0.058, -0.082),
    (0.098, -0.073),
    (0.133, -0.057),
    (0.156, -0.034),
    (0.174, -0.009),
    (0.177, 0.002),
    (0.180, 0.005),
    (0.187, 0.003),
    (0.190, -0.001),
]


def surface(spec, name, mesh, colour):
    geometry = spec.add_mesh(
        name=name, uservert=mesh.vertices.ravel(), userface=mesh.faces.ravel()
    )
    spec.worldbody.add_geom(
        name=name,
        type=mujoco.mjtGeom.mjGEOM_MESH,
        meshname=geometry.name,
        rgba=colour,
        mass=0.0,
        contype=0,
        conaffinity=0,
    )


def install(spec):
    # The last ring is the rolled lip. The annular deck lands on this lip.
    enamel = trimesh.creation.revolve(ENAMEL_PROFILE, sections=96)
    enamel.vertices[:, 1] = enamel.vertices[:, 1] * 0.79 - 0.065
    surface(spec, "enamel", enamel, [0.055, 0.105, 0.096, 1])
    ang = np.arange(96) * 2 * np.pi / 96
    direction = np.c_[np.cos(ang), np.sin(ang)]
    edge = np.minimum(
        0.65 / np.maximum(abs(direction[:, 0]), 1e-8),
        0.30 / np.maximum(abs(direction[:, 1]), 1e-8),
    )
    outer = direction * edge[:, None] + [0.0, -0.065]
    inner = direction * [0.185, 0.146] + [0.0, -0.065]
    verts = np.column_stack((np.vstack((outer, inner)), np.zeros(192)))
    idx = np.arange(96)
    nxt = np.roll(idx, -1)
    faces = np.vstack((np.c_[idx, nxt, nxt + 96], np.c_[idx, nxt + 96, idx + 96]))
    # A second ring forms the visible stone edge at the cutout.
    vertices = np.vstack((verts, np.c_[inner, np.full(96, -0.004)]))
    edge_faces = np.vstack(
        (np.c_[idx + 96, nxt + 96, nxt + 192], np.c_[idx + 96, nxt + 192, idx + 192])
    )
    surface(
        spec,
        "stone",
        trimesh.Trimesh(vertices, np.vstack((faces, edge_faces)), process=False),
        [0.69, 0.70, 0.67, 1],
    )
    drain = trimesh.creation.revolve(
        [(0.0095, -0.088), (0.0095, -0.0868), (0.020, -0.0868), (0.021, -0.0878)],
        sections=64,
    )
    drain.apply_translation([0, -0.065, 0])
    surface(spec, "waste_rim", drain, [0.45, 0.48, 0.47, 1])
    spec.worldbody.add_geom(
        name="waste",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=[0, -0.065, -0.090],
        size=[0.0105, 0.001, 0],
        rgba=[0.082, 0.093, 0.091, 1],
    )
    for i in range(-3, 4):
        if i:
            spec.worldbody.add_geom(
                name=f"grout_v_{i}",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=[i * 0.151, 0.268, 0.26],
                size=[0.0007, 0.0006, 0.35],
                rgba=[0.22, 0.30, 0.27, 1],
            )
    for i in range(1, 5):
        spec.worldbody.add_geom(
            name=f"grout_h_{i}",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[0, 0.268, 0.075 * i],
            size=[1.3, 0.0006, 0.0007],
            rgba=[0.23, 0.31, 0.28, 1],
        )
    # A round tube follows the fixed gooseneck; each collision segment occupies the metal.
    t = np.linspace(0, 1, 33)
    control = np.array(
        [
            [0, 0.103, 0.043],
            [0, 0.103, 0.300],
            [0, -0.059, 0.270],
            NOZZLE + [0, 0, 0.013],
        ]
    )
    spine = sum(
        weight[:, None] * p
        for weight, p in zip(
            ((1 - t) ** 3, 3 * t * (1 - t) ** 2, 3 * t * t * (1 - t), t**3), control
        )
    )
    radii = 0.009
    angles = np.arange(28) * 2 * np.pi / 28
    tangent = np.gradient(spine, axis=0)
    tangent /= np.linalg.norm(tangent, axis=1)[:, None]
    normal = np.cross(tangent, [1.0, 0, 0])
    rings = spine[:, None, :] + radii * (
        np.cos(angles)[None, :, None] * [1.0, 0, 0]
        + np.sin(angles)[None, :, None] * normal[:, None, :]
    )
    i = np.arange(len(spine) - 1)[:, None] * 28 + np.arange(28)
    j = i - i % 28 + (i % 28 + 1) % 28
    faces = np.vstack(
        (
            np.c_[i.ravel(), j.ravel(), (j + 28).ravel()],
            np.c_[i.ravel(), (j + 28).ravel(), (i + 28).ravel()],
        )
    )
    surface(
        spec,
        "spout",
        trimesh.Trimesh(rings.reshape(-1, 3), faces, process=False),
        [0.66, 0.68, 0.64, 1],
    )
    for i, (a, b) in enumerate(zip(spine[:-1:4], spine[4::4])):
        spec.worldbody.add_geom(
            name=f"pipe_{i}",
            type=mujoco.mjtGeom.mjGEOM_CAPSULE,
            fromto=np.r_[a, b],
            size=[radii],
            rgba=[0, 0, 0, 0],
        )
    spec.worldbody.add_geom(
        name="aerator",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=NOZZLE + [0, 0, 0.008],
        size=[0.012, 0.008, 0],
        rgba=[0.60, 0.61, 0.57, 1],
    )
    spec.worldbody.add_geom(
        name="screen",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=NOZZLE + [0, 0, -0.0001],
        size=[0.008, 0.0002, 0],
        rgba=[0.15, 0.16, 0.15, 1],
    )
    metal = {
        g.name: METAL
        for g in spec.geoms
        if g.name.startswith(("left_", "right_", "tap_"))
        or g.name in {"paddle", "lever_arm", "aerator", "spout", "waste_rim"}
    }
    metal["enamel"] = {"roughness": 0.36}
    return {"stone": ((0, 1), countertop), "apron": ((0, 2), wood_texture)}, metal
