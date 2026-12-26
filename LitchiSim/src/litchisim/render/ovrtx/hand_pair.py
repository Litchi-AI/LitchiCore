"""USD skinning of the articulated grasp and its load-bearing handles."""

import mujoco as mj
import trimesh as tm
from pxr import UsdGeom
from scipy.spatial.transform import Rotation

GRAPHITE = (0.032, 0.041, 0.054)
IVORY = (0.80, 0.812, 0.797)
TITANIUM = (0.317, 0.356, 0.393)
SEA = (0.024, 0.346, 0.291)


def shape(mesh, m, i, parent, color, finish="metal"):
    kind = m.geom_type[i]
    h = m.geom_size[i]
    if kind == mj.mjtGeom.mjGEOM_BOX:
        part = tm.creation.box(extents=2.0 * h)
    elif kind == mj.mjtGeom.mjGEOM_SPHERE:
        part = tm.creation.icosphere(subdivisions=2, radius=h[0])
    elif kind == mj.mjtGeom.mjGEOM_CAPSULE:
        part = tm.creation.capsule(radius=h[0], height=h[1] * 2, count=[12, 20])
    else:
        part = tm.creation.cylinder(radius=h[0], height=h[1] * 2, sections=48)
    v = (
        Rotation.from_quat(m.geom_quat[i, [1, 2, 3, 0]]).apply(part.vertices)
        + m.geom_pos[i]
    )
    mesh(v, part.faces, color, finish, parent)


def node(stage, links, m, name):
    path = "/World/" + name
    links[m.body(name).id] = UsdGeom.Xform.Define(stage, path).AddTransformOp()
    return path


def hands(stage, m, art, mesh, links):
    for name, file in art.items():
        parent = node(stage, links, m, name)
        part = tm.load_mesh(file)
        color = IVORY
        if name.endswith(("distal", "sensor_frame", "mount")):
            color = GRAPHITE
        elif name.endswith("_abd"):
            color = TITANIUM
        mesh(
            part.vertices,
            part.faces,
            color,
            "rubber" if color == GRAPHITE else "satin",
            parent,
            smooth=True,
        )
    groups = {}
    for i in range(m.ngeom):
        n = m.geom(i).name
        if not n.startswith(("handle", "rest", "neck", "strut")):
            continue
        body = m.body(m.geom_bodyid[i]).name
        if body not in groups:
            groups[body] = node(stage, links, m, body)
        color = TITANIUM
        if n.endswith(("bar", "seat", "link")):
            color = GRAPHITE
        elif n.endswith("mount"):
            color = IVORY
        elif "post" in n or n.startswith("neck"):
            color = SEA
        parent = groups[body]
        if n.endswith("mount"):
            # Round motor housing with two locking collars and a ribbed boot.
            c = m.geom_pos[i]
            for z, h, r, shade in (
                (0.0, 0.072, 0.021, TITANIUM),
                (0.033, 0.014, 0.022, GRAPHITE),
                (-0.035, 0.014, 0.0216, GRAPHITE),
                (0.022, 0.006, 0.0212, SEA),
                (-0.022, 0.005, 0.0212, IVORY),
            ):
                part = tm.creation.cylinder(radius=r, height=h, sections=48)
                mesh(
                    part.vertices + c + [0.0, 0.0, z],
                    part.faces,
                    shade,
                    "metal",
                    parent,
                )
            for j in range(5):
                part = tm.creation.cylinder(radius=0.0215, height=0.002, sections=48)
                mesh(
                    part.vertices + c + [0.0, 0.0, 0.003 * j - 0.014],
                    part.faces,
                    GRAPHITE,
                    "rubber",
                    parent,
                )
            continue
        shape(mesh, m, i, parent, color, "rubber" if color == GRAPHITE else "metal")
        if "post" in n or n.endswith("link"):
            r = Rotation.from_quat(m.geom_quat[i, [1, 2, 3, 0]])
            for z in (-0.017, 0.017) if "post" in n else (0.0,):
                bolt = tm.creation.cylinder(
                    radius=0.0028, height=m.geom_size[i, 1] * 2 + 0.0012, sections=8
                )
                mesh(
                    r.apply(bolt.vertices[:, [1, 2, 0]] + [0.0, 0.0, z])
                    + m.geom_pos[i],
                    bolt.faces,
                    IVORY,
                    "metal",
                    parent,
                )
