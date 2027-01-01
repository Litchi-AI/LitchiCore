"""Both arms, both hands and the two tools, posed from the record.

The meshes are the ones the solver's model carries. Only their finishes, shading normals and texture
coordinates are authored here, plus broken edges on the boxes that stand for the tool grips.
"""

import mujoco as mj
import numpy as np
import trimesh
from pxr import UsdGeom
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from litchisim.engine.robot.panda_pair import PANDA_URDF
from litchisim.render.ovrtx.film import matrix
from litchisim.render.ovrtx.solids import Part, box_uv, creased, lathe, rounded_box, unit

from ..rolling import BASE, BLADE
from .kitchen import COUNTER, turn


def pose(rotation, position):
    out = np.eye(4)
    out[:3, :3], out[:3, 3] = rotation, position
    return matrix(out)


def frame(kitchen, path):
    return UsdGeom.Xform.Define(kitchen.stage, path).AddTransformOp()


def soften(v, f):
    """Shade a coarse convex cover as the rounded casting it stands for, moving it by at most 2 mm."""
    mesh = trimesh.convex.convex_hull(v[np.unique(f)])
    for _ in range(4):
        mesh = mesh.subdivide()
    points, face = trimesh.sample.sample_surface_even(mesh, 9000, seed=0)
    near, index = cKDTree(points).query(mesh.vertices, 400)
    weight = np.exp(-0.5 * (near / 0.010) ** 2)[..., None]
    weight = weight * (0.2 + np.maximum(0, np.einsum("ijk,ik->ij", mesh.face_normals[face][index], mesh.vertex_normals)))[..., None]
    n = unit((weight * mesh.face_normals[face][index]).sum(1))
    drop = ((weight * points[index]).sum(1) / weight.sum(1) - mesh.vertices) * n
    v = mesh.vertices + n * np.clip(drop.sum(1), -0.002, 0)[:, None]
    return Part(v, mesh.faces, n, box_uv(v, n))


def cover_finish(mesh):
    """Shells are large white bodies; the maker's lettering and lamps are small ones, painted over."""
    tint = np.asarray(mesh.visual.material.diffuse[:3], float) / 255
    if np.ptp(tint) > 0.3:
        return "joint"
    return "shell" if tint.min() > 0.85 and len(mesh.faces) > 700 else "trim"


def cover_parts(visual):
    """Yield (link, finish, solid) for the Panda covers, one finish per CAD body."""
    for _, link, v, f, _ in visual:
        if not link.startswith("panda_link"):
            continue
        if len(f) == 200:  # links 0 and 7 come as convex hulls
            yield link, "trim", soften(v, f)
            continue
        path = PANDA_URDF.parent / "meshes/visual" / f"{link.removeprefix('panda_')}.obj"
        scene = trimesh.load(path, force="scene", process=False)
        for mesh in scene.geometry.values():
            yield link, cover_finish(mesh), creased(mesh.vertices, mesh.faces, 38.0)


def hand_finish(path):
    if "elastomer" in path.stem:
        return "silicone"
    if "_VL" in path.stem or path.stem.startswith("wrist"):
        return "anodised"
    return "trim" if path.stem.startswith("flange") else "shell"


def add_links(kitchen, m, visual, art):
    """Author every link once and return the transform op of each body."""
    ops = {}
    covers = list(cover_parts(visual))
    for side in range(2):
        for link in sorted({link for link, _, _ in covers}):
            name = f"a{side}_{link}"
            ops[m.body(name).id] = frame(kitchen, f"/World/{name}")
        for link, finish, part in covers:
            kitchen.add(finish, part, parent=f"/World/a{side}_{link}")
    solids = {}
    for body, path, offset, quat in art:
        index = m.body(body).id
        if index not in ops:
            ops[index] = frame(kitchen, f"/World/{body}")
        if path not in solids:
            mesh = trimesh.load_mesh(path)
            solids[path] = creased(mesh.vertices, mesh.faces, 32.0)
        r = Rotation.from_quat(np.asarray(quat)[[1, 2, 3, 0]]).as_matrix()
        kitchen.add(hand_finish(path), solids[path].moved(offset, r), parent=f"/World/{body}")
    return ops


def add_mounts(kitchen):
    """A steel riser under each arm fills the gap between the counter and the base."""
    riser = lathe([(0.112, 0), (0.112, -COUNTER - 0.0015), (0.1105, -COUNTER), (0, -COUNTER)], 96, 50)
    kitchen.add("steel", *(riser.moved((x, y, COUNTER)) for x, y, _ in BASE))


def boxes(m, body):
    """Name, centre and half extents of the collision boxes in the tool's own frame."""
    basis = np.empty(9)
    mj.mju_quat2Mat(basis, m.site_quat[0 if body == "pin" else 1])
    for i in np.flatnonzero(m.geom_bodyid == m.body(body).id):
        yield m.geom(i).name, basis.reshape(3, 3).T @ m.geom_pos[i], m.geom_size[i]


def add_pin(kitchen, m):
    """The free pin. Its barrel turns inside two fixed grips. Returns both animated ops."""
    parent = "/World/Roller"
    op = frame(kitchen, parent)
    spin = UsdGeom.Xform.Define(kitchen.stage, parent + "/Maple").AddRotateXOp()
    along = turn(y=90)
    for name, p, h in boxes(m, "pin"):
        if name == "pin_roller":
            radius, span, edge = h[0], h[1], 0.0016
            a = np.linspace(0, np.pi / 2, 6)
            roll = np.c_[radius - edge + edge * np.sin(a), -span + edge * (1 - np.cos(a))]
            body = lathe(np.vstack([roll, (roll * (1, -1))[::-1]]), 192, 60)
            u = (body.v[:, 2] + span) / (2 * span)
            body = body._replace(uv=np.c_[u, body.uv[:, 0] / (2 * np.pi * radius)])
            kitchen.add("pin", body.moved(rotation=along), parent=parent + "/Maple")
            for sign in (-1, 1):
                cap = lathe([(radius - edge, 0), (0.0, 0.0)], 96)
                cap = cap._replace(uv=cap.v[:, :2]).moved((0, 0, span), np.eye(3))
                cap = cap if sign > 0 else cap.moved(rotation=turn(x=180))
                kitchen.add("end_grain", cap.moved(rotation=along), parent=parent + "/Maple")
            washer = lathe([(0.0148, 0), (0.0148, 0.002), (0.0140, 0.0026), (0, 0.0026)], 64, 40)
            for sign in (-1, 1):
                kitchen.add("steel", washer.moved((sign * span, 0, 0), turn(y=90 * sign)), parent=parent)
        else:
            kitchen.timber(rounded_box(2 * h, p, 0.0082, 6), parent=parent)
    return op, spin


def add_cleaver(kitchen, m):
    """The parked cleaver. It lies on one flat face; the taper is ground into the upper one."""
    parent = "/World/Cleaver"
    op = frame(kitchen, parent)
    for name, p, h in boxes(m, "blade"):
        if name == "blade_steel":
            low, top = -h[1], p[2] + h[2]
            outline = [(0, low), (0, low + 0.0002), (0.007, low + 0.0016), (0.050, h[1] - 0.0004)]
            outline += [(top - 0.001, h[1]), (top, h[1] - 0.0008), (top, low + 0.0008), (top - 0.001, low)]
            v = [(x, y, z) for x in (-BLADE, BLADE) for z, y in outline]
            hull = trimesh.convex.convex_hull(np.array(v))
            kitchen.add("steel", creased(hull.vertices, hull.faces, 4.0), parent=parent)
        else:
            kitchen.add("red", rounded_box(2 * h, p, 0.0055, 5), parent=parent)
            ferrule = rounded_box((0.010, 2 * h[1] + 0.0006, 2 * h[2] + 0.0006), p + (h[0] - 0.004, 0, 0), 0.0055, 5)
            rivet = lathe([(0.0034, 0), (0.0031, 0.0005), (0, 0.0006)], 24).moved(rotation=turn(x=-90))
            pins = (rivet.moved(p + (x, h[1] - 0.0001, 0)) for x in (-0.036, 0.0, 0.034))
            kitchen.add("steel", ferrule, *pins, parent=parent)
    return op
