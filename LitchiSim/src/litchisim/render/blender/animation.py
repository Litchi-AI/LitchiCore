"""Per-frame data → bpy: pose drivers, mesh swap, particle bake, line curves."""
from __future__ import annotations

from pathlib import Path

import numpy as np


# ---------------- Y-up ↔ Z-up ----------------

def yup_pos_to_zup(pos) -> tuple[float, float, float]:
    return (float(pos[0]), -float(pos[2]), float(pos[1]))


def yup_quat_to_zup(q_xyzw):
    from mathutils import Quaternion
    x, y, z, w = (float(q_xyzw[0]), float(q_xyzw[1]),
                  float(q_xyzw[2]), float(q_xyzw[3]))
    return Quaternion((w, x, -z, y))


def yup_verts_to_zup(verts: np.ndarray) -> np.ndarray:
    return np.column_stack([verts[:, 0], -verts[:, 2], verts[:, 1]])


# ---------------- meshes ----------------

def load_obj_to_mesh(path: Path, view_up: str = "z"):
    """Tiny OBJ reader (v + f only). Returns a bpy mesh data block."""
    import bpy
    verts: list[tuple[float, float, float]] = []
    faces: list[tuple[int, int, int]] = []
    with open(path) as f:
        for line in f:
            if line.startswith("v "):
                p = line.split()
                verts.append((float(p[1]), float(p[2]), float(p[3])))
            elif line.startswith("f "):
                p = line.split()[1:]
                idx = [int(x.split("/")[0]) - 1 for x in p]
                for k in range(1, len(idx) - 1):
                    faces.append((idx[0], idx[k], idx[k + 1]))
    va = np.asarray(verts, dtype=np.float32)
    if view_up == "y":
        va = yup_verts_to_zup(va)
    mesh = bpy.data.meshes.new(path.stem + "_Mesh")
    mesh.from_pydata(va.tolist(), [], faces)
    mesh.update()
    for p in mesh.polygons:
        p.use_smooth = True
    return mesh


def make_object(name: str, mesh, mat, link: bool = True):
    import bpy
    obj = bpy.data.objects.new(name, mesh)
    obj.data.materials.append(mat)
    if link:
        bpy.context.collection.objects.link(obj)
    return obj


def apply_pose(rig, pos, quat_xyzw, view_up: str = "z") -> None:
    from mathutils import Quaternion
    if view_up == "y":
        rig.location = yup_pos_to_zup(pos)
        rig.rotation_quaternion = yup_quat_to_zup(quat_xyzw)
    else:
        rig.location = (float(pos[0]), float(pos[1]), float(pos[2]))
        rig.rotation_quaternion = Quaternion(
            (float(quat_xyzw[3]), float(quat_xyzw[0]),
             float(quat_xyzw[1]), float(quat_xyzw[2])))
    rig.rotation_mode = "QUATERNION"


# ---------------- PLY (for marching-cubes meshes) ----------------

def load_ply_verts_faces(path: Path) -> tuple[np.ndarray, np.ndarray] | None:
    if not path.exists():
        return None
    with open(path, "rb") as f:
        header = []
        while True:
            line = f.readline().decode("ascii", errors="replace").strip()
            header.append(line)
            if line == "end_header":
                break
        n_verts = n_faces = 0
        is_binary = any("binary" in l for l in header)
        for l in header:
            if l.startswith("element vertex"):
                n_verts = int(l.split()[2])
            elif l.startswith("element face"):
                n_faces = int(l.split()[2])
        if is_binary:
            verts = np.frombuffer(f.read(n_verts * 12), dtype="<f4").reshape(-1, 3)
            fb = f.read(n_faces * 13)
            faces = np.zeros((n_faces, 3), dtype=np.int32)
            for i in range(n_faces):
                off = i * 13
                faces[i] = np.frombuffer(fb[off + 1:off + 13], dtype="<i4")
        else:
            verts = np.zeros((n_verts, 3), dtype=np.float32)
            for i in range(n_verts):
                p = f.readline().decode("ascii").split()
                verts[i] = (float(p[0]), float(p[1]), float(p[2]))
            faces = np.zeros((n_faces, 3), dtype=np.int32)
            for i in range(n_faces):
                p = f.readline().decode("ascii").split()
                faces[i] = (int(p[1]), int(p[2]), int(p[3]))
    return verts, faces


def update_surface_mesh(obj, verts: np.ndarray, faces: np.ndarray,
                        view_up: str = "z", recalc_normals: bool = True) -> None:
    v = np.asarray(verts, dtype=np.float32)
    fa = np.asarray(faces, dtype=np.int32).reshape(-1, 3)
    e1 = v[fa[:, 1]] - v[fa[:, 0]]
    e2 = v[fa[:, 2]] - v[fa[:, 0]]
    valid = np.linalg.norm(np.cross(e1, e2), axis=1) > 1e-14
    if not valid.all():
        fa = fa[valid]
    if view_up == "y":
        v = yup_verts_to_zup(v)
    obj.data.clear_geometry()
    obj.data.from_pydata(v.tolist(), [], fa.tolist())
    if recalc_normals:
        import bmesh
        bm = bmesh.new()
        bm.from_mesh(obj.data)
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        bm.to_mesh(obj.data)
        bm.free()
    obj.data.update()
    for p in obj.data.polygons:
        p.use_smooth = True


# ---------------- particles → instanced icospheres ----------------

def _icosphere_template(radius: float):
    phi = (1.0 + np.sqrt(5.0)) / 2.0
    v = np.array([
        [-1,  phi,  0], [ 1,  phi,  0], [-1, -phi,  0], [ 1, -phi,  0],
        [ 0, -1,  phi], [ 0,  1,  phi], [ 0, -1, -phi], [ 0,  1, -phi],
        [ phi, 0, -1], [ phi, 0,  1], [-phi, 0, -1], [-phi, 0,  1],
    ], dtype=np.float32)
    v *= radius / np.linalg.norm(v[0])
    f = np.array([
        [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
        [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
        [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
        [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
    ], dtype=np.int32)
    return v, f


def build_particle_emitter(name: str, n_particles: int, mat, radius: float):
    import bpy
    mesh = bpy.data.meshes.new(name + "Mesh")
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    obj.data.materials.append(mat)
    iv, ifc = _icosphere_template(radius)
    obj["_ico_v"] = iv.tolist()
    obj["_ico_f"] = ifc.tolist()
    obj["_n_particles"] = int(n_particles)
    return obj


def update_particles(emitter, positions: np.ndarray, view_up: str = "z") -> None:
    iv = np.asarray(emitter["_ico_v"], dtype=np.float32)
    ifc = np.asarray(emitter["_ico_f"], dtype=np.int32)
    V = iv.shape[0]
    p = np.asarray(positions, dtype=np.float32)
    if view_up == "y":
        p = yup_verts_to_zup(p)
    N = p.shape[0]
    all_v = (iv[None, :, :] + p[:, None, :]).reshape(-1, 3)
    all_f = (ifc[None, :, :] + (np.arange(N)[:, None, None] * V)).reshape(-1, 3)
    mesh = emitter.data
    mesh.clear_geometry()
    mesh.from_pydata(all_v.tolist(), [], all_f.tolist())
    mesh.update()


# ---------------- lines → bevelled curves ----------------

def make_curve_object(name: str, bevel_depth: float, mat,
                      bevel_resolution: int = 4):
    import bpy
    curve = bpy.data.curves.new(name, type="CURVE")
    curve.dimensions = "3D"
    curve.bevel_depth = float(bevel_depth)
    curve.bevel_resolution = int(bevel_resolution)
    curve.use_fill_caps = True
    obj = bpy.data.objects.new(name, curve)
    obj.data.materials.append(mat)
    bpy.context.collection.objects.link(obj)
    return obj, curve


def update_curve_with_strips(curve, strips: np.ndarray) -> None:
    """`strips` shape (k, n_seg, 3). Rebuilds POLY splines."""
    curve.splines.clear()
    if len(strips) == 0:
        return
    for pts in strips:
        spline = curve.splines.new("POLY")
        spline.points.add(len(pts) - 1)
        for j, p in enumerate(pts):
            spline.points[j].co = (float(p[0]), float(p[1]), float(p[2]), 1.0)


# ---------------- wireframe ghost (xray pin) ----------------

def add_wireframe_modifier(obj, thickness: float = 0.0008,
                           material_offset: int = 1):
    wm = obj.modifiers.new("Wireframe", "WIREFRAME")
    wm.thickness = float(thickness)
    wm.use_replace = False
    wm.use_relative_offset = True
    wm.material_offset = int(material_offset)
    return wm


def render_to(path: Path) -> None:
    import bpy
    bpy.context.scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)


def orphans_purge() -> None:
    import bpy
    try:
        bpy.ops.outliner.orphans_purge(do_local_ids=True, do_linked_ids=False,
                                       do_recursive=True)
    except Exception:
        pass
