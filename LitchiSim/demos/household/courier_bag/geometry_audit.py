"""Independent frame-end film intersection and containment audit on measured joints."""

import mujoco as mj
import numpy as np

from .tools.previz_robot import _compiled_mesh


def audit_strip_self_intersections(film, faces, strip_mask=None):
    """Detect CGAL intersections and report pairs in the original face numbering."""
    from igl.copyleft import cgal

    vertices = np.asarray(film, dtype=float)
    faces = np.asarray(faces)
    if faces.ndim != 2 or faces.shape[1] != 3 or not np.issubdtype(faces.dtype, np.integer):
        raise ValueError("Expected integer triangular faces")
    if vertices.ndim != 2 or vertices.shape[1] != 3 or np.any((faces < 0) | (faces >= len(vertices))):
        raise ValueError("Invalid mesh vertices or triangle indices")
    ids = np.arange(len(faces))
    if strip_mask is not None:
        mask = np.asarray(strip_mask)
        if mask.dtype != bool or mask.shape != (len(vertices),):
            raise ValueError("Expected one boolean per film vertex")
        ids = ids[mask[faces].all(axis=1)]
    pairs = np.empty((0, 2), dtype=int)
    if len(ids) >= 2:
        used, local = np.unique(faces[ids].ravel(), return_inverse=True)
        if not np.isfinite(vertices[used]).all():
            raise ValueError("Nonfinite strip positions")
        result = cgal.remesh_self_intersections(vertices[used], local.reshape(-1, 3), detect_only=True)
        pairs = ids[result[2]]
    return dict(strip_faces=len(ids), intersecting_pairs=len(pairs),
                intersecting_faces=int(np.unique(pairs).size), pairs=pairs.tolist())


class FrameAudit:
    def __init__(self, model, faces):
        self.model = model
        self.data = mj.MjData(model)
        self.faces = np.ascontiguousarray(faces, np.int64)
        self.meshes = {}
        self.counts = dict(pads=0, housings=0, arms=0)
        self.events = []
        self.frames = 0
        for j in range(model.ngeom):
            body = model.body(model.geom_bodyid[j]).name
            if model.geom_type[j] != mj.mjtGeom.mjGEOM_MESH:
                continue
            name = model.geom(j).name
            if "fr3" in body:
                group = "arms"
            elif name.endswith("_elastomer"):
                group = "pads"
            elif model.geom_group[j] >= 3 and body.startswith(("left_", "right_")) and "base" not in body:
                group = "housings"
            else:
                continue
            v, tri = _compiled_mesh(model, j)
            self.meshes[j] = (v, np.ascontiguousarray(tri, np.int64), name or body)
            self.counts[group] += 1
        if self.counts != dict(pads=10, housings=44, arms=16):
            raise ValueError(f"Unexpected courier audit mesh inventory {self.counts}")

    def observe(self, tick, q, film):
        import igl
        from igl.copyleft import cgal

        self.data.qpos[:] = q
        mj.mj_kinematics(self.model, self.data)
        xyz = np.asarray(film, dtype=float)
        triangles = xyz[self.faces]
        lo, hi = triangles.min(1), triangles.max(1)
        for j, (v, tri, name) in self.meshes.items():
            mesh = v @ self.data.geom_xmat[j].reshape(3, 3).T + self.data.geom_xpos[j]
            lower, upper = mesh.min(0), mesh.max(0)
            candidates = np.flatnonzero(np.all((lo <= upper) & (hi >= lower), axis=1))
            if not len(candidates):
                continue
            points = xyz[np.all((xyz >= lower) & (xyz <= upper), axis=1)]
            inside = int(np.sum(abs(igl.winding_number(mesh, tri, points)) > 0.5)) if len(points) else 0
            hits = cgal.intersect_other(xyz, self.faces[candidates], mesh, tri, detect_only=True)[0]
            if len(hits) or inside:
                self.events.append(
                    dict(
                        frame=tick,
                        mesh=name,
                        inside=inside,
                        face_pairs=int(len(np.unique(hits[:, 0]))) if len(hits) else 0,
                    )
                )
        self.frames += 1

    def summary(self):
        return dict(
            frames=self.frames,
            meshes=self.counts,
            events=self.events,
            enclosed_vertices=sum(e["inside"] for e in self.events),
            crossing_faces=sum(e["face_pairs"] for e in self.events),
        )
