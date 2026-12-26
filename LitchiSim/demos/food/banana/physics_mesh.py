"""Geometry maps between a coarse peel shell and the original render mesh."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import subprocess

import numpy as np
import trimesh
from scipy.spatial import cKDTree


@dataclass(frozen=True)
class SurfaceMap:
    """Closest-point barycentric map from output points to one source surface."""

    face_ids: np.ndarray
    source_faces: np.ndarray
    barycentric: np.ndarray
    distance_m: np.ndarray

    def interpolate_scalar(self, values: np.ndarray) -> np.ndarray:
        data = np.asarray(values, dtype=np.float64)
        if data.ndim != 1:
            raise ValueError("mapped scalar values must be (V,)")
        return np.einsum("ni,ni->n", self.barycentric,
                         data[self.source_faces[self.face_ids]])

    def interpolate(self, vertices_m: np.ndarray) -> np.ndarray:
        vertices = np.asarray(vertices_m, dtype=np.float64)
        if vertices.ndim == 2 and vertices.shape[1] == 3:
            return np.einsum("ni,nij->nj", self.barycentric,
                             vertices[self.source_faces[self.face_ids]])
        if vertices.ndim == 3 and vertices.shape[2] == 3:
            return np.einsum("ni,tnij->tnj", self.barycentric,
                             vertices[:, self.source_faces[self.face_ids]])
        raise ValueError("mapped vertices must be (V, 3) or (T, V, 3)")

    def deform_points(self, points_rest_m: np.ndarray, vertices_rest_m: np.ndarray,
                      vertices_deformed_m: np.ndarray) -> np.ndarray:
        """Transport source detail with its triangle instead of dropping it.

        Absolute barycentric interpolation flattens source points onto the
        coarse cage, opening coincident peel boundaries even at rest. Preserve
        their rest offsets in the triangle's two tangent directions and unit
        normal. The normal offset rotates without scaling with membrane strain.
        """
        points = np.asarray(points_rest_m, dtype=np.float64)
        rest = np.asarray(vertices_rest_m, dtype=np.float64)
        deformed = np.asarray(vertices_deformed_m, dtype=np.float64)
        if (points.shape != (len(self.face_ids), 3) or rest.ndim != 2
                or rest.shape[1] != 3 or deformed.shape != rest.shape
                or not all(np.isfinite(x).all() for x in (points, rest, deformed))):
            raise ValueError("surface deformation needs finite matching rest/deformed points")

        def basis(vertices):
            triangles = vertices[self.source_faces[self.face_ids]]
            u = triangles[:, 1] - triangles[:, 0]
            v = triangles[:, 2] - triangles[:, 0]
            n = np.cross(u, v)
            length = np.linalg.norm(n, axis=1)
            if np.any(length <= 1e-14):
                raise ValueError("surface deformation cannot use collapsed triangles")
            return np.stack((u, v, n / length[:, None]), axis=2)

        rest_basis = basis(rest)
        residual = points - self.interpolate(rest)
        local = np.linalg.solve(rest_basis, residual[..., None])[..., 0]
        return self.interpolate(deformed) + np.einsum('nij,nj->ni', basis(deformed), local)


def nearest_surface_mapping(points_m: np.ndarray, vertices_m: np.ndarray,
                            faces: np.ndarray) -> SurfaceMap:
    """Find exact nearest triangle points without an optional spatial index."""
    points = np.asarray(points_m, dtype=np.float64)
    vertices = np.asarray(vertices_m, dtype=np.float64)
    triangles = np.asarray(faces, dtype=np.int32)
    if (points.ndim != 2 or points.shape[1] != 3 or len(points) == 0
            or vertices.ndim != 2 or vertices.shape[1] != 3 or len(vertices) == 0
            or triangles.ndim != 2 or triangles.shape[1] != 3 or len(triangles) == 0
            or triangles.min() < 0 or triangles.max() >= len(vertices)
            or not np.isfinite(points).all() or not np.isfinite(vertices).all()):
        raise ValueError("surface mapping requires finite 3D points and valid triangles")
    face_points = vertices[triangles]
    ab = face_points[:, 1]-face_points[:, 0]
    ac = face_points[:, 2]-face_points[:, 0]
    double_area = np.linalg.norm(np.cross(ab, ac), axis=1)
    if np.any(double_area <= 1e-12):
        raise ValueError("surface mapping cannot use degenerate triangles")

    selected = np.empty(len(points), dtype=np.int32)
    closest = np.empty_like(points)
    distance = np.empty(len(points), dtype=np.float64)
    for start in range(0, len(points), 32):
        chunk = points[start:start+32]
        expanded_faces = np.tile(face_points, (len(chunk), 1, 1))
        expanded_points = np.repeat(chunk, len(face_points), axis=0)
        projected = trimesh.triangles.closest_point(expanded_faces, expanded_points)
        projected = projected.reshape(len(chunk), len(face_points), 3)
        squared = np.sum((projected-chunk[:, None, :])**2, axis=2)
        indices = np.argmin(squared, axis=1)
        rows = np.arange(len(chunk))
        selected[start:start+len(chunk)] = indices
        closest[start:start+len(chunk)] = projected[rows, indices]
        distance[start:start+len(chunk)] = np.sqrt(squared[rows, indices])

    picked = face_points[selected]
    edge_u = picked[:, 1]-picked[:, 0]
    edge_v = picked[:, 2]-picked[:, 0]
    offset = closest-picked[:, 0]
    uu = np.einsum("ij,ij->i", edge_u, edge_u)
    uv = np.einsum("ij,ij->i", edge_u, edge_v)
    vv = np.einsum("ij,ij->i", edge_v, edge_v)
    pu = np.einsum("ij,ij->i", offset, edge_u)
    pv = np.einsum("ij,ij->i", offset, edge_v)
    denominator = uu*vv-uv*uv
    weight_u = (vv*pu-uv*pv)/denominator
    weight_v = (uu*pv-uv*pu)/denominator
    barycentric = np.column_stack((1-weight_u-weight_v, weight_u, weight_v))
    return SurfaceMap(selected, triangles.copy(), barycentric, distance)


@dataclass(frozen=True)
class PhysicsMesh:
    """Coarse fixed-topology shell with maps to the source-order render mesh."""

    vertices_world_m: np.ndarray
    faces: np.ndarray
    render_map: SurfaceMap
    coarse_to_source_map: SurfaceMap
    uv: np.ndarray
    longitudinal_s: np.ndarray
    nearest_source_ids: np.ndarray
    root_ids: np.ndarray
    tab_ids: np.ndarray
    min_double_area_m2: float

    @classmethod
    def from_arrays(cls, source_vertices_m: np.ndarray, source_faces: np.ndarray,
                    source_face_uv: np.ndarray, coarse_vertices_m: np.ndarray,
                    coarse_faces: np.ndarray, *, root_source_ids: np.ndarray,
                    tab_source_ids: np.ndarray) -> "PhysicsMesh":
        source = np.asarray(source_vertices_m, dtype=np.float64)
        source_tri = np.asarray(source_faces, dtype=np.int32)
        uv = np.asarray(source_face_uv, dtype=np.float64)
        coarse = np.asarray(coarse_vertices_m, dtype=np.float64)
        coarse_tri = np.asarray(coarse_faces, dtype=np.int32)
        roots = np.asarray(root_source_ids, dtype=np.int32)
        tabs = np.asarray(tab_source_ids, dtype=np.int32)
        if (uv.shape != (len(source_tri), 3, 2) or not np.isfinite(uv).all()
                or roots.ndim != 1 or tabs.ndim != 1 or len(roots) == 0
                or len(tabs) == 0 or roots.min() < 0 or tabs.min() < 0
                or roots.max() >= len(source) or tabs.max() >= len(source)):
            raise ValueError("coarse peel needs source-order UV triangles and root/tab IDs")
        render = nearest_surface_mapping(source, coarse, coarse_tri)
        reverse = nearest_surface_mapping(coarse, source, source_tri)
        if render.distance_m.max() > .0005 or reverse.distance_m.max() > .0003:
            raise ValueError("coarse peel differs from source by over 0.5/0.3 mm")
        triangles = coarse[coarse_tri]
        double_area = np.linalg.norm(np.cross(triangles[:, 1]-triangles[:, 0],
                                              triangles[:, 2]-triangles[:, 0]), axis=1)
        minimum = float(double_area.min())
        if minimum <= 1e-6:
            raise ValueError("coarse peel contains small bending faces")
        coarse_uv = np.einsum("ni,nij->nj", reverse.barycentric,
                              uv[reverse.face_ids])
        source_uv_sum = np.zeros((len(source), 2), dtype=np.float64)
        source_uv_count = np.zeros(len(source), dtype=np.int32)
        np.add.at(source_uv_sum, source_tri.ravel(), uv.reshape(-1, 2))
        np.add.at(source_uv_count, source_tri.ravel(), 1)
        if np.any(source_uv_count == 0):
            raise ValueError("source peel UV map omits vertices")
        source_uv = source_uv_sum/source_uv_count[:, None]
        root_u = float(source_uv[roots, 0].mean())
        tab_u = float(source_uv[tabs, 0].mean())
        if abs(tab_u-root_u) < 1e-4:
            raise ValueError("root and tab need distinct longitudinal UV coordinates")
        s = np.clip((coarse_uv[:, 0]-root_u)/(tab_u-root_u), 0., 1.)
        nearest = cKDTree(source).query(coarse)[1].astype(np.int32)
        coarse_roots = np.flatnonzero(np.isin(nearest, roots)).astype(np.int32)
        coarse_tabs = np.flatnonzero(np.isin(nearest, tabs)).astype(np.int32)
        if len(coarse_roots) < 3 or len(coarse_tabs) < 3:
            raise ValueError("coarse peel lost the root or tab boundary")
        return cls(coarse, coarse_tri, render, reverse, coarse_uv, s,
                   nearest, coarse_roots, coarse_tabs, minimum)


def export_coarse_physics_mesh(metric_scene: Path, blender: Path,
                               output_path: Path, *, ratio: float = .15) -> Path:
    """Run Blender decimation without modifying the reviewed metric scene."""
    scene = Path(metric_scene).resolve()
    executable = Path(blender).resolve()
    output = Path(output_path).resolve()
    if not scene.is_file() or not executable.is_file():
        raise FileNotFoundError("metric scene and Blender executable are required")
    if output.exists():
        raise FileExistsError(output)
    if not 0 < ratio < 1:
        raise ValueError("physics mesh decimation ratio must lie in (0, 1)")
    worker = Path(__file__).with_name("_physics_mesh_worker.py")
    subprocess.run([str(executable), "-b", str(scene), "-t", "4",
                    "--python-exit-code", "1", "--python", str(worker), "--",
                    str(output), str(ratio)], check=True)
    if not output.is_file():
        raise RuntimeError("Blender did not export the physics mesh")
    return output
