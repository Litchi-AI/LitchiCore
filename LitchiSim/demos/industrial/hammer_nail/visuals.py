"""Geometry follows the native bodies, including the physical jaw inserts."""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
import trimesh


@dataclass(frozen=True)
class _VisualMesh:
    vertices: np.ndarray
    faces: np.ndarray
    normals: np.ndarray
    uvs: np.ndarray | None = None
    texture: np.ndarray | None = None
    vertex_colors: np.ndarray | None = None


def _resolve(path: str | Path, config_path: Path | None) -> Path:
    candidate = Path(path).expanduser()
    if candidate.is_absolute():
        return candidate.resolve()
    roots = [Path.cwd()]
    if config_path is not None:
        roots.insert(0, config_path.resolve().parent)
    for root in roots:
        resolved = (root / candidate).resolve()
        if resolved.exists():
            return resolved
    return (Path.cwd() / candidate).resolve()


def _load_npz_mesh(path: Path, texture_path: Path | None = None) -> _VisualMesh:
    with np.load(path, allow_pickle=False) as data:
        vertices = np.ascontiguousarray(data["vertices"], dtype=np.float32)
        faces = np.ascontiguousarray(data["faces"], dtype=np.int32)
        normals = np.ascontiguousarray(data["normals"], dtype=np.float32)
        uvs = (
            np.ascontiguousarray(data["uvs"], dtype=np.float32)
            if "uvs" in data.files
            else None
        )
        vertex_colors = (
            np.ascontiguousarray(data["vertex_colors"], dtype=np.uint8)
            if "vertex_colors" in data.files
            else None
        )
    texture = None
    if texture_path is not None:
        with Image.open(texture_path) as image:
            texture = np.asarray(image.convert("RGBA"), dtype=np.uint8).copy()
    return _VisualMesh(vertices, faces, normals, uvs, texture, vertex_colors)


def _pine_plank(size: np.ndarray, texture_path: Path) -> _VisualMesh:
    """Map the planed-pine stock along the length of the contact solid."""
    plank = trimesh.creation.box(extents=size)
    # Face corners need separate UVs and hard normals on a sawn edge.
    points = np.asarray(plank.triangles).reshape(-1, 3)
    normals = np.repeat(plank.face_normals, 3, axis=0)
    x, y, z = (points / size + .5).T
    u = np.where(abs(normals[:, 0]) > .5, .22 + .075 * z, .18 + .54 * x)
    v = np.where(abs(normals[:, 1]) > .5, .065 + .07 * z, .046 + .88 * y)
    with Image.open(texture_path) as image:
        texture = np.array(image.convert("RGBA"), dtype=np.uint8)
    return _VisualMesh(
        points.astype(np.float32),
        np.arange(len(points), dtype=np.int32).reshape(-1, 3),
        normals.astype(np.float32),
        np.column_stack((u, v)).astype(np.float32),
        texture,
    )


class Visuals:
    def __init__(self, scene, assets, parts):
        self.scene, self.assets, self.parts = scene, assets, parts
        self.m, self.d = scene.m, scene.d
        self.bodies = {}
        self.boxes = {}

    def register(self, fe):
        for name, body, vertices, faces, colors in self.parts:
            fe.add_mesh(name, vertices, faces, solid=True, color=(1., 1., 1.), vertex_colors=colors)
            self.bodies[name] = self.m.body(body).id
        for tool in ("hammer", "nail"):
            name = "tools/" + tool
            mesh = _load_npz_mesh(Path(self.assets[tool + "_visual"]))
            fe.add_mesh(name, mesh.vertices, mesh.faces, solid=True, normals=mesh.normals,
                        vertex_colors=mesh.vertex_colors,
                        color=(1., 1., 1.) if tool == "hammer" else (.4, .43, .47))
            self.bodies[name] = self.m.body(tool).id

        for tag in ("bench", "heel_rest", "face_rest", "pine",
                    "leftpad", "leftupper", "leftlower", "rightpad", "rightupper", "rightlower"):
            name = "table_support" if tag == "bench" else tag
            idx = self.m.geom(tag).id
            size = 2*self.m.geom_size[idx]
            if tag == "pine":
                mesh = _pine_plank(size, Path(self.assets["timber_texture"]))
                fe.add_mesh(name, mesh.vertices, mesh.faces, solid=True, normals=mesh.normals,
                            texcoords=mesh.uvs, albedo_texture=mesh.texture, color=(1., 1., 1.))
            else:
                mesh = trimesh.creation.box(extents=size)
                color = (.145, .175, .195) if tag == "bench" else (
                    (.04, .145, .204) if "rest" in tag else (.065, .085, .098))
                fe.add_mesh(name, mesh.vertices, mesh.faces, solid=True, color=color)
            self.boxes[name] = idx

    def snapshot(self, fe):
        for name, idx in self.bodies.items():
            fe.update_pose(name, self.d.xpos[idx].copy(), self.d.xquat[idx, [1, 2, 3, 0]])
        for name, idx in self.boxes.items():
            q = Rotation.from_matrix(self.d.geom_xmat[idx].reshape(3, 3)).as_quat()
            fe.update_pose(name, self.d.geom_xpos[idx].copy(), q)
