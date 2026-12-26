"""Load the shared textured workcell board."""

from dataclasses import dataclass
from pathlib import Path
import numpy as np
from PIL import Image


@dataclass(frozen=True)
class BoardVisual:
    vertices: np.ndarray
    faces: np.ndarray
    normals: np.ndarray
    uvs: np.ndarray
    texture: np.ndarray


def load_board_visual(mesh_path: Path, texture_path: Path) -> BoardVisual:
    """Load the source USD board converted with face-varying UVs preserved."""

    with np.load(mesh_path, allow_pickle=False) as data:
        vertices = np.ascontiguousarray(data["vertices"], dtype=np.float32)
        faces = np.ascontiguousarray(data["faces"], dtype=np.int32)
        normals = np.ascontiguousarray(data["normals"], dtype=np.float32)
        uvs = np.ascontiguousarray(data["uvs"], dtype=np.float32)
    if vertices.ndim != 2 or vertices.shape[1] != 3:
        raise ValueError("source cutting-board vertices must have shape (N,3)")
    if faces.ndim != 2 or faces.shape[1] != 3:
        raise ValueError("source cutting-board faces must have shape (M,3)")
    if normals.shape != vertices.shape or uvs.shape != (len(vertices), 2):
        raise ValueError("source cutting-board normals/UVs do not match vertices")
    with Image.open(texture_path) as image:
        texture = np.asarray(image.convert("RGBA"), dtype=np.uint8).copy()
    return BoardVisual(vertices, faces, normals, uvs, texture)
