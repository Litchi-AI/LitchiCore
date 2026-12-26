"""Frontend-neutral scene payloads used by demo adapters."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import trimesh

from .transforms import quat_to_mat3


@dataclass
class MeshInstance:
    """Named triangle mesh with a mutable ``xyzw`` world pose."""

    name: str
    mesh: trimesh.Trimesh
    pos: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float32))
    quat: np.ndarray = field(
        default_factory=lambda: np.asarray((0.0, 0.0, 0.0, 1.0), dtype=np.float32)
    )
    visible: bool = True

    @property
    def vertices_local(self) -> np.ndarray:
        return np.asarray(self.mesh.vertices, dtype=np.float32)

    @property
    def faces(self) -> np.ndarray:
        return np.asarray(self.mesh.faces, dtype=np.int32)

    def world_vertices(self) -> np.ndarray:
        rotation = quat_to_mat3(self.quat)
        return (self.vertices_local @ rotation.T + self.pos).astype(np.float32)


__all__ = ["MeshInstance"]
