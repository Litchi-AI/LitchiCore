"""Load versioned NPZ simulation recordings for offline rendering."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


SCHEMA_VERSION = 2
LEGACY_SCHEMA_VERSION = 1


@dataclass
class Cache:
    path: Path
    times: np.ndarray             # (F,)
    pos: np.ndarray               # (F, E, 3)
    quat: np.ndarray              # (F, E, 4) xyzw
    particles: np.ndarray         # (F, N, 3); N may be 0
    lines: np.ndarray             # (F, S, P, 3); S may be 0
    deformable_vertices: np.ndarray  # (F, V, 3); V may be 0
    meta: dict[str, Any]

    @property
    def n_frames(self) -> int:
        return int(self.times.shape[0])

    @property
    def mesh_dir(self) -> Path:
        # `mesh_dir` in meta is just the directory name, sibling of the cache.
        name = str(self.meta.get("mesh_dir",
                                 self.path.stem + "_meshes"))
        return self.path.parent / name

    @property
    def mesh_names(self) -> list[str]:
        return list(self.meta.get("mesh_names", []))

    @property
    def mesh_visible(self) -> list[bool]:
        names = self.mesh_names
        v = self.meta.get("mesh_visible")
        if v is None:
            return [True] * len(names)
        return [bool(x) for x in v]

    @property
    def mesh_colors(self) -> list[tuple[float, float, float]]:
        """Per-mesh registration colors, with a legacy-cache fallback."""

        values = self.meta.get("mesh_colors")
        if values is None:
            return [(0.72, 0.74, 0.78)] * len(self.mesh_names)
        if len(values) != len(self.mesh_names):
            raise ValueError("mesh_colors must be parallel to mesh_names")
        return [tuple(float(channel) for channel in value[:3]) for value in values]

    @property
    def particle_names(self) -> list[str]:
        return list(self.meta.get("particle_names", []))

    @property
    def line_names(self) -> list[str]:
        return list(self.meta.get("line_names", []))

    @property
    def deformable_mesh_names(self) -> list[str]:
        return list(self.meta.get("deformable_mesh_names", []))

    def deformable_vertex_slice(self, name: str) -> slice | None:
        names = self.deformable_mesh_names
        if name not in names:
            return None
        offsets = self.meta.get("deformable_mesh_offsets", [])
        if len(offsets) != len(names) + 1:
            raise ValueError(
                "deformable_mesh_offsets must have one more entry than names"
            )
        index = names.index(name)
        return slice(int(offsets[index]), int(offsets[index + 1]))

    def particle_radius(self, name: str, default: float = 0.005) -> float:
        return float(self.meta.get("particle_radii", {}).get(name, default))

    def line_radius(self, name: str, default: float = 0.001) -> float:
        return float(self.meta.get("line_radii", {}).get(name, default))


def load(path: str | Path) -> Cache:
    p = Path(path)
    # Recorder caches contain numeric arrays and JSON strings, never Python objects.
    d = np.load(p, allow_pickle=False)
    meta = json.loads(str(d["meta"]))
    sv = int(meta.get("schema_version",
                      int(d["schema_version"]) if "schema_version" in d.files else 0))
    if sv not in {LEGACY_SCHEMA_VERSION, SCHEMA_VERSION}:
        raise ValueError(
            f"cache schema_version={sv} but render layer supports "
            f"{LEGACY_SCHEMA_VERSION} or {SCHEMA_VERSION}: {p}"
        )
    quaternion_order = meta.get(
        "quaternion_order",
        "wxyz" if sv == LEGACY_SCHEMA_VERSION else "xyzw",
    )
    expected_order = "wxyz" if sv == LEGACY_SCHEMA_VERSION else "xyzw"
    if quaternion_order != expected_order:
        raise ValueError(
            f"cache schema_version={sv} requires quaternion_order="
            f"{expected_order!r}, got {quaternion_order!r}: {p}"
        )
    quat = np.asarray(d["quat"], dtype=np.float32)
    if sv == LEGACY_SCHEMA_VERSION:
        quat = quat[..., [1, 2, 3, 0]]
        meta = dict(meta)
        meta["source_schema_version"] = LEGACY_SCHEMA_VERSION
        meta["schema_version"] = SCHEMA_VERSION
        meta["quaternion_order"] = "xyzw"
    return Cache(
        path=p,
        times=np.asarray(d["times"], dtype=np.float32),
        pos=np.asarray(d["pos"], dtype=np.float32),
        quat=quat,
        particles=np.asarray(d["particles"], dtype=np.float32),
        lines=np.asarray(d["lines"], dtype=np.float32),
        deformable_vertices=(
            np.asarray(d["deformable_vertices"], dtype=np.float32)
            if "deformable_vertices" in d.files
            else np.zeros((len(d["times"]), 0, 3), dtype=np.float32)
        ),
        meta=meta,
    )
