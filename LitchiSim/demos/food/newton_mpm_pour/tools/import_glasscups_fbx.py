#!/usr/bin/env python3
"""Prepare a glass asset for the ``newton_mpm_pour`` demo.

The reusable binary-FBX reader lives in :mod:`litchisim.assets.binary_fbx`;
this module owns only the glass selection and normalization policy.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import trimesh

from litchisim.assets.binary_fbx import load_meshes


def normalize_z_up(mesh: trimesh.Trimesh, height: float) -> trimesh.Trimesh:
    result = mesh.copy()
    extents = np.asarray(result.extents)
    # The 3ds Max pack is Z-up. Refuse a surprising layout instead of silently
    # exporting a cup on its side if a different asset is supplied later.
    if int(np.argmax(extents)) != 2:
        raise ValueError(f"expected a Z-up cup, got mesh extents {extents}")
    scale = float(height) / float(extents[2])
    vertices = np.asarray(result.vertices, dtype=np.float64) * scale
    center_xy = 0.5 * (vertices[:, :2].min(axis=0) + vertices[:, :2].max(axis=0))
    vertices[:, :2] -= center_xy
    vertices[:, 2] -= vertices[:, 2].min()
    result.vertices = vertices
    result.remove_unreferenced_vertices()
    result.fix_normals()
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--mesh")
    parser.add_argument("--height", type=float, default=0.14)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    meshes = load_meshes(args.source)
    if args.list:
        for name, mesh in meshes:
            print(
                f"{name:24s} vertices={len(mesh.vertices):5d} "
                f"triangles={len(mesh.faces):5d} extents={np.round(mesh.extents, 3)} "
                f"watertight={mesh.is_watertight}"
            )
    if args.mesh:
        candidates = {name.lower(): mesh for name, mesh in meshes}
        key = args.mesh.lower()
        if key not in candidates:
            raise KeyError(f"mesh {args.mesh!r} not found; choices={list(candidates)}")
        if args.output is None:
            parser.error("--output is required with --mesh")
        output_mesh = normalize_z_up(candidates[key], args.height)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        output_mesh.export(args.output)
        print(
            f"wrote {args.output}: vertices={len(output_mesh.vertices)}, "
            f"triangles={len(output_mesh.faces)}, extents={output_mesh.extents}"
        )


if __name__ == "__main__":
    main()
