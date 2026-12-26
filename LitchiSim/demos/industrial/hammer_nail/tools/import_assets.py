#!/usr/bin/env python3
"""Normalize source hammer and nail assets for the ``hammer_nail`` demo.

The runtime deliberately does not depend on an FBX or glTF SDK. This importer
uses trimesh for measured GLB hammers and LitchiSim's minimal binary-FBX reader
for legacy assets. It writes compact NumPy meshes consumed by the scene.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image
import trimesh

from litchisim.assets.binary_fbx import load_visual_meshes


def _save_npz(path: Path, mesh: trimesh.Trimesh) -> None:
    texcoords = getattr(mesh.visual, "uv", None)
    arrays = {
        "vertices": np.ascontiguousarray(mesh.vertices, dtype=np.float32),
        "faces": np.ascontiguousarray(mesh.faces, dtype=np.int32),
        "normals": np.ascontiguousarray(mesh.vertex_normals, dtype=np.float32),
    }
    if texcoords is not None:
        arrays["uvs"] = np.ascontiguousarray(texcoords, dtype=np.float32)
    vertex_colors = getattr(mesh.visual, "vertex_colors", None)
    if vertex_colors is not None and len(vertex_colors) == len(mesh.vertices):
        arrays["vertex_colors"] = np.ascontiguousarray(
            vertex_colors, dtype=np.uint8
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)


def normalize_hammer(meshes: list[tuple[str, trimesh.Trimesh]], length_m: float) -> trimesh.Trimesh:
    combined = trimesh.util.concatenate([mesh for _name, mesh in meshes])
    vertices = np.asarray(combined.vertices, dtype=np.float64)
    source_min = vertices.min(axis=0)
    source_max = vertices.max(axis=0)
    scale = float(length_m) / float(source_max[1] - source_min[1])
    # Source: +Y follows the handle from butt to head. Demo local: +Z does.
    normalized = np.column_stack(
        (
            vertices[:, 0] - 0.5 * (source_min[0] + source_max[0]),
            vertices[:, 2] - 0.5 * (source_min[2] + source_max[2]),
            vertices[:, 1] - source_min[1],
        )
    ) * scale
    combined.vertices = normalized
    return combined


def load_measured_hammer_glb(path: Path) -> trimesh.Trimesh:
    """Load a metre-scale GLB and convert it to the demo's tool convention.

    The measured asset uses +Z from the head toward the handle butt. The demo
    uses local Z=0 at the butt and +Z toward the head, while local -X denotes
    the broad striking face. The GLB already uses -X for that face, so only Z
    is reversed and no dimensional scaling is applied.
    """

    scene = trimesh.load(path, force="scene", process=False)
    if not isinstance(scene, trimesh.Scene) or not scene.geometry:
        raise ValueError(f"measured hammer GLB has no mesh geometry: {path}")
    parts: list[trimesh.Trimesh] = []
    for node_name in scene.graph.nodes_geometry:
        transform, geometry_name = scene.graph[node_name]
        part = scene.geometry[geometry_name].copy()
        part.apply_transform(transform)
        material = getattr(part.visual, "material", None)
        color = getattr(material, "baseColorFactor", None)
        if color is None:
            color = np.asarray((180, 180, 180, 255), dtype=np.uint8)
        color = np.asarray(color)
        if color.dtype.kind == "f":
            color = np.rint(np.clip(color, 0.0, 1.0) * 255.0)
        color = np.asarray(color, dtype=np.uint8).reshape(-1)
        if len(color) == 3:
            color = np.r_[color, np.uint8(255)]
        part.visual = trimesh.visual.ColorVisuals(
            mesh=part,
            vertex_colors=np.tile(color[:4], (len(part.vertices), 1)),
        )
        parts.append(part)
    combined = trimesh.util.concatenate(parts)
    vertices = np.asarray(combined.vertices, dtype=np.float64).copy()
    maximum_z = float(vertices[:, 2].max())
    vertices[:, 2] = maximum_z - vertices[:, 2]
    combined.vertices = vertices
    # A single-axis reflection reverses handedness; restore outward winding.
    combined.faces = np.asarray(combined.faces)[:, ::-1]
    return combined


def normalize_nail(mesh: trimesh.Trimesh, length_m: float) -> trimesh.Trimesh:
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    extents = np.ptp(vertices, axis=0)
    long_axis = int(np.argmax(extents))
    if long_axis != 1:
        raise ValueError(f"expected transformed nail along Y, got extents {extents}")
    scale = float(length_m) / float(extents[long_axis])
    low = vertices.min(axis=0)
    high = vertices.max(axis=0)
    # Negative source Y is the point, positive source Y is the broad head.
    normalized = np.column_stack(
        (
            vertices[:, 0] - 0.5 * (low[0] + high[0]),
            vertices[:, 2] - 0.5 * (low[2] + high[2]),
            vertices[:, 1] - low[1],
        )
    ) * scale
    mesh.vertices = normalized
    return mesh


def main() -> None:
    parser = argparse.ArgumentParser()
    hammer_source = parser.add_mutually_exclusive_group(required=True)
    hammer_source.add_argument("--hammer-fbx", type=Path)
    hammer_source.add_argument("--hammer-glb", type=Path)
    parser.add_argument("--nail-fbx", type=Path)
    parser.add_argument("--hammer-basecolor", type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--hammer-length", type=float, default=0.30)
    parser.add_argument("--nail-length", type=float, default=0.055)
    parser.add_argument("--texture-size", type=int, default=1024)
    args = parser.parse_args()

    if args.hammer_glb is not None:
        hammer = load_measured_hammer_glb(args.hammer_glb)
    else:
        assert args.hammer_fbx is not None
        hammer = normalize_hammer(
            load_visual_meshes(args.hammer_fbx), args.hammer_length
        )
    _save_npz(args.output_dir / "hammer_visual.npz", hammer)

    if args.nail_fbx is not None:
        nail_meshes = load_visual_meshes(args.nail_fbx)
        if len(nail_meshes) != 1:
            raise ValueError(f"expected one nail mesh, found {len(nail_meshes)}")
        nail = normalize_nail(nail_meshes[0][1], args.nail_length)
        _save_npz(args.output_dir / "nail_visual.npz", nail)

    if args.hammer_basecolor is not None:
        with Image.open(args.hammer_basecolor) as image:
            texture = image.convert("RGBA")
            texture.thumbnail(
                (args.texture_size, args.texture_size), Image.Resampling.LANCZOS
            )
            texture.save(args.output_dir / "hammer_basecolor.png", optimize=True)

    print(
        f"hammer: {len(hammer.vertices)} vertices, {len(hammer.faces)} faces, "
        f"extents={np.round(hammer.extents, 5)}"
    )
    if args.nail_fbx is not None:
        print(
            f"nail: {len(nail.vertices)} vertices, {len(nail.faces)} faces, "
            f"extents={np.round(nail.extents, 5)}"
        )


if __name__ == "__main__":
    main()
