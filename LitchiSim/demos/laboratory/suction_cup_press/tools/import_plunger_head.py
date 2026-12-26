#!/usr/bin/env python3
"""Split and normalize the owner-provided plunger FBX into task assets.

The source model uses +Y from the rubber lip toward the wooden handle.  The
runtime asset keeps that convention, places the lip centre at the local
origin, and scales the maximum head diameter to metres.  The rubber head and
wooden handle stay separate so only the head enters the deformable solver.
Detailed NPZ files are used for rendering; convex OBJs are emitted for rigid
collision.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import trimesh

from litchisim.assets.binary_fbx import load_visual_meshes


def crop_plunger_head(
    mesh: trimesh.Trimesh,
    *,
    crop_y: float,
    diameter_m: float,
    neck_length_m: float,
) -> trimesh.Trimesh:
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int32)
    centroids_y = vertices[faces, 1].mean(axis=1)
    kept_faces = faces[centroids_y <= float(crop_y)]
    if len(kept_faces) < 4:
        raise ValueError("plunger-head crop retained too few triangles")

    used = np.unique(kept_faces.reshape(-1))
    remap = np.full(len(vertices), -1, dtype=np.int32)
    remap[used] = np.arange(len(used), dtype=np.int32)
    cropped_vertices = vertices[used]
    cropped_faces = remap[kept_faces]

    low = cropped_vertices.min(axis=0)
    high = cropped_vertices.max(axis=0)
    source_diameter = max(high[0] - low[0], high[2] - low[2])
    if source_diameter <= 0.0:
        raise ValueError("plunger head has no measurable diameter")
    scale = float(diameter_m) / float(source_diameter)
    normalized = cropped_vertices.copy()
    normalized[:, 0] -= 0.5 * (low[0] + high[0])
    normalized[:, 1] -= low[1]
    normalized[:, 2] -= 0.5 * (low[2] + high[2])
    normalized *= scale

    result = trimesh.Trimesh(
        vertices=normalized,
        faces=cropped_faces,
        process=False,
    )
    source_uv = getattr(mesh.visual, "uv", None)
    if source_uv is not None and len(source_uv) == len(vertices):
        result.visual = trimesh.visual.texture.TextureVisuals(
            uv=np.ascontiguousarray(source_uv[used], dtype=np.float32)
        )
    # The source uses one UV vertex per triangle and only a few long triangles
    # where the rubber dome narrows into its socket. Weld the duplicated
    # positions for continuous shading, then lengthen that already-connected
    # neck so the hand can pinch it without putting fingers through the wall.
    result.merge_vertices(
        merge_tex=True,
        merge_norm=True,
        digits_vertex=7,
    )
    neck_start = 0.034
    neck_radius_limit = 0.016
    vertices = np.asarray(result.vertices, dtype=np.float64).copy()
    radius = np.linalg.norm(vertices[:, (0, 2)], axis=1)
    neck = (vertices[:, 1] >= neck_start) & (radius <= neck_radius_limit)
    source_top = float(vertices[neck, 1].max())
    if source_top <= neck_start or neck_length_m <= source_top:
        raise ValueError(
            "neck_length_m must extend the connected source neck beyond "
            f"{source_top:.6f}m"
        )
    amount = np.clip(
        (vertices[neck, 1] - neck_start) / (source_top - neck_start),
        0.0,
        1.0,
    )
    vertices[neck, 1] += amount * (float(neck_length_m) - source_top)
    result.vertices = vertices
    return result


def extract_plunger_handle(
    mesh: trimesh.Trimesh,
    *,
    crop_y: float,
    diameter_m: float,
    neck_length_m: float,
) -> trimesh.Trimesh:
    """Return the source handle in the exact local frame used by the head."""

    source_vertices = np.asarray(mesh.vertices, dtype=np.float64)
    source_faces = np.asarray(mesh.faces, dtype=np.int32)
    centroids_y = source_vertices[source_faces, 1].mean(axis=1)
    head_faces = source_faces[centroids_y <= float(crop_y)]
    head_vertices = source_vertices[np.unique(head_faces.reshape(-1))]
    low = head_vertices.min(axis=0)
    high = head_vertices.max(axis=0)
    source_diameter = max(high[0] - low[0], high[2] - low[2])
    if source_diameter <= 0.0:
        raise ValueError("plunger head has no measurable diameter")
    scale = float(diameter_m) / float(source_diameter)

    connected = mesh.copy()
    connected.merge_vertices(
        merge_tex=True,
        merge_norm=True,
        digits_vertex=7,
    )
    components = connected.split(only_watertight=False)
    if len(components) < 2:
        raise ValueError("expected separate rubber-head and wooden-handle components")
    handle = max(components, key=lambda part: float(part.bounds[1, 1]))
    if float(handle.bounds[1, 1]) <= float(crop_y):
        raise ValueError("could not identify the plunger handle component")

    vertices = np.asarray(handle.vertices, dtype=np.float64).copy()
    vertices[:, 0] -= 0.5 * (low[0] + high[0])
    vertices[:, 1] -= low[1]
    vertices[:, 2] -= 0.5 * (low[2] + high[2])
    vertices *= scale
    # The deformable head's connected neck is lengthened to neck_length_m.
    # Butt the original wooden handle against that endpoint rather than
    # leaving the source's small overlapping/disconnected gap.
    vertices[:, 1] += float(neck_length_m) - float(vertices[:, 1].min())
    handle.vertices = vertices
    return handle


def save_visual(
    path: Path,
    mesh: trimesh.Trimesh,
    *,
    color_rgba: tuple[int, int, int, int],
) -> None:
    arrays: dict[str, np.ndarray] = {
        "vertices": np.ascontiguousarray(mesh.vertices, dtype=np.float32),
        "faces": np.ascontiguousarray(mesh.faces, dtype=np.int32),
        "normals": np.ascontiguousarray(mesh.vertex_normals, dtype=np.float32),
        # Temporary authored color. The source archive references bitmap files
        # that are not present in the ZIP.
        "vertex_colors": np.tile(
            np.asarray(color_rgba, dtype=np.uint8),
            (len(mesh.vertices), 1),
        ),
    }
    uvs = getattr(mesh.visual, "uv", None)
    if uvs is not None and len(uvs) == len(mesh.vertices):
        arrays["uvs"] = np.ascontiguousarray(uvs, dtype=np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fbx", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--crop-y", type=float, default=9.0)
    parser.add_argument("--diameter", type=float, default=0.10)
    parser.add_argument("--neck-length", type=float, default=0.070)
    args = parser.parse_args()

    meshes = load_visual_meshes(args.fbx.expanduser().resolve())
    if len(meshes) != 1:
        raise ValueError(f"expected one plunger mesh, found {len(meshes)}")
    head = crop_plunger_head(
        meshes[0][1],
        crop_y=args.crop_y,
        diameter_m=args.diameter,
        neck_length_m=args.neck_length,
    )
    handle = extract_plunger_handle(
        meshes[0][1],
        crop_y=args.crop_y,
        diameter_m=args.diameter,
        neck_length_m=args.neck_length,
    )
    output = args.output_dir.expanduser().resolve()
    save_visual(
        output / "plunger_head_visual.npz",
        head,
        color_rgba=(174, 35, 28, 255),
    )
    save_visual(
        output / "plunger_handle_visual.npz",
        handle,
        color_rgba=(128, 77, 45, 255),
    )

    head_collision = head.convex_hull
    handle_collision = handle.convex_hull
    head_collision.export(output / "plunger_head_collision.obj")
    handle_collision.export(output / "plunger_handle_collision.obj")
    full_collision = trimesh.Scene()
    full_collision.add_geometry(head_collision, geom_name="rubber_head")
    full_collision.add_geometry(handle_collision, geom_name="wooden_handle")
    full_collision.export(output / "plunger_collision.obj")
    print(
        f"plunger head: {len(head.vertices)} vertices, {len(head.faces)} faces, "
        f"extents={np.round(head.extents, 6)}"
    )
    print(
        f"plunger handle: {len(handle.vertices)} vertices, "
        f"{len(handle.faces)} faces, extents={np.round(handle.extents, 6)}"
    )
    print(
        f"collision hulls: head={len(head_collision.vertices)} vertices, "
        f"handle={len(handle_collision.vertices)} vertices"
    )


if __name__ == "__main__":
    main()
