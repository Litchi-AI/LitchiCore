"""Small solver-side 3D snapshots for inspecting physics without Blender."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import trimesh

from .boundaries import BananaBoundaries
from .geometry import BananaPrepared
from .simulate_physics import BananaResult


def _mesh(vertices, faces, color):
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    mesh.visual.vertex_colors = color
    return mesh


def write_quicklook(result: BananaResult, prepared: BananaPrepared,
                    boundaries: BananaBoundaries, *, output_dir: Path,
                    frames: tuple[int, ...] = (-20, 0, 150, 186, 230, 260, 300, 354)) -> Path:
    """Export sampled world-metre GLBs with the peel, fruit, pads and supports."""
    result.validate()
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(output_dir)
    if any(frame not in result.frames for frame in frames):
        raise ValueError("quicklook frames must belong to the recorded run")
    output_dir.mkdir(parents=True)
    body_faces = prepared.prepared.meshes["body"].triangles
    peel_faces = prepared.prepared.meshes["peel_piece"].triangles
    records = []
    for frame in frames:
        index = int(np.flatnonzero(result.frames == frame)[0])
        scene = trimesh.Scene()
        scene.add_geometry(_mesh(result.body_world_m[index], body_faces,
                                 [238, 192, 76, 255]), node_name="banana_body")
        scene.add_geometry(_mesh(result.peel_world_m[index], peel_faces,
                                 [233, 91, 32, 255]), node_name="dynamic_peel")
        for alias in ("right_thumb_tip", "right_index_tip"):
            local, faces = boundaries.meshes[alias]
            position, quaternion = boundaries.pose_at(alias, float(result.times_s[index]))
            world = Rotation.from_quat(quaternion).apply(local) + position
            scene.add_geometry(_mesh(world, faces, [165, 173, 186, 255]),
                               node_name=alias)
        for alias in ("table", "plate"):
            box = boundaries.static_boxes[alias]
            transform = np.eye(4)
            transform[:3, :3] = Rotation.from_quat(box.quaternion_xyzw).as_matrix()
            transform[:3, 3] = box.position
            support = trimesh.creation.box(extents=2*np.asarray(box.half_extents),
                                           transform=transform)
            support.visual.vertex_colors = ([90, 103, 115, 255] if alias == "table"
                                            else [57, 136, 189, 255])
            scene.add_geometry(support, node_name=alias)
        filename = f"frame_{frame:+05d}.glb"
        (output_dir / filename).write_bytes(scene.export(file_type="glb"))
        records.append({"frame": frame, "time_s": float(result.times_s[index]),
                        "file": filename, "broken_area_m2": float(result.broken_area_m2[index]),
                        "grip_captured": bool(result.grip_captured[index]),
                        "grip_force_N": float(result.grip_force_N[index])})
    (output_dir / "manifest.json").write_text(json.dumps({
        "units": "metres", "geometry": "solver world positions; reviewed kinematic tips and supports",
        "samples": records,
    }, indent=2), encoding="utf-8")
    return output_dir
