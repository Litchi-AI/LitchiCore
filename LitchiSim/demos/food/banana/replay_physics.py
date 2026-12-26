"""Identity-checked SI mesh replay on a derived Blender scene."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import numpy as np

from litchisim import blender as blender_api
from litchisim.blender.data import world_vertices

from .geometry import BananaPrepared
from .metric_scene import MetricScene
from .simulate_physics import BananaResult


def _digest(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for block in iter(lambda: file.read(1024*1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_replay(metric_scene: MetricScene, prepared: BananaPrepared,
                 result: BananaResult, *, output_dir: Path,
                 blender: Path) -> Path:
    metric_scene.verify_identity()
    result.validate()
    expected = prepared.prepared
    if (not np.array_equal(result.frames, expected.frames)
            or not np.allclose(result.times_s, expected.times, atol=1e-9, rtol=0)
            or result.provenance["metric_scene_sha256"] != metric_scene.metric_sha256
            or result.provenance["motion_sha256"] != expected.motion.fingerprint):
        raise ValueError("replay requires a complete result from this exact metric source and motion")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    scene_path = output_dir / "peel_physics_replay.blend"
    manifest_path = output_dir / "replay_qa.json"
    if scene_path.exists() or scene_path.with_suffix(".abc").exists() or manifest_path.exists():
        raise FileExistsError("replay output already exists; select a new run")
    updates = expected.mesh_updates()
    updates.set_vertices("body", positions=result.body_world_m,
                         vertex_ids=np.arange(6935))
    updates.set_vertices("peel_piece", positions=result.peel_world_m,
                         vertex_ids=np.arange(1495))
    blender_api.apply(metric_scene.path, binding=expected.motion.motion.binding,
                      motion=expected.motion, meshes=updates, output=scene_path,
                      blender=blender, timeout_s=3600)
    verify_replay(metric_scene, prepared, result, scene_path=scene_path,
                  blender=blender)
    return scene_path


def verify_replay(metric_scene: MetricScene, prepared: BananaPrepared,
                  result: BananaResult, *, scene_path: Path,
                  blender: Path) -> Path:
    """Check every sampled vertex after Blender evaluates an existing replay."""
    metric_scene.verify_identity()
    result.validate()
    expected = prepared.prepared
    scene_path = Path(scene_path)
    if not scene_path.is_file() or not scene_path.with_suffix(".abc").is_file():
        raise FileNotFoundError("replay .blend and .abc are required")
    if result.provenance["metric_scene_sha256"] != metric_scene.metric_sha256:
        raise ValueError("replay and result metric scene differ")
    manifest_path = scene_path.with_name("replay_qa.json")
    if manifest_path.exists():
        raise FileExistsError(manifest_path)
    samples = list(dict.fromkeys([-20, 160, 250, 354, int(expected.frames[-1])]))
    readback = blender_api.read(scene_path, frames=samples,
                                objects=("xiangjiaopi", "xiangjiaopi.001"),
                                geometry="evaluated", blender=blender)
    errors = {}
    for alias, object_name, arrays in (("body", "xiangjiaopi", result.body_world_m),
                                        ("peel_piece", "xiangjiaopi.001", result.peel_world_m)):
        track = readback.objects[object_name]
        if track.topology_sha256 != expected.meshes[alias].topology_sha256:
            raise ValueError(f"{alias}: Blender replay changed source vertex/face identity")
        errors[alias] = {}
        for j, frame in enumerate(samples):
            frame_index = expected.frames.index(frame)
            delta = world_vertices(track, j) - arrays[frame_index]
            error = float(np.linalg.norm(delta, axis=1).max())
            errors[alias][str(frame)] = error
            if error >= 1e-6:
                raise ValueError(f"{alias}: replay vertex error {error} m at frame {frame}")
    manifest_path.write_text(json.dumps({
        "source_sha256": metric_scene.metric_sha256,
        "replay_sha256": _digest(scene_path),
        "alembic_sha256": _digest(scene_path.with_suffix(".abc")),
        "source_frame_range": [int(expected.frames[0]), int(expected.frames[-1])],
        "source_order_vertex_counts": {"body": 6935, "peel_piece": 1495},
        "evaluated_readback_max_error_m": errors,
        "shape_key_policy": "original shape keys removed from replay targets before cache modifier",
        "units": "metres",
    }, indent=2), encoding="utf-8")
    return scene_path
