"""Validation helpers for the ``litchisim.ovrtx/v1`` and ``v2`` replay artifacts.

v2 adds per-frame albedo textures and is otherwise identical to v1.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import h5py
import numpy as np


SCHEMA_ID = "litchisim.ovrtx/v1"
SCHEMA_ID_V2 = "litchisim.ovrtx/v2"
SCHEMA_IDS = (SCHEMA_ID, SCHEMA_ID_V2)


def _bundle_file(root: Path, value: Any, label: str) -> Path:
    relative = Path(str(value))
    if not str(value) or relative.is_absolute():
        raise ValueError(f"OVRTX {label} must be a bundle-relative path")
    candidate = (root / relative).resolve()
    try:
        candidate.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"OVRTX {label} escapes the bundle: {relative}") from exc
    if not candidate.is_file():
        raise FileNotFoundError(f"OVRTX {label} does not exist: {candidate}")
    return candidate


def load_bundle(path: str | Path) -> tuple[dict[str, Any], Path]:
    """Load and validate an OVRTX bundle manifest.

    Args:
        path: Bundle directory or its ``manifest.json``.

    Returns:
        The manifest and resolved bundle directory.
    """

    candidate = Path(path).expanduser().resolve()
    manifest_path = candidate / "manifest.json" if candidate.is_dir() else candidate
    with manifest_path.open("r", encoding="utf-8") as stream:
        manifest = json.load(stream)
    base_dir = manifest_path.parent
    validate_bundle(manifest, base_dir)
    return manifest, base_dir


def validate_bundle(manifest: dict[str, Any], base_dir: str | Path) -> None:
    """Validate the manifest, referenced assets, and trajectory dimensions."""

    root = Path(base_dir).expanduser().resolve()
    schema = manifest.get("schema")
    if schema not in SCHEMA_IDS:
        raise ValueError(
            f"OVRTX bundle schema must be one of {SCHEMA_IDS}, got {schema!r}"
        )
    objects = manifest.get("objects")
    cameras = manifest.get("cameras")
    if not isinstance(objects, list) or not objects:
        raise ValueError("OVRTX bundle must declare at least one object")
    if not isinstance(cameras, list) or not cameras:
        raise ValueError("OVRTX bundle must declare at least one camera")
    object_names = [item.get("name") for item in objects]
    camera_names = [item.get("name") for item in cameras]
    if len(set(object_names)) != len(object_names) or any(not name for name in object_names):
        raise ValueError("OVRTX object names must be non-empty and unique")
    if len(set(camera_names)) != len(camera_names) or any(not name for name in camera_names):
        raise ValueError("OVRTX camera names must be non-empty and unique")
    if [item.get("index") for item in objects] != list(range(len(objects))):
        raise ValueError("OVRTX object indices must be contiguous and ordered")
    if [item.get("index") for item in cameras] != list(range(len(cameras))):
        raise ValueError("OVRTX camera indices must be contiguous and ordered")
    object_prim_names = [item.get("prim_name") for item in objects]
    camera_prim_names = [item.get("prim_name") for item in cameras]
    all_prim_names = object_prim_names + camera_prim_names
    if any(not name for name in all_prim_names):
        raise ValueError("OVRTX prim names must be non-empty")
    if len(set(all_prim_names)) != len(all_prim_names):
        raise ValueError("OVRTX object and camera prim names must be unique")
    if manifest.get("default_camera") not in camera_names:
        raise ValueError("OVRTX default_camera must name a declared camera")
    try:
        fps = float(manifest["fps"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("OVRTX manifest fps must be a positive number") from exc
    if fps <= 0.0:
        raise ValueError("OVRTX manifest fps must be a positive number")
    for item in objects:
        _bundle_file(root, item.get("asset", ""), "object asset")
        texture = item.get("texture")
        if texture is not None:
            _bundle_file(root, texture, "object texture")
        sequence = item.get("texture_sequence")
        if sequence is not None:
            if schema != SCHEMA_ID_V2:
                raise ValueError("OVRTX texture sequences require bundle v2")
            if not isinstance(sequence, list) or not sequence or sequence[0] != texture:
                raise ValueError(
                    f"OVRTX object {item['name']!r} texture_sequence must start "
                    "with its texture"
                )
            for path in sequence:
                _bundle_file(root, path, "object texture sequence")
    if schema == SCHEMA_ID_V2 and not any(
        item.get("texture_sequence") is not None for item in objects
    ):
        raise ValueError("OVRTX v2 bundles must declare a texture_sequence")
    for item in cameras:
        try:
            width = int(item["width"])
            height = int(item["height"])
            intrinsics = np.asarray(item["intrinsic_matrix"], dtype=np.float64)
            near, far = (float(value) for value in item["clipping_range_m"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"OVRTX camera {item.get('name')!r} is invalid") from exc
        if width <= 0 or height <= 0 or intrinsics.shape != (3, 3):
            raise ValueError(f"OVRTX camera {item['name']!r} calibration is invalid")
        if not np.isfinite(intrinsics).all() or near <= 0.0 or far <= near:
            raise ValueError(f"OVRTX camera {item['name']!r} calibration is invalid")
        if item.get("pose_convention") != "opengl":
            raise ValueError("OVRTX v1 camera pose convention must be 'opengl'")

    _bundle_file(root, manifest.get("inspection_scene", ""), "inspection scene")
    trajectory = _bundle_file(
        root,
        manifest.get("trajectory", ""),
        "trajectory",
    )
    with h5py.File(trajectory, "r") as data:
        required = (
            "time_s",
            "world_from_object_xyzw",
            "world_from_camera_xyzw",
            "object_names",
            "camera_names",
        )
        missing = [name for name in required if name not in data]
        if missing:
            raise ValueError(f"OVRTX trajectory is missing datasets: {missing}")
        frames = len(data["time_s"])
        if frames <= 0:
            raise ValueError("OVRTX trajectory contains no frames")
        times = np.asarray(data["time_s"][:], dtype=np.float64)
        if not np.isfinite(times).all() or np.any(np.diff(times) <= 0.0):
            raise ValueError("OVRTX trajectory timestamps must be finite and increasing")
        if data["world_from_object_xyzw"].shape != (frames, len(objects), 7):
            raise ValueError("world_from_object_xyzw shape does not match manifest")
        if data["world_from_camera_xyzw"].shape != (frames, len(cameras), 7):
            raise ValueError("world_from_camera_xyzw shape does not match manifest")
        if not np.isfinite(data["world_from_object_xyzw"][:]).all():
            raise ValueError("world_from_object_xyzw contains non-finite values")
        if not np.isfinite(data["world_from_camera_xyzw"][:]).all():
            raise ValueError("world_from_camera_xyzw contains non-finite values")
        if int(manifest.get("frames", -1)) != frames:
            raise ValueError("OVRTX manifest frame count does not match trajectory")
        if list(data["object_names"].asstr()[:]) != object_names:
            raise ValueError("OVRTX object order differs between manifest and trajectory")
        if list(data["camera_names"].asstr()[:]) != camera_names:
            raise ValueError("OVRTX camera order differs between manifest and trajectory")
        if schema != SCHEMA_ID_V2:
            return
        if "texture_index" not in data:
            raise ValueError("OVRTX v2 trajectory is missing texture_index")
        texture_index = np.asarray(data["texture_index"][:])
        if texture_index.shape != (frames, len(objects)) or texture_index.dtype.kind != "i":
            raise ValueError("texture_index must be an integer (frames, objects) array")
        for item, column in zip(objects, texture_index.T, strict=True):
            sequence = item.get("texture_sequence")
            if sequence is None:
                if np.any(column != -1):
                    raise ValueError(
                        f"OVRTX object {item['name']!r} has no texture_sequence; "
                        "its texture_index must be -1"
                    )
            elif column.min() < 0 or column.max() >= len(sequence):
                raise ValueError(
                    f"OVRTX object {item['name']!r} texture_index is out of range"
                )
