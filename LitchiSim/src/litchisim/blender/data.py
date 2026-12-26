"""Blender-independent arrays in metres, with explicit source frame numbers."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
import json
import hashlib
from numbers import Integral
from pathlib import Path
from typing import Literal

import numpy as np

Frames = int | range | Sequence[int] | Literal["all", "complete"]


@dataclass
class ObjectTrack:
    """Local vertices (K,V,3), triangles (T,3), and world matrices (F,4,4).

    K is one for constant geometry, otherwise F. Vertex indices must retain
    their source meaning; a topology fingerprint cannot detect reordered values.
    """

    object_type: str
    geometry: Literal["base", "evaluated"]
    topology_sha256: str | None
    vertices: np.ndarray
    triangles: np.ndarray
    world_from_local: np.ndarray
    vertex_groups: dict[str, np.ndarray] = field(default_factory=dict)


@dataclass
class SceneData:
    source_sha256: str
    scene_frame_start: int
    frames: tuple[int, ...]
    fps: float
    meters_per_unit: float
    objects: dict[str, ObjectTrack]
    schema_version: int = 1

    @property
    def times(self) -> np.ndarray:
        """Seconds since the source scene's authored first frame."""
        return (np.asarray(self.frames, dtype=np.float64) - self.scene_frame_start) / self.fps


def normalize_frames(frames: Frames, frame_start: int, frame_end: int) -> tuple[int, ...]:
    """Resolve 'all' inclusively; Python ranges retain their exclusive stop."""
    if frame_start > frame_end:
        raise ValueError("frame_start must not exceed frame_end")
    if isinstance(frames, str):
        if frames != "all":
            raise ValueError("frames must be an integer, sequence, range, or 'all'")
        values = tuple(range(frame_start, frame_end + 1))
    elif isinstance(frames, Integral):
        values = (frames,)
    else:
        if not isinstance(frames, (Sequence, np.ndarray)):
            raise ValueError("frames must be an integer, sequence, range, or 'all'")
        values = tuple(frames)
    if not values or any(isinstance(f, (bool, np.bool_)) or not isinstance(f, Integral)
                         for f in values):
        raise ValueError("frames must contain at least one integer, excluding bool")
    values = tuple(int(f) for f in values)
    if any(a >= b for a, b in zip(values, values[1:])):
        raise ValueError("frames must be strictly increasing without duplicates")
    if values[0] < frame_start or values[-1] > frame_end:
        raise ValueError(f"frames must be within [{frame_start}, {frame_end}]")
    return values


def _is_digest(value: object) -> bool:
    return (isinstance(value, str) and len(value) == 64
            and all(c in "0123456789abcdefABCDEF" for c in value))


def validate_data(data: SceneData) -> None:
    """Reject malformed arrays before they reach Blender or a solver."""
    if not _is_digest(data.source_sha256):
        raise ValueError("source_sha256 must be a SHA-256 hex digest")
    if isinstance(data.scene_frame_start, bool) or not isinstance(data.scene_frame_start, Integral):
        raise ValueError("scene_frame_start must be an integer")
    if not data.frames:
        raise ValueError("data contains no frames")
    if data.schema_version not in (1, 2):
        raise ValueError("unsupported Blender data schema")
    lower = data.scene_frame_start if data.schema_version == 1 else min(data.frames)
    frames = normalize_frames(data.frames, lower, max(data.frames))
    if not np.isfinite(data.fps) or data.fps <= 0:
        raise ValueError("fps must be finite and positive")
    if not np.isfinite(data.meters_per_unit) or data.meters_per_unit <= 0:
        raise ValueError("meters_per_unit must be finite and positive")
    if not data.objects:
        raise ValueError("data contains no objects")
    for name, track in data.objects.items():
        if not isinstance(name, str) or not name:
            raise ValueError("object names must be nonempty strings")
        if track.geometry not in {"base", "evaluated"}:
            raise ValueError(f"{name}: unknown geometry source")
        v, t, m = track.vertices, track.triangles, track.world_from_local
        for values in (v, m):
            if not isinstance(values, np.ndarray) or values.dtype.kind not in "fi":
                raise ValueError(f"{name}: vertices and matrices must be numeric arrays")
            if not np.isfinite(values).all():
                raise ValueError(f"{name}: nonfinite coordinates")
        if v.ndim != 3 or v.shape[0] not in {1, len(frames)} or v.shape[2] != 3:
            raise ValueError(f"{name}: vertices must have shape (1 or F, V, 3)")
        if not isinstance(t, np.ndarray) or t.dtype.kind not in "iu" or t.ndim != 2 or t.shape[1] != 3:
            raise ValueError(f"{name}: triangles must be an integer array (T, 3)")
        if m.shape != (len(frames), 4, 4) or not np.allclose(m[:, 3], [0, 0, 0, 1]):
            raise ValueError(f"{name}: world_from_local must contain F affine 4x4 matrices")
        if np.any(np.abs(np.linalg.det(m[:, :3, :3])) < 1e-12):
            raise ValueError(f"{name}: singular world transform")
        count = v.shape[1]
        if track.object_type == "MESH":
            if count == 0 or len(t) == 0 or not _is_digest(track.topology_sha256):
                raise ValueError(f"{name}: mesh requires vertices, triangles, and topology digest")
            if t.min() < 0 or t.max() >= count:
                raise ValueError(f"{name}: triangle index out of bounds")
        elif v.shape != (1, 0, 3) or t.shape != (0, 3) or track.topology_sha256 is not None:
            raise ValueError(f"{name}: non-mesh objects must have empty geometry")
        if track.vertex_groups and track.geometry != "base":
            raise ValueError(f"{name}: vertex groups require base geometry")
        for group, weights in track.vertex_groups.items():
            if not isinstance(group, str) or not group:
                raise ValueError(f"{name}: invalid vertex group name")
            if (not isinstance(weights, np.ndarray) or weights.shape != (count,)
                    or weights.dtype.kind not in "fi" or not np.isfinite(weights).all()
                    or np.any((weights < 0) | (weights > 1))):
                raise ValueError(f"{name}/{group}: weights must be in [0, 1], shape (V,)")


def select_frames(data: SceneData, frames: Frames) -> SceneData:
    """Select existing samples only. 'all' selects all samples in this data."""
    validate_data(data)
    if isinstance(frames, str) and frames == "all":
        chosen = tuple(data.frames)
    else:
        chosen = normalize_frames(frames, data.frames[0], data.frames[-1])
    lookup = {frame: index for index, frame in enumerate(data.frames)}
    missing = set(chosen) - lookup.keys()
    if missing:
        raise ValueError(f"data has no samples for frames {sorted(missing)}")
    indices = [lookup[f] for f in chosen]
    objects = {
        name: replace(track, vertices=(track.vertices if len(track.vertices) == 1
                                      else track.vertices[indices]),
                      world_from_local=track.world_from_local[indices])
        for name, track in data.objects.items()
    }
    return replace(data, frames=chosen, objects=objects)


def world_vertices(track: ObjectTrack, frame_index: int) -> np.ndarray:
    """Apply one world transform, without changing the local vertex array."""
    matrix = track.world_from_local[frame_index]
    vertices = track.vertices[0 if len(track.vertices) == 1 else frame_index]
    return vertices @ matrix[:3, :3].T + matrix[:3, 3]


def save_data(data: SceneData, path: Path) -> None:
    """Write numeric NPZ arrays and JSON metadata; never overwrite a file."""
    validate_data(data)
    path = Path(path)
    meta = dict(schema_version=data.schema_version, source_sha256=data.source_sha256,
                scene_frame_start=int(data.scene_frame_start), frames=[int(f) for f in data.frames],
                fps=float(data.fps), meters_per_unit=float(data.meters_per_unit), objects=[])
    arrays = {}
    for index, (name, track) in enumerate(data.objects.items()):
        prefix = f"object_{index:03d}"
        meta["objects"].append(dict(name=name, object_type=track.object_type,
                                    geometry=track.geometry, topology_sha256=track.topology_sha256,
                                    vertex_groups=list(track.vertex_groups)))
        for field_name in ("vertices", "triangles", "world_from_local"):
            arrays[f"{prefix}_{field_name}"] = getattr(track, field_name)
        for group_index, weights in enumerate(track.vertex_groups.values()):
            arrays[f"{prefix}_group_{group_index:03d}"] = weights
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        np.savez_compressed(stream, meta=np.asarray(json.dumps(meta, ensure_ascii=False)), **arrays)


def load_data(path: Path) -> SceneData:
    """Load the public exchange format without pickle or live file handles."""
    with np.load(Path(path), allow_pickle=False) as archive:
        meta = json.loads(str(archive["meta"].item()))
        if meta.get("schema_version") not in (1, 2):
            raise ValueError(f"unsupported Blender data schema: {meta.get('schema_version')}")
        objects = {}
        for index, info in enumerate(meta["objects"]):
            prefix = f"object_{index:03d}"
            if info["name"] in objects:
                raise ValueError("duplicate object name in data")
            objects[info["name"]] = ObjectTrack(
                object_type=info["object_type"], geometry=info["geometry"],
                topology_sha256=info["topology_sha256"],
                vertices=archive[f"{prefix}_vertices"].copy(),
                triangles=archive[f"{prefix}_triangles"].copy(),
                world_from_local=archive[f"{prefix}_world_from_local"].copy(),
                vertex_groups={group: archive[f"{prefix}_group_{i:03d}"].copy()
                               for i, group in enumerate(info["vertex_groups"])},
            )
    data = SceneData(meta["source_sha256"], meta["scene_frame_start"], tuple(meta["frames"]),
                     meta["fps"], meta["meters_per_unit"], objects, meta["schema_version"])
    validate_data(data)
    return data


def save_payload(payload: dict, path: Path) -> None:
    """Private numeric transport for motion/exchange; JSON plus arrays, no pickle."""
    arrays = {}

    def encode(value):
        if isinstance(value, np.ndarray):
            if value.dtype.kind not in "fiub":
                raise ValueError("payload arrays must be numeric")
            index = len(arrays)
            arrays[f"array_{index}"] = value
            return {"__ndarray__": index}
        if isinstance(value, dict):
            return {key: encode(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [encode(item) for item in value]
        return value

    meta = json.dumps(encode(payload), ensure_ascii=False, allow_nan=False)
    with Path(path).open("xb") as stream:
        np.savez_compressed(stream, meta=np.asarray(meta), **arrays)


def load_payload(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as archive:
        def decode(value):
            if isinstance(value, dict):
                if set(value) == {"__ndarray__"} and type(value["__ndarray__"]) is int:
                    result = archive[f"array_{value['__ndarray__']}"].copy()
                    if result.dtype.kind not in "fiub":
                        raise ValueError("payload arrays must be numeric")
                    return result
                return {key: decode(item) for key, item in value.items()}
            if isinstance(value, list):
                return [decode(item) for item in value]
            return value
        return decode(json.loads(str(archive["meta"].item())))


def payload_digest(payload: dict) -> str:
    def encode(value):
        if isinstance(value, np.ndarray):
            return dict(shape=value.shape, dtype=value.dtype.str,
                        sha256=hashlib.sha256(value.tobytes()).hexdigest())
        raise TypeError(type(value).__name__)
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=encode,
                                     allow_nan=False).encode()).hexdigest()


def scene_payload(data: SceneData) -> dict:
    validate_data(data)
    return {**vars(data), "objects": {name: vars(track) for name, track in data.objects.items()}}


def scene_from_payload(value: dict) -> SceneData:
    data = SceneData(**{**value, "frames": tuple(value["frames"]),
                       "objects": {name: ObjectTrack(**track) for name, track in value["objects"].items()}})
    validate_data(data)
    return data


@dataclass
class MeshUpdates:
    """Named fixed-topology trajectories in the template's source vertex order.

    World/local positions use template.meters_per_unit's declared SI conversion.
    Optional vertex_ids must equal the original indices, not merely their count.
    All selected targets require samples; select a subset during preparation to
    intentionally update only that subset. Arrays are copied on assignment.
    """

    template: SceneData
    binding_sha256: str
    motion_sha256: str | None = None
    positions: dict[str, np.ndarray] = field(default_factory=dict)
    spaces: dict[str, str] = field(default_factory=dict)

    def set_vertices(self, name: str, *, positions, space="world", vertex_ids=None) -> None:
        if name not in self.template.objects or space not in {"world", "local"}:
            raise ValueError("vertices require a selected mesh and world/local space")
        count = self.template.objects[name].vertices.shape[1]
        array = np.asarray(positions)
        if (array.dtype.kind not in "fiu" or array.shape != (len(self.template.frames), count, 3)
                or not np.isfinite(array).all()):
            raise ValueError(f"{name}: expected finite positions (F={len(self.template.frames)}, V={count}, 3)")
        if vertex_ids is not None and not np.array_equal(vertex_ids, np.arange(count)):
            raise ValueError(f"{name}: vertex identity/order does not match the source")
        self.positions[name] = np.asarray(array, dtype=np.float64).copy()
        self.spaces[name] = space

    def validate(self) -> None:
        validate_data(self.template)
        if not _is_digest(self.binding_sha256) or (self.motion_sha256 is not None
                                                 and not _is_digest(self.motion_sha256)):
            raise ValueError("mesh updates require valid binding/motion fingerprints")
        if set(self.positions) != set(self.template.objects) or set(self.spaces) != set(self.positions):
            raise ValueError("mesh updates are incomplete: missing or unexpected selected targets")
        for name in list(self.positions):
            self.set_vertices(name, positions=self.positions[name], space=self.spaces[name])

    def to_payload(self) -> dict:
        self.validate()
        return dict(kind="mesh_updates", version=1, template=scene_payload(self.template),
                    binding_sha256=self.binding_sha256, motion_sha256=self.motion_sha256,
                    positions=self.positions, spaces=self.spaces)

    @classmethod
    def from_payload(cls, value: dict) -> MeshUpdates:
        if value.get("kind") != "mesh_updates" or value.get("version") != 1:
            raise ValueError("unsupported mesh updates payload")
        result = cls(scene_from_payload(value["template"]), value["binding_sha256"],
                     value["motion_sha256"], value["positions"], value["spaces"])
        result.validate()
        return result
