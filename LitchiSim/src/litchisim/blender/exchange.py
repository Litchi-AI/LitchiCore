"""Solver-neutral geometry, prescribed motion, and recorded-result conversion."""
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from .data import (MeshUpdates, ObjectTrack, SceneData, load_payload, save_payload,
                   scene_from_payload, scene_payload, validate_data, world_vertices)
from .motion import ResolvedMotion


def rigid_components(track: ObjectTrack) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return translations, rotation matrices, and positive constant local scale.

    Reject deforming meshes, shear, reflection, and varying scale. These tracks
    describe one-way kinematic boundaries, not dynamic robot force feedback.
    """
    linear = track.world_from_local[:, :3, :3]
    scales = np.linalg.norm(linear, axis=1)
    if np.any(scales <= 1e-12) or not np.allclose(scales, scales[0], rtol=1e-6, atol=1e-8):
        raise ValueError("anchor/collider scale must be positive and constant")
    rotations = linear / scales[:, None, :]
    if (not np.allclose(np.swapaxes(rotations, 1, 2) @ rotations, np.eye(3), atol=1e-6)
            or np.any(np.linalg.det(rotations) <= 0)):
        raise ValueError("anchor/collider transforms must not contain shear or reflection")
    if len(track.vertices) > 1 and not np.allclose(track.vertices, track.vertices[0], rtol=0, atol=1e-8):
        raise ValueError("deforming collision/anchor meshes require a different solver adapter")
    return track.world_from_local[:, :3, 3].copy(), rotations, scales[0].copy()


def rigid_poses(track: ObjectTrack) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Host-side convenience: positions, xyzw quaternions, and constant scale."""
    from scipy.spatial.transform import Rotation

    positions, rotations, scale = rigid_components(track)
    return positions, Rotation.from_matrix(rotations).as_quat(), scale


def world_space_surface(track: ObjectTrack, frame_count: int) -> ObjectTrack:
    """Bake evaluated collision samples into world-metre vertices, preserving IDs.

    This accepts non-rigid parent transforms and changing vertex positions. The
    original topology remains fixed; no correspondence is guessed or remeshed.
    """
    if track.object_type != "MESH" or track.geometry != "evaluated":
        raise ValueError("world-space collision surface requires an evaluated mesh")
    if frame_count < 1 or track.world_from_local.shape != (frame_count, 4, 4):
        raise ValueError("collision surface frame count does not match motion")
    positions = np.stack([world_vertices(track, index) for index in range(frame_count)])
    return replace(track, vertices=positions,
                   world_from_local=np.repeat(np.eye(4)[None], frame_count, axis=0))


@dataclass
class PreparedSimulation:
    """Per-mesh source identities and resolved boundaries, with no solver state."""

    motion: ResolvedMotion
    geometry: SceneData
    colliders: dict[str, ObjectTrack]
    vertex_sets: dict[str, dict[str, np.ndarray]]

    @property
    def frames(self):
        return self.geometry.frames

    @property
    def times(self):
        return self.geometry.times

    @property
    def meshes(self):
        return self.geometry.objects

    @property
    def recording_meta(self):
        """Pass these fields to a recorder, setting complete=True only on success."""
        return dict(complete=False, source_sha256=self.geometry.source_sha256,
                    binding_sha256=self.motion.motion.binding_sha256,
                    motion_sha256=self.motion.fingerprint, frames=list(self.frames),
                    topology_sha256={k: v.topology_sha256 for k, v in self.meshes.items()})

    def initial_vertices(self, name: str, *, space="world") -> np.ndarray:
        if space not in {"world", "local"}:
            raise ValueError("initial vertices require world/local space")
        track = self.meshes[name]
        return world_vertices(track, 0) if space == "world" else track.vertices[0].copy()

    def mesh_updates(self) -> MeshUpdates:
        self.validate()
        return MeshUpdates(self.geometry, self.motion.motion.binding_sha256, self.motion.fingerprint)

    def validate(self):
        self.motion.validate()
        validate_data(self.geometry)
        motion = self.motion.motion
        scale = motion.binding.meters_per_unit
        if scale is None or not np.isclose(scale, self.geometry.meters_per_unit):
            raise ValueError("simulation preparation requires an explicit meters_per_unit scale")
        if any(getattr(motion, key) != getattr(self.geometry, key)
               for key in ("frames", "source_sha256", "scene_frame_start", "fps")):
            raise ValueError("prepared geometry and motion disagree on source or timing")
        if not self.meshes or not self.meshes.keys() <= motion.binding.meshes.keys():
            raise ValueError("prepared geometry must contain selected bound meshes")
        if set(self.colliders) != set(motion.binding.colliders):
            raise ValueError("prepared colliders differ from binding")
        if self.colliders:
            validate_data(replace(self.geometry, objects=self.colliders))
        for alias, track in self.colliders.items():
            if motion.binding.colliders[alias].world_space:
                if track.geometry != "evaluated" or not np.allclose(
                        track.world_from_local, np.eye(4), rtol=0, atol=1e-9):
                    raise ValueError(f"{alias}: world-space collider must have identity transforms")
            else:
                rigid_components(track)
        if set(self.vertex_sets) != set(self.meshes):
            raise ValueError("vertex sets must be keyed by each selected mesh")
        for alias, selections in self.vertex_sets.items():
            for ids in selections.values():
                ids = np.asarray(ids)
                if (ids.ndim != 1 or ids.dtype.kind not in "iu" or len(np.unique(ids)) != len(ids)
                        or np.any(ids < 0) or np.any(ids >= self.meshes[alias].vertices.shape[1])):
                    raise ValueError(f"{alias}: invalid vertex selection")

    def to_payload(self):
        self.validate()
        return dict(kind="prepared_simulation", version=1, motion=self.motion.to_payload(),
                    geometry=scene_payload(self.geometry), vertex_sets=self.vertex_sets,
                    colliders={name: vars(track) for name, track in self.colliders.items()})

    @classmethod
    def from_payload(cls, value):
        if value.get("kind") != "prepared_simulation" or value.get("version") != 1:
            raise ValueError("unsupported prepared simulation payload")
        result = cls(ResolvedMotion.from_payload(value["motion"]), scene_from_payload(value["geometry"]),
                     {k: ObjectTrack(**v) for k, v in value["colliders"].items()}, value["vertex_sets"])
        result.validate()
        return result


def save_prepared(prepared: PreparedSimulation, path: Path) -> None:
    save_payload(prepared.to_payload(), path)


def load_prepared(path: Path) -> PreparedSimulation:
    return PreparedSimulation.from_payload(load_payload(path))


def recorded_meshes(recording: Path, template: SceneData, *, names: dict[str, str],
                    expected_meta: dict | None = None) -> SceneData:
    """Map existing RecorderFrontend world-space arrays to separate mesh tracks.

    The caller owns integration/substeps and must retain source vertex ordering.
    Provenance can detect declared mismatches, not a falsely labelled permutation.
    """
    from litchisim.render.cache import load

    cache = load(recording)
    if not cache.meta.get("complete"):
        raise ValueError("recording is incomplete")
    expected = {"source_sha256": template.source_sha256, **(expected_meta or {})}
    if any(cache.meta.get(key) != value for key, value in expected.items()):
        raise ValueError("recording source, binding, topology, or motion provenance does not match")
    if cache.n_frames != len(template.frames) or not np.allclose(cache.times, template.times, rtol=0, atol=1e-5):
        raise ValueError("recording timestamps do not match the source frames")
    if not names or not names.keys() <= template.objects.keys() or len(set(names.values())) != len(names):
        raise ValueError("recording mapping must select distinct meshes from the template")
    objects = {}
    for alias, name in names.items():
        vertex_slice = cache.deformable_vertex_slice(name)
        if vertex_slice is None:
            raise ValueError(f"recording does not contain the {name} mesh")
        objects[alias] = replace(template.objects[alias],
            vertices=cache.deformable_vertices[:, vertex_slice].copy(),
            world_from_local=np.repeat(np.eye(4)[None], cache.n_frames, axis=0))
    result = replace(template, objects=objects)
    validate_data(result)
    return result


def updates_from_recording(prepared: PreparedSimulation, recording: Path, *,
                           names: dict[str, str] | None = None) -> MeshUpdates:
    updates = prepared.mesh_updates()
    expected = {k: v for k, v in prepared.recording_meta.items() if k != "complete"}
    names = names if names is not None else {name: name for name in prepared.meshes}
    if set(names) != set(prepared.meshes):
        raise ValueError("recording must supply every selected mesh")
    result = recorded_meshes(recording, prepared.geometry, names=names, expected_meta=expected)
    for name, track in result.objects.items():
        updates.set_vertices(name, positions=track.vertices)
    return updates
