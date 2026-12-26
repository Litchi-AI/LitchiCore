"""Named sampled motion and validated edits; setters never launch Blender."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path

import numpy as np

from .binding import SceneBinding
from .data import _is_digest, load_payload, normalize_frames, save_payload, payload_digest


def numeric(value, shape, label):
    array = np.asarray(value)
    if array.dtype.kind not in "fiu" or array.shape != shape or not np.isfinite(array).all():
        raise ValueError(f"{label} must be finite numeric data with shape {shape}")
    return np.asarray(array, dtype=np.float64).copy()


def pose_values(positions, quaternions, count):
    positions = numeric(positions, (count, 3), "positions")
    if quaternions is None:
        return positions, None
    quaternions = numeric(quaternions, (count, 4), "xyzw quaternions")
    if not np.allclose(np.linalg.norm(quaternions, axis=1), 1., atol=1e-6, rtol=0):
        raise ValueError("xyzw quaternions must have unit norm")
    return positions, quaternions


@dataclass
class MotionData:
    binding: SceneBinding
    source_sha256: str
    scene_frame_start: int
    frames: tuple[int, ...]
    fps: float
    dofs: dict[str, dict[str, np.ndarray]]
    poses: dict[str, np.ndarray]  # world position + xyzw, (F, 7)
    blocked: dict[str, str] = field(default_factory=dict)
    edits: list[dict] = field(default_factory=list)
    binding_sha256: str = ""

    def __post_init__(self):
        if not self.binding_sha256:
            self.binding_sha256 = self.binding.fingerprint
        self.frames = tuple(self.frames)
        self.validate()

    @property
    def times(self) -> np.ndarray:
        return (np.asarray(self.frames) - self.scene_frame_start) / self.fps

    @property
    def length_unit(self) -> str:
        return "m" if self.binding.meters_per_unit is not None else "source"

    def validate(self) -> None:
        self.binding.validate()
        if self.binding_sha256 != self.binding.fingerprint:
            raise ValueError("motion binding was changed; read motion again")
        if not _is_digest(self.source_sha256):
            raise ValueError("motion requires a source fingerprint")
        if not self.frames or not np.isfinite(self.fps) or self.fps <= 0:
            raise ValueError("motion requires frames and positive finite fps")
        normalize_frames(self.frames, min(self.frames), max(self.frames))
        if type(self.scene_frame_start) is not int:
            raise ValueError("scene_frame_start must retain the authored integer origin")
        if set(self.dofs) != set(self.binding.dofs):
            raise ValueError("motion control groups differ from binding")
        for group, entries in self.dofs.items():
            if set(entries) != set(self.binding.dofs[group]):
                raise ValueError(f"{group}: motion channels differ from binding")
            for name, values in entries.items():
                numeric(values, (len(self.frames),), f"{group}/{name}")
        if set(self.poses) != set(self.binding.poses) | set(self.binding.ik):
            raise ValueError("motion poses differ from binding")
        for name, values in self.poses.items():
            values = numeric(values, (len(self.frames), 7), name)
            pose_values(values[:, :3], values[:, 3:], len(self.frames))
        for edit in self.edits:
            kind, entity = edit.get("kind"), edit.get("entity")
            selected, _ = self._indices(edit.get("frames", ()))
            if kind not in {"fk", "ik", "pose"}:
                raise ValueError("unknown motion edit kind")
            self._check_authority(entity, kind, selected)
            if kind == "fk":
                values = edit.get("values", {})
                if entity not in self.binding.dofs or not values or not values.keys() <= self.binding.dofs[entity].keys():
                    raise ValueError("edit requires bound degrees of freedom")
                for name, value in values.items():
                    array = numeric(value, (len(selected),), f"{entity}/{name}")
                    limits = self.binding.dofs[entity][name].limits
                    if limits and (np.any(array < limits[0]) or np.any(array > limits[1])):
                        raise ValueError(f"{entity}/{name}: edit exceeds limits")
                    if f"{entity}/{name}" in self.blocked:
                        raise ValueError(f"{entity}/{name}: edit requires explicit control takeover")
            else:
                allowed = self.binding.ik if kind == "ik" else self.binding.poses
                if entity not in allowed:
                    raise ValueError("edit requires a bound pose/IK group")
                if kind == "pose" and allowed[entity].tail:
                    raise ValueError("tail pose references are reading-only")
                pose_values(edit.get("positions"), edit.get("quaternions"), len(selected))

    def _indices(self, frames):
        frames = self.frames if isinstance(frames, str) and frames == "all" else frames
        selected = normalize_frames(frames, min(self.frames), max(self.frames))
        lookup = {frame: i for i, frame in enumerate(self.frames)}
        if set(selected) - lookup.keys():
            raise ValueError("edits require existing motion samples")
        return selected, [lookup[frame] for frame in selected]

    def describe_dofs(self, group: str) -> dict:
        return {name: dict(unit="rad" if spec.channel == "rotation_euler" else
                           self.length_unit if spec.channel == "location" else "1",
                           limits=spec.limits, writable=f"{group}/{name}" not in self.blocked,
                           reason=self.blocked.get(f"{group}/{name}"), channel=spec.channel)
                for name, spec in self.binding.dofs[group].items()}

    def get_dofs(self, group: str, *, frames="all") -> dict[str, np.ndarray]:
        _, indices = self._indices(frames)
        return {name: values[indices].copy() for name, values in self.dofs[group].items()}

    def get_pose(self, entity: str, *, frames="all") -> tuple[np.ndarray, np.ndarray]:
        _, indices = self._indices(frames)
        values = self.poses[entity][indices]
        return values[:, :3].copy(), values[:, 3:].copy()

    def _check_authority(self, group, kind, frames):
        if any(edit["entity"] == group and {edit["kind"], kind} == {"fk", "ik"}
               and set(edit["frames"]) & set(frames) for edit in self.edits):
            raise ValueError(f"{group}: conflicting FK and IK ownership on the same frames")

    def _record_edit(self, edit):
        """Keep only the latest request for each addressed channel/frame."""
        remaining = []
        replaced = set(edit["frames"])
        for old in self.edits:
            if (old["kind"], old["entity"]) != (edit["kind"], edit["entity"]) or not replaced.intersection(old["frames"]):
                remaining.append(old)
                continue
            if edit["kind"] == "fk":
                for name, values in old["values"].items():
                    keep = [i for i, frame in enumerate(old["frames"])
                            if name not in edit["values"] or frame not in replaced]
                    if keep:
                        remaining.append(dict(kind="fk", entity=old["entity"],
                            frames=[old["frames"][i] for i in keep],
                            values={name: [values[i] for i in keep]}))
            else:
                keep = [i for i, frame in enumerate(old["frames"]) if frame not in replaced]
                if keep:
                    remaining.append(dict(kind=old["kind"], entity=old["entity"],
                        frames=[old["frames"][i] for i in keep],
                        positions=[old["positions"][i] for i in keep],
                        quaternions=None if old["quaternions"] is None else
                                    [old["quaternions"][i] for i in keep]))
        self.edits = [*remaining, edit]

    def set_dofs(self, group: str, *, frames, values: dict) -> None:
        self.validate()
        selected, indices = self._indices(frames)
        if group not in self.binding.dofs or not values:
            raise ValueError("set_dofs requires a bound group and nonempty values")
        self._check_authority(group, "fk", selected)
        updates = {}
        for name, value in values.items():
            if name not in self.binding.dofs[group]:
                raise ValueError(f"unknown degree of freedom: {group}/{name}")
            if reason := self.blocked.get(f"{group}/{name}"):
                raise ValueError(f"{group}/{name}: {reason}")
            array = np.asarray(value)
            if array.ndim == 0:
                array = np.repeat(array, len(indices))
            array = numeric(array, (len(indices),), f"{group}/{name}")
            limits = self.binding.dofs[group][name].limits
            if limits and (np.any(array < limits[0]) or np.any(array > limits[1])):
                raise ValueError(f"{group}/{name}: values exceed limits {limits}")
            updates[name] = array.tolist()
        for name, value in updates.items():
            self.dofs[group][name][indices] = value
        self._record_edit(dict(kind="fk", entity=group, frames=list(selected), values=updates))

    def _set_pose(self, kind, entity, frames, positions, quaternions_xyzw, space):
        self.validate()
        allowed = self.binding.ik if kind == "ik" else self.binding.poses
        if entity not in allowed or space != "world":
            raise ValueError("pose editing requires a bound entity and space='world'")
        if kind == "pose" and allowed[entity].tail:
            raise ValueError("tail pose references are reading-only")
        selected, indices = self._indices(frames)
        self._check_authority(entity, kind, selected)
        positions, quaternions = pose_values(positions, quaternions_xyzw, len(indices))
        self.poses[entity][indices, :3] = positions
        if quaternions is not None:
            self.poses[entity][indices, 3:] = quaternions
        self._record_edit(dict(kind=kind, entity=entity, frames=list(selected),
                               positions=positions.tolist(),
                               quaternions=None if quaternions is None else quaternions.tolist()))

    def set_pose(self, entity: str, *, frames, positions, quaternions_xyzw=None, space="world"):
        self._set_pose("pose", entity, frames, positions, quaternions_xyzw, space)

    def set_ee_pose(self, group: str, *, frames, positions, quaternions_xyzw=None, space="world"):
        self._set_pose("ik", group, frames, positions, quaternions_xyzw, space)

    def to_payload(self) -> dict:
        self.validate()
        return dict(kind="motion", version=1, binding=self.binding.to_dict(),
                    binding_sha256=self.binding_sha256, source_sha256=self.source_sha256,
                    scene_frame_start=self.scene_frame_start, frames=self.frames, fps=self.fps,
                    dofs=self.dofs, poses=self.poses, blocked=self.blocked, edits=self.edits)

    @classmethod
    def from_payload(cls, payload):
        if payload.get("kind") != "motion" or payload.get("version") != 1:
            raise ValueError("unsupported motion payload")
        values = {k: v for k, v in payload.items() if k not in {"kind", "version"}}
        values["binding"] = SceneBinding.from_dict(values["binding"])
        return cls(**values)


@dataclass
class ResolvedMotion:
    """Sampled achieved motion and exact baked local transforms/scalar channels."""

    motion: MotionData
    transforms: list[dict]
    scalars: list[dict]
    report: list[dict] = field(default_factory=list)

    @property
    def fingerprint(self):
        return payload_digest(self.to_payload())

    def validate(self):
        self.motion.validate()
        binding = self.motion.binding
        refs = [*binding.poses.values(),
                *(spec for group in binding.dofs.values() for spec in group.values()
                  if spec.channel in {"rotation_euler", "location"})]
        for ik in binding.ik.values():
            refs.extend(ref for ref in (ik.target, ik.effector, ik.base, *ik.followers) if ref)
        allowed = {(ref.object, ref.bone) for ref in refs}
        seen = set()
        for track in self.transforms:
            if not track.get("channels", ("location", "rotation", "scale")) or not set(
                    track.get("channels", ("location", "rotation", "scale"))) <= {"location", "rotation", "scale"}:
                raise ValueError("invalid baked transform channels")
            ref = track["owner"]
            key = (ref["object"], ref.get("bone"))
            if key not in allowed:
                raise ValueError("baked owner is not bound")
            if key in seen:
                raise ValueError("duplicate baked owner")
            seen.add(key)
            matrices = numeric(track["matrices"], (len(self.motion.frames), 4, 4), "baked matrices")
            if (not np.allclose(matrices[:, 3], [0, 0, 0, 1])
                    or np.any(np.abs(np.linalg.det(matrices[:, :3, :3])) < 1e-12)):
                raise ValueError("baked transforms must be nonsingular affine matrices")
        allowed_scalars = {json.dumps(asdict(spec), sort_keys=True)
            for group in binding.dofs.values() for spec in group.values()}
        seen = set()
        for track in self.scalars:
            key = json.dumps(track["spec"], sort_keys=True)
            if key not in allowed_scalars or key in seen:
                raise ValueError("unbound or duplicate baked scalar")
            seen.add(key)
            numeric(track["values"], (len(self.motion.frames),), "baked scalars")

    def to_payload(self):
        self.validate()
        return dict(kind="resolved_motion", version=1, motion=self.motion.to_payload(),
                    transforms=self.transforms, scalars=self.scalars, report=self.report)

    @classmethod
    def from_payload(cls, value):
        if value.get("kind") != "resolved_motion" or value.get("version") != 1:
            raise ValueError("unsupported resolved motion payload")
        result = cls(MotionData.from_payload(value["motion"]), value["transforms"],
                     value["scalars"], value["report"])
        result.validate()
        return result


def save_motion(motion: MotionData | ResolvedMotion, path: Path) -> None:
    save_payload(motion.to_payload(), path)


def load_motion(path: Path) -> MotionData | ResolvedMotion:
    value = load_payload(path)
    cls = ResolvedMotion if value.get("kind") == "resolved_motion" else MotionData
    return cls.from_payload(value)
