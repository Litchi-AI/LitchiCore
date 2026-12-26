"""Explicit scene roles, independent of Blender, robot models, and solvers."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
import math


@dataclass(frozen=True)
class DofBinding:
    """A scalar source channel: source = offset + factor * public value.

    Rotation values are radians; location values use the binding's length unit.
    Property/shape-key values are dimensionless. Constraint/driver takeover is
    explicit and only affects the addressed channel's owner in a derived copy.
    """

    object: str
    bone: str | None = None
    channel: str = "rotation_euler"
    axis: int = 0
    key: str | None = None
    factor: float = 1.0
    offset: float = 0.0
    limits: tuple[float, float] | None = None
    mute_constraints: tuple[str, ...] = ()
    mute_drivers: bool = False


@dataclass(frozen=True)
class PoseBinding:
    """An object or pose bone; tail=True selects a bone's endpoint for reading."""

    object: str
    bone: str | None = None
    tail: bool = False


@dataclass(frozen=True)
class IKBinding:
    """An authored IK constraint and its target; never a robot-model guess."""

    target: PoseBinding
    effector: PoseBinding
    constraint: str
    base: PoseBinding | None = None
    position_tolerance: float = 0.001
    rotation_tolerance: float = 0.01
    followers: tuple[PoseBinding, ...] = ()


@dataclass(frozen=True)
class MeshBinding:
    """One stable control mesh, its retained appearance, and named vertex sets.

    hide_objects explicitly replaces visual stand-ins during replay. It is
    scene policy, not an inferred correspondence between different meshes.
    """

    object: str
    keep_modifiers: tuple[str, ...] = ()
    vertex_groups: tuple[str, ...] = ()
    vertex_sets: dict[str, tuple[int, ...]] = field(default_factory=dict)
    hide_objects: tuple[str, ...] = ()
    rigid_frame: PoseBinding | None = None
    world_space: bool = False


def _name(value, label):
    if not isinstance(value, str) or not value:
        raise ValueError(f"{label} must be a nonempty exact name")


def _pose(value: PoseBinding):
    if not isinstance(value, PoseBinding):
        raise ValueError("pose must be a PoseBinding")
    _name(value.object, "object")
    if value.bone is not None:
        _name(value.bone, "bone")
    if value.tail and value.bone is None:
        raise ValueError("tail requires a bone")


@dataclass(frozen=True)
class SceneBinding:
    """Caller-chosen aliases; an empty control set is valid for mesh-only scenes.

    meters_per_unit=None means uncalibrated source-space visual editing.
    An explicit positive scale is required for physical preparation.
    """

    dofs: dict[str, dict[str, DofBinding]] = field(default_factory=dict)
    poses: dict[str, PoseBinding] = field(default_factory=dict)
    ik: dict[str, IKBinding] = field(default_factory=dict)
    meshes: dict[str, MeshBinding] = field(default_factory=dict)
    colliders: dict[str, MeshBinding] = field(default_factory=dict)
    meters_per_unit: float | None = None

    def validate(self) -> None:
        if self.meters_per_unit is not None and (
            isinstance(self.meters_per_unit, bool)
            or not math.isfinite(self.meters_per_unit) or self.meters_per_unit <= 0
        ):
            raise ValueError("meters_per_unit must be a positive finite physical scale")
        channels = set()
        for group, dofs in self.dofs.items():
            _name(group, "control group")
            if not dofs:
                raise ValueError(f"{group}: empty control group")
            for name, dof in dofs.items():
                _name(name, "degree of freedom")
                _pose(PoseBinding(dof.object, dof.bone))
                if dof.channel not in {"rotation_euler", "location", "property", "shape_key"}:
                    raise ValueError(f"{group}/{name}: unsupported channel")
                if type(dof.axis) is not int or dof.axis not in (0, 1, 2):
                    raise ValueError(f"{group}/{name}: axis must be 0, 1, or 2")
                if (not math.isfinite(dof.factor) or dof.factor == 0
                        or not math.isfinite(dof.offset)):
                    raise ValueError(f"{group}/{name}: invalid factor or offset")
                if dof.limits is not None and (len(dof.limits) != 2
                        or not all(math.isfinite(x) for x in dof.limits)
                        or dof.limits[0] > dof.limits[1]):
                    raise ValueError(f"{group}/{name}: invalid limits")
                if dof.channel in {"property", "shape_key"}:
                    _name(dof.key, "property/shape-key name")
                if dof.channel == "shape_key" and dof.bone is not None:
                    raise ValueError("shape keys belong to mesh objects, not bones")
                key = (dof.object, dof.bone, dof.channel,
                       dof.key if dof.channel in {"property", "shape_key"} else dof.axis)
                if key in channels:
                    raise ValueError(f"duplicate source channel: {group}/{name}")
                channels.add(key)
                for constraint in dof.mute_constraints:
                    _name(constraint, "constraint")
        for alias, pose in self.poses.items():
            _name(alias, "pose alias")
            _pose(pose)
        for group, ik in self.ik.items():
            if group in self.poses:
                raise ValueError("pose aliases and IK group aliases must be distinct")
            if group not in self.dofs:
                raise ValueError(f"IK group has no bound degrees of freedom: {group}")
            _pose(ik.target)
            if ik.target.tail or (ik.base and ik.base.tail) or any(ref.tail for ref in ik.followers):
                raise ValueError("IK targets, bases, and followers cannot be reading-only tail references")
            _pose(ik.effector)
            if not ik.effector.bone:
                raise ValueError("IK effector must identify its constraint's pose bone")
            if ik.base:
                _pose(ik.base)
            for ref in ik.followers:
                _pose(ref)
                if ref in (ik.target, ik.effector, ik.base):
                    raise ValueError("IK followers must be distinct from target, effector, and base")
            _name(ik.constraint, "IK constraint")
            if any(not math.isfinite(x) or x <= 0 for x in
                   (ik.position_tolerance, ik.rotation_tolerance)):
                raise ValueError("IK tolerances must be finite and positive")
        objects = set()
        for mapping in (self.meshes, self.colliders):
            for alias, mesh in mapping.items():
                _name(alias, "mesh alias")
                _name(mesh.object, "mesh object")
                if mesh.rigid_frame is not None:
                    _pose(mesh.rigid_frame)
                    if mapping is self.meshes:
                        raise ValueError("rigid_frame is only for collision proxies")
                if not isinstance(mesh.world_space, bool) or (mesh.world_space and mapping is self.meshes):
                    raise ValueError("world_space is only for collision meshes")
                if mesh.world_space and mesh.rigid_frame is not None:
                    raise ValueError("world-space collision meshes cannot have a rigid_frame")
                if mesh.object in objects:
                    raise ValueError(f"duplicate simulation/collider object: {mesh.object}")
                objects.add(mesh.object)
                for name in (*mesh.keep_modifiers, *mesh.vertex_groups, *mesh.hide_objects):
                    _name(name, "mesh selection")
                if mesh.object in mesh.hide_objects:
                    raise ValueError("a replay mesh cannot hide itself")
                for name, indices in mesh.vertex_sets.items():
                    _name(name, "vertex set")
                    if (not indices or any(type(i) is not int or i < 0 for i in indices)
                            or len(set(indices)) != len(indices)):
                        raise ValueError(f"{alias}/{name}: invalid vertex indices")
        if set(self.meshes) & set(self.colliders):
            raise ValueError("mesh and collider aliases must be distinct")

    def to_dict(self) -> dict:
        self.validate()
        return asdict(self)

    @property
    def fingerprint(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True, ensure_ascii=False, allow_nan=False)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    @classmethod
    def from_dict(cls, value: dict) -> SceneBinding:
        def mesh(spec):
            return MeshBinding(**{**spec,
                "rigid_frame": PoseBinding(**spec["rigid_frame"]) if spec.get("rigid_frame") else None,
                **{key: tuple(spec.get(key, ())) for key in
                   ("keep_modifiers", "vertex_groups", "hide_objects")},
                "vertex_sets": {k: tuple(v) for k, v in spec.get("vertex_sets", {}).items()}})

        dofs = {group: {name: DofBinding(**{**spec,
                    "limits": None if spec.get("limits") is None else tuple(spec["limits"]),
                    "mute_constraints": tuple(spec.get("mute_constraints", ()))})
                       for name, spec in entries.items()}
                for group, entries in value.get("dofs", {}).items()}
        ik = {name: IKBinding(**{**spec, "target": PoseBinding(**spec["target"]),
                    "effector": PoseBinding(**spec["effector"]),
                    "followers": tuple(PoseBinding(**v) for v in spec.get("followers", ())),
                    "base": PoseBinding(**spec["base"]) if spec.get("base") else None})
              for name, spec in value.get("ik", {}).items()}
        result = cls(dofs=dofs, ik=ik,
                     poses={k: PoseBinding(**v) for k, v in value.get("poses", {}).items()},
                     meshes={k: mesh(v) for k, v in value.get("meshes", {}).items()},
                     colliders={k: mesh(v) for k, v in value.get("colliders", {}).items()},
                     meters_per_unit=value.get("meters_per_unit"))
        result.validate()
        return result
