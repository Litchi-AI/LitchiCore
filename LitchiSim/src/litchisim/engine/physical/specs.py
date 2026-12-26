"""Experimental, simulator-independent construction and view types."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    import torch

SCHEMA = "litchisim.physical/v1"


@dataclass(frozen=True)
class BackendConfig:
    """One public step interval and its MuJoCo-Warp integration settings.

    ``timestep`` is in seconds; ``substeps`` divides it into solver steps.
    ``solver`` selects the MuJoCo algorithm, not another physical backend.
    """

    timestep: float = 1.0 / 60.0
    substeps: int = 4
    gravity: tuple[float, float, float] = (0.0, 0.0, -9.81)
    ground_plane: bool = True
    ground_friction: float = 1.0
    control_mode: Literal["position", "velocity", "effort", "none"] = "position"
    solver: str = "newton"
    integrator: str | None = None
    cone: str | None = None
    njmax: int = 450
    nconmax: int = 150
    impratio: float = 10.0
    iterations: int = 100
    ls_iterations: int = 50
    use_cuda_graph: bool = True


@dataclass(frozen=True)
class ObjectHandle:
    slot: int
    name: str


@dataclass(frozen=True)
class ArticulationSpec:
    """Import one articulation at a world-frame pose, using xyzw rotation.

    Root freedom is authored by default; ``root_mode`` can explicitly select
    fixed or free. Internal articulated joints must be scalar in this version.
    Passive joint properties remain authored; disabling motors removes drives,
    not damping, springs, armature, or friction.
    """

    name: str
    asset_path: str
    root_mode: Literal["authored", "fixed", "free"] = "authored"
    self_collisions: bool = True
    visual_only: bool = False
    disable_motors: bool = False
    position: tuple[float, float, float] = (0.0, 0.0, 0.0)
    rotation_xyzw: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)


@dataclass(frozen=True)
class ColliderSpec:
    """Body-local collision geometry in metres with explicit material values."""

    shape: Literal["box", "sphere", "cylinder", "capsule", "ellipsoid", "mesh"]
    size: tuple[float, float, float] = (1.0, 1.0, 1.0)
    radius: float = 0.5
    height: float = 1.0
    asset_path: str | None = None
    position: tuple[float, float, float] = (0.0, 0.0, 0.0)
    rotation_xyzw: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)
    density: float = 1000.0
    friction: float = 1.0
    label: str = "collision"
    contact_time_constant: float = 0.005
    contact_damping_ratio: float = 1.0
    contact_priority: int = 1


@dataclass(frozen=True)
class VisualSpec:
    """Non-colliding visual geometry, separate from mass and contact ownership."""

    asset_path: str | None = None
    texture_path: str | None = None
    color: tuple[float, float, float] = (0.8, 0.8, 0.8)
    shape: Literal["box", "sphere", "cylinder", "capsule", "mesh"] = "mesh"
    size: tuple[float, float, float] = (1.0, 1.0, 1.0)
    radius: float = 0.5
    height: float = 1.0
    position: tuple[float, float, float] = (0.0, 0.0, 0.0)
    rotation_xyzw: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)
    label: str = "visual"


@dataclass(frozen=True)
class RigidSpec:
    """A free or kinematic body built from colliders or a baked ASCII USD mesh.

    The pose is world-frame; COM and inertia are body-local SI quantities.
    Explicit mass/inertial inputs override geometry-derived values.
    Asset import supports one Y-up triangle mesh with per-vertex normals/UVs,
    not arbitrary USD stages or composed transforms.
    """

    name: str
    colliders: tuple[ColliderSpec, ...] = ()
    visual: VisualSpec = field(default_factory=VisualSpec)
    asset_path: str | None = None
    texture_path: str | None = None
    density: float = 1000.0
    friction: float = 1.0
    max_hull_vertices: int = 64
    kinematic: bool = False
    mass: float | None = None
    com: tuple[float, float, float] | None = None
    inertia: tuple[tuple[float, float, float], ...] | None = None
    position: tuple[float, float, float] = (0.0, 0.0, 0.0)
    rotation_xyzw: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)


@dataclass(frozen=True)
class ObjectMetadata:
    handle: ObjectHandle
    body_names: tuple[str, ...]
    dof_names: tuple[str, ...]
    shape_indices: tuple[int, ...]
    dof_lower: torch.Tensor
    dof_upper: torch.Tensor


@dataclass(frozen=True)
class ObjectState:
    root_position: torch.Tensor
    root_rotation: torch.Tensor
    root_linear_velocity: torch.Tensor
    root_angular_velocity: torch.Tensor
    dof_position: torch.Tensor
    dof_velocity: torch.Tensor
    body_position: torch.Tensor
    body_rotation: torch.Tensor
    body_linear_velocity: torch.Tensor
    body_angular_velocity: torch.Tensor
    dof_force: torch.Tensor


@dataclass(frozen=True)
class PhysicalProperties:
    mass: torch.Tensor
    com: torch.Tensor
    inertia: torch.Tensor
    friction: torch.Tensor
    kp: torch.Tensor
    kd: torch.Tensor
    effort_limit: torch.Tensor


@dataclass(frozen=True)
class ContactQuery:
    """Source-order contact selectors with history measured in solver substeps.

    Select either bodies or shapes on each side; omitting counterparts requests
    total force. Raw world-frame force and history remain task-independent.
    """

    name: str
    sensing_bodies: str | tuple[str, ...] | None = None
    sensing_shapes: str | tuple[str, ...] | None = None
    counterpart_bodies: str | tuple[str, ...] | None = None
    counterpart_shapes: str | tuple[str, ...] | None = None
    history_length: int = 2


@dataclass(frozen=True)
class ContactHandle:
    name: str


@dataclass(frozen=True)
class ContactView:
    current: torch.Tensor
    history: torch.Tensor
    row_labels: tuple[str, ...]
    body_ids: tuple[int, ...]
    name_to_body_id: dict[str, int]
    name_to_row: dict[str, int]


@dataclass(frozen=True)
class KinematicView:
    body_position: torch.Tensor
    body_rotation: torch.Tensor
    jacobian: torch.Tensor


@dataclass(frozen=True)
class ViewMetadata:
    shape: tuple[int, ...]
    dtype: str
    device: str
    unit: str
    frame: str
    access: str
    sampling_tick: int
    generation: int
    quaternion_order: str | None = None
    zero_copy: bool = False
    lifetime: str = "until scene generation changes"
