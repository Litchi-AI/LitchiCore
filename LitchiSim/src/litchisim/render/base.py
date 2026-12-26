"""Pure-data spec types for offline render recipes. No bpy."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Literal


# A "material" is just a tag. Resolution to a bpy material happens inside
# blender/materials.py via name lookup; recipes never import bpy.
MaterialRef = str


@dataclass(frozen=True)
class CameraSpec:
    location: tuple[float, float, float]
    look_at: tuple[float, float, float]
    lens_mm: float = 50.0


@dataclass(frozen=True)
class LightingSpec:
    preset: Literal["kitchen_natural", "studio_softbox", "industrial",
                    "rim_3point", "warm_afternoon"]
    ground: Literal["maple_wood", "warm_wood", "dark_plate", "none"] = "none"
    exposure: float = 0.0


@dataclass(frozen=True)
class ObjectSpec:
    name: str
    source: Literal["cache_mesh"] = "cache_mesh"
    material: MaterialRef = "neutral"
    # Pose convention of the cache stream this object lives in. "y" means
    # the cache stores Y-up world coords (SPH demos); we swap to Blender Z-up
    # at load time. "z" is pass-through.
    view_up: Literal["y", "z"] = "z"


@dataclass(frozen=True)
class ParticleSpec:
    name: str
    source: Literal["cache_particles"] = "cache_particles"
    reconstruct: Literal["marching_cubes", "spheres"] = "spheres"
    material: MaterialRef = "neutral"
    radius: float | None = None
    view_up: Literal["y", "z"] = "z"
    # Marching-cubes parameters; only used when reconstruct == "marching_cubes".
    voxel_size: float = 0.004
    h_support: float = 0.015
    iso_value: float = 0.5
    pad: float = 0.015


@dataclass(frozen=True)
class LineSpec:
    name: str
    source: Literal["cache_lines"] = "cache_lines"
    material: MaterialRef = "neutral"
    radius: float | None = None
    target_index: int | None = None
    target_material: MaterialRef | None = None


@dataclass(frozen=True)
class RenderRecipe:
    objects: list[ObjectSpec] = field(default_factory=list)
    particles: list[ParticleSpec] = field(default_factory=list)
    lines: list[LineSpec] = field(default_factory=list)
    camera: CameraSpec = field(default_factory=lambda: CameraSpec(
        (0.0, -1.0, 0.5), (0.0, 0.0, 0.0), 50.0))
    lighting: LightingSpec = field(default_factory=lambda: LightingSpec("kitchen_natural"))
    fps: int = 60
    extras: dict[str, Any] = field(default_factory=dict)


class RenderStyle(ABC):
    @abstractmethod
    def setup_scene(self, recipe: RenderRecipe, cache: Any) -> None: ...
    @abstractmethod
    def render_frames(self, recipe: RenderRecipe, cache: Any,
                      out_dir, frame_range: tuple[int, int] | None) -> None: ...
