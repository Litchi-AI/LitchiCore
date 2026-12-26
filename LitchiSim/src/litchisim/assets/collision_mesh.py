"""Validate collision geometry against its visual mesh in the same local frame."""

from __future__ import annotations

import hashlib
import math
from dataclasses import asdict, dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Literal

import numpy as np
import trimesh


EPS = 1.0e-12
Strategy = Literal["auto", "convex_hull", "coacd"]


class CollisionMeshError(RuntimeError):
    """Base error for collision-mesh construction."""


class CollisionQualityError(CollisionMeshError):
    """Raised when generated collision geometry fails its quality gate."""

    def __init__(self, message: str, report: dict[str, Any]) -> None:
        super().__init__(message)
        self.report = report


@dataclass(frozen=True)
class CollisionQualityGate:
    """Dimensionless acceptance thresholds relative to the visual mesh."""

    max_extent_relative_error: float = 0.03
    max_bound_error_diagonal_fraction: float = 0.02
    max_center_offset_diagonal_fraction: float = 0.02
    max_volume_relative_error: float = 0.10
    max_surface_p95_diagonal_fraction: float = 0.025
    max_surface_max_diagonal_fraction: float = 0.08
    max_part_overlap_union_fraction: float = 0.01
    require_watertight_parts: bool = True
    require_convex_parts: bool = True


@dataclass(frozen=True)
class CollisionMeshConfig:
    """Generic visual-to-collision conversion settings.

    ``target_face_count`` is a performance target rather than permission to
    violate the quality gate.  In ``auto`` mode the convex simplifier retries
    with progressively larger budgets before switching to decomposition.
    """

    strategy: Strategy = "auto"
    target_face_count: int = 512
    near_convex_min_solidity: float = 0.95
    metric_scale: tuple[float, float, float] = (1.0, 1.0, 1.0)
    surface_sample_count: int = 8_000
    overlap_volume_sample_count: int = 50_000
    interface_probe_diagonal_fraction: float = 1.0e-4
    seed: int = 0
    fail_on_quality_gate: bool = True
    quality: CollisionQualityGate = CollisionQualityGate()

    # CoACD settings are intentionally exposed: difficult non-convex assets
    # should fail loudly and be retuned, not fall back to a single hull.
    coacd_threshold: float = 0.05
    coacd_max_parts: int = 32
    coacd_preprocess_resolution: int = 50
    coacd_resolution: int = 2_000
    coacd_mcts_nodes: int = 20
    coacd_mcts_iterations: int = 150
    coacd_mcts_max_depth: int = 3
    coacd_max_convex_hull_vertices: int = 128

    def __post_init__(self) -> None:
        if self.strategy not in {"auto", "convex_hull", "coacd"}:
            raise ValueError(f"unsupported collision strategy: {self.strategy}")
        if self.target_face_count < 4:
            raise ValueError("target_face_count must be at least 4")
        if not 0.0 < self.near_convex_min_solidity <= 1.0:
            raise ValueError("near_convex_min_solidity must be in (0, 1]")
        scale = np.asarray(self.metric_scale, dtype=np.float64)
        if scale.shape != (3,) or not np.all(np.isfinite(scale)) or np.any(scale <= 0):
            raise ValueError("metric_scale must contain three finite positive values")
        if self.surface_sample_count < 128:
            raise ValueError("surface_sample_count must be at least 128")
        if self.overlap_volume_sample_count < 1_000:
            raise ValueError("overlap_volume_sample_count must be at least 1000")
        if self.interface_probe_diagonal_fraction <= 0.0:
            raise ValueError(
                "interface_probe_diagonal_fraction must be positive"
            )
        if self.coacd_max_parts < 2:
            raise ValueError("coacd_max_parts must be at least 2")


@dataclass(frozen=True)
class CollisionMeshResult:
    """In-memory collision parts and their reproducible quality report."""

    parts: tuple[trimesh.Trimesh, ...]
    report: dict[str, Any]

    @property
    def mass_fractions(self) -> tuple[float, ...]:
        """Overlap-corrected mass fractions for SceneSpec collision parts."""

        fractions = tuple(
            float(part["mass_fraction"])
            for part in self.report["collision"]["parts"]
        )
        if not math.isclose(sum(fractions), 1.0, rel_tol=1.0e-9, abs_tol=1.0e-9):
            raise CollisionMeshError("collision report mass fractions do not sum to one")
        return fractions


def _package_version(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def _mesh_geometry_sha256(mesh: trimesh.Trimesh) -> str:
    digest = hashlib.sha256()
    digest.update(np.ascontiguousarray(mesh.vertices, dtype=np.float64).tobytes())
    digest.update(np.ascontiguousarray(mesh.faces, dtype=np.int64).tobytes())
    return digest.hexdigest()


def _load_mesh(mesh_or_path: trimesh.Trimesh | str | Path) -> tuple[trimesh.Trimesh, str | None]:
    source: str | None = None
    if isinstance(mesh_or_path, trimesh.Trimesh):
        mesh = mesh_or_path.copy()
    else:
        path = Path(mesh_or_path)
        source = str(path)
        loaded = trimesh.load(path, process=False)
        if isinstance(loaded, trimesh.Scene):
            mesh = loaded.to_mesh()
        elif isinstance(loaded, trimesh.Trimesh):
            mesh = loaded
        else:
            raise CollisionMeshError(f"{path} did not contain triangle geometry")
        mesh = mesh.copy()

    if mesh.vertices.ndim != 2 or mesh.vertices.shape[1] != 3:
        raise CollisionMeshError("visual mesh vertices must have shape Nx3")
    if mesh.faces.ndim != 2 or mesh.faces.shape[1] != 3:
        raise CollisionMeshError("visual mesh faces must have shape Mx3")
    if len(mesh.vertices) < 4 or len(mesh.faces) < 4:
        raise CollisionMeshError("visual mesh must contain at least four vertices and faces")
    if not np.all(np.isfinite(mesh.vertices)):
        raise CollisionMeshError("visual mesh contains non-finite vertices")

    # Do not delete degenerate triangles here.  Generated watertight meshes can
    # contain zero-area cap triangles whose removal opens microscopic holes.
    # They do not affect convex-hull construction, volume, or surface sampling;
    # the CoACD path prepares its own validated topology below.
    mesh.remove_unreferenced_vertices()
    mesh.fix_normals(multibody=True)
    if len(mesh.faces) < 4:
        raise CollisionMeshError("visual mesh has too few non-degenerate faces")
    if not mesh.is_watertight:
        raise CollisionMeshError(
            "visual mesh is not watertight; repair or complete it before deriving "
            "physical collision geometry"
        )
    if abs(float(mesh.volume)) <= EPS:
        raise CollisionMeshError("visual mesh has zero or numerically unstable volume")
    return mesh, source


def _bounds_for_parts(parts: tuple[trimesh.Trimesh, ...]) -> np.ndarray:
    lower = np.min(np.stack([part.bounds[0] for part in parts]), axis=0)
    upper = np.max(np.stack([part.bounds[1] for part in parts]), axis=0)
    return np.stack((lower, upper))


def _part_volume_accounting(
    parts: tuple[trimesh.Trimesh, ...],
    bounds: np.ndarray,
    *,
    sample_count: int,
    seed: int,
) -> dict[str, Any]:
    """Estimate convex-part overlap and apportion union volume.

    CoACD normally returns abutting pieces, but accepting overlapping pieces
    without measuring them biases both the object's inferred volume and its
    inertia.  We retain exact per-part volumes and use deterministic Monte
    Carlo only for the overlap correction.  Consequently, disjoint parts have
    an exact union volume rather than a noisy bounding-box occupancy estimate.
    """

    part_volumes = np.asarray(
        [abs(float(part.volume)) for part in parts], dtype=np.float64
    )
    summed_volume = float(np.sum(part_volumes))
    if len(parts) == 1:
        return {
            "part_volumes_m3": part_volumes,
            "effective_part_volumes_m3": part_volumes.copy(),
            "sum_part_volume_m3": summed_volume,
            "estimated_overlap_excess_volume_m3": 0.0,
            "estimated_union_volume_m3": summed_volume,
            "overlap_union_fraction": 0.0,
            "mass_fractions": np.ones(1, dtype=np.float64),
            "method": "exact_single_part",
            "sample_count": 0,
            "overlap_sample_count": 0,
        }

    extents = bounds[1] - bounds[0]
    box_volume = float(np.prod(extents))
    samples = np.random.default_rng(seed).uniform(
        bounds[0], bounds[1], size=(sample_count, 3)
    )
    membership = np.zeros((sample_count, len(parts)), dtype=bool)
    for index, part in enumerate(parts):
        candidate = np.all(samples >= part.bounds[0], axis=1)
        candidate &= np.all(samples <= part.bounds[1], axis=1)
        if np.any(candidate):
            membership[candidate, index] = part.contains(samples[candidate])
    multiplicity = np.sum(membership, axis=1)
    overlap = multiplicity > 1
    excess_weight = np.maximum(multiplicity - 1, 0).astype(np.float64)
    overlap_excess = box_volume * float(np.mean(excess_weight))
    estimated_union = max(summed_volume - overlap_excess, EPS)

    # At a k-way overlap, retain 1/k of each participant's local volume and
    # subtract the remaining (k-1)/k.  The effective volumes therefore sum to
    # the same overlap-corrected union estimate, up to sampling error.
    correction_weight = np.zeros(sample_count, dtype=np.float64)
    correction_weight[overlap] = (
        (multiplicity[overlap] - 1.0) / multiplicity[overlap]
    )
    corrections = box_volume * np.mean(
        membership * correction_weight[:, None], axis=0
    )
    effective = np.maximum(part_volumes - corrections, EPS)
    # Renormalize the small Monte-Carlo discrepancy while retaining the
    # overlap-aware relative allocation.
    effective *= estimated_union / float(np.sum(effective))
    return {
        "part_volumes_m3": part_volumes,
        "effective_part_volumes_m3": effective,
        "sum_part_volume_m3": summed_volume,
        "estimated_overlap_excess_volume_m3": overlap_excess,
        "estimated_union_volume_m3": estimated_union,
        "overlap_union_fraction": overlap_excess / estimated_union,
        "mass_fractions": effective / estimated_union,
        "method": "exact_part_volumes_plus_monte_carlo_overlap_correction",
        "sample_count": int(sample_count),
        "overlap_sample_count": int(np.sum(overlap)),
    }


def _distance_summary(distances: np.ndarray, diagonal: float) -> dict[str, float]:
    values = np.asarray(distances, dtype=np.float64)
    if len(values) == 0 or not np.all(np.isfinite(values)):
        raise CollisionMeshError("surface comparison produced no finite samples")
    median = float(np.median(values))
    p95 = float(np.quantile(values, 0.95))
    maximum = float(np.max(values))
    return {
        "median_m": median,
        "p95_m": p95,
        "max_m": maximum,
        "median_diagonal_fraction": median / diagonal,
        "p95_diagonal_fraction": p95 / diagonal,
        "max_diagonal_fraction": maximum / diagonal,
        "sample_count": int(len(values)),
    }


def _sample_exterior_collision_surface(
    parts: tuple[trimesh.Trimesh, ...],
    count: int,
    *,
    seed: int,
    diagonal: float,
    probe_diagonal_fraction: float,
) -> tuple[np.ndarray, int]:
    """Sample only the exposed boundary of a convex decomposition.

    CoACD parts contain cut faces at interfaces.  Those are not part of the
    union boundary and must not contaminate collision-to-visual surface error.
    A small outward probe identifies interfaces adjacent to another part.
    """

    areas = np.asarray([max(float(part.area), EPS) for part in parts])
    allocations = np.maximum(64, np.ceil(count * areas / np.sum(areas)).astype(int))
    probe_distance = max(
        diagonal * probe_diagonal_fraction,
        1.0e-9,
    )
    exterior: list[np.ndarray] = []
    rejected = 0
    for index, (part, allocation) in enumerate(zip(parts, allocations, strict=True)):
        points, face_ids = trimesh.sample.sample_surface(
            part,
            int(allocation),
            seed=seed + index,
        )
        probes = points + part.face_normals[face_ids] * probe_distance
        internal = np.zeros(len(points), dtype=bool)
        for other_index, other in enumerate(parts):
            if other_index == index:
                continue
            # Skip disjoint AABBs before the more expensive point-in-mesh test.
            candidate = np.all(probes >= other.bounds[0] - probe_distance, axis=1)
            candidate &= np.all(probes <= other.bounds[1] + probe_distance, axis=1)
            if np.any(candidate):
                inside = np.zeros(len(points), dtype=bool)
                inside[candidate] = other.contains(probes[candidate])
                internal |= inside
        rejected += int(np.sum(internal))
        exterior.append(points[~internal])
    sampled = np.vstack(exterior)
    if len(sampled) < max(64, count // 5):
        raise CollisionMeshError(
            "too few exposed collision-surface samples remained after removing "
            "convex-decomposition interfaces"
        )
    if len(sampled) > count:
        keep = np.random.default_rng(seed).choice(len(sampled), count, replace=False)
        sampled = sampled[keep]
    return sampled, rejected


def _quality_report(
    visual: trimesh.Trimesh,
    parts: tuple[trimesh.Trimesh, ...],
    *,
    method: str,
    source: str | None,
    config: CollisionMeshConfig,
) -> dict[str, Any]:
    if not parts:
        raise CollisionMeshError("collision generation returned no parts")
    metric_scale = np.asarray(config.metric_scale, dtype=np.float64)
    metric_visual = visual.copy()
    metric_visual.vertices = (
        np.asarray(metric_visual.vertices, dtype=np.float64)
        * metric_scale[None, :]
    )
    metric_parts: tuple[trimesh.Trimesh, ...] = tuple(
        part.copy() for part in parts
    )
    for part in metric_parts:
        part.vertices = (
            np.asarray(part.vertices, dtype=np.float64)
            * metric_scale[None, :]
        )

    visual_bounds = np.asarray(metric_visual.bounds, dtype=np.float64)
    collision_bounds = _bounds_for_parts(metric_parts)
    visual_extents = visual_bounds[1] - visual_bounds[0]
    collision_extents = collision_bounds[1] - collision_bounds[0]
    diagonal = float(np.linalg.norm(visual_extents))
    if diagonal <= EPS or np.any(visual_extents <= EPS):
        raise CollisionMeshError("visual mesh has a degenerate bounding box")

    combined = trimesh.util.concatenate(metric_parts)
    visual_samples, _ = trimesh.sample.sample_surface(
        metric_visual,
        config.surface_sample_count,
        seed=config.seed,
    )
    collision_samples, rejected_internal = _sample_exterior_collision_surface(
        metric_parts,
        config.surface_sample_count,
        seed=config.seed + 10_000,
        diagonal=diagonal,
        probe_diagonal_fraction=config.interface_probe_diagonal_fraction,
    )
    visual_to_collision = trimesh.proximity.closest_point(
        combined, visual_samples
    )[1]
    collision_to_visual = trimesh.proximity.closest_point(
        metric_visual, collision_samples
    )[1]

    visual_volume = abs(float(metric_visual.volume))
    volume_accounting = _part_volume_accounting(
        metric_parts,
        collision_bounds,
        sample_count=config.overlap_volume_sample_count,
        seed=config.seed + 20_000,
    )
    part_volumes = volume_accounting["part_volumes_m3"]
    collision_volume = float(volume_accounting["estimated_union_volume_m3"])
    mass_fractions = volume_accounting["mass_fractions"]
    extent_relative = np.abs(collision_extents - visual_extents) / np.maximum(
        visual_extents, EPS
    )
    bound_absolute = np.abs(collision_bounds - visual_bounds)
    center_offset = float(
        np.linalg.norm(np.mean(collision_bounds, axis=0) - np.mean(visual_bounds, axis=0))
    )
    v_to_c = _distance_summary(visual_to_collision, diagonal)
    c_to_v = _distance_summary(collision_to_visual, diagonal)
    gate = config.quality
    checks = {
        "watertight_parts": (
            all(bool(part.is_watertight) for part in metric_parts)
            if gate.require_watertight_parts
            else True
        ),
        "convex_parts": (
            all(bool(part.is_convex) for part in metric_parts)
            if gate.require_convex_parts
            else True
        ),
        "part_overlap": volume_accounting["overlap_union_fraction"]
        <= gate.max_part_overlap_union_fraction,
        "extent_relative_error": float(np.max(extent_relative))
        <= gate.max_extent_relative_error,
        "bound_error": float(np.max(bound_absolute)) / diagonal
        <= gate.max_bound_error_diagonal_fraction,
        "center_offset": center_offset / diagonal
        <= gate.max_center_offset_diagonal_fraction,
        "volume_relative_error": abs(collision_volume - visual_volume) / visual_volume
        <= gate.max_volume_relative_error,
        "visual_to_collision_p95": v_to_c["p95_diagonal_fraction"]
        <= gate.max_surface_p95_diagonal_fraction,
        "collision_to_visual_p95": c_to_v["p95_diagonal_fraction"]
        <= gate.max_surface_p95_diagonal_fraction,
        "visual_to_collision_max": v_to_c["max_diagonal_fraction"]
        <= gate.max_surface_max_diagonal_fraction,
        "collision_to_visual_max": c_to_v["max_diagonal_fraction"]
        <= gate.max_surface_max_diagonal_fraction,
    }
    report: dict[str, Any] = {
        "schema": "litchisim.visual_to_collision.v1",
        "source_visual_mesh": source,
        "method": method,
        "same_local_frame": {
            "transform_applied": False,
            "translation_applied": False,
            "rotation_applied": False,
            "scale_applied": False,
            "output_vertices_are_visual_asset_local": True,
            "shared_metric_scale": metric_scale.tolist(),
            "quality_metrics_apply_shared_scale": True,
        },
        "dependencies": {
            "trimesh": _package_version("trimesh"),
            "fast_simplification": _package_version("fast-simplification"),
            "coacd": _package_version("coacd") if "coacd" in method else None,
        },
        "configuration": {
            "strategy": config.strategy,
            "target_face_count": config.target_face_count,
            "near_convex_min_solidity": config.near_convex_min_solidity,
            "metric_scale": list(config.metric_scale),
            "surface_sample_count": config.surface_sample_count,
            "overlap_volume_sample_count": config.overlap_volume_sample_count,
            "interface_probe_diagonal_fraction": (
                config.interface_probe_diagonal_fraction
            ),
            "seed": config.seed,
            "coacd": {
                "threshold": config.coacd_threshold,
                "max_parts": config.coacd_max_parts,
                "preprocess_resolution": config.coacd_preprocess_resolution,
                "resolution": config.coacd_resolution,
                "mcts_nodes": config.coacd_mcts_nodes,
                "mcts_iterations": config.coacd_mcts_iterations,
                "mcts_max_depth": config.coacd_mcts_max_depth,
                "initial_max_part_vertices": (
                    config.coacd_max_convex_hull_vertices
                ),
            },
        },
        "visual": {
            "vertices": int(len(visual.vertices)),
            "faces": int(len(visual.faces)),
            "components": int(len(metric_visual.split(only_watertight=False))),
            "watertight": bool(metric_visual.is_watertight),
            "degenerate_faces": int(
                np.sum(~visual.nondegenerate_faces())
            ),
            "bounds_m": visual_bounds.tolist(),
            "extents_m": visual_extents.tolist(),
            "bounding_box_diagonal_m": diagonal,
            "volume_m3": visual_volume,
            "convex_hull_volume_m3": abs(float(metric_visual.convex_hull.volume)),
            "solidity": visual_volume
            / abs(float(metric_visual.convex_hull.volume)),
        },
        "collision": {
            "part_count": int(len(parts)),
            "vertices": int(sum(len(part.vertices) for part in parts)),
            "faces": int(sum(len(part.faces) for part in parts)),
            "watertight_parts": [
                bool(part.is_watertight) for part in metric_parts
            ],
            "convex_parts": [bool(part.is_convex) for part in metric_parts],
            "bounds_m": collision_bounds.tolist(),
            "extents_m": collision_extents.tolist(),
            "sum_part_volume_m3": volume_accounting["sum_part_volume_m3"],
            "estimated_union_volume_m3": collision_volume,
            "volume_accounting": {
                "method": volume_accounting["method"],
                "sample_count": volume_accounting["sample_count"],
                "overlap_sample_count": volume_accounting[
                    "overlap_sample_count"
                ],
                "estimated_overlap_excess_volume_m3": volume_accounting[
                    "estimated_overlap_excess_volume_m3"
                ],
                "overlap_union_fraction": volume_accounting[
                    "overlap_union_fraction"
                ],
            },
            "parts": [
                {
                    "index": index,
                    "kind": "convex_hull",
                    "mass_fraction": float(mass_fractions[index]),
                    "vertices": int(len(part.vertices)),
                    "faces": int(len(part.faces)),
                    "volume_m3": float(part_volumes[index]),
                    "effective_union_volume_m3": float(
                        volume_accounting["effective_part_volumes_m3"][index]
                    ),
                    "bounds_m": np.asarray(metric_parts[index].bounds).tolist(),
                }
                for index, part in enumerate(parts)
            ],
        },
        "comparison": {
            "extent_relative_error_per_axis": extent_relative.tolist(),
            "max_extent_relative_error": float(np.max(extent_relative)),
            "max_bound_error_m": float(np.max(bound_absolute)),
            "max_bound_error_diagonal_fraction": float(np.max(bound_absolute))
            / diagonal,
            "center_offset_m": center_offset,
            "center_offset_diagonal_fraction": center_offset / diagonal,
            "collision_to_visual_volume_ratio": collision_volume / visual_volume,
            "volume_relative_error": abs(collision_volume - visual_volume)
            / visual_volume,
            "surface_error_m": {
                "visual_to_collision": v_to_c,
                "collision_to_visual_exterior": c_to_v,
                "internal_interface_samples_rejected": rejected_internal,
                "interface_probe_m": (
                    diagonal * config.interface_probe_diagonal_fraction
                ),
            },
        },
        "quality_gate": {
            "thresholds": asdict(gate),
            "checks": checks,
            "failed_checks": [name for name, passed in checks.items() if not passed],
            "passed": bool(all(checks.values())),
        },
    }
    return report


def validate_collision_parts(
    visual_mesh: trimesh.Trimesh,
    parts: tuple[trimesh.Trimesh, ...],
    *,
    method: str,
    config: CollisionMeshConfig | None = None,
) -> CollisionMeshResult:
    """Apply the standard geometry gates to explicitly constructed convex parts.

    Parts must use the visual mesh's canonical frame and units. This supports
    procedural geometry with a known decomposition, without repeating CoACD.
    """
    config = config or CollisionMeshConfig()
    visual, source = _load_mesh(visual_mesh)
    parts = tuple(_load_mesh(part)[0] for part in parts)
    report = _quality_report(visual, parts, method=method, source=source, config=config)
    report["source_visual_geometry_sha256"] = _mesh_geometry_sha256(visual)
    if config.fail_on_quality_gate and not report["quality_gate"]["passed"]:
        raise CollisionQualityError("Authored collision parts failed the configured quality gate", report)
    return CollisionMeshResult(parts=parts, report=report)


__all__ = [
    "CollisionMeshConfig",
    "CollisionMeshError",
    "CollisionMeshResult",
    "CollisionQualityError",
    "CollisionQualityGate",
    "validate_collision_parts",
]
