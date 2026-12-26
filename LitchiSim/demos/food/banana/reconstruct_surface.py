"""Strain-limited transfer from the solved peel cage to its Blender mesh."""
from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from .simulate_physics import BananaResult
from .strain import EdgeStrainLimiter


def project_source_frames(mapped_world_m: np.ndarray, rest_world_m: np.ndarray,
                          source_faces: np.ndarray, root_ids: np.ndarray, *,
                          max_ratio: float = 1.8, iterations: int = 20
                          ) -> tuple[np.ndarray, float]:
    """Project fine render edges while keeping the pinned root fixed.

    This runs after the coarse simulation. It changes no physics state, forces,
    or fracture damage; it only removes interpolation stretch in the source
    mesh used for visual replay and collision review.
    """
    mapped = np.asarray(mapped_world_m, dtype=np.float64)
    rest = np.asarray(rest_world_m, dtype=np.float64)
    if (mapped.ndim != 3 or mapped.shape[1:] != rest.shape
            or not np.isfinite(mapped).all()):
        raise ValueError("render transfer needs finite source-order frame vertices")
    limiter = EdgeStrainLimiter(rest, source_faces, root_ids,
                                max_ratio=max_ratio, iterations=iterations)
    projected = np.empty(mapped.shape, dtype=np.float32)
    max_displacement = 0.
    for index, frame in enumerate(mapped):
        corrected = limiter.project(frame)
        max_displacement = max(max_displacement,
                               float(np.linalg.norm(corrected-frame, axis=1).max()))
        projected[index] = corrected
    return projected, max_displacement


def reconstruct_result(result: BananaResult, rest_world_m: np.ndarray,
                       source_faces: np.ndarray, root_ids: np.ndarray, *,
                       max_ratio: float = 1.8, iterations: int = 20
                       ) -> BananaResult:
    if result.physics_world_m is None:
        raise ValueError("source reconstruction requires a saved coarse physics trajectory")
    limiter = EdgeStrainLimiter(rest_world_m, source_faces, root_ids,
                                max_ratio=max_ratio, iterations=iterations)
    before = max(float(limiter.ratios(frame).max()) for frame in result.peel_world_m)
    projected, displacement = project_source_frames(
        result.peel_world_m, rest_world_m, source_faces, root_ids,
        max_ratio=max_ratio, iterations=iterations)
    after = max(float(limiter.ratios(frame).max()) for frame in projected)
    core_gap = np.asarray([
        cKDTree(body[:3842]).query(peel)[0].min()
        for body, peel in zip(result.body_world_m, projected)], dtype=np.float64)
    provenance = {**result.provenance, "source_render_reconstruction": {
        "method": "source-edge position projection after coarse simulation",
        "max_edge_ratio": max_ratio,
        "iterations": iterations,
        "peak_edge_ratio_before": before,
        "peak_edge_ratio_after": after,
        "max_vertex_displacement_m": displacement,
        "coarse_physics_unchanged": True}}
    reconstructed = replace(result, peel_world_m=projected,
                            min_core_vertex_gap_m=core_gap,
                            provenance=provenance)
    reconstructed.validate()
    return reconstructed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True,
                        help="Directory containing the solved banana result")
    parser.add_argument("--mesh", type=Path, required=True,
                        help="NPZ containing source_world and source_faces")
    parser.add_argument("--roles", type=Path, required=True,
                        help="Reviewed banana role JSON containing root_ids")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-ratio", type=float, default=1.8)
    parser.add_argument("--iterations", type=int, default=20)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    result = BananaResult.load(args.source)
    with np.load(args.mesh, allow_pickle=False) as mesh:
        rest = mesh["source_world"]
        faces = mesh["source_faces"]
    roles = json.loads(args.roles.read_text(encoding="utf-8"))
    reconstructed = reconstruct_result(result, rest, faces,
                                       np.asarray(roles["root_ids"]),
                                       max_ratio=args.max_ratio,
                                       iterations=args.iterations)
    reconstructed.provenance["source_render_reconstruction"].update({
        "source_result_sha256": hashlib.sha256(
            (args.source / "banana_result.npz").read_bytes()).hexdigest(),
        "mesh_asset_sha256": hashlib.sha256(args.mesh.read_bytes()).hexdigest()})
    reconstructed.save(args.output)
    print("RECONSTRUCTED", args.output,
          reconstructed.provenance["source_render_reconstruction"], flush=True)


if __name__ == "__main__":
    main()
