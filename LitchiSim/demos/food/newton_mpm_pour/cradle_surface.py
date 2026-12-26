"""Observation kernels for the two liquid-transfer films. Physics reads none of these fields."""

from __future__ import annotations

from itertools import product

import numpy as np
import trimesh
from scipy.ndimage import map_coordinates, maximum_filter
from scipy.spatial.transform import Rotation
from scipy.special import ndtr

from .stage import surface_with_audit


def _particles(field, coords, voxel, sigma, iso, bulk):
    """Compact spherical support for sparse spray, in the same field as the bulk.

    At any marker, trilinear interpolation of squared distance on its eight
    enclosing nodes is sum(f_i * (1 - f_i)) <= 3/4, in voxel units. Taking
    the maximum with this parabolic kernel at each of the nodes preserves
    the center even for an isolated marker exactly at a voxel midpoint.
    """
    # At this pitch, a 1.25-voxel parabola gives a typical isolated
    # triangulated drop close to one rest volume. Its volume still depends
    # on subvoxel phase. Use a symmetric stencil to avoid grid bias.
    # Fade out compact support inside the resolved bulk so that microscopic
    # oscillations near a wall cannot make a pebbled interface against glass.
    gain = np.clip(3.0 - 2.0 * bulk / iso, 0.0, 1.0)
    i = np.rint(coords).astype(int)
    r = 1.25
    for bit in product((-1, 0, 1), repeat=3):
        nodes = i + bit
        dist2 = np.sum(np.square(nodes - coords), axis=1)
        compact = iso * (1 + (r * r - dist2) * voxel / (2 * r * sigma))
        np.maximum.at(field, tuple(nodes.T), gain * compact)
    return r * voxel, iso * (1 + (r * r - 0.75) * voxel / (2 * r * sigma))


def _vessels(field, origin, voxel, sigma, iso, poses, dims):
    """Normalize truncated support at a conical cup wall and bound it by the glass."""
    height = dims["height"]
    bottom = dims["bottom_thickness"]
    r0 = dims["inner_radius_bottom"]
    slope = (dims["inner_radius_top"] - r0) / (height - bottom)
    r_outer = dims["radius_bottom"]
    outer_slope = (dims["radius_top"] - r_outer) / height
    clearance = dims["particle_clearance"]
    idx = np.nonzero(field > 0.035 * iso)
    xyz = np.column_stack(idx).astype(np.float32) * voxel + np.asarray(
        origin, np.float32
    )
    density = field[idx]
    for pose in poses:
        rot = Rotation.from_quat(pose[3:]).as_matrix().astype(np.float32)
        x, y, z = ((xyz - np.asarray(pose[:3], np.float32)) @ rot).T
        rho = np.sqrt(x * x + y * y)
        radial = (r0 + slope * (z - bottom) - rho) / np.hypot(1.0, slope)
        base = z - bottom
        solid = np.maximum.reduce(
            [np.minimum(radial, base), z - height, rho - r_outer - outer_slope * z, -z]
        )
        inside = (z < height) & (z > bottom) & (radial > 0.0)
        # Plane approximation for the two truncated halves of the Gaussian,
        # tapering toward the rim where a moving jet can leave the cup.
        blend = np.clip((height - z[inside]) / (2 * sigma), 0.0, 1.0)
        support = ndtr((radial[inside] - clearance) / sigma) * ndtr(
            (base[inside] - clearance) / sigma
        )
        density[inside] /= 1.0 - blend * (1.0 - np.maximum(0.18, support))
        np.minimum(
            density, iso * np.maximum(0.0, 1.0 + (solid - 0.0001) / voxel), out=density
        )
    field[idx] = density


def _piece(points, volume, cfg, source, target):
    """All markers remain at measured positions. The output is display geometry only."""
    dx = cfg["particles"]["grid_spacing"]
    poses = [source, target]
    if "second" in cfg["cups"]:
        poses.append(np.r_[cfg["cups"]["second"], 0.0, 0.0, 0.0, 1.0])

    def reconstruct(field, origin, coords, voxel, sigma, iso):
        # Thin sheets have few markers on the normal side. Normalize the
        # display density by the strongest resolved support in the immediate
        # neighborhood, capped to keep isolated droplets discrete. A free
        # surface attached to bulk liquid needs no extra support. The
        # original splat integral and all physical fields are unchanged.
        radius = int(np.ceil(1.5 * sigma / voxel))
        peak = maximum_filter(field, size=radius * 2 + 1, mode="constant")
        field *= np.clip(0.61 / np.maximum(peak, 0.1), 1.0, 3.8)
        del peak
        _vessels(field, origin, voxel, sigma, iso, poses, cfg["cups"]["collision"])
        bulk = map_coordinates(
            field, coords.T, order=1, mode="constant", prefilter=False
        )
        radius, bound = _particles(field, coords, voxel, sigma, iso, bulk)
        return {
            "isolated_particle_center_field_lower_bound": bound,
            "orientation": "outward marching cubes on vessel-normalized field plus compact marker support",
            "volume_boundary": "Display mesh volume only. Splat integral uses the original Gaussian field.",
            "centers_requiring_compact_support": int(np.count_nonzero(bulk < iso)),
            "kernel": {
                "voxel_m": voxel,
                "sigma_m": sigma,
                "iso": iso,
                "compact_radius_m": radius,
                "maximum_thin_support_gain": 3.8,
            },
        }

    return surface_with_audit(
        points,
        volume,
        voxel_m=0.625 * dx,
        sigma_m=1.45 * dx,
        iso=0.275,
        require_center_coverage=True,
        require_closed_surface=True,
        max_grid_cells=50_000_000,
        display_kernel=reconstruct,
    )


def _indices(points, dx):
    # Split only across empty slabs wider than twice the support of the
    # splat, convolution and display-neighborhood filter combined. All
    # subgrids are aligned to the same world origin by _density_field.
    if len(points) < 2 or np.ptp(points, axis=0).max() < 0.38:
        yield np.arange(len(points))
        return
    limit = 22 * dx
    queue = [np.arange(len(points))]
    while queue:
        ids = queue.pop()
        for axis in np.argsort(np.ptp(points[ids], axis=0))[::-1]:
            order = ids[np.argsort(points[ids, axis])]
            gaps = np.diff(points[order, axis].astype(np.float64))
            if len(gaps) and gaps.max() > limit:
                i = gaps.argmax() + 1
                queue.extend([order[:i], order[i:]])
                break
        else:
            yield np.sort(ids)


def water_surface(points, volume, cfg, source, target):
    """Retain even distant individual droplets without allocating empty space."""
    groups = list(_indices(points, cfg["particles"]["grid_spacing"]))
    if len(groups) == 1:
        return _piece(points, volume, cfg, source, target)
    parts = []
    spans = []
    for ids in groups:
        mesh, s = _piece(points[ids], volume, cfg, source, target)
        s["minimum_center_field_particle_id"] = int(
            ids[s["minimum_center_field_particle_id"]]
        )
        parts.append(mesh)
        spans.append(s)
    mesh = trimesh.util.concatenate(parts)
    if not (mesh.is_watertight and mesh.is_winding_consistent):
        raise ValueError("disjoint display domains did not yield closed surfaces")
    audit = dict(spans[0])
    for k in (
        "sampled_particle_count",
        "contributing_particle_count",
        "covered_particle_centers",
        "centers_requiring_compact_support",
        "splat_integral_volume_m3",
        "surface_volume_m3",
        "mass_rest_volume_m3",
        "signed_surface_volume_m3",
        "density_grid_cells",
        "density_grid_float32_bytes",
        "estimated_gaussian_input_output_float_bytes",
    ):
        audit[k] = sum(s[k] for s in spans)
    if audit["density_grid_cells"] > audit["max_grid_cells"]:
        raise ValueError("aggregate display density exceeds grid cap")
    audit.pop("center_field_quantiles")
    audit["minimum_center_field_particle_id"] = min(
        spans, key=lambda s: s["center_field_quantiles"][0]
    )["minimum_center_field_particle_id"]
    audit["field_peak"] = max(s["field_peak"] for s in spans)
    audit["density_grid_shape"] = [s["density_grid_shape"] for s in spans]
    audit["triangulation"] = sorted({s["triangulation"] for s in spans})
    audit["separate_domains"] = spans
    return mesh, audit
