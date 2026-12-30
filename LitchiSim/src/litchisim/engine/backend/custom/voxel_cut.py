"""Reusable runtime topology changes for cuttable rigid meshes on Warp.

Newton deliberately treats collision topology as immutable.  ``WarpRigidCut``
therefore owns the object volume while a cut is in progress: a persistent Warp
voxel field records the swept blade edge, Warp Marching Cubes rebuilds the
closed boundary, and CUDA six-face connectivity decides when the occupied volume
has actually become disconnected.  Only then are two independent rigid states
created.  This avoids both a pre-cut fragment tree and a contact-time mesh
swap.

The one-time conversion of an imported triangle scan to a signed voxel field
uses trimesh/scipy.  All mutable state and all per-frame topology/rigid-state
updates live in Warp arrays and kernels.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
import trimesh
import warp as wp
from warp.geometry import IsoSurfaceMarchingCubes

from .voxel_components import VoxelComponents


def watertight_voxel_remesh(
    mesh: trimesh.Trimesh, *, pitch: float
) -> trimesh.Trimesh:
    """Close an imported/open scan before creating its mutable Warp field."""

    pitch = float(pitch)
    if not np.isfinite(pitch) or pitch <= 0.0:
        raise ValueError("voxel pitch must be finite and positive")
    if not isinstance(mesh, trimesh.Trimesh) or len(mesh.faces) == 0:
        raise ValueError("voxel remeshing requires a non-empty triangle mesh")
    if not np.isfinite(mesh.vertices).all():
        raise ValueError("mesh vertices must be finite")
    voxels = mesh.voxelized(pitch=pitch).fill()
    if voxels.filled_count == 0:
        raise ValueError("voxel remeshing produced an empty volume")
    result = voxels.marching_cubes
    result.apply_transform(voxels.transform)
    result.remove_unreferenced_vertices()
    trimesh.repair.fix_normals(result, multibody=True)
    if not result.is_watertight or not result.is_winding_consistent:
        raise ValueError("voxel remeshing did not produce a closed manifold")
    return result


@wp.func
def _point_segment_distance_sq(point: wp.vec3, a: wp.vec3, b: wp.vec3):
    edge = b - a
    denominator = wp.dot(edge, edge)
    alpha = float(0.0)
    if denominator > 1.0e-16:
        alpha = wp.clamp(wp.dot(point - a, edge) / denominator, 0.0, 1.0)
    delta = point - (a + alpha * edge)
    return wp.dot(delta, delta)


@wp.kernel(enable_backward=False)
def _sweep_frame(edges: wp.array3d(dtype=wp.vec3), normal: wp.array(dtype=wp.vec3),
                 status: wp.array2d(dtype=int), active: wp.array(dtype=int)):
    # Keep the final non-degenerate segment normal for piece activation.
    # Reject the entire input before any segment changes the volume.
    e = wp.tid()
    status[e, 0] = 0
    status[e, 1] = 0
    if status[e, 2] != 0 or (active and active[e] == 0):
        return
    value = normal[e]
    for i in range(edges.shape[2]):
        a, b = edges[e, 0, i], edges[e, 1, i]
        if not wp.isfinite(a) or not wp.isfinite(b):
            status[e, 2] = 1
            return
        if i > 0:
            c, d = edges[e, 0, i-1], edges[e, 1, i-1]
            along = 0.5 * ((a-c) + (b-d))
            travel = 0.5 * ((b+d) - (a+c))
            n = wp.cross(along, travel)
            if wp.length(n) > 1.0e-8:
                value = wp.normalize(n)
    normal[e] = value


@wp.func
def sweep_distance(
    point: wp.vec3,
    previous_a: wp.vec3,
    previous_b: wp.vec3,
    current_a: wp.vec3,
    current_b: wp.vec3,
    radius: float,
    sweep_samples: int,
):
    """Minimum signed distance to a blade segment at uniformly sampled times."""
    minimum_distance_sq = float(1.0e20)
    denominator = float(wp.max(sweep_samples - 1, 1))
    for sample in range(sweep_samples):
        alpha = float(sample) / denominator
        a = previous_a + alpha * (current_a - previous_a)
        b = previous_b + alpha * (current_b - previous_b)
        distance_sq = _point_segment_distance_sq(point, a, b)
        minimum_distance_sq = wp.min(minimum_distance_sq, distance_sq)
    return wp.sqrt(minimum_distance_sq) - radius


@wp.kernel
def _accumulate_blade_sweep(
    body_field: wp.array(dtype=float),
    removed: wp.array(dtype=int),
    edge: int,
    cut_distance: wp.array2d(dtype=float),
    origin: wp.vec3,
    spacing: float,
    ny: int,
    nz: int,
    edges: wp.array3d(dtype=wp.vec3),
    radius: float,
    sweep_samples: int,
    changed: wp.array2d(dtype=wp.int32),
    samples: wp.array2d(dtype=wp.vec3),
    active: wp.array(dtype=int),
    removal: wp.array2d(dtype=int),
):
    e, tid = wp.tid()
    if active and active[e] == 0:
        return
    if changed[e, 2] != 0 or body_field[tid] < -2.0 * spacing:
        return
    previous_a, previous_b = edges[e, 0, edge-1], edges[e, 0, edge]
    current_a, current_b = edges[e, 1, edge-1], edges[e, 1, edge]
    point = wp.vec3()
    if samples:
        point = samples[e, tid]
    else:
        plane = ny * nz
        i = tid // plane
        remainder = tid - i * plane
        j = remainder // nz
        k = remainder - j * nz
        point = origin + spacing * wp.vec3(float(i), float(j), float(k))
    # All interpolated segments lie inside the four-endpoint bounds.
    # Only cull strict misses well outside the float32 rounding interval.
    low = wp.min(wp.min(previous_a, previous_b), wp.min(current_a, current_b))
    high = wp.max(wp.max(previous_a, previous_b), wp.max(current_a, current_b))
    offset = wp.max(wp.vec3(), wp.max(low - point, point - high))
    old = cut_distance[e, tid]
    scale = wp.max(wp.abs(low), wp.abs(high))
    margin = 4.e-6 * (1.0 + radius + wp.max(scale[0], wp.max(scale[1], scale[2])))
    limit = old + radius + margin
    if wp.dot(offset, offset) > limit * limit:
        return
    distance = sweep_distance(
        point, previous_a, previous_b, current_a, current_b, radius, sweep_samples
    )
    if distance < old:
        cut_distance[e, tid] = distance
        if body_field[tid] > 0.0 and distance < spacing:
            wp.atomic_add(changed, e, 0, 1)
            wp.atomic_max(changed, e, 1, edge)
            if old >= 0.0 and distance < 0.0:
                wp.atomic_add(removed, e, 1)
                if removal:
                    # The old-distance crossing counts each voxel exactly
                    # once even where successive blade segments overlap.
                    wp.atomic_add(removal, e, 0, 1)
                    wp.atomic_add(removal, e, 1, tid // (ny * nz))
                    wp.atomic_add(removal, e, 2, (tid // nz) % ny)
                    wp.atomic_add(removal, e, 3, tid % nz)


@wp.kernel
def _combine_cut_field(
    body_field: wp.array(dtype=float),
    cut_distance: wp.array2d(dtype=float),
    combined_field: wp.array2d(dtype=float),
    changed: wp.array2d(dtype=int),
    edge: int,
):
    # Preserve the snapshot from the last edge that touched material.
    # A later miss can still update distant values in cut_distance.
    e, tid = wp.tid()
    if changed[e, 1] != edge:
        return
    # Both fields are in metres, positive in retained material. Continuous
    # distances locate the cut between grid samples instead of snapping its
    # surface to the occupied/removed voxel boundary.
    combined_field[e, tid] = wp.min(body_field[tid], cut_distance[e, tid])


class VoxelSweeps:
    """Independent cut fields over one undeformed CUDA voxel volume.

    Pass edges with shape (worlds, 2, points) in the same frame as the
    shared signed distance field. Each row stores the last committed field
    separately from the evolving distance to the tool. Read status only
    at an observation or topology boundary. Invalid rows are frozen until
    reset. The combined array can directly feed VoxelComponents.compute.
    """

    def __init__(self, body_field, dimensions, origin, spacing, *, worlds=1):
        if body_field.dtype != wp.float32 or not body_field.device.is_cuda or body_field.ndim != 1:
            raise ValueError("expected a flat float32 CUDA signed distance field")
        if type(worlds) is not int or worlds < 1 or worlds >= 2**31:
            raise ValueError("expected a positive world count within int32")
        if len(dimensions) != 3 or any(int(x) != x or x < 1 for x in dimensions):
            raise ValueError("expected three positive grid dimensions")
        size = int(np.prod(dimensions, dtype=object))
        if size >= 2**31 or body_field.shape != (size,):
            raise ValueError("field size must match the grid and fit in one signed index")
        if np.shape(origin) != (3,) or not np.isfinite(origin).all() or not np.isfinite(spacing) or spacing <= 0:
            raise ValueError("expected a finite grid origin and positive finite spacing")
        self.body = body_field
        self.device = d = body_field.device
        self.shape = worlds, size
        self.origin = wp.vec3(*origin)
        self.spacing = float(spacing)
        self.ny, self.nz = int(dimensions[1]), int(dimensions[2])
        self.distance = wp.empty(self.shape, dtype=float, device=d)
        self.combined = wp.empty(self.shape, dtype=float, device=d)
        self.removed = wp.empty(worlds, dtype=int, device=d)
        self.normal = wp.empty(worlds, dtype=wp.vec3, device=d)
        self.status = wp.empty((worlds, 3), dtype=int, device=d)
        self.reset()

    def reset(self):
        self.normal.fill_(wp.vec3(1., 0., 0.))
        self.removed.zero_()
        self.status.zero_()
        self.distance.fill_(1.e6)
        self._combine(0)

    def _combine(self, edge):
        wp.launch(_combine_cut_field, self.shape, inputs=[
            self.body, self.distance, self.combined, self.status, edge,
        ], device=self.device)

    def advance(self, edges, *, radius: float, sweep_samples: int = 8, points=None,
                active=None, removal=None):
        """Enqueue all segments. Status gives count, last active segment and invalid input.

        An optional int32 active mask disables entire worlds without changing
        their history. Their per-step counts and last active edge become zero.
        By default distances are measured on the uniform material grid. For
        deforming material, supply current CUDA vec3 sample positions shaped
        like the per-world field, in the same frame as the edges. Material
        indices stay fixed. The accumulated field is a history of closest
        approaches, not an instantaneous signed distance in spatial coordinates.

        Optional int32 removal[world,4] receives count, sum(i), sum(j), sum(k)
        for newly crossed material samples in this call. These moments refer
        to undeformed grid indices, even if sample positions are supplied.
        """
        if points is not None and (
            not isinstance(points, wp.array) or points.device != self.device
            or points.dtype != wp.vec3 or points.shape != self.shape
        ):
            raise ValueError("expected one CUDA vec3 point per material sample per world")
        if (not isinstance(edges, wp.array) or edges.ndim != 3 or edges.dtype != wp.vec3
                or edges.device != self.device or edges.shape[:2] != (self.shape[0], 2) or edges.shape[2] < 2):
            raise ValueError("expected CUDA vec3 positions shaped (worlds, 2, points)")
        samples = int(sweep_samples)
        radius = float(radius)
        if not np.isfinite(radius) or radius <= 0. or samples < 2:
            raise ValueError("positive finite radius and at least two samples required")
        if active is not None and (active.device != self.device or active.dtype != wp.int32
                                   or active.shape != (self.shape[0],)):
            raise ValueError("expected a CUDA int32 sweep mask per world")
        if removal is not None:
            largest = max(self.shape[1] // (self.ny * self.nz), self.ny, self.nz)
            if (not isinstance(removal, wp.array) or removal.device != self.device
                    or removal.dtype != wp.int32 or removal.shape != (self.shape[0], 4)
                    or self.shape[1] * largest >= 2**31):
                raise ValueError("expected int32 removal moments within grid index capacity")
            removal.zero_()
        wp.launch(_sweep_frame, self.shape[0], inputs=[edges, self.normal, self.status, active], device=self.device)
        for i in range(1, edges.shape[2]):
            wp.launch(_accumulate_blade_sweep, self.shape, inputs=[
                self.body, self.removed, i, self.distance, self.origin, self.spacing, self.ny, self.nz,
                edges, radius, samples, self.status, points, active, removal,
            ], device=self.device)
            self._combine(i)


@wp.kernel
def _label_surface_vertices(
    vertices: wp.array(dtype=wp.vec3),
    labels: wp.array(dtype=wp.int32),
    origin: wp.vec3,
    inv_spacing: float,
    nx: int,
    ny: int,
    nz: int,
    vertex_labels: wp.array(dtype=wp.int32),
):
    tid = wp.tid()
    grid = (vertices[tid] - origin) * inv_spacing
    center_i = int(wp.round(grid[0]))
    center_j = int(wp.round(grid[1]))
    center_k = int(wp.round(grid[2]))
    label = int(-1)
    nearest_distance_sq = float(1.e20)
    for di in range(-1, 2):
        i = center_i + di
        if i < 0 or i >= nx:
            continue
        for dj in range(-1, 2):
            j = center_j + dj
            if j < 0 or j >= ny:
                continue
            for dk in range(-1, 2):
                k = center_k + dk
                if k < 0 or k >= nz:
                    continue
                candidate = labels[(i * ny + j) * nz + k]
                delta = grid - wp.vec3(float(i), float(j), float(k))
                distance_sq = wp.dot(delta, delta)
                if candidate >= 0 and distance_sq < nearest_distance_sq:
                    label = candidate
                    nearest_distance_sq = distance_sq
    vertex_labels[tid] = label


@wp.kernel
def _classify_surface_colors(
    vertices: wp.array(dtype=wp.vec3),
    body_field: wp.array(dtype=float),
    origin: wp.vec3,
    inv_spacing: float,
    nx: int,
    ny: int,
    nz: int,
    flesh_depth: float,
    peel_color: wp.vec3,
    flesh_color: wp.vec3,
    colors: wp.array(dtype=wp.vec3),
    cut_surface: wp.array(dtype=wp.int32),
):
    tid = wp.tid()
    grid = (vertices[tid] - origin) * inv_spacing
    i = wp.clamp(int(wp.round(grid[0])), 0, nx - 1)
    j = wp.clamp(int(wp.round(grid[1])), 0, ny - 1)
    k = wp.clamp(int(wp.round(grid[2])), 0, nz - 1)
    if body_field[(i * ny + j) * nz + k] > flesh_depth:
        colors[tid] = flesh_color
        cut_surface[tid] = 1
    else:
        colors[tid] = peel_color
        cut_surface[tid] = 0


@wp.kernel
def _transform_piece_vertices(
    rest_vertices: wp.array(dtype=wp.vec3),
    piece_ids: wp.array(dtype=wp.int32),
    positions: wp.array(dtype=wp.vec3),
    rotations: wp.array(dtype=wp.quat),
    world_vertices: wp.array(dtype=wp.vec3),
):
    tid = wp.tid()
    piece = piece_ids[tid]
    world_vertices[tid] = positions[piece] + wp.quat_rotate(
        rotations[piece], rest_vertices[tid]
    )


@wp.kernel
def _piece_support_z(
    vertices: wp.array(dtype=wp.vec3),
    piece_ids: wp.array(dtype=wp.int32),
    support_z: wp.array(dtype=float),
):
    tid = wp.tid()
    wp.atomic_min(support_z, piece_ids[tid], vertices[tid][2])


@wp.kernel
def _integrate_piece_states(
    positions: wp.array(dtype=wp.vec3),
    rotations: wp.array(dtype=wp.quat),
    linear_velocities: wp.array(dtype=wp.vec3),
    angular_velocities: wp.array(dtype=wp.vec3),
    support_z: wp.array(dtype=float),
    gravity: wp.vec3,
    board_top: float,
    restitution: float,
    friction: float,
    linear_damping: float,
    angular_damping: float,
    dt: float,
):
    tid = wp.tid()
    velocity = linear_velocities[tid] + gravity * dt
    angular = angular_velocities[tid] * wp.max(0.0, 1.0 - angular_damping * dt)
    position = positions[tid] + velocity * dt
    rotation = wp.normalize(
        rotations[tid]
        + wp.quat(angular, 0.0) * rotations[tid] * (0.5 * dt)
    )
    predicted_support = support_z[tid] + velocity[2] * dt
    if predicted_support < board_top:
        position = wp.vec3(position[0], position[1], position[2] + board_top - predicted_support)
        if velocity[2] < 0.0:
            velocity = wp.vec3(
                velocity[0] * wp.max(0.0, 1.0 - friction * dt),
                velocity[1] * wp.max(0.0, 1.0 - friction * dt),
                -restitution * velocity[2],
            )
        angular *= wp.max(0.0, 1.0 - 2.0 * friction * dt)
    velocity *= wp.max(0.0, 1.0 - linear_damping * dt)
    positions[tid] = position
    rotations[tid] = rotation
    linear_velocities[tid] = velocity
    angular_velocities[tid] = angular


@dataclass(frozen=True)
class ComponentInfo:
    """One occupied Warp voxel component."""

    label: int
    voxel_count: int


@dataclass
class WarpRigidCut:
    """A dynamically cuttable rigid volume backed by Warp fields."""

    mesh: trimesh.Trimesh
    voxel_size: float
    padding_cells: int = 3
    peel_color: tuple[float, float, float] = (0.72, 0.055, 0.085)
    flesh_color: tuple[float, float, float] = (1.0, 0.94, 0.68)
    outer_color_points: np.ndarray | None = None
    outer_point_colors: np.ndarray | None = None
    device: str | wp.context.Device | None = None

    dimensions: tuple[int, int, int] = field(init=False)
    bounds_lower: np.ndarray = field(init=False)
    bounds_upper: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.mesh, trimesh.Trimesh) or len(self.mesh.faces) == 0:
            raise ValueError("mesh must be a non-empty trimesh")
        if not np.isfinite(self.mesh.vertices).all():
            raise ValueError("mesh vertices must be finite")
        self.voxel_size = float(self.voxel_size)
        if not np.isfinite(self.voxel_size) or self.voxel_size <= 0.0:
            raise ValueError("voxel_size must be finite and positive")
        if int(self.padding_cells) < 2:
            raise ValueError("padding_cells must be at least two")
        self.padding_cells = int(self.padding_cells)
        if (self.outer_color_points is None) != (self.outer_point_colors is None):
            raise ValueError(
                "outer_color_points and outer_point_colors must be provided together"
            )
        self._outer_color_tree: cKDTree | None = None
        self._outer_point_colors: np.ndarray | None = None
        if self.outer_color_points is not None:
            color_points = np.asarray(self.outer_color_points, dtype=np.float32)
            point_colors = np.asarray(self.outer_point_colors, dtype=np.float32)
            if color_points.ndim != 2 or color_points.shape[1] != 3:
                raise ValueError("outer_color_points must have shape (N, 3)")
            if point_colors.shape != color_points.shape:
                raise ValueError("outer_point_colors must have shape (N, 3)")
            if not np.isfinite(color_points).all() or not np.isfinite(
                point_colors
            ).all():
                raise ValueError("outer texture samples must be finite")
            self._outer_color_tree = cKDTree(color_points)
            self._outer_point_colors = np.clip(point_colors, 0.0, 1.0)
        self.device = wp.get_device(self.device)

        if not self.device.is_cuda:
            raise ValueError("WarpRigidCut requires CUDA")

        voxelized = self.mesh.voxelized(pitch=self.voxel_size).fill()
        points = np.asarray(voxelized.points, dtype=np.float64)
        if len(points) == 0:
            raise ValueError("voxelization produced no occupied cells")
        minimum = points.min(axis=0) - self.padding_cells * self.voxel_size
        maximum = points.max(axis=0) + self.padding_cells * self.voxel_size
        dimensions = np.rint((maximum - minimum) / self.voxel_size).astype(np.int32) + 1
        dimensions = np.maximum(dimensions, 5)
        occupancy = np.zeros(tuple(int(value) for value in dimensions), dtype=bool)
        indices = np.rint((points - minimum) / self.voxel_size).astype(np.int32)
        valid = np.all((indices >= 0) & (indices < dimensions[None, :]), axis=1)
        occupancy[tuple(indices[valid].T)] = True
        occupancy = ndimage.binary_fill_holes(occupancy)
        inside_distance = ndimage.distance_transform_edt(occupancy) * self.voxel_size
        outside_distance = ndimage.distance_transform_edt(~occupancy) * self.voxel_size
        signed_field = (inside_distance - outside_distance).astype(np.float32)

        self.dimensions = tuple(int(value) for value in dimensions)
        self.bounds_lower = minimum.astype(np.float32)
        self.bounds_upper = (
            minimum + (dimensions.astype(np.float64) - 1.0) * self.voxel_size
        ).astype(np.float32)
        self._initial_inside_count = int(np.count_nonzero(signed_field > 0.0))
        # Keep one immutable host copy for replicated RL backends.  Training
        # environments share this field and allocate only their mutable cut
        # masks on the accelerator, avoiding one voxelization and one signed
        # distance transform per environment.
        self._initial_body_field = np.ascontiguousarray(
            signed_field.reshape(-1), dtype=np.float32
        )
        cell_count = int(np.prod(dimensions, dtype=np.int64))
        self._body_field = wp.array(
            self._initial_body_field, dtype=float, device=self.device
        )
        self._sweeps = VoxelSweeps(self._body_field, self.dimensions, self.bounds_lower, self.voxel_size)
        self._removed = self._sweeps.removed
        self._cut_distance = self._sweeps.distance.flatten()
        self._combined_field = self._sweeps.combined.flatten()
        self._combined_grid = self._combined_field.reshape(self.dimensions)
        self._marching_cubes = IsoSurfaceMarchingCubes(
            *self.dimensions,
            lower=tuple(float(value) for value in self.bounds_lower),
            upper=tuple(float(value) for value in self.bounds_upper),
        )
        self._labels = wp.empty(cell_count, dtype=wp.int32, device=self.device)
        # In a rectangular grid at most ceil(N/2) singleton components
        # fit (pair consecutive cells on a serpentine path).
        self._connectivity = VoxelComponents(
            self.dimensions, capacity=(cell_count + 1) // 2, device=self.device
        )
        self._last_components: tuple[ComponentInfo, ...] | None = None
        self._sweep_graph = None
        self._sweep_key = None
        self._separated = False
        self._piece_positions = None
        self._piece_rotations = None
        self._piece_linear_velocities = None
        self._piece_angular_velocities = None
        self._rest_vertices = None
        self._piece_ids = None
        self._world_vertices = None
        self._support_z = None
        self._rebuild_surface()

    @property
    def separated(self) -> bool:
        return bool(self._separated)

    @property
    def removed_voxel_count(self) -> int:
        return int(self._removed.numpy()[0])

    @property
    def initial_inside_voxel_count(self) -> int:
        return self._initial_inside_count

    @property
    def initial_body_field(self) -> np.ndarray:
        """Immutable signed voxel field used to create batched RL replicas."""

        return self._initial_body_field

    @property
    def piece_positions(self) -> np.ndarray:
        if self._piece_positions is None:
            return np.zeros((0, 3), dtype=np.float32)
        return self._piece_positions.numpy().astype(np.float32, copy=False)

    @property
    def piece_separation(self) -> float:
        positions = self.piece_positions
        if len(positions) < 2:
            return 0.0
        return float(np.linalg.norm(positions[0] - positions[1]))

    def _rebuild_surface(self) -> None:
        self._last_components = None
        self._marching_cubes.surface(self._combined_grid, threshold=0.0)
        # Keep the active mesh on CUDA. A display frame or an explicit
        # collision handoff may never request intermediate host surfaces.
        for key in ("_material_vertices", "vertices", "faces", "vertex_colors"):
            self.__dict__.pop(key, None)

    @property
    def device_vertices(self):
        """Current material vertices, or the moved vertices after activation."""
        return self._world_vertices if self.separated else self._marching_cubes.verts

    @cached_property
    def _material_vertices(self) -> np.ndarray:
        return self._marching_cubes.verts.numpy().astype(np.float32, copy=False)

    @cached_property
    def vertices(self) -> np.ndarray:
        """Read back the current geometry on demand, once per change."""
        if self.separated:
            return self.device_vertices.numpy().astype(np.float32, copy=False)
        return self._material_vertices

    @cached_property
    def faces(self) -> np.ndarray:
        return self._marching_cubes.indices.numpy().astype(np.int32, copy=False).reshape(-1, 3)

    @cached_property
    def vertex_colors(self) -> np.ndarray:
        """Display attributes follow the material even if pieces have moved."""
        size = len(self._marching_cubes.verts)
        if not size:
            return np.zeros((0, 3), dtype=np.float32)
        colors = wp.empty(size, dtype=wp.vec3, device=self.device)
        cut_surface = wp.empty(size, dtype=wp.int32, device=self.device)
        wp.launch(
            _classify_surface_colors,
            dim=size,
            inputs=[
                self._marching_cubes.verts,
                self._body_field,
                wp.vec3(*[float(value) for value in self.bounds_lower]),
                1.0 / self.voxel_size,
                self.dimensions[0],
                self.dimensions[1],
                self.dimensions[2],
                1.25 * self.voxel_size,
                wp.vec3(*[float(value) for value in self.peel_color]),
                wp.vec3(*[float(value) for value in self.flesh_color]),
                colors,
                cut_surface,
            ],
            device=self.device,
        )
        values = colors.numpy().astype(np.float32, copy=False)
        if self._outer_color_tree is not None:
            outer_mask = cut_surface.numpy() == 0
            if np.any(outer_mask):
                _, nearest = self._outer_color_tree.query(self._material_vertices[outer_mask])
                values[outer_mask] = self._outer_point_colors[
                    np.asarray(nearest, dtype=np.int64)
                ]
        return values

    def apply_blade_sweep(
        self,
        previous_edge: np.ndarray,
        current_edge: np.ndarray,
        *,
        radius: float,
        sweep_samples: int = 8,
    ) -> int:
        """Subtract one swept cutting-edge capsule and rebuild if it changed."""

        if self.separated:
            return 0
        previous = np.asarray(previous_edge, dtype=np.float32)
        current = np.asarray(current_edge, dtype=np.float32)
        if previous.shape != (2, 3) or current.shape != (2, 3):
            raise ValueError("blade edges must have shape (2, 3)")
        return self.apply_polyline_sweep(
            previous, current, radius=radius, sweep_samples=sweep_samples
        )

    def apply_polyline_sweep(
        self,
        previous_edge: np.ndarray,
        current_edge: np.ndarray,
        *,
        radius: float,
        sweep_samples: int = 8,
    ) -> int:
        """Apply consecutive edges in order and rebuild only the visible surface."""
        if self.separated:
            return 0
        a = np.asarray(previous_edge, dtype=np.float32)
        b = np.asarray(current_edge, dtype=np.float32)
        if a.shape != b.shape or a.ndim != 2 or a.shape[1] != 3 or len(a) < 2:
            raise ValueError("matching Nx3 cutting polylines are required")
        radius = float(radius)
        if not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError("blade edges must be finite")
        if not np.isfinite(radius) or radius <= 0.0:
            raise ValueError("cut radius must be finite and positive")
        if int(sweep_samples) < 2:
            raise ValueError("sweep_samples must be at least two")

        edges = wp.array(np.stack((a, b)), dtype=wp.vec3, device=self.device)
        return self.apply_device_polyline_sweep(edges, radius=radius, sweep_samples=sweep_samples)

    def apply_device_polyline_sweep(self, edges, *, radius: float, sweep_samples: int = 8) -> int:
        """Cut with two rows of material-frame positions on this volume's CUDA device.

        Reuse a stable input array to replay the ordered distance updates.
        Observe the topology decision once, after all segments have run.
        """
        if self.separated:
            return 0
        if not isinstance(edges, wp.array) or edges.dtype != wp.vec3 or edges.ndim != 2:
            raise ValueError("expected an array of vec3 material positions")
        if not edges.is_contiguous or edges.device != self.device or edges.shape[0] != 2 or edges.shape[1] < 2:
            raise ValueError("expected two matching polylines on the volume device")
        radius = float(radius)
        samples = int(sweep_samples)
        if not np.isfinite(radius) or radius <= 0.0 or samples < 2:
            raise ValueError("positive finite radius and at least two samples required")

        # Retain the actual array, not just its address. Allocators can reuse
        # an address with a different shape or strides after a topology edit.
        if self._sweep_key is None or self._sweep_key[0] is not edges or self._sweep_key[1:] != (radius, samples):
            self._sweep_key = (edges, radius, samples)
            self._sweep_graph = None
            self._sweep(edges, radius, samples)
        else:
            if self._sweep_graph is None:
                with wp.ScopedCapture(device=self.device) as capture:
                    self._sweep(edges, radius, samples)
                self._sweep_graph = capture.graph
            wp.capture_launch(self._sweep_graph)

        changed, _, invalid = self._sweeps.status.numpy()[0]
        if invalid:
            self._sweeps.status.zero_()
            raise ValueError("blade edges must be finite")
        if changed > 0:
            self._rebuild_surface()
        return int(changed)

    def _sweep(self, edges, radius, samples):
        batched = edges.reshape((1, 2, edges.shape[1]))
        self._sweeps.advance(batched, radius=radius, sweep_samples=samples)

    def components(self, *, min_voxels: int = 32) -> tuple[ComponentInfo, ...]:
        """Observe exact component sizes, cached until the next material change."""
        if min_voxels < 1:
            raise ValueError("min_voxels must be positive")
        if self._last_components is None:
            workspace = self._connectivity
            workspace.compute(self._combined_field.reshape(workspace.shape))
            workspace.labels(self._labels.reshape(workspace.shape))
            self._last_components = tuple(
                ComponentInfo(int(label), int(size)) for label, size in workspace.read()
            )
        return tuple(c for c in self._last_components if c.voxel_count >= min_voxels)

    def surface_components(self, *, min_voxels: int = 32):
        """Return material components and their labels on the current surface.

        External rigid solvers can rebuild colliders from the same material
        split instead of interpreting tiny Marching Cubes surface islands as
        separate bulk fragments.
        """
        components = self.components(min_voxels=min_voxels)
        labels = wp.empty(len(self.device_vertices), dtype=wp.int32, device=self.device)
        wp.launch(
            _label_surface_vertices, dim=len(self.device_vertices),
            inputs=[self._marching_cubes.verts, self._labels,
                    wp.vec3(*[float(v) for v in self.bounds_lower]),
                    1.0 / self.voxel_size, *self.dimensions, labels],
            device=self.device,
        )
        return components, labels.numpy()

    def activate_piece_dynamics(
        self,
        *,
        split_speed: float = 0.02,
        angular_speed: float = 0.7,
        min_voxels: int = 32,
    ) -> bool:
        """Create two Warp rigid states only after true voxel disconnection."""

        if self.separated:
            return True
        components = self.components(min_voxels=min_voxels)
        if len(components) < 2:
            return False
        selected = (components[0].label, components[1].label)
        vertex_labels_wp = wp.empty(
            len(self.device_vertices), dtype=wp.int32, device=self.device
        )
        wp.launch(
            _label_surface_vertices,
            dim=len(self.device_vertices),
            inputs=[
                self._marching_cubes.verts,
                self._labels,
                wp.vec3(*[float(value) for value in self.bounds_lower]),
                1.0 / self.voxel_size,
                self.dimensions[0],
                self.dimensions[1],
                self.dimensions[2],
                vertex_labels_wp,
            ],
            device=self.device,
        )
        vertex_labels = vertex_labels_wp.numpy()
        piece_ids = np.full(len(self.device_vertices), -1, dtype=np.int32)
        piece_ids[vertex_labels == selected[0]] = 0
        piece_ids[vertex_labels == selected[1]] = 1
        if not np.any(piece_ids == 0) or not np.any(piece_ids == 1):
            return False
        centroids = np.stack(
            [self.vertices[piece_ids == index].mean(axis=0) for index in range(2)]
        ).astype(np.float32)
        missing = np.flatnonzero(piece_ids < 0)
        if len(missing):
            distances = np.linalg.norm(
                self.vertices[missing, None, :] - centroids[None, :, :], axis=2
            )
            piece_ids[missing] = np.argmin(distances, axis=1).astype(np.int32)
        rest_vertices = self.vertices - centroids[piece_ids]
        normal = self._sweeps.normal.numpy()[0]
        center_delta = centroids[0] - centroids[1]
        if float(np.dot(center_delta, normal)) < 0.0:
            normal = -normal
        velocities = np.stack((normal, -normal)).astype(np.float32) * float(split_speed)
        tangent = np.cross(normal, np.asarray((0.0, 0.0, 1.0), dtype=np.float32))
        if np.linalg.norm(tangent) < 1.0e-6:
            tangent = np.asarray((0.0, 1.0, 0.0), dtype=np.float32)
        tangent /= np.linalg.norm(tangent)
        angular = np.stack((tangent, -tangent)).astype(np.float32) * float(angular_speed)

        self._rest_vertices = wp.array(
            rest_vertices, dtype=wp.vec3, device=self.device
        )
        self._piece_ids = wp.array(piece_ids, dtype=wp.int32, device=self.device)
        self._world_vertices = wp.empty(
            len(self.device_vertices), dtype=wp.vec3, device=self.device
        )
        self._piece_positions = wp.array(
            centroids, dtype=wp.vec3, device=self.device
        )
        self._piece_rotations = wp.array(
            np.asarray(((0.0, 0.0, 0.0, 1.0), (0.0, 0.0, 0.0, 1.0)), dtype=np.float32),
            dtype=wp.quat,
            device=self.device,
        )
        self._piece_linear_velocities = wp.array(
            velocities, dtype=wp.vec3, device=self.device
        )
        self._piece_angular_velocities = wp.array(
            angular, dtype=wp.vec3, device=self.device
        )
        self._support_z = wp.empty(2, dtype=float, device=self.device)
        self._separated = True
        self._update_piece_vertices()
        return True

    def _update_piece_vertices(self) -> None:
        assert self._world_vertices is not None
        wp.launch(
            _transform_piece_vertices,
            dim=len(self.device_vertices),
            inputs=[
                self._rest_vertices,
                self._piece_ids,
                self._piece_positions,
                self._piece_rotations,
                self._world_vertices,
            ],
            device=self.device,
        )
        self.__dict__.pop("vertices", None)

    def step_piece_dynamics(
        self,
        dt: float,
        *,
        board_top: float,
        gravity: tuple[float, float, float] = (0.0, 0.0, -9.81),
        substeps: int = 4,
        restitution: float = 0.04,
        friction: float = 7.0,
        linear_damping: float = 0.35,
        angular_damping: float = 0.55,
    ) -> None:
        """Advance the disconnected pieces with Warp rigid-body kernels."""

        if not self.separated:
            return
        if dt <= 0.0 or substeps < 1:
            raise ValueError("dt and substeps must be positive")
        sub_dt = float(dt) / int(substeps)
        for _ in range(int(substeps)):
            self._update_piece_vertices()
            self._support_z.fill_(1.e6)
            wp.launch(
                _piece_support_z,
                dim=len(self.device_vertices),
                inputs=[self._world_vertices, self._piece_ids, self._support_z],
                device=self.device,
            )
            wp.launch(
                _integrate_piece_states,
                dim=2,
                inputs=[
                    self._piece_positions,
                    self._piece_rotations,
                    self._piece_linear_velocities,
                    self._piece_angular_velocities,
                    self._support_z,
                    wp.vec3(*[float(value) for value in gravity]),
                    float(board_top),
                    float(restitution),
                    float(friction),
                    float(linear_damping),
                    float(angular_damping),
                    sub_dt,
                ],
                device=self.device,
            )
        self._update_piece_vertices()


__all__ = ["ComponentInfo", "VoxelSweeps", "WarpRigidCut", "watertight_voxel_remesh"]
