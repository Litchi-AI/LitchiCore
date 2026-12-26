"""Official Newton normalized-density display extraction; no simulation or repair."""
from pathlib import Path
import hashlib
import importlib.metadata
import math

import numpy as np


def reconstruction_sources():
    """Identify the actual installed extractor and local coverage implementation."""
    import newton
    import trimesh
    import warp
    root = Path(newton.__file__).parent
    paths = [Path(__file__), Path(__file__).with_name('stage.py'),
             Path(__file__).with_name('ovrtx_contract.py'), Path(__file__).with_name('_surface_winding.py')]
    paths += [root/name for name in ('_src/geometry/particle_surface.py',
        '_src/geometry/particle_surface_kernels.py', '_src/geometry/particle_surface_sparse_kernels.py',
        '_src/geometry/hashtable.py', '_src/geometry/sdf_mc.py')]
    paths += [Path(warp.__file__).parent/name for name in ('_src/types.py','_src/builtins.py','native/mesh.h')]
    paths.append(Path(trimesh.__file__).parent/'base.py')
    return dict(versions={name:importlib.metadata.version(name) for name in ('newton','warp-lang','numpy','trimesh')},
                source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})


def surface_with_audit(points, particle_radius_m, particle_mass_kg, *, observation, device='cpu'):
    """Apply the fixed official preset to copied recorded inputs and audit it.

    Radii are the captured physical sampling radius, unchanged. Compact cubic
    kernels use the native rest-volume/determinant normalization; no q/v/Fe/Jp
    or material field is updated. No collider extrapolation or mesh repair is used.
    """
    import trimesh
    import warp as wp
    from newton import ParticleFlags
    from newton.geometry import ParticleSurface
    from .ovrtx_contract import validate_surface_centers
    points = np.asarray(points)
    masses = np.asarray(particle_mass_kg)
    if (points.dtype != np.float32 or points.ndim != 2 or points.shape[1] != 3
            or not len(points) or not np.isfinite(points).all()):
        raise ValueError('native surface requires the complete finite float32 recorded positions')
    if (masses.shape != (len(points),) or not np.isfinite(masses).all() or np.any(masses <= 0)
            or not math.isfinite(particle_radius_m) or particle_radius_m <= 0):
        raise ValueError('native surface requires unchanged positive particle masses and sampling radius')
    original_points = points.tobytes(); original_mass = masses.tobytes()
    q = wp.array(points, dtype=wp.vec3, device=device)
    radii = wp.full(len(points), particle_radius_m, dtype=wp.float32, device=device)
    active_flag = int(ParticleFlags.ACTIVE)
    flags = wp.full(len(points), active_flag, dtype=wp.int32, device=device)
    parameters = dict(observation['native_parameters'], device=device)
    surface = ParticleSurface(**parameters)
    extracted = surface.extract(q, radii, particle_flags=flags, compute_normals=True)
    wp.synchronize_device(q.device)
    arrays = extracted.to_arrays()  # Logical lengths; raises on fixed-capacity overflow.
    field = surface.sparse_field
    counts = extracted._counts.numpy().tolist()
    active = extracted._active_particle_count.numpy().tolist()
    status = None if field is None else field.per_world_status.numpy().tolist()
    exact = observation['max_grid_cells'] is None
    if active != [len(points)] or counts[2] != 0 or status != [0] or bool(extracted._exact) != exact:
        raise ValueError('official native surface participation, sparse status or allocation mode failed')
    if not np.array_equal(q.numpy(), points) or not np.all(radii.numpy() == np.float32(particle_radius_m)):
        raise ValueError('official surface changed its copied recorded input')
    if not np.all(flags.numpy() == active_flag) or not np.array_equal(surface._smoothed[:len(points)].numpy(), points):
        raise ValueError('fixed native preset must retain all ACTIVE reconstruction centers exactly')
    if arrays[0] is None or arrays[1] is None or arrays[2] is None:
        raise ValueError('official particle-density extraction produced no resolvable complete surface')
    vertices, indices, normals = (array.numpy() for array in arrays)
    if (vertices.ndim != 2 or vertices.shape[1] != 3 or normals.shape != vertices.shape
            or not len(indices) or len(indices) % 3 or not np.isfinite(vertices).all()
            or not np.isfinite(normals).all()):
        raise ValueError('official particle-density returned invalid logical mesh arrays/normals')
    faces = indices.reshape(-1, 3)
    rest_volume = len(points)*(2*particle_radius_m)**3
    coverage = validate_surface_centers(vertices, faces, points, rest_volume_m3=rest_volume)
    mesh = trimesh.Trimesh(vertices, faces, vertex_normals=normals, process=False)
    if not np.array_equal(np.asarray(mesh.vertex_normals, np.float32), normals):
        raise ValueError('display mesh must preserve official extracted normals exactly')
    if points.tobytes() != original_points or masses.tobytes() != original_mass:
        raise ValueError('recorded particle arrays were modified during display extraction')
    sources = reconstruction_sources()
    audit = dict(sampled_particle_count=len(points),contributing_particle_count=len(points),
        covered_particle_centers=coverage['inside_count'],
        uncovered_particle_ids=coverage['outside_ids']+coverage['ambiguous_ids'],
        center_coverage_policy='observation_only',all_centers_inside=coverage['all_centers_inside'],
        watertight=coverage['watertight'],winding_consistent=coverage['winding_consistent'],
        signed_surface_volume_m3=coverage['signed_surface_volume_m3'],
        surface_volume_m3=coverage['signed_surface_volume_m3'],mass_rest_volume_m3=rest_volume,
        native_parameters=parameters,native_actual_device=str(q.device),native_exact_allocation=exact,
        native_active_particle_count=active,native_mesh_counts=counts,
        native_sparse_per_world_status=status,native_grid_counts=surface._workspace.grid_counts.numpy().tolist(),
        native_allocated_sparse_cell_capacity=surface._workspace.max_grid_cells,
        native_logical_vertex_count=len(vertices),native_logical_index_count=len(indices),
        native_voxel_data_capacity=field.voxel_data.shape[0],
        native_marching_threshold=float(surface._marching_threshold()),
        native_reconstruction_center_max_displacement_m=0.,
        native_original_positions_sha256=hashlib.sha256(original_points).hexdigest(),
        native_original_masses_sha256=hashlib.sha256(original_mass).hexdigest(),
        native_official_normals_sha256=hashlib.sha256(normals.tobytes()).hexdigest(),
        native_reconstruction_sources=sources,all_center_coverage=coverage,
        particle_ID_contract='Unchanged captured array order; every original index is checked, not a new physical ID channel',
        allocation_boundary='Native sparse active-cell cap or exact allocation, not a dense Gaussian budget; active count measures participation and does not assert center enclosure or disconnected-droplet visibility',
        volume_boundary='Normalized compact-kernel density isosurface with native smoothing; scalar-field normalization and mesh volume are display observations, not measured physical density or volume',
        orientation='Official Newton topology, winding and normals unchanged; no mesh repair, projection, clipping or fallback')
    return mesh, audit
