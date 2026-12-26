"""Assemble a Newton film with planar rest metrics from per-face flat pattern coordinates."""

import numpy as np
import warp as wp


def rest_lengths(grid):
    """Flat rest length of every film edge: {(i, j): length} with i < j."""
    length = {}
    for tri, cs in zip(grid["tris"], grid["corners"], strict=True):
        for a, b in ((0, 1), (1, 2), (2, 0)):
            length[(min(tri[a], tri[b]), max(tri[a], tri[b]))] = float(
                np.hypot(*(np.array(cs[a]) - np.array(cs[b])))
            )
    return length


def flat_rest(builder, start, grid, tri_ke, tri_ka, tri_kd, density):
    """Per-triangle rest poses and areas from the unwrapped film coordinates (Newton's own triangle math on a
    scratch builder), particle masses from those areas, bending at rest flat with flat edge lengths."""
    import newton

    corners = grid["corners"]
    scratch = newton.ModelBuilder()
    for tri in corners:
        for sx, hy in tri:
            scratch.add_particle(wp.vec3(sx, hy, 0.0), wp.vec3(0.0), 0.0)
    n = len(corners)
    idx = np.arange(3 * n).reshape(n, 3)
    scratch.add_triangles(
        idx[:, 0].tolist(),
        idx[:, 1].tolist(),
        idx[:, 2].tolist(),
        tri_ke=[tri_ke] * n,
        tri_ka=[tri_ka] * n,
        tri_kd=[tri_kd] * n,
        tri_drag=[0.0] * n,
        tri_lift=[0.0] * n,
    )
    t0 = len(builder.tri_poses) - n
    builder.tri_poses[t0:] = scratch.tri_poses
    builder.tri_areas[t0:] = scratch.tri_areas
    mass = np.zeros(len(grid["s"]))
    for tri, area in zip(grid["tris"], scratch.tri_areas, strict=True):
        mass[tri] += density * area / 3.0
    for k, m in enumerate(mass):
        builder.particle_mass[start + k] = float(m)
    length = rest_lengths(grid)
    for e, (_, _, v1, v2) in enumerate(builder.edge_indices):
        builder.edge_rest_angle[e] = 0.0
        key = (min(v1, v2) - start, max(v1, v2) - start)
        if key in length:
            builder.edge_rest_length[e] = length[key]
    return length


def add_film(builder, points, grid, spec):
    """Append a sheet before any tetrahedral payload. Return local edge pairs and lengths."""
    film_mu = film_lambda = (
        1.0  # the edge springs carry the film; a negligible membrane (0 divides by zero)
    )
    start = builder.particle_count
    builder.add_cloth_mesh(
        pos=wp.vec3(0.0),
        rot=wp.quat_identity(),
        scale=1.0,
        vel=wp.vec3(0.0),
        vertices=[wp.vec3(*p) for p in points],
        indices=grid["tris"].flatten().tolist(),
        density=spec.areal_density_kg_m2,
        tri_ke=film_mu,
        tri_ka=film_lambda,
        tri_kd=spec.triangle_kd,
        edge_ke=spec.bending_ke,
        edge_kd=spec.bending_kd,
        particle_radius=spec.contact_radius_m,
    )
    rest = flat_rest(builder, start, grid, film_mu, film_lambda, spec.triangle_kd, spec.areal_density_kg_m2)
    for (i, j), length in rest.items():
        builder.add_spring(start + int(i), start + int(j), spec.spring_ke_n_m, spec.spring_kd_n_s_m, 0.0)
        builder.spring_rest_length[-1] = length
    return np.array(list(rest)), np.array(list(rest.values()))  # film edges, flat
