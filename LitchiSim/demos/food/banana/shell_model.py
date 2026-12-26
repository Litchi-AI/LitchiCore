"""Map provisional peel layers and a root-aligned free shape to Newton."""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

from litchisim.engine.backend.newton_deformable_surface import SpatialSurfaceMaterial

from .layered_material import LayeredPeelProfile


def design_outward_free_shape(vertices_local_m: np.ndarray, faces: np.ndarray,
                              longitudinal_s: np.ndarray, root_ids: np.ndarray,
                              tab_ids: np.ndarray, fruit_center_local_m: np.ndarray,
                              *, bend_deg: float = 90., edge_weight: float = 300.
                              ) -> tuple[np.ndarray, dict]:
    """Provisional broad peel free shape from an outward Cosserat-strip bend.

    Rotate successive centerline increments and cross sections away from the
    fruit, then fit source edge lengths with the root pinned. This supplies
    preferred *curvature* only; Newton still uses the initial membrane metric.
    The bend is a design hypothesis until a held-root peel is measured.
    """
    rest = np.asarray(vertices_local_m, dtype=np.float64)
    triangles = np.asarray(faces, dtype=np.int32)
    s = np.asarray(longitudinal_s, dtype=np.float64)
    roots = np.asarray(root_ids, dtype=np.int32)
    tabs = np.asarray(tab_ids, dtype=np.int32)
    fruit = np.asarray(fruit_center_local_m, dtype=np.float64)
    if (rest.ndim != 2 or rest.shape[1] != 3 or len(rest) < 4
            or triangles.ndim != 2 or triangles.shape[1] != 3
            or triangles.min() < 0 or triangles.max() >= len(rest)
            or s.shape != (len(rest),) or roots.ndim != 1 or tabs.ndim != 1
            or len(roots) < 3 or len(tabs) < 3
            or roots.min() < 0 or tabs.min() < 0
            or roots.max() >= len(rest) or tabs.max() >= len(rest)
            or fruit.shape != (3,) or not np.isfinite(rest).all()
            or not np.isfinite(s).all() or not np.isfinite(fruit).all()
            or np.any((s < 0) | (s > 1))
            or not np.isfinite(bend_deg) or not 0 <= bend_deg <= 180
            or not np.isfinite(edge_weight) or edge_weight <= 0):
        raise ValueError("outward free shape needs finite rooted strip geometry")
    root = rest[roots].mean(axis=0)
    tab = rest[tabs].mean(axis=0)
    forward = tab-root
    if np.linalg.norm(forward) <= 1e-9:
        raise ValueError("outward free shape needs distinct root and tab")
    forward /= np.linalg.norm(forward)
    outward = rest.mean(axis=0)-fruit
    outward -= np.dot(outward, forward)*forward
    if np.linalg.norm(outward) <= 1e-9:
        raise ValueError("fruit center does not determine an outward direction")
    outward /= np.linalg.norm(outward)
    axis = np.cross(forward, outward)
    axis /= np.linalg.norm(axis)

    grid = np.linspace(0., 1., 101)
    weights = np.exp(-.5*((grid[:, None]-s[None, :])/.045)**2)
    center = weights @ rest / weights.sum(axis=1)[:, None]
    center += (1-grid)[:, None]*(root-center[0]) + grid[:, None]*(tab-center[-1])
    angle = np.deg2rad(bend_deg)*grid
    free_center = np.empty_like(center)
    free_center[0] = center[0]
    for index in range(len(grid)-1):
        rotation = Rotation.from_rotvec(.5*(angle[index]+angle[index+1])*axis)
        free_center[index+1] = (
            free_center[index] + rotation.apply(center[index+1]-center[index]))
    center_at_s = np.column_stack([np.interp(s, grid, center[:, d]) for d in range(3)])
    free_at_s = np.column_stack([np.interp(s, grid, free_center[:, d]) for d in range(3)])
    target = free_at_s + Rotation.from_rotvec(
        (np.deg2rad(bend_deg)*s)[:, None]*axis[None, :]).apply(rest-center_at_s)
    target[roots] = rest[roots]

    edges = np.unique(np.sort(np.concatenate((triangles[:, [0, 1]],
                                               triangles[:, [1, 2]],
                                               triangles[:, [2, 0]])), axis=1), axis=0)
    lengths = np.linalg.norm(rest[edges[:, 1]]-rest[edges[:, 0]], axis=1)
    if np.any(lengths <= 1e-12):
        raise ValueError("outward free shape has a degenerate rest edge")
    free = np.ones(len(rest), dtype=bool)
    free[roots] = False

    def objective(flat: np.ndarray) -> tuple[float, np.ndarray]:
        vertices = rest.copy()
        vertices[free] = flat.reshape(-1, 3)
        offset = vertices-target
        energy = .5*np.mean(np.sum(offset**2, axis=1))/.01**2
        gradient = offset/(len(vertices)*.01**2)
        delta = vertices[edges[:, 1]]-vertices[edges[:, 0]]
        current = np.linalg.norm(delta, axis=1)
        error = (current-lengths)/lengths
        energy += .5*edge_weight*np.mean(error**2)
        edge_gradient = (edge_weight/len(edges)
                         * error/(lengths*np.maximum(current, 1e-12)))[:, None]*delta
        np.add.at(gradient, edges[:, 0], -edge_gradient)
        np.add.at(gradient, edges[:, 1], edge_gradient)
        return energy, gradient[free].ravel()

    fits = []
    for start in (target, rest):
        solution = minimize(objective, start[free].ravel(), method="L-BFGS-B", jac=True,
                            options={"maxiter": 2000, "ftol": 1e-11, "gtol": 1e-8})
        vertices = rest.copy()
        vertices[free] = solution.x.reshape(-1, 3)
        fits.append((solution.fun, vertices, solution))
    _, fitted, solution = min(fits, key=lambda item: item[0])
    edge_ratio = np.linalg.norm(fitted[edges[:, 1]]-fitted[edges[:, 0]], axis=1)/lengths
    if not np.isfinite(fitted).all() or edge_ratio.max() > 1.1 or edge_ratio.min() < .9:
        raise ValueError("outward preferred shape could not preserve strip lengths")
    return fitted, {
        "bend_deg": bend_deg, "edge_weight": edge_weight,
        "optimizer_converged": bool(solution.success),
        "optimizer_iterations": int(solution.nit),
        "max_edge_ratio": float(edge_ratio.max()),
        "min_edge_ratio": float(edge_ratio.min()),
        "rms_target_error_m": float(np.sqrt(np.mean(np.sum((fitted-target)**2, axis=1)))),
        "hypothesis": "outward-curled held-root strip; not a measured banana free shape",
    }


def align_shape_by_root(initial_world_m: np.ndarray, shape_world_m: np.ndarray,
                        root_ids: np.ndarray) -> np.ndarray:
    """Rigidly place a proposed free shape in the initial root frame."""
    initial = np.asarray(initial_world_m, dtype=np.float64)
    shape = np.asarray(shape_world_m, dtype=np.float64)
    roots = np.asarray(root_ids, dtype=np.int32)
    if (initial.shape != shape.shape or initial.ndim != 2 or initial.shape[1] != 3
            or roots.ndim != 1 or len(roots) < 3 or roots.min() < 0
            or roots.max() >= len(initial) or not np.isfinite(initial).all()
            or not np.isfinite(shape).all()):
        raise ValueError("root shape alignment needs matching finite surfaces")
    moving_center = shape[roots].mean(axis=0)
    target_center = initial[roots].mean(axis=0)
    u, _, vt = np.linalg.svd((shape[roots]-moving_center).T @
                             (initial[roots]-target_center))
    rotation = u @ np.diag([1., 1., np.linalg.det(u @ vt)]) @ vt
    return (shape-moving_center) @ rotation + target_center


def build_shell_spatial_material(vertices_local_m: np.ndarray, faces: np.ndarray,
                                 longitudinal_s: np.ndarray, root_ids: np.ndarray,
                                 tab_ids: np.ndarray, profile: LayeredPeelProfile,
                                 *, preferred_vertices_local_m: np.ndarray | None = None,
                                 preferred_hinge_weight: float = 1.0
                                 ) -> SpatialSurfaceMaterial:
    vertices = np.asarray(vertices_local_m, dtype=np.float64)
    triangles = np.asarray(faces, dtype=np.int32)
    s = np.asarray(longitudinal_s, dtype=np.float64)
    roots = np.asarray(root_ids, dtype=np.int32)
    tabs = np.asarray(tab_ids, dtype=np.int32)
    if (vertices.ndim != 2 or vertices.shape[1] != 3
            or triangles.ndim != 2 or triangles.shape[1] != 3
            or s.shape != (len(vertices),) or len(roots) < 1 or len(tabs) < 1):
        raise ValueError("shell profile needs a triangular mesh with root and tab")
    vertex_field = profile.evaluate(s)
    face_field = profile.evaluate(s[triangles].mean(axis=1))
    # The Newton coefficients calibrate the default profile. Normalize by that
    # fixed reference, not by each candidate's own mean: otherwise changing
    # the peel thickness or layer moduli would silently erase the expected
    # increase in membrane and bending stiffness.
    reference = LayeredPeelProfile()
    reference_vertex = reference.evaluate(s)
    reference_face = reference.evaluate(s[triangles].mean(axis=1))
    axis = vertices[tabs].mean(axis=0)-vertices[roots].mean(axis=0)
    if np.linalg.norm(axis) <= 1e-9:
        raise ValueError("root-tab axis is degenerate")
    return SpatialSurfaceMaterial(
        area_density_kg_m2=vertex_field.area_density_kg_m2,
        particle_radius_m=vertex_field.thickness_m/2,
        face_stretch_scale=face_field.membrane_long_N_m /
                           reference_face.membrane_long_N_m.mean(),
        face_area_scale=face_field.membrane_cross_N_m /
                        reference_face.membrane_cross_N_m.mean(),
        vertex_bending_long_scale=vertex_field.bending_long_N_m /
                                  reference_vertex.bending_long_N_m.mean(),
        vertex_bending_cross_scale=vertex_field.bending_cross_N_m /
                                   reference_vertex.bending_long_N_m.mean(),
        longitudinal_axis_local=axis,
        preferred_vertices_local=preferred_vertices_local_m,
        preferred_hinge_weight=preferred_hinge_weight)
