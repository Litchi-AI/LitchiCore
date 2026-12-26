"""Directional edge elasticity, damping and explicit stability limits."""
from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class FiberParameters:
    area_density_kg_m2: float = 2.0
    fiber_damping_N_s_m: float = 3e-07
    fiber_longitudinal_N_m: float = 0.0005
    fiber_transverse_N_m: float = 0.00015

    def __post_init__(self):
        if any(not np.isfinite(v) or v <= 0 for v in self.__dict__.values()):
            raise ValueError('physical coefficients must be positive and finite')


@dataclass(frozen=True)
class FiberNetwork:
    edges: np.ndarray
    rest_lengths_m: np.ndarray
    stiffness_N_m: np.ndarray

    @classmethod
    def from_rest(cls, vertices_m: np.ndarray, triangles: np.ndarray,
                  fiber_axis: np.ndarray, params: FiberParameters) -> "FiberNetwork":
        vertices = np.asarray(vertices_m, dtype=np.float64)
        faces = np.asarray(triangles, dtype=np.int32)
        axis = np.asarray(fiber_axis, dtype=np.float64)
        if vertices.ndim != 2 or vertices.shape[1] != 3 or faces.ndim != 2 or faces.shape[1] != 3:
            raise ValueError("fiber network requires a triangle surface")
        axis_norm = np.linalg.norm(axis)
        if not np.isfinite(axis_norm) or axis_norm < 1e-12:
            raise ValueError("fiber axis must be nonzero")
        axis /= axis_norm
        edges = np.unique(np.sort(np.concatenate(
            [faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1), axis=0)
        rest_vectors = vertices[edges[:, 1]] - vertices[edges[:, 0]]
        lengths = np.linalg.norm(rest_vectors, axis=1)
        if not np.isfinite(lengths).all() or np.any(lengths <= 1e-12):
            raise ValueError("fiber network contains a degenerate edge")
        alignment = np.abs(rest_vectors @ axis) / lengths
        stiffness = params.fiber_transverse_N_m + (
            params.fiber_longitudinal_N_m - params.fiber_transverse_N_m) * alignment**2
        return cls(edges, lengths, stiffness)


def fiber_forces(vertices_m: np.ndarray, velocities_m_s: np.ndarray,
                 network: FiberNetwork, params: FiberParameters) -> np.ndarray:
    vertices = np.asarray(vertices_m, dtype=np.float64)
    velocities = np.asarray(velocities_m_s, dtype=np.float64)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or velocities.shape != vertices.shape:
        raise ValueError("fiber state requires matching (V, 3) position and velocity")
    edges = network.edges
    vector = vertices[edges[:, 1]] - vertices[edges[:, 0]]
    length = np.linalg.norm(vector, axis=1)
    unit = vector / np.maximum(length[:, None], 1e-12)
    speed = np.einsum("ij,ij->i", velocities[edges[:, 1]] - velocities[edges[:, 0]], unit)
    magnitude = network.stiffness_N_m * (length - network.rest_lengths_m) + params.fiber_damping_N_s_m * speed
    pair = magnitude[:, None] * unit
    forces = np.zeros_like(vertices)
    np.add.at(forces, edges[:, 0], pair)
    np.add.at(forces, edges[:, 1], -pair)
    return forces


def validate_explicit_fiber_stability(network: FiberNetwork, vertex_areas_m2: np.ndarray,
                                      dt_s: float, params: FiberParameters) -> dict:
    """Reject explicit edge coefficients too stiff for this mesh and time step.

    Newton's membrane and bending terms are implicit VBD contributions.  This
    extra anisotropic edge term is evaluated once per public step, so its
    incident edge stiffness and damping must be small relative to lumped mass.
    The 0.5 bounds leave margin below a single spring's central-difference
    limit of 4 and account for connected edges and contact coupling.
    """
    areas = np.asarray(vertex_areas_m2, dtype=np.float64)
    if areas.ndim != 1 or np.any(areas <= 0) or not np.isfinite(areas).all() or dt_s <= 0:
        raise ValueError("explicit fiber stability requires positive vertex areas and dt")
    mass = params.area_density_kg_m2 * areas
    incident_k = np.zeros(len(areas), dtype=np.float64)
    incident_c = np.zeros(len(areas), dtype=np.float64)
    np.add.at(incident_k, network.edges.ravel(), np.repeat(network.stiffness_N_m, 2))
    np.add.at(incident_c, network.edges.ravel(), params.fiber_damping_N_s_m)
    stiffness_ratio = float(np.max(incident_k * dt_s**2 / mass))
    damping_ratio = float(np.max(incident_c * dt_s / mass))
    if stiffness_ratio >= 0.5 or damping_ratio >= 0.5:
        raise ValueError(f"explicit fiber unstable at dt={dt_s}: stiffness ratio "
                         f"{stiffness_ratio:.3g}, damping ratio {damping_ratio:.3g}; "
                         "use measured stable coefficients or implicit directional elasticity")
    return {"max_stiffness_ratio": stiffness_ratio,
            "max_damping_ratio": damping_ratio, "limit": 0.5}
