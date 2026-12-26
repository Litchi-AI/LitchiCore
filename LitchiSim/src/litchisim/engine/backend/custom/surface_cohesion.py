"""Area-weighted irreversible peel-to-core cohesive interface."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra



@dataclass(frozen=True)
class SurfaceBondMap:
    root_ids: np.ndarray
    tab_ids: np.ndarray
    bond_ids: np.ndarray
    core_face_ids: np.ndarray
    barycentric: np.ndarray
    rest_normals: np.ndarray
    vertex_areas_m2: np.ndarray


@dataclass(frozen=True)
class SurfaceCohesiveParameters:
    cohesive_energy_J_m2: float = 4.0
    cohesive_peak_Pa: float = 750.0
    cohesive_stiffness_Pa_m: float = 750000.0
    cohesive_tangent_weight: float = 0.5

    def __post_init__(self):
        if any(not np.isfinite(v) or v <= 0 for v in self.__dict__.values()):
            raise ValueError('physical coefficients must be positive and finite')
        if 2*self.cohesive_energy_J_m2/self.cohesive_peak_Pa <= self.cohesive_peak_Pa/self.cohesive_stiffness_Pa_m:
            raise ValueError('failure separation must exceed peak separation')


@dataclass(frozen=True)
class BondStep:
    forces_N: np.ndarray
    damage: np.ndarray
    broken_area_m2: float
    front_m: float
    work_J: float
    reaction_N: np.ndarray
    active_count: int


def _tab_distance(vertices: np.ndarray, triangles: np.ndarray,
                  tab_ids: np.ndarray) -> np.ndarray:
    edges = np.unique(np.sort(np.concatenate(
        [triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]]), axis=1), axis=0)
    weights = np.linalg.norm(vertices[edges[:, 1]] - vertices[edges[:, 0]], axis=1)
    graph = coo_matrix((np.r_[weights, weights],
                        (np.r_[edges[:, 0], edges[:, 1]],
                         np.r_[edges[:, 1], edges[:, 0]])),
                       shape=(len(vertices), len(vertices))).tocsr()
    distance = dijkstra(graph, indices=np.asarray(tab_ids, dtype=int), min_only=True)
    if not np.isfinite(distance).all():
        raise ValueError("peel surface is disconnected from the grip tab")
    return distance


def _surface_neighbors(vertex_count: int, triangles: np.ndarray) -> tuple[set[int], ...]:
    neighbors = tuple(set() for _ in range(vertex_count))
    for a, b, c in np.asarray(triangles, dtype=np.int32):
        neighbors[a].update((int(b), int(c)))
        neighbors[b].update((int(a), int(c)))
        neighbors[c].update((int(a), int(b)))
    return neighbors


def _tab_connected_bonds(neighbors: tuple[set[int], ...], bond_ids: np.ndarray,
                         root_ids: np.ndarray, tab_ids: np.ndarray,
                         broken: np.ndarray) -> np.ndarray:
    """Find broken bonds reachable from the free tab without crossing intact bonds."""
    passable = np.ones(len(neighbors), dtype=bool)
    passable[bond_ids] = broken
    passable[root_ids] = False
    visited = np.zeros(len(neighbors), dtype=bool)
    stack = [int(vertex) for vertex in tab_ids if passable[vertex]]
    visited[stack] = True
    while stack:
        for neighbor in neighbors[stack.pop()]:
            if passable[neighbor] and not visited[neighbor]:
                visited[neighbor] = True
                stack.append(neighbor)
    return broken & visited[bond_ids]


class CohesiveInterface:
    """Bilinear mixed-mode bonds on reviewed original strip vertex IDs.

    ``core_vertices_m`` passed to ``step`` must retain the original body vertex
    order.  Its face IDs are the reviewed source face IDs, not reindexed faces.
    """

    def __init__(self, strip_rest_m: np.ndarray, strip_faces: np.ndarray,
                 core_rest_m: np.ndarray, core_faces: np.ndarray,
                 markers: SurfaceBondMap, params: SurfaceCohesiveParameters):
        strip = np.asarray(strip_rest_m, dtype=np.float64)
        core = np.asarray(core_rest_m, dtype=np.float64)
        faces = np.asarray(core_faces, dtype=np.int32)
        self.params = params
        self.markers = markers
        self.strip_count = len(strip)
        self.core_count = len(core)
        self.face_vertices = faces[markers.core_face_ids]
        self.areas = markers.vertex_areas_m2[markers.bond_ids].copy()
        anchors = np.einsum("bvc,bv->bc", core[self.face_vertices], markers.barycentric)
        self.rest_delta = strip[markers.bond_ids] - anchors
        self.rest_normal = markers.rest_normals.copy()
        tab_distance = _tab_distance(strip, np.asarray(strip_faces, dtype=np.int32),
                                     markers.tab_ids)
        self.tab_distance_m = tab_distance[markers.bond_ids]
        self.surface_neighbors = _surface_neighbors(
            len(strip), np.asarray(strip_faces, dtype=np.int32))
        self.root_reach_m = float(tab_distance[markers.root_ids].max())
        self.damage = np.zeros(len(markers.bond_ids), dtype=np.float64)
        self.max_opening = np.zeros_like(self.damage)
        self.previous_opening = np.zeros_like(self.damage)
        self.previous_traction = np.zeros_like(self.damage)
        self.previous_potential = np.zeros_like(self.damage)
        self.work_J = 0.0
        self.delta0_m = params.cohesive_peak_Pa / params.cohesive_stiffness_Pa_m
        self.deltaf_m = 2 * params.cohesive_energy_J_m2 / params.cohesive_peak_Pa

    def step(self, strip_vertices_m: np.ndarray, strip_velocities_m_s: np.ndarray,
             core_vertices_m: np.ndarray, core_rotation: np.ndarray, dt: float) -> BondStep:
        strip = np.asarray(strip_vertices_m, dtype=np.float64)
        velocity = np.asarray(strip_velocities_m_s, dtype=np.float64)
        core = np.asarray(core_vertices_m, dtype=np.float64)
        rotation = np.asarray(core_rotation, dtype=np.float64)
        if (strip.shape != (self.strip_count, 3) or velocity.shape != strip.shape
                or core.shape != (self.core_count, 3) or rotation.shape != (3, 3)
                or not np.isfinite(strip).all() or not np.isfinite(velocity).all()
                or not np.isfinite(core).all() or not np.isfinite(rotation).all()
                or not np.isfinite(dt) or dt <= 0):
            raise ValueError("cohesion requires finite, original-order SI state")
        ids = self.markers.bond_ids
        anchors = np.einsum("bvc,bv->bc", core[self.face_vertices], self.markers.barycentric)
        relative = strip[ids] - anchors - self.rest_delta @ rotation.T
        normal = self.rest_normal @ rotation.T
        opening = np.maximum(np.einsum("ij,ij->i", relative, normal), 0.0)
        tangential = relative - np.einsum("ij,ij->i", relative, normal)[:, None] * normal
        weight = self.params.cohesive_tangent_weight
        equivalent = np.sqrt(opening**2 + weight * np.einsum("ij,ij->i", tangential, tangential))
        # Compression contributes no normal tensile traction, while tangential
        # adhesion still carries shear. Pure compression has zero equivalent
        # opening and therefore cannot damage a bond.
        self.max_opening = np.maximum(self.max_opening, equivalent)
        growing = self.max_opening > self.delta0_m
        new_damage = np.zeros_like(self.damage)
        new_damage[growing] = (self.deltaf_m * (self.max_opening[growing] - self.delta0_m)
                               / (self.max_opening[growing] * (self.deltaf_m - self.delta0_m)))
        self.damage = np.maximum(self.damage, np.clip(new_damage, 0.0, 1.0))
        traction = (1.0 - self.damage) * self.params.cohesive_stiffness_Pa_m * equivalent
        direction = (opening[:, None] * normal + weight * tangential) / np.maximum(equivalent[:, None], 1e-12)
        force_at_bonds = -traction[:, None] * direction * self.areas[:, None]
        forces = np.zeros_like(strip)
        forces[ids] = force_at_bonds
        potential = 0.5 * (1-self.damage) * self.params.cohesive_stiffness_Pa_m * equivalent**2 * self.areas
        incremental = (0.5 * (traction+self.previous_traction) *
                       (equivalent-self.previous_opening) * self.areas -
                       (potential-self.previous_potential))
        self.work_J += float(np.maximum(incremental, 0.0).sum())
        self.previous_opening = equivalent.copy()
        self.previous_traction = traction.copy()
        self.previous_potential = potential.copy()
        broken = self.damage >= 1.0 - 1e-8
        connected = _tab_connected_bonds(
            self.surface_neighbors, ids, self.markers.root_ids,
            self.markers.tab_ids, broken)
        return BondStep(forces, self.damage.copy(), float(self.areas[broken].sum()),
                        float(self.tab_distance_m[connected].max()) if connected.any() else 0.0,
                        self.work_J, -force_at_bonds.sum(axis=0), int(np.count_nonzero(~broken)))
