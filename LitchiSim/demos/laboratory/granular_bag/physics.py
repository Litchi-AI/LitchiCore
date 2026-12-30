"""Physical parameters, snapshots and construction helpers for MPM/VBD bags."""
from dataclasses import dataclass

import numpy as np
import warp as wp

from .geometry import BagGeometry


@dataclass(frozen=True)
class PhysicsSpec:
    grain_count: int = 840
    radius_m: float = .005
    grain_density_kg_m3: float = 1200.
    cloth_density_kg_m2: float = .30
    thickness_m: float = .0006
    dt_s: float = 1/3840
    iterations: int = 48
    tri_ke: float = 6900.
    tri_ka: float = 6900.
    tri_kd: float = 25.
    edge_ke: float = .08
    edge_kd: float = .01
    rim_width_m: float = .016
    rim_bending_multiplier: float = 30.
    rim_density_multiplier: float = 2.
    contact_ke: float = 1500.
    contact_kd: float = 1.
    cloth_friction: float = .5
    grain_friction: float = .4
    contact_margin_m: float = .001
    gravity: tuple[float, float, float] = (0., 0., -9.81)
    ground: bool = True
    self_contact: bool = True
    soft_contact_max: int = 16384
    rim_spring_ke: float = 0.
    rim_spring_kd: float = 0.
    grip_normal_n: float = 40.0
    grip_friction: float = .65

    def __post_init__(self):
        integer_fields = ('grain_count','iterations','soft_contact_max')
        positive_fields = ('radius_m','grain_density_kg_m3','cloth_density_kg_m2','thickness_m',
            'dt_s','rim_width_m','rim_bending_multiplier','rim_density_multiplier')
        nonnegative_fields = ('grip_normal_n','grip_friction','tri_ke','tri_ka','tri_kd','edge_ke','edge_kd','contact_ke',
            'contact_kd','cloth_friction','grain_friction','contact_margin_m',
            'rim_spring_ke','rim_spring_kd')
        if (any(type(getattr(self,k)) is not int or getattr(self,k)<1 for k in integer_fields)
                or any(not np.isfinite(getattr(self,k)) or getattr(self,k)<=0 for k in positive_fields)
                or any(not np.isfinite(getattr(self,k)) or getattr(self,k)<0 for k in nonnegative_fields)
                or np.shape(self.gravity)!=(3,) or not np.isfinite(self.gravity).all()):
            raise ValueError('invalid physical parameters, capacities or timestep')


def add_rim_reinforcement(builder, geometry: BagGeometry, spec: PhysicsSpec) -> None:
    """Elastic local chords model a continuous reinforced mouth hem.

    First, second and third ring neighbors resist stretch and local folding.
    All rest lengths come from the original bag. The springs have finite
    stiffness, carry no collision surface, and do not fix free rim vertices.
    """
    if spec.rim_spring_ke == 0.:
        return
    ring = geometry.rim_vertex_ids
    pairs = set()
    for hop in (1, 2, 3):
        for i, a in enumerate(ring):
            b = ring[(i+hop) % len(ring)]
            pair = tuple(sorted((int(a), int(b))))
            if pair[0] != pair[1] and pair not in pairs:
                pairs.add(pair)
                builder.add_spring(*pair, ke=spec.rim_spring_ke,
                    kd=spec.rim_spring_kd, control=0.)


def refine_spring_coloring(builder) -> None:
    """Newton 1.7 cloth coloring omits springs; split conflicting groups."""
    if not builder.spring_indices:
        return
    adjacency = [set() for _ in range(builder.particle_count)]
    for a, b in np.asarray(builder.spring_indices).reshape(-1, 2):
        adjacency[a].add(b)
        adjacency[b].add(a)
    groups = []
    for original in builder.particle_color_groups:
        partitions = []
        for vertex in original:
            vertex = int(vertex)
            for group in partitions:
                if adjacency[vertex].isdisjoint(group):
                    group.add(vertex)
                    break
            else:
                partitions.append({vertex})
        groups.extend(np.array(sorted(group), dtype=np.int32) for group in partitions)
    builder.set_coloring(groups)


@dataclass(frozen=True)
class PhysicsSnapshot:
    cloth_positions: np.ndarray
    grain_positions: np.ndarray
    grain_quaternions: np.ndarray
    active: np.ndarray
    time_s: float


@wp.kernel
def _drive_pins(q: wp.array(dtype=wp.vec3), qd: wp.array(dtype=wp.vec3),
                ids: wp.array(dtype=wp.int32), targets: wp.array(dtype=wp.vec3),
                velocity: wp.array(dtype=wp.vec3), previous: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    previous[i] = q[ids[i]]
    q[ids[i]] = targets[i]
    qd[ids[i]] = velocity[i]
