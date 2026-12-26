"""Device-resident contact data shared by particle solver adapters."""

from __future__ import annotations

from dataclasses import dataclass

import warp as wp


@dataclass(frozen=True)
class ParticleBoundaryContactBatch:
    """One solver step of particle-to-boundary reaction impulses.

    Arrays remain on the physics device. ``boundary_ids`` indexes
    ``boundary_body_index`` so solvers may retain their native collider or mesh
    indexing without allocating a remapped body-id array every step. Inactive
    entries use ``boundary_ids == -1`` and a zero impulse; this permits SPH to
    expose a fixed-capacity, allocation-free batch with one slot per particle.

    ``impulse_world_ns`` is the impulse applied *to the boundary*. This sign
    convention makes ``sum(impulse) / dt`` the boundary reaction force and is
    shared by MPM and SPH.
    """

    impulse_world_ns: wp.array
    position_world_m: wp.array
    boundary_ids: wp.array
    boundary_body_index: wp.array
    normal_world: wp.array | None = None
    world_ids: wp.array | None = None

    def __post_init__(self) -> None:
        count = self.impulse_world_ns.shape[0]
        aligned = (
            self.position_world_m.shape[0],
            self.boundary_ids.shape[0],
        )
        if any(length != count for length in aligned):
            raise ValueError(
                "particle boundary impulse, position and boundary-id arrays "
                "must align"
            )
        optional = (self.normal_world, self.world_ids)
        if any(array is not None and array.shape[0] != count for array in optional):
            raise ValueError("optional particle boundary contact arrays must align")

        device = self.impulse_world_ns.device
        arrays = (
            self.position_world_m,
            self.boundary_ids,
            self.boundary_body_index,
            *(array for array in optional if array is not None),
        )
        if any(array.device != device for array in arrays):
            raise ValueError("particle boundary contact arrays must share one device")

    @property
    def device(self):
        return self.impulse_world_ns.device

    @property
    def capacity(self) -> int:
        """Number of contact slots, including inactive fixed-capacity slots."""

        return int(self.impulse_world_ns.shape[0])


__all__ = ["ParticleBoundaryContactBatch"]
