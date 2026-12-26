"""Device reductions shared by native and explicit MPM scene adapters."""
from __future__ import annotations

from typing import Any

import numpy as np
import warp as wp


@wp.kernel
def _clear_impulse_reduction(
    linear: wp.array(dtype=wp.vec3),
    angular: wp.array(dtype=wp.vec3),
    counts: wp.array(dtype=wp.int32),
):
    i = wp.tid()
    linear[i] = wp.vec3(0.0, 0.0, 0.0)
    angular[i] = wp.vec3(0.0, 0.0, 0.0)
    counts[i] = 0


@wp.kernel
def _reduce_collider_impulses(
    impulses: wp.array(dtype=wp.vec3),
    positions: wp.array(dtype=wp.vec3),
    collider_ids: wp.array(dtype=wp.int32),
    collider_body_index: wp.array(dtype=wp.int32),
    target_body_ids: wp.array(dtype=wp.int32),
    linear: wp.array(dtype=wp.vec3),
    angular: wp.array(dtype=wp.vec3),
    counts: wp.array(dtype=wp.int32),
):
    contact = wp.tid()
    collider = collider_ids[contact]
    if collider < 0 or collider >= collider_body_index.shape[0]:
        return
    body = collider_body_index[collider]
    impulse = impulses[contact]
    moment = wp.cross(positions[contact], impulse)
    for slot in range(2):
        if body == target_body_ids[slot]:
            wp.atomic_add(linear, slot, impulse)
            wp.atomic_add(angular, slot, moment)
            wp.atomic_add(counts, slot, 1)


class BatchedImpulseReducer:
    """Aggregate MPM collider impulses without a host round-trip.

    ``add`` is safe to call once per physics substep.  The output buffers are
    accumulated on the active device; ``numpy`` is intentionally the explicit
    boundary used by a control interval or diagnostic reader.
    """

    def __init__(self, target_body_ids: tuple[int, int], *, device=None):
        if len(target_body_ids) != 2:
            raise ValueError("exactly two target body ids are required")
        self.device = wp.get_device(device)
        self.target_body_ids = wp.array(
            np.asarray(target_body_ids, dtype=np.int32),
            dtype=wp.int32,
            device=self.device,
        )
        self.linear = wp.zeros(2, dtype=wp.vec3, device=self.device)
        self.angular = wp.zeros(2, dtype=wp.vec3, device=self.device)
        self.counts = wp.zeros(2, dtype=wp.int32, device=self.device)
        self.reset()

    def reset(self) -> None:
        wp.launch(
            _clear_impulse_reduction,
            dim=2,
            inputs=[],
            outputs=[self.linear, self.angular, self.counts],
            device=self.device,
        )

    def add(self, impulses, positions, collider_ids, collider_body_index) -> None:
        if impulses.shape != positions.shape or impulses.shape[0] != collider_ids.shape[0]:
            raise ValueError("collider impulse arrays must have aligned lengths")
        wp.launch(
            _reduce_collider_impulses,
            dim=int(impulses.shape[0]),
            inputs=[
                impulses,
                positions,
                collider_ids,
                collider_body_index,
                self.target_body_ids,
            ],
            outputs=[self.linear, self.angular, self.counts],
            device=self.device,
        )

    def numpy(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Read the small control-boundary result back to NumPy.

        This is intentionally the only host-read API.  Callers in the rollout
        path should use :meth:`torch` and keep the returned views on the active
        device instead.
        """
        return self.linear.numpy(), self.angular.numpy(), self.counts.numpy()

    def torch(self) -> tuple[Any, Any, Any]:
        """Return zero-copy Torch views of the reduction buffers.

        The views remain valid for the lifetime of this reducer and reflect the
        latest device-side accumulation.  No stream-wide synchronization or
        host allocation is performed by this method.
        """
        return (
            wp.to_torch(self.linear),
            wp.to_torch(self.angular),
            wp.to_torch(self.counts),
        )


__all__ = ["BatchedImpulseReducer"]
