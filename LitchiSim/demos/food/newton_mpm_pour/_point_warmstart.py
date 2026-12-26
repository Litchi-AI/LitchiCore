# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Bounds-safe point impulse transfers for the supported demo-local P0 solver.

Native valid duplicate writes retain concurrent assignment semantics. These
helpers never change particle state, quadrature arrays or dispatch maps.
"""
import hashlib

import numpy as np
import warp as wp
import warp.fem as fem
from warp._src.fem.types import NULL_QP_INDEX
QP_NULL = int(NULL_QP_INDEX)

@wp.kernel
def masked_point_gather(source:wp.array(dtype=wp.vec3),indices:wp.array(dtype=wp.int32),n:int,destination:wp.array(dtype=wp.vec3)):
    slot=wp.tid();pid=indices[slot]
    if pid>=0 and pid<n:
        destination[slot]=source[pid]
    else:
        destination[slot]=wp.vec3(0.0)


@wp.kernel
def masked_point_scatter(source:wp.array(dtype=wp.vec3),indices:wp.array(dtype=wp.int32),n:int,destination:wp.array(dtype=wp.vec3)):
    slot=wp.tid();pid=indices[slot]
    if pid>=0 and pid<n:
        destination[pid]=source[slot]


@wp.kernel(enable_backward=False)
def _check_cell_counts(offsets: wp.array[int], slots: int, status: wp.array[int]):
    i = wp.tid()
    first = offsets[i]
    last = offsets[i + 1]
    if first < 0 or first > last or last > slots or (i == 0 and first != 0):
        wp.atomic_max(status, 1, 1)
    wp.atomic_max(status, 0, last - first)


@wp.kernel(enable_backward=False)
def _check_transfer(
    before: wp.array[int], after: wp.array[int], indices: wp.array[int],
    count: int, status: wp.array[int],
):
    i = wp.tid()
    if i < before.shape[0] and before[i] != after[i]:
        wp.atomic_max(status, 1, 2)
    if i < indices.shape[0]:
        pid = indices[i]
        if pid != QP_NULL and (pid < 0 or pid >= count):
            wp.atomic_max(status, 1, 3)


class PointTransferChecks:
    """Accumulate PIC occupancy and bounds violations on the simulation device."""

    def __init__(self, capacity, device):
        if type(capacity) is not int or capacity < 1 or not device.is_cuda:
            raise ValueError("the CUDA point basis requires a positive cell storage size")
        self.capacity = capacity
        self.status = wp.zeros(2, dtype=int, device=device)
        self.backup = None

    def prepare(self, pic):
        offsets = pic.cell_particle_offsets
        if len(offsets) < 2 or (len(offsets) - 1) * self.capacity >= 2 ** 31:
            raise ValueError("unsupported point basis dimensions")
        wp.launch(_check_cell_counts, len(offsets) - 1, inputs=[
            offsets, len(pic.cell_particle_indices), self.status,
        ], device=self.status.device)
        # Warp 1.17 otherwise synchronizes for max_points_per_element().
        # Override only this quadrature's allocation size. Reject the entire
        # result if any actual cell count ever exceeds it, including at reset.
        pic._max_particles_per_cell = self.capacity

    def transfer(self, kind, source, destination, indices, n, offsets):
        _validate_layout(source, destination, indices, n, kind)
        if self.backup is None or len(self.backup) < len(offsets):
            self.backup = wp.empty_like(offsets)
        before = self.backup[:len(offsets)]
        wp.copy(before, offsets)
        kernel = masked_point_gather if kind == "gather" else masked_point_scatter
        wp.launch(kernel, len(indices), inputs=[source, indices, n, destination], device=self.status.device)
        wp.launch(_check_transfer, max(len(offsets), len(indices)), inputs=[
            before, offsets, indices, n, self.status,
        ], device=self.status.device)

    def validate(self):
        peak, failure = map(int, self.status.numpy())
        if failure:
            raise ValueError(f"invalid point transfer or CSR offsets, code {failure}")
        if peak > self.capacity:
            raise RuntimeError(f"PIC cell requires {peak} slots, allocated {self.capacity}")
        return peak


def _validate_layout(source,destination,indices,n,kind):
    if source.dtype!=wp.vec3 or destination.dtype!=wp.vec3 or indices.dtype!=wp.int32:
        raise ValueError('Only native single-precision vec3/int32 point impulse transfers are supported')
    if source.ndim!=1 or destination.ndim!=1 or indices.ndim!=1 or source.device!=destination.device or source.device!=indices.device:
        raise ValueError('Point warmstart arrays must be same-device one-dimensional arrays')
    if kind=='gather':
        valid_shape=source.shape[0]>=n and destination.shape[0]==indices.shape[0]
    elif kind=='scatter':
        valid_shape=destination.shape[0]>=n and source.shape[0]==indices.shape[0]
    else:raise ValueError('Unknown point transfer')
    if not valid_shape:raise ValueError('Unsupported physical-ID/evaluation-point warmstart layout')


def validate_transfer(source,destination,indices,n,kind):
    _validate_layout(source,destination,indices,n,kind)
    ids=indices.numpy()
    if not np.all((ids==QP_NULL)|((ids>=0)&(ids<n))):
        raise ValueError('Finalized PIC indices must be NULL_QP(-1) or valid physical PID; no index repair')
    valid=ids>=0;counts=np.bincount(ids[valid],minlength=n)
    return dict(valid_slots=int(valid.sum()),NULL_QP_slots=int((ids==QP_NULL).sum()),PID_min=int(ids[valid].min()) if np.any(valid) else None,PID_max=int(ids[valid].max()) if np.any(valid) else None,duplicate_PID_count=int((counts>1).sum()),physical_particle_count=int(n))


def validate_point_scope(solver,last_step_data,scratch,pic):
    if int(solver.model.world_count)!=1 or solver.strain_basis!='P0' or solver.collider_basis!='pic' or pic.total_point_count()!=solver.model.particle_count:
        raise ValueError('Unsupported point warmstart scope; no fallback')
    if not isinstance(last_step_data.ws_impulse_field.space.basis,fem.PointBasisSpace) or not isinstance(scratch.impulse_field.space.basis,fem.PointBasisSpace):
        raise ValueError('Expected current point collision impulse spaces')
    if isinstance(last_step_data.ws_stress_field.space.basis,fem.PointBasisSpace) or isinstance(scratch.sym_strain_test.space.basis,fem.PointBasisSpace):
        raise ValueError('Point strain warmstart unsupported; native strain/RHS must remain unchanged')

def transfer_point_impulses(solver,kind,source,destination,pic):
    n=int(solver.model.particle_count);indices=pic.cell_particle_indices
    checks = getattr(solver, "point_checks", None)
    if checks is not None and solver.masked_warmstart_observer is None:
        checks.transfer(kind, source, destination, indices, n, pic.cell_particle_offsets)
        solver.masked_warmstart_calls[kind] += 1
        return
    metadata=validate_transfer(source,destination,indices,n,kind)
    before=pic.cell_particle_offsets.numpy().copy()
    source_ptr=int(source.ptr);destination_ptr=int(destination.ptr);csr_ptr=int(pic.cell_particle_offsets.ptr)
    wp.launch(masked_point_gather if kind=='gather' else masked_point_scatter,dim=indices.shape[0],inputs=[source,indices,n,destination],device=solver.model.device)
    after=pic.cell_particle_offsets.numpy()
    solver.masked_warmstart_calls[kind]+=1
    record=dict(kind=kind,call=solver.masked_warmstart_calls[kind],source_ptr=source_ptr,source_shape=list(source.shape),destination_ptr=destination_ptr,destination_shape=list(destination.shape),index_ptr=int(indices.ptr),index_shape=list(indices.shape),**metadata,CSR_offset_ptr=csr_ptr,CSR_offset_shape=list(before.shape),CSR_tail_before=before[-4:].tolist(),CSR_tail_after=after[-4:].tolist(),CSR_sha_before=hashlib.sha256(before.tobytes()).hexdigest(),CSR_sha_after=hashlib.sha256(after.tobytes()).hexdigest(),CSR_unchanged=bool(np.array_equal(before,after)),NULL_QP_memory_access_skipped=True,duplicate_semantics='Native-style concurrent last-writer assignment, no averaging/reduction')
    if kind=='scatter':
        record['hypothetical_native_minus1_write_interval']=[destination_ptr-12,destination_ptr]
        record['hypothetical_overlap_with_owned_CSR_bytes']=max(0,min(destination_ptr,csr_ptr+before.nbytes)-max(destination_ptr-12,csr_ptr))
    solver.masked_warmstart_last=record
    if solver.masked_warmstart_observer is not None:solver.masked_warmstart_observer(record)
    if not record['CSR_unchanged']:raise RuntimeError('CSR changed across masked point warmstart transfer; no repair')
