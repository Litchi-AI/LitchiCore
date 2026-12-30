"""Six-face connectivity of per-world material fields on CUDA.

Each uninterrupted z-run is already connected. Union one edge per overlap
between adjacent rows, always pointing toward a smaller linear cell index.
A forest is one signed int per voxel. Air is -1, roots start at -2, and all
other cells point toward their root. Once unions finish, subtract run lengths
at the roots to count material without a separate histogram per voxel.
"""
from typing import Any

import numpy as np
import warp as wp


@wp.func
def _solid(field: wp.array2d(dtype=Any), e: int, i: int):
    return float(field[e, i]) > 0.0


@wp.kernel(enable_backward=False)
def _runs(field: wp.array2d(dtype=Any), nz: int, tree: wp.array2d(dtype=int), active: wp.array(dtype=int)):
    e, i = wp.tid()
    if active and active[e] == 0:
        return
    if not _solid(field, e, i):
        tree[e, i] = -1
        return
    z = i % nz
    if z > 0 and _solid(field, e, i - 1):
        return
    tree[e, i] = -2
    for j in range(i + 1, i + nz - z):
        if not _solid(field, e, j):
            break
        tree[e, j] = i


@wp.func
def _root(tree: wp.array2d(dtype=int), e: int, i: int):
    # Atomic reads pair with concurrent CAS. Path splitting is optional for
    # correctness; a lost compression race simply leaves a longer path.
    node = int(i)
    parent = wp.atomic_add(tree, e, node, 0)
    while parent >= 0:
        grand = wp.atomic_add(tree, e, parent, 0)
        if grand >= 0:
            wp.atomic_cas(tree, e, node, parent, grand)
        node = parent
        parent = grand
    return node


@wp.func
def union_edge(tree: wp.array2d(dtype=int), e: int, a: int, b: int):
    """Merge a live edge in one world before the component sizing pass."""
    x = _root(tree, e, a)
    y = _root(tree, e, b)
    while x != y:
        lo = wp.min(x, y)
        hi = wp.max(x, y)
        old = wp.atomic_cas(tree, e, hi, -2, lo)
        if old == -2:
            break
        x = _root(tree, e, old)
        y = _root(tree, e, lo)


@wp.kernel(enable_backward=False)
def _join(field: wp.array2d(dtype=Any), ny: int, nz: int, tree: wp.array2d(dtype=int), active: wp.array(dtype=int)):
    e, i = wp.tid()
    if active and active[e] == 0:
        return
    if not _solid(field, e, i):
        return
    start = i % nz == 0 or not _solid(field, e, i - 1)
    plane = ny * nz
    if i >= plane and _solid(field, e, i - plane):
        if start or not _solid(field, e, i - plane - 1):
            union_edge(tree, e, i, i - plane)
    if (i // nz) % ny > 0 and _solid(field, e, i - nz):
        if start or not _solid(field, e, i - nz - 1):
            union_edge(tree, e, i, i - nz)


@wp.kernel(enable_backward=False)
def _sizes(field: wp.array2d(dtype=Any), nz: int, tree: wp.array2d(dtype=int), active: wp.array(dtype=int)):
    e, i = wp.tid()
    if active and active[e] == 0:
        return
    if not _solid(field, e, i):
        return
    z = i % nz
    if z > 0 and _solid(field, e, i - 1):
        return
    length = int(1)
    for j in range(i + 1, i + nz - z):
        if not _solid(field, e, j):
            break
        length += 1
    r = _root(tree, e, i)
    wp.atomic_sub(tree, e, r, length)


@wp.kernel(enable_backward=False)
def _emit(tree: wp.array2d(dtype=int), minimum: int,
          count: wp.array(dtype=int), pairs: wp.array2d(dtype=wp.vec2i), active: wp.array(dtype=int)):
    e, i = wp.tid()
    if active and active[e] == 0:
        return
    v = tree[e, i]
    if v <= -2 - minimum:
        slot = wp.atomic_add(count, e, 1)
        if slot < pairs.shape[1]:
            pairs[e, slot] = wp.vec2i(i, -2 - v)


@wp.kernel(enable_backward=False)
def component_labels(tree: wp.array2d(dtype=int), out: wp.array2d(dtype=int)):
    """Write per-node root indices (-1 for inactive nodes) after all merges."""
    e, i = wp.tid()
    p = tree[e, i]
    if p == -1:
        out[e, i] = -1
        return
    node = int(i)
    while p >= 0:
        node = p
        p = tree[e, node]
    out[e, i] = node


class VoxelComponents:
    """Batched mutable workspace for float32 signed distances or uint8 masks.

    Pass a contiguous (worlds, nx*ny*nz) field, positive inside. compute()
    keeps counts and (minimum cell, size) pairs on the device; order is
    unspecified. Counts exceeding capacity signal truncation. The entire
    forest stays valid for labels() even if the compact output overflowed.
    """

    def __init__(self, dimensions, *, worlds=1, capacity=32, device=None):
        self.device = wp.get_device(device)
        if not self.device.is_cuda:
            raise ValueError("VoxelComponents requires CUDA")
        self.dimensions = tuple(int(x) for x in dimensions)
        if len(self.dimensions) != 3 or min(self.dimensions) < 1:
            raise ValueError("three positive dimensions are required")
        size = int(np.prod(self.dimensions, dtype=object))
        if size > 2**31 - 3 or worlds < 1 or capacity < 1:
            raise ValueError("invalid voxel workspace shape")
        self.shape = (int(worlds), size)
        self.tree = wp.empty(self.shape, dtype=int, device=self.device)
        self.count = wp.empty(worlds, dtype=int, device=self.device)
        self.pairs = wp.empty((worlds, capacity), dtype=wp.vec2i, device=self.device)

    def view(self, worlds):
        """Use a prefix of this workspace for a smaller, sequential batch.

        All three scratch arrays alias the original. Only one view may be in
        use at a time. Consume results before the next compute on either view.
        """
        from copy import copy

        if not 0 < worlds <= self.shape[0]:
            raise ValueError("invalid voxel workspace view size")
        result = copy(self)
        result.shape = (worlds, self.shape[1])
        result.tree = self.tree[:worlds]
        result.count = self.count[:worlds]
        result.pairs = self.pairs[:worlds]
        return result

    def compute(self, field, *, min_voxels=1, active=None):
        """An optional int32 mask leaves inactive trees untouched and reports zero pairs."""
        if active is not None and (active.device != self.device or active.dtype != wp.int32
                                   or active.shape != (self.shape[0],)):
            raise ValueError("expected a CUDA int32 connectivity mask per world")
        if (field.shape != self.shape or field.device != self.device or not field.is_contiguous
                or field.dtype not in (wp.float32, wp.uint8)):
            raise ValueError("expected a contiguous CUDA field matching the voxel workspace")
        if min_voxels < 1:
            raise ValueError("min_voxels must be positive")
        minimum = int(min(min_voxels, self.shape[1] + 1))
        _, ny, nz = self.dimensions
        self.count.zero_()
        for kernel, args in (
            (_runs, [field, nz, self.tree]),
            (_join, [field, ny, nz, self.tree]),
            (_sizes, [field, nz, self.tree]),
            (_emit, [self.tree, minimum, self.count, self.pairs]),
        ):
            wp.launch(kernel, self.shape, inputs=[*args, active], device=self.device)

    def labels(self, out):
        """Resolve all material labels for mesh transfer, ignoring size filters."""
        if (out.shape != self.shape or out.device != self.device or out.dtype != wp.int32
                or out.ptr == self.tree.ptr):
            raise ValueError("expected separate matching int32 label storage")
        wp.launch(component_labels, self.shape, inputs=[self.tree, out], device=self.device)

    def read(self, world=0):
        """Explicit observation boundary for the selected world's compact list."""
        count = int(self.count[world:world + 1].numpy()[0])
        if count > self.pairs.shape[1]:
            raise OverflowError(f"{count} voxel components exceed capacity {self.pairs.shape[1]}")
        if not count:
            return np.empty((0, 2), dtype=np.int32)
        result = self.pairs[world, :count].numpy()
        return result[np.lexsort((-result[:, 0], -result[:, 1]))]
