"""A batch of moving stocks and their dynamically allocated fragments."""

import numpy as np
import warp as wp

from . import stock_topology as t
from .device import cuda_device
from .voxel_components import VoxelComponents


class MovingStock:
    """CUDA fracture of a pair of moving stocks per world under a line edge.

    Stock geometry is specified by a flat signed field, its rest samples, and
    one toughness multiplier per sample. Specify two placements shared by
    the batch or a pair per world. The stock fields are the persistent
    CUDA observations. Scratch work scales with the number of changed stocks
    up to a bounded tile, independent of fragment capacity.
    """

    def __init__(
        self,
        worlds=1,
        *,
        stock,
        placement,
        span,
        fracture_scale,
        toughness,
        young,
        mu,
        density=985.0,
        kerf=None,
    ):
        self.device = cuda_device(wp.get_device())
        self.span, self.density = float(span), float(density)
        if (
            not np.isfinite([span, density]).all()
            or min(span, density) <= 0
            or not isinstance(worlds, int)
            or isinstance(worlds, bool)
            or worlds < 1
        ):
            raise ValueError("Positive world count, edge length and density required")
        if (
            not np.isfinite([young, mu, toughness]).all()
            or min(young, toughness) <= 0
            or mu < 0
            or (kerf is not None and (not np.isfinite(kerf) or kerf <= 0))
        ):
            raise ValueError(
                "Positive finite stiffness, toughness and kerf, and nonnegative friction required"
            )
        self.worlds = worlds
        self.geo = g = stock
        pitch = float(g.pitch)
        if (
            not np.isfinite(pitch)
            or pitch <= 0
            or np.shape(placement) not in ((2, 3), (worlds, 2, 3))
            or not np.isfinite(placement).all()
            or len(g.dims) != 3
            or min(g.dims) < 3
            or np.prod(g.dims) != g.count
            or g.count >= 2**31 - 3
            or np.shape(g.origin) != (3,)
            or not np.isfinite(g.origin).all()
            or np.shape(g.body) != (g.count,)
            or not np.isfinite(g.body).all()
            or not np.array_equal(g.cells, np.flatnonzero(g.body > 0.0))
            or len(g.cells) != g.nodes
            or not g.nodes
            or np.shape(g.xyz) != (g.nodes, 3)
            or not np.isfinite(g.xyz).all()
            or np.shape(fracture_scale) != (g.nodes,)
            or not np.isfinite(fracture_scale).all()
            or np.min(fracture_scale) <= 0
        ):
            raise ValueError(
                "Expected positive stock pitch, rest samples, strengths and two placements"
            )
        # One halo cell is required by centred gradients at the surface.
        coordinates = np.column_stack(np.unravel_index(g.cells, g.dims))
        if np.any(coordinates == 0) or np.any(coordinates >= np.asarray(g.dims) - 1):
            raise ValueError(
                "The stock field needs at least one cell of exterior padding"
            )
        if (
            np.max(np.sum(coordinates * coordinates, axis=0, dtype=np.int64))
            > 2**31 - 1
        ):
            raise ValueError("Second moments exceed signed 32-bit accumulator capacity")
        self.m = 2 * worlds
        self.n = self.m * t.SLOTS
        self.v = v = t.Volume()
        self.b = b = t.Solid()
        self.young = young
        self.mu = mu
        v.origin = wp.vec3(*g.origin)
        v.pitch = pitch
        v.dims = wp.vec3i(*[int(i) for i in g.dims])
        v.cells = wp.array(g.cells, dtype=int)
        v.rest = wp.array(g.xyz, dtype=wp.vec3)
        v.fracture_scale = wp.array(fracture_scale, dtype=float)
        v.body = wp.array(g.body, dtype=float)
        v.cellmass = density * pitch**3
        v.toughness = float(toughness)
        v.radius = 0.62 * pitch if kerf is None else 0.5 * kerf
        v.min_size = max(8, round(0.00035 / v.cellmass))
        self.k = self.m, g.nodes
        self.full = self.m, g.count
        v.phi = wp.empty(self.full, dtype=float)
        v.owner = wp.empty(self.full, dtype=int)
        v.anchor = wp.empty(self.k, dtype=int)
        v.distance = wp.empty(self.k, dtype=float)
        v.surface = wp.empty(self.k, dtype=int)
        v.surface_count = wp.empty(self.m, dtype=int)
        band = np.float32(pitch) * np.float32(1.04)
        initial = np.flatnonzero(g.body[g.cells] <= band).astype(np.int32)
        # Cluster nearby samples to reduce warp divergence at support and
        # tool contacts. Only the immutable initial band is sorted.
        xyz = coordinates[initial]
        key = np.zeros(len(initial), dtype=np.int64)
        for bit in range(int(max(g.dims)).bit_length()):
            for axis in range(3):
                key |= ((xyz[:, axis] >> bit) & 1) << (3 * bit + axis)
        self.surface = wp.array(initial[np.argsort(key)], dtype=int)
        self.contacts = self.m, max(1, len(initial))
        v.live = wp.empty((worlds, 2 * t.SLOTS + 1), dtype=int)
        v.rows = wp.empty(self.m, dtype=int)
        v.remaining = wp.zeros(1, dtype=int)
        inverse = np.full(g.count, -1, dtype=np.int32)
        inverse[g.cells] = np.arange(g.nodes, dtype=np.int32)
        self.inverse = wp.array(inverse, dtype=int)
        v.flags = wp.zeros((self.m, 2), dtype=int)
        v.counts = wp.zeros((self.m, 3), dtype=int)
        v.work = wp.zeros((self.m, 3), dtype=float)
        v.mask = wp.ones(worlds, dtype=int)
        v.probe = wp.zeros((worlds, 3), dtype=wp.spatial_vector)
        # Reuse connectivity storage by streaming compacted dirty rows
        # through the same workspace in a CUDA graph loop.
        self.chunk = chunk = min(self.m, max(1, (1 << 24) // g.count))
        self.connect = VoxelComponents(g.dims, worlds=chunk, capacity=t.SLOTS)
        self.temp = wp.empty(self.connect.shape, dtype=float)
        self.labels = wp.empty(self.connect.shape, dtype=int)
        self.slots = wp.empty((chunk, t.SLOTS), dtype=int)
        self.parents = wp.empty_like(self.slots)
        self.sums = wp.zeros((chunk * t.SLOTS, 10), dtype=int)
        self.bounds = wp.empty((chunk * t.SLOTS, 6), dtype=int)
        self.hits = wp.empty(self.n, dtype=int)
        self.active = wp.zeros(1, dtype=int)
        self.edges = wp.empty((self.n, 2, 2), dtype=wp.vec3)
        self.forward = wp.empty(self.n, dtype=wp.vec3)
        b.pos = wp.zeros(self.n, dtype=wp.vec3)
        b.world_min = wp.empty_like(b.pos)
        b.world_max = wp.empty_like(b.pos)
        b.lower = wp.empty_like(b.pos)
        b.upper = wp.empty_like(b.pos)
        b.rot = wp.zeros(self.n, dtype=wp.quat)
        b.vel = wp.zeros_like(b.pos)
        b.spin = wp.zeros_like(b.pos)
        b.strain = wp.zeros_like(b.pos)
        b.rate = wp.zeros_like(b.pos)
        b.pressure = wp.zeros_like(b.pos)
        b.center = wp.zeros_like(b.pos)
        b.load = wp.zeros(self.n, dtype=wp.spatial_vector)
        b.edge_load = wp.zeros_like(b.load)
        b.last = wp.zeros((self.n, 2), dtype=wp.vec3)
        b.mass = wp.zeros(self.n, dtype=float)
        b.inertia = wp.zeros(self.n, dtype=wp.mat33)
        starts = np.broadcast_to(placement, (worlds, 2, 3)).reshape(-1, 3)
        self.p0 = wp.array(np.repeat(starts, t.SLOTS, 0), dtype=wp.vec3)
        self._relabel_graph = None
        self.reset()

    def reset(self):
        v, b = self.v, self.b
        for buf in (
            b.vel,
            b.spin,
            b.last,
            b.strain,
            b.rate,
            b.mass,
            b.pressure,
            b.center,
            b.inertia,
            b.edge_load,
            b.load,
            v.counts,
            v.probe,
            v.work,
        ):
            buf.zero_()
        b.rot.fill_(wp.quat_identity())
        wp.copy(b.pos, self.p0)
        wp.launch(t.reset_field, self.full, [v])
        v.flags.fill_(1)
        v.flags[:, 1].zero_()
        wp.launch(t.reset_nodes, self.k, [v, self.surface])
        v.remaining.fill_(self.m)
        self.relabel()
        v.flags[:, 0].zero_()

    def carve(self, old, new):
        """Measure a line sweep per live component from CUDA tool transforms."""
        b, v = self.b, self.v
        b.edge_load.zero_()
        v.probe.zero_()
        self.hits.zero_()
        self.active.zero_()
        wp.launch(
            t.blade, self.n, [v, b, old, new, self.span, self.edges, self.forward]
        )
        wp.launch(t.test_edges, (self.n, 128), [v, self.edges, self.hits, self.active])
        if self.device.stream.is_capturing:
            wp.capture_if(self.active, self._fracture, tips=new)
        else:
            # Eager capture_if would copy its condition to the CPU.
            self._fracture(new)

    def _fracture(self, tips):
        wp.launch(
            t.consume,
            self.k,
            [self.v, self.b, self.edges, self.forward, self.hits, tips],
        )

    def relabel(self):
        """Drain changed stocks on the device, including during eager reset."""
        if self.device.stream.is_capturing:
            self._relabel()
            return
        if self._relabel_graph is None:
            with wp.ScopedCapture(device=self.device) as capture:
                self._relabel()
            self._relabel_graph = capture.graph
        wp.capture_launch(self._relabel_graph)

    def _relabel(self):
        wp.capture_while(self.v.remaining, self._update_chunk)
        wp.launch(t.collect_live, self.worlds, [self.v, self.b])

    def _update_chunk(self):
        c, v, n = self.connect, self.v, self.chunk
        wp.launch(t.active_rows, c.shape, [v, self.temp])
        c.compute(self.temp, min_voxels=v.min_size)
        c.labels(self.labels)
        wp.launch(t.assign, n, [v, self.b, c.count, c.pairs, self.slots, self.parents])
        wp.launch(t.displace, (n, self.geo.nodes), [v, self.labels])
        self.sums.zero_()
        self.bounds.zero_()
        self.bounds[:, :3].fill_(0x7FFFFFFF)
        wp.launch(
            t.moments,
            (n, self.geo.count // int(self.geo.dims[2])),
            [
                v,
                self.labels,
                c.count,
                c.pairs,
                self.slots,
                self.sums,
                self.inverse,
                self.bounds,
            ],
        )
        wp.launch(t.mass_properties, n * t.SLOTS, [v, self.b, self.sums, self.bounds])
        wp.launch(t.finish_chunk, 1, [v, n])
