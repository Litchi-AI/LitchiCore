"""On-device controller state and sampled deformation statistics for the VBD demo."""

import numpy as np
import warp as wp


@wp.kernel
def command(
    frame: wp.array(dtype=int), paths: wp.array2d(dtype=wp.vec3), enabled: wp.array(dtype=int),
    separated: wp.array(dtype=int), targets: wp.array(dtype=wp.vec3),
):
    e = wp.tid()
    j = wp.min(frame[e] + 1, paths.shape[0] - 1)
    mode = int(0)
    if enabled[e] != 0:
        mode = 1 + separated[e]
    targets[e] = paths[j, mode]
    frame[e] += 1


@wp.kernel
def _strain(
    tets: wp.array(dtype=wp.vec4i), rest: wp.array(dtype=float), size: int,
    x: wp.array(dtype=wp.vec3), keys: wp.array(dtype=float), minimum: wp.array(dtype=float),
):
    e, i = wp.tid()
    start = size * e
    indices = tets[i]
    a = x[start + indices[0]]
    b = x[start + indices[1]] - a
    c = x[start + indices[2]] - a
    d = x[start + indices[3]] - a
    ratio = wp.dot(b, wp.cross(c, d)) / rest[i]
    keys[e * tets.shape[0] + i] = wp.abs(ratio - 1.0)
    wp.atomic_min(minimum, e, ratio)


@wp.kernel
def _reference(
    ids: wp.array(dtype=int), rest: wp.array(dtype=wp.vec3), x: wp.array(dtype=wp.vec3),
    keys: wp.array(dtype=float),
):
    e, j = wp.tid()
    i = ids[j]
    keys[e * ids.shape[0] + j] = rest[i][2] - x[e * rest.shape[0] + i][2]


@wp.kernel
def _collect(
    cuts: wp.array(dtype=float), bonds: int, band: wp.array(dtype=int),
    rest: wp.array(dtype=wp.vec3), x: wp.array(dtype=wp.vec3), pose: wp.array(dtype=wp.transform),
    strain: wp.array(dtype=float), nt: int, reference: wp.array(dtype=float), nr: int,
    active: wp.array(dtype=int), separated: wp.array(dtype=int), peaks: wp.array2d(dtype=float),
):
    e = wp.tid()
    done = int(1)
    for i in range(bonds):
        if cuts[e * bonds + i] < 0.0:
            done = 0
    separated[e] = done
    high = float(-1.0e10)
    for j in range(band.shape[0]):
        v = band[j]
        high = wp.max(high, rest[v][2] - x[e * rest.shape[0] + v][2])
    mid = e * nr + nr // 2
    background = (reference[mid] + reference[e * nr + (nr - 1) // 2]) * 0.5
    percentile = float(nt - 1) * 0.99
    lo = int(percentile)
    start = e * nt + lo
    p99 = wp.lerp(strain[start], strain[start + 1], percentile - float(lo))
    peaks[e, 0] = wp.max(peaks[e, 0], high - background)
    peaks[e, 1] = wp.max(peaks[e, 1], p99)
    peaks[e, 2] = wp.max(peaks[e, 2], float(active[e]))
    peaks[e, 3] = wp.max(peaks[e, 3], -wp.transform_get_translation(pose[e])[2])


class Samples:
    """Use a single segmented sort for all local medians and percentiles."""

    def __init__(self, world):
        self.n = n = world.n
        self.device = world.device
        mesh = world.mesh
        self.tets = wp.array(mesh.tets, dtype=wp.vec4i)
        self.rest = wp.array(mesh.points, dtype=wp.vec3)
        self.det = wp.array(world.rest_det, dtype=float)
        self.band = wp.array(np.flatnonzero(world.top_band), dtype=int)
        self.ref = wp.array(np.flatnonzero(world.top_reference), dtype=int)
        if not (len(self.ref) and len(self.band)):
            raise ValueError("mesh resolution must sample the top band and reference")
        self.minimum = wp.ones(n, dtype=float)
        self.peaks = wp.zeros((n, 4), dtype=float)
        self.separated = wp.zeros(n, dtype=int)
        nt, nr = len(self.tets), len(self.ref)
        self.strain = wp.empty(2 * nt * n, dtype=float)
        self.reference = wp.empty(2 * nr * n, dtype=float)
        self.indices = wp.zeros(2 * n * max(nt, nr), dtype=int)
        self.tet_offsets = wp.array(np.arange(n + 1, dtype=np.int32) * nt, dtype=int)
        self.ref_offsets = wp.array(np.arange(n + 1, dtype=np.int32) * nr, dtype=int)
        self.peaks[:, 3].fill_(-1.0e10)

    def reset(self):
        self.minimum.fill_(1.0)
        self.peaks.zero_()
        self.peaks[:, 3].fill_(-1.0e10)
        self.separated.zero_()

    def update(self, w):
        """Match the original measurement cadence and update the next control branch."""
        nt, nr = len(self.tets), len(self.ref)
        x = w.state.particle_q
        with wp.ScopedDevice(self.device):
            wp.launch(_strain, (self.n, nt), inputs=[self.tets, self.det, len(self.rest), x,
                      self.strain, self.minimum])
            wp.launch(_reference, (self.n, nr), inputs=[self.ref, self.rest, x, self.reference])
            wp.utils.segmented_sort_pairs(self.strain, self.indices, self.n * nt, self.tet_offsets)
            wp.utils.segmented_sort_pairs(self.reference, self.indices, self.n * nr, self.ref_offsets)
            wp.launch(_collect, self.n, inputs=[w.cut_time, len(w.mesh.pairs), self.band,
                      self.rest, x, w.state.body_q, self.strain, nt, self.reference, nr,
                      w.active_contact, self.separated, self.peaks])
