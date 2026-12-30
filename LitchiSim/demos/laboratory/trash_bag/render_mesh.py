"""The bag's render mesh from the simulated film, per frame on the GPU, as a real-time renderer gets it.

Loop subdivision (a fixed sparse matrix, mesh.subdivided), Taubin smoothing (removes the ripples a film buckling at the grid's
own scale leaves, which read as a quilted pattern; the Blender bag had 3.5x the vertices and its wrinkles came
from render-time detail), a causal one-euro filter, then every point kept at least a clearance outside the
colliders (the subdivided surface rounds the film's corners and the filter lags, so either can put a point
inside the bin wall or the contents). About 2 ms a frame.
"""

import numpy as np
import warp as wp

from .mesh import boundary_vertices, edges

TAUBIN_LAMBDA, TAUBIN_MU = 0.5, -0.53


@wp.kernel
def subdivide(indptr: wp.array(dtype=int), indices: wp.array(dtype=int), weights: wp.array(dtype=float),
              base: wp.array(dtype=wp.vec3), first: int, out: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    p = wp.vec3(0.0)
    for k in range(indptr[i], indptr[i + 1]):
        p += weights[k] * base[first + indices[k]]
    out[i] = p


@wp.kernel
def laplacian_step(points: wp.array(dtype=wp.vec3), indptr: wp.array(dtype=int), indices: wp.array(dtype=int),
                   factor: float, out: wp.array(dtype=wp.vec3)):
    """out = p + factor (mean of the neighbours - p); vertices without neighbours listed stay."""
    i = wp.tid()
    p = points[i]
    n = indptr[i + 1] - indptr[i]
    if n == 0:
        out[i] = p
        return
    mean = wp.vec3(0.0)
    for k in range(indptr[i], indptr[i + 1]):
        mean += points[indices[k]]
    out[i] = p + factor * (mean / float(n) - p)


@wp.kernel
def one_euro(points: wp.array(dtype=wp.vec3), dt: float, min_cutoff: float, beta: float, reset: int,
             filtered: wp.array(dtype=wp.vec3), speed: wp.array(dtype=float)):
    """Causal speed-adaptive low-pass: cutoff min_cutoff [Hz] at rest, raised by beta per m/s (the speed itself
    low-passed at 1 Hz), so slow jitter is smoothed and fast motion barely lags."""
    i = wp.tid()
    x = points[i]
    if reset != 0:
        filtered[i] = x
        speed[i] = 0.0
        return
    prev = filtered[i]
    s = speed[i] + (1.0 - wp.exp(-dt * 2.0 * wp.pi)) * (wp.length(x - prev) / dt - speed[i])
    alpha = 1.0 - wp.exp(-dt * 2.0 * wp.pi * (min_cutoff + beta * s))
    filtered[i] = prev + alpha * (x - prev)
    speed[i] = s


@wp.kernel
def keep_clear(meshes: wp.array(dtype=wp.uint64), lifted: wp.array(dtype=int), dz: wp.array(dtype=float),
               clock: wp.array(dtype=float), fps: float, clearance: float, offset: wp.vec3,
               points: wp.array(dtype=wp.vec3), out: wp.array(dtype=wp.vec3)):
    """points (in the simulation's frame) to out (shifted by offset), each at least clearance outside every
    collider; lifted colliders risen by dz at the clock's frame (row k: frame k + 1)."""
    i = wp.tid()
    x = wp.clamp(clock[0] * fps, 0.0, float(dz.shape[0] - 1))
    f0 = int(wp.floor(x))
    f1 = wp.min(f0 + 1, dz.shape[0] - 1)
    rise = dz[f0] * (1.0 - (x - float(f0))) + dz[f1] * (x - float(f0))
    p = points[i]
    for m in range(meshes.shape[0]):
        shift = wp.vec3(0.0, 0.0, rise * float(lifted[m]))
        q = p - shift
        # inside or outside by winding number: the normal test flips near the edges of a mesh that is not
        # watertight (the bin), and would pull a point 8 mm outside onto the surface
        hit = wp.mesh_query_point_sign_winding_number(meshes[m], q, clearance + 0.01)
        if hit.result:
            c = wp.mesh_eval_position(meshes[m], hit.face, hit.u, hit.v)
            if wp.length(q - c) * hit.sign < clearance:
                p = c + wp.mesh_eval_face_normal(meshes[m], hit.face) * clearance + shift
    out[i] = p + offset


class RenderMesh:
    """subdivision: scipy sparse (render points x film particles); colliders: [(vertices, triangles, lifted)] in
    the simulation's frame; offset: added to the output (the simulation's frame to world); triangles, taubin: the
    render mesh's triangles and the number of Taubin pairs (TAUBIN_LAMBDA, TAUBIN_MU) over its interior vertices
    (the boundary, the bag's mouth, stays); smooth: (min cutoff [Hz], beta) of the one-euro filter, or None."""

    def __init__(self, subdivision, colliders, dz, offset, clearance=0.0008, smooth=None, fps=24.0, triangles=None,
                 taubin=0, device=None):
        self.device = wp.get_device(device)
        self.taubin = taubin
        if taubin:
            key = edges(triangles)
            boundary = np.zeros(subdivision.shape[0], bool)
            boundary[boundary_vertices(triangles)] = True
            pairs = np.concatenate([key, key[:, ::-1]])
            pairs = pairs[~boundary[pairs[:, 0]]]  # boundary vertices get no neighbours: they stay
            pairs = pairs[np.lexsort((pairs[:, 1], pairs[:, 0]))]
            ptr = np.searchsorted(pairs[:, 0], np.arange(subdivision.shape[0] + 1))
            self.adj_ptr = wp.array(ptr.astype(np.int32), dtype=int, device=self.device)
            self.adj = wp.array(pairs[:, 1].astype(np.int32), dtype=int, device=self.device)
        csr = subdivision.tocsr()
        self.indptr = wp.array(csr.indptr.astype(np.int32), dtype=int, device=self.device)
        self.indices = wp.array(csr.indices.astype(np.int32), dtype=int, device=self.device)
        self.weights = wp.array(csr.data.astype(np.float32), dtype=float, device=self.device)
        n = csr.shape[0]
        self.raw, self.scratch, self.filtered, self.out = (wp.zeros(n, dtype=wp.vec3, device=self.device)
                                                           for _ in range(4))
        self.speed = wp.zeros(n, dtype=float, device=self.device)
        self._meshes = [wp.Mesh(points=wp.array(np.asarray(v, np.float32), dtype=wp.vec3, device=self.device),
                                indices=wp.array(np.asarray(t, np.int32).flatten(), dtype=wp.int32, device=self.device),
                                support_winding_number=True)
                        for v, t, _ in colliders]
        self.mesh_ids = wp.array([m.id for m in self._meshes], dtype=wp.uint64, device=self.device)
        self.lifted = wp.array([int(lift) for _, _, lift in colliders], dtype=int, device=self.device)
        # A single live device height during simulation or a sampled trace for offline replay.
        self.dz = dz if isinstance(dz, wp.array) else wp.array(np.asarray(dz, np.float32), dtype=float, device=self.device)
        self.offset = wp.vec3(*map(float, offset))
        self.clearance, self.smooth, self.fps = clearance, smooth, fps
        self.reset = 1

    def update(self, particle_q, first, clock):
        """Launches only: the render points of the film particles first.. at the clock's time."""
        n = self.out.shape[0]
        wp.launch(subdivide, dim=n, inputs=[self.indptr, self.indices, self.weights, particle_q, first, self.raw],
                  device=self.device)
        for _ in range(self.taubin):
            for factor in (TAUBIN_LAMBDA, TAUBIN_MU):
                wp.launch(laplacian_step, dim=n, inputs=[self.raw, self.adj_ptr, self.adj, factor, self.scratch],
                          device=self.device)
                self.raw, self.scratch = self.scratch, self.raw
        src = self.raw
        if self.smooth is not None:
            wp.launch(one_euro, dim=n, inputs=[self.raw, 1.0 / self.fps, self.smooth[0], self.smooth[1], self.reset,
                                               self.filtered, self.speed], device=self.device)
            src = self.filtered
        self._keep_clear(src, clock, self.out)
        self.reset = 0
        return self.out

    def _keep_clear(self, points, clock, out):
        wp.launch(keep_clear, dim=out.shape[0], inputs=[self.mesh_ids, self.lifted, self.dz, clock, self.fps, self.clearance,
                                                        self.offset, points, out], device=self.device)

    def clear(self, points, clock):
        """World positions (numpy) of any points in the simulation's frame, kept clear of the colliders."""
        src = wp.array(np.asarray(points, np.float32), dtype=wp.vec3, device=self.device)
        out = wp.empty_like(src)
        self._keep_clear(src, clock, out)
        return out.numpy().astype(float)
