"""Area removed by convex sweeps through the current triangular sheet.

Preview only. An accepted cut still uses the mesh's provenance and edge
splitting rules. All worlds share the same rest topology until a cut.
"""
from itertools import combinations

import numpy as np
import warp as wp

from .device import cuda_device

F = wp.float64
# A convex hull of 16 points has at most 28 facets. A triangle grows
# by at most one vertex per plane in Sutherland-Hodgman clipping.
Polygon = wp.types.vector(length=32, dtype=F)


@wp.struct
class Hulls:
    pieces: int
    triples: wp.array(dtype=wp.vec3i)
    corners: wp.array2d(dtype=wp.vec3d)
    candidates: wp.array2d(dtype=wp.vec4d)
    planes: wp.array2d(dtype=wp.vec4d)
    sizes: wp.array(dtype=int)
    lo: wp.array(dtype=wp.vec3d)
    hi: wp.array(dtype=wp.vec3d)
    area: wp.array(dtype=F)
    invalid: wp.array(dtype=int)


@wp.kernel(enable_backward=False)
def _support(p: Hulls, active: wp.array(dtype=int)):
    i, j = wp.tid()
    if active[i // p.pieces] == 0:
        return
    p.candidates[i, j] = wp.vec4d()
    ids = p.triples[j]
    a = p.corners[i, ids[0]]
    cross = wp.cross(p.corners[i, ids[1]]-a, p.corners[i, ids[2]]-a)
    if wp.length(cross) <= F(1.e-22):
        return
    n = wp.normalize(cross)
    lo = F(0.)
    hi = F(0.)
    for k in range(16):
        v = wp.dot(n, p.corners[i, k]-a)
        lo, hi = wp.min(lo, v), wp.max(hi, v)
    tol = F(2.e-14)
    if hi > tol and lo < -tol:
        return
    if hi > -lo:
        n = -n
    p.candidates[i, j] = wp.vec4d(n[0], n[1], n[2], wp.dot(n, a))


@wp.kernel(enable_backward=False)
def _hulls(p: Hulls, active: wp.array(dtype=int)):
    i = wp.tid()
    p.sizes[i] = 0
    p.area[i] = F(0.)
    if active[i // p.pieces] == 0:
        return
    lo = wp.vec3d(p.corners[i, 0])
    hi = wp.vec3d(p.corners[i, 0])
    for j in range(16):
        lo = wp.min(lo, p.corners[i, j])
        hi = wp.max(hi, p.corners[i, j])
    p.lo[i] = lo
    p.hi[i] = hi
    count = int(0)
    # Compact in triple order. Multiple triples can support the same face.
    for j in range(p.triples.shape[0]):
        plane = p.candidates[i, j]
        if wp.dot(plane, plane) < F(.5):
            continue
        unique = bool(True)
        for k in range(count):
            diff = p.planes[i, k] - plane
            if wp.dot(diff, diff) < F(1.e-20):
                unique = False
                break
        if unique:
            if count == p.planes.shape[1]:
                p.invalid[i] = 1
                return
            p.planes[i, count] = plane
            count += 1
    if count < 4:
        p.invalid[i] = 1
    p.sizes[i] = count


@wp.func
def _fraction(p: Hulls, i: int, origin: wp.vec3d, u: wp.vec3d, v: wp.vec3d):
    # Work in barycentric coordinates. The fraction of the unit triangle
    # applies to the rest area even for a strained or tilted element.
    x = Polygon()
    y = Polygon()
    x[1] = F(1.)
    y[2] = F(1.)
    size = int(3)
    for j in range(p.sizes[i]):
        plane = p.planes[i, j]
        n = wp.vec3d(plane[0], plane[1], plane[2])
        a, b, c = wp.dot(n, u), wp.dot(n, v), wp.dot(n, origin) - plane[3]
        high = c + wp.max(F(0.), wp.max(a, b))
        low = c + wp.min(F(0.), wp.min(a, b))
        if low > F(0.):
            return F(0.)
        if high <= F(0.):
            continue
        tx = Polygon()
        ty = Polygon()
        count = int(0)
        ox = F(x[size-1])
        oy = F(y[size-1])
        old = a*ox + b*oy + c
        for k in range(size):
            px = F(x[k])
            py = F(y[k])
            d = a*px + b*py + c
            if (old < F(0.) and d > F(0.)) or (old > F(0.) and d < F(0.)):
                t = old/(old - d)
                tx[count] = ox + (px-ox)*t
                ty[count] = oy + (py-oy)*t
                count += 1
            if d <= F(0.):
                tx[count] = px
                ty[count] = py
                count += 1
            ox, oy = px, py
            old = d
        if count < 3:
            return F(0.)
        x, y = tx, ty
        size = count
    area = F(0.)
    for j in range(1, size-1):
        area += (x[j]-x[0])*(y[j+1]-y[0]) - (y[j]-y[0])*(x[j+1]-x[0])
    return wp.abs(area)


@wp.kernel(enable_backward=False)
def _area(p: Hulls, positions: wp.array2d(dtype=wp.vec3d), faces: wp.array(dtype=wp.vec3i),
          rest_area: wp.array(dtype=F)):
    i, j = wp.tid()
    if p.sizes[i] == 0:
        return
    f = faces[j]
    e = i // p.pieces
    a, b, c = positions[e, f[0]], positions[e, f[1]], positions[e, f[2]]
    lo = wp.min(a, wp.min(b, c))
    hi = wp.max(a, wp.max(b, c))
    for k in range(3):
        if lo[k] > p.hi[i][k] or hi[k] < p.lo[i][k]:
            return
    amount = _fraction(p, i, a, b-a, c-a)
    if amount > F(0.):
        wp.atomic_add(p.area, i, amount * rest_area[j])


class SweptArea:
    """One independent result per 16-corner convex volume, in square metres."""

    def __init__(self, n, pieces, *, device):
        self.device = d = cuda_device(device)
        self.n = n
        rows = n * pieces
        if n < 1 or pieces < 1 or rows*560 >= 2**31:
            raise ValueError("invalid convex sweep dimensions")
        self.hulls = p = Hulls()
        p.pieces = pieces
        p.triples = wp.array(np.array(list(combinations(range(16), 3))), dtype=wp.vec3i, device=d)
        p.corners = wp.empty((rows, 16), dtype=wp.vec3d, device=d)
        p.candidates = wp.empty((rows, len(p.triples)), dtype=wp.vec4d, device=d)
        p.planes = wp.empty((rows, 28), dtype=wp.vec4d, device=d)
        p.sizes = wp.empty(rows, dtype=int, device=d)
        p.lo = wp.empty(rows, dtype=wp.vec3d, device=d)
        p.hi = wp.empty_like(p.lo)
        p.area = wp.empty(rows, dtype=F, device=d)
        p.invalid = wp.zeros(rows, dtype=int, device=d)
        self.active = wp.ones(n, dtype=int, device=d)

    def topology(self, uv, faces):
        from .cuttable_sheet import triangle_areas

        if (len(self.hulls.area)*len(faces) >= 2**31 or np.min(faces) < 0
                or np.max(faces) >= len(uv)):
            raise ValueError("invalid sheet indexing")
        self.vertices = len(uv)
        self.faces = wp.array(faces, dtype=wp.vec3i, device=self.device)
        self.rest_area = wp.array(triangle_areas(uv, faces), dtype=F, device=self.device)

    def measure(self, positions):
        if (positions.device != self.device or positions.dtype != wp.vec3d
                or positions.shape != (self.n, self.vertices)):
            raise ValueError("expected current CUDA sheet positions for each world")
        p = self.hulls
        wp.launch(_support, p.candidates.shape, inputs=[p, self.active], device=self.device)
        wp.launch(_hulls, len(p.area), inputs=[p, self.active], device=self.device)
        wp.launch(_area, (len(p.area), len(self.faces)),
                  inputs=[p, positions, self.faces, self.rest_area], device=self.device)
        return p.area

    def validate(self):
        if self.hulls.invalid.numpy().any():
            raise RuntimeError("invalid or numerically degenerate swept convex hull")
