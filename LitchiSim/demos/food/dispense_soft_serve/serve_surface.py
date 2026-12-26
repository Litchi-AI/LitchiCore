"""Display surface of the recorded soft serve: anisotropic kernels (Yu and Turk 2013) on the GPU.

Each recorded particle spreads along the sheet its neighbours span and stays thin across it, so the extruded star
ridges keep their edges while the particle noise between them is averaged out. Marching cubes extracts the surface,
and a fine relief anchored to material coordinates adds the grain of ice and air cells. Observation only: no particle
state is written back.
"""
from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
import warp as wp
from warp.geometry import IsoSurfaceMarchingCubes

from litchisim.render.ovrtx.solids import unit


@wp.kernel
def _fit(grid: wp.uint64, x: wp.array(dtype=wp.vec3), radius: float, spacing: float, pull: float, flat: float, melt: float,
         centre: wp.array(dtype=wp.vec3), shape: wp.array(dtype=wp.mat33)):
    """Smoothed centre and inverse kernel matrix of each particle from its neighbours' covariance."""
    i = wp.tid()
    p = x[i]
    total, mean = float(0.), wp.vec3(0., 0., 0.)
    for j in wp.hash_grid_query(grid, p, radius):
        d = wp.length(x[j]-p)/radius
        if d < 1.:
            w = 1.-d*d*d
            total += w
            mean += w*x[j]
    mean = mean/total
    cov = wp.mat33(0., 0., 0., 0., 0., 0., 0., 0., 0.)
    count = int(0)
    for j in wp.hash_grid_query(grid, p, radius):
        d = wp.length(x[j]-p)/radius
        if d < 1.:
            r = x[j]-mean
            cov += (1.-d*d*d)*wp.outer(r, r)
            count += 1
    cov = cov/total
    centre[i] = (1.-pull)*p+pull*mean
    # Torn threads and lone crumbs have few neighbours: they spread out and melt into a rounded tip.
    full = 4.18879*wp.pow(radius/spacing, 3.)
    spread = 1.+melt*wp.clamp(1.-float(count)/(.3*full), 0., 1.)
    if count < 12:
        s = 1./(spacing*spread)
        shape[i] = wp.diag(wp.vec3(s, s, s))
        return
    q, e = wp.eig3(cov)
    top = wp.max(e[0], wp.max(e[1], e[2]))
    a = wp.vec3(wp.sqrt(wp.max(e[0]/top, flat*flat)), wp.sqrt(wp.max(e[1]/top, flat*flat)), wp.sqrt(wp.max(e[2]/top, flat*flat)))
    volume = wp.pow(a[0]*a[1]*a[2], 1./3.)      # equal kernel volume, so the iso level keeps its meaning
    a = a/volume
    shape[i] = q*wp.diag(wp.vec3(1./a[0], 1./a[1], 1./a[2]))*wp.transpose(q)/(spacing*spread)


@wp.kernel
def _splat(centre: wp.array(dtype=wp.vec3), shape: wp.array(dtype=wp.mat33), lo: wp.vec3, h: float, reach: float,
           width: float, spacing: float, field: wp.array3d(dtype=float)):
    i = wp.tid()
    c = (centre[i]-lo)/h
    G = shape[i]/width
    n = int(wp.ceil(reach/h))
    a, b, k = int(wp.round(c[0])), int(wp.round(c[1])), int(wp.round(c[2]))
    weight = wp.determinant(G)*spacing*spacing*spacing
    for dx in range(-n, n+1):
        for dy in range(-n, n+1):
            for dz in range(-n, n+1):
                u, v, w = a+dx, b+dy, k+dz
                if u < 0 or v < 0 or w < 0 or u >= field.shape[0] or v >= field.shape[1] or w >= field.shape[2]:
                    continue
                r = G*(wp.vec3(float(u), float(v), float(w))-c)*h
                q = wp.dot(r, r)
                if q < 9.:
                    wp.atomic_add(field, u, v, w, weight*wp.exp(-.5*q))


@wp.kernel
def _blur(src: wp.array3d(dtype=float), axis: int, dst: wp.array3d(dtype=float)):
    i, j, k = wp.tid()
    s = float(0.)
    for d in range(-2, 3):
        w = .0625 if wp.abs(d) == 2 else (.25 if wp.abs(d) == 1 else .375)
        u = wp.clamp(i+(d if axis == 0 else 0), 0, src.shape[0]-1)
        v = wp.clamp(j+(d if axis == 1 else 0), 0, src.shape[1]-1)
        t = wp.clamp(k+(d if axis == 2 else 0), 0, src.shape[2]-1)
        s += w*src[u, v, t]
    dst[i, j, k] = s


@wp.kernel
def _extreme(src: wp.array3d(dtype=float), axis: int, reach: int, sign: float, dst: wp.array3d(dtype=float)):
    """Running maximum (sign 1) or minimum (sign -1) along one axis."""
    i, j, k = wp.tid()
    s = sign*src[i, j, k]
    for d in range(-reach, reach+1):
        u = wp.clamp(i+(d if axis == 0 else 0), 0, src.shape[0]-1)
        v = wp.clamp(j+(d if axis == 1 else 0), 0, src.shape[1]-1)
        t = wp.clamp(k+(d if axis == 2 else 0), 0, src.shape[2]-1)
        s = wp.max(s, sign*src[u, v, t])
    dst[i, j, k] = sign*s


@wp.kernel
def _finish(v: wp.array(dtype=wp.vec3), lo: wp.vec3, h: float, field: wp.array3d(dtype=float), grid: wp.uint64,
            x: wp.array(dtype=wp.vec3), rest: wp.array(dtype=wp.vec3), radius: float,
            waves: wp.array(dtype=wp.vec4), amps: wp.array(dtype=float), out: wp.array(dtype=wp.vec3)):
    """World vertex, displaced along the field gradient by the relief at its averaged material coordinate."""
    i = wp.tid()
    g = v[i]
    a, b, c = int(g[0]), int(g[1]), int(g[2])
    f = wp.vec3(g[0]-float(a), g[1]-float(b), g[2]-float(c))
    grad = wp.vec3(0., 0., 0.)
    for m in range(8):
        dx, dy, dz = m & 1, (m >> 1) & 1, (m >> 2) & 1
        w = (f[0] if dx else 1.-f[0])*(f[1] if dy else 1.-f[1])*(f[2] if dz else 1.-f[2])
        p0 = wp.clamp(a+dx, 1, field.shape[0]-2)
        p1 = wp.clamp(b+dy, 1, field.shape[1]-2)
        p2 = wp.clamp(c+dz, 1, field.shape[2]-2)
        grad += w*wp.vec3(field[p0+1, p1, p2]-field[p0-1, p1, p2], field[p0, p1+1, p2]-field[p0, p1-1, p2],
                          field[p0, p1, p2+1]-field[p0, p1, p2-1])
    n = -wp.normalize(grad)
    p = lo+h*g
    total, r = float(0.), wp.vec3(0., 0., 0.)
    for j in wp.hash_grid_query(grid, p, radius):
        d = wp.length(x[j]-p)/radius
        if d < 1.:
            w = (1.-d*d)*(1.-d*d)*(1.-d*d)
            total += w
            r += w*rest[j]
    r = r/wp.max(total, 1e-9)
    relief = float(0.)
    for k in range(waves.shape[0]):
        q = waves[k]
        relief += amps[k]*wp.sin(q[0]*r[0]+q[1]*r[1]+q[2]*r[2]+q[3])
    out[i] = p+n*relief


@wp.kernel
def _vertex_normals(v: wp.array(dtype=wp.vec3), f: wp.array(dtype=int), n: wp.array(dtype=wp.vec3)):
    t = wp.tid()
    a, b, c = f[3*t], f[3*t+1], f[3*t+2]
    area = wp.cross(v[b]-v[a], v[c]-v[a])
    wp.atomic_add(n, a, area)
    wp.atomic_add(n, b, area)
    wp.atomic_add(n, c, area)


class ServeSurface:
    def __init__(self, look, spacing, device='cuda:0'):
        self.look, self.spacing, self.device = look, spacing, device
        rng = np.random.default_rng(11)
        waves, amps = [], []
        for scale, amp in look['relief']:
            d = rng.normal(size=(8, 3))
            d /= np.linalg.norm(d, axis=1, keepdims=True)
            waves.append(np.c_[d*2*np.pi/scale*(.75+.5*rng.random((8, 1))), rng.random(8)*2*np.pi])
            amps.append(np.full(8, amp/8**.5))
        self.waves = wp.array(np.concatenate(waves).astype(np.float32), dtype=wp.vec4, device=device)
        self.amps = wp.array(np.concatenate(amps).astype(np.float32), dtype=float, device=device)
        self.grid = wp.HashGrid(128, 128, 128, device=device)

    def __call__(self, points, rest, centre):
        """Vertices, faces and normals of one frame's serve from its particles and their material coordinates.

        The serve lies within ``bulk_radius`` of the cup axis ``centre``. Crumbs thrown further away are reconstructed
        one by one, so a stray particle never coarsens the grid of the serve itself.
        """
        near = np.hypot(*(points[:, :2]-np.asarray(centre)[:2]).T) < self.look['bulk_radius_m']
        groups = [np.flatnonzero(near)] if near.any() else []
        far = np.flatnonzero(~near)
        if len(far):
            links = cKDTree(points[far]).sparse_distance_matrix(cKDTree(points[far]), 2.5*self.spacing, output_type='coo_matrix')
            labels = connected_components(links, directed=False)[1]
            groups += [far[labels == k] for k in range(labels.max()+1)]
        with wp.ScopedMempool(self.device, False):     # give the grids back before the renderer starts
            parts = [self._surface(points[g], rest[g]) for g in groups]
        start = np.cumsum([0]+[len(v) for v, _, _ in parts])
        v, n = (np.concatenate([part[i] for part in parts]) for i in (0, 2))
        f = np.concatenate([part[1]+k for part, k in zip(parts, start)])
        # Crumbs smaller than the display can resolve would only sparkle.
        piece = connected_components(coo_matrix((np.ones(len(f)*2), (f[:, [0, 1]].ravel(), f[:, [1, 2]].ravel())), [len(v)]*2),
                                     directed=False)[1]
        lo, hi = np.full((piece.max()+1, 3), np.inf), np.full((piece.max()+1, 3), -np.inf)
        np.minimum.at(lo, piece, v)
        np.maximum.at(hi, piece, v)
        shown = (hi-lo).max(1)[piece] > self.look['crumb_m']
        index = np.cumsum(shown)-1
        return v[shown], index[f[shown[f[:, 0]]]].astype(np.int32), n[shown]

    def _surface(self, points, rest):
        look, s, dev = self.look, self.spacing, self.device
        h, radius, reach = float(look['voxel_m']), look['fit_radius']*s, look['reach']*s
        lo = points.min(0)-reach-2*h
        shape = tuple(int(k) for k in np.ceil((points.max(0)+reach+2*h-lo)/h).astype(int)+1)
        if np.prod(shape) > look['max_cells']:
            raise RuntimeError(f'serve surface grid {shape} exceeds render.serve.max_cells')
        x = wp.array(points, dtype=wp.vec3, device=dev)
        r = wp.array(np.asarray(rest, np.float32), dtype=wp.vec3, device=dev)
        self.grid.build(x, radius)
        centre, G = wp.zeros(len(points), dtype=wp.vec3, device=dev), wp.zeros(len(points), dtype=wp.mat33, device=dev)
        wp.launch(_fit, len(points), [self.grid.id, x, radius, s, look['pull'], look['flatness'], look['melt']],
                  [centre, G], device=dev)
        field, scratch = wp.zeros(shape, dtype=float, device=dev), wp.zeros(shape, dtype=float, device=dev)
        origin = wp.vec3(*map(float, lo))
        wp.launch(_splat, len(points), [centre, G, origin, h, reach, look['width'], s], [field], device=dev)
        # Surface tension closes pinholes and slits narrower than gap_m.
        for sign in (1., -1.):
            for axis in range(3):
                wp.launch(_extreme, shape, [field, axis, round(look['gap_m']/(2*h)), sign], [scratch], device=dev)
                field, scratch = scratch, field
        for axis in range(3):
            wp.launch(_blur, shape, [field, axis], [scratch], device=dev)
            field, scratch = scratch, field
        cubes = IsoSurfaceMarchingCubes(*shape)
        # Unit density inside a filled region: the Gaussian's integral over one particle's own volume.
        cubes.surface(field, look['iso']*(2*np.pi)**1.5)
        v, f = cubes.verts, cubes.indices
        out, area = wp.zeros(len(v), dtype=wp.vec3, device=dev), wp.zeros(len(v), dtype=wp.vec3, device=dev)
        wp.launch(_finish, len(v), [v, origin, h, field, self.grid.id, x, r, 2.2*s, self.waves, self.amps], [out], device=dev)
        wp.launch(_vertex_normals, len(f)//3, [out, f], [area], device=dev)
        # Marching cubes winds towards the denser side; the subsurface shader needs outward faces.
        return out.numpy(), f.numpy().reshape(-1, 3)[:, ::-1], -unit(area.numpy())
