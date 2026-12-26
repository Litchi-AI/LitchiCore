"""Restore shallow box/mesh face contacts from a full vertex support query on CUDA."""
import numpy as np
import warp as wp


@wp.struct
class Faces:
    board: int
    half: wp.vec3
    lookup: wp.array(dtype=int)
    geom: wp.array(dtype=int)
    verts: wp.array2d(dtype=wp.vec3)
    counts: wp.array(dtype=int)
    local: wp.array2d(dtype=wp.vec3)
    deepest: wp.array(dtype=float)
    ids: wp.array(dtype=int)
    active: wp.array(dtype=int)
    applied: wp.array(dtype=int)


@wp.kernel
def _project(a: Faces, pos: wp.array2d(dtype=wp.vec3), mat: wp.array2d(dtype=wp.mat33)):
    j, k = wp.tid()
    if k >= a.counts[j]:
        return
    b, g = a.board, a.geom[j]
    r = wp.transpose(mat[0, b])
    delta = r @ (pos[0, g]-pos[0, b])
    x = delta + r @ (mat[0, g] @ a.verts[j,k])
    a.local[j,k] = x
    side = wp.where(delta[0] > 0., 1., -1.)
    wp.atomic_min(a.deepest,j,side*x[0])


@wp.kernel
def _extreme(a: Faces, pos: wp.array2d(dtype=wp.vec3), mat: wp.array2d(dtype=wp.mat33)):
    j, k = wp.tid()
    if k >= a.counts[j]:
        return
    b, g = a.board, a.geom[j]
    delta = wp.transpose(mat[0,b]) @ (pos[0,g]-pos[0,b])
    side = wp.where(delta[0] > 0., 1., -1.)
    if side*a.local[j,k][0] == a.deepest[j]:
        wp.atomic_min(a.ids,j,k)


@wp.func
def _mesh(a: Faces, g: wp.vec2i):
    if g[0] == a.board:
        return a.lookup[g[1]]
    if g[1] == a.board:
        return a.lookup[g[0]]
    return -1


@wp.kernel
def _find(a: Faces, n: wp.array(dtype=int), geom: wp.array(dtype=wp.vec2i),
          dist: wp.array(dtype=float)):
    i = wp.tid()
    if i < n[0]:
        j = _mesh(a, geom[i])
        if j >= 0:
            if dist[i] < 0.:
                wp.atomic_min(a.active,j,-1)
            else:
                wp.atomic_min(a.active,j,i)


@wp.kernel
def _apply(a: Faces, pos: wp.array2d(dtype=wp.vec3), mat: wp.array2d(dtype=wp.mat33),
           geom: wp.array(dtype=wp.vec2i), frame: wp.array(dtype=wp.mat33),
           point: wp.array(dtype=wp.vec3), dist: wp.array(dtype=float)):
    j = wp.tid()
    i = a.active[j]
    if i < 0 or i >= dist.shape[0] or a.ids[j] >= a.counts[j]:
        return
    x = a.local[j,a.ids[j]]
    h = a.half
    depth = h[0]-a.deepest[j]
    # This vertex lies inside the box by 'depth' in its nearest direction.
    # Translating the mesh by just that distance separates every vertex.
    if depth <= 0. or depth >= h[0] or wp.abs(x[1])+depth >= h[1] or wp.abs(x[2])+depth >= h[2]:
        return
    b = a.board
    side = wp.where(x[0] >= 0., 1., -1.)
    u = mat[0, b] @ wp.vec3(side,0.,0.)
    y = mat[0, b] @ wp.vec3(0.,1.,0.)
    n = wp.where(geom[i][0] == b, u, -u)
    point[i] = pos[0,b]+mat[0,b] @ x+.5*depth*u
    dist[i] = -depth
    frame[i] = wp.matrix_from_rows(n,y,wp.cross(n,y))
    a.applied[j] += 1


class FaceQuery:
    def __init__(self, host, model, device):
        ids = [g for g in range(host.ngeom) if host.geom(g).name.startswith("left_")
               and host.geom(g).name.endswith(("_elastomer","_DP")) and host.geom_dataid[g] >= 0]
        b = host.geom("board_b_geom").id
        self.device = device
        self.n = len(ids)
        lookup = np.full(host.ngeom, -1, np.int32)
        lookup[ids] = np.arange(self.n)
        mid = host.geom_dataid[ids]
        count = host.mesh_vertnum[mid]
        vertices = np.zeros((len(ids),int(max(count)),3), np.float32)
        for j,k in enumerate(mid):
            start = host.mesh_vertadr[k]
            vertices[j,:count[j]] = host.mesh_vert[start:start+count[j]]
        a = self.a = Faces()
        a.board = b
        a.half = wp.vec3(*host.geom_size[b])
        a.geom = wp.array(ids, dtype=int,device=device)
        a.lookup = wp.array(lookup,dtype=int,device=device)
        a.verts = wp.array(vertices,dtype=wp.vec3,device=device)
        a.local = wp.empty_like(a.verts)
        a.counts = wp.array(count,dtype=int,device=device)
        a.deepest = wp.empty(self.n,dtype=float,device=device)
        a.ids = wp.empty(self.n,dtype=int,device=device)
        a.active = wp.empty_like(a.ids)
        a.applied = wp.zeros_like(a.ids)
        # Expand only the list of near candidates. All force margins remain zero.
        gap = model.geom_gap.numpy().copy()
        gap[:, b] = .0002
        model.geom_gap.assign(gap)
        pair = model.pair_gap.numpy().copy()
        for k,(u,v) in enumerate(zip(host.pair_geom1,host.pair_geom2,strict=True)):
            if b in (u,v) and (u in ids or v in ids):
                pair[:,k] = .0002
        model.pair_gap.assign(pair)
        model.callback.contactfilter = self.check

    def check(self, model, data):
        a = self.a
        c = data.contact
        a.deepest.fill_(1.e20)
        a.ids.fill_(a.verts.shape[1])
        a.active.fill_(data.naconmax)
        args = [a,data.geom_xpos,data.geom_xmat]
        wp.launch(_project,a.verts.shape,inputs=args,device=self.device)
        wp.launch(_extreme,a.verts.shape,inputs=args,device=self.device)
        wp.launch(_find,data.naconmax,inputs=[a,data.nacon,c.geom,c.dist],device=self.device)
        wp.launch(_apply,self.n,inputs=[*args,c.geom,c.frame,c.pos,c.dist],device=self.device)
