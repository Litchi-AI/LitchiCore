"""Two-way contact between the evolving card and measured convex tool parts."""
import numpy as np
import torch
import warp as wp


@wp.kernel(enable_backward=False)
def _contacts(x: wp.array(dtype=wp.vec3d), normals: wp.array(dtype=wp.vec3d),
              pinned: wp.array(dtype=wp.bool), ids: wp.array(dtype=int),
              lo: wp.array(dtype=wp.vec3d), hi: wp.array(dtype=wp.vec3d),
              starts: wp.array(dtype=int), planes: wp.array(dtype=wp.vec4d),
              centers: wp.array2d(dtype=wp.vec3), rotation: wp.array2d(dtype=wp.mat33),
              radius: wp.float64, skin: wp.float64,
              faces: wp.array2d(dtype=int), equations: wp.array2d(dtype=wp.vec4d)):
    k, i = wp.tid()
    faces[k, i] = -1
    if pinned[i]:
        return
    geom = ids[k]
    base = wp.vec3d(centers[0, geom])
    r = wp.mat33d(rotation[0, geom])
    local = wp.transpose(r) * (x[i]-base)
    for j in range(3):
        if local[j] < lo[k][j]-radius-skin or local[j] > hi[k][j]+radius+skin:
            return
    normal = wp.transpose(r) * normals[i]
    maximum = wp.float64(-1.e12)
    face = int(-1)
    offset = wp.float64(0.)
    for j in range(starts[k], starts[k+1]):
        a = planes[j]
        side = wp.vec3d(a[0], a[1], a[2])
        margin = radius * wp.abs(wp.dot(normal, side)) + skin
        d = wp.dot(local, side) + a[3] - margin
        if d >= wp.float64(0.):
            return
        if d > maximum:
            maximum = d
            face = j
            offset = margin - a[3]
    if face >= 0:
        p = planes[face]
        n = r * wp.vec3d(p[0], p[1], p[2])
        faces[k, i] = face
        equations[k, i] = wp.vec4d(n[0], n[1], n[2], offset + wp.dot(base, n))


@wp.kernel(enable_backward=False)
def _support_levels(x: wp.array(dtype=wp.vec3d), normals: wp.array(dtype=wp.vec3d),
                    free: wp.array(dtype=wp.int64), radius: wp.float64, skin: wp.float64,
                    levels: wp.array(dtype=wp.float64), hit: wp.array(dtype=wp.bool)):
    j = wp.tid()
    i = int(free[j])
    point = x[i]
    surface = wp.float64(-.01)
    if point[0] >= wp.float64(.11) and point[0] <= wp.float64(.61) and wp.abs(point[1]) <= wp.float64(.35):
        surface = wp.float64(.325)
    height = surface + radius * wp.abs(normals[i][2]) + skin
    levels[j] = height
    hit[j] = point[2] < height


def _floor_candidates(x, normals, free, radius, skin):
    """Evaluate free vertices after blade projection using the pre-contact normals."""
    levels = torch.empty(len(free), dtype=x.dtype, device=x.device)
    hit = torch.empty(len(free), dtype=torch.bool, device=x.device)
    points = wp.from_torch(x, dtype=wp.vec3d)
    wp.launch(_support_levels, len(free), device=points.device, inputs=[
        points, wp.from_torch(normals, dtype=wp.vec3d), wp.from_torch(free), radius, skin,
        wp.from_torch(levels), wp.from_torch(hit)])
    return levels, hit


class BladeContact:
    def __init__(self, card, data):
        self.card = card
        self.data = data
        self.device = data.geom_xpos.device
        self.radius = card.cfg["thickness_m"]*.5
        self.skin = card.cfg.get("contact_margin_m", .000005)
        self.stiffness = card.cfg.get("contact_stiffness_N_m", 100.)
        geom, planes, lo, hi = zip(*card.parts, strict=True)
        lengths = [len(p) for p in planes]
        self.geometry = [
            wp.array(geom, dtype=int, device=self.device),
            wp.array(np.stack(lo), dtype=wp.vec3d, device=self.device),
            wp.array(np.stack(hi), dtype=wp.vec3d, device=self.device),
            wp.array(np.cumsum([0, *lengths]), dtype=int, device=self.device),
            wp.array(np.concatenate(planes), dtype=wp.vec4d, device=self.device),
        ]
        self.total_planes = sum(lengths)
        device = card.sheet.state.x.device
        self.bodies = torch.as_tensor(card.model.geom_bodyid[list(geom)], device=device, dtype=torch.long)
        self.centers = wp.to_torch(data.xipos)[0]
        self.wrench = wp.to_torch(data.xfrc_applied)[0]
        self.peak = torch.zeros((), dtype=torch.float64, device=device)
        self.faces = None

    def __call__(self, state):
        x = state.x
        normals = state.normals()
        shape = (len(self.bodies), len(x))
        if self.faces is None or self.faces.shape != shape:
            self.faces = torch.empty(shape, dtype=torch.int32, device=x.device)
            self.equations = torch.empty((*shape, 4), dtype=x.dtype, device=x.device)
        wp.launch(_contacts, shape, device=self.device, inputs=[
            wp.from_torch(x, dtype=wp.vec3d), wp.from_torch(normals, dtype=wp.vec3d),
            wp.from_torch(state.op.pinned), *self.geometry, self.data.geom_xpos, self.data.geom_xmat,
            self.radius, self.skin, wp.from_torch(self.faces), wp.from_torch(self.equations, dtype=wp.vec4d)])
        self.wrench.zero_()
        parts, idx = (self.faces >= 0).nonzero(as_tuple=True)
        if idx.numel():
            plane = self.equations[parts, idx]
            body = self.bodies[parts]
            # A face's packed index also encodes its parent geometry.
            keys = idx * self.total_planes + self.faces[parts, idx]
            arm = x.index_select(0, idx) - self.centers.index_select(0, body)
            f = state.project_contacts(idx, plane[:, :3], plane[:, 3], self.stiffness, keys)
            load = torch.linalg.vector_norm(f, dim=1).sum()
            moment = torch.linalg.cross(arm, f)
            for link in (self.card.bottom, self.card.top):
                mask = (body == link)[:, None]
                self.wrench[link, :3] = -(mask*f).sum(0)
                self.wrench[link, 3:] = -(mask*moment).sum(0)
        else:
            load = x.new_zeros(())
        free = state.op.free
        levels, mask = _floor_candidates(x, normals, free, self.radius, self.skin)
        hit = mask.nonzero().flatten()
        if hit.numel():
            state.project_floor(free.index_select(0, hit), levels.index_select(0, hit), self.stiffness)
        return load
