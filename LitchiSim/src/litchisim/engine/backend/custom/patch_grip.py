"""Static friction limit for a cloth patch initially held between two pads.

Read the resultant of the actual elastic membrane and edge springs crossing
each pad boundary. The pad supplies this traction until its available
friction is exceeded or the jaws open. Release is irreversible for the
current grasp. This sticking model omits rolling, sliding and recapture.
"""

import numpy as np
import warp as wp
from newton._src.solvers.vbd.particle_vbd_kernels import evaluate_neo_hookean_membrane_force_hessian


@wp.struct
class Patch:
    stride: int
    # The topology and rest data are identical for each copy.
    faces: wp.array2d(dtype=int)
    pose: wp.array(dtype=wp.mat22)
    area: wp.array(dtype=float)
    material: wp.array2d(dtype=float)
    offsets: wp.array(dtype=int)
    terms: wp.array(dtype=wp.vec2i)
    springs: wp.array(dtype=wp.vec2)
    weight: wp.array(dtype=float)
    normal: wp.vec3
    compression: float
    friction: float
    command: wp.array(dtype=float)
    released: wp.array(dtype=int)
    demand: wp.array(dtype=float)
    peak: wp.array(dtype=float)


@wp.kernel(enable_backward=False)
def _traction(g: Patch, q: wp.array(dtype=wp.vec3), dt: float):
    lane = wp.tid()
    sides = g.weight.shape[0]
    side = lane % sides
    base = (lane // sides) * g.stride
    if g.released[lane] != 0:
        g.demand[lane] = 0.0
        return
    net = wp.vec3(0.0, 0.0, -g.weight[side])
    for r in range(g.offsets[side], g.offsets[side+1]):
        a = g.terms[r][0]
        b = g.terms[r][1]
        if a < 0:
            # The read-only incidence list uses the first world's face indices.
            f = -1 - a
            face = f + (lane // sides) * g.pose.shape[0]
            force, hessian = evaluate_neo_hookean_membrane_force_hessian(
                face, b, q, q, g.faces, g.pose[f], g.area[f], g.material[f, 0], g.material[f, 1], 0.0, dt)
            net += force
        else:
            delta = q[base+b] - q[base+a]
            length = wp.length(delta)
            stretch = length - g.springs[r][0]
            ke = g.springs[r][1] * wp.where(stretch < 0.0, g.compression, 1.0)
            net += delta * (ke * stretch / wp.max(length, 1.0e-10))
    # A supplied pad axis carries its own normal reaction. With an
    # unspecified orientation conservatively charge the full resultant.
    load = wp.length(net - g.normal * wp.dot(net, g.normal))
    g.demand[lane] = load
    g.peak[lane] = wp.max(g.peak[lane], load)
    normal = g.command[lane]
    if normal <= 0.0 or not wp.isfinite(normal) or not wp.isfinite(load) or load > g.friction * normal:
        g.released[lane] = 1


class PatchGrip:
    """One command in newtons of combined pad compression per world and jaw pair."""

    def __init__(self, model, groups, *, worlds, mass, normal_n, friction, normal=(0., 0., 0.), compression=1.):
        if not np.isfinite([normal_n, friction, compression]).all() or min(normal_n, friction, compression) < 0:
            raise ValueError("finite nonnegative force, friction and compression required")
        if worlds < 1 or model.particle_count % worlds or model.tri_count % worlds or not groups:
            raise ValueError("expected repeated cloth topology")
        self.device = model.device
        self.size = worlds * len(groups)
        self.default = float(normal_n)
        self.g = g = Patch()
        g.stride = model.particle_count // worlds
        nf = model.tri_count // worlds
        g.faces = model.tri_indices
        g.pose, g.area = model.tri_poses[:nf], model.tri_areas[:nf]
        g.material = model.tri_materials[:nf]
        faces = g.faces[:nf].numpy()
        ns = model.spring_count // worlds
        springs = model.spring_indices.numpy().reshape(-1, 2)[:ns] if ns else np.empty((0, 2), np.int32)
        if ns:
            lengths = model.spring_rest_length[:ns].numpy()
            stiffness = model.spring_stiffness[:ns].numpy()
        terms, coeff, offsets, weights = [], [], [0], []
        for ids, masses in zip(groups, mass, strict=True):
            ids = np.asarray(ids, dtype=np.int32)
            if not len(ids) or min(ids) < 0 or max(ids) >= g.stride or len(ids) != len(masses):
                raise ValueError("expected material nodes and masses for each patch")
            weights.append(float(np.sum(masses)) * 9.81)
            held = np.isin(faces, ids)
            for f, j in np.argwhere(held & ~held.all(axis=1, keepdims=True)):
                terms.append((-1-int(f), int(j)))
                coeff.append((0., 0.))
            end = np.isin(springs, ids)
            for i in np.flatnonzero(end[:, 0] != end[:, 1]):
                terms.append(springs[i] if end[i, 0] else springs[i, ::-1])
                coeff.append((lengths[i], stiffness[i]))
            offsets.append(len(terms))
        if not terms:
            raise ValueError("no material links at the grip boundary")
        g.normal = wp.vec3(*normal)
        g.compression = float(compression)
        g.friction = float(friction)
        with wp.ScopedDevice(self.device):
            g.offsets = wp.array(offsets, dtype=int)
            g.terms = wp.array(np.asarray(terms, np.int32), dtype=wp.vec2i)
            g.springs = wp.array(np.asarray(coeff, np.float32), dtype=wp.vec2)
            g.weight = wp.array(weights, dtype=float)
            self.released = g.released = wp.zeros(self.size, dtype=int)
            self.demand = g.demand = wp.zeros(self.size, dtype=float)
            self.peak = g.peak = wp.zeros(self.size, dtype=float)
            self.command = g.command = wp.full(self.size, self.default, dtype=float)

    def reset(self):
        self.released.zero_()
        self.peak.zero_()
        self.demand.zero_()
        self.command.fill_(self.default)

    def set_force(self, value):
        if not isinstance(value, wp.array) or value.shape != self.command.shape or value.device != self.device or value.dtype != wp.float32:
            raise ValueError(f"expected {self.size} float32 grip normal forces on {self.device}")
        wp.copy(self.command, value)

    def check(self, q, dt):
        wp.launch(_traction, self.size, inputs=[self.g, q, dt], device=self.device)
