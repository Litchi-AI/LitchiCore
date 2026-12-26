"""Double precision CUDA response of a fixed triangular sheet topology.

Rebuild after actual cuts. Copies of an identical uncut domain can share
the operators, with independent positions and velocities in columns.
"""
import math

import numpy as np
import torch
from scipy import sparse


def _csr(a, device):
    a = a.tocsr()
    a.sort_indices()
    return torch.sparse_csr_tensor(
        torch.as_tensor(a.indptr, device=device),
        torch.as_tensor(a.indices, device=device),
        torch.as_tensor(a.data, device=device),
        size=a.shape,
        device=device,
    )


def _apply(matrix, x):
    return (matrix @ x.reshape(len(x), -1)).reshape(matrix.shape[0], *x.shape[1:])


class SheetResponse:
    """Immutable material operators and one response per topology."""

    def __init__(self, sheet, device):
        self.device = torch.device(device)
        if self.device.type != "cuda":
            raise ValueError("sheet dynamics requires CUDA")
        self.h = sheet.h
        self.decay = math.exp(-sheet.cfg.get("velocity_damping_s", .5) * self.h)
        self.iterations = int(sheet.cfg.get("elastic_iterations", 5))
        self.fixed = self.indices(sheet.fixed)
        self.free = self.indices(sheet.free)
        self.free_index = self.indices(sheet.free_index)
        self.pinned = torch.as_tensor(sheet.pinned, device=self.device)
        self.faces = self.indices(sheet.faces)
        self.edge_a, self.edge_b = (self.indices(s) for s in sheet.edges.T)
        self.lengths = self.array(sheet.lengths)
        self.resolved = torch.as_tensor(sheet.resolved_edges, device=self.device)
        self.labels = self.indices(sheet.labels)
        self.anchors = self.array(sheet.rest_world(sheet.uv[sheet.fixed]))
        w = sheet.mass / sheet.component_mass[sheet.labels]
        mass = sparse.coo_matrix((w, (sheet.labels, np.arange(len(w)))),
                                 shape=(sheet.component_count, len(w)))
        self.centers = _csr(mass, self.device)
        self.inertial = _csr(sheet.inertial[sheet.free], self.device)
        self.projected = _csr(sheet.rhs_edges.tocsr()[sheet.free], self.device)
        self.boundary = _csr(sheet.fixed_matrix, self.device)
        # Scale before inversion, even for very small chips. Contacts need
        # arbitrary compliance columns and all iterations reuse this matrix.
        scale = self.array(sheet.solve_scale)
        matrix = self.array(sheet.free_matrix.toarray())
        matrix = scale[:, None] * matrix * scale[None, :]
        inverse, info = torch.linalg.inv_ex(matrix)
        if int(info) != 0 or not bool(torch.isfinite(inverse).all()):
            raise RuntimeError("singular scaled material response")
        self.response = ((inverse + inverse.T)*.5) * scale[:, None] * scale[None, :]
        self.chip_count = len(sheet.rigid_chips)
        self.chips = None
        if sheet.rigid_chips:
            ids = np.concatenate([x[0] for x in sheet.rigid_chips])
            refs = np.concatenate([x[2] for x in sheet.rigid_chips])
            weights = np.concatenate([x[1] for x in sheet.rigid_chips])
            groups = np.repeat(np.arange(len(sheet.rigid_chips)), [len(x[0]) for x in sheet.rigid_chips])
            self.chips = self.indices(ids), self.indices(groups), self.array(refs), self.array(weights)

    def array(self, data):
        return torch.as_tensor(np.ascontiguousarray(data), dtype=torch.float64, device=self.device)

    def indices(self, data):
        return torch.as_tensor(np.ascontiguousarray(data), dtype=torch.int64, device=self.device)

    def setup_iteration(self, x, v):
        origin = _apply(self.centers, x).index_select(0, self.labels)
        local = x - origin
        predicted = local + self.h*v*self.decay
        predicted[..., 2] -= 9.81*self.h**2
        fixed = self.anchors[:, None, :] if x.ndim == 3 else self.anchors
        anchors = fixed - origin.index_select(0, self.fixed)
        local.index_copy_(0, self.fixed, anchors)
        base = _apply(self.inertial, predicted) - _apply(self.boundary, anchors)
        return origin, local, base

    def iteration(self, local, base):
        direction = local.index_select(0, self.edge_b) - local.index_select(0, self.edge_a)
        direction /= torch.linalg.vector_norm(direction, dim=-1, keepdim=True).clamp_min_(1.e-15)
        rhs = base + _apply(self.projected, direction)
        local.index_copy_(0, self.free, _apply(self.response, rhs))

    def elastic(self, x, v):
        """Before-contact position, origin and RHS. Shape is (nodes[, worlds], 3)."""
        origin, local, base = self.setup_iteration(x, v)
        for _ in range(self.iterations):
            self.iteration(local, base)
        return local + origin, origin, base

    def strained(self, x):
        delta = x.index_select(0, self.edge_b) - x.index_select(0, self.edge_a)
        error = torch.linalg.vector_norm(delta, dim=1) / self.lengths - 1.
        return torch.any(self.resolved & (error.abs() > .015))

    def project_chips(self, x):
        if self.chips is None:
            return
        ids, labels, reference, weight = self.chips
        positions = x.index_select(0, ids)
        centers = _apply(self.centers, x)
        chip_centers = centers.index_select(0, self.labels.index_select(0, ids))
        offsets = positions - chip_centers
        covariance = reference.unsqueeze(2) * (weight[:, None]*offsets).unsqueeze(1)
        blocks = torch.zeros((self.chip_count, 3, 3), device=self.device, dtype=x.dtype)
        blocks.index_add_(0, labels, covariance)
        u, _, vt = torch.linalg.svd(blocks)
        handed = torch.linalg.det(u @ vt)
        u[:, :, 2] *= handed[:, None]
        rotation = (u @ vt).index_select(0, labels)
        result = torch.bmm(reference[:, None, :], rotation)[:, 0] + chip_centers
        x.index_copy_(0, ids, result)


class SheetState:
    """Live free positions and velocities. The host observes at remesh or frame boundaries."""

    def __init__(self, sheet, device):
        self.op = op = SheetResponse(sheet, device)
        self.x, self.v = op.array(sheet.x), op.array(sheet.v)
        self.active_keys = None
        self.floor = None
        self.status = torch.zeros((), dtype=torch.int32, device=op.device)

    def step(self, contact=None):
        op = self.op
        old = self.x
        self.x, origin, base = op.elastic(old, self.v)
        wrench = {}
        if contact is not None:
            wrench = contact(self)
            for _ in range(12):
                if not op.strained(self.x):
                    break
                local = self.x - origin
                op.iteration(local, base)
                self.x = local + origin
                wrench = contact(self)
        op.project_chips(self.x)
        self.v = (self.x-old) / op.h
        self.v.index_fill_(0, op.fixed, 0.)
        return wrench

    def observe(self):
        if int(self.status):
            raise RuntimeError("singular sheet contact response")
        x, v = torch.stack((self.x, self.v)).cpu().numpy()
        if not np.isfinite(x).all() or not np.isfinite(v).all():
            raise RuntimeError("nonfinite elastic sheet state")
        return x, v

    def normals(self):
        a, b, c = self.op.faces.unbind(1)
        e = self.x.index_select(0, a)
        faces = torch.linalg.cross(self.x.index_select(0, b)-e, self.x.index_select(0, c)-e)
        normals = torch.zeros_like(self.x)
        for ids in (a, b, c):
            normals.index_add_(0, ids, faces)
        return normals / torch.linalg.vector_norm(normals, dim=1, keepdim=True).clamp_min_(1.e-30)

    def project_contacts(self, indices, normals, offsets, stiffness, keys):
        """Unilateral compliance solve using the same Schur complement at every contact count."""
        op = self.op
        local = op.free_index.index_select(0, indices)
        response = op.response.index_select(1, local)
        h = response.index_select(0, local) * (normals @ normals.T)
        h.diagonal().add_(1. / stiffness)
        depth = offsets - (self.x.index_select(0, indices)*normals).sum(1)
        scale = torch.rsqrt(h.diagonal())
        scaled = h * scale[:, None] * scale[None, :]
        rhs = depth * scale
        active = depth > 0.
        if self.active_keys is not None:
            # Inactive keys have a separate validity bit so that all integer
            # keys, including duplicates and zero, can be matched on CUDA.
            prior, valid = self.active_keys
            order = prior.argsort(stable=True)
            sorted_keys = prior.index_select(0, order)
            valid = valid.index_select(0, order)
            prefix = torch.nn.functional.pad(valid.cumsum(0), (1, 0))
            left = torch.searchsorted(sorted_keys, keys)
            right = torch.searchsorted(sorted_keys, keys, right=True)
            previous = prefix.index_select(0, right) > prefix.index_select(0, left)
            active = torch.where(previous.any(), previous, active)
        force = torch.zeros_like(depth)
        ids = active.nonzero().flatten()
        for _ in range(20):
            force.zero_()
            if ids.numel():
                block = scaled.index_select(0, ids).index_select(1, ids)
                # Positive compliance plus a strictly positive diagonal
                # penalty gives a positive definite system, even for coincident
                # normals. Use both triangular solves in double precision.
                factor, info = torch.linalg.cholesky_ex(block)
                y = torch.linalg.solve_triangular(factor, rhs.index_select(0, ids)[:, None], upper=False)
                answer = torch.linalg.solve_triangular(factor.T, y, upper=True)[:, 0]
                self.status.bitwise_or_(info)
                force.index_copy_(0, ids, answer * scale.index_select(0, ids))
            # Removing tensile contacts takes precedence over new penetrations.
            # Pack the repeat flag alongside the next compact index set. A
            # repeat with no members must still clear force and test depth.
            negative = force < -1.e-12
            violation = (~active) & (depth - h @ force > 1.e-10)
            remove = negative.any()
            active = torch.where(remove, active & ~negative, active | violation)
            again = remove | violation.any()
            packed = torch.cat((active & again, again.view(1))).nonzero().flatten()
            if not packed.numel():
                break
            ids = packed[:-1]
        force.clamp_min_(0.)
        self.active_keys = keys, force > 1.e-12
        forces = normals * force[:, None]
        self.x.index_add_(0, op.free, response @ forces)
        return forces

    def project_floor(self, indices, heights, stiffness):
        op = self.op
        local = op.free_index.index_select(0, indices)
        if self.floor is None or stiffness != self.floor[1] or not torch.equal(self.floor[0], local):
            # Woodbury identity for the normal-only contact penalty.
            block = op.response.index_select(0, local).index_select(1, local)
            block.diagonal().add_(1./stiffness)
            scale = torch.rsqrt(block.diagonal())
            lu, piv, info = torch.linalg.lu_factor_ex(block * scale[:, None] * scale[None, :])
            self.status.bitwise_or_(info)
            self.floor = local, stiffness, scale, lu, piv
        _, _, scale, lu, piv = self.floor
        depth = heights - self.x.index_select(0, indices)[:, 2]
        force = scale * torch.linalg.lu_solve(lu, piv, (depth * scale)[:, None])[:, 0]
        rhs = torch.zeros(len(op.free), dtype=self.x.dtype, device=op.device)
        rhs.index_copy_(0, local, force)
        self.x[:, 2].index_add_(0, op.free, op.response @ rhs)
