# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Color-indexed CUDA contact traversal for Newton triangular cloth.

Adapted from Newton's solver_vbd.py and particle_vbd_kernels.py. Newton still
owns detection, the force laws, elastic solve, DAT and the wrench export.
"""

import warp as wp
from newton._src.geometry.tri_mesh_collision import (
    TriMeshCollisionInfo,
    get_edge_colliding_edges,
    get_edge_colliding_edges_count,
    get_vertex_colliding_triangles,
    get_vertex_colliding_triangles_count,
)
from newton._src.solvers.vbd import particle_vbd_kernels as pv
from newton._src.solvers.vbd.rigid_vbd_kernels import (
    dat_separation_epsilon,
    find_edge_edge_separator,
    find_vertex_triangle_separator,
)
from newton._src.solvers.vbd.solver_vbd import _make_soft_contact_filter_data
from newton.solvers import SolverVBD

wp.set_module_options({"enable_backward": False})


@wp.kernel
def _gather(
    particles: wp.array[int],
    counters: wp.array2d[int],
    edge_terms: wp.array2d[wp.vec2i],
    face_terms: wp.array2d[wp.vec2i],
    edges: wp.array2d[int],
    faces: wp.array2d[int],
    x: wp.array[wp.vec3],
    x0: wp.array[wp.vec3],
    radius: float,
    stiffness: float,
    damping: float,
    mu: float,
    eps: float,
    dt: float,
    parallel_eps: float,
    force: wp.array[wp.vec3],
    hessian: wp.array[wp.mat33],
):
    # Half a warp owns each particle of the active color. Directions of a
    # near-parallel EE pair can differ, so retain both of Newton's queries.
    tid = wp.tid()
    slot = tid // 16
    lane = tid % 16
    f = wp.vec3()
    h = wp.mat33()
    p = 0
    if slot < particles.shape[0]:
        p = particles[slot]
        n = wp.min(counters[p, 0], edge_terms.shape[1])
        i = lane
        while i < n:
            pair = edge_terms[p, i]
            active, f0, f1, h0, h1 = pv.evaluate_edge_edge_contact_2_vertices(
                pair[0] // 2,
                pair[1],
                x,
                x0,
                edges,
                radius,
                stiffness,
                damping,
                mu,
                eps,
                dt,
                parallel_eps,
            )
            if active:
                f += wp.where(pair[0] % 2 == 0, f0, f1)
                h += wp.where(pair[0] % 2 == 0, h0, h1)
            i += 16
        m = wp.min(counters[p, 1], face_terms.shape[1])
        j = lane
        while j < m:
            term = face_terms[p, j]
            side = term[0] % 4
            hit, fa, fb, fc, fv, ha, hb, hc, hv = (
                pv.evaluate_vertex_triangle_collision_force_hessian_4_vertices(
                    term[0] // 4,
                    term[1],
                    x,
                    x0,
                    faces,
                    radius,
                    stiffness,
                    damping,
                    mu,
                    eps,
                    dt,
                )
            )
            if hit:
                if side == 0:
                    f += fa
                    h += ha
                elif side == 1:
                    f += fb
                    h += hb
                elif side == 2:
                    f += fc
                    h += hc
                else:
                    f += fv
                    h += hv
            j += 16
    # All lanes participate, including the padding for an odd color size.
    for col in range(3):
        f[col] = pv._warp_half_reduce_sum(f[col])
        for row in range(3):
            h[row, col] = pv._warp_half_reduce_sum(h[row, col])
    if lane == 0 and slot < particles.shape[0]:
        force[p] = force[p] + f
        hessian[p] = hessian[p] + h


@wp.func
def _bound(
    ids: wp.vec4i,
    face: bool,
    x: wp.array[wp.vec3],
    safe: wp.array[float],
):
    a, b, c, d = x[ids[0]], x[ids[1]], x[ids[2]], x[ids[3]]
    scale = wp.max(
        wp.max(wp.max(wp.abs(a)), wp.max(wp.abs(b))),
        wp.max(wp.max(wp.abs(c)), wp.max(wp.abs(d))),
    )
    eps = dat_separation_epsilon(wp.max(1.0, scale))
    if face:
        valid, _n, _hi, _lo, gap, _candidate = find_vertex_triangle_separator(
            a, b, c, d, wp.vec3(), eps
        )
    else:
        valid, _n, _hi, _lo, gap, _candidate = find_edge_edge_separator(
            a, b, c, d, wp.vec3(), eps
        )
    if valid:
        # DAT divides the gap in proportion to the two maximum approaches,
        # clipped to [5%, 95%]. With both below 35%, at least 30% of the
        # smaller side's allocation remains unused, i.e. >= 1.5% of the gap.
        # Demand > 7.68 epsilon bands there for float32 rounding. Small gaps
        # always use exact DAT. Newton leaves uncertified pairs unconstrained.
        limit = wp.where(gap > 512.0 * eps, 0.35 * gap, 0.0)
        for j in range(4):
            wp.atomic_min(safe, ids[j], limit)


@wp.kernel
def _certify(
    x: wp.array[wp.vec3],
    faces: wp.array2d[int],
    edges: wp.array2d[int],
    contacts: TriMeshCollisionInfo,
    safe: wp.array[float],
    counters: wp.array2d[int],
    edge_terms: wp.array2d[wp.vec2i],
    face_terms: wp.array2d[wp.vec2i],
    invalid: wp.array[int],
    stride: int,
):
    tid = wp.tid()
    src = tid // 8
    count = get_edge_colliding_edges_count(contacts, src)
    a, b = edges[src, 2], edges[src, 3]
    if count < contacts.edge_colliding_edges_count[src]:
        wp.atomic_max(invalid, a // stride, 1)
    i = tid % 8
    while i < count:
        j = get_edge_colliding_edges(contacts, src, i)
        for k in range(2):
            v = edges[src, k + 2]
            entry = wp.atomic_add(counters, v, 0, 1)
            if entry < edge_terms.shape[1]:
                edge_terms[v, entry] = wp.vec2i(2 * src + k, j)
            else:
                wp.atomic_max(invalid, v // stride, 2)
        _bound(wp.vec4i(a, b, edges[j, 2], edges[j, 3]), False, x, safe)
        i += 8
    if src < x.shape[0]:
        n = get_vertex_colliding_triangles_count(contacts, src)
        if n < contacts.vertex_colliding_triangles_count[src]:
            wp.atomic_max(invalid, src // stride, 1)
        k = tid % 8
        while k < n:
            t = get_vertex_colliding_triangles(contacts, src, k)
            ids = wp.vec4i(faces[t, 0], faces[t, 1], faces[t, 2], src)
            for side in range(4):
                p = ids[side]
                record = wp.atomic_add(counters, p, 1, 1)
                if record < face_terms.shape[1]:
                    face_terms[p, record] = wp.vec2i(4 * src + side, t)
                else:
                    wp.atomic_max(invalid, p // stride, 2)
            _bound(wp.vec4i(src, ids[0], ids[1], ids[2]), True, x, safe)
            k += 8


# Atomic inserts preserve the set but can permute the floating-point sum.
# Sort once per detector update. Each warp uses at most 512 keys, one per
# incident term. A block of 128 threads owns four such scratch rows.
_EDGE_SLOTS = 512
_FACE_SLOTS = 256
_ORDER_BLOCK = 128


@wp.func_native(
    """
#if defined(__CUDA_ARCH__)
    const int lane = threadIdx.x & 31;
    if (count < 2) return;
    // A packed pair of nonnegative indices is a unique 64-bit sort key.
    using Key = unsigned long long;
    auto* data = terms.data + row * width;
    __shared__ Key workspace[NUM_WARPS][MAX_SLOTS];
    Key* keys = workspace[threadIdx.x >> 5];
    int padded = 2;
    while (padded < count) padded <<= 1;
    for (int i = lane; i < padded; i += 32)
        keys[i] = i < count ? (Key(data[i][1]) << 32) | Key(data[i][0]) : ~Key(0);
    __syncwarp();
    for (int span = 2; span <= padded; span <<= 1) {
        for (int delta = span >> 1; delta; delta >>= 1) {
            for (int pair = lane; pair < padded / 2; pair += 32) {
                const int i = 2 * pair - (pair & (delta - 1));
                const Key a = keys[i], b = keys[i + delta];
                const bool swap = (a > b) != ((i & span) != 0);
                keys[i] = swap ? b : a;
                keys[i + delta] = swap ? a : b;
            }
            __syncwarp();
        }
    }
    for (int i = lane; i < count; i += 32) {
        data[i][0] = static_cast<int>(keys[i] & 0xffffffffu);
        data[i][1] = static_cast<int>(keys[i] >> 32);
    }
#endif
""".replace("NUM_WARPS", str(_ORDER_BLOCK // 32)).replace(
        "MAX_SLOTS", str(max(_EDGE_SLOTS, _FACE_SLOTS))
    )
)
def _sort_pairs(terms: wp.array2d[wp.vec2i], row: int, width: int, count: int): ...


@wp.kernel
def _order(
    counts: wp.array2d[int], edges: wp.array2d[wp.vec2i], faces: wp.array2d[wp.vec2i]
):
    # One full warp owns a row and the four warps in a block share no keys.
    row = wp.tid() // 32
    if row < counts.shape[0]:
        _sort_pairs(edges, row, edges.shape[1], wp.min(counts[row, 0], edges.shape[1]))
    else:
        v = row - counts.shape[0]
        _sort_pairs(faces, v, faces.shape[1], wp.min(counts[v, 1], faces.shape[1]))


@wp.kernel
def _needs_dat(
    dx: wp.array[wp.vec3],
    safe: wp.array[float],
    needed: wp.array[int],
    ts: wp.array[float],
):
    i = wp.tid()
    ts[i] = 1.0
    if wp.length(dx[i]) >= safe[i]:
        wp.atomic_max(needed, 0, 1)


class BatchedClothVBD(SolverVBD):
    """Triangle cloth with Newton's external rigid coupling and self contact.

    Partition edge work by the active color's endpoints at setup. Certify a
    sufficient motion bound once per collision detection to skip no-op DAT
    plane passes. Retain Newton's isotropic displacement cap on every update.
    """

    def __init__(self, model, *, worlds, **kwargs):
        if not model.device.is_cuda or worlds < 1 or model.particle_count < worlds:
            raise ValueError("Batched cloth requires one or more nonempty CUDA worlds")
        super().__init__(model, **kwargs)
        if (
            not self.use_particle_tile_solve
            or not self.integrate_with_external_rigid_solver
            or not self.particle_enable_self_contact
            or self.rigid_soft_enable_dat
            or model.tet_count
            or model.spring_count
            or model.attachment_particle_body_count
            or self.collision_pipeline is not None
            or self._particle_contact_use_gather
            or model.edge_count < model.particle_count
            or model.particle_count % worlds
        ):
            raise ValueError(
                "Expected replicated CUDA cloth with external rigid contacts and Newton's scatter mode"
            )
        # Flags persist until the consumer clears them at reset or tile load.
        # 1 denotes a Newton detector overflow and 2 an incident-list overflow.
        self.invalid = wp.zeros(worlds, dtype=int, device=self.device)
        self.safe = wp.empty(model.particle_count, dtype=float, device=self.device)
        self.dat_needed = wp.zeros(1, dtype=int, device=self.device)
        self.counters = wp.empty(
            (model.particle_count, 2), dtype=int, device=self.device
        )
        self.edge_terms = wp.empty(
            (model.particle_count, _EDGE_SLOTS), dtype=wp.vec2i, device=self.device
        )
        self.face_terms = wp.empty(
            (model.particle_count, _FACE_SLOTS), dtype=wp.vec2i, device=self.device
        )

    def _collision_detection_penetration_free(
        self, current_state, *, reset_reference=True
    ):
        super()._collision_detection_penetration_free(
            current_state, reset_reference=reset_reference
        )
        m = self.model
        self.safe.fill_(wp.inf)
        self.counters.zero_()
        wp.launch(
            _certify,
            m.edge_count * 8,
            inputs=[
                self.pos_prev_collision_detection,
                m.tri_indices,
                m.edge_indices,
                self.trimesh_collision_info,
                self.safe,
                self.counters,
                self.edge_terms,
                self.face_terms,
                self.invalid,
                m.particle_count // len(self.invalid),
            ],
            device=self.device,
        )

        wp.launch(
            _order,
            m.particle_count * 2 * 32,
            block_dim=_ORDER_BLOCK,
            inputs=[self.counters, self.edge_terms, self.face_terms],
            device=self.device,
        )

    def _planes(self):
        wp.launch(
            pv.apply_planar_truncation_parallel_by_collision,
            self.particle_self_contact_evaluation_kernel_launch_size,
            inputs=[
                self.pos_prev_collision_detection,
                self.particle_displacements,
                self.model.tri_indices,
                self.model.edge_indices,
                self.trimesh_collision_info,
                self.dat_conservative_bound_relaxation,
                self.truncation_ts,
            ],
            device=self.device,
        )

    def _penetration_free_truncation(self, state, contacts):
        if not self.device.stream.is_capturing:
            return super()._penetration_free_truncation(state, contacts)
        self.dat_needed.zero_()
        wp.launch(
            _needs_dat,
            self.model.particle_count,
            inputs=[
                self.particle_displacements,
                self.safe,
                self.dat_needed,
                self.truncation_ts,
            ],
            device=self.device,
        )
        wp.capture_if(self.dat_needed, self._planes)
        cap = (
            self._self_contact_query_radius
            * self.dat_conservative_bound_relaxation
            * 0.5
        )
        wp.launch(
            pv.apply_truncation_ts,
            self.model.particle_count,
            inputs=[
                self.pos_prev_collision_detection,
                self.particle_displacements,
                self.truncation_ts,
                cap,
                self.particle_displacements,
                state.particle_q,
            ],
            device=self.device,
        )

    def _solve_particle_iteration(self, state_in, state_out, contacts, dt, world_residual=None):
        m = self.model
        pos = state_in.particle_q
        prev = self.particle_q_prev
        fh = [self.particle_forces, self.particle_hessians]
        for field in fh:
            field.zero_()
        contact_filter = (
            _make_soft_contact_filter_data(m, contacts, pos, state_out.body_q)
            if contacts is not None and contacts.soft_contact_max
            else None
        )
        material = [
            pos,
            prev,
            self.particle_self_contact_margin,
            m.soft_contact_ke,
            m.soft_contact_kd,
            m.soft_contact_mu,
            self.friction_epsilon,
            dt,
        ]
        for color, group in enumerate(m.particle_color_groups):
            if contacts is not None and contacts.soft_contact_max:
                wp.launch(
                    pv.scatter_particle_body_contact_force_and_hessian,
                    self._particle_contact_worker_count,
                    inputs=[
                        dt,
                        color,
                        prev,
                        pos,
                        m.particle_colors,
                        self.friction_epsilon,
                        self.rigid_soft_contact_use_log_barrier,
                        m.particle_radius,
                        contacts.soft_contact_indices,
                        contacts.soft_contact_count,
                        contact_filter,
                        contacts.soft_contact_max,
                        self._particle_contact_worker_count,
                        self.body_particle_contact_material_ke,
                        self.body_particle_contact_material_kd,
                        self.body_particle_contact_material_mu,
                        m.shape_body,
                        state_out.body_q,
                        state_in.body_q,
                        state_out.body_qd,
                        m.body_com,
                        contacts.soft_contact_shape,
                        contacts.soft_contact_body_pos,
                        contacts.soft_contact_body_vel,
                        contacts.soft_contact_normal,
                        m.shape_margin,
                        contacts.soft_contact_barycentric,
                        *fh,
                    ],
                    device=self.device,
                )
            wp.launch(
                _gather,
                ((group.size + 1) // 2) * 32,
                block_dim=32,
                inputs=[
                    group,
                    self.counters,
                    self.edge_terms,
                    self.face_terms,
                    m.edge_indices,
                    m.tri_indices,
                    *material,
                    self._self_contact_edge_edge_parallel_epsilon,
                    *fh,
                ],
                device=self.device,
            )
            # Newton pairs two 16-lane particle solves per warp.
            wp.launch(
                self._tiled_elasticity_kernel,
                ((group.size + 1) // 2) * 32,
                block_dim=32,
                inputs=[
                    dt,
                    group,
                    prev,
                    pos,
                    m.particle_mass,
                    self.inertia,
                    m.particle_flags,
                    m.tri_indices,
                    m.tri_poses,
                    m.tri_materials,
                    m.tri_areas,
                    m.edge_indices,
                    m.edge_rest_angle,
                    m.edge_rest_length,
                    m.edge_bending_properties,
                    m.tet_indices,
                    m.tet_poses,
                    m.tet_materials,
                    self.particle_adjacency,
                    *fh,
                    m.particle_world,
                ],
                outputs=[
                    self.particle_displacements,
                    world_residual,
                ],
                device=self.device,
            )
            self._penetration_free_truncation(state_in, contacts)
        wp.copy(state_out.particle_q, pos)
