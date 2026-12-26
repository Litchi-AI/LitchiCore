# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
# Adapted membrane Hessian and spring law; see demos/laboratory/trash_bag/SOURCE.md for attribution.

"""Newton VBD's membrane Hessian with the true out-of-plane stiffness, and edge springs soft in compression.

Newton's stable neo-Hookean membrane (particle_vbd_kernels.evaluate_neo_hookean_membrane_force_hessian)
projects each vertex's 3x3 Hessian to PSD by clamping the area-term coefficient s = lambda (J - alpha) at 0.
The terms it keeps are in the triangle's plane except I_coeff * I, so along the normal the Hessian is
I_coeff = mu q. The true normal stiffness is mu q + (s / J) m: zero at rest (where s = -mu cancels it), the
tension's geometric stiffness when stretched, negative when compressed. So Newton gives a film a false
out-of-plane stiffness of about mu. Next to a 19 um film's inertia m / dt^2 that is 10^3-10^4 times larger,
and a Gauss-Seidel step barely moves a vertex out of plane: draping and contact support converge in hundreds
of sweeps.

The membrane extension replaces the normal block by k n n^T, k = max(mu q + (s / J) m, 0). The in-plane
block and the force are Newton's, and the result stays PSD (the normal is orthogonal to every other term).

The spring extension makes every spring ``compression`` times as stiff when shorter than its rest
length: a film buckles rather than resisting compression (the Blender cloth used compression 1 against
tension 20). With compression 0.3 the hem band tears and the mouth does not close.

``configure`` binds specialized kernels only to the supplied solver. Signatures and Python kernel references
are checked against the pinned Newton implementation before stepping.
"""

import inspect

import newton
import newton._src.solvers.vbd.particle_vbd_kernels as kernels
import warp as wp

from .bindings import bind_method, with_bindings

MEMBRANE = "evaluate_neo_hookean_membrane_force_hessian"
SPRING = "evaluate_spring_force_and_hessian_both_vertices"


def _newton_function(name, params):
    fn = getattr(kernels, name, None)
    found = list(inspect.signature(fn.func).parameters) if fn is not None else None
    if found != params:
        raise RuntimeError(f"Newton {newton.__version__}'s {name} differs from the form this patch replaces: {found}")
    return fn


_newton_membrane = _newton_function(MEMBRANE, ["face", "v_order", "pos", "pos_anchor", "tri_indices", "tri_pose",
                                               "area", "mu", "lmbd", "damping", "dt"])
_newton_function(SPRING, ["spring_idx", "dt", "pos", "pos_anchor", "spring_indices", "spring_rest_length",
                          "spring_stiffness", "spring_damping"])


@wp.func(module="unique")
def membrane_true_normal(
    face: int,
    v_order: int,
    pos: wp.array(dtype=wp.vec3),
    pos_anchor: wp.array(dtype=wp.vec3),
    tri_indices: wp.array2d(dtype=wp.int32),
    tri_pose: wp.mat22,
    area: float,
    mu: float,
    lmbd: float,
    damping: float,
    dt: float,
):
    force, hessian = _newton_membrane(face, v_order, pos, pos_anchor, tri_indices, tri_pose, area, mu, lmbd,
                                      damping, dt)
    x0 = pos[tri_indices[face, 0]]
    x01 = pos[tri_indices[face, 1]] - x0
    x02 = pos[tri_indices[face, 2]] - x0
    f0 = x01 * tri_pose[0, 0] + x02 * tri_pose[1, 0]
    f1 = x01 * tri_pose[0, 1] + x02 * tri_pose[1, 1]
    a = wp.dot(f0, f0)
    b = wp.dot(f1, f1)
    c = wp.dot(f0, f1)
    j = wp.sqrt(wp.max(a * b - c * c, 1.0e-20))
    lmbd_nh = lmbd + mu
    alpha = 1.0 + mu / (wp.sign(lmbd_nh) * wp.max(wp.abs(lmbd_nh), 1.0e-6))
    s = lmbd_nh * (j - alpha)
    normal = wp.cross(f0, f1)
    length = wp.length(normal)
    if s < 0.0 and length > 0.0:  # with s >= 0 Newton's normal block already is the true one
        m0 = float(v_order == 0)
        m1 = float(v_order == 1)
        m2 = float(v_order == 2)
        d0 = tri_pose[0, 0] * (m1 - m0) + tri_pose[1, 0] * (m2 - m0)
        d1 = tri_pose[0, 1] * (m1 - m0) + tri_pose[1, 1] * (m2 - m0)
        q = d0 * d0 + d1 * d1
        k_true = mu * q + s / j * (d0 * d0 * b + d1 * d1 * a - 2.0 * d0 * d1 * c)
        k_n = wp.max(k_true, 0.0)  # compressed: clamped to 0
        n = normal / length
        hessian = hessian - area * (mu * q - k_n) * wp.outer(n, n)
    return force, hessian


def make_spring(compression):
    """One immutable compression coefficient per specialized Warp function."""
    compression = wp.constant(float(compression))

    @wp.func(module="unique")
    def spring_tension_soft_compression(
        spring_idx: int,
        dt: float,
        pos: wp.array(dtype=wp.vec3),
        pos_anchor: wp.array(dtype=wp.vec3),
        spring_indices: wp.array(dtype=int),
        spring_rest_length: wp.array(dtype=float),
        spring_stiffness: wp.array(dtype=float),
        spring_damping: wp.array(dtype=float),
    ):
        """Newton's spring, compression times as stiff when shorter than its rest length, with only the
        axial Hessian there (Newton's full one has a negative transverse term in compression)."""
        v0 = spring_indices[spring_idx * 2]
        v1 = spring_indices[spring_idx * 2 + 1]
        diff = pos[v0] - pos[v1]
        spring_length = wp.max(wp.length(diff), 1e-8)
        l0 = spring_rest_length[spring_idx]
        direction = diff / spring_length
        k = spring_stiffness[spring_idx]
        base_force = wp.vec3(0.0)
        spring_hessian = wp.mat33(0.0)
        if spring_length < l0:
            base_force = k * compression * (l0 - spring_length) * direction
            spring_hessian = k * compression * wp.outer(direction, direction)
        else:
            base_force = k * (l0 - spring_length) / spring_length * diff
            spring_hessian = k * (wp.identity(3, float) - (l0 / spring_length) * (
                wp.identity(3, float) - wp.outer(direction, direction)))
        diff_anchor = pos_anchor[v0] - pos_anchor[v1]
        length_change = spring_length - wp.max(wp.length(diff_anchor), 1e-8)
        h_d = wp.outer(direction, direction) * (spring_damping[spring_idx] / dt)
        f_d = direction * (spring_damping[spring_idx] / dt * length_change)
        return v0, v1, base_force - f_d, -base_force + f_d, spring_hessian + h_d

    return spring_tension_soft_compression


def configure(solver, *, true_membrane, compression):
    """Specialize this solver's particle iteration without changing Newton globals."""
    membrane = membrane_true_normal if true_membrane else _newton_membrane
    spring = make_spring(compression)
    mod_opts = wp.get_module_options(kernels.solve_elasticity.module)
    accum_membrane = wp.func(
        with_bindings(kernels._accumulate_membrane.func, **{MEMBRANE: membrane}),
        module="unique",
    )
    accum_elasticity = wp.func(
        with_bindings(
            kernels._scalar_native_accumulate_elasticity.func,
            _accumulate_membrane=accum_membrane,
        ),
        module="unique",
    )
    elasticity = wp.kernel(
        with_bindings(
            kernels.solve_elasticity.func,
            _scalar_native_accumulate_elasticity=accum_elasticity,
        ),
        module="unique",
        enable_backward=False,
        module_options=mod_opts,
    )
    springs = wp.kernel(
        with_bindings(kernels.accumulate_spring_force_and_hessian.func, **{SPRING: spring}),
        module="unique",
        enable_backward=False,
        module_options=wp.get_module_options(kernels.accumulate_spring_force_and_hessian.module),
    )
    if solver.use_particle_tile_solve:
        factory = with_bindings(kernels.make_solve_elasticity_tile.__wrapped__, **{MEMBRANE: membrane})
        has_tetrahedra = solver.model.tet_count > 0
        solver._tiled_elasticity_kernel = factory(True, has_tetrahedra, not has_tetrahedra)
    bind_method(solver, newton.solvers.SolverVBD._solve_particle_iteration,
                solve_elasticity=elasticity, accumulate_spring_force_and_hessian=springs)
