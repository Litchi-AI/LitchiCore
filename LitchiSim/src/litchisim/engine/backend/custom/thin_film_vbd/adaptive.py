"""SolverVBD with the adaptive initial guess of the VBD paper (Chen et al. 2024, sec. 3.6) and air drag.

Newton starts every step's iterations from the inertial position x + v dt + a_ext dt^2. The adaptive guess
x + v dt + a~ dt^2 uses only the part of the previous step's acceleration along a_ext, clamped to
[0, |a_ext|]: free fall keeps the full a_ext, resting cloth gets none. Only the starting point changes; the
inertia term of the energy is Newton's. It needs a membrane Hessian without Newton's false out-of-plane
stiffness (membrane.py): with it, the solve cannot add the missing gravity and the cloth floats.

Air drag (``air_drag`` = 0.5 rho_air C_d [kg/m^3], 0 off; ``air_drag_linear`` [N s/m^3] adds a linear term, the
low-speed (viscous) part): each vertex gets -(0.5 rho C_d |v_n| + c_lin) A v_n n from its
area-weighted normal (A: a third of its triangles' area), from the step-start velocities, as an external
force (explicit; for a 19 um film at 240 Hz, c A dt / m stays below 1 up to 5 m/s).

Newton runs its own initialisation first (collision detection, inertia, truncated inertial guess); the
adaptive guess then replaces the start and is truncated again against the same detection.
"""

import inspect

import newton
import warp as wp
from newton import ParticleFlags

_NEWTON_STATE = ("particle_q_prev", "pos_prev_collision_detection", "particle_displacements",
                 "_penetration_free_truncation", "_initialize_particles")


@wp.kernel
def vertex_vector_area(pos: wp.array(dtype=wp.vec3), tris: wp.array2d(dtype=wp.int32), out: wp.array(dtype=wp.vec3)):
    t = wp.tid()
    i, j, k = tris[t, 0], tris[t, 1], tris[t, 2]
    a = wp.cross(pos[j] - pos[i], pos[k] - pos[i]) * (1.0 / 6.0)  # a third of the triangle's vector area
    wp.atomic_add(out, i, a)
    wp.atomic_add(out, j, a)
    wp.atomic_add(out, k, a)


@wp.kernel
def add_air_drag(vel: wp.array(dtype=wp.vec3), vector_area: wp.array(dtype=wp.vec3), half_rho_cd: float,
                 linear: float, force: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    a = vector_area[i]
    area = wp.length(a)
    if area > 0.0:
        n = a / area
        vn = wp.dot(vel[i], n)
        force[i] = force[i] - (half_rho_cd * wp.abs(vn) + linear) * area * vn * n


@wp.kernel
def adaptive_start(
    dt: float,
    gravity: wp.array(dtype=wp.vec3),
    particle_world: wp.array(dtype=wp.int32),
    pos_step: wp.array(dtype=wp.vec3),
    pos_detection: wp.array(dtype=wp.vec3),
    vel: wp.array(dtype=wp.vec3),
    vel_prev: wp.array(dtype=wp.vec3),
    inv_mass: wp.array(dtype=float),
    external_force: wp.array(dtype=wp.vec3),
    particle_flags: wp.array(dtype=wp.int32),
    displacement: wp.array(dtype=wp.vec3),
):
    """The step's start x + v dt + a~ dt^2 as a displacement from the last collision detection."""
    i = wp.tid()
    v = vel[i]
    d = pos_step[i] - pos_detection[i]
    if (particle_flags[i] & ParticleFlags.ACTIVE) and inv_mass[i] > 0.0:
        a_ext = gravity[particle_world[i]] + external_force[i] * inv_mass[i]
        a_tilde = wp.vec3(0.0)
        a_len = wp.length(a_ext)
        if a_len > 0.0:
            a_dir = a_ext / a_len
            a_tilde = a_dir * wp.clamp(wp.dot((v - vel_prev[i]) / dt, a_dir), 0.0, a_len)
        d = d + (v + a_tilde * dt) * dt
    displacement[i] = d
    vel_prev[i] = v


class AdaptiveVBD(newton.solvers.SolverVBD):
    """SolverVBD whose particle iterations start from the adaptive guess (``adaptive=False``: Newton's
    inertial one), with optional air drag on the cloth (rigid bodies unchanged)."""

    def __init__(self, model, adaptive=True, air_drag=0.0, air_drag_linear=0.0, **options):
        super().__init__(model, **options)
        missing = [name for name in _NEWTON_STATE if not hasattr(self, name)]
        if not missing and list(inspect.signature(self._penetration_free_truncation).parameters) != ["state", "contacts"]:
            missing = ["_penetration_free_truncation(state, contacts)"]
        if missing or not isinstance(model.gravity, wp.array):
            raise RuntimeError(f"Newton {newton.__version__}'s SolverVBD lacks what AdaptiveVBD extends: {missing}")
        self.adaptive, self.air_drag, self.air_drag_linear = bool(adaptive), float(air_drag), float(air_drag_linear)
        self.particle_vel_prev = wp.zeros_like(model.particle_qd)
        self.vector_area = wp.zeros_like(model.particle_qd)

    def _initialize_particles(self, state_in, state_out, contacts, dt):
        model = self.model
        if model.particle_count and model.tri_count and (self.air_drag > 0.0 or self.air_drag_linear > 0.0):
            self.vector_area.zero_()
            wp.launch(vertex_vector_area, dim=model.tri_count, inputs=[state_in.particle_q, model.tri_indices],
                      outputs=[self.vector_area], device=self.device)
            wp.launch(add_air_drag, dim=model.particle_count,
                      inputs=[state_in.particle_qd, self.vector_area, self.air_drag, self.air_drag_linear],
                      outputs=[state_in.particle_f], device=self.device)
        super()._initialize_particles(state_in, state_out, contacts, dt)
        if not model.particle_count or not self.adaptive:
            return
        wp.launch(adaptive_start, dim=model.particle_count,
                  inputs=[dt, model.gravity, model.particle_world, self.particle_q_prev,
                          self.pos_prev_collision_detection, state_in.particle_qd, self.particle_vel_prev,
                          model.particle_inv_mass, state_in.particle_f, model.particle_flags],
                  outputs=[self.particle_displacements], device=self.device)
        self._penetration_free_truncation(state_in, contacts)
