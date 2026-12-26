"""Finite-radius normal contacts for the granular MPM/VBD demonstration.

MPM supplies bulk velocity and bag contact. These central, repulsive penalty
forces retain grain-scale separation. This is an explicit hybrid model, not
part of Newton's native MPM example, and it adds no independent rolling torque.
"""
import numpy as np
import warp as wp


@wp.kernel
def _reset_positions(ids: wp.array(dtype=int), previous: wp.array(dtype=wp.vec3),
                     positions: wp.array(dtype=wp.vec3)):
    k = wp.tid()
    positions[ids[k]] = previous[ids[k]]


@wp.kernel
def _gather_positions(ids: wp.array(dtype=int), positions: wp.array(dtype=wp.vec3),
                      gathered: wp.array(dtype=wp.vec3)):
    k = wp.tid()
    gathered[k] = positions[ids[k]]


@wp.kernel
def _normal_forces(grid: wp.uint64, ids: wp.array(dtype=int),
                   positions: wp.array(dtype=wp.vec3), velocities: wp.array(dtype=wp.vec3),
                   flags: wp.array(dtype=wp.int32), active_flag: int,
                   diameter: float, stiffness: float, damping: float,
                   forces: wp.array(dtype=wp.vec3)):
    k = wp.tid()
    i = ids[k]
    force = wp.vec3(0.)
    if flags[i] & active_flag:
        query = wp.hash_grid_query(grid, positions[i], diameter)
        j = int(0)
        while wp.hash_grid_query_next(query, j):
            if j != k:
                other = ids[j]
                if flags[other] & active_flag:
                    delta = positions[i] - positions[other]
                    distance = wp.length(delta)
                    if distance > 1.e-8 and distance < diameter:
                        normal = delta / distance
                        relative_speed = wp.dot(velocities[i] - velocities[other], normal)
                        magnitude = wp.max(0., stiffness*(diameter-distance) - damping*relative_speed)
                        force += magnitude * normal
    forces[k] = force


@wp.kernel
def _advance(ids: wp.array(dtype=int), flags: wp.array(dtype=wp.int32), active_flag: int,
             forces: wp.array(dtype=wp.vec3), mass: float, dt: float,
             positions: wp.array(dtype=wp.vec3), velocities: wp.array(dtype=wp.vec3)):
    k = wp.tid()
    i = ids[k]
    if flags[i] & active_flag:
        velocities[i] += dt / mass * forces[k]
        positions[i] += dt * velocities[i]


class GrainNormalContacts:
    """Replace PIC advection with substepped grain contacts at the MPM velocity.

    Start from the input positions and the accepted MPM output velocity. Each
    microstep evaluates pair forces from one immutable position/velocity state,
    then advances all grains together. With no contacts this recovers native
    PIC advection, up to float rounding. Pair forces are central and antisymmetric;
    damping is unilateral, so separated grains have no attraction. The native
    MPM material history and cloth reaction are retained across these steps.
    """
    def __init__(self, ids, mass, radius, stiffness, damping, substeps, dt, device):
        if (mass <= 0 or radius <= 0 or stiffness <= 0 or damping < 0
                or dt <= 0 or type(substeps) is not int or substeps < 1
                or not np.isfinite([mass, radius, stiffness, damping, dt]).all()
                or dt/substeps*np.sqrt(2*stiffness/mass) > .5
                or 2*damping/mass*dt/substeps >= 1.):
            raise ValueError('unstable or invalid finite-grain contact parameters')
        self.ids = wp.array(ids, dtype=int, device=device)
        self.positions = wp.empty(len(ids), dtype=wp.vec3, device=device)
        self.forces = wp.empty(len(ids), dtype=wp.vec3, device=device)
        self.grid = wp.HashGrid(32, 32, 32, device=device)
        self.grid.reserve(len(ids))
        self.mass, self.diameter = mass, 2*radius
        self.stiffness, self.damping, self.substeps = stiffness, damping, substeps
        self.device = device

    def integrate(self, state_in, state_out, flags, active_flag, dt):
        n = len(self.ids)
        wp.launch(_reset_positions, n, inputs=[self.ids, state_in.particle_q,
                  state_out.particle_q], device=self.device)
        for _ in range(self.substeps):
            wp.launch(_gather_positions, n, inputs=[self.ids, state_out.particle_q,
                      self.positions], device=self.device)
            self.grid.build(self.positions, self.diameter)
            wp.launch(_normal_forces, n, inputs=[self.grid.id, self.ids,
                      state_out.particle_q, state_out.particle_qd, flags, active_flag,
                      self.diameter, self.stiffness, self.damping, self.forces], device=self.device)
            wp.launch(_advance, n, inputs=[self.ids, flags, active_flag, self.forces,
                      self.mass, dt/self.substeps, state_out.particle_q,
                      state_out.particle_qd], device=self.device)
