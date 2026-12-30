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


@wp.func
def _cell(x: wp.vec3, width: float):
    return wp.vec3i(int(wp.floor(x[0] / width)), int(wp.floor(x[1] / width)), int(wp.floor(x[2] / width)))


@wp.func
def _bucket(c: wp.vec3i, mask: int):
    # Mix low and high bits in unsigned arithmetic. Collisions are harmless:
    # the traversal checks the exact integer cell before applying a force.
    h = ((wp.uint32(c[0]) * wp.uint32(73856093)) ^
         (wp.uint32(c[1]) * wp.uint32(19349663)) ^
         (wp.uint32(c[2]) * wp.uint32(83492791)))
    return int(h & wp.uint32(mask))


@wp.kernel(enable_backward=False)
def _insert(ids: wp.array(dtype=int), stride: int, width: float, positions: wp.array(dtype=wp.vec3),
            flags: wp.array(dtype=int), active: int, heads: wp.array2d(dtype=int),
            links: wp.array(dtype=int), cells: wp.array(dtype=wp.vec3i)):
    k = wp.tid()
    i = ids[k]
    if flags[i] & active:
        c = _cell(positions[i], width)
        cells[k] = c
        links[k] = wp.atomic_exch(heads, k // stride, _bucket(c, heads.shape[1]-1), k)


@wp.kernel(enable_backward=False)
def _normal_forces(ids: wp.array(dtype=int), stride: int, heads: wp.array2d(dtype=int),
                   links: wp.array(dtype=int), cells: wp.array(dtype=wp.vec3i),
                   positions: wp.array(dtype=wp.vec3), velocities: wp.array(dtype=wp.vec3),
                   flags: wp.array(dtype=wp.int32), active_flag: int,
                   diameter: float, stiffness: float, damping: float,
                   forces: wp.array(dtype=wp.vec3)):
    k = wp.tid()
    i = ids[k]
    force = wp.vec3(0.)
    if flags[i] & active_flag:
        world = k // stride
        for a in range(27):
            cell = cells[k] + wp.vec3i(a % 3 - 1, (a // 3) % 3 - 1, a // 9 - 1)
            j = heads[world, _bucket(cell, heads.shape[1]-1)]
            while j >= 0:
                if j != k and cells[j] == cell:
                    other = ids[j]
                    delta = positions[i] - positions[other]
                    distance = wp.length(delta)
                    if distance > 1.e-8 and distance < diameter:
                        normal = delta / distance
                        relative_speed = wp.dot(velocities[i] - velocities[other], normal)
                        magnitude = wp.max(0., stiffness*(diameter-distance) - damping*relative_speed)
                        force += magnitude * normal
                j = links[j]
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
        # One row per environment. IDs index the flat Newton particle arrays.
        ids = np.asarray(ids)
        if (ids.ndim not in (1, 2) or not ids.size or not np.issubdtype(ids.dtype, np.integer)
                or ids.min() < 0 or ids.max() > np.iinfo(np.int32).max or len(np.unique(ids)) != ids.size):
            raise ValueError("expected disjoint particle IDs in equal rows")
        self.grains_per_world = ids.shape[-1]
        ids = ids.ravel()
        self.ids = wp.array(ids, dtype=int, device=device)
        self.forces = wp.empty(len(ids), dtype=wp.vec3, device=device)
        self.cells = wp.empty(len(ids), dtype=wp.vec3i, device=device)
        self.links = wp.empty(len(ids), dtype=int, device=device)
        slots = 1 << (2*self.grains_per_world - 1).bit_length()
        self.heads = wp.empty((len(ids)//self.grains_per_world, slots), dtype=int, device=device)
        self.mass, self.diameter = mass, 2*radius
        self.stiffness, self.damping, self.substeps = stiffness, damping, substeps
        self.device = device

    def integrate(self, state_in, state_out, flags, active_flag, dt):
        n = len(self.ids)
        wp.launch(_reset_positions, n, inputs=[self.ids, state_in.particle_q,
                  state_out.particle_q], device=self.device)
        for _ in range(self.substeps):
            self.heads.fill_(-1)
            wp.launch(_insert, n, inputs=[self.ids, self.grains_per_world, self.diameter,
                      state_out.particle_q, flags, active_flag, self.heads, self.links, self.cells],
                      device=self.device)
            wp.launch(_normal_forces, n, inputs=[self.ids, self.grains_per_world, self.heads, self.links, self.cells,
                      state_out.particle_q, state_out.particle_qd, flags, active_flag,
                      self.diameter, self.stiffness, self.damping, self.forces], device=self.device)
            wp.launch(_advance, n, inputs=[self.ids, flags, active_flag, self.forces,
                      self.mass, dt/self.substeps, state_out.particle_q,
                      state_out.particle_qd], device=self.device)
