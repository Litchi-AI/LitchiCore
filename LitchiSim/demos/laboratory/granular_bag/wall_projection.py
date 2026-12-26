"""Newton material-wall projection with velocity-impulse feedback to VBD.

Uses Newton's native project_outside_collider operation. Geometric
penetration repair is never interpreted as a velocity or force. Only its
actual Coulomb velocity change receives an opposite cloth reaction.
"""
import numpy as np
import warp as wp
from newton._src.solvers.implicit_mpm.rasterized_collisions import (
    Collider, collision_sdf, project_outside_collider, _ALL_COLLIDER_WORLDS,
)


@wp.kernel
def _capture(ids: wp.array(dtype=int), q: wp.array(dtype=wp.vec3),
             v: wp.array(dtype=wp.vec3), before_q: wp.array(dtype=wp.vec3),
             before_v: wp.array(dtype=wp.vec3)):
    k = wp.tid()
    before_q[k] = q[ids[k]]
    before_v[k] = v[ids[k]]


@wp.kernel
def _return_impulse(ids: wp.array(dtype=int), before_q: wp.array(dtype=wp.vec3),
                    before_v: wp.array(dtype=wp.vec3), after_q: wp.array(dtype=wp.vec3),
                    after_v: wp.array(dtype=wp.vec3), mass: float, dt: float,
                    mesh: wp.uint64, faces: wp.array2d(dtype=int), bag_id: int,
                    collider: Collider, body_q: wp.array(dtype=wp.transform),
                    body_qd: wp.array(dtype=wp.spatial_vector),
                    body_q_prev: wp.array(dtype=wp.transform),
                    environment: wp.array(dtype=int), reaction: wp.array(dtype=wp.vec3),
                    impulses: wp.array(dtype=wp.vec3), repairs: wp.array(dtype=float)):
    k = wp.tid()
    i = ids[k]
    delta = mass * (after_v[i] - before_v[k])
    impulses[k] = wp.vec3(0.)
    repairs[k] = wp.length(after_q[i] - before_q[k])
    if wp.length_sq(delta) > 0.:
        world = int(_ALL_COLLIDER_WORLDS)
        if environment:
            world = environment[i]
        # Mesh geometry is already at the accepted end pose. Zero query dt
        # avoids extrapolating that pose for another complete physical step.
        sdf, normal, velocity, collider_id, material_id = collision_sdf(
            before_q[k], world, collider, body_q, body_qd, body_q_prev, 0.)
        if collider_id == bag_id:
            query = wp.mesh_query_point_no_sign(mesh, before_q[k], .1)
            if query.result:
                impulses[k] = delta
                force = -delta / dt
                wp.atomic_add(reaction, faces[query.face, 0], query.u*force)
                wp.atomic_add(reaction, faces[query.face, 1], query.v*force)
                wp.atomic_add(reaction, faces[query.face, 2], (1.-query.u-query.v)*force)


@wp.kernel
def _sum_forces(a: wp.array(dtype=wp.vec3), b: wp.array(dtype=wp.vec3),
                result: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    result[i] = a[i] + b[i]


class MaterialWallProjection:
    def __init__(self, model, solver, mesh, faces, material_ids, cloth_count, mass):
        self.model, self.solver, self.mesh = model, solver, mesh
        self.device, self.cloth_count, self.mass = model.device, cloth_count, mass
        self.ids = wp.array(material_ids, dtype=int, device=self.device)
        self.faces = wp.array(faces, dtype=int, device=self.device)
        self.before_q = wp.empty(len(material_ids), dtype=wp.vec3, device=self.device)
        self.before_v = wp.empty(len(material_ids), dtype=wp.vec3, device=self.device)
        self.velocity_impulses = wp.zeros(len(material_ids), dtype=wp.vec3, device=self.device)
        self.position_repairs = wp.zeros(len(material_ids), dtype=float, device=self.device)
        self.reaction_forces = wp.zeros(model.particle_count, dtype=wp.vec3, device=self.device)
        self.combined_forces = wp.zeros(model.particle_count, dtype=wp.vec3, device=self.device)
        matches = np.flatnonzero(solver._mpm_model.collider.collider_mesh.numpy() == mesh.id)
        if len(matches) != 1:
            raise RuntimeError('Expected one registered deformable bag collider')
        self.bag_id = int(matches[0])

    def project(self, state, dt):
        # Synchronize the exact accepted cloth geometry, rather than a previous
        # lagged proxy iterate. Forward mesh velocities are explicit.
        wp.copy(self.mesh.points, state.particle_q, count=self.cloth_count)
        wp.copy(self.mesh.velocities, state.particle_qd, count=self.cloth_count)
        self.mesh.refit()
        n = len(self.ids)
        wp.launch(_capture, n, inputs=[self.ids, state.particle_q, state.particle_qd,
                  self.before_q, self.before_v], device=self.device)
        native = self.solver._mpm_model
        # Material flags exclude cloth proxies. In-place native projection
        # changes only material q, qd and APIC velocity gradients.
        wp.launch(project_outside_collider, self.model.particle_count, inputs=[
            state.particle_q, state.particle_qd, state.mpm.particle_qd_grad,
            native.material_particle_flags, self.model.particle_mass,
            self.solver._particle_environment, native.collider,
            state.body_q, state.body_qd, None, 0.,
            native.particle_radius if self.solver.collider_basis.startswith("pic") else None,
            state.particle_q, state.particle_qd, state.mpm.particle_qd_grad], device=self.device)
        self.reaction_forces.zero_()
        wp.launch(_return_impulse, n, inputs=[self.ids, self.before_q, self.before_v,
            state.particle_q, state.particle_qd, self.mass, dt, self.mesh.id,
            self.faces, self.bag_id, native.collider, state.body_q, state.body_qd, None,
            self.solver._particle_environment, self.reaction_forces,
            self.velocity_impulses, self.position_repairs], device=self.device)

    def feedback(self, native):
        wp.launch(_sum_forces, len(native), inputs=[native, self.reaction_forces,
                  self.combined_forces], device=self.device)
        return self.combined_forces
