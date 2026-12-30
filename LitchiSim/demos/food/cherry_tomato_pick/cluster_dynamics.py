"""Replicated Newton dynamics for the fixed, interactive tomato bunch."""

from __future__ import annotations

import numpy as np
import warp as wp

from litchisim.engine.backend.newton_rigid import (
    NewtonRigidSolver,
    _add_commanded_body_forces,
    _set_free_joint_states,
)
from litchisim.sensor import NewtonContactSensor


@wp.kernel(enable_backward=False)
def _record_capacity(
    overflow: wp.array(dtype=int),
    rows: wp.array(dtype=int),
    history: wp.array2d(dtype=int),
):
    i = wp.tid()
    history[i, 0] = history[i, 0] | overflow[i]
    history[i, 1] = wp.max(history[i, 1], rows[i])


class ClusterDynamics(NewtonRigidSolver):
    """Build one collision template, with a complete free-body state per world.

    Body names and the controller's part indices refer to the template. The
    device buffers use world-major order. Newton's contact capacity is global,
    whereas MuJoCo Warp's contact and constraint capacities are per world.
    """

    def __init__(self, cfg, bodies, contact, sensor, worlds):
        import newton

        sim, settings = cfg["sim"], cfg["solver"]
        if settings["backend"] != "newton_mujoco_hydro" or contact.is_hydroelastic:
            raise ValueError("Batched tomato picking requires Newton rigid convex contacts")
        if int(sim["substeps"]) != 1 or any(
            spec.collision_geometry_kinds != ("convex_hull",) for spec in bodies
        ):
            raise ValueError("Expected one Newton step and one hull per body in the fixed cluster")
        self.dt = self._sub_dt = float(sim["dt"])
        self.substeps = 1
        self._newton, self._specs, self._contact = newton, bodies, contact
        template = newton.ModelBuilder()
        template.default_shape_cfg.gap = contact.gap
        self._body_indices, self._local_verts, self._local_faces = self._add_bodies(
            template, newton, bodies, set()
        )
        # SolverMuJoCo drops every pair of immovable bodies. Cull those
        # same pairs in the broad phase, before convex contact generation.
        # A negative group still collides with every dynamic fruit.
        for shape, body in enumerate(template.shape_body):
            if bodies[body].kinematic and template.shape_collision_group[shape] != 0:
                template.shape_collision_group[shape] = -1
        builder = newton.ModelBuilder()
        mu, torsion, rolling = settings["ground_friction"]
        builder.add_shape_plane(
            plane=(0.0, 0.0, 1.0, -float(settings.get("ground_z", 0.0))),
            width=0.0, length=0.0, label="ground_plane",
            cfg=newton.ModelBuilder.ShapeConfig(
                collision_group=-1, margin=contact.margin, gap=contact.gap,
                ke=contact.ke, kd=contact.kd,
                mu=mu, mu_torsional=torsion, mu_rolling=rolling,
            ),
        )
        builder.replicate(template, copy_count=worlds)
        self.model = model = builder.finalize()
        self._device = model.device
        model.set_gravity(wp.vec3(*sim["gravity"]))
        if model.body_count != worlds * len(bodies) or not np.array_equal(
            model.joint_child.numpy(), np.arange(model.body_count)
        ):
            raise ValueError("Expected a free joint per replicated tomato and hand body")
        self._body_joint_idx = dict(enumerate(self._body_indices))
        self._joint_q_starts = model.joint_q_start.numpy()
        self._joint_qd_starts = model.joint_qd_start.numpy()
        limit = int(settings["rigid_contact_max"])
        self._collision_pipeline = newton.CollisionPipeline(
            model, reduce_contacts=True, rigid_contact_max=worlds * limit,
            broad_phase=settings.get("broad_phase", "sap"),
        )
        self.solver = newton.solvers.SolverMuJoCo(
            model, use_mujoco_contacts=False, solver="newton", integrator="implicitfast",
            cone="elliptic", njmax=limit, nconmax=limit,
            iterations=int(settings["mujoco_iterations"]),
            ls_iterations=int(settings["mujoco_ls_iterations"]), impratio=1.0,
        )
        self.state_0, self.state_1 = model.state(), model.state()
        self.control = model.control()
        self.contacts = self._collision_pipeline.contacts()
        self._commanded_body_ids = wp.array(np.arange(model.body_count), dtype=int)
        self._commanded_body_forces = wp.zeros(model.body_count, dtype=wp.vec3)
        self._commanded_body_torques = wp.zeros(model.body_count, dtype=wp.vec3)

        index = {b.name: i for i, b in enumerate(bodies)}

        def body_ids(names):
            ids = np.asarray([index[name] for name in names])
            return (ids + np.arange(worlds)[:, None] * len(bodies)).ravel().tolist()

        pinches = NewtonContactSensor(
            model, sensing_bodies=body_ids(sensor.sensing_bodies),
            counterpart_bodies=body_ids(sensor.counterpart_bodies), measure_total=True,
        )
        self.contact_sensors = {sensor.name: pinches}
        self.observables = self.solver.observables(
            {*pinches.solver_observable_kinds, self.solver.ObservableKind.OVERFLOW},
            contacts=self.contacts,
        )
        self.capacity = wp.zeros((worlds, 2), dtype=int)

    def kinematic_buffers(self, indices):
        if not all(self._specs[i].kinematic for i in indices):
            raise ValueError("Only the hand links can be driven")
        ids = (np.asarray(indices) + np.arange(self.model.world_count)[:, None] * self.n_bodies).ravel()
        self.boundary = (
            wp.array(self._joint_q_starts[ids], dtype=int, device=self._device),
            wp.array(self._joint_qd_starts[ids], dtype=int, device=self._device),
            wp.zeros((len(ids), 7), dtype=float, device=self._device),
            wp.zeros((len(ids), 6), dtype=float, device=self._device),
        )
        return self.boundary[2:]

    def apply_kinematic_buffers(self, indices):
        for state in (self.state_0, self.state_1):
            wp.launch(
                _set_free_joint_states, dim=len(self.boundary[0]), device=self._device,
                inputs=(state.joint_q, state.joint_qd, *self.boundary),
            )

    def step(self):
        self._collision_pipeline.collide(self.state_0, self.contacts)
        self.state_0.clear_forces()
        wp.launch(
            _add_commanded_body_forces, dim=self.model.body_count, device=self._device,
            inputs=(self.state_0.body_f, self._commanded_body_ids,
                    self._commanded_body_forces, self._commanded_body_torques),
        )
        self.solver.step(
            self.state_0, self.state_1, self.control, self.contacts, self.dt,
            observables=self.observables,
        )
        wp.launch(
            _record_capacity, dim=self.model.world_count, device=self._device,
            inputs=(self.observables.overflow, self.solver.mjw_data.nefc),
            outputs=(self.capacity,),
        )
        self.state_0, self.state_1 = self.state_1, self.state_0
