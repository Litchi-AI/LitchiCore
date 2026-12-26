# SPDX-License-Identifier: Apache-2.0
# Physical state/reset/contact semantics adapted from LitChiMimic; see NOTICE.md.
"""Experimental homogeneous-world Newton/MuJoCo physical runtime.

Native state 0 owns the public views. Odd substep counts copy the completed
state back to that allocation; no public tensor is rebound during execution.
"""

from __future__ import annotations

from dataclasses import fields
import fnmatch
import math

import newton
import numpy as np
import torch
import warp as wp

from .kernels import apply_se3_impedance, limit_position_target_rate
from . import assets
from .scene import SceneSession
from .specs import (
    SCHEMA, BackendConfig, ContactHandle, ContactQuery, ContactView,
    KinematicView, ObjectHandle, ObjectMetadata, ObjectState,
    PhysicalProperties, ViewMetadata,
)


class PhysicalBackend:
    """One finalized physical scene; all tensor conventions are SI/Z-up/xyzw."""

    schema = SCHEMA
    capabilities = frozenset({
        "rigid", "articulation", "contact", "contact_history",
        "physical_properties", "selected_reset", "body_wrench", "tactile_pressure",
        "body_se3_impedance", "dof_target_rate_limit", "kinematics",
    })

    def __init__(self, config: BackendConfig, device: str | torch.device):
        if not math.isfinite(config.timestep) or config.timestep <= 0 or config.substeps < 1:
            raise ValueError("Physical timestep and substep count must be positive")
        if config.control_mode not in {"position", "velocity", "effort", "none"}:
            raise ValueError(f"Unsupported physical control mode: {config.control_mode}")
        self.config = config
        self.device = torch.device(device)
        if self.device.type != "cuda":
            self.capabilities = self.capabilities - {"tactile_pressure"}
        self.scene = SceneSession(config, str(self.device))
        self.generation = 0
        self.tick = 0
        self.substep_tick = 0
        self._finalized = False
        self._closed = False
        self._queries: dict[ContactHandle, ContactQuery] = {}
        self._contact_views: dict[ContactHandle, ContactView] = {}
        self._tactile_queries = {}
        self._tactile_sensors = {}
        self._tactile_pressure = {}
        self._controllers = []
        self._target_rate_limits = []
        self._position_goals = None
        self._jacobian = None
        self._kinematic_views = {}
        self._graph = None
        self._graph_warmed = False
        self._torch_stream = None

    def register_contact(self, query: ContactQuery) -> ContactHandle:
        if self._finalized:
            raise RuntimeError("Register contact selectors before finalize()")
        handle = ContactHandle(query.name)
        if handle in self._queries or query.name.startswith("__physical_"):
            raise ValueError(f"Duplicate or reserved contact name: {query.name}")
        if query.history_length < 1:
            raise ValueError("Contact history_length must be positive")
        self._queries[handle] = query
        return handle

    def require_capabilities(self, required) -> None:
        missing = set(required) - self.capabilities
        if missing:
            raise ValueError(f"Physical backend lacks capabilities: {sorted(missing)}")

    def register_tactile(self, name, *, sensing_bodies, counterpart_bodies, grid_config):
        """Register same-mount pads across homogeneous CUDA worlds before finalize."""
        if self._finalized or self._closed:
            raise RuntimeError("Register tactile selectors before finalize()")
        if self.device.type != "cuda":
            raise ValueError("batched tactile pressure requires CUDA")
        if not name or name in self._tactile_queries:
            raise ValueError(f"Duplicate or empty tactile name: {name!r}")
        self._tactile_queries[name] = (sensing_bodies, counterpart_bodies, grid_config)

    def tactile_pressure(self, name: str) -> torch.Tensor:
        """Live pressure in Pa with shape (world, pad, row, column)."""
        self._require_live()
        return self._tactile_pressure[name]

    def finalize(self) -> None:
        if self._finalized or self._closed:
            raise RuntimeError("A physical scene can only be finalized once")
        assembly = self.scene._finalize()
        self._model = assembly.model
        self._layouts = assembly.objects
        self.num_envs = assembly.world_count
        self._configure_control()
        c = self.config
        self._solver = newton.solvers.SolverMuJoCo(
            self._model, solver=c.solver, integrator=c.integrator,
            cone=c.cone, njmax=c.njmax, nconmax=c.nconmax,
            impratio=c.impratio, iterations=c.iterations,
            ls_iterations=c.ls_iterations,
            update_data_interval=1,
        )
        assets.restore_mjcf_limits(
            self._solver,
            [(obj.template, layout.qd_start)
             for obj, layout in zip(self.scene._worlds[0], self._layouts)],
            c.control_mode)
        self._restore_build_effort_limits()
        self._state0 = self._model.state()
        self._state1 = self._model.state()
        self._control = self._model.control()
        newton.eval_fk(self._model, self._state0.joint_q, self._state0.joint_qd, self._state0)
        self._reset_mask = wp.zeros(self.num_envs + 1, dtype=bool, device=str(self.device))
        self._reset_mask_view = wp.to_torch(self._reset_mask)
        self._world_rows = torch.arange(self.num_envs, device=self.device)
        self._contacts = newton.CollisionPipeline(
            self._model, rigid_contact_max=self._solver.get_max_contact_count(),
            soft_contact_max=0,
        ).contacts()
        self._observables = self._solver.observables(
            {self._solver.ObservableKind.CONTACT_F,
             self._solver.ObservableKind.QFRC_ACTUATOR}, contacts=self._contacts,
        )
        self._build_views()
        self._build_contacts()
        self._build_tactile()
        self._finalized = True
        if self.device.type == "cuda":
            self._torch_stream = torch.cuda.Stream(device=self.device)

    def _restore_build_effort_limits(self):
        """Explicit scene effort overrides take precedence over MJCF limits."""
        solver = self._solver
        joint_ids = {int(dof): i for i, dof in enumerate(
            solver.mjc_jnt_to_newton_dof.numpy()[0]) if dof >= 0}
        actuator_ids = {}
        if solver.mjc_actuator_to_newton_idx is not None:
            for index, dof in enumerate(solver.mjc_actuator_to_newton_idx.numpy()):
                if dof != -1:
                    dof = int(dof) if dof >= 0 else -int(dof) - 2
                    actuator_ids.setdefault(dof, []).append(index)
        joint_flags = wp.to_torch(solver.mjw_model.jnt_actfrclimited)
        joint_ranges = wp.to_torch(solver.mjw_model.jnt_actfrcrange)
        force_flags = wp.to_torch(solver.mjw_model.actuator_forcelimited)
        force_ranges = wp.to_torch(solver.mjw_model.actuator_forcerange)
        effort = wp.to_torch(self._model.joint_effort_limit).reshape(self.num_envs, -1)
        changed = False
        for env_id, world in enumerate(self.scene._worlds):
            for obj, layout in zip(world, self._layouts):
                for kind, args in obj.operations:
                    if kind != "gains" or args[3] is None:
                        continue
                    names, _, _, limits = args
                    for name, limit in zip(names, np.broadcast_to(limits, (len(names),))):
                        dof = (layout.qd_start + layout.root_qd_count
                               + layout.dof_names.index(name))
                        joint = joint_ids[dof]
                        if not joint_flags[joint]:
                            joint_ranges[:, joint, 0] = -float("inf")
                            joint_ranges[:, joint, 1] = float("inf")
                            effort[:, dof] = float("inf")
                        joint_flags[joint] = True
                        joint_ranges[env_id, joint, 0] = -float(limit)
                        joint_ranges[env_id, joint, 1] = float(limit)
                        effort[env_id, dof] = float(limit)
                        for actuator in actuator_ids.get(dof, ()):
                            if not force_flags[actuator]:
                                force_ranges[:, actuator, 0] = -float("inf")
                                force_ranges[:, actuator, 1] = float("inf")
                            force_flags[actuator] = True
                            force_ranges[env_id, actuator, 0] = -float(limit)
                            force_ranges[env_id, actuator, 1] = float(limit)
                        changed = True
        if changed:
            solver.mj_model.jnt_actfrclimited[:] = joint_flags.cpu().numpy()
            solver.mj_model.jnt_actfrcrange[:] = joint_ranges[0].cpu().numpy()
            solver.mj_model.actuator_forcelimited[:] = force_flags.cpu().numpy()
            solver.mj_model.actuator_forcerange[:] = force_ranges[0].cpu().numpy()

    def _configure_control(self):
        # Newton omits actuator attributes for scenes without MJCF actuators.
        sources = getattr(self._model.mujoco, "ctrl_source", None)
        if sources is not None and np.any(sources.numpy()
                  == int(newton.solvers.SolverMuJoCo.CtrlSource.CTRL_DIRECT)):
            raise ValueError("Physical joint commands do not support MJCF CTRL_DIRECT actuators")
        mode = self.config.control_mode
        # Imported drives and passive joint properties are separate. Position
        # control retains authored modes, including unactuated joints and a
        # separate position/velocity actuator pair.
        if mode == "position":
            return
        if mode == "velocity":
            target_modes = wp.to_torch(self._model.joint_target_mode)
            target_modes[target_modes != int(newton.JointTargetMode.NONE)] = int(
                newton.JointTargetMode.VELOCITY)
        else:
            self._model.joint_target_mode.fill_(int(newton.JointTargetMode.NONE))
        self._model.joint_target_ke.zero_()
        if mode in {"effort", "none"}:
            self._model.joint_target_kd.zero_()

    def _build_views(self):
        m, n = self._model, self.num_envs
        self._q = wp.to_torch(self._state0.joint_q).reshape(n, -1)
        self._qd = wp.to_torch(self._state0.joint_qd).reshape(n, -1)
        self._body_q = wp.to_torch(self._state0.body_q).reshape(n, -1, 7)
        self._body_qd = wp.to_torch(self._state0.body_qd).reshape(n, -1, 6)
        self._joint_xp = wp.to_torch(m.joint_X_p).reshape(n, -1, 7)
        self._body_wrenches = wp.zeros_like(self._state0.body_f)
        self._body_wrench_view = wp.to_torch(self._body_wrenches).reshape(n, -1, 6)
        self._target_q = wp.to_torch(self._control.joint_target_q).reshape(n, -1)
        self._target_qd = wp.to_torch(self._control.joint_target_qd).reshape(n, -1)
        self._joint_f = wp.to_torch(self._control.joint_f).reshape(n, -1)
        actuator_force = wp.to_torch(self._observables.qfrc_actuator).reshape(n, -1)
        mass = wp.to_torch(m.body_mass).reshape(n, -1)
        com = wp.to_torch(m.body_com).reshape(n, -1, 3)
        inertia = wp.to_torch(m.body_inertia).reshape(n, -1, 3, 3)
        kp = wp.to_torch(m.joint_target_ke).reshape(n, -1)
        kd = wp.to_torch(m.joint_target_kd).reshape(n, -1)
        effort = wp.to_torch(m.joint_effort_limit).reshape(n, -1)
        lower = wp.to_torch(m.joint_limit_lower).reshape(n, -1)
        upper = wp.to_torch(m.joint_limit_upper).reshape(n, -1)
        self._shape_mu = wp.to_torch(m.shape_material_mu)
        shape_starts = m.shape_world_start.numpy()[:n]
        target_starts = m.joint_target_q_start.numpy()
        self._states, self._properties, self._metadata = [], [], []
        self._commands, self._target_indices, self._shape_indices = [], [], []
        self._total_forces, self._ground_forces = [], []
        for layout in self._layouts:
            bs = slice(layout.body_start, layout.body_start + layout.body_count)
            qs = slice(layout.q_start + layout.root_q_count, layout.q_start + layout.q_count)
            ds = slice(layout.qd_start + layout.root_qd_count, layout.qd_start + layout.qd_count)
            poses, twists = self._body_q[:, bs], self._body_qd[:, bs]
            if layout.root_q_count == 7:
                root = self._q[:, layout.q_start:layout.q_start + 7]
                root_velocity = self._qd[:, layout.qd_start:layout.qd_start + 6]
            else:
                root = self._joint_xp[:, layout.joint_start]
                root_velocity = twists[:, 0]
            state = ObjectState(
                root[:, :3], root[:, 3:], root_velocity[:, :3], root_velocity[:, 3:],
                self._q[:, qs], self._qd[:, ds], poses[..., :3], poses[..., 3:],
                twists[..., :3], twists[..., 3:], actuator_force[:, ds],
            )
            self._states.append(state)
            indices = torch.tensor(
                shape_starts[:, None] + np.asarray(layout.shape_indices)[None, :],
                dtype=torch.long, device=self.device,
            )
            self._shape_indices.append(indices)
            self._properties.append(PhysicalProperties(
                mass[:, bs], com[:, bs], inertia[:, bs], self._shape_mu[indices],
                kp[:, ds], kd[:, ds], effort[:, ds],
            ))
            handle = layout.handle
            self._metadata.append(ObjectMetadata(
                handle, layout.body_names, layout.dof_names, layout.shape_indices,
                lower[:, ds], upper[:, ds],
            ))
            targets = []
            for joint in range(layout.joint_start + 1, layout.joint_start + layout.joint_count):
                targets.extend(range(int(target_starts[joint]), int(target_starts[joint + 1])))
            target_indices = torch.tensor(targets, device=self.device, dtype=torch.long)
            self._target_indices.append(target_indices)
            if self.config.control_mode == "position":
                command = self._target_q[:, target_indices].clone()
            elif self.config.control_mode == "velocity":
                command = self._target_qd[:, ds]
            else:
                command = self._joint_f[:, ds]
            self._commands.append(command)

    def state(self, handle: ObjectHandle) -> ObjectState:
        return self._states[handle.slot]

    def commands(self, handle: ObjectHandle) -> torch.Tensor:
        return self._commands[handle.slot]

    def metadata(self, handle: ObjectHandle) -> ObjectMetadata:
        return self._metadata[handle.slot]

    def properties(self, handle: ObjectHandle) -> PhysicalProperties:
        return self._properties[handle.slot]

    def contacts(self, handle: ContactHandle) -> ContactView:
        return self._contact_views[handle]

    def total_contact_forces(self, handle: ObjectHandle) -> torch.Tensor:
        return self._total_forces[handle.slot]

    def ground_contact_forces(self, handle: ObjectHandle) -> torch.Tensor:
        return self._ground_forces[handle.slot]

    def _resolve_selector(self, patterns, labels):
        patterns = (patterns,) if isinstance(patterns, str) else patterns
        matches = [i for i, label in enumerate(labels)
                   if any(fnmatch.fnmatchcase(label, p) or fnmatch.fnmatchcase(label.rsplit("/", 1)[-1], p)
                          for p in patterns)]
        if not matches:
            raise ValueError(f"Contact selector matched no model labels: {patterns}")
        return matches

    def _build_contacts(self):
        self._sensors = {}
        queries = dict(self._queries)
        total_handle = ContactHandle("__physical_total")
        queries[total_handle] = ContactQuery(total_handle.name, sensing_bodies="*", history_length=1)
        ground_handle = ContactHandle("__physical_ground")
        if self.config.ground_plane:
            queries[ground_handle] = ContactQuery(
                ground_handle.name, sensing_bodies="*", counterpart_shapes="ground*", history_length=1,
            )
        shape_body = self._model.shape_body.numpy()
        for handle, query in queries.items():
            args = {}
            for name in ("sensing_bodies", "sensing_shapes", "counterpart_bodies", "counterpart_shapes"):
                patterns = getattr(query, name)
                if patterns is not None:
                    labels = self._model.body_label if name.endswith("bodies") else self._model.shape_label
                    args[name] = self._resolve_selector(patterns, labels)
            has_counterparts = query.counterpart_bodies is not None or query.counterpart_shapes is not None
            sensor = newton.sensors.SensorContact(self._model, **args, measure_total=not has_counterparts, verbose=False)
            native = wp.to_torch(sensor.force_matrix if has_counterparts else sensor.total_force)
            rows = len(sensor.sensing_indices) // self.num_envs
            native = native.reshape(self.num_envs, rows, -1, 3) if has_counterparts else native.reshape(self.num_envs, rows, 3)
            current = torch.zeros((self.num_envs, rows, 3), device=self.device)
            history = torch.zeros((self.num_envs, query.history_length, rows, 3), device=self.device)
            indices = sensor.sensing_indices[:rows]
            labels = self._model.body_label if sensor.sensing_type == "body" else self._model.shape_label
            row_labels = tuple(labels[i] for i in indices)
            body_ids = tuple(int(i if sensor.sensing_type == "body" else shape_body[i]) for i in indices)
            body_map = dict(zip(row_labels, body_ids))
            self._contact_views[handle] = ContactView(current, history, row_labels, body_ids, body_map,
                                                     {name: i for i, name in enumerate(row_labels)})
            self._sensors[handle] = (sensor, native, has_counterparts)
        for layout in self._layouts:
            bs = slice(layout.body_start, layout.body_start + layout.body_count)
            self._total_forces.append(self.contacts(total_handle).current[:, bs])
            self._ground_forces.append(
                self.contacts(ground_handle).current[:, bs] if self.config.ground_plane
                else torch.zeros((self.num_envs, layout.body_count, 3), device=self.device)
            )

    def _build_tactile(self):
        if not self._tactile_queries:
            return
        from ...sensor import MeshTactileSensor

        labels = self._model.body_label
        bodies_per_world = self._body_q.shape[1]
        for name, (pads, others, grid) in self._tactile_queries.items():
            selected = []
            for patterns in (pads, others):
                indices = self._resolve_selector(patterns, labels)
                first = [i for i in indices if i < bodies_per_world]
                if indices != [world * bodies_per_world + i
                               for world in range(self.num_envs) for i in first]:
                    raise ValueError("tactile selectors must match the same body slots in every world")
                selected.append(indices)
            sensor = MeshTactileSensor(
                self._model, sensing_body_indices=selected[0], counterpart_body_indices=selected[1],
                sensor_names=[f"{i}/{labels[i]}" for i in selected[0]], grid_config=grid,
            )
            self._tactile_sensors[name] = sensor
            field = sensor.field_device_reading()
            self._tactile_pressure[name] = wp.to_torch(field.pressure_Pa).reshape(
                self.num_envs, -1, *field.shape[1:])

    def _sync_commands(self, env_ids=None):
        if self.config.control_mode == "position":
            rows = self._world_rows if env_ids is None else env_ids
            for command, indices in zip(self._commands, self._target_indices):
                self._target_q[rows[:, None], indices] = command[rows]

    def commit_selected_reset(self, env_ids=None) -> None:
        self._require_live()
        # Reset mixes public Torch writes with Warp solver/FK operations.
        stream = (wp.stream_from_torch(torch.cuda.current_stream(self.device))
                  if self.device.type == "cuda" else None)
        with wp.ScopedStream(stream, sync_exit=True):
            rows = self._world_rows if env_ids is None else env_ids
            self._reset_mask_view.zero_()
            self._reset_mask_view[rows] = True
            self._solver.reset(self._state0, world_mask=self._reset_mask, flags=0)
            self._solver.notify_model_changed(newton.ModelFlags.JOINT_PROPERTIES)
            newton.eval_fk(self._model, self._state0.joint_q, self._state0.joint_qd, self._state0)
            self._body_wrench_view[rows] = 0
            for state in self._states:
                state.dof_force[rows] = 0
            for view in self._contact_views.values():
                view.current[rows] = 0
                view.history[rows] = 0
            for pressure in self._tactile_pressure.values():
                pressure[rows] = 0
            self._sync_commands(rows)
            for indices, previous, _ in self._target_rate_limits:
                index = wp.to_torch(indices).reshape(self.num_envs, -1)[0]
                wp.to_torch(previous).reshape(self.num_envs, -1)[rows] = self._target_q[rows[:, None], index]

    def step(self) -> None:
        self._require_live()
        if self._torch_stream is None:
            self._advance_physics()
        else:
            # Contact reductions/history use Torch; capture them on the same
            # stream as Warp. Join both callers' streams without a host wait.
            caller = torch.cuda.current_stream(self.device)
            self._torch_stream.wait_stream(caller)
            stream = wp.stream_from_torch(self._torch_stream)
            with torch.cuda.stream(self._torch_stream), wp.ScopedStream(stream, sync_exit=True):
                if not self.config.use_cuda_graph or not self._graph_warmed:
                    # The first real step warms lazy solver/sensor kernels;
                    # there is no extra, unreported physics advancement.
                    self._advance_physics()
                    self._graph_warmed = True
                else:
                    if self._graph is None:
                        solver_step = self._solver._step
                        try:
                            with wp.ScopedCapture(stream=stream) as capture:
                                self._advance_physics()
                            self._graph = capture.graph
                        finally:
                            self._solver._step = solver_step
                    wp.capture_launch(self._graph, stream=stream)
                    # SolverMuJoCo's host counter is bookkeeping here: this
                    # facade fixes update_data_interval=1 at construction.
                    self._solver._step += self.config.substeps
            caller.wait_stream(self._torch_stream)
        self.substep_tick += self.config.substeps
        self.tick += 1

    def _advance_physics(self) -> None:
        """One control interval, shared by eager execution and graph capture."""
        # Capture staging as well as integration: replay reads the persistent
        # public command buffers after the caller-to-physics stream dependency.
        self._sync_commands()
        if self._target_rate_limits:
            wp.copy(self._position_goals, self._control.joint_target_q)
        current, next_state = self._state0, self._state1
        dt = self.config.timestep / self.config.substeps
        for _ in range(self.config.substeps):
            if self._target_rate_limits:
                wp.copy(self._control.joint_target_q, self._position_goals)
                for indices, previous, limit in self._target_rate_limits:
                    wp.launch(limit_position_target_rate, dim=len(indices), inputs=[
                        self._control.joint_target_q, previous, indices, limit * dt,
                    ], device=str(self.device))
            current.clear_forces()
            wp.copy(current.body_f, self._body_wrenches)
            for controller in self._controllers:
                wp.launch(apply_se3_impedance, dim=self.num_envs, inputs=[
                    current.body_q, current.body_qd, self._model.body_com, current.body_f,
                    controller["indices"], controller["position"], controller["rotation"],
                    *controller["gains"],
                ], device=str(self.device))
            self._solver.step(current, next_state, self._control, self._contacts, dt,
                              observables=self._observables)
            self._sample_contacts(next_state)
            current, next_state = next_state, current
        for sensor in self._tactile_sensors.values():
            sensor.update(current, self._contacts, dt, observables=self._observables)
        if current is not self._state0:
            for name in ("joint_q", "joint_qd", "body_q", "body_qd"):
                wp.copy(getattr(self._state0, name), getattr(current, name))
        self._body_wrenches.zero_()

    def _sample_contacts(self, state):
        for handle, (sensor, native, has_counterparts) in self._sensors.items():
            sensor.update(state, self._contacts, observables=self._observables)
            view = self._contact_views[handle]
            if has_counterparts:
                torch.sum(native, dim=2, out=view.current)
            else:
                view.current.copy_(native)
            for sample in range(view.history.shape[1] - 1):
                view.history[:, sample].copy_(view.history[:, sample + 1])
            view.history[:, -1].copy_(view.current)

    def set_body_wrenches(self, env_ids, handle, body_id, wrenches):
        rows = self._world_rows if env_ids is None else env_ids
        body = self._layouts[handle.slot].body_start + body_id
        self._body_wrench_view[rows, body] = wrenches

    def set_body_forces(self, env_ids, handle, body_id, forces):
        rows = self._world_rows if env_ids is None else env_ids
        body = self._layouts[handle.slot].body_start + body_id
        self._body_wrench_view[rows, body, :3] = forces
        self._body_wrench_view[rows, body, 3:] = 0

    def set_pd_gains(self, env_ids, handle, dof_indices, kp, kd):
        rows = self._world_rows if env_ids is None else env_ids
        props = self.properties(handle)
        props.kp[rows[:, None], dof_indices] = kp
        props.kd[rows[:, None], dof_indices] = kd
        self._solver.notify_model_changed(newton.ModelFlags.JOINT_DOF_PROPERTIES)

    def set_properties(self, env_ids, handle, *, mass=None, com=None, inertia=None, friction=None):
        rows = self._world_rows if env_ids is None else env_ids
        props = self.properties(handle)
        layout = self._layouts[handle.slot]
        bs = slice(layout.body_start, layout.body_start + layout.body_count)
        if mass is not None:
            mass_input = torch.as_tensor(mass, device=self.device)
            if not torch.isfinite(mass_input).all() or torch.any(mass_input <= 0):
                raise ValueError("Runtime mass mutation requires positive dynamic-body masses")
            props.mass[rows] = mass
            wp.to_torch(self._model.body_inv_mass).reshape(self.num_envs, -1)[rows, bs] = props.mass[rows].reciprocal()
        if com is not None:
            props.com[rows] = com
        if inertia is not None:
            props.inertia[rows] = inertia
            wp.to_torch(self._model.body_inv_inertia).reshape(self.num_envs, -1, 3, 3)[rows, bs] = torch.linalg.inv(props.inertia[rows])
        if mass is not None or com is not None or inertia is not None:
            self._solver.notify_model_changed(newton.ModelFlags.BODY_INERTIAL_PROPERTIES)
        if friction is not None:
            props.friction[rows] = friction
            self._shape_mu[self._shape_indices[handle.slot][rows]] = props.friction[rows]
            self._solver.notify_model_changed(newton.ModelFlags.SHAPE_PROPERTIES)

    def initialize_body_se3_impedance(self, handle, body_id, position_stiffness, position_damping,
                                     rotation_stiffness, rotation_damping):
        gains = (position_stiffness, position_damping, rotation_stiffness, rotation_damping)
        if any(not math.isfinite(value) or value < 0 for value in gains):
            raise ValueError("SE(3) gains must be finite and nonnegative")
        layout = self._layouts[handle.slot]
        body = layout.body_start + body_id
        poses = self._body_q[:, body]
        controller = {
            "object_slot": handle.slot, "body_id": body_id,
            "indices": wp.array(np.arange(self.num_envs) * self._body_q.shape[1] + body,
                                dtype=int, device=str(self.device)),
            "position": wp.from_torch(poses[:, :3].contiguous().clone(), dtype=wp.vec3),
            "rotation": wp.from_torch(poses[:, 3:].contiguous().clone(), dtype=wp.quat),
            "gains": gains,
        }
        self._controllers.append(controller)
        self._graph = None
        self._graph_warmed = False
        return len(self._controllers) - 1

    def set_body_se3_impedance_target(self, controller_id, target_position, target_rotation_xyzw, env_ids=None):
        rows = self._world_rows if env_ids is None else env_ids
        controller = self._controllers[controller_id]
        wp.to_torch(controller["position"])[rows] = target_position
        wp.to_torch(controller["rotation"])[rows] = target_rotation_xyzw

    def initialize_dof_velocity_limit(self, handle, dof_names, limit):
        raise NotImplementedError(
            "SolverMuJoCo does not support a physical joint velocity constraint. "
            "Use initialize_dof_target_rate_limit explicitly for command slew limits; "
            "this does not bound measured joint velocity.")

    def initialize_dof_target_rate_limit(self, handle, dof_names, limit):
        """Limit scalar position-target slew per solver step, never edit state.

        This bounds command velocity, not physical velocity under contact or
        inertia. Selected resets restart the trajectory at the staged command.
        """
        self._require_live()
        if self.config.control_mode != "position":
            raise ValueError("Position target rate limits require position control")
        if not math.isfinite(limit) or limit <= 0:
            raise ValueError("DoF target rate limit must be positive")
        layout = self._layouts[handle.slot]
        local = np.asarray([layout.dof_names.index(name) for name in dof_names])
        if not len(local) or len(set(local)) != len(local):
            raise ValueError("Provide unique scalar DoFs for target rate limiting")
        indices = np.arange(self.num_envs)[:, None] * self._target_q.shape[1]
        indices = (indices + self._target_indices[handle.slot][local].cpu().numpy()).ravel()
        if any(np.intersect1d(indices, existing.numpy()).size for existing, _, _ in self._target_rate_limits):
            raise ValueError("A DoF can have only one target rate limit")
        previous = self._control.joint_target_q.numpy()[indices]
        self._target_rate_limits.append((wp.array(indices, dtype=int, device=str(self.device)),
                                        wp.array(previous, dtype=float, device=str(self.device)), float(limit)))
        if self._position_goals is None:
            self._position_goals = wp.clone(self._control.joint_target_q)
        self._graph = None
        self._graph_warmed = False

    def evaluate_kinematics(self, handle) -> KinematicView:
        """Refresh a persistent COM/world Jacobian without advancing simulation.

        The Jacobian includes root DoFs and has columns in native generalized
        velocity order; targets and any IK algorithm remain consumer-owned.
        """
        self._require_live()
        newton.eval_fk(self._model, self._state0.joint_q, self._state0.joint_qd, self._state0)
        if self._jacobian is None:
            self._jacobian = wp.zeros((self._model.articulation_count,
                                      self._model.max_joints_per_articulation * 6,
                                      self._model.max_dofs_per_articulation),
                                     dtype=float, device=str(self.device))
            self._joint_subspace = wp.zeros(self._model.joint_dof_count, dtype=wp.spatial_vector, device=str(self.device))
            native = wp.to_torch(self._jacobian).reshape(self.num_envs, len(self._layouts),
                                                        self._model.max_joints_per_articulation, 6,
                                                        self._model.max_dofs_per_articulation)
            for slot, layout in enumerate(self._layouts):
                state = self._states[slot]
                self._kinematic_views[slot] = KinematicView(state.body_position, state.body_rotation,
                                                            native[:, slot, :layout.body_count, :, :layout.qd_count])
        newton.eval_jacobian(self._model, self._state0, self._jacobian, self._joint_subspace)
        return self._kinematic_views[handle.slot]

    def describe_state(self, handle) -> dict[str, ViewMetadata]:
        """Metadata belongs to this explicit sampling tick, not to tensor shape."""
        state = self.state(handle)
        result = {}
        for field in fields(ObjectState):
            name = field.name
            value = getattr(state, name)
            rotation = "rotation" in name
            if rotation:
                unit = "unit quaternion"
            elif name == "dof_force":
                unit = "N or N m, per joint type"
            elif name.startswith("dof_"):
                unit = "rad or m" + ("/s" if name.endswith("velocity") else "")
            elif "angular_velocity" in name:
                unit = "rad/s"
            else:
                unit = "m/s" if "velocity" in name else "m"
            writable = name.startswith("root_") or name in {"dof_position", "dof_velocity"}
            if name in {"root_linear_velocity", "root_angular_velocity"}:
                writable = self._layouts[handle.slot].has_free_root
            frame = "joint" if name.startswith("dof_") else "world"
            if "linear_velocity" in name:
                frame = "world, at body COM"
            result[name] = ViewMetadata(tuple(value.shape), str(value.dtype), str(value.device), unit, frame,
                                       "selected reset staging" if writable else "read-only", self.substep_tick,
                                       self.generation, "xyzw" if rotation else None, True)
        return result

    def describe_commands(self, handle) -> ViewMetadata:
        unit = {"position": "rad or m", "velocity": "rad/s or m/s",
                "effort": "N m or N", "none": "N m or N"}[self.config.control_mode]
        return self._describe(self.commands(handle), unit, "joint", "read/write; held through step/reset",
                              zero_copy=self.config.control_mode != "position")

    def describe_properties(self, handle) -> dict[str, ViewMetadata]:
        properties = self.properties(handle)
        units = {"mass": "kg", "com": "m", "inertia": "kg m^2", "friction": "dimensionless",
                 "kp": "N m/rad or N/m", "kd": "N m s/rad or N s/m", "effort_limit": "N m or N"}
        return {name: self._describe(getattr(properties, name), unit,
                                    "body-local" if name in {"com", "inertia"} else "physical parameter",
                                    "read; mutate through physical setters", zero_copy=name != "friction")
                for name, unit in units.items()}

    def describe_contacts(self, handle) -> dict[str, ViewMetadata]:
        view = self.contacts(handle)
        return {name: self._describe(getattr(view, name), "N", "world", "read-only")
                for name in ("current", "history")}

    def describe_kinematics(self, handle) -> dict[str, ViewMetadata]:
        view = self._kinematic_views[handle.slot]
        state = self.describe_state(handle)
        return {
            "body_position": state["body_position"],
            "body_rotation": state["body_rotation"],
            "jacobian": self._describe(view.jacobian, "maps generalized velocity to m/s and rad/s",
                                       "world, linear rows at body COM", "read-only", zero_copy=True),
        }

    def _describe(self, value, unit, frame, access, zero_copy=False):
        return ViewMetadata(tuple(value.shape), str(value.dtype), str(value.device), unit, frame, access,
                            self.substep_tick, self.generation, zero_copy=zero_copy)

    def _require_live(self):
        if not self._finalized or self._closed:
            raise RuntimeError("Physical backend must be finalized and open")

    def close(self) -> None:
        if self._closed:
            return
        if self._finalized:
            wp.synchronize_device(str(self.device))
            self._graph = None
            self._torch_stream = None
            self._sensors.clear()
            self._tactile_pressure.clear()
            self._tactile_sensors.clear()
            self._tactile_queries.clear()
            self._controllers.clear()
            self._target_rate_limits.clear()
            self._position_goals = None
            self._contact_views.clear()
            self._kinematic_views.clear()
            for name in ("_solver", "_state0", "_state1", "_model", "_control", "_contacts", "_observables",
                         "_states", "_properties", "_metadata", "_commands", "_target_indices",
                         "_shape_indices", "_total_forces", "_ground_forces", "_reset_mask",
                         "_reset_mask_view", "_world_rows", "_q", "_qd", "_body_q", "_body_qd",
                         "_joint_xp", "_body_wrenches", "_body_wrench_view", "_target_q", "_target_qd",
                         "_joint_f", "_shape_mu", "_jacobian", "_joint_subspace"):
                setattr(self, name, None)
        self.scene = None
        self._closed = True
