"""Persistent GPU execution of the Newton implicit MPM solver.

Numerics, constitutive laws, world partitions, contacts and history resets are
owned by Newton. This adapter owns execution, live activity and validation of
GIMP support. It never substitutes integration samples.
Task control, damage, sensing and projection belong in device-only callbacks.
"""
from __future__ import annotations

from copy import deepcopy
import gc
import inspect
import math
from typing import Any

import warp as wp
import warp.fem as fem

_GIMP_LOCATION_PARAMS = ("self", "domain", "positions", "particle_radius", "voxel_size", "particle_environment")


def require_newton17():
    """Verify the Newton implicit MPM solver contract required by NewtonParallelMPM."""
    import newton
    from newton.solvers import SolverImplicitMPM
    from newton._src.solvers.implicit_mpm import implicit_mpm_solver_kernels, solver_implicit_mpm

    missing = [
        name for name in (
            "_particle_grid_locations_gimp",
            "_validate_reset_inputs",
            "_normalize_reset_world_mask",
            "check_sparse_grid_rebuild_status",
        )
        if not hasattr(SolverImplicitMPM, name)
    ]
    if not hasattr(implicit_mpm_solver_kernels, "reset_mpm_particle_history"):
        missing.append("implicit_mpm_solver_kernels.reset_mpm_particle_history")
    if not hasattr(solver_implicit_mpm, "_clear_sparse_grid_rebuild_status_masked"):
        missing.append("solver_implicit_mpm._clear_sparse_grid_rebuild_status_masked")
    if missing:
        raise RuntimeError(
            f"Newton {newton.__version__} lacks implicit MPM internals required by NewtonParallelMPM: {missing}"
        )
    gimp_params = tuple(inspect.signature(SolverImplicitMPM._particle_grid_locations_gimp).parameters)
    if gimp_params != _GIMP_LOCATION_PARAMS:
        raise RuntimeError(
            f"Newton {newton.__version__}'s SolverImplicitMPM._particle_grid_locations_gimp signature changed: "
            f"{gimp_params} != {_GIMP_LOCATION_PARAMS}"
        )
    return newton


@wp.kernel
def _sync_activity(
    live: wp.array(dtype=wp.int32), eligible_transfer: wp.array(dtype=wp.int32),
    eligible_material: wp.array(dtype=wp.int32), initial_volume: wp.array(dtype=float),
    transfer: wp.array(dtype=wp.int32), material: wp.array(dtype=wp.int32),
    volume: wp.array(dtype=float), active: int,
):
    i = wp.tid()
    transfer[i] = (live[i] & ~active) | (live[i] & eligible_transfer[i] & active)
    material[i] = (live[i] & ~active) | (live[i] & eligible_material[i] & active)
    volume[i] = 0.0
    if (material[i] & active) != 0:
        volume[i] = initial_volume[i]


@wp.kernel
def _retain_status(current: wp.array(dtype=wp.uint32), accumulated: wp.array(dtype=wp.uint32),
                   sticky: wp.array(dtype=wp.uint32)):
    sticky[0] = sticky[0] | current[0] | accumulated[0]


@wp.kernel
def _reset_single_world_warmstart(mask: wp.array(dtype=wp.bool), values: wp.array(dtype=Any)):
    i = wp.tid()
    if mask[0]:
        values[i] = values.dtype(0.0)


wp.overload(_reset_single_world_warmstart, {"values": wp.array(dtype=wp.float32)})
wp.overload(_reset_single_world_warmstart, {"values": wp.array(dtype=wp.vec3)})
wp.overload(_reset_single_world_warmstart, {"values": wp.array(dtype=wp.spatial_vector)})


def _array_bindings(namespace, names=None):
    """Host metadata only: checking addresses never reads device payloads."""
    return tuple(sorted((name, value.ptr, value.shape, str(value.dtype))
                        for name, value in vars(namespace).items()
                        if isinstance(value, wp.array) and (names is None or name in names)))


def _make_native_solver(model, config, temporary_store):
    """Keep native numerics and report invalid GIMP support without repairing it."""
    from newton.solvers import SolverImplicitMPM
    from newton import ParticleFlags

    class CoverageCheckedMPM(SolverImplicitMPM):
        def __init__(self):
            # Allocated before super: upstream builds the initial quadrature.
            self.gimp_failure_status = wp.zeros(1, dtype=wp.uint32, device=model.device)
            super().__init__(model, config, temporary_store=temporary_store)

        def _particle_grid_locations_gimp(self, domain, positions, particle_radius, voxel_size, particle_environment):
            locations = super()._particle_grid_locations_gimp(
                domain, positions, particle_radius, voxel_size, particle_environment
            )
            self._ensure_gimp_coverage(domain, positions, particle_environment, locations)
            return locations

        def _ensure_gimp_coverage(self, domain, positions, particle_environment, locations):
            """Validate native samples; missing support invalidates the batch."""
            active_flag = int(ParticleFlags.ACTIVE)

            @fem.cache.dynamic_kernel(suffix=f"{domain.name}_gimp_support_check")
            def check_coverage(
                q: wp.array(dtype=wp.vec3), flags: wp.array(dtype=wp.int32),
                indices: wp.array2d(dtype=fem.ElementIndex), coords: wp.array2d(dtype=fem.Coords),
                fractions: wp.array2d(dtype=float), failure: wp.array(dtype=wp.uint32),
            ):
                p = wp.tid()
                if (flags[p] & wp.static(active_flag)) == 0:
                    return
                if not wp.isfinite(q[p][0]) or not wp.isfinite(q[p][1]) or not wp.isfinite(q[p][2]):
                    wp.atomic_or(failure, 0, wp.uint32(2))
                    return
                positive = int(0)
                for slot in range(8):
                    if indices[p, slot] != fem.NULL_ELEMENT_INDEX:
                        weight = fractions[p, slot]
                        if not wp.isfinite(weight) or weight < 0.0:
                            wp.atomic_or(failure, 0, wp.uint32(2))
                        elif weight > 0.0:
                            positive += 1
                            c = coords[p, slot]
                            if indices[p, slot] < 0 or not wp.isfinite(c[0]) or not wp.isfinite(c[1]) or not wp.isfinite(c[2]):
                                wp.atomic_or(failure, 0, wp.uint32(2))
                if positive == 0:
                    wp.atomic_or(failure, 0, wp.uint32(1))

            wp.launch(check_coverage, positions.shape[0],
                      inputs=[positions, self._mpm_model.particle_flags, *locations,
                              self.gimp_failure_status], device=model.device)
            return locations

    return CoverageCheckedMPM()


class NewtonParallelMPM:
    """Advance a fixed multi-world model, with optional whole-frame replay.

    A public step advances exactly ``dt``. Native dispatch is the default.
    With CUDA replay enabled, the first frame warms native resources and the
    second records and launches a graph; later frames replay it. Newton owns
    the internal nonlinear-solve conditional graphs in both modes.

    Models must have fixed particle/world membership, masses, radius, collider
    topology, material feature families, configuration and array bindings.
    Material values and ACTIVE bits may change in place within those families.
    Callbacks enqueue GPU work using persistent arrays, including device clocks.
    During graph replay their Python bodies do not run, so actions, masks and
    clocks must remain on device and callback buffers must stay alive.

    ``validate`` synchronizes at an export/validation boundary. Sparse failure
    evidence is sticky for this executor's lifetime, including across partial
    resets: overflowing one world invalidates the whole batch.
    """

    def __init__(self, model, config, *, state, dt, substeps, use_cuda_graph=False,
                 before_frame=None, before_substep=None, after_substep=None, after_frame=None):
        newton = require_newton17()
        from newton.solvers import SolverImplicitMPM

        if not model.device.is_cuda:
            raise ValueError("NewtonParallelMPM requires a CUDA model")
        if not math.isfinite(dt) or dt <= 0 or int(substeps) != substeps or substeps < 1:
            raise ValueError("dt must be positive and finite; substeps must be a positive integer")
        config = deepcopy(config)
        config.separate_worlds = True
        if use_cuda_graph and not (config.grid_type == "fixed" or
                                  (config.grid_type == "sparse" and config.grid_padding == 0 and
                                   config.max_active_cell_count > 0)):
            raise ValueError("CUDA replay requires a fixed or bounded persistent sparse grid")
        self.model, self.state = model, state
        self.dt, self.substeps = float(dt), int(substeps)
        self._sub_dt = self.dt / self.substeps
        self.use_cuda_graph = bool(use_cuda_graph)
        self._callbacks = (before_frame, before_substep, after_substep, after_frame)
        self._temporary_store = fem.TemporaryStore()
        self.native_solver = _make_native_solver(model, config, self._temporary_store)
        if self.use_cuda_graph and not self.native_solver._use_cuda_graph:
            raise ValueError("CUDA replay requires native conditional graph support and a CUDA memory pool")
        self._active = int(newton.ParticleFlags.ACTIVE)
        self._graph = None
        self._steps = 0
        self._initialized = False
        self._sticky_status = wp.zeros(1, dtype=wp.uint32, device=model.device)
        self._binding_contract = None
        self._single_local_world = model.world_count == 1 and bool((model.particle_world.numpy() == 0).all())

    def _bindings(self):
        m, s = self.model, self.state
        solver = self.native_solver
        material = solver._mpm_model
        options = tuple((key, repr(getattr(solver, key))) for key in (
            "max_iterations", "tolerance", "velocity_basis", "strain_basis", "grid_padding",
            "grid_type", "max_active_cell_count", "max_leaf_node_count", "max_lower_node_count",
            "max_upper_node_count", "solver", "apic", "gimp", "collider_basis",
            "collider_velocity_mode", "collider_normal_from_sdf_gradient", "_stress_warmstart"))
        return (m.particle_count, m.world_count, m.body_count, self.dt, self.substeps, self.use_cuda_graph,
                _array_bindings(m), _array_bindings(m.mpm),
                _array_bindings(s, {"particle_q", "particle_qd", "particle_f", "body_q", "body_qd", "body_f",
                                    "joint_q", "joint_qd"}), _array_bindings(s.mpm),
                _array_bindings(material), _array_bindings(material.collider), options,
                material.collider.query_max_dist, solver.gimp_failure_status.ptr)

    def _check_bindings(self):
        if self._binding_contract is not None and self._bindings() != self._binding_contract:
            raise RuntimeError("MPM bindings/topology/time configuration changed; construct a new executor")

    def _initialize(self):
        # Collider setup and material initialization must precede the first
        # frame. Preserve Newton's exclusions for collider/proxy particles.
        material = self.native_solver._mpm_model
        self._eligible_transfer = wp.clone(material.particle_flags)
        self._eligible_material = wp.clone(material.material_particle_flags)
        self._initial_material_volume = wp.clone(material.material_particle_volume)
        self._binding_contract = self._bindings()
        self._initialized = True

    def _sync_activity(self):
        material = self.native_solver._mpm_model
        wp.launch(_sync_activity, self.model.particle_count,
                  inputs=[self.model.particle_flags, self._eligible_transfer, self._eligible_material,
                          self._initial_material_volume, material.particle_flags,
                          material.material_particle_flags, material.material_particle_volume, self._active],
                  device=self.model.device)

    def _save_status(self):
        solver = self.native_solver
        if solver._grid_status is not None:
            wp.launch(_retain_status, 1,
                      inputs=[solver._grid_status, solver._grid_accumulated_status, self._sticky_status],
                      device=self.model.device)

    def _frame(self):
        before, pre, post, after = self._callbacks
        if before is not None:
            before()
        for _ in range(self.substeps):
            if pre is not None:
                pre()
            self._sync_activity()
            self.native_solver.step(self.state, self.state, None, None, self._sub_dt)
            if post is not None:
                post()
        if after is not None:
            after()
        self._save_status()

    def step(self):
        with wp.ScopedDevice(self.model.device):
            if not self._initialized:
                self._initialize()
            self._check_bindings()
            if not self.use_cuda_graph or self._steps == 0:
                self._frame()
            else:
                if self._graph is None:
                    self._graph = self._capture_frame()
                wp.capture_launch(self._graph)
            self._steps += 1

    def _capture_frame(self):
        # Newton 1.7 replaces B.values in _apply_strain_eigenbasis for P1d/Q1d.
        # The captured assembly/rotation still uses the OLD allocation, which
        # otherwise dies during capture and is freed after capture ends. Keep
        # this external input alive, rather than retaining recyclable FEM temps.
        strain_input = self.native_solver._scratchpad.strain_matrix.values
        gc_was_enabled = gc.isenabled()
        gc.disable()
        try:
            with wp.ScopedCapture(device=self.model.device) as capture:
                self._frame()
        finally:
            (gc.enable if gc_was_enabled else gc.disable)()
        graph = capture.graph
        # Graph.__del__ destroys CUDA handles before these owners are released.
        graph._newton_mpm_inputs = (strain_input, self.model, self.state, self.native_solver)
        return graph

    def reset_history(self, world_mask=None):
        """Reset native history after the caller restores selected app arrays.

        ``world_mask`` is Newton's device bool array of shape world_count+1;
        its final entry selects global objects. This does not restore positions,
        velocities, materials, controls, task metrics, or application clocks.
        """
        with wp.ScopedDevice(self.model.device):
            if not self._initialized:
                self._initialize()
            self._check_bindings()
            self._save_status()
            if world_mask is not None and self.model.world_count == 1:
                self._reset_single_world(world_mask)
            else:
                self.native_solver.reset(self.state, world_mask=world_mask)
            self._sync_activity()

    def _reset_single_world(self, world_mask):
        # Newton v1.7.0's W=1 grid partition has no env_offsets, so native
        # masked reset rejects grid-backed warmstarts. Reuse its exact history
        # kernels and replace only partitioned clearing with masked clearing of
        # the sole world's entire field. No host read of the mask is needed.
        # Reset dispatch follows Newton v1.7.0 (Apache-2.0), solver_implicit_mpm.
        from newton._src.solvers.implicit_mpm.implicit_mpm_solver_kernels import reset_mpm_particle_history
        from newton._src.solvers.implicit_mpm.solver_implicit_mpm import _clear_sparse_grid_rebuild_status_masked

        solver, state = self.native_solver, self.state
        solver._validate_reset_inputs(state)
        world_mask = solver._normalize_reset_world_mask(world_mask)
        if not self._single_local_world:
            raise ValueError("Single-world masked reset requires local world-0 MPM particles; use full reset for globals")
        if solver._grid_status is not None:
            wp.launch(_clear_sparse_grid_rebuild_status_masked, 1,
                      inputs=[world_mask, solver._grid_status, solver._grid_accumulated_status],
                      device=self.model.device)
        history = solver._last_step_data
        # Newton 1.9 also caches grid impulses by lattice key and GIMP
        # stresses by overlap. Keep the key order and invalidate the overlap
        # weights, just as native masked reset does. Older builds have neither.
        values = [field.dof_values for field in (history.ws_impulse_field, history.ws_stress_field)
                  if field is not None]
        if getattr(history, "impulse_values", None) is not None:
            values.append(history.impulse_values)
        if getattr(history, "gimp_stress", None) is not None:
            values.append(history.gimp_stress[1].flatten())
        for field in values:
            wp.launch(_reset_single_world_warmstart, field.size,
                      inputs=[world_mask, field], device=self.model.device)
        wp.launch(reset_mpm_particle_history, self.model.particle_count,
                  inputs=[self.model.particle_world, world_mask, 1, self.model.mpm.particle_Jp,
                          state.mpm.particle_elastic_strain, state.mpm.particle_transform,
                          state.mpm.particle_qd_grad, state.mpm.particle_stress, state.mpm.particle_Jp],
                  device=self.model.device)
        solver._last_step_data.save_collider_current_position(
            state.body_q, body_world=self.model.body_world, world_mask=world_mask, world_count=1)

    def validate(self):
        """Synchronizing export boundary; never called by the hot step loop."""
        self._check_bindings()
        self._save_status()
        status = int(self._sticky_status.numpy()[0])
        if status:
            raise RuntimeError(f"Newton sparse grid failed (sticky batch status {status}); rebuild the executor")
        gimp_status = int(self.native_solver.gimp_failure_status.numpy()[0])
        if gimp_status:
            raise RuntimeError(f"Newton GIMP quadrature coverage failed (sticky status {gimp_status}); rebuild the executor")
        self.native_solver.check_sparse_grid_rebuild_status()
