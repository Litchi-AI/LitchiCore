"""CUDA graph stepping for coupled native MJCF and Warp mechanisms."""

from numbers import Integral

import mujoco as mj
import numpy as np
import warp as wp

from .custom.device import cuda_device
from .newton_mjcf import CompiledSolver, contact_forces


# Warp array signatures for the solver's friction and actuator parameters.
vec5 = wp.types.vector(length=5, dtype=wp.float32)
vec10 = wp.types.vector(length=10, dtype=wp.float32)


class ImplicitData(mj.MjData):
    """Upload implicitfast models without allocated effective-metric terms."""

    # In MuJoCo 3.15, reading these null scratch pointers returns a fresh,
    # uninitialized ndarray. None tells mjw.put_data to allocate zeros.
    efm_c = efm_diag = efm_fluid = efm_ca = None


def reduction_levels(model):
    """Schedule independent branches together but never reduce siblings at once.

    Parallel adds into the same palm change the last bit of the composite
    inertia. This matters when a loose cord passes close to a fingertip.
    MuJoCo Warp traverses these levels in reverse for child-to-parent adds.
    """
    depth = np.zeros(model.nbody, dtype=int)
    groups = {}
    rank = {}
    for i, parent in enumerate(model.body_parentid):
        if i:
            depth[i] = 1 + depth[parent]
        key = (depth[i], parent)
        slot = rank.get(key, 0)
        rank[key] = slot + 1
        groups.setdefault((depth[i], slot), []).append(i)
    return tuple(wp.array(groups[key], dtype=int) for key in sorted(groups))


class DryData(mj.MjData):
    """Provide the zero fluid drag block for this dry station at upload."""

    @property
    def efm_fluid(self):
        # MuJoCo 3.15 may expose an uninitialized temporary for the absent
        # fluid array. MuJoCo Warp reads it during put_data even in air.
        if self.model.opt.density or self.model.opt.viscosity:
            return super().efm_fluid
        return np.zeros(self.model.nC, dtype=np.float32)


@wp.kernel
def _guard(
    q: wp.array2d(dtype=float),
    v: wp.array2d(dtype=float),
    nacon: wp.array(dtype=int),
    nefc: wp.array(dtype=int),
    max_contacts: int,
    max_rows: int,
    overflow: wp.array(dtype=int),
    iteration_flags: int,
    invalid: wp.array(dtype=int),
):
    e = wp.tid()
    # Newton clears the native overflow mask before advancing each tick.
    # Latch transient collision failures, including a truncated EPA hull,
    # even when the number of contacts eventually fits. Iteration counters
    # are reported separately by the solver.
    if nacon[0] > max_contacts or nefc[e] > max_rows or (overflow[e] & ~iteration_flags) != 0:
        invalid[e] = 1
    for j in range(q.shape[1]):
        if not wp.isfinite(q[e, j]):
            invalid[e] = 2
    for j in range(v.shape[1]):
        if not wp.isfinite(v[e, j]):
            invalid[e] = 2


class CudaMjStep:
    """Advance all worlds with the same compiled model and separate dynamic state.

    A callback enqueues the complete controller, Newton step and feedback.
    Capture before the first integrated tick so iterative conditionals
    stay on the device. Replay exactly once per step. Do not embed host-dependent inputs in
    the graph. The CPU MjData is a mirror for recording only.
    """

    def __init__(self, model, data, *, device, num_envs, contacts, rows, batch_sizes=None, ccd_contacts=None):
        if isinstance(num_envs, bool) or not isinstance(num_envs, Integral) or num_envs < 1:
            raise ValueError("sim.num_envs must be a positive integer")
        self.device = cuda_device(device)
        self.num_envs = int(num_envs)
        self.dt = model.opt.timestep
        self.steps = 0
        self.graph = None
        self._first_graph = None
        self._reset_forward = None
        with wp.ScopedDevice(self.device):
            self.solver = CompiledSolver(
                model, data, device=self.device, num_envs=self.num_envs,
                contacts=contacts, rows=rows, batch_sizes=batch_sizes, ccd_contacts=ccd_contacts,
            )
            self.solver.enable_matrices()
            self.model = self.solver.mjw_model
            self.data = self.solver.mjw_data
            self.initial_q = wp.clone(self.data.qpos)
            self.initial_v = wp.clone(self.data.qvel)
            self.invalid = wp.zeros(self.num_envs, dtype=int)

    def integrate(self):
        """Enqueue one Newton step inside the controller's CUDA graph."""
        self.solver.advance(self.dt)

    def evaluate(self):
        self.solver.evaluate(self.dt)

    def contact_forces(self, ids, world_frame, result):
        contact_forces(self.solver, ids, world_frame, result)

    @property
    def iteration_flags(self):
        return self.solver.iteration_flags

    def configure_dense_contacts(self):
        backend = self.solver.import_mujoco()[1]
        self.model.opt.broadphase = backend.BroadphaseType.SAP_TILE
        self.model.opt.warn_overflow &= ~int(backend.OverflowType.ITERATIONS)

    def reset(self):
        with wp.ScopedDevice(self.device):
            self.solver.reset_worlds()
            wp.copy(self.data.qpos, self.initial_q)
            wp.copy(self.data.qvel, self.initial_v)
            self.invalid.zero_()
            # Recompute derived quantities after restoring q and v. Keep
            # the convergence flag on CUDA during reset as well as stepping.
            if self._reset_forward is None:
                with wp.ScopedCapture(device=self.device) as capture:
                    self.evaluate()
                self._reset_forward = capture.graph
            wp.capture_launch(self._reset_forward)
        self.steps = 0

    def check_step(self):
        d = self.data
        wp.launch(
            _guard,
            self.num_envs,
            inputs=[d.qpos, d.qvel, d.nacon, d.nefc, d.naconmax, d.njmax,
                    d.overflow, self.iteration_flags, self.invalid],
            device=self.device,
        )

    def step(self, enqueue, *, distinct_first=False):
        """Optionally capture initialization work separately from steady-state ticks."""
        first = distinct_first and self.steps == 0
        graph = self._first_graph if first else self.graph
        if graph is None:
            with wp.ScopedDevice(self.device):
                with wp.ScopedCapture(device=self.device) as capture:
                    enqueue()
                graph = capture.graph
                if first:
                    self._first_graph = graph
                else:
                    self.graph = graph
        wp.capture_launch(graph)
        self.steps += 1

    def observe(self, host):
        """Copy only the visible world's generalized coordinates at an observation boundary."""
        host.qpos[:] = self.data.qpos[:1].numpy()[0]
        host.qvel[:] = self.data.qvel[:1].numpy()[0]
        host.time = self.steps * self.dt

    def validate(self):
        self.solver.check_storage(self.data)
        flags = self.invalid.numpy()
        if flags.any():
            i = int(np.flatnonzero(flags)[0])
            reason = "rigid solver overflow or invalid acceleration" if flags[i] == 1 else "non-finite rigid state"
            raise RuntimeError(f"{reason} in world {i}")
