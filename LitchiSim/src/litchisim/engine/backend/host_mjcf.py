"""Bridge single-world, host-side controllers to Newton's CUDA solver.

Controllers edit MJCF coordinates, external loads and targets between ticks.
The solved contacts, sensor data and advanced coordinates are returned at
that boundary. Resident CUDA controllers use CudaMjStep instead.
"""

from weakref import WeakKeyDictionary

import mujoco as mj
import numpy as np
import warp as wp


class HostController:
    def __init__(self, model):
        from .cuda_mj import ImplicitData
        from .newton_mjcf import CompiledSolver, Feedback

        # Start from empty constraint storage. Controllers may have already
        # populated a different set of contacts during their FK pass.
        capacity = max(128, 2 * model.nv, 8 * model.nflexvert, model.nconmax)
        self.solver = CompiledSolver(
            model,
            ImplicitData(model),
            device="cuda:0",
            num_envs=1,
            contacts=capacity,
            rows=max(512, 6 * capacity, model.njmax),
        )
        with wp.ScopedDevice(self.solver.device):
            self.feedback = Feedback(self.solver)
        self.graphs = {}
        self.fields = []
        for name in (
            "qpos",
            "qvel",
            "act",
            "qacc_warmstart",
            "ctrl",
            "qfrc_applied",
            "xfrc_applied",
            "eq_active",
            "mocap_pos",
            "mocap_quat",
        ):
            dest = getattr(self.solver.mjw_data, name)
            if dest.size:
                self.fields.append((name, dest))
        self.parameters = []
        for name in (
            "dof_frictionloss",
            "dof_damping",
            "eq_data",
            "geom_friction",
            "flex_stiffness",
            "body_mass",
            "body_subtreemass",
            "body_invweight0",
            "dof_invweight0",
        ):
            dest = getattr(self.solver.mjw_model, name)
            if dest.size:
                self.parameters.append((name, dest, getattr(model, name).copy()))

    def run(self, data, nstep, *, evaluate=False, refresh=False):
        from .newton_mjcf import read_state

        solver = self.solver
        model = solver.mj_model
        dt = float(model.opt.timestep)
        time = float(data.time)
        with wp.ScopedDevice(solver.device):
            for name, dest in self.fields:
                dest.assign(getattr(data, name)[None])
            for name, dest, previous in self.parameters:
                value = getattr(model, name)
                if not np.array_equal(previous, value):
                    dest.assign(value if name == "flex_stiffness" else value[None])
                    previous[:] = value
            solver.mjw_data.time.fill_(time)
            key = (dt, evaluate, refresh)
            if key not in self.graphs:
                with wp.ScopedCapture(device=solver.device) as capture:
                    if evaluate:
                        solver.evaluate(dt)
                    else:
                        solver.advance(dt)
                        if refresh:
                            solver.evaluate(dt)
                self.graphs[key] = capture.graph
            for _ in range(nstep):
                wp.capture_launch(self.graphs[key])
            d = self.feedback.fetch()
            if d.nacon.numpy()[0] > d.naconmax or d.nefc.numpy()[0] > d.njmax:
                raise RuntimeError(
                    f"Newton MJCF capacity exceeded at {time:.6f}s "
                    f"(contacts {d.nacon.numpy()[0]}/{d.naconmax}, rows {d.nefc.numpy()[0]}/{d.njmax})"
                )
            solver.check_storage(d)
            read_state(solver, data, snapshot=d)
        # Preserve the timebase used to select controller phases.
        data.time = time if evaluate else time + nstep * dt
        if not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all():
            raise FloatingPointError("non-finite state from Newton MJCF step")


# A controller is tied to its state, not just the model. In particular, two
# trials can share geometry without sharing warm starts or device buffers.
_controllers = WeakKeyDictionary()


def _controller(model, data):
    if data.model is not model:
        raise ValueError("state belongs to a different model")
    if data not in _controllers:
        _controllers[data] = HostController(model)
    return _controllers[data]


def advance(model, data, nstep=1, *, refresh=False):
    """Advance Newton and optionally observe solved loads at the new pose."""
    _controller(model, data).run(data, nstep, refresh=refresh)


def evaluate(model, data):
    """Sample a solved contact manifold at the current pose."""
    _controller(model, data).run(data, 1, evaluate=True)


def kinematics(model, data):
    """Refresh Cartesian data, Jacobians and bias terms without a dynamics solve."""
    mj.mj_fwdPosition(model, data)
    # The new constraint rows have no solved forces yet. MJWarp uploads this buffer.
    data.efc_force.fill(0.0)
    mj.mj_sensorPos(model, data)
    mj.mj_fwdVelocity(model, data)
    mj.mj_sensorVel(model, data)


def contact_force(model, data, index, result):
    """Decode an existing constraint wrench. This never computes a new solve."""
    mj.mj_contactForce(model, data, index, result)


def bind_contact_filter(model, data, callback):
    """Install a device contact material law before the first graph capture."""
    controller = _controller(model, data)
    if controller.graphs:
        raise RuntimeError("contact filters must be bound before stepping")
    controller.solver.mjw_model.callback.contactfilter = callback
