"""Axial resistance for guided, pre-started nails in independent CUDA worlds."""

import numpy as np
import warp as wp

F = wp.float64


@wp.func
def resistance(entry: float, gradient: float, advance: float):
    return entry + gradient * wp.max(advance, 0.0)


@wp.struct
class AxialState:
    entry: wp.array(dtype=float)
    gradient: wp.array(dtype=float)
    previous: wp.array(dtype=float)
    work: wp.array(dtype=F)
    invalid: wp.array(dtype=int)
    ticks: wp.array(dtype=int)
    interval: int
    position: int
    dof: int


@wp.kernel(enable_backward=False)
def _prepare(state: AxialState, q: wp.array2d(dtype=float), friction: wp.array2d(dtype=float)):
    e = wp.tid()
    x = q[e, state.position]
    state.previous[e] = x
    if state.ticks[e] % state.interval == 0:
        friction[e, state.dof] = resistance(state.entry[e], state.gradient[e], x)


@wp.kernel(enable_backward=False)
def _account(
    state: AxialState, q: wp.array2d(dtype=float), address: wp.array2d(dtype=int),
    force: wp.array2d(dtype=float), active: wp.array(dtype=int),
):
    e = wp.tid()
    row = address[e, state.dof]
    if row < 0 or row >= active[e] or row >= force.shape[1]:
        state.invalid[e] = 1
    else:
        # The friction limit is generally not the resolved resistance.
        dx = F(q[e, state.position]) - F(state.previous[e])
        state.work[e] -= F(force[e, row]) * dx
    state.ticks[e] += 1


class NailBatch:
    """Update one slide DOF per world before Newton steps and read its dry-friction work."""

    def __init__(self, rigid, entry, gradient, *, position, dof, interval=1):
        self.rigid = rigid
        n = rigid.num_envs
        if rigid.model.dof_frictionloss.shape[0] != n:
            raise ValueError("allocate dof_frictionloss separately for every world")
        if not 0 <= dof < rigid.data.qvel.shape[1] or not 0 <= position < rigid.data.qpos.shape[1]:
            raise ValueError("nail position or velocity index out of bounds")
        if not isinstance(interval, int) or interval < 1:
            raise ValueError("the resistance update interval must be a positive integer")
        x = self.state = AxialState()
        x.interval, x.position, x.dof = interval, position, dof
        with wp.ScopedDevice(rigid.device):
            x.entry = wp.empty(n, dtype=float)
            x.gradient = wp.empty(n, dtype=float)
            x.previous = wp.zeros(n, dtype=float)
            x.work = wp.zeros(n, dtype=F)
            x.invalid = wp.zeros(n, dtype=int)
            x.ticks = wp.zeros(n, dtype=int)
        self.set_boards(entry, gradient)

    def set_boards(self, entry, gradient):
        """Set scalar or per-world forces [N] and slopes [N/m] at an episode boundary."""
        shape = (self.rigid.num_envs,)
        a, b = [np.broadcast_to(np.asarray(v, dtype=np.float32), shape).copy() for v in (entry, gradient)]
        if not np.isfinite(a).all() or not np.isfinite(b).all() or (a <= 0).any() or (b < 0).any():
            raise ValueError("wood resistance must be finite, positive and nondecreasing")
        self.state.entry.assign(a)
        self.state.gradient.assign(b)

    def reset(self):
        """Reset the full batch. Install initial bounds before Newton computes its warm start."""
        x = self.state
        r = self.rigid
        for a in (x.previous, x.work, x.invalid, x.ticks):
            a.zero_()
        wp.launch(_prepare, r.num_envs, inputs=[x, r.initial_q, r.model.dof_frictionloss],
                  device=r.device)
        r.reset()

    def prepare(self):
        """Run before each native contact solve, including the first one."""
        r = self.rigid
        wp.launch(_prepare, r.num_envs, inputs=[self.state, r.data.qpos, r.model.dof_frictionloss],
                  device=r.device)

    def account(self):
        """Run immediately after each native step, before the next solve."""
        r = self.rigid
        d = r.data
        wp.launch(_account, r.num_envs, inputs=[self.state, d.qpos, d.dof_frictionadr, d.efc.force, d.nefc],
                  device=r.device)

    def validate(self):
        bad = (self.state.invalid.numpy() != 0) | ~np.isfinite(self.state.work.numpy())
        if bad.any():
            raise RuntimeError(f"invalid nail friction row or work in world {np.flatnonzero(bad)[0]}")
