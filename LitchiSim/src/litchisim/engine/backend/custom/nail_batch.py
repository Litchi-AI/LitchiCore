"""Axial resistance for guided and free nails in independent CUDA worlds."""

from typing import Any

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


@wp.func
def bore_response(depth: float, previous: float, slip: float, in_bore: bool,
                  gradient: float, compression: float, hz: float):
    """Elastoplastic pre-slip and damping for a free nail in a moving board."""
    spring = float(0.0)
    force = float(0.0)
    limit = float(0.0)
    if in_bore and depth > 0.0:
        limit = resistance(0.0, gradient, depth)
        delta = depth - previous
        extension = slip + delta
        force = wp.clamp(30000.0*extension + 6.0*hz*delta, -limit, compression*limit)
        spring = wp.clamp(extension, -limit/30000.0, compression*limit/30000.0)
    return spring, force, limit


@wp.func
def apply_free_load(qfrc: wp.array2d(dtype=float), e: int, first: int, position: wp.vec3,
                    rotation: wp.mat33, point: wp.vec3, force: wp.vec3):
    # A free joint uses world translations and local angular velocities.
    torque = wp.transpose(rotation) @ wp.cross(point - position, force)
    for j in range(3):
        qfrc[e, first+j] = force[j]
        qfrc[e, first+3+j] = torque[j]


@wp.struct
class Bore:
    board: int
    nail: int
    q_board: int
    q_nail: int
    centre: wp.vec3
    half_width: float
    hz: float
    compression: float
    gradient: wp.array(dtype=float)
    memory: wp.array(dtype=wp.vec2)
    local: wp.array(dtype=wp.vec3)
    reaction: wp.array(dtype=wp.vec2)


@wp.kernel(enable_backward=False)
def apply_bore(b: Bore, pos: wp.array2d(dtype=wp.vec3), mat: wp.array2d(dtype=wp.mat33),
               qfrc: wp.array2d(dtype=float)):
    e = wp.tid()
    block = pos[e, b.board]
    tip = pos[e, b.nail]
    rot = mat[e, b.board]
    local = wp.transpose(rot) @ (tip - block) - b.centre
    inside = -local[2]
    active = wp.abs(local[0]) < b.half_width and wp.abs(local[1]) < b.half_width
    old = b.memory[e]
    slip, force, limit = bore_response(inside, old[1], old[0], active,
                                       b.gradient[e], b.compression, b.hz)
    b.local[e] = local
    b.memory[e] = wp.vec2(slip, inside)
    b.reaction[e] = wp.vec2(force, limit)
    axis = wp.vec3(rot[0, 2], rot[1, 2], rot[2, 2])
    point = tip + axis * (0.5*inside)
    reaction = force * axis
    apply_free_load(qfrc, e, b.q_nail, tip, mat[e, b.nail], point, reaction)
    apply_free_load(qfrc, e, b.q_board, block, rot, point, -reaction)



@wp.kernel(enable_backward=False)
def _restore_rows(mask: wp.array(dtype=bool), source: wp.array(dtype=Any),
                  target: wp.array(dtype=Any), stride: int):
    i = wp.tid()
    if mask[i // stride]:
        target[i] = source[i]


class WorldReset:
    """Restore selected rows of integration and history buffers, all on their device."""

    def __init__(self, rigid, history=()):
        self.rigid = rigid
        d = rigid.data
        self.buffers = []
        # The nail models have no actuators or mocaps. Control and FK rebuild
        # the remaining derived data before the next native solve.
        for a in (d.qpos, d.qvel, d.qacc_warmstart, d.qacc, d.time, d.qfrc_applied,
                  d.qfrc_bias, d.xfrc_applied, d.overflow, rigid.invalid, *history):
            if a.shape[0] != rigid.num_envs or not a.is_contiguous:
                raise ValueError("expected a contiguous array with one row per world")
            target = a.flatten()
            self.buffers.append((wp.clone(target), target))

    def __call__(self, worlds):
        r = self.rigid
        if isinstance(worlds, wp.array):
            if worlds.device != r.device or worlds.dtype != wp.bool or worlds.shape != (r.num_envs,):
                raise ValueError("expected a boolean mask on the simulation device")
            mask = worlds
        else:
            ids = np.atleast_1d(worlds)
            if ids.dtype.kind not in "iu" or ids.ndim != 1 or (ids < 0).any() or (ids >= r.num_envs).any():
                raise ValueError("world indices must be integers in range")
            selected = np.zeros(r.num_envs, dtype=bool)
            selected[ids] = True
            mask = wp.array(selected, dtype=bool, device=r.device)
        for source, target in self.buffers:
            wp.launch(_restore_rows, target.size, inputs=[mask, source, target, target.size // r.num_envs],
                      device=r.device)
        return mask



@wp.kernel(enable_backward=False)
def _commands(enabled: wp.array(dtype=bool), command: wp.array2d(dtype=float),
              limits: wp.array(dtype=float), ticks: wp.array(dtype=int), interval: int,
              applied: wp.array2d(dtype=float), invalid: wp.array(dtype=int)):
    e, j = wp.tid()
    if enabled[e] and ticks[e] % interval == 0:
        u = command[e, j]
        if not wp.isfinite(u):
            invalid[e] = 2
            u = 0.0
        applied[e, j] = wp.clamp(u, -limits[j], limits[j])


class TorqueCommands:
    """Optional bounded policy torques. A disabled lane uses its demo controller."""

    def __init__(self, rigid, limits):
        self.rigid = rigid
        self.limits = wp.array(limits, dtype=float, device=rigid.device)
        self.enabled = wp.zeros(rigid.num_envs, dtype=bool, device=rigid.device)
        self.command = wp.zeros((rigid.num_envs, len(limits)), dtype=float, device=rigid.device)

    def apply(self, ticks, interval=1):
        r = self.rigid
        wp.launch(_commands, self.command.shape, device=r.device,
                  inputs=[self.enabled, self.command, self.limits, ticks, interval,
                          r.data.qfrc_applied, r.invalid])
