"""CUDA-resident shopping bags sharing one bounded Newton contact workspace."""

import math

import warp as wp

from .pattern import DURATION, FPS
from .physics import ShoppingBag


@wp.struct
class _Worlds:
    q: wp.array(dtype=wp.vec3)
    v: wp.array(dtype=wp.vec3)
    previous_v: wp.array(dtype=wp.vec3)
    flags: wp.array(dtype=int)
    jaw_v: wp.array(dtype=wp.vec3)
    drive: wp.array(dtype=wp.vec3)
    override: wp.array(dtype=int)
    clock: wp.array(dtype=float)
    command: wp.array(dtype=float)
    released: wp.array(dtype=int)
    demand: wp.array(dtype=float)
    peak: wp.array(dtype=float)


@wp.kernel(enable_backward=False)
def _reset(data: _Worlds, mask: wp.array(dtype=bool), stride: int, pins: int,
           rest: wp.array(dtype=wp.vec3), flags: wp.array(dtype=int), normal_n: float,
           failed: wp.array(dtype=int), ticks: wp.array(dtype=int)):
    e, j = wp.tid()
    if mask and not mask[e]:
        return
    i = e*stride + j
    data.q[i] = rest[j]
    data.v[i] = wp.vec3()
    data.previous_v[i] = wp.vec3()
    data.flags[i] = flags[j]
    if j < pins:
        data.jaw_v[e*pins+j] = wp.vec3()
    if j < 2:
        k = e*2+j
        data.drive[k] = wp.vec3()
        data.command[k] = normal_n
        data.released[k] = 0
        data.demand[k] = 0.
        data.peak[k] = 0.
    if j == 0:
        data.override[e] = 0
        data.clock[e] = 0.
        failed[e] = 0
        ticks[e] = 0


@wp.kernel(enable_backward=False)
def _transfer(src: _Worlds, dst: _Worlds, first: int, stride: int, pins: int,
              load: int, settle: int, failed: wp.array(dtype=int), ticks: wp.array(dtype=int)):
    lane, j = wp.tid()
    e = first + lane
    # A partial final group fills unused lanes with an independent copy
    # of its final world. Only real worlds can write back.
    a, b = lane, e
    if load != 0:
        a, b = wp.min(e, src.clock.shape[0] - 1), lane
    elif e >= dst.clock.shape[0]:
        return
    i, k = a*stride+j, b*stride+j
    dst.q[k] = src.q[i]
    dst.v[k] = src.v[i]
    dst.previous_v[k] = src.previous_v[i]
    dst.flags[k] = src.flags[i]
    if load == 0 and (not wp.isfinite(src.q[i]) or not wp.isfinite(src.v[i])
                      or not wp.isfinite(src.previous_v[i])):
        wp.atomic_or(failed, e, 1)
    if j < pins:
        dst.jaw_v[b*pins+j] = src.jaw_v[a*pins+j]
    if j < 2:
        u, v = 2*a+j, 2*b+j
        dst.drive[v] = src.drive[u]
        dst.command[v] = src.command[u]
        dst.released[v] = src.released[u]
        dst.demand[v] = src.demand[u]
        dst.peak[v] = src.peak[u]
        if load == 0 and (not wp.isfinite(src.demand[u]) or not wp.isfinite(src.peak[u])
                          or not wp.isfinite(src.command[u]) or not wp.isfinite(src.drive[u])):
            wp.atomic_or(failed, e, 2)
    if j == 0:
        dst.override[b] = src.override[a]
        # During physical preroll each new frame starts at track time zero.
        dst.clock[b] = 0. if settle != 0 else src.clock[a]
        if load == 0:
            ticks[e] += 1


@wp.kernel(enable_backward=False)
def _other_clocks(clock: wp.array(dtype=float), dt: float):
    # PinnedFilm._simulate advances clock[0] after every substep.
    i = wp.tid() + 1
    clock[i] += dt


class _Workspace(ShoppingBag):
    def after_solve(self, state):
        super().after_solve(state)
        if self.num_envs > 1:
            wp.launch(_other_clocks, self.num_envs - 1, device=self.device,
                      inputs=[self.clock, self.substep_dt])


class StreamingShoppingBags:
    """Advance full-resolution live worlds without a frame history.

    Batch controls and observations are flat, world-major Warp arrays. Each
    world has two handles, and one physical frame is 36 substeps by default.
    """

    def __init__(self, cfg, *, width=16):
        n = cfg["sim"].get("num_envs", 1)
        if any(type(x) is not int or x < 1 for x in (n, width)):
            raise ValueError("expected positive world and CUDA group sizes")
        duration = float(cfg["sim"].get("duration", DURATION))
        if not math.isfinite(duration) or not 2/FPS <= duration <= DURATION:
            raise ValueError("invalid shopping bag duration")
        self.frames = round(duration * FPS)
        self.width = w = min(width, n)
        self.num_envs = n
        local = {**cfg, "sim": {**cfg["sim"], "num_envs": w}}
        self.sim = sim = _Workspace(local, self.frames, record=False)
        self.device, self.stride = sim.device, sim.stride
        if self.stride * n >= 2**31:
            raise ValueError("persistent film positions exceed signed int32 indexing")
        self.pins = len(sim._follow_ids) // w
        self.preroll_frames = sim.spec.preroll_frames
        self.dt = sim.dt
        self._stage = stage = _Worlds()
        self.state = s = _Worlds()
        with wp.ScopedDevice(self.device):
            stage.q = sim.state[0].particle_q
            stage.v = sim.state[0].particle_qd
            stage.previous_v = sim.solver.particle_vel_prev
            stage.flags = sim.model.particle_flags
            stage.jaw_v = sim.jaw_v
            stage.drive = sim.drive
            stage.clock = sim.clock = wp.zeros(w, dtype=float)
            stage.override = sim.override = wp.zeros(w, dtype=int)
            stage.command = sim.grip.command
            stage.released = sim.grip.released
            stage.demand = sim.grip.demand
            stage.peak = sim.grip.peak
            for name in _Worlds.vars:
                array = getattr(stage, name)
                setattr(s, name, wp.empty(n * (len(array) // w), dtype=array.dtype))
            self.failed = wp.empty(n, dtype=int)
            self.ticks = wp.empty(n, dtype=int)
        self.reset()

    def reset(self, mask=None):
        """Restore the as-built placement, closed jaws and adaptive history.

        A bool mask selects worlds without reading them. Pooled contact
        overflow stays latched until a full reset.
        """
        if mask is not None:
            self._check(mask, wp.bool, self.num_envs)
        else:
            self.sim._usage.zero_()
        wp.launch(_reset, (self.num_envs, self.stride), device=self.device, inputs=[
            self.state, mask, self.stride, self.pins, self.sim.model.particle_q,
            self.sim.held_flags, self.sim.grip.default, self.failed, self.ticks])

    def _check(self, value, dtype, count):
        if (not isinstance(value, wp.array) or value.device != self.device or value.dtype != dtype
                or value.shape != (count,)):
            raise ValueError(f"expected {count} values of type {dtype} on {self.device}")

    def apply(self, *, grip_normal_n=None, jaw_velocity_m_s=None):
        """Latch device commands until replaced or the corresponding world resets."""
        if jaw_velocity_m_s is not None:
            self._check(jaw_velocity_m_s, wp.vec3, 2*self.num_envs)
        if grip_normal_n is not None:
            self._check(grip_normal_n, wp.float32, 2*self.num_envs)
            wp.copy(self.state.command, grip_normal_n)
        if jaw_velocity_m_s is not None:
            wp.copy(self.state.drive, jaw_velocity_m_s)
            self.state.override.fill_(1)

    def _advance_group(self, first, preroll):
        args = [first, self.stride, self.pins]
        tail = [self.failed, self.ticks]
        dim = (self.width, self.stride)
        wp.launch(_transfer, dim, device=self.device, inputs=[
            self.state, self._stage, *args, 1, 0, *tail])
        # The shared driver rebuilds the self-contact BVH before each frame.
        # Contacts and drag are recomputed. The second state is scratch.
        self.sim._advance()
        wp.launch(_transfer, dim, device=self.device, inputs=[
            self._stage, self.state, *args, 0, int(preroll), *tail])

    def step(self, *, preroll=False):
        """Advance all worlds by one physical frame on the current stream."""
        for first in range(0, self.num_envs, self.width):
            self._advance_group(first, preroll)

    def preroll_frame(self):
        self.step(preroll=True)

    def validate(self):
        """Explicit numerical and capacity checks, independent of task grading."""
        usage = self.sim.contact_peaks()
        bad = self.failed.numpy().nonzero()[0]
        if len(bad):
            raise RuntimeError(f"nonfinite state in {len(bad)} worlds, first {bad[0]}")
        return usage
