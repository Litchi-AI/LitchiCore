"""Synchronized GPU rollouts with a reusable full-resolution Newton contact workspace."""

from copy import deepcopy

import warp as wp

from .scene import build


@wp.struct
class _Fields:
    q: wp.array(dtype=wp.vec3)
    v: wp.array(dtype=wp.vec3)
    mass: wp.array(dtype=float)
    inverse: wp.array(dtype=float)
    emitted: wp.array(dtype=int)
    released: wp.array(dtype=int)
    errors: wp.array(dtype=int)
    delay: wp.array(dtype=wp.float64)
    separation: wp.array(dtype=float)
    stats: wp.array2d(dtype=float)
    offset: wp.array(dtype=float)
    peak: wp.array(dtype=float)
    demand: wp.array(dtype=float)


@wp.kernel(enable_backward=False)
def _move(src: _Fields, dst: _Fields, start: int, dest: int, stride: int):
    world, i = wp.tid()
    a = start + world
    b = dest + world
    j = a * stride + i
    k = b * stride + i
    dst.q[k] = src.q[j]
    dst.v[k] = src.v[j]
    dst.mass[k] = src.mass[j]
    dst.inverse[k] = src.inverse[j]
    if i == 0:
        dst.emitted[b] = src.emitted[a]
        dst.released[b] = src.released[a]
        dst.errors[b] = src.errors[a]
        dst.delay[b] = src.delay[a]
        dst.separation[b] = src.separation[a]
        dst.offset[b] = src.offset[a]
        dst.peak[b] = src.peak[a]
        dst.demand[b] = src.demand[a]
        for col in range(6):
            dst.stats[b, col] = src.stats[a, col]


class StreamingTea:
    """Store every live sheet and leaf on the GPU and reuse contact buffers across groups.

    All worlds share a clock and the same arm motion. They can differ in leaf
    launch speed and jaw load. Reset starts a new synchronized trajectory.
    """

    def __init__(self, cfg, *, width=16):
        cfg = deepcopy(cfg)
        n = cfg["sim"]["num_envs"]
        if type(n) is not int or n < 1 or type(width) is not int or width < 1:
            raise ValueError("expected positive integer world count and width")
        self.n, self.width = n, min(n, width)
        if n % self.width:
            raise ValueError("group width must divide the number of worlds")
        cfg["sim"]["num_envs"] = self.width
        self.setup = build(cfg)
        self.task = t = self.setup.runtime_backend
        self.device = t.model.device
        self.dt, self.stride = t.dt, t.stride
        self._previous_bodies = wp.empty_like(t.solver.body_q_prev)
        self.steps = round(self.setup.duration / self.dt)
        p = t.gpu.p
        local = self._local = _Fields()
        local.q, local.v = t.state_0.particle_q, t.state_0.particle_qd
        local.mass, local.inverse = p.mass, p.inverse
        local.peak, local.demand = t.grip.peak, t.grip.demand
        for name in ("emitted", "released", "errors", "delay", "separation", "stats", "offset"):
            setattr(local, name, getattr(p, name))
        state = self.state = _Fields()
        with wp.ScopedDevice(self.device):
            for name in ("q", "v", "mass", "inverse", "peak", "demand", "emitted",
                         "released", "errors", "delay", "separation", "stats", "offset"):
                a = getattr(local, name)
                shape = (a.shape[0] // self.width * n, *a.shape[1:])
                setattr(state, name, wp.empty(shape, dtype=a.dtype))
            self.reset()

    def _move(self, src, dst, start, dest):
        wp.launch(_move, (self.width, self.stride), device=self.device,
                  inputs=[src, dst, start, dest, self.stride])

    def reset(self):
        self.k = 0
        self.task.reset()
        self._local.offset.zero_()
        for start in range(0, self.n, self.width):
            self._move(self._local, self.state, 0, start)

    def step(self, grip_normal_n=None):
        if self.k >= self.steps:
            raise RuntimeError("end of tea controls")
        if grip_normal_n is not None and (
            not isinstance(grip_normal_n, wp.array) or grip_normal_n.shape != (self.n,)
            or grip_normal_n.dtype != wp.float32 or grip_normal_n.device != self.device
        ):
            raise ValueError(f"expected {self.n} float32 grip forces on {self.device}")
        t = self.task
        # Newton computes friction and damping from finite differences of
        # boundary transforms. Each group advances body_q_prev in place.
        # All groups follow one motion clock, so save the incoming poses
        # once. The first step after reset already rebases at pose zero.
        history = t.solver.body_q_prev
        if self.k and self.n > self.width:
            wp.copy(self._previous_bodies, history)
        for start in range(0, self.n, self.width):
            if self.k and start:
                wp.copy(history, self._previous_bodies)
            self._move(self.state, self._local, start, 0)
            wp.copy(t.state_1.particle_q, self._local.q)
            wp.copy(t.state_1.particle_qd, self._local.v)
            t.gpu.k, t.time = self.k, self.k * self.dt
            inputs = {} if grip_normal_n is None else {"grip_normal_n": grip_normal_n[start:start+self.width]}
            t.step(t.time, inputs)
            self._move(self._local, self.state, 0, start)
        self.k += 1

    def verify(self):
        t, s = self.task, self.state
        rows = tuple(buf.numpy() for buf in (s.emitted, s.delay, s.separation, s.stats, s.errors, s.released))
        return t.verify_batch(rows, s.q.numpy().reshape(self.n, self.stride, 3))

    def close(self):
        self.setup.close()
