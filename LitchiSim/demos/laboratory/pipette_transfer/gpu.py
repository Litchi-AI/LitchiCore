"""GPU coupling of measured or prescribed tools, two reservoirs and Newton particle flight."""

from __future__ import annotations

import math

import numpy as np
import warp as wp
from litchisim.engine.backend.custom.capillary_batch import (
    CapillarySpec,
    CapillaryState,
    advance,
    can_detach,
    make_capillary,
)
from litchisim.engine.backend.custom.device import cuda_device

from .geometry import FLASK_PROFILE, reservoir_volume

F = wp.float64


@wp.struct
class _Setup:
    source: wp.vec3d
    receiver: wp.vec3d
    initial_source: F
    initial_receiver: F
    other: wp.array(dtype=F)
    dt: F
    offset: F
    neck_limit: F
    heights: wp.array(dtype=F)
    radii: wp.array(dtype=F)
    volumes: wp.array(dtype=F)
    tips: wp.array(dtype=wp.vec3d)
    commands: wp.array(dtype=F)
    live: int


@wp.struct
class _Record:
    source: F
    receiver: F
    received: F
    spilled: F
    balance: F
    worst: F
    gap: F
    emitted: int
    tick: int
    invalid: int


@wp.func
def _level(p: _Setup, volume: F):
    # Invert the same conical frustum volume as geometry.profile_volume.
    i = wp.clamp(wp.lower_bound(p.volumes, volume), 1, p.volumes.shape[0] - 1)
    base = p.heights[i - 1]
    radius = p.radii[i - 1]
    slope = (p.radii[i] - radius) / (p.heights[i] - base)
    v = (volume - p.volumes[i - 1]) / F(3.141592653589793)
    if slope == F(0.0):
        return base + v / (radius * radius)
    r = wp.pow(radius * radius * radius + F(3.0) * slope * v, F(1.0) / F(3.0))
    return base + (r - radius) / slope


@wp.func
def _radius(p: _Setup, z: F):
    i = wp.clamp(wp.lower_bound(p.heights, z), 1, p.heights.shape[0] - 1)
    u = (z - p.heights[i - 1]) / (p.heights[i] - p.heights[i - 1])
    return p.radii[i - 1] + u * (p.radii[i] - p.radii[i - 1])


@wp.func
def _distance(point: wp.vec3d, center: wp.vec3d):
    return wp.length(wp.vec2d(point[0] - center[0], point[1] - center[1]))


@wp.kernel
def _pump(
    p: _Setup,
    model: CapillarySpec,
    states: wp.array(dtype=CapillaryState),
    records: wp.array(dtype=_Record),
    scale: wp.array(dtype=F),
    released: wp.array2d(dtype=int),
    q: wp.array(dtype=wp.vec3),
    v: wp.array(dtype=wp.vec3),
):
    e = wp.tid()
    a = records[e]
    a.tick += 1
    t = a.tick
    # Live droppers keep only their own previous and current measured tips.
    k = wp.where(p.live == 1, 2 * e + 1, t)
    tip = p.tips[k]
    height = _level(p, a.source)
    z = tip[2] - p.source[2]
    immersed = _distance(tip, p.source) < F(0.008) and F(0.0) < z and z < height
    depth = wp.where(immersed, height - z, F(0.0))
    compression = scale[e] * p.commands[wp.where(p.live == 1, e, t)]
    if compression < F(0.0) or compression > F(1.0) or not wp.isfinite(compression):
        a.invalid = 1
    state = advance(model, states[e], compression, immersed, depth, a.source)
    if immersed:
        a.source -= state.change
    while can_detach(model, state):
        if a.emitted >= released.shape[1]:
            a.invalid = 2
            break
        i = e * released.shape[1] + a.emitted
        q[i] = wp.vec3(tip - wp.vec3d(F(0.0), F(0.0), p.offset))
        v[i] = wp.vec3((tip - p.tips[k - 1]) / p.dt)
        released[e, a.emitted] = t
        a.emitted += 1
        state.pendant -= model.drop
    states[e] = state
    records[e] = a


@wp.kernel
def _collect(
    p: _Setup,
    model: CapillarySpec,
    states: wp.array(dtype=CapillaryState),
    records: wp.array(dtype=_Record),
    released: wp.array2d(dtype=int),
    landed: wp.array2d(dtype=int),
    destinations: wp.array2d(dtype=int),
    prev: wp.array(dtype=wp.vec3),
    pos: wp.array(dtype=wp.vec3),
):
    e = wp.tid()
    a = records[e]
    s = states[e]
    airborne = F(0.0)
    tip = p.tips[wp.where(p.live == 1, 2 * e + 1, a.tick)]
    for j in range(a.emitted):
        if landed[e, j] != 0:
            continue
        i = e * released.shape[1] + j
        point = wp.vec3d(pos[i])
        previous = wp.vec3d(prev[i])
        if released[e, j] == a.tick:
            previous = tip - wp.vec3d(F(0.0), F(0.0), p.offset)
        for k in range(2):
            center = wp.where(k == 0, p.source, p.receiver)
            level = center[2] + _level(p, wp.where(k == 0, a.source, a.receiver + p.other[e]))
            if previous[2] >= level and level >= point[2]:
                u = (previous[2] - level) / wp.max(previous[2] - point[2], F(1.0e-12))
                crossing = previous + u * (point - previous)
                if _distance(crossing, center) < _radius(p, level - center[2]) - F(0.001):
                    if k == 0:
                        a.source += model.drop
                    else:
                        a.receiver += model.drop
                        a.received += model.drop
                    landed[e, j] = a.tick
                    destinations[e, j] = k + 1
                    break
        if landed[e, j] == 0:
            if point[2] < F(0.0):
                a.spilled += model.drop
                landed[e, j] = a.tick
            else:
                airborne += model.drop
    for k in range(2):
        center = wp.where(k == 0, p.source, p.receiver)
        z = tip[2] - center[2]
        distance = _distance(tip, center)
        if z > F(0.0) and z < p.heights[p.heights.shape[0] - 1] and distance < p.neck_limit:
            a.gap = wp.min(a.gap, _radius(p, z) - distance - F(0.0028))
    a.balance = (
        a.source
        + a.receiver
        + s.liquid
        + s.pendant
        + airborne
        + a.spilled
        - p.initial_source
        - p.initial_receiver
    )
    a.worst = wp.max(a.worst, wp.abs(a.balance))
    capacity = p.volumes[p.volumes.shape[0] - 1]
    if (
        not wp.isfinite(a.balance)
        or not wp.isfinite(s.pressure)
        or a.source < F(-1.0e-13)
        or a.receiver < F(0.0)
        or a.source > capacity
        or a.receiver > capacity
        or s.liquid < F(-1.0e-13)
        or s.pendant < F(-1.0e-13)
    ):
        a.invalid = 3
    records[e] = a


@wp.kernel(enable_backward=False)
def _reset_tools(
    mask: wp.array(dtype=bool), p: _Setup, tip: wp.vec3d,
    initial: CapillaryState, seed: _Record,
    states: wp.array(dtype=CapillaryState), records: wp.array(dtype=_Record),
):
    e = wp.tid()
    if mask[e]:
        states[e] = initial
        records[e] = seed
        p.tips[2 * e] = tip
        p.tips[2 * e + 1] = tip
        p.commands[e] = F(0.0)
        p.other[e] = F(0.0)


@wp.kernel(enable_backward=False)
def _reset_particles(
    mask: wp.array(dtype=bool), released: wp.array2d(dtype=int),
    landed: wp.array2d(dtype=int), destinations: wp.array2d(dtype=int),
    q0: wp.array(dtype=wp.vec3), v0: wp.array(dtype=wp.vec3),
    q1: wp.array(dtype=wp.vec3), v1: wp.array(dtype=wp.vec3),
):
    e, j = wp.tid()
    if mask[e]:
        i = e * released.shape[1] + j
        released[e, j] = 0
        landed[e, j] = 0
        destinations[e, j] = 0
        q0[i] = wp.vec3(0.0, 0.0, -5.0)
        q1[i] = q0[i]
        v0[i] = wp.vec3()
        v1[i] = wp.vec3()


class DropperRun:
    """Advance all liquid and Newton state on the selected GPU, including event capture."""

    def __init__(self, task, tips, commands=None, maximum=64):
        import newton
        from newton.solvers import SolverSemiImplicit

        sim = task.cfg["sim"]
        self.nworld = n = sim.get("num_envs", 1)
        if isinstance(n, bool) or not isinstance(n, int) or n < 1:
            raise ValueError("sim.num_envs must be positive")
        self.device = cuda_device(sim.get("device", "cuda:0"))
        self.maximum = maximum
        self.dt = task.dt
        self.steps = 0
        self.tips = tips
        self.commands = commands
        self.spec, self.initial = make_capillary(task.fluid, self.dt, self.device)
        volume = task.fluid.detachment_volume
        radius = (3 * volume / (4 * math.pi)) ** (1 / 3)
        self.setup = p = _Setup()
        p.initial_source = task.source
        p.initial_receiver = task.receiver
        p.source = wp.vec3d(*task.source_pos)
        p.receiver = wp.vec3d(*task.receiver_pos)
        p.offset = 1.6 * radius
        p.neck_limit = float(FLASK_PROFILE[:, 1].max()) + 0.003
        p.dt = self.dt
        p.live = int(commands is None)
        self.seed = _Record()
        self.seed.source = task.source
        self.seed.receiver = task.receiver
        self.seed.gap = 1.0e6
        with wp.ScopedDevice(self.device):
            p.other = wp.zeros(n, dtype=F)
            if commands is None:
                self.parked = wp.vec3d(*tips)
                p.tips = wp.full(2 * n, value=self.parked, dtype=wp.vec3d)
                p.commands = wp.zeros(n, dtype=F)
            else:
                p.tips = wp.array(tips, dtype=wp.vec3d)
                p.commands = wp.array(commands, dtype=F)
            p.heights = wp.array(FLASK_PROFILE[:, 0], dtype=F)
            p.radii = wp.array(FLASK_PROFILE[:, 1], dtype=F)
            p.volumes = wp.array([reservoir_volume(z) for z in FLASK_PROFILE[:, 0]], dtype=F)
            if max(task.source, task.receiver) > reservoir_volume(FLASK_PROFILE[-1, 0]):
                raise ValueError("flask capacity exceeded")
            self.states = wp.full(n, value=self.initial, dtype=CapillaryState)
            self.records = wp.full(n, value=self.seed, dtype=_Record)
            self.scale = wp.ones(n, dtype=F)
            self.released = wp.zeros((n, maximum), dtype=int)
            self.landed = wp.zeros_like(self.released)
            self.destinations = wp.zeros_like(self.released)
            count = n * maximum
            builder = newton.ModelBuilder()
            builder.add_particles(
                pos=[(0.0, 0.0, -5.0)] * count,
                vel=[(0.0, 0.0, 0.0)] * count,
                mass=[task.fluid.rho * volume] * count,
                radius=[radius] * count,
            )
            self.model = builder.finalize(device=self.device)
            # Independent ballistic drops never interact, even when many
            # worlds occupy the same coordinates in the particle buffer.
            self.model.particle_grid = None
            self.model.gravity.assign(np.asarray([[0.0, 0.0, -9.81]], np.float32))
            self.buffers = (self.model.state(), self.model.state())
            self.solver = SolverSemiImplicit(self.model)
        self.graphs = {}

    def _enqueue(self, k):
        a, b = self.buffers[k], self.buffers[1 - k]
        wp.launch(
            _pump,
            self.nworld,
            inputs=[
                self.setup,
                self.spec,
                self.states,
                self.records,
                self.scale,
                self.released,
                a.particle_q,
                a.particle_qd,
            ],
        )
        a.clear_forces()
        self.solver.step(a, b, None, None, self.dt)
        wp.launch(
            _collect,
            self.nworld,
            inputs=[
                self.setup,
                self.spec,
                self.states,
                self.records,
                self.released,
                self.landed,
                self.destinations,
                a.particle_q,
                b.particle_q,
            ],
        )

    def reset_live(self, mask):
        """Reset selected live tools in both ping-pong buffers without rewinding peers."""
        wp.launch(
            _reset_tools, self.nworld,
            inputs=[mask, self.setup, self.parked, self.initial, self.seed, self.states, self.records],
            device=self.device,
        )
        a, b = self.buffers
        wp.launch(
            _reset_particles, self.released.shape,
            inputs=[mask, self.released, self.landed, self.destinations,
                    a.particle_q, a.particle_qd, b.particle_q, b.particle_qd],
            device=self.device,
        )

    def step(self):
        if self.commands is not None and self.steps + 1 >= len(self.commands):
            raise RuntimeError("dropper reference exhausted")
        k = self.steps % 2
        if k not in self.graphs:
            with wp.ScopedDevice(self.device):
                if self.steps == 0:
                    self._enqueue(k)
                    self.steps += 1
                    return
                with wp.ScopedCapture(device=self.device) as cap:
                    self._enqueue(k)
                self.graphs[k] = cap.graph
        wp.capture_launch(self.graphs[k])
        self.steps += 1

    def reset(self):
        self.states.fill_(self.initial)
        self.records.fill_(self.seed)
        self.released.zero_()
        self.landed.zero_()
        self.destinations.zero_()
        for buf in self.buffers:
            wp.copy(buf.particle_q, self.model.particle_q)
            wp.copy(buf.particle_qd, self.model.particle_qd)
        self.steps = 0

    def read(self):
        record = self.records[:1].numpy()[0]
        state = self.states[:1].numpy()[0]
        q = self.buffers[self.steps % 2].particle_q[: self.maximum].numpy()
        return record, state, q

    def validate(self, limits, complete):
        a = self.records.numpy()
        s = self.states.numpy()
        if np.any(a["invalid"]):
            raise RuntimeError(
                f"invalid command, exhausted drop pool or invalid fluid state: {a['invalid'].max()}"
            )
        if np.max(a["worst"]) > limits["maximum_mass_balance_error_m3"] or np.min(a["gap"]) < 0.001:
            raise AssertionError("liquid balance or neck clearance failed")
        if complete and (
            np.min(s["peak"]) < limits["minimum_aspirated_m3"]
            or np.min(a["received"]) < limits["minimum_received_m3"]
            or np.min(a["emitted"]) < limits["minimum_drops"]
            or np.max(a["spilled"]) > 1.0e-12
        ):
            raise AssertionError("insufficient transfer or missed receiving flask")
