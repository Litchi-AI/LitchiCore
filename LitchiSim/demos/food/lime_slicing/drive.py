"""Torque control, hand reference interpolation and contact load feedback."""

import mujoco as mj
import numpy as np
import warp as wp
from scipy.spatial.transform import Rotation

from litchisim.engine.backend.cuda_mj import CudaMjStep
from litchisim.engine.backend.custom import stock_contact as tissue
from litchisim.engine.backend.custom.stock_topology import SLOTS, Solid, relative
from litchisim.engine.robot import panda_grasp as hand
from litchisim.engine.robot.panda_pair import (
    guard_blade_contacts,
    monitor,
    move,
    servo,
    tick,
)

from . import contact as ct
from .arms import BOARD, CYCLE, PAD, PASSES, SECONDS, START, build, plan
from .fruit import FruitWorld
from .geometry import BLADE_LENGTH


def windows(time):
    """Observe stock position before approach and freeze tracking under load."""
    ref = np.full((len(time), 2), -1, dtype=np.int32)
    for stock, cuts in enumerate(PASSES):
        for j in range(len(cuts)):
            start = START[stock] + j * CYCLE
            ref[
                (time >= start - (0.55 if j == 0 else 0.26)) & (time < start + 0.12), 0
            ] = stock
        ref[(time >= START[stock] - 1.0) & (time < START[stock] - 0.31), 1] = stock
    return ref


@wp.kernel
def follow(
    step: wp.array(dtype=int),
    watch: wp.array2d(dtype=int),
    initial: wp.array(dtype=wp.vec3),
    b: Solid,
    force: wp.array2d(dtype=wp.spatial_vector),
    links: wp.array(dtype=int),
    flags: wp.array2d(dtype=int),
    diagnostic: wp.array2d(dtype=float),
    dt: float,
    shift: wp.array2d(dtype=wp.vec2),
    stop: wp.array(dtype=int),
    peak: wp.array2d(dtype=float),
):
    e = wp.tid()
    for a in range(2):
        node = watch[step[0], a]
        if node >= 0:
            i = (2 * e + node) * SLOTS
            p = b.pos[i] + relative(b, i, wp.vec3()) - initial[i]
            delta = (
                wp.vec2(wp.clamp(p[0], -0.008, 0.008), wp.clamp(p[1], -0.008, 0.008))
                - shift[e, a]
            )
            shift[e, a] += delta * wp.min(
                dt / 0.025, dt * 0.035 / wp.max(wp.length(delta), 1.0e-8)
            )
        load = wp.length(wp.spatial_top(force[e, links[a]]))
        peak[e, a] = wp.max(peak[e, a], load)
        if (
            load > 45.0
            or flags[2 * e + a, 1] != 0
            or diagnostic[e, 8] > 0.002
            or diagnostic[e, 7] != 0.0
        ):
            stop[e] = 1


@wp.kernel
def commands(
    i: wp.array(dtype=int),
    path: wp.array2d(dtype=float),
    override: wp.array2d(dtype=float),
    enabled: wp.array(dtype=int),
    limits: wp.array(dtype=wp.vec2),
    speeds: wp.array(dtype=float),
    dt: float,
    gain: wp.array2d(dtype=wp.vec2),
    shift: wp.array2d(dtype=wp.vec2),
    stop: wp.array(dtype=int),
    q: wp.array2d(dtype=float),
    action: wp.array2d(dtype=float),
):
    e, j = wp.tid()
    if stop[e] != 0:
        action[e, j] = q[e, j]
        action[e, j + 14] = 0.0
    elif enabled[e] == 0:
        action[e, j] = path[i[0], j] + wp.dot(gain[i[0], j], shift[e, j // 7])
        action[e, j + 14] = path[i[0], j + 14]
    else:
        v = wp.clamp(override[e, j], -1.0, 1.0) * speeds[j]
        p = action[e, j]
        angle = wp.clamp(p + v * dt, limits[j][0], limits[j][1])
        action[e, j] = angle
        action[e, j + 14] = (angle - p) / dt


@wp.kernel
def log_probe(
    step: wp.array[int],
    probe: wp.array2d(dtype=wp.spatial_vector),
    w: wp.array2d(dtype=wp.spatial_vector),
    links: wp.array[int],
    trace: wp.array2d(dtype=wp.spatial_vector),
):
    i = step[0]
    for k in range(3):
        trace[i, k] = probe[0, k]
    for j in range(2):
        trace[i, j + 3] = w[0, links[j]]


class Station:
    tool_count = 2
    patch = 0.0

    def __init__(
        self,
        seconds=SECONDS,
        hz=500,
        substeps=4,
        num_envs=1,
        dex=True,
        depth=0.0005,
        hold=0.0535,
        peel=0.022,
        yaw=0.0,
        tilt=0.0,
        shift=0.0,
        trace=False,
        **fruit,
    ):
        if not wp.get_device().is_cuda:
            raise ValueError("Lime slicing requires CUDA")
        if num_envs < 1 or hz <= 0 or substeps <= 0 or substeps % 2:
            raise ValueError("Positive world count, rate and even substeps required")
        if (
            not 0.04 <= seconds <= SECONDS
            or not np.isfinite([depth, hold, peel, yaw, tilt, shift]).all()
        ):
            raise ValueError(
                f"Use finite commands and a duration of 0.04 to {SECONDS} seconds"
            )
        self.worlds = num_envs
        self.dt, self.substeps = 1.0 / hz, substeps
        self.m, self.visuals, self.speeds = build(self.dt, dex=dex)
        x, gain = plan(self.m, hz, seconds, depth, hold, peel, yaw, tilt, shift)
        self._hardware(x, dex)
        self.g = FruitWorld(worlds=num_envs, **fruit)
        self._buffers(x, gain, windows(np.arange(len(x)) / hz), trace)

    def _hardware(self, x, dex, *, initialize=hand.initialize, names=None):
        num_envs = self.worlds
        self.targets = x
        self.host = d = mj.MjData(self.m)
        initialize(self.m, d, x[0, :14], dex)
        self.arm = CudaMjStep(
            self.m,
            d,
            device=str(wp.get_device()),
            num_envs=num_envs,
            contacts=128 if dex else 64,
            rows=432 if dex else 128,
        )
        self.board = self.m.geom("board").id
        self.edge = self.m.geom("edge_geom").id
        self.hand = (
            hand.Grasp(self.m, self.arm, (self.board, self.edge)) if dex else None
        )
        self.ids = [
            self.m.body(
                names[i] if names else (f"tool_body{i}" if dex else f"a{i}_panda_link8")
            ).id
            for i in range(2)
        ]
        self.classes = (
            self.hand.groups
            if dex
            else wp.zeros((self.m.ngeom, self.m.ngeom), dtype=int)
        )

    def _buffers(self, x, gain, watch, trace, *, sites=slice(None), pads=PAD):
        num_envs, d = self.worlds, self.host
        self.path = wp.array(self.targets, dtype=float)
        self.gain = wp.array(gain, dtype=wp.vec2)
        self.watch = wp.array(watch, dtype=int)
        self.shift = wp.zeros((num_envs, 2), dtype=wp.vec2)
        self.max_load = wp.zeros((num_envs, 2), dtype=float)
        self.stop = wp.zeros(num_envs, dtype=int)
        self.i = wp.zeros(1, dtype=int)
        self.peak = wp.zeros((num_envs, 5), dtype=float)
        self.action = wp.array(np.tile(self.targets[0], (num_envs, 1)), dtype=float)
        self.initial_action = wp.clone(self.action)
        self.override = wp.zeros((num_envs, 14), dtype=float)
        self.enabled = wp.zeros(num_envs, dtype=int)
        self.limits = wp.array(
            self.m.jnt_range[hand.JOINTS if self.hand else slice(None)], dtype=wp.vec2
        )
        self.speed_limit = wp.array(self.speeds, dtype=float)
        self.rods = wp.array(self.ids, dtype=int)
        self.initial = np.c_[
            d.site_xpos[sites],
            Rotation.from_matrix(d.site_xmat[sites].reshape(2, 3, 3)).as_quat(),
        ]
        start = np.tile(self.initial, (num_envs, 1))

        self.prev = wp.array(start, dtype=wp.transform)
        self.initial_pose = wp.clone(self.prev)
        self.old = wp.clone(self.prev)
        self.now = wp.clone(self.prev)
        self.offsets = wp.zeros(num_envs, dtype=wp.vec3)
        self.toolvel = wp.zeros(num_envs * 2, dtype=wp.spatial_vector)
        self.tmp = wp.zeros_like(self.toolvel)
        self.pad = wp.array(np.asarray(pads), dtype=wp.vec3)
        self.diag = wp.zeros((num_envs, 10), dtype=float)
        self.count = wp.zeros(1, dtype=int)
        self.trace = wp.zeros((len(x), 5), dtype=wp.spatial_vector) if trace else None

    def _follow(self, g, d):
        wp.launch(
            follow,
            self.worlds,
            [
                self.i,
                self.watch,
                g.p0,
                g.b,
                d.xfrc_applied,
                self.rods,
                g.v.flags,
                self.diag,
                self.dt,
                self.shift,
                self.stop,
                self.max_load,
            ],
        )

    def _move(self, d):
        self._move_tools(d.site_xpos, d.site_xmat)

    def _move_tools(self, pos, rot):
        wp.launch(
            move,
            self.worlds * 2,
            [
                pos,
                rot,
                self.prev,
                self.offsets,
                0.0,
                1.0,
                1.0 / self.dt,
                self.old,
                self.now,
                self.toolvel,
                self.tmp,
            ],
        )

    def _contact(self, g, d, n):
        wp.launch(
            ct.contacts,
            g.contacts,
            [
                g.v,
                g.b,
                self.now,
                self.toolvel,
                self.pad,
                wp.vec3(*BOARD),
                g.mu,
                g.young,
                1.0 / n,
                self.diag,
                g.rind,
                self.patch,
                g.contacts[1],
            ],
        )

    def enqueue(self):
        g, d = self.g, self.arm.data
        n = self.substeps
        self._follow(g, d)
        wp.launch(
            commands,
            (self.worlds, 14),
            inputs=[
                self.i,
                self.path,
                self.override,
                self.enabled,
                self.limits,
                self.speed_limit,
                self.dt,
                self.gain,
                self.shift,
                self.stop,
                self.hand.q if self.hand else d.qpos,
                self.action,
            ],
        )
        if self.hand is not None:
            self.hand.step(self.action)
        else:
            wp.launch(
                servo,
                (self.worlds, 14),
                inputs=[d.qpos, d.qvel, d.qfrc_bias, self.action, d.ctrl],
            )
        self.arm.integrate()
        if self.hand is not None:
            self.hand.observe()
        wp.launch(
            guard_blade_contacts,
            d.naconmax,
            [
                d.nacon,
                d.contact.worldid,
                d.contact.geom,
                d.contact.dist,
                self.classes,
                self.board,
                self.edge,
                self.diag,
                self.stop,
            ],
        )
        d.xfrc_applied.zero_()
        self._move(d)
        g.carve(self.old, self.now)
        for s in range(n):
            g.b.load.zero_()
            g.b.pressure.zero_()
            self._contact(g, d, n)
            wp.launch(
                tissue.blunt,
                (g.n, 128),
                [g.v, g.b, self.now, BLADE_LENGTH, g.young, 1.0 / n, self.diag],
            )
            wp.launch(
                tissue.integrate, g.n, [g.b, self.dt / n, g.young, g.density, self.diag]
            )
        wp.launch(
            ct.transfer,
            (self.worlds, self.tool_count),
            [g.v, self.now, self.rods, d.xipos, d.xfrc_applied],
        )
        if self.trace is not None:
            wp.launch(
                log_probe, 1, [self.i, g.v.probe, d.xfrc_applied, self.rods, self.trace]
            )
        g.relabel()
        wp.launch(tick, 1, inputs=[self.i])
        wp.launch(
            monitor,
            (self.worlds, 14),
            inputs=[
                self.hand.q if self.hand else d.qpos,
                self.hand.v if self.hand else d.qvel,
                self.hand.u if self.hand else d.ctrl,
                self.limits,
                self.speed_limit,
                self.peak,
                d.nacon,
                self.count,
                1,
            ],
        )
        self.arm.check_step()

    def step(self):
        if self.arm.steps >= len(self.targets):
            raise RuntimeError("Episode ended, call reset()")
        self.arm.step(self.enqueue)

    def reset(self):
        self.arm.reset()
        if self.hand is not None:
            self.hand.reset()
        for field in (
            self.diag,
            self.i,
            self.peak,
            self.shift,
            self.max_load,
            self.stop,
            self.override,
            self.enabled,
        ):
            field.zero_()
        wp.copy(self.prev, self.initial_pose)
        wp.copy(self.action, self.initial_action)
        self.g.reset()
        if self.trace is not None:
            self.trace.zero_()
