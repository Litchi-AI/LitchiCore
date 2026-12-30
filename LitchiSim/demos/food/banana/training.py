"""Device-only control of independent upright banana workcells.

The demo and this training preset share both solvers, the wrist IK, contact
acquisition, finite friction, slip and two-way force exchange. Only inputs
use a reference clock. Terminal conditions read the measured workcell.
"""

from contextlib import contextmanager
from typing import Any

import numpy as np
import torch
import warp as wp
import yaml

from .scene import ROOT, build


@wp.kernel
def _control(
    actions: wp.array2d[float], cursor: wp.array[float], motor_dt: float,
    limit: float, rate: wp.array[float], torque: wp.array2d[float],
    pressure: wp.array2d[float], requested: wp.array2d[int], invalid: wp.array[int],
):
    e = wp.tid()
    for j in range(6):
        if not wp.isfinite(actions[e, j]):
            invalid[e] = 1
            return
    # Vary travel along the IK input, including a complete stop. Slowing
    # the approach leaves more time to align and load the fingers.
    rate[e] = wp.min(2.0, 1.5 * (actions[e, 0] + 1.0))
    t = cursor[e] * motor_dt
    mode = int(2)
    if t < 0.67:
        mode = 0
    elif t < 0.98:
        mode = 1
    for j in range(2):
        requested[e, j] = mode
        pressure[e, j] = limit * (0.5 + 0.5 * actions[e, 4 + j])
    # Smooth the high authority joint torques at the shell command rate.
    # The original PD controller still adds bias and clamps every motor.
    torque[e, 29] = wp.lerp(torque[e, 29], 32.0 * actions[e, 1], 0.06)
    torque[e, 30] = wp.lerp(torque[e, 30], -80.0 * actions[e, 2], 0.06)
    torque[e, 32] = -torque[e, 30]
    torque[e, 35] = wp.lerp(torque[e, 35], 6.0 * actions[e, 3], 0.06)


@wp.kernel
def _skin(
    q: wp.array2d[wp.vec3], rest: wp.array[wp.vec3], lengths: wp.array[wp.vec3],
    tool: wp.array2d[wp.vec3], captured: wp.array2d[int], owner: wp.array2d[int],
    slip: wp.array2d[wp.vec3], bond: wp.array[wp.vec2], adhesion: wp.array2d[float],
    damage: wp.array2d[float], edge: wp.array[wp.vec3], summary: wp.array2d[float],
):
    e, i = wp.tid()
    point = q[e, i]
    pad = owner[e, i]
    if captured[e, i] == 1:
        wp.atomic_add(summary, e, pad, 1.0)
    if captured[e, i] != 0:
        wp.atomic_max(summary, e, 2 + pad, wp.length(slip[e, i]))
    # Subtract from a 1 m upper bound to use the same zero-initialized
    # scratch buffer for proximity maxima.
    for j in range(2):
        wp.atomic_max(summary, e, 4 + j, 1.0 - wp.length(point - tool[e, j]))
    if adhesion[e, i] >= 0.999999 and bond[i][0] > 0.0:
        wp.atomic_add(summary, e, 6, bond[i][0])
        if wp.length(point - rest[i]) > 0.008:
            wp.atomic_add(summary, e, 7, bond[i][0])
        if bond[i][1] > 0.0:
            wp.atomic_add(summary, e, 8, bond[i][1])
    face = i // 3
    j = i % 3
    side = q[e, 3 * face + (j + 1) % 3] - point
    wp.atomic_max(summary, e, 9, wp.length(side) / lengths[face][j])
    if i < edge.shape[0] and wp.min(damage[e, 2 * i], damage[e, 2 * i + 1]) >= 0.999999:
        wp.atomic_add(summary, e, 10, 1.0)
        # Body length, longitudinal length and longitudinal depth are
        # evaluated on the same rest edges as PedicelReading.
        wp.atomic_add(summary, e, 11, edge[i][0])
        wp.atomic_add(summary, e, 12, edge[i][1])
        wp.atomic_max(summary, e, 13, edge[i][2])


@wp.kernel
def _readout(
    tool: wp.array2d[wp.vec3], previous: wp.array2d[wp.vec3], frame: wp.mat33,
    reaction: wp.array2d[wp.vec3], pressure: wp.array2d[float], limit: float,
    q: wp.array2d[float], center: wp.vec3, stats: wp.array2d[float],
    normal: wp.array[float], support: wp.array2d[int], peak: wp.array2d[float],
    rate: wp.array[float], cursor: wp.array[float], samples: int,
    shell_error: wp.array2d[int], rigid_error: wp.array[int], cross: wp.array[int],
    invalid: wp.array[int], pad_error: wp.array[int], dt: float,
    skin: wp.array2d[float], obs: wp.array2d[float], potential: wp.array[float],
    reward: wp.array[float], success: wp.array[bool], failure: wp.array[bool],
):
    e = wp.tid()
    midpoint = frame * (0.5 * (tool[e, 0] + tool[e, 1]))
    offset = midpoint - wp.vec3(-0.0385, 0.0007, 0.083)
    span = frame * (tool[e, 1] - tool[e, 0])
    for k in range(3):
        obs[e, k] = offset[k] / 0.1
        obs[e, 3 + k] = span[k] / 0.02
        obs[e, 24 + k] = (q[e, 58 + k] - center[k]) * 1000.0
        obs[e, 27 + k] = q[e, 62 + k] * 20.0
    proximity = float(0.0)
    for j in range(2):
        velocity = frame * (tool[e, j] - previous[e, j]) / dt
        previous[e, j] = tool[e, j]
        load = frame * reaction[e, j]
        for k in range(3):
            obs[e, 6 + 3 * j + k] = velocity[k] / 0.2
            obs[e, 12 + 3 * j + k] = load[k]
        obs[e, 18 + j] = skin[e, j] / 16.0
        obs[e, 20 + j] = pressure[e, j] / limit
        obs[e, 22 + j] = skin[e, j + 2] / 0.006
        gap = wp.max(0.0, 1.0 - skin[e, j + 4] - 0.005325)
        obs[e, 42 + j] = gap / 0.02
        proximity += wp.exp(-gap / 0.006)
    digits = int(0)
    for j in range(support.shape[1]):
        digits += support[e, j]
    obs[e, 30] = normal[e] / 25.0
    obs[e, 31] = float(digits) / 5.0
    broken = skin[e, 10]
    reach = skin[e, 13]
    detached = skin[e, 6]
    lifted = skin[e, 7]
    distal = skin[e, 8]
    draw = stats[e, 5] - stats[e, 6]
    alignment = skin[e, 12] / wp.max(skin[e, 11], 1.0e-8)
    stretch = skin[e, 9]
    obs[e, 32] = broken / 32.0
    obs[e, 33] = reach / 0.1
    obs[e, 34] = detached
    obs[e, 35] = lifted
    obs[e, 36] = distal
    obs[e, 37] = draw / 0.1
    obs[e, 38] = alignment
    obs[e, 39] = stretch
    obs[e, 40] = rate[e] * 0.5
    obs[e, 41] = wp.min(1.0, cursor[e] / float(samples))

    # Physical progress only. Dropping the patch forfeits the held peel.
    pinch = wp.min(1.0, wp.min(skin[e, 0], skin[e, 1]) / 4.0)
    fraction = wp.min(1.0, lifted / 0.12)
    split = wp.min(1.0, reach / 0.075) * alignment
    peel = fraction * (1.0 + wp.min(1.0, draw / 0.12)) + 2.0 * split
    value = 0.25 * proximity + pinch * (0.75 + peel) - 50.0 * distal
    value -= 20.0 * wp.max(0.0, reach - 0.095)
    value -= 0.25 * wp.max(0.0, stretch - 1.5)
    value -= 0.15 * (obs[e, 22] + obs[e, 23])
    value -= 30.0 * stats[e, 3]
    lost = skin[e, 0] + skin[e, 1] == 0.0 and wp.length(offset) > 0.04
    bad = (shell_error[e, 0] != 0 or rigid_error[e] != 0 or cross[e] != 0
           or invalid[e] != 0 or pad_error[e] != 0 or stats[e, 3] > 0.005
           or stats[e, 4] > 0.08726646 or peak[e, 1] > 1.0 or distal > 0.015
           or stretch > 2.5 or reach > 0.095 or lost)
    for j in range(obs.shape[1]):
        if not wp.isfinite(obs[e, j]):
            bad = True
            obs[e, j] = 0.0
    if not wp.isfinite(value):
        bad = True
        value = 0.0
    failure[e] = bad
    success[e] = (not bad and pinch > 0.0 and digits >= 3 and stats[e, 0] >= 3.0
                  and alignment >= 0.85 and reach >= 0.055 and lifted >= 0.08 and draw >= 0.09)
    reward[e] = value - potential[e]
    potential[e] = value


@wp.kernel(module="unique", enable_backward=False)
def _restore(mask: wp.array[bool], initial: wp.array2d(dtype=Any), state: wp.array2d(dtype=Any)):
    e, j = wp.tid()
    if mask[e]:
        state[e, j] = initial[0, j]


class TrainingBatch:
    """A deterministic, selectively resettable CUDA batch. See the demo README."""

    action_dim = 6
    obs_dim = 44
    horizon = 200
    dt = 0.025

    def __init__(self, num_envs, device, seed=0):
        del seed  # The mounted workcell starts at a single matched pose.
        device = torch.device(device)
        if device.type != "cuda":
            raise ValueError("banana training requires a CUDA device")
        if type(num_envs) is not int or num_envs <= 0:
            raise ValueError("num_envs must be a positive integer")
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        self.device = device
        self.num_envs = n = num_envs
        self._dev = wp.get_device(str(device))
        cfg = yaml.safe_load((ROOT / "configs/banana.yaml").read_text())
        cfg["robot"].update(dynamic=True, motor_dt_s=1.0 / 960, motor_tolerance=1.0e-7,
                            reference_duration_s=cfg["robot"]["duration_s"], duration_s=self.horizon * self.dt)
        cfg["sim"].update(num_envs=n, device=str(device), coarsen_levels=2, substeps=7, iterations=10)
        self._repeat = round(self.dt / cfg["sim"]["dt"])
        with wp.ScopedDevice(self._dev):
            self._setup = build(cfg)
            self.scene = scene = self._setup.runtime_backend
            batch = scene.batch
            neck = scene.neck_reading
            long_body = neck.body & neck.longitudinal
            self._edges = wp.array(np.column_stack((
                neck.length * neck.body, neck.length * long_body, neck.depth * long_body,
            )), dtype=wp.vec3)
            area = scene.bond_area
            distal = area * scene.distal_corners
            self._bonds = wp.array(np.column_stack((area / area.sum(), distal / distal.sum())),
                                   dtype=wp.vec2)
            self._previous = wp.clone(batch.rows.tool)
            self._potential = wp.zeros(n, dtype=float)
            self._summary = wp.zeros((n, 14), dtype=float)
            self._obs = wp.zeros((n, self.obs_dim), dtype=float)
            self._reward = wp.zeros(n, dtype=float)
            self._success = wp.zeros(n, dtype=bool)
            self._failure = wp.zeros(n, dtype=bool)
            self._mask = wp.ones(n, dtype=bool)
            self._actions = wp.zeros((n, self.action_dim), dtype=float)
            self._sense()
            self._make_reset()
            self._results = tuple(wp.to_torch(x) for x in (self._reward, self._success, self._failure))
            self._observation = wp.to_torch(self._obs)
            caller = self._caller_stream()
            if caller is not None:
                caller.wait_stream(wp.get_stream(self._dev))

    def _make_reset(self):
        # Snapshot a single pristine row including derived body poses and
        # bias used before the next Newton step. Contact lists and grid
        # scratch are rebuilt by the solvers before they are read again.
        batch, robot = self.scene.batch, self.scene.robot
        rows, d = batch.rows, robot.rigid.data
        fields = [getattr(rows, name) for name in rows.fields]
        fields.extend((
            d.time, d.qpos, d.qvel, d.qacc, d.qacc_warmstart, d.qfrc_bias,
            d.ctrl, d.xfrc_applied, d.xpos, d.xquat, d.xmat, d.xipos, d.overflow,
            robot.rigid.invalid, robot.tick, robot.cursor, robot.rate, robot.action,
            robot.invalid, robot.peak, robot.reaction, robot.net, robot.cross,
            robot.support, robot.normal, robot.stats, batch.slip, batch.invalid,
            batch.pressure, batch.requested, self._previous, self._potential,
            self._obs, self._summary,
        ))
        self._states = []
        for field in fields:
            if field.size:
                row = field.reshape((self.num_envs, field.size // self.num_envs))
                self._states.append((wp.clone(row[:1]), row))
        with wp.ScopedCapture(device=self._dev) as capture:
            for initial, state in self._states:
                wp.launch(_restore, state.shape, inputs=[self._mask, initial, state])
        self._reset = capture.graph

    def _caller_stream(self):
        # Never register a temporary Warp wrapper for its own active
        # stream. Destroying that wrapper can unregister the stream before
        # the first Newton graph captures its temporary allocations.
        caller = torch.cuda.current_stream(self.device)
        if caller.cuda_stream != wp.get_stream(self._dev).cuda_stream:
            return wp.stream_from_torch(caller)
        return None

    @contextmanager
    def _simulation(self):
        # Both the Newton conditional graph and Warp's radix sort run
        # on Warp's stream. Order interop with the caller's Torch stream
        # using CUDA events, including for callers on a nondefault stream.
        with wp.ScopedDevice(self._dev):
            caller = self._caller_stream()
            if caller is None:
                yield
                return
            solver = wp.get_stream(self._dev)
            solver.wait_stream(caller)
            try:
                yield
            finally:
                caller.wait_stream(solver)

    def _check(self, tensor, dtype, shape):
        if (not isinstance(tensor, torch.Tensor) or tensor.dtype != dtype
                or tensor.device != self.device or tensor.shape != shape):
            raise ValueError(f"expected {dtype} tensor {shape} on {self.device}")

    def reset(self, mask=None):
        if mask is not None:
            self._check(mask, torch.bool, (self.num_envs,))
            mask = mask.contiguous()
        with self._simulation():
            if mask is None:
                self._mask.fill_(True)
            else:
                wp.copy(self._mask, wp.from_torch(mask))
            wp.capture_launch(self._reset)

    def nominal_actions(self):
        actions = torch.zeros((self.num_envs, self.action_dim), device=self.device, dtype=torch.float32)
        actions[:, 0] = 1.0
        actions[:, 4:] = 1.0
        return actions

    def observe(self):
        return self._observation.clone()

    def _sense(self):
        scene = self.scene
        batch, robot = scene.batch, scene.robot
        rows, shell = batch.rows, scene.solver
        self._summary.zero_()
        wp.launch(_skin, rows.q.shape, inputs=[
            rows.q, shell.rest, shell.lengths, rows.tool, rows.captured, rows.grip_owner,
            batch.slip, self._bonds, rows.interface_damage, rows.damage, self._edges, self._summary,
        ])
        wp.launch(_readout, self.num_envs, inputs=[
            rows.tool, self._previous, robot.frame, robot.reaction, rows.preload, shell.preload_n,
            robot.rigid.data.qpos, robot.center, robot.stats, robot.normal, robot.support,
            robot.peak, robot.rate, robot.cursor, len(robot.target), rows.error, robot.rigid.invalid,
            robot.cross, robot.invalid, batch.invalid, self.dt, self._summary, self._obs,
            self._potential, self._reward, self._success, self._failure,
        ])

    def step(self, actions):
        self._check(actions, torch.float32, (self.num_envs, self.action_dim))
        actions = actions.detach().clamp(-1.0, 1.0).contiguous()
        robot, batch = self.scene.robot, self.scene.batch
        with self._simulation():
            wp.copy(self._actions, wp.from_torch(actions))
            for _ in range(self._repeat):
                wp.launch(_control, self.num_envs, inputs=[
                    self._actions, robot.cursor, robot.rigid.dt, self.scene.solver.preload_n,
                    robot.rate, robot.action, batch.pressure, batch.requested, robot.invalid,
                ])
                robot.integrate()
                batch.solve(True, robot)
            self._sense()
        return tuple(x.clone() for x in self._results)

    def close(self):
        if self._setup is not None:
            self._setup.close()
            self._setup = self.scene = self._reset = None
            self._states.clear()
