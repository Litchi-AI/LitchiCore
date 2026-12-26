"""Batched motors, contact transducers and measured task state on CUDA."""

import mujoco as mj
import numpy as np
import warp as wp

from litchisim.engine.backend import host_mjcf as mjcf
from litchisim.engine.backend.cuda_mj import CudaMjStep
from litchisim.engine.robot import panda_grasp as hand
from litchisim.engine.robot.panda_pair import tick

from .bench import build
from .motion import DRIVES, plan, poses


def pairs(m, tv):
    table = np.zeros((m.ngeom, m.ngeom), np.int32)

    def mark(a, b, k):
        i, j = m.geom(a).id, m.geom(b).id
        table[i, j] = table[j, i] = k

    for i in range(4):
        mark("roller", f"eye{i}", 1)
    if tv:
        mark("mat", "display", 2)
        for k in range(2):
            mark("bit", f"bed{k}", 7 + k)
            for b in range(2):
                mark("bit", f"slot{k}_{b}", 9 + k)
    else:
        for i in range(4):
            mark(f"tip{i % 2}", f"pad{i}", 3 + i)
    grasp = hand.classify(m)
    table[grasp > 0] = 10 + grasp[grasp > 0]
    return table


@wp.kernel
def command(
    index: wp.array[int],
    path: wp.array2d[float],
    schedule: wp.array[float],
    q: wp.array2d[float],
    v: wp.array2d[float],
    speed: wp.array[float],
    limits: wp.array[wp.vec2],
    mode: wp.array[int],
    user: wp.array2d[float],
    stop: wp.array[int],
    dt: float,
    target: wp.array2d[float],
    u: wp.array2d[float],
):
    e, j = wp.tid()
    k = index[0]
    if stop[e] != 0:
        target[e, j] = q[e, j // 7 * 27 + j % 7]
        target[e, 14 + j] = 0.0
    elif mode[e] == 0:
        target[e, j] = path[k, j]
        target[e, 14 + j] = path[k, j + 14]
    else:
        p = target[e, j]
        angle = wp.clamp(
            p + dt * speed[j] * wp.clamp(user[e, j], -1.0, 1.0),
            limits[j][0],
            limits[j][1],
        )
        target[e, j] = angle
        target[e, 14 + j] = (angle - p) / dt
    if j == 0 and u.shape[1] > 54:
        requested = schedule[k]
        if mode[e] != 0:
            requested = wp.clamp(user[e, 14], -1.0, 1.0) * 14.0
        # Bit velocity control only. Index the free spindle for the next
        # straight slot after release, using its own encoder.
        if wp.abs(requested) < 0.001 and q[e, 68] < 0.0004:
            requested = -22.0 * (q[e, 69] - wp.round(q[e, 69] / wp.pi) * wp.pi)
        u[e, 54] = wp.where(
            stop[e] == 0, wp.clamp(0.003 * (requested - v[e, 67]), -0.043, 0.043), 0.0
        )


@wp.kernel
def contacts(
    n: wp.array[int],
    types: wp.array2d[int],
    world: wp.array[int],
    geom: wp.array[wp.vec2i],
    dist: wp.array[float],
    force: wp.array[wp.spatial_vector],
    load: wp.array2d[float],
    peak: wp.array2d[float],
    bad: wp.array[wp.vec2i],
):
    i = wp.tid()
    if i >= n[0] or dist[i] >= 0.0:
        return
    e = world[i]
    a, b = geom[i][0], geom[i][1]
    k = types[a, b]
    f = wp.length(wp.spatial_top(force[i]))
    wp.atomic_add(load, e, k, f)
    wp.atomic_max(peak, e, 3, -dist[i])
    if k == 0 and f > 0.1:
        bad[e] = geom[i]


@wp.kernel
def check(
    q: wp.array2d[float],
    v: wp.array2d[float],
    u: wp.array2d[float],
    speed: wp.array[float],
    limits: wp.array[wp.vec2],
    peak: wp.array2d[float],
    load: wp.array2d[float],
    stop: wp.array[int],
):
    e, j = wp.tid()
    if j < 14:
        l = j // 7 * 27 + j % 7
        wp.atomic_max(peak, e, 0, wp.abs(v[e, l]) / speed[j])
        wp.atomic_max(
            peak, e, 1, wp.max(limits[j][0] - q[e, l], q[e, l] - limits[j][1])
        )
        wp.atomic_max(peak, e, 2, wp.abs(u[e, l]) / wp.where(j % 7 < 4, 87.0, 12.0))
    if j < 15:
        wp.atomic_max(peak, e, 4 + j, load[e, j])
        if load[e, j] > 200.0 or (j == 0 and load[e, j] > 20.0):
            wp.atomic_max(stop, e, 1)
    if not wp.isfinite(q[e, j]) or not wp.isfinite(v[e, j]):
        wp.atomic_max(stop, e, 2)


@wp.kernel
def sense(
    dt: float,
    tv: int,
    load: wp.array2d[float],
    q: wp.array2d[float],
    meter: wp.array2d[float],
    history: wp.array2d[float],
    stop: wp.array[int],
):
    e = wp.tid()
    # Finger load alone cannot pass a test. Require simultaneous physical
    # contact at both ends of a conducting path. Keep the open-circuit
    # capacitor voltage when reconnecting the same meter to a new net.
    if tv == 0:
        fb = wp.min(load[e, 3], load[e, 4])
        rb = wp.min(load[e, 5], load[e, 6])
        for j in range(3, 7):
            if load[e, j] > 7.0:
                wp.atomic_max(stop, e, 3)
        edge = wp.where(fb > 0.12, 0, wp.where(rb > 0.12, 1, -1))
        cond = 0.0
        if edge >= 0:
            f0 = load[e, 3 + edge * 2]
            f1 = load[e, 4 + edge * 2]
            # Parallel resistor pairs, series constriction resistance at
            # each tip, 1 V source, 1 kOhm ballast and 33 uF sample capacitor.
            branch = wp.where(
                edge == 0, 330.0 * 680.0 / 1010.0, 1500.0 * 3300.0 / 4800.0
            )
            rc = 0.15 * (1.0 / wp.sqrt(f0) + 1.0 / wp.sqrt(f1))
            cond = 1.0 / (branch + rc)
        gain = 0.001 + cond
        steady = 0.001 / gain
        voltage = steady + (meter[e, 0] - steady) * wp.exp(-dt * gain / 0.000033)
        meter[e, 0] = voltage
        meter[e, 1] = wp.where(
            edge >= 0, 1000.0 * voltage / wp.max(1.0 - voltage, 1.0e-6), -1.0
        )
        for j in range(2):
            duration = wp.where(j == edge, meter[e, j + 2] + dt, 0.0)
            meter[e, j + 2] = duration
            history[e, j] = wp.max(history[e, j], duration)
            if duration > 0.18:
                history[e, 2 + j] = meter[e, 1]
    else:
        for j in range(2):
            if load[e, j + 7] > 0.2 and load[e, j + 9] > 0.2:
                history[e, j] += dt
            # Greatest feed achieved with torque transmitted through a slot.
            if load[e, j + 9] > 0.2 and q[e, 68] > 0.0004:
                history[e, j + 2] = wp.max(history[e, j + 2], -q[e, 71 + 2 * j])
        if load[e, 2] > 0.2:
            history[e, 4] += dt
    if load[e, 1] > 0.2:
        history[e, 5] += dt


class Station:
    def __init__(self, tv, num_envs=1, hz=1000, motor=1.0, **params):
        if not wp.get_device().is_cuda:
            raise ValueError("Choose an indexed CUDA device")
        self.tv = tv
        self.worlds = W = num_envs
        self.dt = dt = 1.0 / hz
        m, self.visual, speeds, rotations = build(tv, dt)
        self.m = m
        x = plan(m, rotations, tv, hz, **params)
        self.length = len(x)
        d = mj.MjData(m)
        d.qpos[hand.JOINTS] = x[0, :14]
        hand.set_grip(d.qpos)
        for a in range(2):
            d.qpos[54 + (7 if tv else 8) * a : 57 + (7 if tv else 8) * a] = poses(
                tv, 0.0, **params
            )[0][a]
        if tv:
            d.qpos[70] = -np.pi / 2
        mjcf.kinematics(m, d)
        self.sim = CudaMjStep(
            m, d, device=str(wp.get_device()), num_envs=W, contacts=132, rows=432
        )
        self.d = self.sim.data
        self.path = wp.array(x, dtype=float)
        self.types = wp.array(pairs(m, tv), dtype=int)
        self.limits = wp.array(m.jnt_range[hand.JOINTS], dtype=wp.vec2)
        self.speed = wp.array(speeds, dtype=float)
        rpm = np.zeros(len(x))
        for a, b in DRIVES:
            rpm[round(a * hz) : round(b * hz)] = -14.0 * motor
        self.schedule = wp.array(rpm, dtype=float)
        self.index = wp.zeros(1, dtype=int)
        self.target = wp.array(np.tile(x[0], (W, 1)), dtype=float)
        self.start = wp.clone(self.target)
        self.user = wp.zeros((W, 17), dtype=float)
        self.grip = wp.ones((W, 2), dtype=float)
        self.pose = wp.array(hand.finger_targets(m), dtype=float)
        self.trim = wp.zeros((W, 40), dtype=float)
        self.joint_range = wp.array(m.jnt_range[hand.DIGITS], dtype=wp.vec2)
        self.bounds = wp.array(m.actuator_ctrlrange, dtype=wp.vec2)
        self.meter = wp.zeros((W, 4), dtype=float)
        self.history = wp.zeros((W, 6), dtype=float)
        self.mode = wp.zeros(W, dtype=int)
        self.stop = wp.zeros(W, dtype=int)
        self.bad = wp.zeros(W, dtype=wp.vec2i)
        self.loads = wp.zeros((W, 15), dtype=float)
        self.peak = wp.zeros((W, 19), dtype=float)
        self.cid = wp.array(np.arange(self.d.naconmax, dtype=np.int32), dtype=int)
        self.force = wp.zeros(self.d.naconmax, dtype=wp.spatial_vector)

    def enqueue(self):
        d = self.d
        wp.launch(
            command,
            (self.worlds, 14),
            [
                self.index,
                self.path,
                self.schedule,
                d.qpos,
                d.qvel,
                self.speed,
                self.limits,
                self.mode,
                self.user,
                self.stop,
                self.dt,
                self.target,
                d.ctrl,
            ],
        )
        wp.launch(
            hand.actuate,
            (self.worlds, 54),
            [
                d.qpos,
                d.qvel,
                d.qfrc_bias,
                self.target,
                self.pose,
                self.grip,
                self.bounds,
                self.trim,
                self.joint_range,
                d.ctrl,
            ],
        )
        self.sim.integrate()
        self.loads.zero_()
        self.sim.contact_forces(self.cid, True, self.force)
        wp.launch(
            contacts,
            d.naconmax,
            [
                d.nacon,
                self.types,
                d.contact.worldid,
                d.contact.geom,
                d.contact.dist,
                self.force,
                self.loads,
                self.peak,
                self.bad,
            ],
        )
        wp.launch(
            check,
            (self.worlds, self.m.nv),
            [
                d.qpos,
                d.qvel,
                d.ctrl,
                self.speed,
                self.limits,
                self.peak,
                self.loads,
                self.stop,
            ],
        )
        wp.launch(
            sense,
            self.worlds,
            [
                self.dt,
                int(self.tv),
                self.loads,
                d.qpos,
                self.meter,
                self.history,
                self.stop,
            ],
        )
        wp.launch(tick, 1, [self.index])
        self.sim.check_step()

    def step(self):
        if self.sim.steps >= self.length:
            raise RuntimeError("Reset required")
        self.sim.step(self.enqueue)

    def reset(self):
        self.sim.reset()
        wp.copy(self.target, self.start)
        for buf in (
            self.index,
            self.stop,
            self.peak,
            self.bad,
            self.loads,
            self.user,
            self.mode,
            self.history,
            self.meter,
            self.trim,
        ):
            buf.zero_()
        self.grip.fill_(1.0)
