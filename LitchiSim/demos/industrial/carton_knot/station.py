"""Synchronous torque control, contact and exchange of fingertip wrenches."""

from pathlib import Path

import numpy as np
import warp as wp

from litchisim.engine.backend import host_mjcf as mjcf
from litchisim.engine.backend.cuda_mj import CudaMjStep, ImplicitData, reduction_levels
from litchisim.engine.robot import panda_grasp as hand
from litchisim.engine.robot.panda_pair import tick

from . import native
from .model import build
from .motion import HZ, aiming, contacts, path, plan, start


@wp.kernel
def control(
    index: wp.array[int],
    path: wp.array2d[float],
    q: wp.array2d[float],
    line: wp.array2d[wp.vec3],
    inverse: wp.array[wp.vec3],
    adjust: wp.array2d[float],
    goal: wp.vec3,
    turns: int,
    speed: wp.array[float],
    limits: wp.array[wp.vec2],
    user: wp.array2d[float],
    mode: wp.array[int],
    stop: wp.array[int],
    dt: float,
    ref: wp.array2d[float],
    grip: wp.array2d[float],
):
    e, i = wp.tid()
    k = index[0]
    if i < 14:
        if stop[e] != 0:
            ref[e, i] = q[e, i // 7 * 27 + i % 7]
            ref[e, i + 14] = 0.0
        elif mode[e] == 0:
            ref[e, i] = path[k, i]
            ref[e, i + 14] = path[k, i + 14]
            if i >= 7 and k < 400 + 8700 * turns:
                phase = (k - 400) % 8700
                if phase >= 4770 and phase < 7250:
                    if phase == 4770:
                        offset = line[e, 4] - goal + wp.vec3(0.0, 0.0, 0.0075)
                        if k >= 9100:
                            # With less friction the tip slides farther before
                            # the second pickup. Reacquire the same material
                            # point so both free tails can carry tension.
                            offset = line[e, 4] - goal + wp.vec3(-0.006, -0.005, 0.006)
                        reach = wp.where(k >= 9100, 0.125, 0.06)
                        offset = offset * wp.min(
                            1.0, reach / wp.max(wp.length(offset), 0.000001)
                        )
                        adjust[e, i - 7] = wp.dot(inverse[i - 7], offset)
                    u = wp.clamp(
                        wp.min(
                            float(phase - 4770) / 900.0, float(7250 - phase) / 1100.0
                        ),
                        0.0,
                        1.0,
                    )
                    du = wp.where(
                        phase < 5670,
                        1.0 / 0.90,
                        wp.where(phase < 6150, 0.0, -1.0 / 1.10),
                    )
                    ref[e, i] += adjust[e, i - 7] * u * u * (3.0 - 2.0 * u)
                    ref[e, i + 14] += adjust[e, i - 7] * 6.0 * u * (1.0 - u) * du
        else:
            prev = ref[e, i]
            pos = wp.clamp(
                prev + dt * speed[i] * wp.clamp(user[e, i], -1.0, 1.0),
                limits[i][0],
                limits[i][1],
            )
            ref[e, i] = pos
            ref[e, i + 14] = (pos - prev) / dt
    elif stop[e] == 0:
        x = wp.where(mode[e] != 0, user[e, i], path[k, 14 + i])
        grip[e, i - 14] = wp.clamp(x, 0.0, 1.0)


@wp.kernel
def contact(
    n: wp.array[int],
    world: wp.array[int],
    pair: wp.array[wp.vec2i],
    dist: wp.array[float],
    force: wp.array[wp.spatial_vector],
    loads: wp.array2d[float],
    peak: wp.array2d[float],
    bad: wp.array[wp.vec2i],
):
    i = wp.tid()
    if i >= n[0] or dist[i] >= 0.0:
        return
    e = world[i]
    val = wp.length(wp.spatial_top(force[i]))
    wp.atomic_add(loads, e, 0, val)
    wp.atomic_max(peak, e, 1, -dist[i])
    if val > 0.15:
        bad[e] = pair[i]


@wp.kernel
def monitor(
    q: wp.array2d[float],
    v: wp.array2d[float],
    u: wp.array2d[float],
    speed: wp.array[float],
    limits: wp.array[wp.vec2],
    load: wp.array2d[float],
    peak: wp.array2d[float],
    stop: wp.array[int],
):
    e, j = wp.tid()
    i = j // 7 * 27 + j % 7
    wp.atomic_max(peak, e, 2, wp.abs(v[e, i]) / speed[j])
    wp.atomic_max(peak, e, 3, wp.max(limits[j][0] - q[e, i], q[e, i] - limits[j][1]))
    wp.atomic_max(peak, e, 4, wp.abs(u[e, i]) / wp.where(j % 7 < 4, 87.0, 12.0))
    if j == 0:
        wp.atomic_max(peak, e, 0, load[e, 0])
        if load[e, 0] > 15.0:
            wp.atomic_max(stop, e, 1)


@wp.kernel
def pads(
    x: wp.array2d[wp.vec3],
    r: wp.array2d[wp.mat33],
    nodes: wp.array[int],
    loc: wp.array[wp.vec3],
    points: wp.array2d[wp.vec3],
):
    e, i = wp.tid()
    b = nodes[i]
    points[e, i + 4] = x[e, b] + r[e, b] * loc[i]


@wp.kernel
def forces(
    points: wp.array2d[wp.vec3],
    nodes: wp.array[int],
    log: wp.array2d[float],
    com: wp.array2d[wp.vec3],
    applied: wp.array2d[wp.spatial_vector],
):
    e, h = wp.tid()
    a = points[e, h * 2 + 4]
    b = points[e, h * 2 + 5]
    n = wp.normalize(b - a)
    v = wp.vec3(log[e, 3 * h], log[e, 3 * h + 1], log[e, 3 * h + 2])
    axial = wp.dot(n, v)
    pressure = log[e, 12 + h]
    f0 = pressure + wp.max(-axial, 0.0)
    f1 = pressure + wp.max(axial, 0.0)
    shear = (v - n * axial) / wp.max(f0 + f1, 1.0e-8)
    for j in range(2):
        i = h * 2 + j
        body = nodes[i]
        f = wp.where(j == 0, (shear - n) * f0, (shear + n) * f1)
        p = points[e, i + 4]
        points[e, i] = p
        applied[e, body] = wp.spatial_vector(f, wp.cross(p - com[e, body], f))


class Station:
    def __init__(
        self,
        num_envs=1,
        mu=0.70,
        surface=0.75,
        mass=0.33,
        preload=6.0,
        spread=False,
        **params,
    ):
        if not wp.get_device().is_cuda:
            raise ValueError("Carton knot requires CUDA")
        config = np.array([mu, surface, mass, preload, *params.values()], float)
        if (
            not np.isfinite(config).all()
            or min(mu, surface, preload) < 0.0
            or mass <= 0
        ):
            raise ValueError(
                "Use a positive mass and finite nonnegative friction and pinch settings"
            )
        self.m, self.visual, speeds = build()
        m = self.m
        samples = path(**params)
        x = plan(m, samples)
        self.turns = 0 if params.get("skip") else params.get("turns", 2)
        self.inverse = wp.array(aiming(m, x), dtype=wp.vec3)
        self.adjust = wp.zeros((num_envs, 7), dtype=float)
        self.goal = wp.vec3(*samples[6110, 4:7])
        nodes, loc, initial, pose = contacts(m, x, samples, preload)
        self.nodes = wp.array(nodes, dtype=int)
        self.loc = wp.array(loc, dtype=wp.vec3)
        line, rest = start(samples[0, 4:7], samples[0, :3])
        self.length = len(x)
        self.dt = 1.0 / HZ
        d = ImplicitData(m)
        d.qpos[hand.JOINTS] = x[0, :14]
        d.qpos[hand.DIGITS] = initial
        mjcf.kinematics(m, d)
        self.worlds = W = num_envs
        self.sim = CudaMjStep(
            m, d, device=str(wp.get_device()), num_envs=W, contacts=16, rows=96
        )
        self.sim.model.body_tree = reduction_levels(m)
        self.d = self.sim.data
        p = d.xpos[nodes] + np.einsum("nij,nj->ni", d.xmat[nodes].reshape(4, 3, 3), loc)
        self.patches = wp.array(np.tile(p, (W, 2, 1)), dtype=wp.vec3)
        self.line = wp.array(np.tile(line, (W, 1, 1)), dtype=wp.vec3)
        self.velocity = wp.zeros_like(self.line)
        self.cart = wp.array(
            np.tile(np.r_[0.0, 0.0, 0.084, np.eye(3).ravel(), np.zeros(6)], (W, 1)),
            dtype=float,
        )
        # Seed the first servo tick identically on creation and reset.
        # The startup bias from the model compiler and a fresh device
        # forward pass can round differently at the final bit.
        self.initial = [
            (a, wp.clone(a))
            for a in (
                self.patches,
                self.line,
                self.cart,
                self.d.qfrc_bias,
                self.d.qacc_warmstart,
                self.d.qfrc_constraint,
                self.d.ctrl,
                self.d.qfrc_applied,
                self.d.xfrc_applied,
            )
        ]
        self.memory = wp.zeros((W, 256), dtype=wp.vec4)
        self.log = wp.zeros((W, 32), dtype=float)
        mat = np.tile([rest, mu, mass, surface], (W, 1))
        if spread:
            mat[1:, 1:] *= 1 + np.random.default_rng(144).uniform(
                -0.03, 0.03, (W - 1, 3)
            )
        self.material = wp.array(mat, dtype=float)
        self.module, self.kernel = native.compile_k(
            Path(__file__).with_name("rope.cu").read_bytes(),
            str(wp.get_device()),
            wp.get_device().arch,
        )
        self.grip = wp.array(np.tile(x[0, 28:], (W, 1)), dtype=float)
        self.trim = wp.zeros((W, 40), dtype=float)
        self.pose = wp.array(pose, dtype=float)
        self.bounds = wp.array(m.actuator_ctrlrange, dtype=wp.vec2)
        self.joint_range = wp.array(m.jnt_range[hand.DIGITS], dtype=wp.vec2)
        self.speed = wp.array(speeds, dtype=float)
        self.limits = wp.array(m.jnt_range[hand.JOINTS], dtype=wp.vec2)
        self.path = wp.array(x, dtype=float)
        self.ref = wp.array(np.tile(x[0, :28], (W, 1)), dtype=float)
        self.start = wp.clone(self.ref)
        self.initial_grip = wp.clone(self.grip)
        self.index = wp.zeros(1, dtype=int)
        self.user = wp.zeros((W, 16), dtype=float)
        self.mode = wp.zeros(W, dtype=int)
        self.stop = wp.zeros(W, dtype=int)
        self.bad = wp.zeros(W, dtype=wp.vec2i)
        self.loads = wp.zeros((W, 1), dtype=float)
        self.peak = wp.zeros((W, 5), dtype=float)
        self.ids = wp.array(np.arange(self.d.naconmax, dtype=np.int32), dtype=int)
        self.force = wp.zeros(self.d.naconmax, dtype=wp.spatial_vector)

    def enqueue(self):
        d = self.d
        wp.launch(
            control,
            (self.worlds, 16),
            [
                self.index,
                self.path,
                d.qpos,
                self.line,
                self.inverse,
                self.adjust,
                self.goal,
                self.turns,
                self.speed,
                self.limits,
                self.user,
                self.mode,
                self.stop,
                self.dt,
                self.ref,
                self.grip,
            ],
        )
        wp.launch(
            hand.actuate,
            (self.worlds, 54),
            [
                d.qpos,
                d.qvel,
                d.qfrc_bias,
                self.ref,
                self.pose,
                self.grip,
                self.bounds,
                self.trim,
                self.joint_range,
                d.ctrl,
            ],
        )
        self.sim.integrate()
        wp.launch(
            pads, (self.worlds, 4), [d.xpos, d.xmat, self.nodes, self.loc, self.patches]
        )
        native.step(
            self.kernel,
            self.line,
            self.velocity,
            self.cart,
            self.material,
            self.patches,
            self.log,
            self.memory,
            2,
            wp.get_stream().cuda_stream,
        )
        wp.launch(
            forces,
            (self.worlds, 2),
            [self.patches, self.nodes, self.log, d.xipos, d.xfrc_applied],
        )
        self.loads.zero_()
        self.sim.contact_forces(self.ids, True, self.force)
        wp.launch(
            contact,
            d.naconmax,
            [
                d.nacon,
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
            monitor,
            (self.worlds, 14),
            [
                d.qpos,
                d.qvel,
                d.ctrl,
                self.speed,
                self.limits,
                self.loads,
                self.peak,
                self.stop,
            ],
        )
        self.sim.check_step()
        wp.launch(tick, 1, [self.index])

    def step(self):
        if self.sim.steps >= self.length:
            raise RuntimeError("Reset required")
        self.sim.step(self.enqueue)

    def reset(self):
        self.sim.reset()
        wp.copy(self.ref, self.start)
        wp.copy(self.grip, self.initial_grip)
        for b in (
            self.index,
            self.log,
            self.memory,
            self.velocity,
            self.adjust,
            self.mode,
            self.stop,
            self.peak,
            self.loads,
            self.bad,
            self.user,
            self.trim,
        ):
            b.zero_()
        for a, initial in self.initial:
            wp.copy(a, initial)
