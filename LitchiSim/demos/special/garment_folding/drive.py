"""Two-way partitioned coupling of articulated arms, needle plates and garment."""

import mujoco as mj
import numpy as np
import warp as wp
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation

from litchisim.engine.backend.cuda_mj import CudaMjStep
from litchisim.engine.robot import panda_grasp as hand
from litchisim.engine.robot.panda_pair import monitor, move, reactions, servo, tick

from .arms import PAD, STROKE, build, plan
from .cloth import Garment


@wp.kernel
def commands(
    i: wp.array(dtype=int),
    path: wp.array2d(dtype=float),
    override: wp.array2d(dtype=float),
    enabled: wp.array(dtype=int),
    capacity: wp.array(dtype=float),
    limits: wp.array(dtype=wp.vec2),
    speeds: wp.array(dtype=float),
    dt: float,
    action: wp.array2d(dtype=float),
):
    e, j = wp.tid()
    if enabled[e] == 0:
        if j < 14:
            action[e, j] = path[i[0], j]
            action[e, 14 + j] = path[i[0], j + 14]
        else:
            action[e, 14 + j] = path[i[0], j + 14] * capacity[e]
    elif j < 14:
        v = wp.clamp(override[e, j], -1.0, 1.0) * speeds[j]
        p = action[e, j]
        q = wp.clamp(p + v * dt, limits[j][0], limits[j][1])
        action[e, j] = q
        action[e, j + 14] = (q - p) / dt
    else:
        h = action[e, j + 14]
        delta = wp.clamp(override[e, j], 0.0, 1.0) - h
        action[e, j + 14] = h + wp.clamp(delta, -12.0 * dt, 12.0 * dt)


@wp.kernel
def selector(
    i: wp.array(dtype=int),
    enabled: wp.array(dtype=int),
    override: wp.array2d(dtype=float),
    hz: float,
    zone: wp.array(dtype=int),
):
    e = wp.tid()
    t = float(i[0]) / hz
    if enabled[e] == 0:
        zone[e] = int(t > 4.0 and t < 9.0)
    else:
        zone[e] = int(override[e, 16] > 0.5)


@wp.kernel
def bite(
    q: wp.array(dtype=wp.vec3),
    v: wp.array(dtype=wp.vec3),
    mass: wp.array(dtype=float),
    f: wp.array(dtype=wp.vec3),
    t: wp.array(dtype=wp.transform),
    speed: wp.array(dtype=wp.spatial_vector),
    cmd: wp.array2d(dtype=float),
    stroke: wp.array(dtype=float),
    ref: wp.array2d(dtype=wp.vec3),
    engaged: wp.array2d(dtype=int),
    rod: wp.array(dtype=int),
    offsets: wp.array(dtype=wp.vec3),
    com: wp.array2d(dtype=wp.vec3),
    load: wp.array2d(dtype=wp.spatial_vector),
    weight: float,
    slip: wp.array(dtype=int),
    shirt: int,
    half: float,
    reach: float,
    zone: wp.array(dtype=int),
):
    # Each projected area element carries a finite number of compliant, breakable needle contacts.
    e, local = wp.tid()
    i = e * ref.shape[1] + local
    p = q[i]
    force = -v[i] * (mass[local] * 1.7)
    if local >= shirt:
        f[i] = force
        return
    for lane in range(2):
        arm = e * 2 + lane
        sole = t[arm]
        x = wp.transform_point(wp.transform_inverse(sole), p)
        depth = wp.min(
            cmd[e, 28 + lane] * reach,
            wp.max(0.0, wp.transform_get_translation(sole)[2] - 0.0003),
        )
        if depth < 0.0002:
            engaged[arm, local] = 0
        elif (
            cmd[e, 28 + lane] > stroke[arm]
            and stroke[arm] < 0.995
            and engaged[arm, local] == 0
            and x[2] >= 0.0
            and x[2] <= depth
            and wp.abs(x[0]) < 0.016
            and wp.abs(x[1]) < half - 0.001
            and (zone[e] == 0 or float(1 - 2 * lane) * x[1] < -0.011)
        ):
            ref[arm, local] = x
            engaged[arm, local] = 1
        if engaged[arm, local] == 1:
            dx = wp.transform_point(sole, ref[arm, local]) - p
            vel = wp.spatial_top(speed[arm]) + wp.cross(
                wp.spatial_bottom(speed[arm]), p - wp.transform_get_translation(sole)
            )
            traction = (dx * 390000.0 + (vel - v[i]) * 390.0) * mass[local]
            if cmd[e, 28 + lane] * reach < ref[arm, local][2] - 0.0001:
                engaged[arm, local] = -1
            elif wp.length(dx) > 0.009:
                engaged[arm, local] = -1
                wp.atomic_add(slip, arm, 1)
            else:
                cap = mass[local] * 3200.0
                if wp.length(traction) > cap:
                    traction = wp.normalize(traction) * cap
                force = force + traction
                link = rod[lane]
                torque = wp.cross(p - (com[e, link] + offsets[e]), -traction)
                wp.atomic_add(
                    load, e, link, wp.spatial_vector(-traction, torque) * weight
                )
    f[i] = force


@wp.kernel
def track(cmd: wp.array2d(dtype=float), stroke: wp.array(dtype=float)):
    a = wp.tid()
    stroke[a] = cmd[a // 2, 28 + a % 2]


class Station:
    def __init__(
        self,
        seconds=16.0,
        hz=500,
        substeps=2,
        num_envs=1,
        dex=True,
        lift=0.233,
        pickup=0.0145,
        insert=False,
        **fabric,
    ):
        if not wp.get_device().is_cuda:
            raise ValueError("Garment folding requires CUDA")
        if num_envs < 1 or hz <= 0 or substeps <= 0 or substeps % 2:
            raise ValueError("Positive world count, rate and even substeps required")
        self.worlds = num_envs
        self.dt, self.substeps = 1.0 / hz, substeps
        dex = dex and insert
        self.m, self.visuals, self.speeds = build(self.dt, insert, dex=dex)
        if not 0.22 <= lift <= 0.30:
            raise ValueError("Lift height must be between 0.22 and 0.30 m")
        if not 0.01 <= pickup <= 0.04:
            raise ValueError("Pickup sole height must be between 0.01 and 0.04 m")
        grid = plan(self.m, seconds, lift=lift, pickup=pickup, insert=insert)
        ref = CubicSpline(np.arange(len(grid)) / 30.0, grid)
        t = np.arange(int(seconds * hz)) / hz
        x = ref(t)
        stroke = np.tile(np.clip(x[:, 14:], 0.0, 1.0), (1, 2))
        self.targets = np.column_stack([x[:, :14], ref(t, 1)[:, :14], stroke])
        self.host = d = mj.MjData(self.m)
        hand.initialize(self.m, d, x[0, :14], dex)
        self.arm = CudaMjStep(
            self.m,
            d,
            device=str(wp.get_device()),
            num_envs=num_envs,
            contacts=128 if dex else 64,
            rows=432 if dex else 128,
        )
        self.hand = hand.Grasp(self.m, self.arm) if dex else None
        self.ids = [
            self.m.body(f"tool_body{i}" if dex else f"a{i}_panda_link8").id
            for i in range(2)
        ]
        self.g = g = Garment(num_envs=num_envs, insert=insert, **fabric)
        self.path = wp.array(self.targets, dtype=float)
        self.i = wp.zeros(1, dtype=int)
        self.peak = wp.zeros((num_envs, 5), dtype=float)
        self.action = wp.array(np.tile(self.targets[0], (num_envs, 1)), dtype=float)
        self.initial_action = wp.clone(self.action)
        self.zone = wp.zeros(num_envs, dtype=int)
        self.override = wp.zeros((num_envs, 17 if insert else 16), dtype=float)
        self.enabled = wp.zeros(num_envs, dtype=int)
        self.capacity = wp.ones(num_envs, dtype=float)
        self.limits = wp.array(
            self.m.jnt_range[hand.JOINTS if dex else slice(None)], dtype=wp.vec2
        )
        self.speed_limit = wp.array(self.speeds, dtype=float)
        self.engaged = wp.zeros((2 * num_envs, g.n), dtype=int)
        self.anchors = wp.zeros((2 * num_envs, g.n), dtype=wp.vec3)
        self.rods = wp.array(self.ids, dtype=int)
        self.stroke = wp.zeros(2 * num_envs, dtype=float)
        self.slip = wp.zeros(2 * num_envs, dtype=int)
        self.initial = np.c_[
            d.site_xpos, Rotation.from_matrix(d.site_xmat.reshape(2, 3, 3)).as_quat()
        ]
        start = np.tile(self.initial, (num_envs, 1))
        start[:, :3] += np.repeat(g.offset, 2, axis=0)
        self.prev = wp.array(start, dtype=wp.transform)
        self.initial_pose = wp.clone(self.prev)

    def enqueue(self):
        g, d = self.g, self.arm.data
        n = self.substeps
        wp.launch(
            commands,
            (self.worlds, 16),
            inputs=[
                self.i,
                self.path,
                self.override,
                self.enabled,
                self.capacity,
                self.limits,
                self.speed_limit,
                self.dt,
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
        if g.insert:
            wp.launch(
                selector,
                self.worlds,
                inputs=[self.i, self.enabled, self.override, 1.0 / self.dt, self.zone],
            )
        self.arm.integrate()
        if self.hand is not None:
            self.hand.observe()
        d.xfrc_applied.zero_()
        for s in range(n):
            if g.tiled:
                old, new, v0, v1 = g.old, g.new, g.speed, g.next_speed
                x, v, f = g.q, g.qd, g.force
            else:
                old, new = g.s.body_q, g.next.body_q
                v0, v1 = g.s.body_qd, g.next.body_qd
                x, v, f = g.s.particle_q, g.s.particle_qd, g.s.particle_f
            wp.launch(
                move,
                self.worlds * 2,
                inputs=[
                    d.site_xpos,
                    d.site_xmat,
                    self.prev,
                    g.offsets,
                    s / n,
                    (s + 1) / n,
                    1.0 / self.dt,
                    old,
                    new,
                    v0,
                    v1,
                ],
            )
            # bite writes every particle force, including free insert vertices.
            wp.launch(
                bite,
                (self.worlds, g.n),
                inputs=[
                    x,
                    v,
                    g.model.particle_mass,
                    f,
                    old,
                    v0,
                    self.action,
                    self.stroke,
                    self.anchors,
                    self.engaged,
                    self.rods,
                    g.offsets,
                    d.xipos,
                    d.xfrc_applied,
                    1.0 / n,
                    self.slip,
                    g.shirt,
                    PAD if g.insert else 0.043,
                    STROKE if g.insert else 0.013,
                    self.zone,
                ],
            )
            g.advance(self.dt / n, self.react)
        wp.launch(track, self.worlds * 2, inputs=[self.action, self.stroke])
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
                g.peak,
                g.contacts.soft_contact_max,
            ],
        )
        self.arm.check_step()

    def react(self, links, body_q):
        g, d = self.g, self.arm.data
        c = g.contacts
        wp.launch(
            reactions,
            c.soft_contact_max,
            inputs=[
                c.soft_contact_count,
                c.soft_contact_shape,
                links,
                g.loads.contact_f,
                body_q,
                self.rods,
                g.offsets,
                d.xipos,
                d.xfrc_applied,
                1.0 / self.substeps,
            ],
        )

    def step(self):
        if self.arm.steps >= len(self.targets):
            raise RuntimeError("Episode ended, call reset()")
        self.arm.step(self.enqueue)

    def reset(self):
        self.arm.reset()
        if self.hand is not None:
            self.hand.reset()
        for field in (
            self.i,
            self.peak,
            self.override,
            self.zone,
            self.enabled,
            self.stroke,
            self.engaged,
            self.slip,
            self.anchors,
        ):
            field.zero_()
        wp.copy(self.prev, self.initial_pose)
        wp.copy(self.action, self.initial_action)
        self.g.reset()
