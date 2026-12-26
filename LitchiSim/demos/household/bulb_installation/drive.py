"""Contact sensing and bounded arm and finger servos inside one CUDA graph."""

import mujoco as mj
import numpy as np
import warp as wp

from litchisim.engine.backend import host_mjcf as mjcf
from litchisim.engine.backend.cuda_mj import CudaMjStep
from litchisim.engine.robot.panda_pair import tick
from litchisim.engine.robot.sharpa_wave import DIGITS, SIDES, N

from .model import build
from .motion import TOUCH, plan


class Air(mj.MjData):
    @property
    def efm_fluid(self):
        # MuJoCo 3.15 can expose an uninitialized temporary for an absent drag block.
        return np.zeros(self.model.nC, dtype=np.float32)


@wp.kernel
def align(
    step: wp.array(dtype=int),
    goal: wp.array(dtype=wp.vec4),
    q: wp.array2d(dtype=float),
    active: wp.array(dtype=int),
    dt: float,
    delta: wp.array2d(dtype=wp.vec3),
):
    # Align the carrying hand using the measured plug axis and grasp center.
    e = wp.tid()
    g = goal[step[0]]
    if active[e] or g[3] <= 0.0:
        return
    w, x, y, z = q[e, 61], q[e, 62], q[e, 63], q[e, 64]
    h = 0.147
    dx = g[0] - q[e, 58] - 2.0 * h * (x * z + y * w)
    dy = g[1] - q[e, 59] - 2.0 * h * (y * z - x * w)
    yaw = wp.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    old = delta[e, 0]
    k = dt * g[3]
    delta[e, 0] = wp.vec3(
        wp.clamp(old[0] + k * wp.clamp(10.0 * dx, -0.032, 0.032), -0.016, 0.016),
        wp.clamp(old[1] + k * wp.clamp(10.0 * dy, -0.032, 0.032), -0.016, 0.016),
        wp.clamp(old[2] - k * wp.clamp(6.5 * yaw, -0.59, 0.59), -0.52, 0.52),
    )
    angle = delta[e, 1]
    delta[e, 1] = wp.vec3(
        wp.clamp(angle[0] - k * wp.clamp(14.0 * x * w, -0.15, 0.15), -0.1, 0.1),
        wp.clamp(angle[1] - k * wp.clamp(14.0 * y * w, -0.15, 0.15), -0.1, 0.1),
        wp.clamp(
            angle[2] + k * wp.clamp(12.0 * (g[2] - q[e, 60]), -0.03, 0.03),
            -0.014,
            0.014,
        ),
    )


@wp.kernel
def compliance(
    step: wp.array(dtype=int),
    probe: wp.array(dtype=float),
    loads: wp.array2d(dtype=float),
    active: wp.array(dtype=int),
    relief: wp.array(dtype=float),
    dt: float,
):
    """Yield the commanded wrist along Z when measured hand load exceeds the probe target."""
    e = wp.tid()
    f = probe[step[0]]
    z = relief[e]
    # The controller only changes arm targets. Cap recovery speed to avoid
    # jumping to the deeper or higher reference after the probe.
    rate = wp.clamp(-z / dt, -0.012, 0.012)
    if active[e]:
        relief[e] = 0.0
        return
    if f != 0.0:
        rate = wp.clamp(0.015 * (f - loads[e, 14]), -0.020, 0.020)
        if f < 0.0:
            rate = wp.max(rate, wp.min(-z / dt, 0.012))
        else:
            rate = wp.min(rate, wp.max(-z / dt, -0.012))
    relief[e] = wp.clamp(z + dt * rate, -0.008, 0.008)


@wp.kernel
def drive(
    step: wp.array(dtype=int),
    ref: wp.array2d(dtype=float),
    inverse: wp.array2d(dtype=wp.vec3),
    relief: wp.array(dtype=float),
    delta: wp.array2d(dtype=wp.vec3),
    active: wp.array(dtype=int),
    input: wp.array2d(dtype=float),
    spec: wp.array(dtype=wp.vec4),
    dt: float,
    target: wp.array2d(dtype=float),
    q: wp.array2d(dtype=float),
    v: wp.array2d(dtype=float),
    bias: wp.array2d(dtype=float),
    ctrl: wp.array2d(dtype=float),
):
    e, j = wp.tid()
    cfg = spec[j]
    x = ref[step[0], j]
    rate = ref[step[0], j + 58]
    if active[e]:
        old = target[e, j]
        x = wp.clamp(
            old + wp.clamp(input[e, j], -1.0, 1.0) * dt * cfg[2], cfg[0], cfg[1]
        )
        rate = (x - old) / dt
    elif j < 7:
        x += wp.dot(inverse[step[0], 2 * j], delta[e, 0]) + wp.dot(
            inverse[step[0], 2 * j + 1], delta[e, 1] + wp.vec3(0.0, 0.0, relief[e])
        )
    x = wp.clamp(x, cfg[0], cfg[1])
    target[e, j] = x
    k = j % 29
    kp, kd, drag = 4600.0, 135.0, 2.0
    if k == 3:
        kp, kd = 3000.0, 82.0
    elif k >= 7:
        kp, kd, drag = 14.0, 0.16, 0.0
        if (
            k == 7
            or k == 8
            or k == 9
            or k == 10
            or k == 12
            or k == 13
            or k == 16
            or k == 17
            or k == 20
            or k == 21
            or k == 25
            or k == 26
        ):
            kp, kd = 22.0, 0.37
    elif k > 3:
        kp, kd = 1100.0, 26.0
    tau = bias[e, j] + kp * (x - q[e, j]) + kd * (rate - v[e, j]) + drag * v[e, j]
    ctrl[e, j] = wp.clamp(tau, -cfg[3], cfg[3])


@wp.kernel
def limits(
    spec: wp.array(dtype=wp.vec4),
    q: wp.array2d(dtype=float),
    v: wp.array2d(dtype=float),
    tau: wp.array2d(dtype=float),
    peak: wp.array2d(dtype=float),
):
    e, j = wp.tid()
    k = 3 if j % 29 >= 7 else 0
    cfg = spec[j]
    wp.atomic_max(peak, e, k, wp.abs(v[e, j]) / cfg[2])
    wp.atomic_max(peak, e, k + 1, wp.abs(tau[e, j]) / cfg[3])
    wp.atomic_max(peak, e, k + 2, wp.max(q[e, j] - cfg[1], cfg[0] - q[e, j]))
    if j == 0:
        wp.atomic_max(peak, e, 6, wp.abs(q[e, 66] - q[e, 65] * (0.004 / (2.0 * wp.pi))))
        wp.atomic_max(peak, e, 7, wp.abs(v[e, 64]))


@wp.kernel
def contacts(
    count: wp.array(dtype=int),
    lane: wp.array(dtype=int),
    geoms: wp.array(dtype=wp.vec2i),
    dist: wp.array(dtype=float),
    force: wp.array(dtype=wp.spatial_vector),
    frames: wp.array(dtype=wp.mat33),
    role: wp.array(dtype=int),
    loads: wp.array2d(dtype=float),
    peak: wp.array2d(dtype=float),
):
    i = wp.tid()
    if i >= count[0]:
        return
    e = lane[i]
    a, b = role[geoms[i][0]], role[geoms[i][1]]
    x, y = wp.min(a, b), wp.max(a, b)
    f = wp.abs(force[i][0])
    # Net world Z on the payload, including tangential friction. A positive
    # component supports the assembly. Local forces act on the second geom.
    frame = frames[i]
    fz = (
        force[i][0] * frame[0, 2]
        + force[i][1] * frame[1, 2]
        + force[i][2] * frame[2, 2]
    )
    if x >= 0 and x < 10 and y == 10 + x // 5:
        wp.atomic_add(loads, e, x, f)
        if y == 10:
            wp.atomic_add(loads, e, 14, fz if b == y else -fz)
        wp.atomic_max(peak, e, 8, -dist[i])
        wp.atomic_max(peak, e, 9, f)
    elif x >= 12 and x <= 13 and y == 17:
        wp.atomic_max(peak, e, 10, -dist[i])
        wp.atomic_add(loads, e, 13, fz if b == x else -fz)
        wp.atomic_add(loads, e, 15 + x - 12, f)
    elif x >= 11 and x <= 13 and y >= 14 and y <= 16:
        wp.atomic_max(peak, e, 10, -dist[i])
        if (x == 12 or x == 13) and y == x + 3:
            wp.atomic_add(loads, e, x - 2, f)
        else:
            wp.atomic_add(loads, e, 12, f)
    else:
        wp.atomic_max(peak, e, 11, -dist[i])
        wp.atomic_max(peak, e, 12, f)


def classify(name):
    for i, side in enumerate(SIDES):
        for j, finger in enumerate(DIGITS):
            if name.startswith(f"{side}_{finger}_"):
                return 5 * i + j
    if name in ("grip", "lens", "shoulder"):
        return 10
    if name == "housing":
        return 11
    if name in ("pin0", "pin1"):
        return 12 + int(name[-1])
    if name.startswith("bead"):
        return 12 + int(name[-2])
    if name.startswith("outlet_clip"):
        return 17
    if name.startswith("outlet_terminal"):
        return 15 + int(name[-1])
    if name.startswith("outlet_"):
        return 14
    return -1


class Station:
    def __init__(
        self, n, hz, travel, drag, detent, grasp=True, withdraw=False, gentle=False
    ):
        self.m, _, speeds = build(1.0 / hz, travel, drag, detent)
        m = self.m
        self.n = n
        path, inverse, goal, probe = plan(m, hz, travel, grasp, withdraw, gentle)
        self.probe = wp.array(probe, dtype=float)
        self.relief = wp.zeros(n, dtype=float)
        self.inverse = wp.array(inverse.reshape(len(path), -1, 3), dtype=wp.vec3)
        self.goal = wp.array(goal, dtype=wp.vec4)
        self.delta = wp.zeros((n, 2), dtype=wp.vec3)
        self.length = len(path)
        self.host = d = Air(m)
        d.qpos[:N] = path[0, :N]
        # Start at first contact. The motor target closes the fingers on the
        # first step instead of initializing the pads inside the free housing.
        d.qpos[36:N] = TOUCH[1]
        mjcf.kinematics(m, d)
        self.rigid = CudaMjStep(
            m, d, device=str(wp.get_device()), num_envs=n, contacts=80, rows=256
        )
        self.path = wp.array(path, dtype=float)
        self.spec = wp.array(
            np.c_[m.jnt_range[:N], speeds, m.actuator_ctrlrange[:, 1]], dtype=wp.vec4
        )
        self.start = wp.array(np.tile(path[0, :N], (n, 1)), dtype=float)
        self.target = wp.clone(self.start)
        self.active = wp.zeros(n, dtype=int)
        self.command = wp.zeros((n, N), dtype=float)
        self.i = wp.zeros(1, dtype=int)
        self.role = wp.array(
            [classify(m.geom(j).name) for j in range(m.ngeom)], dtype=int
        )
        size = self.rigid.data.naconmax
        self.ids = wp.array(np.arange(size), dtype=int)
        self.force = wp.zeros(size, dtype=wp.spatial_vector)
        self.loads = wp.zeros((n, 17), dtype=float)
        self.peak = wp.zeros((n, 13), dtype=float)

    def enqueue(self):
        a = self.rigid
        d = a.data
        wp.launch(
            align,
            self.n,
            inputs=[self.i, self.goal, d.qpos, self.active, a.dt, self.delta],
        )
        wp.launch(
            compliance,
            self.n,
            inputs=[self.i, self.probe, self.loads, self.active, self.relief, a.dt],
        )
        wp.launch(
            drive,
            (self.n, N),
            inputs=[
                self.i,
                self.path,
                self.inverse,
                self.relief,
                self.delta,
                self.active,
                self.command,
                self.spec,
                a.dt,
                self.target,
                d.qpos,
                d.qvel,
                d.qfrc_bias,
                d.ctrl,
            ],
        )
        a.integrate()
        wp.launch(tick, 1, inputs=[self.i])
        a.check_step()
        self.loads.zero_()
        a.contact_forces(self.ids, False, self.force)
        wp.launch(
            contacts,
            d.naconmax,
            inputs=[
                d.nacon,
                d.contact.worldid,
                d.contact.geom,
                d.contact.dist,
                self.force,
                d.contact.frame,
                self.role,
                self.loads,
                self.peak,
            ],
        )
        wp.launch(
            limits, (self.n, N), inputs=[self.spec, d.qpos, d.qvel, d.ctrl, self.peak]
        )

    def reset(self):
        self.rigid.reset()
        wp.copy(self.target, self.start)
        for field in (
            self.command,
            self.active,
            self.relief,
            self.delta,
            self.peak,
            self.i,
            self.loads,
        ):
            field.zero_()

    def step(self):
        if self.rigid.steps >= self.length:
            raise RuntimeError("Reference exhausted")
        self.rigid.step(self.enqueue)
