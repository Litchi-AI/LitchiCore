"""Contact loads, robot servo and per-world limits in the shared CUDA graph."""

import numpy as np
import warp as wp

from litchisim.engine.backend import host_mjcf as mjcf
from litchisim.engine.backend.cuda_mj import CudaMjStep, DryData
from litchisim.engine.robot.panda_pair import tick
from litchisim.engine.robot.sharpa_control import commands, effort, limits
from litchisim.engine.robot.sharpa_wave import DIGITS, SIDES

from .cream import Cream
from .model import BEARING, N, build
from .motion import plan


@wp.kernel
def contacts(
    n: wp.array(dtype=int),
    world: wp.array(dtype=int),
    pair: wp.array(dtype=wp.vec2i),
    dist: wp.array(dtype=float),
    forces: wp.array(dtype=wp.spatial_vector),
    frames: wp.array(dtype=wp.mat33),
    positions: wp.array(dtype=wp.vec3),
    roles: wp.array(dtype=int),
    loads: wp.array2d(dtype=float),
    peak: wp.array2d(dtype=float),
):
    i = wp.tid()
    if i >= n[0]:
        return
    e = world[i]
    a, b = roles[pair[i][0]], roles[pair[i][1]]
    x, y = wp.min(a, b), wp.max(a, b)
    f = wp.abs(forces[i][0])
    frame = frames[i]
    fz = (
        forces[i][0] * frame[0, 2]
        + forces[i][1] * frame[1, 2]
        + forces[i][2] * frame[2, 2]
    )
    if a == y:
        fz = -fz
    if 0 <= x <= 5 and (y == 15 or y == 16):
        wp.atomic_add(loads, e, x, f)
        wp.atomic_add(loads, e, 6, fz)
        if y == 16:
            wp.atomic_add(loads, e, 7, fz)
        wp.atomic_max(peak, e, 6, -dist[i])
        wp.atomic_max(peak, e, 7, f)
    elif 8 <= x < 13 and y == 20:
        wp.atomic_add(loads, e, x, f)
        wp.atomic_max(peak, e, 8, -dist[i])
        wp.atomic_max(peak, e, 9, f)
        vec = wp.vec3(forces[i][0], forces[i][1], forces[i][2])
        force = wp.transpose(frame) * vec
        if a == y:
            force = -force
        wp.atomic_add(loads, e, 13, wp.cross(positions[i], force)[2])
    elif x == 15 and y == 17:
        wp.atomic_add(loads, e, 14, -fz)
        wp.atomic_max(peak, e, 10, -dist[i])
    else:
        wp.atomic_max(peak, e, 11, -dist[i])
        wp.atomic_max(peak, e, 12, f)


def role(name):
    for a, side in enumerate(SIDES):
        for j, digit in enumerate(DIGITS):
            if name.startswith(side + "_" + digit + "_"):
                return 8 * a + j
    if name == "left_hand_C_MC_skin":
        return 5
    if name.startswith("bag_"):
        return 15
    if name == "skin":
        return 16
    if name.startswith("rest"):
        return 17
    if name == "rim":
        return 20
    return -1


@wp.kernel
def angular_impulse(
    dt: float,
    drag: float,
    load: wp.array2d(dtype=float),
    v: wp.array2d(dtype=float),
    cream: wp.array2d(dtype=wp.float64),
    integral: wp.array2d(dtype=wp.float64),
):
    e = wp.tid()
    integral[e, 0] += wp.float64(load[e, 13]) * wp.float64(dt)
    integral[e, 1] += cream[e, 12] * wp.float64(dt)
    integral[e, 2] -= wp.float64(drag * v[e, BEARING - 1]) * wp.float64(dt)


class Station:
    def __init__(self, n, hz=1000, viscosity=1.5, drag=0.00165, **options):
        self.n = n
        self.drag = drag
        self.integral = wp.zeros((n, 3), dtype=wp.float64)
        self.m, _, speeds = build(1 / hz, drag)
        m = self.m
        ref = plan(m, hz, **options)
        self.ref = wp.array(ref, dtype=float)
        self.length = len(ref)
        self.host = d = DryData(m)
        d.qpos[:N] = ref[0, :N]
        mjcf.kinematics(m, d)
        self.rigid = CudaMjStep(
            m,
            d,
            device=str(wp.get_device()),
            num_envs=n,
            contacts=80,
            rows=240,
        )
        self.cream = Cream(self.rigid, m, viscosity)
        self.spec = wp.array(
            np.c_[m.jnt_range[:N], speeds, m.actuator_ctrlrange[:, 1]], dtype=wp.vec4
        )
        self.caps = wp.array(m.actuator_ctrlrange[:, 1].copy(), dtype=float)
        self.start = wp.array(np.tile(ref[0], (n, 1)), dtype=float)
        self.target = wp.clone(self.start)
        self.active = wp.zeros(n, dtype=int)
        self.command = wp.zeros((n, N), dtype=float)
        self.i = wp.zeros(1, dtype=int)
        self.roles = wp.array([role(m.geom(i).name) for i in range(m.ngeom)], dtype=int)
        size = self.rigid.data.naconmax
        self.ids = wp.array(np.arange(size), dtype=int)
        self.force = wp.zeros(size, dtype=wp.spatial_vector)
        self.loads = wp.zeros((n, 15), dtype=float)
        self.peak = wp.zeros((n, 14), dtype=float)

    def enqueue(self):
        a = self.rigid
        d = a.data
        wp.launch(
            commands,
            (self.n, N),
            inputs=[
                self.i,
                self.ref,
                self.spec,
                a.dt,
                self.active,
                self.command,
                self.target,
            ],
        )
        wp.launch(
            effort,
            (self.n, N),
            inputs=[d.qpos, d.qvel, d.qfrc_bias, self.target, self.caps, d.ctrl],
        )
        self.cream.advance()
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
                d.contact.pos,
                self.roles,
                self.loads,
                self.peak,
            ],
        )
        wp.launch(
            angular_impulse,
            self.n,
            inputs=[
                a.dt,
                self.drag,
                self.loads,
                d.qvel,
                self.cream.stats,
                self.integral,
            ],
        )
        wp.launch(
            limits,
            (self.n, N),
            inputs=[self.spec, d.qpos, d.qvel, d.ctrl, self.peak, d.nefc],
        )

    def step(self):
        self.rigid.step(self.enqueue)

    def reset(self):
        self.rigid.reset()
        self.cream.reset()
        wp.copy(self.target, self.start)
        for field in (
            self.active,
            self.command,
            self.i,
            self.loads,
            self.peak,
            self.integral,
        ):
            field.zero_()
