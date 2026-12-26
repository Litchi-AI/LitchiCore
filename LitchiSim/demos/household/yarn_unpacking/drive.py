"""Contact loads, robot servo and per-world limits in the shared CUDA graph."""

import numpy as np
import warp as wp

from litchisim.engine.backend import host_mjcf as mjcf
from demos.food.dough_shaping.drive import DryData
from demos.food.dough_shaping.grasp import effort
from demos.food.ice_scooping.drive import commands, limits
from litchisim.engine.backend.cuda_mj import CudaMjStep
from litchisim.engine.robot.panda_pair import tick

from .model import N, build
from .motion import plan
from .wuji import DIGITS, SIDES


@wp.kernel
def contacts(
    n: wp.array(dtype=int),
    world: wp.array(dtype=int),
    pair: wp.array(dtype=wp.vec2i),
    dist: wp.array(dtype=float),
    forces: wp.array(dtype=wp.spatial_vector),
    frames: wp.array(dtype=wp.mat33),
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
    if 0 <= x < 10 and 20 <= y < 24 and x / 5 == (y - 20) % 2:
        wp.atomic_add(loads, e, (y - 20) * 5 + x % 5, f)
        wp.atomic_add(loads, e, y, fz)
        wp.atomic_max(peak, e, 6, -dist[i])
        wp.atomic_max(peak, e, 7, f)
    elif x >= 0 and x < 10 and y == 10:
        wp.atomic_add(loads, e, 32 + x / 5, f)
        wp.atomic_max(peak, e, 8, -dist[i])
        wp.atomic_max(peak, e, 9, f)
    elif x >= 10 and x != 12 and y != 12:
        if 20 <= y < 24:
            if x == 10:
                wp.atomic_add(loads, e, 24 + y - 20, fz)
            if x == 11:
                wp.atomic_add(loads, e, 28 + y - 20, fz)
        wp.atomic_max(peak, e, 10, -dist[i])
    elif x >= 0 and x < 10 and y >= 30:
        wp.atomic_add(loads, e, 34 + x / 5, f)
        wp.atomic_max(peak, e, 10, -dist[i])
    else:
        wp.atomic_max(peak, e, 11, -dist[i])
        wp.atomic_max(peak, e, 12, f)


def role(name):
    for a, side in enumerate(SIDES):
        for j, digit in enumerate(DIGITS):
            if name.startswith(side[0] + "_" + digit + "_"):
                return 5 * a + j
    if name.startswith("bag_"):
        return 10
    if name in ("desk", "counter"):
        return 11
    if name == "display":
        return 12
    if name.startswith("yarn"):
        return 20 + int(name[4])
    if name.startswith("end"):
        return 30 + int(name[3])
    return -1


class Station:
    def __init__(self, n, hz, stiffness, **options):
        self.n = n
        self.m, _, speeds = build(1 / hz, stiffness)
        m = self.m
        ref = plan(m, hz, **options)
        self.ref = wp.array(ref, dtype=float)
        self.length = len(ref)
        self.host = d = DryData(m)
        d.qpos[:N] = ref[0, :N]
        mjcf.kinematics(m, d)
        self.rigid = CudaMjStep(
            m, d, device=str(wp.get_device()), num_envs=n, contacts=144, rows=432
        )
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
        self.loads = wp.zeros((n, 36), dtype=float)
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
                self.roles,
                self.loads,
                self.peak,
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
        wp.copy(self.target, self.start)
        for field in (self.active, self.command, self.i, self.loads, self.peak):
            field.zero_()
