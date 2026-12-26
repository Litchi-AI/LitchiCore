"""Contact loads, robot servo and per-world limits in the shared CUDA graph."""

import numpy as np
import warp as wp

from litchisim.engine.backend import host_mjcf as mjcf
from litchisim.engine.backend.cuda_mj import CudaMjStep, DryData
from litchisim.engine.backend.custom.box_contact import BoxContacts
from litchisim.engine.robot.panda_pair import tick
from litchisim.engine.robot.sharpa_control import commands, effort, limits
from litchisim.engine.robot.sharpa_wave import DIGITS, SIDES

from .melt import FIELDS, WetContact
from .model import COUNT, N, build
from .motion import plan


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
    if x >= 0 and ((x < 5 and (y == 10 or y == 11)) or (x >= 5 and x < 10 and y == 12)):
        wp.atomic_add(loads, e, (y - 10) * 5 + x % 5, f)
        wp.atomic_add(loads, e, 15 + y - 10, fz)
        wp.atomic_max(peak, e, 6, -dist[i])
        wp.atomic_max(peak, e, 7, f)
    elif x >= 10 and y >= 20:
        wp.atomic_max(peak, e, 8, -dist[i])
        wp.atomic_max(peak, e, 9, f)
        if x == 10 or x == 11 or x == 12:
            wp.atomic_add(loads, e, 18 + x - 10, fz)
            if x == 12:
                wp.atomic_add(loads, e, 24 + y - 20, f)
    elif x >= 10 and y <= 13:
        wp.atomic_max(peak, e, 10, -dist[i])
        if x == 10 and y == 12:
            wp.atomic_add(loads, e, 21, f)
        elif y == 13 and x == 11:
            wp.atomic_add(loads, e, 22, f)
        elif y == 13 and x == 12:
            wp.atomic_add(loads, e, 23, f)
    else:
        wp.atomic_max(peak, e, 11, -dist[i])
        wp.atomic_max(peak, e, 12, f)


def role(name):
    for a, side in enumerate(SIDES):
        for j, digit in enumerate(DIGITS):
            if name.startswith(side + "_" + digit + "_"):
                return 5 * a + j
    for i, obj in enumerate(("tray_", "cup_", "scoop_")):
        if name.startswith(obj):
            return i + 10
    if name.startswith("ice"):
        return 20 + int(name[3:].split("_")[0])
    if name in ("worktop", "counter"):
        return 13
    return -1


class Station:
    def __init__(
        self,
        n,
        hz,
        friction,
        ice_c=-0.10,
        room_c=22.0,
        handle_um=0.0,
        lubricate=True,
        rest_s=0,
        **options,
    ):
        self.n = n
        self.m, _, speeds = build(1 / hz, friction)
        m = self.m
        ref = plan(m, hz, **options)
        if rest_s:
            idle = np.zeros((rest_s * hz, 2 * N))
            idle[:, :N] = ref[0, :N]
            ref = np.concatenate((idle, ref))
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
            contacts=384,
            rows=1536,
            batch_sizes=dict.fromkeys(FIELDS, n),
        )
        cores = [m.geom(f"ice{i}_core").id for i in range(COUNT)]
        self.rigid.model.callback.contactfilter = BoxContacts(m, self.rigid.data, cores)
        self.spec = wp.array(
            np.c_[m.jnt_range[:N], speeds, m.actuator_ctrlrange[:, 1]], dtype=wp.vec4
        )
        self.caps = wp.array(m.actuator_ctrlrange[:, 1].copy(), dtype=float)
        self.start = wp.array(np.tile(ref[0], (n, 1)), dtype=float)
        self.target = wp.clone(self.start)
        self.active = wp.zeros(n, dtype=int)
        self.command = wp.zeros((n, N), dtype=float)
        self.i = wp.zeros(1, dtype=int)
        roles = [role(m.geom(i).name) for i in range(m.ngeom)]
        self.roles = wp.array(roles, dtype=int)
        self.wet = WetContact(
            self.rigid, m, roles, friction, ice_c, room_c, handle_um, lubricate
        )
        size = self.rigid.data.naconmax
        self.ids = wp.array(np.arange(size), dtype=int)
        self.force = wp.zeros(size, dtype=wp.spatial_vector)
        self.loads = wp.zeros((n, 24 + COUNT), dtype=float)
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
        self.wet.advance(self.force)
        wp.launch(
            limits,
            (self.n, N),
            inputs=[self.spec, d.qpos, d.qvel, d.ctrl, self.peak, d.nefc],
        )

    def step(self):
        self.rigid.step(self.enqueue)

    def reset(self):
        self.wet.reset()
        self.rigid.reset()
        wp.copy(self.target, self.start)
        for field in (self.active, self.command, self.i, self.loads, self.peak):
            field.zero_()
