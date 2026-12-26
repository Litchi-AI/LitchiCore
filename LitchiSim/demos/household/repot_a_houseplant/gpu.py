"""Hand placement, root bonds and free compost contact on the simulation device."""

import numpy as np
import warp as wp

from litchisim.engine.backend.cuda_hand import (
    Hand, HandSequence, Stages, age, blend, clamp3, drive, hand_binding, hand_contacts, rotate,
    transition, xyz,
)
from litchisim.engine.backend.custom.fiber_batch import tensile_bond
from .soil import BENCH, NEW_X


@wp.struct
class Garden:
    grip: Hand
    rake: Hand
    rake_home: wp.vec3
    rake_bed: wp.vec3
    mark: wp.vec3
    bench: float
    new_x: float
    start_z: float
    plant: int
    particles: wp.array(dtype=int)
    source: wp.array(dtype=int)
    banked: wp.array(dtype=int)
    height: wp.array(dtype=float)
    particle_of: wp.array(dtype=int)
    rake_pad: wp.array(dtype=int)
    bond_of: wp.array(dtype=int)
    bound: wp.array(dtype=int)
    arms: wp.array(dtype=wp.vec3)
    lengths: wp.array(dtype=float)
    limits: wp.array(dtype=float)
    damping: float
    stiffness: float
    source_count: int


@wp.struct
class Record:
    pick: wp.vec3
    offset: wp.vec3
    over: wp.vec3
    seat: wp.vec3
    level: wp.vec3
    lifted: float
    carried: int
    shed: int
    steady: float
    force: float
    touch: int


@wp.struct
class Clod:
    peak: float
    fell: int
    backfill: float
    raked: int


@wp.kernel
def _roots(
    p: Garden, damage: wp.array2d(dtype=float), reactions: wp.array2d(dtype=wp.spatial_vector),
    xp: wp.array2d(dtype=wp.vec3), xm: wp.array2d(dtype=wp.mat33), com: wp.array2d(dtype=wp.vec3),
    v: wp.array2d(dtype=wp.spatial_vector), applied: wp.array2d(dtype=wp.spatial_vector),
):
    e, b = wp.tid()
    j = p.particles[p.bound[b]]
    arm = xm[e, p.plant] * p.arms[b]
    root = xp[e, p.plant] + arm
    cvel = v[e, p.plant]
    root_velocity = wp.spatial_bottom(cvel) + wp.cross(wp.spatial_top(cvel), arm)
    f, d = tensile_bond(xp[e, j] - root, wp.spatial_bottom(v[e, j]) - root_velocity,
                        p.lengths[b], p.stiffness, p.damping, p.limits[b], damage[e, b])
    damage[e, b] = d
    applied[e, j] = wp.spatial_vector(-f[0], -f[1], -f[2], 0.0, 0.0, 0.0)
    torque = wp.cross(root - com[e, p.plant], f)
    reactions[e, b] = wp.spatial_vector(f, torque)


@wp.kernel
def _command(
    p: Garden, stages: Stages, state: wp.array(dtype=Record), offset: wp.array(dtype=float),
    xp: wp.array2d(dtype=wp.vec3), xm: wp.array2d(dtype=wp.mat33), ctrl: wp.array2d(dtype=float),
    reactions: wp.array2d(dtype=wp.spatial_vector), applied: wp.array2d(dtype=wp.spatial_vector),
):
    e = wp.tid()
    total = wp.spatial_vector()
    for i in range(reactions.shape[1]):
        total += reactions[e, i]
    applied[e, p.plant] = total
    r = state[e]
    r.force = wp.length(wp.spatial_top(total))
    s = stages.index[e]
    t = float(age(e, stages))
    pos = xp[e, p.plant]
    a = xm[e, p.plant]
    close = float(1.0)
    rake = p.rake_home
    point = r.seat
    high = r.pick + wp.vec3(0.0, 0.0, 0.128)
    if s == 0:
        r.pick += clamp3(pos + a * p.mark - r.pick, 0.00032)
        point = r.pick
        close = blend(t - 0.18, 0.38)
    elif s == 1:
        point = wp.lerp(r.pick, high, blend(t, 0.90))
    elif s == 2:
        point = wp.lerp(high, r.over, blend(t, 1.15))
    elif s == 3:
        point = wp.lerp(r.over, r.seat, blend(t, 0.85))
    else:
        bed = p.rake_bed + wp.vec3(offset[e], 0.0, 0.0)
        start = bed + wp.vec3(0.0, 0.006, 0.075)
        end = bed + wp.vec3(-0.006, -0.028, -0.003)
        if s == 4:
            rake = wp.lerp(p.rake_home, start, blend(t, 0.55))
        elif s == 5:
            rake = wp.lerp(start, bed, blend(t, 0.57))
        elif s == 6:
            rake = wp.lerp(bed, end, blend(t, 0.65))
        elif s == 7:
            rake = wp.lerp(end, p.rake_home, blend(t, 0.65))
        else:
            elapsed = float(2.0)
            if s == 8:
                elapsed = t
            close = 1.0 - blend(elapsed, 0.32)
            point += wp.vec3(-0.065, -0.035, 0.084) * blend(elapsed - 0.36, 0.58)
    if s == 2 or s == 3:
        point += clamp3(0.40 * (point - r.offset - pos), 0.012)
    if s >= 2 and s <= 7:
        z = wp.vec3(0.0, 0.0, 1.0)
        r.level += 2.2 * float(stages.dt) * wp.cross(a * z, z)
        norm = wp.length(r.level)
        if norm > 0.80:
            r.level = r.level * (0.80 / norm)
    turn = rotate(r.level)
    drive(e, ctrl, p.grip, point, close, turn, xyz(turn))
    drive(e, ctrl, p.rake, rake, 0.60, wp.identity(n=3, dtype=float), wp.vec3())
    state[e] = r


@wp.kernel
def _contacts(
    p: Garden, n: wp.array(dtype=int), worlds: wp.array(dtype=int), geoms: wp.array(dtype=wp.vec2i),
    address: wp.array2d(dtype=int), force: wp.array2d(dtype=float), loaded: wp.array2d(dtype=int),
):
    k = wp.tid()
    if k >= n[0]:
        return
    a = address[k, 0]
    e = worlds[k]
    pair = geoms[k]
    if a < 0 or a >= force.shape[1] or force[e, a] <= 1.0e-5:
        return
    for i in range(2):
        particle = p.particle_of[pair[i]]
        if particle >= 0:
            wp.atomic_max(loaded, e, particle, 1 + p.rake_pad[pair[1-i]])


@wp.kernel
def _soil(
    p: Garden, stages: Stages, clods: wp.array2d(dtype=Clod), damage: wp.array2d(dtype=float),
    xp: wp.array2d(dtype=wp.vec3), v: wp.array2d(dtype=wp.spatial_vector),
    loaded: wp.array2d(dtype=int), carried: wp.array(dtype=int),
):
    e, i = wp.tid()
    s = stages.index[e]
    j = p.particles[i]
    pos = xp[e, j]
    r = clods[e, i]
    if (s == 1 or s == 2) and p.source[i] != 0:
        r.peak = wp.max(wp.max(p.height[i], r.peak), pos[2])
        b = p.bond_of[i]
        if r.peak - p.height[i] > 0.012 and r.peak - pos[2] > 0.006 and v[e, j][5] < -0.040:
            if loaded[e, i] == 0 and (b < 0 or damage[e, b] >= 1.0):
                r.fell = 1
        if s == 1 and pos[2] > p.bench + 0.08 and pos[2] - p.height[i] > 0.055:
            wp.atomic_add(carried, e, 1)
    if p.banked[i] != 0:
        if s == 4:
            r.backfill = pos[1]
        elif (s == 5 or s == 6) and loaded[e, i] == 2:
            r.raked = 1
    clods[e, i] = r


@wp.kernel
def _observe(
    p: Garden, stages: Stages, state: wp.array(dtype=Record), loads: wp.array2d(dtype=float),
    xp: wp.array2d(dtype=wp.vec3), v: wp.array2d(dtype=wp.spatial_vector), carried: wp.array(dtype=int),
):
    e = wp.tid()
    stages.clock[e] += stages.dt
    t = float(age(e, stages))
    s = stages.index[e]
    r = state[e]
    pos = xp[e, p.plant]
    held = loads[e, 0] > 0.0 and loads[e, 1] > 0.0
    r.touch = int(loads[e, 0] + loads[e, 1] + loads[e, 2] > 0.0)
    if s == 0 and t >= 0.72 and held:
        transition(e, stages)
    elif s == 1:
        dz = pos[2] - p.start_z
        r.lifted = wp.max(r.lifted, dz)
        r.carried = wp.max(r.carried, carried[e])
        if t > 0.92 and dz > 0.084 and held and r.carried > 0:
            r.shed = p.source_count - carried[e]
            r.offset = r.pick + wp.vec3(0.0, 0.0, 0.128) - pos
            r.over = wp.vec3(p.new_x, 0.0, pos[2]) + r.offset
            r.seat = wp.vec3(p.new_x, 0.0, p.bench + 0.084) + r.offset
            transition(e, stages)
    elif s == 2 and t >= 1.17 and wp.abs(pos[0] - p.new_x) < 0.024:
        transition(e, stages)
    elif s == 3 and t >= 0.89 and pos[2] < 0.156:
        transition(e, stages)
    elif (s == 4 and t >= 0.58) or (s == 5 and t >= 0.60) or (s == 6 and t >= 0.69):
        transition(e, stages)
    elif (s == 7 and t >= 0.72) or (s == 8 and t >= 1.0 and r.touch == 0):
        transition(e, stages)
    if stages.index[e] == 9:
        speed = v[e, p.plant]
        if r.touch == 0 and wp.length(wp.spatial_top(speed)) < 0.22 and wp.length(wp.spatial_bottom(speed)) < 0.012:
            r.steady += float(stages.dt)
        else:
            r.steady = 0.0
    state[e] = r


class RepotBatch(HandSequence):
    def __init__(self, world, cfg):
        soil = world.soil
        super().__init__(world, cfg, hand_contacts(world.hand, world.root_parts),
                         stages=10, contacts=1536, rows=5120, ccd_contacts=128)
        # Dense clod contacts settle slowly in single precision. Give the
        # conjugate-gradient solve room to converge before the lift. Keep
        # per-world iteration flags for validation instead of device printf.
        opt = self.rigid.model.opt
        opt.iterations = max(56, opt.iterations)
        self.rigid.configure_dense_contacts()
        self.p = p = Garden()
        p.grip, p.rake = hand_binding(world.hand, self.device), hand_binding(world.rake, self.device)
        p.mark, p.rake_home = wp.vec3(*world.crown_mark), wp.vec3(*world.rake_home)
        p.rake_bed = wp.vec3(*(np.array([NEW_X + 0.021, 0.034, BENCH + 0.0245]) - world.rake_skin))
        p.plant = soil.root_id
        self.planter = world.model.body("planter").id
        p.new_x, p.bench, p.start_z = NEW_X, BENCH, world.initial_z
        self.banked = ~soil.source & (soil.rest[:, 1] > 0.018)
        grains, bonds = len(soil.ids), len(soil.bound_ids)
        particle_of = np.full(world.model.ngeom, -1, np.int32)
        for i, name in enumerate(soil.names):
            for suffix in ("_a", "_b"):
                particle_of[world.model.geom(name + suffix).id] = i
        pads = [int(k.startswith(world.rake.prefix) and k.endswith("_contact")) for k in world.geom_names]
        bond_of = np.full(grains, -1, np.int32)
        bond_of[soil.bound_ids] = np.arange(bonds)
        p.damping = soil.params.fiber_damping_N_s_m
        p.stiffness = soil.params.fiber_longitudinal_N_m
        p.source_count = int(soil.source.sum())
        with wp.ScopedDevice(self.device):
            p.particles = wp.array(soil.ids, dtype=int)
            p.source = wp.array(soil.source, dtype=int)
            p.banked = wp.array(self.banked, dtype=int)
            p.height = wp.array(soil.rest[:, 2].copy(), dtype=float)
            p.particle_of = wp.array(particle_of, dtype=int)
            p.rake_pad = wp.array(pads, dtype=int)
            p.bond_of = wp.array(bond_of, dtype=int)
            p.bound = wp.array(soil.bound_ids, dtype=int)
            p.arms = wp.array(soil.anchor_local[soil.edges[:, 0]], dtype=wp.vec3)
            p.lengths = wp.array(soil.rest_lengths, dtype=float)
            p.limits = wp.array(soil.break_at, dtype=float)
            self.offset = wp.full(self.n, world.offset, dtype=float)
            self.initial = Record()
            self.initial.pick = wp.vec3(*world.grasp)
            self.state = wp.full(self.n, self.initial, dtype=Record)
            self.clods = wp.zeros((self.n, grains), dtype=Clod)
            self.damage = wp.zeros((self.n, bonds), dtype=float)
            self.reactions = wp.zeros((self.n, bonds), dtype=wp.spatial_vector)
            self.loaded = wp.zeros((self.n, grains), dtype=int)
            self.carried = wp.zeros(self.n, dtype=int)

    def reset_task(self):
        self.state.fill_(self.initial)
        for buf in (self.clods, self.damage, self.reactions, self.loaded, self.carried):
            buf.zero_()

    def command(self):
        d = self.rigid.data
        wp.launch(_roots, self.damage.shape, inputs=[self.p, self.damage, self.reactions,
                  d.xpos, d.xmat, d.xipos, d.cvel, d.xfrc_applied], device=self.device)
        wp.launch(_command, self.n, inputs=[self.p, self.stages, self.state, self.offset,
                  d.xpos, d.xmat, d.ctrl, self.reactions, d.xfrc_applied], device=self.device)

    integrated_loads = True

    def collect_loads(self):
        super().collect_loads()
        d = self.rigid.data
        self.loaded.zero_()
        self.carried.zero_()
        c = d.contact
        wp.launch(_contacts, d.naconmax, inputs=[self.p, d.nacon, c.worldid, c.geom,
                  c.efc_address, d.efc.force, self.loaded], device=self.device)

    def feedback(self):
        d = self.rigid.data
        wp.launch(_soil, self.clods.shape, inputs=[self.p, self.stages, self.clods, self.damage,
                  d.xpos, d.cvel, self.loaded, self.carried], device=self.device)
        wp.launch(_observe, self.n, inputs=[self.p, self.stages, self.state, self.loads,
                  d.xpos, d.cvel, self.carried], device=self.device)

    def read_visible(self):
        self.world.visible = (self.state[:1].numpy()[0], self.clods[:1].numpy()[0], self.damage[:1].numpy()[0])

    def reports(self):
        d = self.rigid.data
        return [self.world.metrics(*row) for row in zip(
            self.stages.index.numpy(), d.xpos.numpy(), d.xmat.numpy(),
            self.state.numpy(), self.clods.numpy(), self.damage.numpy(),
        )]
