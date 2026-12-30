"""Batched hand feed, die-backed failure and chip release in the native punch."""

import numpy as np
import warp as wp

from litchisim.engine.backend.cuda_hand import (
    Hand, HandSequence, Stages, age, anchor, blend, drive, hand_binding, hand_contacts, transition,
)
from litchisim.engine.backend.custom.fracture_shell import _damage_value


@wp.struct
class Die:
    feed: Hand
    press: Hand
    feed_home: wp.vec3
    lever_home: wp.vec3
    feed_tip: wp.vec3
    contact: wp.vec3
    mark: wp.vec3
    centers: wp.vec3
    row: float
    half: float
    lever: int
    ram: int
    sheet: int
    panel: int
    edge: int
    edge_half: wp.vec3
    deck_front_y: float
    desk: wp.vec3
    desk_half: wp.vec3
    base: int
    tail: int
    webs: wp.vec3i
    chips: wp.vec3i
    pins: wp.vec3i
    rims: wp.vec3i


@wp.struct
class Paper:
    feed_exit: wp.vec3
    lever_exit: wp.vec3
    park: wp.vec3
    feed_height: float
    pull_time: float
    retreat_time: float
    edge_clearance: float
    feed_load: float
    panel_load: float
    damage: wp.vec3
    peak: wp.vec3
    offsets: wp.vec3
    gaps: wp.vec3
    cut: int
    tray: int
    fed: int
    worked: int
    distance: float
    lever: float
    stable: float
    relative: wp.vec3
    off_table: int


@wp.kernel
def _control(
    p: Die, stages: Stages, state: wp.array(dtype=Paper), depth: wp.array(dtype=float),
    xp: wp.array2d(dtype=wp.vec3), xm: wp.array2d(dtype=wp.mat33), ctrl: wp.array2d(dtype=float),
):
    e = wp.tid()
    s = stages.index[e]
    t = float(age(e, stages))
    r = state[e]
    mark = xp[e, p.tail] + xm[e, p.tail] * p.mark
    hand = r.feed_exit
    if s == 0:
        touch = wp.vec3(0.0, -0.202, mark[2] - 0.0038) - p.feed_tip
        hand = wp.lerp(p.feed_home, touch, blend(t, 0.55))
        hand[1] += 0.049 * blend(t - 0.62, 0.76)
    elif s == 3:
        # Slip on the feed stroke leaves little paper behind the finger.
        # Lift, move farther onto the tail and take up load before pulling.
        shift = 0.018 * blend(t - 0.10, 0.15)
        mark += xm[e, p.tail] * wp.vec3(0.0, shift, 0.0)
        hand[1] += shift - 0.152 * blend(r.pull_time, 1.34)
        hand[2] += mark[2] - r.feed_height
        hand[2] += 0.012 * (blend(t, 0.12) - blend(t - 0.23, 0.12))
    elif s == 4:
        up = r.park + wp.vec3(0.0, 0.0, 0.018 * blend(t, 0.15))
        away = p.feed_home + wp.vec3(-0.105, -0.045, 0.040)
        hand = wp.lerp(up, away, blend(r.retreat_time, 0.50))
    ident = wp.identity(n=3, dtype=float)
    drive(e, ctrl, p.feed, hand, 0.55, ident, wp.vec3())
    high = p.contact + wp.vec3(0.0, 0.0, 0.040)
    aim = p.lever_home + wp.vec3(0.065, 0.018, 0.042)
    if s == 0:
        aim = wp.lerp(p.lever_home, high, blend(t, 0.55))
    elif s == 1:
        aim = wp.lerp(high, p.contact - wp.vec3(0.0, 0.0, depth[e]), blend(t, 0.65))
    elif s == 2:
        aim = wp.lerp(r.lever_exit, high, blend(t, 0.47))
    elif s == 3:
        aim = wp.lerp(high, aim, blend(t, 0.55))
    drive(e, ctrl, p.press, aim, 0.55, ident, wp.vec3())


@wp.kernel
def _observe(
    p: Die, stages: Stages, state: wp.array(dtype=Paper), loads: wp.array2d(dtype=float),
    xp: wp.array2d(dtype=wp.vec3), xm: wp.array2d(dtype=wp.mat33), gp: wp.array2d(dtype=wp.vec3),
    q: wp.array2d(dtype=float), active: wp.array2d(dtype=wp.bool),
):
    e = wp.tid()
    stages.clock[e] += stages.dt
    s = stages.index[e]
    r = state[e]
    inv = wp.transpose(xm[e, p.base])
    sheet = xp[e, p.sheet]
    rot = xm[e, p.sheet]
    rel = inv * (sheet - xp[e, p.base])
    r.relative = rel
    # Include the farthest corner of the rotated sheet, even on failed feeds.
    edge = inv * (gp[e, p.edge] - xp[e, p.base])
    axes = inv * rot
    extent = float(0.0)
    for j in range(3):
        extent += wp.abs(axes[1, j]) * p.edge_half[j]
    r.edge_clearance = p.deck_front_y - (edge[1] + extent)
    # A sheet that fell off the desk can also cross the withdrawal line.
    # The articulated sheet's body origin is outside the contact panel.
    center = gp[e, p.panel] - p.desk
    if (wp.abs(center[0]) > p.desk_half[0] or wp.abs(center[1]) > p.desk_half[1]
            or center[2] < p.desk_half[2] - p.half):
        r.off_table = 1
    r.lever = wp.max(r.lever, q[e, p.lever])
    r.feed_load = loads[e, 0] + loads[e, 1] + loads[e, 2]
    r.panel_load = loads[e, 3] + loads[e, 4] + loads[e, 5]
    feed = r.feed_load > 0.0
    panel = r.panel_load > 0.0
    if feed:
        r.fed = 1
    if s == 1 and panel:
        r.worked = 1
    r.distance = wp.max(r.distance, rel[1] + 0.120)
    normal = xm[e, p.base] * wp.vec3(0.0, 0.0, 1.0)
    peak = r.peak
    gaps = r.gaps
    offsets = r.offsets
    damage = r.damage
    tray = int(0)
    for i in range(3):
        load = loads[e, 6+i]
        if damage[i] < 1.0 and load > 0.0:
            die = gp[e, p.webs[i]] + 0.0035 * normal
            rim = sheet + rot * wp.vec3(p.centers[i], p.row, -p.half)
            gap = wp.dot(rim - die, normal)
            if gap <= 0.0009:
                peak[i] = wp.max(peak[i], load)
                chip = xp[e, p.chips[i]]
                local = wp.transpose(rot) * (chip - sheet)
                opening = wp.max(-local[2], load / 16000.0)
                damage[i] = wp.max(damage[i], _damage_value(opening, 0.000025, 0.00014))
                if damage[i] >= 1.0:
                    gaps[i] = gap
                    if s == 1 and panel:
                        r.cut += 1
                    delta = inv * (chip - gp[e, p.pins[i]])
                    offsets[i] = wp.length(wp.vec2(delta[0], delta[1]))
                    active[e, p.rims[i]] = False
        if damage[i] >= 1.0 and loads[e, 9+i] > 0.0:
            tray += 1
    r.damage = damage
    r.peak = peak
    r.gaps = gaps
    r.offsets = offsets
    r.tray = tray
    # Leave room for elastic recoil between releasing the feed and engaging the pins.
    if s == 0 and r.fed == 1 and wp.abs(rel[1] + 0.0778) < 0.00020 and wp.abs(rel[0]) < 0.003:
        r.feed_exit = anchor(e, p.feed, xp, xm)
        r.feed_height = (xp[e, p.tail] + xm[e, p.tail] * p.mark)[2]
        transition(e, stages)
    elif s == 1 and wp.min(damage[0], wp.min(damage[1], damage[2])) >= 1.0 and r.worked == 1:
        r.lever_exit = anchor(e, p.press, xp, xm)
        transition(e, stages)
    elif s == 2 and float(age(e, stages)) > 0.46 and not panel and q[e, p.ram] < 0.003:
        transition(e, stages)
    elif s == 3 and float(age(e, stages)) >= 0.35:
        if feed or r.pull_time > 0.0:
            r.pull_time += float(stages.dt)
        if feed and edge[1] + extent < p.deck_front_y - 0.001:
            r.park = anchor(e, p.feed, xp, xm)
            transition(e, stages)
    elif s == 4:
        # Keep the lateral target fixed until the fingertip is unloaded and clear.
        if not feed and anchor(e, p.feed, xp, xm)[2] > r.park[2] + 0.012:
            r.retreat_time += float(stages.dt)
        if not feed and not panel and tray == 3:
            r.stable += float(stages.dt)
        else:
            r.stable = 0.0
    state[e] = r


class PunchBatch(HandSequence):
    integrated_loads = True

    def __init__(self, world, cfg, centers, row, half, bend):
        groups = hand_contacts(world.feed, world.parts) + hand_contacts(world.press, {"press_panel"})
        groups.extend([[(f"punch_{i}", f"slug_{i}")] for i in range(3)])
        groups.extend([[("tray", f"slug_{i}")] for i in range(3)])
        super().__init__(world, cfg, groups, stages=5, contacts=160, rows=512, changes_constraints=True)
        self.p = p = Die()
        m = world.model
        desk = m.geom("desk")
        p.panel = m.geom("sheet_main").id
        edge = m.geom("sheet_edge")
        p.edge, p.edge_half = edge.id, wp.vec3(*edge.size)
        deck = m.geom("deck_front")
        p.deck_front_y = float(deck.pos[1] - deck.size[1])
        p.desk, p.desk_half = wp.vec3(*desk.pos), wp.vec3(*desk.size)
        p.feed = hand_binding(world.feed, self.device)
        p.press = hand_binding(world.press, self.device)
        p.feed_home, p.lever_home = wp.vec3(*world.feed_home), wp.vec3(*world.lever_home)
        p.feed_tip = wp.vec3(*world.feed_tip)
        p.contact = wp.vec3(*(np.array([0.045, -0.022, 0.086]) - world.press_tip))
        p.mark = wp.vec3(0.0, -0.082 - bend, half)
        p.centers, p.row, p.half = wp.vec3(*centers), row, half
        p.lever, p.ram = (int(m.joint(j).qposadr[0]) for j in ("lever", "ram_slide"))
        p.sheet, p.base, p.tail = (m.body(k).id for k in ("sheet", "base", "tail"))
        p.webs = wp.vec3i(*(m.geom(f"die_web_{i}").id for i in range(3)))
        p.chips = wp.vec3i(*(m.body(f"chip_{i}").id for i in range(3)))
        p.pins = wp.vec3i(*(m.geom(f"punch_{i}").id for i in range(3)))
        p.rims = wp.vec3i(*(m.equality(f"paper_rim_{i}").id for i in range(3)))
        self.depth = wp.full(self.n, world.depth, dtype=float, device=self.device)
        self.state = wp.zeros(self.n, dtype=Paper, device=self.device)

    def reset_task(self):
        self.state.zero_()

    def command(self):
        d = self.rigid.data
        wp.launch(_control, self.n, inputs=[self.p, self.stages, self.state, self.depth,
                  d.xpos, d.xmat, d.ctrl], device=self.device)

    def feedback(self):
        d = self.rigid.data
        wp.launch(_observe, self.n, inputs=[self.p, self.stages, self.state, self.loads,
                  d.xpos, d.xmat, d.geom_xpos, d.qpos, d.eq_active], device=self.device)

    def read_visible(self):
        self.world.visible = self.state[:1].numpy()[0]
        self.world.data.eq_active[:] = self.rigid.data.eq_active[:1].numpy()[0]

    def reports(self):
        return [self.world.metrics(int(s), r) for s, r in zip(self.stages.index.numpy(), self.state.numpy())]
