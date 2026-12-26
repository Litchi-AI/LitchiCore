"""Two-hand pump controls, finite chamber and fluid/rigid feedback on CUDA."""

from math import pi

import numpy as np
import warp as wp

from litchisim.engine.backend.cuda_hand import (
    Hand, HandSequence, Stages, age, anchor, blend, clamp3, drive, hand_binding, hand_contacts, transition,
)
from litchisim.engine.backend.custom import slender_jet as flow
from litchisim.engine.backend.custom.slender_jet import F, ZERO, Jet


@wp.struct
class Pump:
    guide: Hand
    press: Hand
    guide_center: wp.vec3
    guide_home: wp.vec3
    press_home: wp.vec3
    pad: wp.vec3
    counter_center: wp.vec2
    support_extent: wp.vec2
    lift: float
    offset: float
    nozzle: int
    piston: int
    donor: int
    q: int
    dof: int
    area: F
    capacity: F
    outlet_area: F
    resistance: float
    rho: float


@wp.struct
class Meter:
    alignment: wp.vec3
    guide_exit: wp.vec3
    press_exit: wp.vec3
    nozzle: wp.vec3
    ticks: int
    stroke: int
    flowing: int
    previous: float
    liquid: F
    chamber: F
    emitted: F
    strokes: int
    guided: int
    guide_hold_s: float
    peak_lift: float
    peak: float
    settled: float
    left_counter: int


@wp.func
def _aim(p: Pump, nozzle: wp.vec3, receiver: wp.vec3, rotation: wp.mat33):
    mouth = receiver + rotation * wp.vec3(0.0, 0.0, 0.102)
    return wp.vec3(nozzle[0] + p.offset - mouth[0], nozzle[1] - mouth[1], 0.0)


@wp.kernel
def _control(
    p: Pump, stages: Stages, jet: Jet, state: wp.array(dtype=Meter), stroke: wp.array(dtype=float),
    xp: wp.array2d(dtype=wp.vec3), xm: wp.array2d(dtype=wp.mat33), gp: wp.array2d(dtype=wp.vec3),
    qvel: wp.array2d(dtype=float), ctrl: wp.array2d(dtype=float), force: wp.array2d(dtype=float),
):
    e = wp.tid()
    s = stages.index[e]
    t = float(age(e, stages))
    r = state[e]
    if (s == 0 and t > 0.92) or (s >= 1 and s <= 4):
        err = _aim(p, gp[e, p.nozzle], xp[e, jet.receiver], xm[e, jet.receiver])
        r.alignment = clamp3(r.alignment + clamp3(9.0 * err, 0.060) * float(stages.dt), 0.030)
    center = p.guide_center + r.alignment
    g = center + wp.vec3(0.0, 0.0, p.lift)
    closure = float(0.85)
    if s == 0:
        g = wp.lerp(p.guide_home, center, blend(t, 0.70))
        g[2] += p.lift * blend(t - 0.92, 0.53)
        closure *= blend(t - 0.57, 0.30)
    elif s == 5:
        g = wp.lerp(r.guide_exit, center, blend(t, 0.52))
        closure *= 1.0 - blend(t - 0.55, 0.26)
        g = wp.lerp(g, p.guide_home, blend(t - 0.83, 0.45))
    ident = wp.identity(n=3, dtype=float)
    drive(e, ctrl, p.guide, g, closure, ident, wp.vec3())
    pad = xp[e, p.donor] + wp.vec3(-0.006, 0.0, 0.199) - p.pad
    high = pad + wp.vec3(0.0, 0.0, 0.031)
    target = wp.lerp(high, p.press_home, blend(t, 0.5))
    if s == 1 or s == 3:
        target = wp.lerp(high, pad - wp.vec3(0.0, 0.0, stroke[e]), blend(t, 0.54))
    elif s == 2 or s == 4:
        target = wp.lerp(r.press_exit, high, blend(t, 0.50))
    elif s == 0:
        target = wp.lerp(p.press_home, high, blend(t, 0.60))
    drive(e, ctrl, p.press, target, 0.55, ident, wp.vec3())
    force[e, p.dof] = -float(p.area * p.area) * p.resistance * wp.max(0.0, qvel[e, p.dof])
    state[e] = r


@wp.kernel
def _meter(
    p: Pump, stages: Stages, jet: Jet, state: wp.array(dtype=Meter), qpos: wp.array2d(dtype=float),
    gp: wp.array2d(dtype=wp.vec3), gm: wp.array2d(dtype=wp.mat33),
    cvel: wp.array2d(dtype=wp.spatial_vector), com: wp.array2d(dtype=wp.vec3),
    level: wp.array(dtype=float),
):
    e = wp.tid()
    r = state[e]
    travel = wp.clamp(qpos[e, p.q], 0.0, 0.0155)
    swept = p.area * (F(travel) - F(r.previous))
    r.previous = travel
    amount = wp.min(wp.max(swept, ZERO), r.chamber)
    refill = wp.min(wp.min(wp.max(-swept, ZERO), r.liquid), wp.max(ZERO, p.capacity - r.chamber))
    r.chamber += refill - amount
    r.liquid -= refill
    axis = gm[e, p.nozzle] * wp.vec3(0.0, 0.0, 1.0)
    pos = gp[e, p.nozzle]
    r.nozzle = pos - 0.004 * axis
    if amount > ZERO:
        if r.flowing == 0:
            r.stroke += 1
        v = cvel[e, p.piston]
        speed = wp.spatial_bottom(v) + wp.cross(wp.spatial_top(v), pos - com[e, p.donor])
        speed -= axis * float(amount / (stages.dt * p.outlet_area))
        flow.emit(jet, e, r.ticks, r.stroke, amount, r.nozzle, speed)
        r.emitted += amount
    r.flowing = int(amount > ZERO)
    r.ticks += 1
    level[e] = jet.bottom + float(jet.captured[e]) / jet.area
    state[e] = r


@wp.kernel
def _observe(
    p: Pump, stages: Stages, jet: Jet, state: wp.array(dtype=Meter), loads: wp.array2d(dtype=float),
    xp: wp.array2d(dtype=wp.vec3), xm: wp.array2d(dtype=wp.mat33), gp: wp.array2d(dtype=wp.vec3),
    force: wp.array2d(dtype=wp.spatial_vector),
):
    e = wp.tid()
    stages.clock[e] += stages.dt
    s = stages.index[e]
    t = float(age(e, stages))
    r = state[e]
    weight = -9.81 * p.rho * float(jet.captured[e])
    force[e, jet.receiver] = wp.spatial_vector(0.0, 0.0, weight, 0.0, 0.0, 0.0)
    held = loads[e, 0] > 0.0 and loads[e, 1] > 0.0
    touched = loads[e, 0] + loads[e, 1] + loads[e, 2] > 0.0
    pushed = loads[e, 3] + loads[e, 4] + loads[e, 5] > 0.0
    receiver = xp[e, jet.receiver]
    r.peak = wp.max(r.peak, r.previous)
    if touched:
        r.guided = 1
    # The analytic top only represents the footprint of the counter.
    # Reject the episode if the base could have crossed an edge.
    if (wp.abs(receiver[0] - p.counter_center[0]) > p.support_extent[0]
            or wp.abs(receiver[1] - p.counter_center[1]) > p.support_extent[1]):
        r.left_counter = 1
    r.peak_lift = wp.max(r.peak_lift, receiver[2])
    if (s == 1 or s == 3) and held and receiver[2] > 0.025:
        r.guide_hold_s += float(stages.dt)
    if s == 0 and held and receiver[2] > 0.031 and t > 1.50:
        if wp.length(_aim(p, gp[e, p.nozzle], receiver, xm[e, jet.receiver])) < 0.003:
            transition(e, stages)
    elif s == 1 or s == 3:
        if pushed and t > 0.53 and r.previous > 0.011:
            r.strokes += 1
            r.press_exit = anchor(e, p.press, xp, xm)
            transition(e, stages)
    elif (s == 2 or s == 4) and t > 0.50 and r.previous < 0.0012 and not pushed:
        if s == 4:
            r.guide_exit = anchor(e, p.guide, xp, xm)
        transition(e, stages)
    elif s == 5:
        if not touched and not pushed and loads[e, 6] > 0.0 and float(jet.captured[e]) > 1.2e-6:
            r.settled += float(stages.dt)
        else:
            r.settled = 0.0
    state[e] = r


class PumpBatch(HandSequence):
    integrated_loads = True

    def __init__(self, world, cfg):
        groups = hand_contacts(world.guide, world.walls) + hand_contacts(world.press, {"pump_pad"})
        groups.append([("receiver_base", "receiver_support")])
        super().__init__(world, cfg, groups, stages=6, contacts=128, rows=384)
        self.p = p = Pump()
        desk = world.model.geom("counter")
        base = world.model.geom("receiver_base")
        reach = np.hypot(base.size[0], base.size[1] + abs(base.pos[2]))
        p.counter_center = wp.vec2(*desk.pos[:2])
        p.support_extent = wp.vec2(*(desk.size[:2] - reach))
        p.guide = hand_binding(world.guide, self.device)
        p.press = hand_binding(world.press, self.device)
        p.guide_center, p.guide_home = wp.vec3(*world.guide_center), wp.vec3(*world.guide_home)
        p.press_home, p.pad = wp.vec3(*world.press_home), wp.vec3(*world.pad)
        p.lift, p.offset = world.lift, world.offset
        p.nozzle = world.model.geom("nozzle").id
        p.piston = world.model.body("piston").id
        p.donor = world.model.body("donor").id
        p.q = int(world.model.joint("piston_travel").qposadr[0])
        p.dof = int(world.dof)
        p.area, p.capacity = world.area, world.chamber
        p.outlet_area = pi * world.jet.outlet_radius**2
        p.resistance, p.rho = world.resistance, world.rho
        self.stroke = wp.full(self.n, world.stroke, dtype=float, device=self.device)
        self.initial = Meter()
        self.initial.chamber, self.initial.liquid = world.chamber, world.liquid
        self.state = wp.full(self.n, self.initial, dtype=Meter, device=self.device)
        self.level = wp.zeros(self.n, dtype=float, device=self.device)
        self.jet = flow.allocate(
            self.n, int(np.ceil(0.4 / self.rigid.dt)), self.device,
            receiver=world.model.body("receiver").id, mouth=world.jet.mouth_z,
            aperture=0.0118, bottom=0.004, radius=world.jet.inner_radius, floor=0.0004,
        )

    def reset_task(self):
        self.state.fill_(self.initial)
        self.level.zero_()
        flow.reset(self.jet)

    def command(self):
        d = self.rigid.data
        wp.launch(_control, self.n, inputs=[self.p, self.stages, self.jet, self.state, self.stroke,
                  d.xpos, d.xmat, d.geom_xpos, d.qvel, d.ctrl, d.qfrc_applied], device=self.device)

    def feedback(self):
        d = self.rigid.data
        wp.launch(_meter, self.n, inputs=[self.p, self.stages, self.jet, self.state, d.qpos,
                  d.geom_xpos, d.geom_xmat, d.cvel, d.subtree_com, self.level], device=self.device)
        wp.launch(flow.advect, self.jet.amount.shape, inputs=[self.jet, self.rigid.dt,
                  d.xpos, d.xmat, self.level], device=self.device)
        wp.launch(_observe, self.n, inputs=[self.p, self.stages, self.jet, self.state, self.loads,
                  d.xpos, d.xmat, d.geom_xpos, d.xfrc_applied], device=self.device)

    def read_visible(self):
        jet = self.world.jet
        r = self.state[:1].numpy()[0]
        self.world.visible = r
        self.world.liquid, self.world.chamber = float(r["liquid"]), float(r["chamber"])
        jet.nozzle, jet.stroke, jet.flowing = r["nozzle"], int(r["stroke"]), bool(r["flowing"])
        jet.emitted = float(r["emitted"])
        jet.collected = float(self.jet.captured[:1].numpy()[0])
        jet.spilled = float(self.jet.lost[:1].numpy()[0])
        jet.spill_moment = self.jet.moment[:1].numpy()[0]
        amounts = self.jet.amount[:1].numpy()[0]
        # Present the live portion of the ring in emission order to the renderer.
        order = np.roll(np.arange(len(amounts)), -int(r["ticks"]) % len(amounts))
        ids = order[amounts[order] > 0]
        jet.volumes = amounts[ids]
        jet.points = self.jet.position[:1].numpy()[0, ids]
        jet.pulse = self.jet.pulse[:1].numpy()[0, ids]

    def reports(self):
        overflow = np.flatnonzero(self.jet.overflow.numpy())
        if len(overflow):
            raise RuntimeError(f"unresolved jet sections in world {overflow[0]}")
        pos = self.rigid.data.xpos.numpy()[:, self.jet.receiver, 0]
        upright = self.rigid.data.xmat.numpy()[:, self.jet.receiver, 2, 2]
        return [self.world.metrics(*row) for row in zip(
            self.state.numpy(), pos, upright, self.jet.captured.numpy(), self.jet.lost.numpy(),
            self.jet.amount.numpy().sum(axis=1),
        )]
