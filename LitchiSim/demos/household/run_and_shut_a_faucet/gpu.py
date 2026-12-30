"""Contact-driven faucet with per-world ballistic flight and drain accounting."""

import math

import numpy as np
import warp as wp

from litchisim.engine.backend.cuda_hand import (
    Hand, HandSequence, Stages, age, anchor, drive, hand_binding, hand_contacts, rotate, scurve, transition,
)
from litchisim.engine.backend.custom.hydraulics_batch import liquid_orifice_flow
from litchisim.engine.backend.custom.hydraulics_controls import reset_mask, reset_rigid

from .basin import DRAIN_Z, NOZZLE

F = wp.float64


@wp.struct
class Tap:
    hand: Hand
    home: wp.vec3
    origin: wp.vec3
    pivot: wp.vec3
    arm: wp.vec3
    full: float
    joint: int
    drop: F
    area: F
    resistance: F


@wp.struct
class Discharge:
    start: wp.vec3
    last: float
    regrasp: float
    max_angle: float
    rate: F
    max_rate: F
    thrust: F
    emitted: F
    drained: F
    open_free: F
    shut_free: F
    open_impulse: F
    close_impulse: F
    ticks: int
    flying: int
    pulse: int
    invalid: int


@wp.struct
class Parcel:
    amount: F
    speed: F
    pulse: int
    born: int
    lands: int


@wp.struct
class Arrival:
    amount: F
    count: int


@wp.kernel
def _command(p: Tap, stages: Stages, data: wp.array(dtype=Discharge), fraction: wp.array(dtype=float),
             external: wp.array(dtype=wp.bool), actions: wp.array2d(dtype=float), ctrl: wp.array2d(dtype=float)):
    e = wp.tid()
    s, t, d = stages.index[e], float(age(e, stages)), data[e]
    a, c = float(0.), float(0.)
    goal = p.origin
    if external[e]:
        goal = wp.vec3(actions[e, 0], actions[e, 1], actions[e, 2])
        a = actions[e, 3]
        c = actions[e, 4]
    elif s == 0:
        goal = wp.lerp(p.home, p.origin, scurve(t, 0.54))
    elif s == 1:
        c = 0.89 * scurve(t, 0.30)
    elif s == 2 or s == 6:
        target = p.full
        if s == 6:
            target = d.regrasp * (1. - fraction[e]) - 0.020 * fraction[e]
        a = wp.lerp(d.last, target, scurve(t, 0.72))
        goal = p.pivot + rotate(wp.vec3(0., 0., a)) * p.arm
        c = 0.89
    elif s == 3:
        a = d.last
        goal = d.start + wp.vec3(0., -0.012, 0.065) * scurve(t - 0.25, 0.34)
        c = 0.89 * (1. - scurve(t, 0.24))
    elif s == 4 or s == 5:
        a = d.regrasp
        goal = p.pivot + rotate(wp.vec3(0., 0., a)) * p.arm
        if s == 4:
            goal = wp.lerp(d.start, goal, scurve(t, 0.41))
        else:
            c = 0.89 * scurve(t, 0.30)
    else:
        a = d.last
        goal = d.start + wp.vec3(-0.045, -0.015, 0.088) * scurve(t - 0.23, 0.46)
        c = 0.89 * (1. - scurve(t, 0.22))
    angles = wp.vec3(0., 0., a)
    drive(e, ctrl, p.hand, goal, c, rotate(angles), angles)


@wp.kernel
def _advance(p: Tap, stages: Stages, data: wp.array(dtype=Discharge), pressure: wp.array(dtype=F),
             q: wp.array2d(dtype=float), xp: wp.array2d(dtype=wp.vec3), xm: wp.array2d(dtype=wp.mat33),
             loads: wp.array2d(dtype=float), parcels: wp.array2d(dtype=Parcel),
             arrivals: wp.array2d(dtype=Arrival), trace: wp.array(dtype=F)):
    e = wp.tid()
    s, d, dt = stages.index[e], data[e], stages.dt
    stages.clock[e] += dt
    t = float(age(e, stages))
    angle = q[e, p.joint]
    d.max_angle = wp.max(d.max_angle, angle)
    opening = wp.clamp((F(angle) - F(.045)) / F(1.255), F(0.), F(1.))
    # A free outlet can emit water but cannot draw water back out of air.
    # The reaction acts on the fixed spout, not the cartridge hinge.
    if not wp.isfinite(pressure[e]):
        d.invalid = 1
    rate = liquid_orifice_flow(wp.max(pressure[e], F(0.)), F(9.e-6) * opening,
                               F(.66), F(998.), p.resistance)
    if e == 0 and d.ticks < trace.shape[0]:
        trace[d.ticks] = rate
    d.max_rate = wp.max(d.max_rate, rate)
    speed = rate / p.area
    d.thrust = F(998.) * rate * speed
    # FreeJet emits and then advances one dt. Schedule the first sample
    # crossing the horizontal drain using the exact ballistic travel time.
    slots = parcels.shape[1]
    k = d.ticks % slots
    if rate > F(0.):
        if d.rate == F(0.):
            d.pulse += 1
        travel = F(2.) * p.drop / (speed + wp.sqrt(speed*speed + F(19.62) * p.drop))
        packet = Parcel()
        packet.born = d.ticks
        packet.lands = d.ticks + wp.max(1, int(wp.ceil(travel / dt)))
        packet.speed = speed
        packet.amount = rate * dt
        packet.pulse = d.pulse
        parcels[e, k] = packet
        j = (packet.lands - 1) % slots
        due = arrivals[e, j]
        due.amount += packet.amount
        due.count += 1
        arrivals[e, j] = due
        d.flying += 1
        d.emitted += packet.amount
    d.rate = rate
    d.drained += arrivals[e, k].amount
    d.flying -= arrivals[e, k].count
    arrivals[e, k] = Arrival()
    d.ticks += 1
    force = loads[e, 0] + loads[e, 1] + loads[e, 2]
    loaded = loads[e, 0] > 0. and loads[e, 1] > 0.
    free = force == 0. and loads[e, 3] == 0.
    if s == 2:
        d.open_impulse += F(force) * dt
    if s == 6:
        d.close_impulse += F(force) * dt
    if angle > 1.0 and free and rate > F(3.e-5):
        d.open_free += dt
    if s == 7 and free and rate == F(0.) and d.flying == 0:
        d.shut_free += dt
    else:
        d.shut_free = F(0.)
    advance = ((s == 0 and t > .58) or (s == 1 and t > .33 and loaded)
               or (s == 2 and t > .74 and angle > 1.05 and loaded)
               or (s == 4 and t > .43) or (s == 5 and t > .33 and loaded)
               or (s == 6 and t > .78))
    if s == 3 and t > .86 and free and d.open_free > F(.26):
        d.regrasp = angle
        advance = True
    if advance:
        d.start = anchor(e, p.hand, xp, xm)
        d.last = angle
        transition(e, stages)
    data[e] = d


@wp.kernel
def _reset(mask: wp.array(dtype=wp.bool), stages: Stages, state: wp.array(dtype=Discharge),
           loads: wp.array2d(dtype=float), parcels: wp.array2d(dtype=Parcel), arrivals: wp.array2d(dtype=Arrival)):
    e, j = wp.tid()
    if mask[e]:
        parcels[e, j] = Parcel()
        arrivals[e, j] = Arrival()
        if j == 0:
            state[e] = Discharge()
            stages.index[e] = 0
            stages.clock[e] = F(0.)
            for i in range(8):
                stages.entered[e, i] = F(0.)
            for i in range(4):
                loads[e, i] = 0.


class FaucetBatch(HandSequence):
    """External actions are wrist anchor xyz, yaw and closure in SI units."""

    integrated_loads = True

    def __init__(self, world, cfg):
        channels = hand_contacts(world.hand, world.parts)
        channels += [sum(hand_contacts(world.hand, ("left_cap",)), [])]
        sim = dict(cfg["sim"])
        sim.setdefault("device", cfg.get("device", "cuda:0"))
        super().__init__(world, dict(cfg, sim=sim), channels, stages=8, contacts=96, rows=320)
        p = self.p = Tap()
        p.hand = hand_binding(world.hand, self.device)
        p.home, p.origin = wp.vec3(*world.home), wp.vec3(*world.origin)
        p.pivot, p.arm = wp.vec3(*world.pivot), wp.vec3(*world.arm)
        p.full, p.joint = world.open_angle, int(world.model.joint("cartridge").qposadr[0])
        p.drop, p.area = float(NOZZLE[2] - DRAIN_Z), math.pi * world.jet.outlet_radius**2
        p.resistance = world.resistance
        slots = math.ceil(math.sqrt(2 * p.drop / 9.81) / self.rigid.dt) + 1
        with wp.ScopedDevice(self.device):
            self.state = wp.zeros(self.n, dtype=Discharge)
            self.parcels = wp.zeros((self.n, slots), dtype=Parcel)
            self.arrivals = wp.zeros((self.n, slots), dtype=Arrival)
            self.pressure = wp.full(self.n, world.pressure, dtype=F)
            self.fraction = wp.full(self.n, world.fraction, dtype=float)
            self.external = wp.zeros(self.n, dtype=wp.bool)
            self.actions = wp.zeros((self.n, 5), dtype=float)
            self.trace = wp.zeros(round(cfg["sim"]["duration"] / self.rigid.dt), dtype=F)

    def _advance(self):
        d = self.rigid.data
        wp.launch(_command, self.n, inputs=[self.p, self.stages, self.state, self.fraction, self.external,
                  self.actions, d.ctrl], device=self.device)
        self.rigid.integrate()
        self.rigid.check_step()
        self.collect_loads()
        self.rigid.solver.kinematics()
        wp.launch(_advance, self.n, inputs=[self.p, self.stages, self.state, self.pressure, d.qpos,
                  d.xpos, d.xmat, self.loads, self.parcels, self.arrivals, self.trace], device=self.device)

    def reset(self, mask=None):
        selected = reset_mask(mask, self.n, self.device)
        reset_rigid(self.rigid, selected, self.initial_ctrl)
        wp.launch(_reset, self.parcels.shape, inputs=[selected, self.stages, self.state, self.loads,
                  self.parcels, self.arrivals], device=self.device)
        self.rigid.solver.kinematics()
        self.results.clear()
        self.failures.clear()

    def read_visible(self):
        w = self.world
        r = self.visible = self.state[:1].numpy()[0]
        w.data.time = int(r["ticks"]) * self.rigid.dt
        for key in ("max_angle", "open_free", "shut_free", "open_impulse", "close_impulse",
                    "rate", "drained", "max_rate", "thrust"):
            setattr(w, key, float(r[key]))
        w.jet.emitted, w.jet.stroke = float(r["emitted"]), int(r["pulse"])
        w.jet.nozzle, w.jet.flowing = NOZZLE.copy(), w.rate > 0.
        a = self.parcels[:1].numpy()[0]
        a = np.sort(a[a["lands"] > r["ticks"]], order="born")
        elapsed = self.rigid.dt * (r["ticks"] - a["born"])
        w.jet.points = np.tile(NOZZLE, (len(a), 1))
        w.jet.points[:, 2] -= elapsed * (a["speed"] + 4.905 * elapsed)
        w.jet.velocity = np.zeros_like(w.jet.points)
        w.jet.velocity[:, 2] = -a["speed"] - 9.81 * elapsed
        w.jet.volumes, w.jet.pulse = a["amount"], a["pulse"]

    def reports(self):
        state = self.state.numpy()
        parcels = self.parcels.numpy()
        flying = parcels["lands"] > state["ticks"][:, None]
        if np.any(state["invalid"]) or not np.array_equal(flying.sum(1), state["flying"]):
            raise RuntimeError("invalid pressure or inconsistent airborne parcel count")
        airborne = (parcels["amount"] * flying).sum(1)
        angles = self.rigid.data.qpos.numpy()[:, self.p.joint]
        return [self.world.metrics(stage, row, angle, volume) for stage, row, angle, volume in zip(
            self.stages.index.numpy(), state, angles, airborne, strict=True)]
