"""Device-side dexterous tracking and measured mallet impulses."""

import numpy as np
import warp as wp

from litchisim.engine.backend.cuda_hand import (
    Hand,
    HandSequence,
    Stages,
    age,
    anchor,
    clamp3,
    drive,
    hand_binding,
    hand_contacts,
    rotate,
    scurve,
    transition,
    xyz,
)
from .bars import THICKNESS


@wp.struct
class Instrument:
    hand: Hand
    home: wp.vec3
    grip: float
    head: int
    mallet: int
    phrase: wp.array(dtype=int)
    keys: wp.array(dtype=int)
    bar_id: wp.array(dtype=int)
    lengths: wp.array(dtype=float)
    radius: float


@wp.struct
class Tracking:
    start: wp.vec3
    offset: wp.vec3
    level: wp.vec3
    trim: wp.vec3
    hover_error: float
    last_angle: float
    start_angle: float
    gripped: float
    clear: float
    loft: float
    count: int


@wp.struct
class Hit:
    bar: int
    time: wp.float64
    last: wp.float64
    impulse: float
    moment: float


@wp.kernel
def _command(
    p: Instrument,
    stages: Stages,
    state: wp.array(dtype=Tracking),
    clearance: wp.array(dtype=float),
    points: wp.array2d(dtype=wp.vec3),
    rotations: wp.array2d(dtype=wp.mat33),
    ctrl: wp.array2d(dtype=float),
):
    e = wp.tid()
    s = stages.index[e]
    t = float(age(e, stages))
    if s == 0:
        aim0 = p.home + wp.vec3(0.0, 0.0, 0.012 * (1.0 - scurve(t, 0.35)))
        drive(
            e,
            ctrl,
            p.hand,
            aim0,
            p.grip * scurve(t - 0.36, 0.39),
            wp.identity(n=3, dtype=float),
            wp.vec3(),
        )
        return
    r = state[e]
    i = p.phrase[wp.min((s - 1) // 2, p.phrase.shape[0] - 1)]
    surface = points[e, p.keys[i]] + wp.vec3(0.0, 0.0, p.radius)
    high = surface + wp.vec3(0.0, 0.0, 0.049)
    angle = float(0.0)
    aim = high
    if s == 2 or s == 4 or s == 6:
        aim = wp.lerp(
            r.start, surface + wp.vec3(0.0, 0.0, clearance[e] - 0.010), scurve(t, 0.26)
        )
        angle = -0.14 * scurve(t, 0.26)
    elif s == 3 or s == 5 or s == 7:
        lifted = r.start + wp.vec3(0.0, 0.0, 0.055)
        if t < 0.31:
            aim = wp.lerp(r.start, lifted, scurve(t, 0.31))
            angle = r.start_angle * (1.0 - scurve(t, 0.31))
        elif s == 7:
            aim = wp.lerp(
                lifted, high + wp.vec3(0.028, -0.022, 0.026), scurve(t - 0.31, 0.45)
            )
        else:
            aim = wp.lerp(lifted, high, scurve(t - 0.31, 0.64))
    else:
        lift = r.start + wp.vec3(0.0, 0.0, 0.052)
        aim = wp.lerp(r.start, lift, scurve(t, 0.32))
        if t > 0.32:
            aim = wp.lerp(lift, high, scurve(t - 0.32, 0.70))
    rot = rotate(wp.vec3(angle, 0.0, 0.0))
    axis = rotations[e, p.mallet] * wp.vec3(1.0, 0.0, 0.0)
    error = wp.cross(axis, rot * wp.vec3(0.0, 1.0, 0.0))
    dt = float(stages.dt)
    r.level = clamp3(r.level + 1.7 * dt * error, 0.48)
    turn = rotate(r.level + 0.26 * error) * rot
    if s % 2 == 1:
        speed = clamp3(2.8 * (aim - points[e, p.head]), 0.030)
        r.trim = clamp3(r.trim + dt * speed, 0.023)
    ref = aim - rot * r.offset + r.trim
    r.last_angle = angle
    r.hover_error = wp.length(points[e, p.head] - high)
    drive(e, ctrl, p.hand, ref, p.grip, turn, xyz(turn))
    state[e] = r


@wp.kernel
def _impact(
    p: Instrument,
    dt: float,
    count: wp.array(dtype=int),
    worlds: wp.array(dtype=int),
    pairs: wp.array(dtype=wp.vec2i),
    addr: wp.array2d(dtype=int),
    force: wp.array2d(dtype=float),
    pos: wp.array(dtype=wp.vec3),
    points: wp.array2d(dtype=wp.vec3),
    axes: wp.array2d(dtype=wp.mat33),
    sums: wp.array3d(dtype=float),
):
    k = wp.tid()
    if k >= count[0]:
        return
    a = addr[k, 0]
    g = pairs[k]
    other = int(-1)
    if g[0] == p.head:
        other = g[1]
    elif g[1] == p.head:
        other = g[0]
    if a < 0 or a >= force.shape[1] or other < 0:
        return
    i = p.bar_id[other]
    e = worlds[k]
    impulse = force[e, a] * dt
    if i >= 0 and impulse >= 1.0e-7:
        along = axes[e, other] * wp.vec3(0.0, 1.0, 0.0)
        coord = wp.dot(pos[k] - points[e, other], along) / p.lengths[i]
        wp.atomic_add(sums, e, i, 0, impulse)
        wp.atomic_add(sums, e, i, 1, impulse * coord)


@wp.kernel
def _feedback(
    p: Instrument,
    stages: Stages,
    state: wp.array(dtype=Tracking),
    sums: wp.array3d(dtype=float),
    hits: wp.array2d(dtype=Hit),
    loads: wp.array2d(dtype=float),
    points: wp.array2d(dtype=wp.vec3),
    centers: wp.array2d(dtype=wp.vec3),
    rotations: wp.array2d(dtype=wp.mat33),
):
    e = wp.tid()
    r = state[e]
    now = stages.clock[e] + stages.dt
    stages.clock[e] = now
    if r.count > hits.shape[1]:
        return
    for i in range(p.keys.shape[0]):
        if sums[e, i, 0] > 0.0:
            h = Hit()
            if r.count > 0:
                h = hits[e, r.count - 1]
            if r.count == 0 or h.bar != i or float(now - h.last) >= 0.065:
                r.count += 1
                if r.count > hits.shape[1]:
                    state[e] = r
                    return
                h = Hit()
                h.bar = i
                h.time = now
            h.last = now
            h.impulse += sums[e, i, 0]
            h.moment += sums[e, i, 1]
            hits[e, r.count - 1] = h
    s = stages.index[e]
    t = float(age(e, stages))
    held = loads[e, 0] > 0.0 and loads[e, 1] > 0.0
    if held:
        r.gripped += float(stages.dt)
    change = bool(False)
    if s == 0 and t > 0.86 and held:
        r.offset = points[e, p.head] - anchor(e, p.hand, centers, rotations)
        change = True
    elif (
        (s == 1 or s == 3 or s == 5)
        and t > (1.30 if s == 1 else 1.01)
        and held
        and r.hover_error < 0.015
    ):
        change = True
    elif s == 2 or s == 4 or s == 6:
        recent = bool(False)
        if r.count > 0:
            last = hits[e, r.count - 1]
            recent = last.time >= stages.entered[e, s] and last.impulse > 0.00025
        change = recent or t > 0.36
    elif s == 7:
        highest = points[e, p.keys[0]][2]
        for j in range(1, p.keys.shape[0]):
            highest = wp.max(highest, points[e, p.keys[j]][2])
        r.loft = points[e, p.head][2] - highest - p.radius
        if r.loft > 0.026 and held:
            r.clear += float(stages.dt)
        else:
            r.clear = 0.0
    if change:
        r.start = points[e, p.head]
        r.start_angle = r.last_angle
        transition(e, stages)
    state[e] = r


class ChimeBatch(HandSequence):
    integrated_loads = True

    def __init__(self, world, cfg, phrase):
        super().__init__(
            world,
            cfg,
            hand_contacts(world.hand, {"shaft"}),
            stages=8,
            contacts=96,
            rows=384,
        )
        self.p = p = Instrument()
        p.hand = hand_binding(world.hand, self.device)
        p.home = wp.vec3(*world.home)
        p.grip = world.closure
        p.head = int(world.head_id)
        p.mallet = world.model.body("mallet").id
        p.radius = THICKNESS / 2 + 0.0125
        ids = np.full(world.model.ngeom, -1, dtype=np.int32)
        for geom, bar in world.bar_ids.items():
            ids[geom] = bar
        count = len(world.bars)
        with wp.ScopedDevice(self.device):
            p.keys = wp.array(
                [world.model.geom(f"key_{i}").id for i in range(count)], dtype=int
            )
            p.bar_id = wp.array(ids, dtype=int)
            p.lengths = wp.array([x[0] for x in world.bars], dtype=float)
            p.phrase = wp.array(phrase, dtype=int)
            self.clearance = wp.full(self.n, world.clearance, dtype=float)
            self.state = wp.zeros(self.n, dtype=Tracking)
            self.hits = wp.zeros((self.n, 32), dtype=Hit)
            self.sums = wp.zeros((self.n, count, 2), dtype=float)

    def reset_task(self):
        self.state.zero_()
        self.hits.zero_()
        self.sums.zero_()

    def command(self):
        d = self.rigid.data
        wp.launch(
            _command,
            self.n,
            inputs=[
                self.p,
                self.stages,
                self.state,
                self.clearance,
                d.geom_xpos,
                d.xmat,
                d.ctrl,
            ],
            device=self.device,
        )

    def after_solve(self):
        d = self.rigid.data
        c = d.contact
        self.sums.zero_()
        wp.launch(
            _impact,
            d.naconmax,
            inputs=[
                self.p,
                self.rigid.dt,
                d.nacon,
                c.worldid,
                c.geom,
                c.efc_address,
                d.efc.force,
                c.pos,
                d.geom_xpos,
                d.geom_xmat,
                self.sums,
            ],
            device=self.device,
        )

    def feedback(self):
        d = self.rigid.data
        wp.launch(
            _feedback,
            self.n,
            inputs=[
                self.p,
                self.stages,
                self.state,
                self.sums,
                self.hits,
                self.loads,
                d.geom_xpos,
                d.xpos,
                d.xmat,
            ],
            device=self.device,
        )

    @staticmethod
    def events(r, data):
        if r["count"] > len(data):
            raise RuntimeError("chime impact buffer exceeded")
        return [
            dict(
                bar=int(h["bar"]),
                time=float(h["time"]),
                last=float(h["last"]),
                impulse=float(h["impulse"]),
                position_sum=float(h["moment"]),
            )
            for h in data[: r["count"]]
        ]

    def read_visible(self):
        r = self.state[:1].numpy()[0]
        w = self.world
        w.hits = self.events(r, self.hits[:1].numpy()[0])
        w.gripped, w.clear, w.loft = (
            float(r["gripped"]),
            float(r["clear"]),
            float(r["loft"]),
        )

    def reports(self):
        return [
            self.world.metrics(
                self.events(r, data), r["gripped"], r["clear"], r["loft"]
            )
            for r, data in zip(self.state.numpy(), self.hits.numpy())
        ]
