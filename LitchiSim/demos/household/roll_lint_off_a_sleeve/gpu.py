"""Device-resident roller steering, peeling and loaded travel."""

import warp as wp

from litchisim.engine.backend.cuda_hand import (
    Hand, HandSequence, Stages, age, anchor, clamp3, drive, hand_binding, hand_contacts, rotate, scurve,
    transition, xyz,
)
from litchisim.engine.backend.custom.fracture_shell import _damage_value
from .garment import RADIUS, WIDTH, surface


@wp.struct
class Roller:
    hand: Hand
    other: Hand
    rest: wp.vec3
    center: wp.vec3
    low: wp.vec3
    high: wp.vec3
    radius: float
    width: float
    arm: int
    tool: int
    barrel: int
    q: int
    v: int
    sensor: int
    local: wp.array(dtype=wp.vec3)
    across: wp.array(dtype=wp.vec3)


@wp.struct
class Record:
    start: wp.vec3
    offset: wp.vec3
    trim: wp.vec3
    depth: float
    touch: float
    carry: float
    loaded: float
    clean_hold: float
    distance: wp.vec2
    turns: wp.vec2
    peak: float
    prev_q: float
    prev_y: float
    lifted: float
    held: int
    grip: float
    lift_time: float
    opposed_load: float
    grip_breaks: int
    gap_breaks: int


@wp.struct
class Fiber:
    bridged: int
    picked: int
    attachment: wp.vec3
    initial_rot: wp.mat33
    damage: float
    slack: float


@wp.kernel
def _control(
    p: Roller, stages: Stages, state: wp.array(dtype=Record), clearance: wp.array(dtype=float),
    xp: wp.array2d(dtype=wp.vec3), xm: wp.array2d(dtype=wp.mat33), ctrl: wp.array2d(dtype=float),
):
    e = wp.tid()
    r = state[e]
    s = stages.index[e]
    t = float(age(e, stages))
    dt = float(stages.dt)
    goal = p.center
    if s == 1 or s == 2 or s == 3:
        # The crown of the tapered forearm is affine along its length.
        u = float(0.0)
        if s == 2:
            u = scurve(t, 1.26)
        elif s == 3:
            u = 1.0 - scurve(t, 1.26)
        goal = xp[e, p.arm] + xm[e, p.arm] * wp.lerp(p.low, p.high, u)
        goal[2] += p.radius - 0.0045 + clearance[e] + r.depth
        if s == 1:
            goal = wp.lerp(r.start, goal, scurve(t, 0.73))
        else:
            r.depth = wp.clamp(r.depth + 0.0016 * (r.touch - 1.35) * dt, -0.006, 0.005)
    elif s == 4:
        goal = r.start + wp.vec3(0.0, 0.0, 0.145 * scurve(r.lift_time, 1.35))
    axis = wp.vec3(1.0, 0.0, 0.0)
    err = wp.cross(xm[e, p.tool] * axis, axis)
    # Without sleeve support the cantilevered barrel tips under gravity.
    # Allow more wrist rotation to keep its axis level during the lift.
    limit = 0.65 if s == 4 else 0.33
    r.trim = clamp3(r.trim + 2.0 * dt * err, limit)
    rot = rotate(r.trim + 0.50 * err)
    correction = clamp3(0.30 * (goal - xp[e, p.barrel]), 0.007)
    drive(e, ctrl, p.hand, goal + r.offset + correction, r.grip, rot, xyz(rot))
    drive(e, ctrl, p.other, p.rest, 0.0, wp.identity(n=3, dtype=float), wp.vec3())
    state[e] = r


@wp.kernel
def _peel(
    p: Roller, fibers: wp.array2d(dtype=Fiber), loads: wp.array2d(dtype=float),
    xp: wp.array2d(dtype=wp.vec3), xm: wp.array2d(dtype=wp.mat33), qvel: wp.array2d(dtype=float),
):
    e, i = wp.tid()
    f = fibers[e, i]
    if f.picked == 1:
        return
    a = xm[e, p.arm]
    b = xm[e, p.barrel]
    sleeve = xp[e, p.arm] + a * p.local[i]
    local = wp.transpose(b) * (sleeve - xp[e, p.barrel])
    radial = wp.length(wp.vec2(local[1], local[2]))
    gap = radial - p.radius
    if f.bridged == 0:
        if wp.abs(local[0]) >= p.width / 2.0 - 0.001 or gap >= 0.0016 or gap <= -0.003:
            return
        if loads[e, 3] <= 0.08 or wp.abs(qvel[e, p.v]) <= 0.22:
            return
        n = wp.vec3(0.0, local[1], local[2]) / radial
        f.attachment = wp.vec3(local[0], 0.0, 0.0) + (p.radius + 0.00035) * n
        f.slack = wp.length(f.attachment - local)
        across = wp.transpose(b) * (a * p.across[i])
        across -= n * wp.dot(n, across)
        across = across / wp.max(wp.length(across), 1.0e-10)
        f.initial_rot = wp.matrix_from_cols(across, wp.cross(n, across), n)
        f.bridged = 1
    roll = b * f.attachment + xp[e, p.barrel]
    separation = wp.max(0.0, wp.length(roll - sleeve) - f.slack)
    f.damage = wp.max(f.damage, _damage_value(separation, 0.00035, 0.00145))
    if f.damage >= 1.0:
        f.picked = 1
    fibers[e, i] = f


@wp.kernel
def _observe(
    p: Roller, stages: Stages, state: wp.array(dtype=Record), loads: wp.array2d(dtype=float),
    xp: wp.array2d(dtype=wp.vec3), xm: wp.array2d(dtype=wp.mat33), qpos: wp.array2d(dtype=float),
    distances: wp.array2d(dtype=float),
):
    e = wp.tid()
    stages.clock[e] += stages.dt
    dt = float(stages.dt)
    t = float(age(e, stages))
    s = stages.index[e]
    r = state[e]
    r.touch = loads[e, 3]
    r.opposed_load = wp.min(loads[e, 0], loads[e, 1])
    held = loads[e, 0] > 0.0 and loads[e, 1] > 0.0
    r.held = int(held)
    q = qpos[e, p.q]
    pos = xp[e, p.barrel]
    if held and r.touch == 0.0:
        r.carry += dt
    turns = r.turns
    distance = r.distance
    if r.touch > 0.04:
        r.peak = wp.max(r.peak, r.touch)
        if s == 2 or s == 3:
            turns[s - 2] += wp.abs(q - r.prev_q)
            distance[s - 2] += wp.abs(pos[1] - r.prev_y)
            r.loaded += dt
    r.prev_q = q
    r.prev_y = pos[1]
    r.turns = turns
    r.distance = distance
    advance = bool(False)
    if s == 0 and t > 0.39 and held:
        r.offset = anchor(e, p.hand, xp, xm) - pos
        advance = True
    elif s == 1 and t > 0.72 and ((r.touch > 0.10 and held) or t > 1.20):
        advance = True
    elif s == 2 or s == 3:
        advance = t > 1.34 and ((turns[s - 2] > 2.0 and held) or t > 1.58)
    elif s == 4:
        # Only advance the lift while opposing pads carry the handle.
        # The bounded position drives regulate the lighter side of the grasp.
        if held:
            r.lift_time += dt
        r.grip = wp.clamp(r.grip + 0.08 * dt * (2.7 - r.opposed_load), 0.96, 1.0)
        r.lifted = distances[e, p.sensor]
        if held and r.touch == 0.0 and r.lifted > 0.037:
            r.clean_hold += dt
        else:
            if r.clean_hold > 0.0:
                if not held:
                    r.grip_breaks += 1
                if r.lifted <= 0.037:
                    r.gap_breaks += 1
            r.clean_hold = 0.0
    if advance:
        if s == 3:
            # Rebase the target on the actual grasp after the return stroke.
            r.offset = anchor(e, p.hand, xp, xm) - pos
        r.start = pos
        transition(e, stages)
    state[e] = r


class LintBatch(HandSequence):
    integrated_loads = True

    def __init__(self, world, cfg):
        groups = hand_contacts(world.hand, world.parts)
        groups.append([("adhesive", "sleeve")])
        super().__init__(world, cfg, groups, stages=5, contacts=96, rows=384)
        self.p = p = Roller()
        p.hand, p.other = hand_binding(world.hand, self.device), hand_binding(world.other, self.device)
        p.rest, p.center = wp.vec3(*world.rest), wp.vec3(*world.center)
        p.low, p.high = wp.vec3(*surface(0.041, 0.0)), wp.vec3(*surface(0.205, 0.0))
        p.radius, p.width = RADIUS, WIDTH
        m = world.model
        p.arm, p.tool, p.barrel = (m.body(k).id for k in ("r_arm_endpoint", "tool", "barrel"))
        p.q, p.v = int(m.joint("bearing").qposadr[0]), int(m.joint("bearing").dofadr[0])
        p.sensor = int(m.sensor("roller_gap").adr[0])
        p.local = wp.array(world.lint.local, dtype=wp.vec3, device=self.device)
        p.across = wp.array(world.lint.cloth_basis[:, :, 0].copy(), dtype=wp.vec3, device=self.device)
        self.clearance = wp.full(self.n, world.clearance, dtype=float, device=self.device)
        self.initial = Record()
        self.initial.start = p.center
        self.initial.grip = 0.98
        self.initial.offset = wp.vec3(*(world.pick - world.center))
        self.initial.prev_y = float(world.barrel.xpos[1])
        self.state = wp.full(self.n, self.initial, dtype=Record, device=self.device)
        self.fibers = wp.zeros((self.n, len(world.lint.local)), dtype=Fiber, device=self.device)

    def reset_task(self):
        self.fibers.zero_()
        self.state.fill_(self.initial)

    def command(self):
        d = self.rigid.data
        wp.launch(_control, self.n, inputs=[self.p, self.stages, self.state, self.clearance,
                  d.xpos, d.xmat, d.ctrl], device=self.device)

    def feedback(self):
        d = self.rigid.data
        wp.launch(_peel, self.fibers.shape, inputs=[self.p, self.fibers, self.loads,
                  d.xpos, d.xmat, d.qvel], device=self.device)
        wp.launch(_observe, self.n, inputs=[self.p, self.stages, self.state, self.loads,
                  d.xpos, d.xmat, d.qpos, d.sensordata], device=self.device)

    def read_visible(self):
        self.world.visible = self.state[:1].numpy()[0]
        f = self.fibers[:1].numpy()[0]
        lint = self.world.lint
        lint.picked = f["picked"].astype(bool)
        lint.anchor, lint.initial_rot, lint.damage = f["attachment"], f["initial_rot"], f["damage"]

    def reports(self):
        return [self.world.metrics(int(s), r, flags)
                for s, r, flags in zip(self.stages.index.numpy(), self.state.numpy(),
                                       self.fibers.numpy()["picked"])]
