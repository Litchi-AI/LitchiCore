"""Device controls and measurements for the hand-operated French press."""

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

from .drain import Drain, discharge


@wp.struct
class Press:
    hand: Hand
    server: Hand
    server_home: wp.vec3
    body: int
    center: wp.array(dtype=wp.vec3)
    power: wp.array(dtype=float)
    angle: float
    press_time: float
    home: wp.vec3
    pick: wp.array(dtype=wp.vec3)
    dof: int
    q: int
    area: float
    guide: float
    dry: float
    stroke: wp.array(dtype=float)


@wp.struct
class Record:
    peak_angle: float
    pushing: float
    trim: wp.vec3
    offset: wp.vec3
    rest: float
    loose: float
    lift: float
    clear: float
    start: wp.vec3
    peak: float
    work: float
    max_depth: float
    final_rest: float
    opposed_s: float
    loaded: float
    bed_peak: float
    pre_grasp_drift: float


@wp.kernel
def _drive(
    p: Press,
    stages: Stages,
    state: wp.array(dtype=Record),
    resistance: wp.array(dtype=float),
    q: wp.array2d(dtype=float),
    damping: wp.array2d(dtype=float),
    ctrl: wp.array2d(dtype=float),
):
    e = wp.tid()
    s = stages.index[e]
    t = float(age(e, stages))
    start = state[e].start
    close = float(0.76)
    point = p.home
    if s == 0:
        point = wp.lerp(p.home, p.pick[e], scurve(t, 0.65))
        close = close * scurve(t - 0.61, 0.33)
    elif s == 1:
        point = start - wp.vec3(0.0, 0.0, p.stroke[e] * scurve(t, p.press_time))
    else:
        close *= 1.0 - scurve(t, 0.29)
        above = start + wp.vec3(-0.008, 0.0, 0.062)
        if t < 0.71:
            point = wp.lerp(start, above, scurve(t - 0.20, 0.51))
        else:
            point = wp.lerp(above, p.home, scurve(t - 0.71, 0.58))
    drive(e, ctrl, p.hand, point, close, wp.identity(n=3, dtype=float), wp.vec3())
    side_point = p.server_home
    grip = float(0.0)
    turn = wp.identity(n=3, dtype=float)
    # The open hand enters laterally. Unwind the wrist trim while opening
    # after landing so that the digits leave through the same aperture.
    if s == 2:
        arrival = scurve(t - 0.48, 1.02)
        grip = p.power[e] * (scurve(t - 1.58, 0.48) - scurve(t - 7.04, 0.60))
        carry = scurve(t - 2.22, 0.82) - scurve(t - 6.21, 0.81)
        tip = scurve(t - 3.12, 1.23) - scurve(t - 4.84, 1.29)
        factor = scurve(t - 1.88, 0.32) - scurve(t - 7.12, 0.97)
        desired = wp.vec3(-0.007 * tip, 0.0, 0.070 + 0.0003 + 0.061 * carry)
        angle = -p.angle * tip
        roll = wp.quat_to_matrix(wp.quat_rpy(0.0, angle, 0.0))
        turn = roll * rotate(factor * state[e].trim)
        goal = (
            desired
            + roll * (factor * state[e].offset)
            + roll * (p.center[e] - wp.vec3(0.0, 0.0, 0.070))
        )
        side_point = wp.lerp(p.server_home, goal, arrival - scurve(t - 7.60, 0.96))
    drive(e, ctrl, p.server, side_point, grip, turn, xyz(turn))
    drag = p.guide
    if q[e, p.q] >= p.dry:
        drag += resistance[e] * p.area * p.area
    damping[e, p.dof] = drag


@wp.kernel
def _observe(
    p: Press,
    stages: Stages,
    state: wp.array(dtype=Record),
    resistance: wp.array(dtype=float),
    loads: wp.array2d(dtype=float),
    qpos: wp.array2d(dtype=float),
    qvel: wp.array2d(dtype=float),
    xpos: wp.array2d(dtype=wp.vec3),
    xmat: wp.array2d(dtype=wp.mat33),
):
    e = wp.tid()
    stages.clock[e] += stages.dt
    dt = float(stages.dt)
    t = float(age(e, stages))
    r = state[e]
    s = stages.index[e]
    q = qpos[e, p.q]
    speed = qvel[e, p.dof]
    held = loads[e, 0] > 0.0 and loads[e, 1] > 0.0
    contact = loads[e, 0] + loads[e, 1] + loads[e, 2] > 0.0
    bed = loads[e, 3]
    r.max_depth = wp.max(r.max_depth, q)
    if s == 0 and held:
        r.opposed_s += dt
    if s == 1:
        flow = float(0.0)
        if q >= p.dry:
            flow = p.area * speed
        pressure = resistance[e] * flow
        r.work += pressure * flow * dt
        r.peak = wp.max(r.peak, pressure)
        if contact and flow > 1.0e-6:
            r.loaded += dt
        r.bed_peak = wp.max(r.bed_peak, bed)
    if s == 0 and not contact:
        r.pre_grasp_drift = wp.max(r.pre_grasp_drift, q)
    if (s == 0 and t > 1.04 and held) or (
        s == 1 and bed > 0.18 and q > 0.093 and contact
    ):
        r.start = anchor(e, p.hand, xpos, xmat)
        transition(e, stages)
    axis = xmat[e, p.body]
    r.peak_angle = wp.max(r.peak_angle, wp.atan2(axis[2, 0], axis[2, 2]))
    gripping = loads[e, 5] > 0.0 and loads[e, 6] > 0.0
    if gripping:
        r.pushing += dt
    if s == 2:
        h = xpos[e, p.body][2]
        # Integral feedback is in the carafe frame. Carry the correction
        # through the turn so the spout stays above the stationary cup.
        if t > 1.87 and t < 6.96 and gripping:
            lift = scurve(t - 2.22, 0.82) - scurve(t - 6.21, 0.81)
            tip = scurve(t - 3.12, 1.23) - scurve(t - 4.84, 1.29)
            desired = wp.vec3(-0.007 * tip, 0.0, 0.070 + 0.0003 + 0.061 * lift)
            goal = wp.quat_to_matrix(wp.quat_rpy(0.0, -p.angle * tip, 0.0))
            delta = desired - (xpos[e, p.body] + axis * wp.vec3(0.0, 0.0, 0.070))
            dq = wp.quat_from_matrix(wp.transpose(axis) * goal)
            if dq[3] < 0.0:
                dq = -dq
            err = 2.0 * wp.vec3(dq[0], dq[1], dq[2])
            r.trim = clamp3(r.trim + clamp3(err, 0.13) * dt * 5.6, 0.72)
            r.offset = clamp3(
                r.offset + clamp3(wp.transpose(goal) * delta, 0.010) * dt * 6.0, 0.034
            )
        r.lift = wp.max(r.lift, h)
        if h > 0.02:
            if gripping:
                r.clear += dt
            else:
                r.loose += dt
        if (
            t > 7.12
            and loads[e, 4] > 0.0
            and loads[e, 5] + loads[e, 6] + loads[e, 7] == 0.0
        ):
            r.rest += dt
        else:
            r.rest = 0.0
    if stages.index[e] == 2:
        if not contact and bed > 0.012 and wp.abs(speed) < 0.004 and loads[e, 4] > 0.0:
            r.final_rest += dt
        else:
            r.final_rest = 0.0
    state[e] = r


class PressBatch(HandSequence):
    integrated_loads = True

    def __init__(self, world, cfg, area, guide, dry):
        groups = hand_contacts(world.presser, world.parts)
        groups.extend(
            [
                [("screen_axial", "wet_bed_axial")],
                [(f"pad_{i}", "table") for i in range(4)],
            ]
        )
        groups.extend(
            hand_contacts(
                world.server, {n for n in world.geom_names if n.startswith("arch_")}
            )
        )
        super().__init__(
            world, cfg, groups, stages=3, contacts=168, rows=712, damping=True
        )
        self.p = p = Press()
        p.hand = hand_binding(world.presser, self.device)
        p.server = hand_binding(world.server, self.device)
        p.server_home = wp.vec3(*world.server_home)
        p.body = world.model.body("pot").id
        p.center = wp.full(
            self.n, wp.vec3(*world.center), dtype=wp.vec3, device=self.device
        )
        p.power = wp.full(self.n, float(world.closure), dtype=float, device=self.device)
        p.angle = world.max_tilt
        p.press_time = world.press_time
        p.home = wp.vec3(*world.home)
        p.pick = wp.full(
            self.n, wp.vec3(*world.pick), dtype=wp.vec3, device=self.device
        )
        p.q = int(world.model.joint("piston").qposadr[0])
        p.dof = int(world.dof)
        p.area, p.guide, p.dry = area, guide, dry
        self.stroke = wp.full(self.n, world.stroke, dtype=float, device=self.device)
        p.stroke = self.stroke
        self.resistance = wp.full(
            self.n, world.resistance, dtype=float, device=self.device
        )
        self.state = wp.zeros(self.n, dtype=Record, device=self.device)
        self.drain = wp.zeros(self.n, dtype=Drain, device=self.device)
        self.nflight = int(np.ceil(0.25 / self.rigid.dt))
        self.landing = wp.zeros(
            (self.n, self.nflight), dtype=wp.vec2, device=self.device
        )
        self.history = wp.zeros(
            (self.n, self.nflight, 7), dtype=float, device=self.device
        )
        self.pot = world.model.body("pot").id

    def reset_task(self):
        self.state.zero_()
        self.history.zero_()
        self.landing.zero_()
        self.drain.zero_()

    def command(self):
        d = self.rigid.data
        wp.launch(
            discharge,
            self.n,
            inputs=[
                self.rigid.dt,
                d.qpos,
                d.qvel,
                d.qfrc_applied,
                self.drain,
                self.landing,
                self.history,
            ],
            device=self.device,
        )
        wp.launch(
            _drive,
            self.n,
            inputs=[
                self.p,
                self.stages,
                self.state,
                self.resistance,
                d.qpos,
                self.rigid.model.dof_damping,
                d.ctrl,
            ],
            device=self.device,
        )

    def feedback(self):
        d = self.rigid.data
        wp.launch(
            _observe,
            self.n,
            inputs=[
                self.p,
                self.stages,
                self.state,
                self.resistance,
                self.loads,
                d.qpos,
                d.qvel,
                d.xpos,
                d.xmat,
            ],
            device=self.device,
        )

    def read_visible(self):
        self.world.flow = self.drain[:1].numpy()[0]
        r = self.state[:1].numpy()[0]
        for field in r.dtype.names:
            if field not in ("start", "offset", "trim"):
                setattr(self.world, field, float(r[field]))

    def reports(self):
        d = self.rigid.data
        piston = d.qpos.numpy()[:, self.p.q]
        shifts = np.linalg.norm(
            d.xpos.numpy()[:, self.pot, :2] - self.world.pot0[:2], axis=1
        )
        return [
            self.world.metrics(int(s), float(q), float(shift), r, flow)
            for s, q, shift, r, flow in zip(
                self.stages.index.numpy(),
                piston,
                shifts,
                self.state.numpy(),
                self.drain.numpy(),
            )
        ]
