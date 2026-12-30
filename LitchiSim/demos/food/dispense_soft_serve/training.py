"""Policy-controlled spring lever, pressurised draw, deposition and cup grip."""

import math

import mujoco as mj
import numpy as np
import torch
import warp as wp
import yaml

from litchisim.core.demo_registry import get_demo
from litchisim.engine.backend.custom.extrusion_batch import (
    DT, F, Bed, ExtrusionBatch, Material, Policy, finish, measure, observe_bed,
)

from .lever import gate_friction_torque, lever_xml, rack_radius
from .online import Pipe, _tube_spec, flow
from .physics import FlowLaw, FlowPath


@wp.struct
class Fixture:
    pipe: Pipe
    length: float
    rest: float
    knob_x: float
    knob_z: float
    mass: float
    grip_cap: float
    tray: float


@wp.struct
class Draw:
    pad: float
    contact: float
    opening: F
    rate: F
    volume: F
    hand_z: float
    hand_v: float
    slip: float
    slip_v: float
    required: float
    friction: float


@wp.kernel(enable_backward=False)
def _reset(mask: wp.array(dtype=wp.bool), draw: wp.array(dtype=Draw), m: Material, seed: int):
    i = wp.tid()
    if mask[i]:
        rng = wp.rand_init(seed, i)
        s = m.state[i]
        d = Draw()
        d.pad = -.002
        d.hand_z = -.077
        s.receiver = wp.vec3(wp.randf(rng, -.004, .004), wp.randf(rng, -.004, .004), d.hand_z)
        draw[i] = d
        m.state[i] = s


@wp.kernel(enable_backward=False)
def _drive(f: Fixture, draw: wp.array(dtype=Draw), p: Policy, pressure: wp.array(dtype=F),
           capacity: wp.array(dtype=F), friction: wp.array2d(dtype=float),
           q: wp.array2d(dtype=float), v: wp.array2d(dtype=float), force: wp.array2d(dtype=float)):
    i = wp.tid()
    d = draw[i]
    pipe = f.pipe
    # A horizontal compliant pad presses the upper support point of the
    # rotated ellipsoid. Its moment arm is the derivative of the drop.
    target = wp.max(-.015, .065 * p.action[i, 0])
    speed = wp.clamp((target - d.pad) / float(pipe.dt), -.22, .17)
    d.pad += speed * float(pipe.dt)
    angle = f.rest - q[i, 0]
    st, ct = wp.sin(angle), wp.cos(angle)
    ax = f.knob_x * f.knob_x - f.knob_z * f.knob_z
    rest = wp.sin(f.rest)
    height = wp.sqrt(f.knob_z * f.knob_z + ax * st * st)
    drop = f.length * (rest - st) + wp.sqrt(f.knob_z * f.knob_z + ax * rest * rest) - height
    arm = f.length * ct + ax * st * ct / height
    d.contact = 0.
    if d.pad > drop:
        d.contact = wp.max(0., 2250. * (d.pad - drop) + 10. * (speed - arm * v[i, 0]))
    force[i, 0] = arm * d.contact
    friction[i, 0] = float(wp.abs(pressure[i]) * pipe.friction)
    d.opening = wp.clamp(F(q[i, 0]) * pipe.rack, F(0.), pipe.travel)
    d.rate = F(0.)
    if d.volume < capacity[i]:
        d.rate = wp.min(flow(pipe, d.opening, pressure[i]), (capacity[i] - d.volume) / pipe.dt)
        d.volume = wp.min(capacity[i], d.volume + pipe.dt * d.rate)
    draw[i] = d


@wp.kernel(enable_backward=False)
def _motion(f: Fixture, draw: wp.array(dtype=Draw), m: Material, p: Policy):
    i = wp.tid()
    s, d = m.state[i], draw[i]
    s.dose = d.volume
    # The cup follows a speed-limited hand horizontally. The commanded
    # vertical motion is transmitted through a finite Coulomb grip.
    next_pos = s.receiver
    for j in range(2):
        speed = s.v_receiver[j] + .25 * (.1 * p.action[i, 1+j] - s.v_receiver[j])
        next_pos[j] = wp.clamp(s.receiver[j] + DT * speed, -.085, .085)
    old_v = d.hand_v
    v = old_v + .25 * (.1 * p.action[i, 3] - old_v)
    z = wp.clamp(d.hand_z + DT * v, -.215, -.058)
    d.hand_v = (z - d.hand_z) / DT
    d.hand_z = z
    mass = f.mass + float(f.pipe.density * s.retained)
    d.required = f.mass * 9.81 + s.load + mass * (d.hand_v - old_v) / DT
    d.friction = .5 * (1. + p.action[i, 4]) * f.grip_cap
    if wp.abs(d.slip) > .046:
        d.friction = 0.
    # Project the relative momentum onto the sticking interval. No
    # artificial sign reversal if friction arrests motion inside the step.
    free = mass * d.slip_v + DT * d.required
    d.slip_v = (free - wp.clamp(free, -DT * d.friction, DT * d.friction)) / mass
    d.slip += DT * d.slip_v
    next_pos[2] = d.hand_z - d.slip
    if next_pos[2] < f.tray:
        next_pos[2] = f.tray
        d.slip = d.hand_z - f.tray
        d.slip_v = d.hand_v
    s.v_receiver = (next_pos - s.receiver) / DT
    s.receiver = next_pos
    draw[i] = d
    m.state[i] = s


@wp.kernel(enable_backward=False)
def _sense(selected: wp.array(dtype=wp.bool), b: Bed, m: Material, p: Policy,
           draw: wp.array(dtype=Draw), pressure: wp.array(dtype=F), capacity: wp.array(dtype=F),
           q: wp.array2d(dtype=float), v: wp.array2d(dtype=float), invalid: wp.array(dtype=int)):
    i = wp.tid()
    if not selected[i]:
        return
    s, d = measure(b, m, i), draw[i]
    if invalid[i] != 0:
        s.invalid = 1
    observe_bed(b, s, p, i)
    p.obs[i, 0] = float(pressure[i]) / 50000.
    p.obs[i, 1] = float(capacity[i] - d.volume) / .00023
    p.obs[i, 2] = q[i, 0] / .65
    p.obs[i, 3] = v[i, 0] / 3.
    p.obs[i, 4] = d.pad / .065
    p.obs[i, 5] = d.contact / 6.
    p.obs[i, 6] = float(d.rate) / .000025
    p.obs[i, 20] = s.receiver[0] / .035
    p.obs[i, 21] = s.receiver[1] / .035
    p.obs[i, 22] = -s.receiver[2] / .1
    for j in range(3):
        p.obs[i, 23+j] = s.v_receiver[j] / .1
    p.obs[i, 26] = d.slip / .01
    p.obs[i, 27] = d.required / 6.
    p.obs[i, 28] = d.friction / 6.
    p.obs[i, 29] = s.spread_x / .02
    p.obs[i, 30] = s.spread_y / .02
    p.obs[i, 31] = s.contact / 2.

    kept = float(s.retained) / b.target
    loss = float(s.spilled) / b.target
    min_bin = wp.min(wp.min(s.sectors[0], s.sectors[1]), wp.min(s.sectors[2], s.sectors[3]))
    center = wp.length(wp.vec2(s.cx, s.cy)) / .035
    gap = -s.receiver[2] - s.height
    quality = 1. - wp.abs(1. - kept)
    clearance = wp.clamp(gap / .035, 0., 1.)
    alignment = wp.length(wp.vec2(s.receiver[0], s.receiver[1])) / .035
    closed = 1. - wp.clamp(q[i, 0] / .65, 0., 1.)
    score = (5. * quality + 2. * min_bin + .5 * wp.min(1., kept) * (closed + clearance)
             - 6. * loss - .3 * center - .15 * alignment - wp.min(1., wp.abs(d.slip) / .002)
             - .3 * wp.min(2., s.contact / 2.))
    failed = loss > .05 or wp.abs(d.slip) >= .002 or kept > 1.1
    success = (kept > .9 and kept <= 1.1 and loss < .02 and min_bin > .08
               and d.rate == F(0.) and q[i, 0] < .015 and d.contact < .05
               and s.airborne < F(1.e-10) and gap > .025 and s.height > b.rim
               and s.load > 1. and wp.abs(d.required) <= d.friction)
    finish(m, s, i, p, score, success, failed)


class TrainingBatch(ExtrusionBatch):
    """Press pad displacement, cup hand xyz velocity and grip load."""

    action_dim = 5
    horizon = 150
    dt = .08

    def _fixture(self):
        cfg = yaml.safe_load(get_demo("dispense-soft-serve").config_path.read_text("utf8"))
        lv, cup, machine = cfg["lever"], cfg["cup"], cfg["machine"]
        law = FlowLaw(cfg, FlowPath(machine["flow"]))
        ss, path = law.ss, law.flow
        model = mj.MjModel.from_xml_string(lever_xml(cfg, [], gate_friction_torque(cfg, law.pressure)))
        self.fixture = f = Fixture()
        f.length, f.rest = lv["length"], math.radians(lv["rest_deg"])
        f.knob_x, _, f.knob_z = lv["knob_radii"]
        f.mass = cup["mass"]
        f.grip_cap = cup["grip"]["friction"] * cup["grip"]["normal_force"]
        f.tray = machine["tray"]["z"] - machine["nozzle"][2]
        pipe = Pipe()
        pipe.neck = _tube_spec(ss, path.r_port, path.f["throat_length"])
        pipe.cap = _tube_spec(ss, math.sqrt(path.die_area / math.pi), path.f["cap_length"])
        pipe.edge = path.f["gate_half_length"]
        pipe.port, pipe.die = path.r_port, path.die_area
        pipe.length = path.f["gate_thickness"] + 2. * path.f["plate"]
        pipe.tau, pipe.viscosity, pipe.density = ss["shear_yield_stress"], ss["viscosity"], ss["density"]
        pipe.rack, pipe.travel = rack_radius(cfg), law.full
        pipe.friction, pipe.dt = gate_friction_torque(cfg, 1.), model.opt.timestep
        f.pipe = pipe
        self.draw = wp.zeros(self.n, dtype=Draw)
        self.pressure = wp.full(self.n, law.pressure, dtype=F)
        self.capacity = wp.full(self.n, ss["capacity_ml"] * 1.e-6, dtype=F)

        b = self.bed
        b.area, b.radius = path.die_area, math.sqrt(path.die_area / math.pi)
        b.density, b.viscosity, b.yield_pa = ss["density"], ss["viscosity"], ss["shear_yield_stress"]
        b.modulus, b.target, b.height_scale = ss["young_modulus"], .00021, .1
        b.nx, b.ny, b.dx = 12, 12, .006
        b.rim = cup["height"]
        # Intersect each column with the tapered inner paper shell.
        y, x = np.indices((b.ny, b.nx))
        r = b.dx * np.hypot(x - .5 * (b.nx-1), y - .5 * (b.ny-1))
        wall = cup["collider_wall"]
        gap = cup["top_radius"] - cup["bottom_radius"]
        z = np.maximum(wall, b.rim * (r - cup["bottom_radius"] + wall) / gap)
        b.floor = wp.array(np.where(z < b.rim, z, -1.).ravel(), dtype=float)
        return model, mj.MjData(model), {"dof_frictionloss": self.n}

    def _reset(self, selected):
        wp.launch(_reset, self.n, inputs=[selected, self.draw, self.material, self.seed])

    def _drive(self):
        d = self.rigid.data
        wp.launch(_drive, self.n, inputs=[self.fixture, self.draw, self.policy, self.pressure, self.capacity,
                                         self.rigid.model.dof_frictionloss, d.qpos, d.qvel, d.qfrc_applied])

    def _motion(self):
        wp.launch(_motion, self.n, inputs=[self.fixture, self.draw, self.material, self.policy])

    def _sense(self, selected):
        d = self.rigid.data
        wp.launch(_sense, self.n, inputs=[selected, self.bed, self.material, self.policy, self.draw,
                                         self.pressure, self.capacity, d.qpos, d.qvel, self.rigid.invalid])

    def nominal_actions(self):
        """Circle as a function of measured draw and lower as the surface rises."""
        o = self._obs
        fraction = o[:, 7]
        drawing = fraction < .975
        pad = torch.where(drawing, .97, -.2)
        theta = 8. * math.pi * fraction
        radius = .014 * (1. - .5 * fraction)
        x = (radius * theta.cos() - .035 * o[:, 20]) / .014
        y = (radius * theta.sin() - .035 * o[:, 21]) / .014
        distance = torch.where(drawing, (.1 * o[:, 12] + .035).clamp_min(.077), .17)
        z = (.1 * o[:, 22] - distance) / .02
        return torch.stack((pad, x, y, z, torch.ones_like(pad)), dim=1).clamp_(-1., 1.)
