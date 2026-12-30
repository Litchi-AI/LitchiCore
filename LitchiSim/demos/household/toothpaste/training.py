"""Trainable squeeze and stripe placement using a passive Newton wall and live paste."""

import mujoco as mj
import torch
import warp as wp
import yaml

from litchisim.core.demo_registry import get_demo
from litchisim.engine.backend.custom.extrusion_batch import (
    DT, F, Bed, ExtrusionBatch, Material, Policy, finish, measure, observe_bed,
)

from .online import Tube, dispense
from .paste import AREA, DENSITY, EXIT, YIELD
from .scene import HOLE, TRAVEL
from .tufts import modes


@wp.struct
class Press:
    tube: Tube
    pad: float
    normal: float
    deflection: float


@wp.kernel(enable_backward=False)
def _reset(mask: wp.array(dtype=wp.bool), m: Material, press: wp.array(dtype=Press), seed: int):
    i = wp.tid()
    if mask[i]:
        rng = wp.rand_init(seed, i)
        s = m.state[i]
        s.nozzle = wp.vec3(wp.randf(rng, -.0085, -.0075), wp.randf(rng, -.0008, .0008), .0075)
        m.state[i] = s
        d = Press()
        d.pad = -.0002
        press[i] = d


@wp.kernel(enable_backward=False)
def _drive(press: wp.array(dtype=Press), policy: Policy, capacity: wp.array(dtype=F),
           viscosity: wp.array(dtype=F), dt: F, q: wp.array2d(dtype=float),
           force: wp.array2d(dtype=float)):
    i = wp.tid()
    d = press[i]
    # The finger is rate-limited. Its compliant pad can push but cannot
    # pull the passive wall. The bore discharges vertically to atmosphere.
    target = wp.max(-.001, .005 * policy.action[i, 0])
    d.pad += wp.clamp(target - d.pad, -.012 * float(dt), .005 * float(dt))
    d.normal = 3500. * wp.max(0., d.pad - q[i, 0])
    d.tube = dispense(d.tube, dt, F(q[i, 0]), F(-1.), viscosity[i], capacity[i])
    force[i, 0] = d.normal - float(d.tube.pressure * F(AREA))
    press[i] = d


@wp.kernel(enable_backward=False)
def _motion(press: wp.array(dtype=Press), m: Material, p: Policy, stiffness: float):
    i = wp.tid()
    s, d = m.state[i], press[i]
    s.dose = d.tube.emitted
    # One compressed tuft patch. Implicit overdamped compliance with a
    # 10 ms lag in the measured load, including the arriving jet impulse.
    force = s.load
    if wp.abs(s.nozzle[0]) < .014 and wp.abs(s.nozzle[1]) < .006:
        force += 120. * wp.max(0., s.receiver[2] - s.nozzle[2])
    d.deflection = wp.min(.004, (.4 * d.deflection + DT * force) / (.4 + DT * stiffness))
    s.v_receiver = wp.vec3(0., 0., (-d.deflection - s.receiver[2]) / DT)
    s.receiver[2] = -d.deflection
    velocity = wp.vec3(.024 * p.action[i, 1], .024 * p.action[i, 2], .045 * p.action[i, 3])
    next_pos = s.nozzle + DT * (s.v_nozzle + .35 * (velocity - s.v_nozzle))
    next_pos[0] = wp.clamp(next_pos[0], -.03, .03)
    next_pos[1] = wp.clamp(next_pos[1], -.03, .03)
    next_pos[2] = wp.clamp(next_pos[2], -.001, .038)
    s.v_nozzle = (next_pos - s.nozzle) / DT
    s.nozzle = next_pos
    press[i] = d
    m.state[i] = s


@wp.kernel(enable_backward=False)
def _sense(selected: wp.array(dtype=wp.bool), b: Bed, m: Material, p: Policy,
           press: wp.array(dtype=Press), capacity: wp.array(dtype=F),
           q: wp.array2d(dtype=float), v: wp.array2d(dtype=float), invalid: wp.array(dtype=int)):
    i = wp.tid()
    if not selected[i]:
        return
    s, d = measure(b, m, i), press[i]
    if invalid[i] != 0:
        s.invalid = 1
    observe_bed(b, s, p, i)
    p.obs[i, 0] = float(d.tube.pressure) / 15000.
    p.obs[i, 1] = float(capacity[i] - s.dose) / float(TRAVEL * AREA)
    p.obs[i, 2] = q[i, 0] / .003
    p.obs[i, 3] = v[i, 0] / .01
    p.obs[i, 4] = d.pad / .005
    p.obs[i, 5] = d.normal / 6.
    p.obs[i, 6] = float(d.tube.rate) / 4.e-7
    p.obs[i, 20] = s.nozzle[0] / .015
    p.obs[i, 21] = s.nozzle[1] / .006
    p.obs[i, 22] = s.nozzle[2] / .020
    p.obs[i, 23] = s.v_nozzle[0] / .024
    p.obs[i, 24] = s.v_nozzle[1] / .024
    p.obs[i, 25] = s.v_nozzle[2] / .045
    p.obs[i, 26] = d.deflection / .0001
    p.obs[i, 27] = s.span / .018
    p.obs[i, 28] = s.spread_x / .005
    p.obs[i, 29] = s.spread_y / .003
    p.obs[i, 30] = s.contact / .01
    p.obs[i, 31] = float(d.tube.head) / 1500.

    kept = float(s.retained) / b.target
    loss = float(s.spilled) / b.target
    # Reward the change in measured inventory, coverage and clearance.
    # A stationary column, an open jet and an empty brush are distinct.
    coverage = wp.min(1., s.span / .016) * wp.min(1., s.spread_x / .004)
    clearance = wp.clamp((s.nozzle[2] - s.height) / .016, 0., 1.)
    quality = 1. - wp.abs(1. - kept)
    align = wp.min(2., wp.abs(s.nozzle[1]) / .006)
    score = (4. * quality + wp.min(1., kept) * (coverage + clearance)
             + .4 * wp.min(1., float(s.dose) / b.target) - 5. * loss - .25 * align
             - .5 * wp.min(2., s.contact / .02) - .15 * wp.abs(s.cy) / .003)
    failed = loss > .1 or kept > 1.75 or s.contact > .1
    success = (kept >= .6 and kept <= 1.75 and s.span > .013 and s.spread_x > .003
               and s.retained > F(.9) * s.dose and s.airborne < F(1.e-11)
               and d.tube.rate < F(1.e-10) and d.normal < .05
               and s.nozzle[2] - s.height > .012 and s.load > .002)
    finish(m, s, i, p, score, success, failed)


class TrainingBatch(ExtrusionBatch):
    """Actions are pad displacement and nozzle velocity in x, y and z."""

    action_dim = 4
    horizon = 96
    dt = .04

    def _fixture(self):
        cfg = yaml.safe_load(get_demo("toothpaste").config_path.read_text("utf8"))
        # Isolate the scene's 6 g panel in the held tube frame. The reaction
        # on the other jaw is carried by the rigid grip.
        model = mj.MjModel.from_xml_string(f"""
            <mujoco><option timestep="{1 / cfg['hz']}" integrator="implicitfast"/>
              <worldbody><body name="wall">
                <joint name="compression" type="slide" axis="0 1 0" range="0 {TRAVEL}"
                       stiffness="600" damping="2.3" solreflimit="0.001 1" solimplimit=".975 .995 .0002"/>
                <geom type="box" size=".039 .002 .009" mass=".006"/>
              </body></worldbody>
            </mujoco>""")
        self.press = wp.zeros(self.n, dtype=Press)
        self.capacity = wp.full(self.n, TRAVEL * AREA, dtype=F)
        self.viscosity = wp.full(self.n, cfg["viscosity"], dtype=F)
        # A bore-width by four-row patch covers approximately ten tufts.
        self.stiffness = 10. * float(modes(cfg["young_pa"])[1][2])
        b = self.bed
        b.nx, b.ny, b.dx = 14, 6, .002
        b.floor = wp.zeros(b.nx * b.ny, dtype=float)
        b.area, b.radius = EXIT, HOLE
        b.density, b.viscosity, b.yield_pa = DENSITY, cfg["viscosity"], YIELD
        b.modulus, b.target, b.height_scale = 15000., 4.e-7, .008
        return model, mj.MjData(model), None

    def _reset(self, selected):
        wp.launch(_reset, self.n, inputs=[selected, self.material, self.press, self.seed])

    def _drive(self):
        d = self.rigid.data
        wp.launch(_drive, self.n, inputs=[self.press, self.policy, self.capacity, self.viscosity,
                                         self.rigid.dt, d.qpos, d.qfrc_applied])

    def _motion(self):
        wp.launch(_motion, self.n, inputs=[self.press, self.material, self.policy, self.stiffness])

    def _sense(self, selected):
        d = self.rigid.data
        wp.launch(_sense, self.n, inputs=[selected, self.bed, self.material, self.policy, self.press,
                                         self.capacity, d.qpos, d.qvel, self.rigid.invalid])

    def nominal_actions(self):
        """Feedback controller for a squeeze, longitudinal sweep, release and lift."""
        o = self._obs
        fraction = o[:, 7]
        drawing = fraction < .96
        pad = torch.where(drawing, .43 + .24 * fraction, -.2)
        x = (-.008 + .017 * (fraction + .04).clamp_max(1.) - .015 * o[:, 20]) / .0018
        y = -o[:, 21] * 3.
        z = torch.where(drawing, 0., 1.) * (1.4 - o[:, 22]) * 4.
        return torch.stack((pad, x, y, z), dim=1).clamp_(-1., 1.)
