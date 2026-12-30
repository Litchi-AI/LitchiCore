"""Tilted-glass discharge, ballistic delivery and conservative thermal parcels."""

import math

import numpy as np
import torch
import warp as wp

from litchisim.engine.backend.custom.particle_thermal import ParticleThermalSolver

from .thermal_policy import ThermalPolicy

_LAYERS = 12
_RING = 16
_DT = 1. / 60.


def _fill(cfg, destination):
    """Mass of the same emitter lattice as the MPM scene, before positional jitter."""
    c, p = cfg["cups"]["collision"], cfg["particles"]
    limits = p["destination_fill"] if destination else p
    dx, margin = p["grid_spacing"], p["margin"]
    clearance = c["particle_clearance"]
    floor = c["bottom_thickness"] + clearance

    def radius(z):
        t = (z-floor)/(c["height"]-floor)
        return c["inner_radius_bottom"]*(1-t) + c["inner_radius_top"]*t - clearance

    z0 = max(limits["local_z_lo"], floor + margin)
    z1 = min(limits["local_z_hi"], c["height"] - .003)
    axis = np.arange(-radius(z1), radius(z1) + dx/2, dx)
    rr = axis[None, :]**2 + axis[:, None]**2
    count = sum(np.count_nonzero(rr <= (radius(z)-margin)**2) for z in np.arange(z0, z1+dx/2, dx))
    return count * p["density"] * (2*p["radius"])**3


def _capacity(c, density):
    """Static quadrature of horizontal circular segments below the downhill rim.

    Differentiate retained mass with respect to pressure head. Only the geometry
    is tabulated. Flow, overfill and the trajectory of each jet evolve online.
    """
    height = c["height"] - c["bottom_thickness"]
    r0, r1 = c["inner_radius_bottom"], c["inner_radius_top"]
    z = height*(np.arange(256)+.5)/256
    radius = r0 + (r1-r0)*z/height
    theta = np.deg2rad(np.maximum(.25, np.arange(361)/4.))[:, None]

    def retained(h):
        u = np.clip(((height-z)/np.tan(theta) - r1 + h/np.sin(theta))/radius, -1., 1.)
        area = (np.arcsin(u) + np.pi/2 + u*np.sqrt(1.-u*u)) * radius**2
        return area.mean(1)*height*density

    return np.stack((retained(0.), (retained(.0005)-retained(-.0005))/.001), axis=1)


@wp.struct
class _Glass:
    r0: float
    r1: float
    height: float
    floor: float
    pivot: float
    raised: float
    spacing: float
    density: float
    cold_mass: float
    hot: float
    alpha: float
    reference: float


@wp.kernel(enable_backward=False)
def _discharge(g: _Glass, table: wp.array(dtype=wp.vec2), controls: wp.array(dtype=wp.vec2),
               a: wp.array2d(dtype=float), s: wp.array2d(dtype=float),
               transit: wp.array2d(dtype=wp.vec2), ticks: wp.array(dtype=int)):
    e = wp.tid()
    i = ticks[e]
    cmd = controls[wp.min(i, controls.shape[0]-1)]
    angle = s[e, 0]
    omega = s[e, 1]
    src = s[e, 2]
    # A damped wrist servo with a finite acceleration budget.
    # The moving load contributes to the rotational inertia about the grip.
    goal = cmd[0] * (1. + .125*a[e, 0])
    inertia = .00035 + src * .0025
    limit = .013 / inertia
    omega += _DT * wp.clamp(400.*(goal-angle) - 34.*omega, -limit, limit)
    angle += _DT * omega
    f = wp.clamp(angle * (720./wp.pi), 0., 359.9999)
    j = int(f)
    props = wp.lerp(table[j], table[j+1], f-float(j))
    head = wp.max(0., src-props[0]) / wp.max(2., props[1])
    speed = wp.sqrt(19.62*head)
    # Effective rectangular weir across the wetted lip. Width and discharge
    # coefficient are the only outflow closure, shared by every stroke.
    emitted = wp.min(src, _DT * g.density * .60 * .034 * head * speed)
    x = (g.height-g.pivot)*wp.sin(angle) + g.r1*wp.cos(angle)
    z = (g.height-g.pivot)*wp.cos(angle) - g.r1*wp.sin(angle)
    drop = wp.max(0., g.raised+z-g.height)
    down = .48*speed*wp.cos(angle) + omega*x
    flight = (wp.sqrt(down*down+19.62*drop)-down)/9.81
    impact = x + flight*(.48*speed*wp.sin(angle)+omega*z) - g.spacing
    arrived = transit[e, i % _RING]
    transit[e, i % _RING] = wp.vec2(0.)
    delay = wp.max(1, int(wp.round(flight/_DT)))
    if emitted > 0. and delay >= _RING:
        s[e, 9] = 1.
    dest = (i+delay) % _RING
    hit = emitted if wp.abs(impact) <= g.r1 else 0.
    transit[e, dest] = transit[e, dest] + wp.vec2(hit, emitted-hit)
    s[e, 0] = angle
    s[e, 1] = omega
    s[e, 2] = src - emitted
    s[e, 3] += arrived[0]
    s[e, 4] += arrived[1]
    s[e, 5] += emitted - arrived[0] - arrived[1]
    mass = g.cold_mass + s[e, 3]
    s[e, 6] = arrived[0] / mass
    # Invert the exact filled frustum volume for an equivalent column height.
    slope = (g.r1-g.r0) / (g.height-g.floor)
    top = wp.pow(g.r0*g.r0*g.r0 + 3.*slope*mass/(wp.pi*g.density), 1./3.)
    dz = (top-g.r0) / (slope*float(_LAYERS))
    spin = cmd[1]*(1.+a[e, 1])
    effective = g.alpha + .003 * wp.abs(spin) * .034 * .034
    s[e, 7] = effective / (dz*dz) - g.reference
    s[e, 8] = spin
    if s[e, 6] * float(_LAYERS) > 1. or effective * _DT / (dz*dz) > .5 or top > g.r1:
        s[e, 9] = 1.
    ticks[e] += 1


@wp.kernel(enable_backward=False)
def _remap(g: _Glass, s: wp.array2d(dtype=float), old: wp.array(dtype=float),
           out: wp.array(dtype=float)):
    # Repartition equal-mass layers after deposition at the top. For layer j,
    # the piece of its next neighbor is (j+1) times the mass increment per layer.
    e, j = wp.tid()
    i = e*_LAYERS + j
    above = g.hot
    if j+1 < _LAYERS:
        above = old[i+1]
    out[i] = old[i] + float(j+1)*s[e, 6]*(above-old[i])


@wp.kernel(enable_backward=False)
def _stir(s: wp.array2d(dtype=float), t: wp.array(dtype=float), rate: wp.array(dtype=float)):
    # The dense particle solver supplies molecular diffusion at reference pitch.
    # Correct its pair flux for current fill height and impeller transport.
    e, j = wp.tid()
    i = e*_LAYERS + j
    rate[i] = s[e, 7] * ((t[wp.max(i-1, e*_LAYERS)]-t[i])
                          + (t[wp.min(i+1, (e+1)*_LAYERS-1)]-t[i]))


class TrainingBatch(ThermalPolicy):
    def __init__(self, num_envs, device, seed=0):
        del seed
        super().__init__(num_envs, device)
        if torch.device(device).type != "cuda":
            raise ValueError("thermal pouring requires CUDA")
        cfg = self.cfg
        c, cr = cfg["cups"]["collision"], cfg["motion"]["cradle"]
        heat, stir = cfg["sensors"]["thermal"], cfg["stirrer"]
        self.s0, self.d0 = _fill(cfg, False), _fill(cfg, True)
        self.cold = heat["destination_temperature_c"]
        g = self.glass = _Glass()
        g.r0, g.r1 = c["inner_radius_bottom"], c["inner_radius_top"]
        g.floor, g.height = c["bottom_thickness"], c["height"]
        g.raised, g.pivot = cr["shaft_height"], cr["grip_height"]
        g.spacing = cfg["cups"]["dest"]["pos_zup"][0] - cfg["motion"]["offset_zup"][0]
        g.density, g.cold_mass = cfg["particles"]["density"], self.d0
        g.hot, g.alpha = heat["source_temperature_c"], heat["diffusivity_m2_s"]
        self.table = wp.array(_capacity(c, g.density), dtype=wp.vec2, device=device)
        t = (np.arange(self.horizon)+1)*self.dt

        def ease(t):
            x = np.clip(t, 0., 1.)
            return x*x*(3.-2.*x)

        start, advance, hold, back, angle = cr["strokes"][0]
        ramp = ease((t-start)/advance) - ease((t-start-advance-hold)/back)
        spin = (np.clip((t-stir["start_s"]-1.3)/.35, 0., 1.)
                - np.clip((t-stir["stop_s"])/.35, 0., 1.))
        self.controls = wp.array(np.stack((math.radians(angle)*ramp, stir["rpm"]/60.*spin), axis=1),
                                 dtype=wp.vec2, device=device)
        # Power-of-two pitch keeps second neighbours exactly outside the
        # compact kernel. At h=2*dz the weight of either neighbour is (3/4)^3.
        pitch = 1./128.
        g.reference = g.alpha / pitch**2
        positions = np.zeros((num_envs, _LAYERS, 3), np.float32)
        positions[:, :, 2] = np.arange(_LAYERS)*pitch
        self.pos = wp.array(positions.reshape(-1, 3), dtype=wp.vec3, device=device)
        self.heat = ParticleThermalSolver(
            num_envs*_LAYERS, device=device, initial_temperature=self.cold,
            smoothing_length=2.*pitch, diffusivity=g.alpha*4./.75**3,
            cooling_rate=0., max_neighbors=2, dense_worlds=num_envs,
        )
        self.temp = wp.to_torch(self.heat.temperature).view(num_envs, _LAYERS)
        self.fields = wp.zeros((num_envs, 10), dtype=float, device=device)
        self.jet = wp.zeros((num_envs, _RING), dtype=wp.vec2, device=device)
        self.ticks = wp.zeros(num_envs, dtype=int, device=device)
        self.command = wp.zeros((num_envs, 2), dtype=float, device=device)
        self.state = wp.to_torch(self.fields)
        self.tick = wp.to_torch(self.ticks)
        self.u = wp.to_torch(self.command)
        self.remapped = wp.empty_like(self.heat.temperature)
        self.retained = torch.full_like(self.u[:, 0], self.d0)
        self.graph = None
        self.reset()

    def _advance(self):
        heat = self.heat
        wp.launch(_discharge, self.n, inputs=[self.glass, self.table, self.controls, self.command,
                                             self.fields, self.jet, self.ticks], device=self.device)
        wp.launch(_remap, (self.n, _LAYERS), inputs=[self.glass, self.fields, heat.temperature,
                                                   self.remapped], device=self.device)
        wp.copy(heat.temperature, self.remapped)
        wp.launch(_stir, (self.n, _LAYERS), inputs=[self.fields, heat.temperature, heat.heat_rate],
                  device=self.device)
        heat.step(self.pos, self.dt)

    def _sense(self):
        self.tilt, _, self.src, self.dose, self.spill, self.flight = self.state[:, :6].unbind(1)
        self.mean = self.temp.mean(1)
        self.low, self.high = torch.aminmax(self.temp, dim=1)

    def reset(self, mask=None):
        if mask is None:
            mask = torch.ones_like(self.tick, dtype=torch.bool)
        self.state.masked_fill_(mask[:, None], 0.)
        self.state[:, 2].masked_fill_(mask, self.s0)
        self.temp.masked_fill_(mask[:, None], self.cold)
        self.u.masked_fill_(mask[:, None], 0.)
        wp.to_torch(self.jet).masked_fill_(mask[:, None, None], 0.)
        for field in (self.tick, self.held, wp.to_torch(self.heat.errors)):
            field.masked_fill_(mask, 0)
        self._sense()

    def step(self, actions):
        old = self.progress()
        self.u.copy_(actions.clamp(-1., 1.))
        if self.graph is None:
            with wp.ScopedCapture(device=self.device) as graph:
                self._advance()
            self.graph = graph.graph
        wp.capture_launch(self.graph)
        self._sense()
        # The training rig assumes a secured pivot. The native rig also
        # verifies hand contacts, landing and support under the same actions.
        bad = (wp.to_torch(self.heat.errors) != 0) | (self.state[:, 9] != 0.)
        return self.outcome(old, bad, self.tilt.abs() < .01)

    def close(self):
        self.graph = None
