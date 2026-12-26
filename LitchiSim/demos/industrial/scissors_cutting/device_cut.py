"""Causal work budget for measured motion of the passive hinge."""
import numpy as np
import warp as wp

from litchisim.engine.backend.custom.swept_area import F, SweptArea


@wp.struct
class Closure:
    anchor: wp.vec3d
    basis: wp.mat33d
    start: F
    center: wp.vec3d
    rotation: wp.mat33d
    angle: F
    closing: F
    energy: F
    work: F
    fracture: F
    brake: F
    peak: F
    preview: F
    invalid: int


@wp.struct
class Process:
    state: wp.array(dtype=Closure)
    pending: wp.array(dtype=int)
    path: wp.array(dtype=wp.vec3d)
    enabled: int
    bearing: F
    half_height: F
    half_width: F
    incremental_area: F
    energy_density: F
    strength: F


@wp.func
def _reset(c: Closure):
    c.anchor = c.center
    c.basis = c.rotation
    c.start = c.angle
    return c


@wp.func
def _open(p: Process, c: Closure):
    return p.enabled == 0 or c.angle > c.start + F(.003)


@wp.func
def account(p: Process, angle: F, center: wp.vec3, basis: wp.mat33, friction: F):
    c = p.state[0]
    c.closing = wp.max(F(0.), c.angle - angle)
    c.angle = angle
    c.center = wp.vec3d(center)
    c.rotation = wp.mat33d(basis)
    amount = wp.max(F(0.), friction-p.bearing) * c.closing
    c.work += amount
    c.energy += amount
    p.state[0] = c


@wp.kernel(enable_backward=False)
def brake(p: Process, hinge: int, v: wp.array2d(dtype=float), loss: wp.array2d(dtype=float)):
    c = p.state[0]
    if _open(p, c):
        c = _reset(c)
        c.energy = F(0.)
        c.brake = F(0.)
    value = p.bearing
    if p.enabled != 0 and F(v[0, hinge]) <= F(1.e-8):
        value += c.brake
    loss[0, hinge] = float(value)
    p.state[0] = c


@wp.kernel(enable_backward=False)
def _corners(p: Process, active: wp.array(dtype=int), corners: wp.array2d(dtype=wp.vec3d)):
    i, j = wp.tid()
    c = p.state[0]
    closing = not _open(p, c) and c.closing > F(1.e-10)
    if i == 0 and j == 0:
        active[0] = int(closing)
    if not closing:
        return
    n = p.path.shape[0]-1
    center = wp.vec3d(c.center)
    rot = wp.mat33d(c.rotation)
    # First n sections span the swept path. Last n test the
    # instantaneous edge, for the final short increment.
    if j < 8 and i < n:
        center = c.anchor
        rot = c.basis
    point = p.path[i % n + (j//4) % 2]
    sy = F(2*((j//2) % 2)-1)
    sz = F(2*(j % 2)-1)
    offset = wp.vec3d(F(0.), sy * p.half_height, sz * p.half_width)
    corners[i, j] = center + rot * (point + offset)


@wp.kernel(enable_backward=False)
def _decide(p: Process, active: wp.array(dtype=int), area: wp.array(dtype=F)):
    c = p.state[0]
    p.pending[0] = 0
    c.preview = F(0.)
    if active[0]:
        n = p.path.shape[0]-1
        lever = F(0.)
        for i in range(n+1):
            lever += wp.length(c.rotation * p.path[i])
        lever /= F(n+1)
        clear = bool(True)
        for i in range(n):
            if area[i] >= F(1.e-15):
                c.preview += area[i]
            if area[i+n] > F(1.e-15):
                clear = False
        if c.preview < F(1.e-15):
            c = _reset(c)
            c.brake = F(0.)
            c.energy = F(0.)
        else:
            required = c.preview * p.energy_density
            # A sampled sweep includes the finite shear zone, even at a stall.
            # Resolve its work over at least the angular width of that zone.
            stroke = wp.max(c.start-c.angle, F(2.)*p.half_height/lever)
            c.brake = wp.max(required-c.energy, F(0.))/stroke + p.strength*lever
            c.peak = wp.max(c.peak, c.brake)
            enough = c.preview >= p.incremental_area or (required <= c.energy and clear)
            if enough and required <= c.energy*F(1.00000001):
                p.pending[0] = 1
    p.state[0] = c


@wp.kernel(enable_backward=False)
def _debit(p: Process, actual_area: F):
    c = p.state[0]
    spent = actual_area * p.energy_density
    c.energy = wp.max(F(0.), c.energy-spent)
    c.fracture += spent
    if c.fracture > c.work + F(1.e-10):
        c.invalid = 1
    p.pending[0] = 0
    p.state[0] = _reset(c)


class CuttingWork:
    def __init__(self, card, device):
        cfg = card.cfg
        c = Closure()
        c.anchor = c.center = wp.vec3d(*card.data.xpos[card.top])
        c.basis = c.rotation = wp.mat33d(*card.data.xmat[card.top])
        c.start = c.angle = float(card.data.qpos[card.hinge_q])
        self.device = device
        self.params = p = Process()
        p.state = wp.array([c], dtype=Closure, device=device)
        p.pending = wp.zeros(1, dtype=int, device=device)
        p.path = wp.array(card.edge_local, dtype=wp.vec3d, device=device)
        p.bearing = card.bearing_friction
        p.enabled = int(cfg.get("cutting_enabled", True))
        p.half_height = cfg["thickness_m"]*.5 + cfg.get("edge_radius_m", .000025)
        p.half_width = cfg["kerf_m"]*.5
        p.incremental_area = cfg.get("cut_increment_m", .0002)*cfg["kerf_m"]
        p.energy_density = cfg["thickness_m"]*cfg["fracture_energy_J_m2"]/cfg["kerf_m"]
        p.strength = cfg["shear_strength_Pa"]*cfg["thickness_m"]**2
        self.sweep = SweptArea(1, 2*(len(card.edge_local)-1), device=device)
        self.sweep.topology(card.sheet.uv, card.sheet.faces)
        self.events = 0

    def sample(self, card):
        p, sweep = self.params, self.sweep
        if not p.enabled:
            return
        vertices = wp.from_torch(card.sheet.state.x[None], dtype=wp.vec3d)
        corners = sweep.hulls.corners
        wp.launch(_corners, corners.shape, device=self.device, inputs=[p, sweep.active, corners])
        area = sweep.measure(vertices)
        wp.launch(_decide, 1, device=self.device, inputs=[p, sweep.active, area])
        # Only the topology owner needs the previous and current poses.
        if p.pending.numpy()[0]:
            sweep.validate()
            actual = card.cut(p.state.numpy()[0])
            if not np.isfinite(actual) or actual < 0.:
                raise RuntimeError("invalid removed material area")
            sweep.topology(card.sheet.uv, card.sheet.faces)
            wp.launch(_debit, 1, device=self.device, inputs=[p, actual])
            self.events += 1

    def observe(self, card):
        self.sweep.validate()
        state = self.params.state.numpy()[0]
        if state["invalid"]:
            raise RuntimeError("fracture exceeded measured closing work")
        card.resistance = float(state["brake"])
        card.peak_resistance = float(state["peak"])
        card.closing_work = float(state["work"])
        card.fracture_work = float(state["fracture"])
