"""Causal work budget for measured motion of the passive hinge."""
import warp as wp

from litchisim.engine.backend.custom import sheet_topology
from litchisim.engine.backend.custom.swept_area import F, SweptArea


@wp.struct
class Closure:
    tick: int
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
    any_pending: wp.array(dtype=int)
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
def account(p: Process, e: int, angle: F, center: wp.vec3, basis: wp.mat33, friction: F):
    c = p.state[e]
    c.tick += 1
    c.closing = wp.max(F(0.), c.angle - angle)
    c.angle = angle
    c.center = wp.vec3d(center)
    c.rotation = wp.mat33d(basis)
    amount = wp.max(F(0.), friction-p.bearing) * c.closing
    c.work += amount
    c.energy += amount
    p.state[e] = c


@wp.kernel(enable_backward=False)
def brake(p: Process, hinge: int, v: wp.array2d(dtype=float), loss: wp.array2d(dtype=float)):
    e = wp.tid()
    c = p.state[e]
    if _open(p, c):
        c = _reset(c)
        c.energy = F(0.)
        c.brake = F(0.)
    value = p.bearing
    if p.enabled != 0 and F(v[e, hinge]) <= F(1.e-8):
        value += c.brake
    loss[e, hinge] = float(value)
    p.state[e] = c


@wp.kernel(enable_backward=False)
def _corners(p: Process, active: wp.array(dtype=int), corners: wp.array2d(dtype=wp.vec3d)):
    row, j = wp.tid()
    pieces = 2*(p.path.shape[0]-1)
    e = row//pieces
    i = row%pieces
    c = p.state[e]
    closing = (c.tick+1)%4 == 0 and not _open(p, c) and c.closing > F(1.e-10)
    if i == 0 and j == 0:
        active[e] = int(closing)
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
    corners[row, j] = center + rot * (point + offset)


@wp.kernel(enable_backward=False)
def _decide(p: Process, active: wp.array(dtype=int), area: wp.array(dtype=F)):
    e = wp.tid()
    c = p.state[e]
    p.pending[e] = 0
    c.preview = F(0.)
    if active[e]:
        n = p.path.shape[0]-1
        lever = F(0.)
        for i in range(n+1):
            lever += wp.length(c.rotation * p.path[i])
        lever /= F(n+1)
        clear = bool(True)
        for i in range(n):
            if area[2*e*n+i] >= F(1.e-15):
                c.preview += area[2*e*n+i]
            if area[2*e*n+i+n] > F(1.e-15):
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
                p.pending[e] = 1
                wp.atomic_max(p.any_pending, 0, 1)
    p.state[e] = c


@wp.kernel(enable_backward=False)
def _debit(p: Process, actual_area: wp.array(dtype=F), warm: wp.array(dtype=int)):
    e = wp.tid()
    if not p.pending[e]:
        return
    c = p.state[e]
    if actual_area[e] > F(0.):
        warm[e] = 0
    spent = actual_area[e] * p.energy_density
    c.energy = wp.max(F(0.), c.energy-spent)
    c.fracture += spent
    if c.fracture > c.work + F(1.e-10):
        c.invalid = 1
    p.pending[e] = 0
    p.state[e] = _reset(c)


class CuttingWork:
    def __init__(self, card, device, data):
        self.data = data
        self.card = card
        self.batch = card.batch
        self.n = n = data.nworld
        cfg = card.cfg
        c = Closure()
        c.anchor = c.center = wp.vec3d(*card.data.xpos[card.top])
        c.basis = c.rotation = wp.mat33d(*card.data.xmat[card.top])
        c.start = c.angle = float(card.data.qpos[card.hinge_q])
        self.device = device
        self.params = p = Process()
        self.initial = wp.array([c]*n, dtype=Closure, device=device)
        p.state = wp.clone(self.initial)
        p.pending = wp.zeros(n, dtype=int, device=device)
        p.any_pending = wp.zeros(1, dtype=int, device=device)
        self.area = wp.zeros(n, dtype=F, device=device)
        p.path = wp.array(card.edge_local, dtype=wp.vec3d, device=device)
        p.bearing = card.bearing_friction
        p.enabled = int(cfg.get("cutting_enabled", True))
        p.half_height = cfg["thickness_m"]*.5 + cfg.get("edge_radius_m", .000025)
        p.half_width = cfg["kerf_m"]*.5
        p.incremental_area = cfg.get("cut_increment_m", .0002)*cfg["kerf_m"]
        p.energy_density = cfg["thickness_m"]*cfg["fracture_energy_J_m2"]/cfg["kerf_m"]
        p.strength = cfg["shear_strength_Pa"]*cfg["thickness_m"]**2
        self.sections = len(card.edge_local)-1
        self.sweep = SweptArea(n, 2*self.sections, device=device)
        self.graph = None

    def reset(self):
        wp.copy(self.params.state, self.initial)
        self.params.pending.zero_()
        self.params.any_pending.zero_()
        self.sweep.hulls.invalid.zero_()
        self.area.zero_()

    def _commit(self):
        p = self.params
        wp.launch(sheet_topology.subtract, self.n, inputs=[
            self.batch.mesh, self.sweep.hulls, p.pending, self.sections, self.area])
        self.batch.rebuild(self.data.time)
        wp.launch(_debit, self.n, inputs=[p, self.area, self.card.contact.params.prior_size])

    def sample(self):
        p, sweep = self.params, self.sweep
        if not p.enabled:
            return
        if self.graph is None:
            with wp.ScopedCapture(device=self.device) as capture:
                p.any_pending.zero_()
                corners = sweep.hulls.corners
                wp.launch(_corners, corners.shape, inputs=[p, sweep.active, corners])
                area = sheet_topology.measure(sweep, self.batch.mesh)
                wp.launch(_decide, self.n, inputs=[p, sweep.active, area])
                wp.capture_if(p.any_pending, self._commit)
            self.graph = capture.graph
        wp.capture_launch(self.graph)

    def observe(self, card):
        state = self.params.state[:1].numpy()[0]
        card.resistance = float(state["brake"])
        card.peak_resistance = float(state["peak"])
        card.closing_work = float(state["work"])
        card.fracture_work = float(state["fracture"])
