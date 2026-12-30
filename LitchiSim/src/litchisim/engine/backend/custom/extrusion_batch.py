"""Device-resident discharge, flight and conservative deposition on a moving support.

Volumes and dose integrals are in m³ (float64), positions are in m (float32).
The inlet is a control surface. Each increment of actual throughput supplies
one disk of quadrature points. Landing transfers that volume to a depth field.
The demos supply the Newton fixture, hydraulic law, controls and task criteria.
"""

import math

import torch
import warp as wp

from litchisim.engine.backend.cuda_mj import CudaMjStep
from .device import cuda_device
from .hydraulics_controls import reset_rigid

F = wp.float64
DT = wp.constant(.01)
SAMPLES = wp.constant(9)
SLOTS = wp.constant(32)  # 320 ms > flight to the lowest support at either fixture


@wp.struct
class Bed:
    nx: int
    ny: int
    dx: float
    rim: float
    area: float
    radius: float
    density: float
    yield_pa: float
    viscosity: float
    modulus: float
    target: float
    height_scale: float
    floor: wp.array(dtype=float)  # a negative value is outside the receiver


@wp.struct
class Parcel:
    volume: F
    x: wp.vec3
    v: wp.vec3


@wp.struct
class State:
    # The demo sets dose from its live hydraulic state and moves both tools.
    dose: F
    admitted: F
    nozzle: wp.vec3
    receiver: wp.vec3
    v_nozzle: wp.vec3
    v_receiver: wp.vec3
    slot: int
    retained: F
    airborne: F
    spilled: F
    load: float
    contact: float
    height: float
    cx: float
    cy: float
    spread_x: float
    spread_y: float
    span: float
    sectors: wp.vec4
    invalid: int
    potential: float


@wp.struct
class Material:
    state: wp.array(dtype=State)
    parcel: wp.array2d(dtype=Parcel)
    volume: wp.array2d(dtype=F)
    incoming: wp.array2d(dtype=F)
    depth: wp.array2d(dtype=float)
    pressure: wp.array2d(dtype=float)
    # One reduction per world. Components hold airborne and missed volumes,
    # and vertical momentum per density delivered by inelastic impacts.
    impact: wp.array2d(dtype=F)
    overflow: wp.array(dtype=int)


@wp.func
def cell_xy(b: Bed, j: int):
    return b.dx * wp.vec2(float(j % b.nx) - .5 * float(b.nx - 1),
                           float(j // b.nx) - .5 * float(b.ny - 1))


@wp.kernel(enable_backward=False)
def _clear(mask: wp.array(dtype=wp.bool), m: Material):
    i, j = wp.tid()
    if mask[i]:
        if j == 0:
            m.state[i] = State()
            m.overflow[i] = 0
        if j < m.parcel.shape[1]:
            m.parcel[i, j] = Parcel()
        if j < m.volume.shape[1]:
            m.volume[i, j] = F(0.)
            m.incoming[i, j] = F(0.)
            m.depth[i, j] = 0.
            m.pressure[i, j] = 0.
        if j < 3:
            m.impact[i, j] = F(0.)


@wp.kernel(enable_backward=False)
def _flight(b: Bed, m: Material):
    i, j = wp.tid()
    s = m.state[i]
    a = m.parcel[i, j]
    dt = float(DT)
    if j // SAMPLES == s.slot:
        delta = s.dose - s.admitted
        if a.volume > F(0.) or delta < F(0.) or not wp.isfinite(delta):
            m.overflow[i] = 1
        elif delta > F(0.):
            # Equal-area central disk and eight sectors of the outer annulus.
            offset = wp.vec3()
            if j % SAMPLES > 0:
                angle = float(j % SAMPLES - 1) * .7853981634
                offset = (.745356 * b.radius) * wp.vec3(wp.cos(angle), wp.sin(angle), 0.)
            dt *= .5
            a.x = s.nozzle - s.v_nozzle * dt + offset
            a.v = s.v_nozzle - wp.vec3(0., 0., float(delta) / (DT * b.area))
            a.volume = delta / F(SAMPLES)
    if a.volume <= F(0.):
        return
    a.x += a.v * dt - wp.vec3(0., 0., 4.905 * dt * dt)
    a.v[2] -= 9.81 * dt
    local = a.x - s.receiver
    x = int(wp.floor(local[0] / b.dx + .5 * float(b.nx)))
    y = int(wp.floor(local[1] / b.dx + .5 * float(b.ny)))
    k = y * b.nx + x
    inside = x >= 0 and x < b.nx and y >= 0 and y < b.ny
    if inside:
        inside = b.floor[k] >= 0.
    if inside:
        top = b.floor[k] + float(m.volume[i, k]) / (b.dx * b.dx)
        if local[2] <= top:
            wp.atomic_add(m.incoming, i, k, a.volume)
            wp.atomic_add(m.impact, i, 2, a.volume * F(wp.max(0., s.v_receiver[2] - a.v[2])))
            a.volume = F(0.)
    elif local[2] <= b.rim:
        # Open edges are absorbing loss boundaries, including the cup exterior.
        wp.atomic_add(m.impact, i, 1, a.volume)
        a.volume = F(0.)
    if a.volume > F(0.):
        wp.atomic_add(m.impact, i, 0, a.volume)
    m.parcel[i, j] = a


@wp.kernel(enable_backward=False)
def _compress(b: Bed, m: Material):
    i, j = wp.tid()
    s = m.state[i]
    v = m.volume[i, j] + m.incoming[i, j]
    m.incoming[i, j] = F(0.)
    m.volume[i, j] = v
    h = float(v) / (b.dx * b.dx)
    m.depth[i, j] = h
    p = float(0.)
    r = s.nozzle - s.receiver
    d = cell_xy(b, j) - wp.vec2(r[0], r[1])
    if h > 0. and wp.dot(d, d) < b.radius * b.radius:
        # Effective axial compression under the die, capped at 20% strain.
        p = b.modulus * wp.clamp((b.floor[j] + h - r[2]) / h, 0., .2)
    m.pressure[i, j] = p


@wp.func
def _flux(b: Bed, ha: float, za: float, pa: float, hb: float, zb: float, pb: float):
    # Depth-integrated Bingham sheet. The pressure includes gravity along
    # the free surface and compression from the die. Both cells evaluate
    # the same face with opposite signs. Limit each face to 1/5 of the
    # mobile layer so all four simultaneous outflows leave positive mass.
    dh = (ha + za) - (hb + zb) + (pa - pb) / (9.81 * b.density)
    h = ha if dh > 0. else hb
    gradient = 9.81 * b.density * wp.abs(dh) / b.dx
    if h * gradient <= b.yield_pa:
        return 0.
    ratio = b.yield_pa / (h * gradient)
    speed = gradient * h * h * (1. - ratio) * (1. - ratio) * (1. + .5 * ratio) / (3. * b.viscosity)
    return wp.sign(dh) * wp.min(.2 * wp.min(h, wp.abs(dh)), DT * speed * h / b.dx)


@wp.kernel(enable_backward=False)
def _spread(b: Bed, m: Material):
    i, j = wp.tid()
    z = b.floor[j]
    if z < 0.:
        return
    h, p = m.depth[i, j], m.pressure[i, j]
    outgoing = float(0.)
    lost = float(0.)
    for direction in range(4):
        x = j % b.nx + (1 if direction == 0 else 0) - (1 if direction == 1 else 0)
        y = j // b.nx + (1 if direction == 2 else 0) - (1 if direction == 3 else 0)
        k = y * b.nx + x
        inside = x >= 0 and x < b.nx and y >= 0 and y < b.ny
        if inside:
            inside = b.floor[k] >= 0.
        if inside:
            outgoing += _flux(b, h, z, p, m.depth[i, k], b.floor[k], m.pressure[i, k])
        elif z + h > b.rim:
            mobile = wp.min(h, z + h - b.rim)
            lost += _flux(b, mobile, b.rim, p, 0., b.rim, 0.)
    cell = F(b.dx * b.dx)
    m.volume[i, j] -= F(outgoing + lost) * cell
    if lost > 0.:
        wp.atomic_add(m.impact, i, 1, F(lost) * cell)


@wp.kernel(enable_backward=False)
def _balance(b: Bed, m: Material):
    i = wp.tid()
    s = m.state[i]
    s.admitted = s.dose
    s.slot = (s.slot + 1) % SLOTS
    s.airborne = m.impact[i, 0]
    s.spilled += m.impact[i, 1]
    total = F(0.)
    peak = float(0.)
    force = float(0.)
    for j in range(m.volume.shape[1]):
        v = m.volume[i, j]
        if v > F(0.):
            total += v
            peak = wp.max(peak, b.floor[j] + float(v) / (b.dx * b.dx))
        if v < F(0.) or not wp.isfinite(v):
            s.invalid = 1
        force += m.pressure[i, j]
    s.height = peak
    s.contact = force * b.dx * b.dx
    s.retained = total
    s.load = s.contact + b.density * (9.81 * float(total) + float(m.impact[i, 2]) / DT)
    for k in range(3):
        m.impact[i, k] = F(0.)
    err = wp.abs(s.dose - (s.retained + s.airborne + s.spilled))
    if m.overflow[i] != 0 or not wp.isfinite(s.load) or err > F(b.target) * F(2.e-5):
        s.invalid = 1
    m.state[i] = s


@wp.func
def measure(b: Bed, m: Material, i: int):
    s = m.state[i]
    moment = wp.vec4()
    bins = wp.vec4()
    left, right = float(1.), float(-1.)
    for j in range(m.volume.shape[1]):
        v = float(m.volume[i, j])
        if v > 0.:
            xy = cell_xy(b, j)
            x, y = xy[0], xy[1]
            moment += wp.vec4(x, y, x*x, y*y) * v
            if v > b.target * .005:
                left = wp.min(left, x)
                right = wp.max(right, x)
            k = 4 * (j % b.nx) // b.nx
            if b.rim > 0.:
                k = (1 if x > 0. else 0) + (2 if y > 0. else 0)
            bins[k] += v
    moment /= wp.max(1.e-12, float(s.retained))
    s.cx = moment[0]
    s.cy = moment[1]
    s.spread_x = wp.sqrt(wp.max(0., moment[2] - s.cx*s.cx))
    s.spread_y = wp.sqrt(wp.max(0., moment[3] - s.cy*s.cy))
    s.span = wp.max(0., right - left + b.dx)
    s.sectors = bins / b.target
    return s


@wp.struct
class Policy:
    action: wp.array2d(dtype=float)
    obs: wp.array2d(dtype=float)
    reward: wp.array(dtype=float)
    success: wp.array(dtype=wp.bool)
    failure: wp.array(dtype=wp.bool)


@wp.func
def observe_bed(b: Bed, s: State, o: Policy, i: int):
    o.obs[i, 7] = float(s.dose) / b.target
    o.obs[i, 8] = float(s.retained) / b.target
    o.obs[i, 9] = float(s.airborne) / b.target
    o.obs[i, 10] = float(s.spilled) / b.target
    o.obs[i, 11] = s.load / (9.81 * b.target * b.density)
    o.obs[i, 12] = s.height / b.height_scale
    o.obs[i, 13] = (s.nozzle[2] - s.receiver[2] - s.height) / b.height_scale
    o.obs[i, 14] = 2. * s.cx / (b.dx * float(b.nx))
    o.obs[i, 15] = 2. * s.cy / (b.dx * float(b.ny))
    for k in range(4):
        o.obs[i, 16+k] = s.sectors[k] * 4.


@wp.func
def finish(m: Material, s: State, i: int, o: Policy, potential: float, success: bool, failure: bool):
    for k in range(o.obs.shape[1]):
        if not wp.isfinite(o.obs[i, k]):
            s.invalid = 1
            o.obs[i, k] = 0.
    invalid = s.invalid != 0 or not wp.isfinite(potential)
    o.reward[i] = potential - s.potential if not invalid else 0.
    o.failure[i] = failure or invalid
    o.success[i] = success and not o.failure[i]
    s.potential = potential if not invalid else 0.
    m.state[i] = s


class ExtrusionBatch:
    """A policy step repeats device graphs on the caller's Torch stream."""

    obs_dim = 32

    def __init__(self, num_envs, device, seed=0):
        if type(num_envs) is not int or num_envs < 1:
            raise ValueError("expected a positive number of worlds")
        device = torch.device(device)
        if device.type != "cuda":
            raise ValueError("extrusion training needs CUDA")
        self.device = torch.device("cuda", torch.cuda.current_device() if device.index is None else device.index)
        self.n = self.num_envs = num_envs
        self.seed = int(seed) % 2147483647
        wp.init()
        self.wp_device = cuda_device(str(self.device))
        self._all = torch.ones(num_envs, dtype=torch.bool, device=self.device)
        self._actions = torch.zeros((num_envs, self.action_dim), dtype=torch.float32, device=self.device)
        self._obs = torch.zeros((num_envs, self.obs_dim), dtype=torch.float32, device=self.device)
        self._outputs = tuple(torch.zeros_like(self._all, dtype=t) for t in (torch.float32, torch.bool, torch.bool))
        self.policy = p = Policy()
        p.action, p.obs = wp.from_torch(self._actions), wp.from_torch(self._obs)
        p.reward, p.success, p.failure = map(wp.from_torch, self._outputs)
        with wp.ScopedDevice(self.wp_device):
            # Capture conditional Newton steps before the first simulation
            # tick, including the initial solver convergence check.
            self.bed = Bed()
            model, data, batch_sizes = self._fixture()
            self.rigid = CudaMjStep(model, data, device=self.wp_device, num_envs=self.n,
                                    contacts=2, rows=8, batch_sizes=batch_sizes)
            self.microsteps = round(float(DT) / self.rigid.dt)
            self.exchanges = round(self.dt / float(DT))
            if not (math.isclose(self.microsteps * self.rigid.dt, float(DT))
                    and math.isclose(self.exchanges * float(DT), self.dt)):
                raise ValueError("incompatible fixture, material and policy rates")
            self.material = m = Material()
            self.cells = self.bed.nx * self.bed.ny
            grid = (self.n, self.cells)
            m.state = wp.zeros(self.n, dtype=State)
            m.parcel = wp.zeros((self.n, SAMPLES * SLOTS), dtype=Parcel)
            m.volume = wp.zeros(grid, dtype=F)
            m.incoming = wp.zeros(grid, dtype=F)
            m.depth = wp.zeros(grid, dtype=float)
            m.pressure = wp.zeros(grid, dtype=float)
            m.impact = wp.zeros((self.n, 3), dtype=F)
            m.overflow = wp.zeros(self.n, dtype=int)
            with wp.ScopedCapture(device=self.wp_device) as drive:
                self._drive()
                self.rigid.integrate()
                self.rigid.check_step()
            self.drive_graph = drive.graph
            with wp.ScopedCapture(device=self.wp_device) as exchange:
                self._motion()
                wp.launch(_flight, m.parcel.shape, inputs=[self.bed, m])
                wp.launch(_compress, grid, inputs=[self.bed, m])
                wp.launch(_spread, grid, inputs=[self.bed, m])
                wp.launch(_balance, self.n, inputs=[self.bed, m])
            self.exchange_graph = exchange.graph
            self._caller().wait_stream(wp.get_stream(self.wp_device))

    def _caller(self):
        return wp.stream_from_torch(torch.cuda.current_stream(self.device))

    def reset(self, mask=None):
        if mask is None:
            mask = self._all
        if mask.shape != (self.n,) or mask.dtype != torch.bool or mask.device != self.device:
            raise ValueError("expected a CUDA bool vector on the batch device")
        with wp.ScopedStream(self._caller(), sync_enter=False):
            selected = wp.from_torch(mask.contiguous())
            reset_rigid(self.rigid, selected)
            wp.launch(_clear, (self.n, max(self.cells, SAMPLES*SLOTS)), inputs=[selected, self.material])
            self._reset(selected)
            self._sense(selected)

    def observe(self):
        return self._obs.clone()

    @torch.no_grad()
    def step(self, actions):
        if (actions.shape != self._actions.shape or actions.dtype != torch.float32
                or actions.device != self.device):
            raise ValueError("expected float32 actions on the batch device")
        torch.clamp(actions, -1., 1., out=self._actions)
        stream = self._caller()
        with wp.ScopedStream(stream, sync_enter=False):
            for _ in range(self.exchanges):
                for _ in range(self.microsteps):
                    wp.capture_launch(self.drive_graph, stream=stream)
                wp.capture_launch(self.exchange_graph, stream=stream)
            self._sense(wp.from_torch(self._all))
        return tuple(t.clone() for t in self._outputs)

    def close(self):
        self.drive_graph = self.exchange_graph = None
        self.rigid = self.material = self.policy = None
