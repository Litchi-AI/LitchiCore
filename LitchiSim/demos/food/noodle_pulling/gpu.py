"""Device-side gripper control, fold capture and implicit strand dynamics."""

import numpy as np
import warp as wp

from litchisim.engine.backend.custom.strand_batch import Fields, Material, StrandBatch
from .control import Pulling, smooth

F = wp.float64
V = wp.vec3d
PHASES = ("pull", "hold", "gather", "settle", "catch", "display")


@wp.struct
class Motion:
    tick: wp.array(dtype=int)
    phase: wp.array(dtype=int)
    blend: wp.array(dtype=F)
    change: wp.array(dtype=int)
    fold: wp.array(dtype=int)
    target: wp.array(dtype=V)
    hands: wp.array2d(dtype=V)
    start: wp.array2d(dtype=V)
    offset: wp.array2d(dtype=V)
    packed: wp.array2d(dtype=V)
    extent: wp.array3d(dtype=F)
    history: wp.array2d(dtype=V)
    reach: wp.array2d(dtype=F)
    missed: wp.array(dtype=int)


@wp.kernel
def _move(s: Fields, m: Motion, n: int):
    e = wp.tid()
    if m.missed[e] != 0:
        return
    k = m.tick[0]
    u = m.blend[k]
    phase = m.phase[k]
    if phase == 0 or phase == 2:
        for h in range(2):
            a = m.start[e, h]
            m.hands[e, h] = a + (m.target[phase+h]-a)*u
    elif phase == 4:
        count = 1 << m.fold[k]
        stride = n // count
        centre = V()
        for j in range(count):
            centre += s.q[e, stride//2+j*stride]
        a = m.start[e, 1]
        m.hands[e, 1] = a + (centre/F(count)-a)*u


@wp.kernel
def _pins(s: Fields, m: Motion):
    e, i = wp.tid()
    h = s.pin[e, i]-1
    if h >= 0 and m.missed[e] == 0:
        k = m.tick[0]
        u = wp.where(m.phase[k] == 0, m.blend[k], F(0.0))
        s.grip[e, i] = m.hands[e, h] + m.offset[e, i]*(F(1.0)-u) + m.packed[e, i]*u


@wp.func
def _radius(p: Material, s: Fields, e: int, i: int):
    length = wp.max(wp.length(s.q[e, i+1]-s.q[e, i]), F(1.e-8))
    return wp.sqrt(p.volume[i]/(F(3.141592653589793)*length))


@wp.kernel
def _transition(p: Material, s: Fields, m: Motion, n: int):
    e, i = wp.tid()
    k = m.tick[0]
    if m.change[k] == 0:
        return
    phase = m.phase[k]
    f = m.fold[k]
    if phase == 0:
        if m.missed[e] != 0:
            return
        m.offset[e, i] = m.packed[e, i]
        if e == 0:
            m.history[f, i] = s.q[e, i]
    # One lane per world owns the handoff. Read all distances before
    # changing any pin. A missed grasp leaves both previous grips intact.
    if i != 0 or m.missed[e] != 0:
        return
    for side in range(2):
        m.start[e, side] = m.hands[e, side]
    if phase != 3 and phase != 4:
        return
    h = phase - 3
    stride = n // (1 << f)
    first = h * (stride // 2)
    reach = F(0.0)
    for j in range(first, n+1, stride):
        reach = wp.max(reach, wp.length(s.q[e, j] - m.hands[e, h]))
    m.extent[e, f, h] = reach
    if reach > m.reach[e, h]:
        m.missed[e] = k + 1
        return
    for node in range(first, n+1, stride):
        s.pin[e, node] = h+1
        m.offset[e, node] = s.q[e, node] - m.hands[e, h]
        # Stable rank by (height, material index). Centre the accumulated
        # adjacent-radius spacings between the lowest and highest grips.
        z = s.q[e, node][2]
        diff = F(0.0)
        lo = F(1.e30)
        hi = F(-1.e30)
        top = F(0.0)
        bottom = F(0.0)
        for j in range(first, n+1, stride):
            r = F(.5)*(_radius(p, s, e, wp.max(0, j-1)) + _radius(p, s, e, wp.min(n-1, j)))
            zj = s.q[e, j][2]
            if zj < lo:
                lo = zj
                bottom = r
            if zj >= hi:
                hi = zj
                top = r
            if zj < z or (zj == z and j < node):
                diff += r
            elif node != j:
                diff -= r
        m.packed[e, node] = V(F(0.0), F(0.0), F(1.07)*(diff + F(.5)*(top-bottom)))


@wp.kernel
def _tick(m: Motion):
    k = m.tick[0]
    m.tick[0] = wp.min(k+1, m.phase.shape[0]-1)


def _schedule(motion, dt):
    # Only the timing is prescribed. Bights and grip offsets depend on
    # each world's current solution, including during the catching stroke.
    for f in range(motion["folds"]+1):
        for phase in range(2 if f == motion["folds"] else 5):
            length = motion[PHASES[phase]+"_s"]
            t = 0.
            while t+1.e-9 < length:
                t += dt
                yield phase, f, smooth(t/length), int(t+1.e-9 >= length)
    yield 5, motion["folds"], 0., 0


class DevicePulling(Pulling):
    def __init__(self, cfg):
        super().__init__(cfg)
        sim = cfg["sim"]
        self.substeps = sim["substeps"]
        dt = self.dt/self.substeps
        self.batch = b = StrandBatch(self.strand, sim.get("num_envs", 1), dt, self.floor,
                                     device=sim.get("device", cfg.get("device", "cuda:0")))
        self.device = b.device
        self.num_envs = b.num_envs
        self.plan = list(_schedule(self.motion, dt))
        self.pulls = [(k+1)*dt for k, row in enumerate(self.plan) if row[0] == 0 and row[3]]
        self.catches = [(k+1)*dt for k, row in enumerate(self.plan) if row[0] == 4 and row[3]]
        self.initial = self.hands.copy()
        self.m = m = Motion()
        with wp.ScopedDevice(b.device):
            m.tick = wp.zeros(1, dtype=int)
            phase, fold, u, change = zip(*self.plan)
            m.phase = wp.array(phase, dtype=int)
            m.fold = wp.array(fold, dtype=int)
            m.blend = wp.array(u, dtype=F)
            m.change = wp.array(change, dtype=int)
            span = self.motion["pull_span_m"]
            z = self.motion["pull_height_m"]
            m.target = wp.array([[-span/2, 0., z], [span/2, 0., z], *self.motion["gather_points_m"]], dtype=V)
            m.hands = wp.empty((b.num_envs, 2), dtype=V)
            m.start = wp.empty_like(m.hands)
            m.offset = wp.empty(b.nodes, dtype=V)
            m.packed = wp.empty_like(m.offset)
            m.extent = wp.empty((b.num_envs, len(self.catches), 2), dtype=F)
            m.history = wp.empty((len(self.pulls), b.n+1), dtype=V)
            reach = np.asarray([self.motion[k+"_reach_m"] for k in ("handoff", "catch")])
            if not np.isfinite(reach).all() or (reach < 0).any():
                raise ValueError("capture reach must be finite and nonnegative")
            m.reach = wp.array(np.tile(reach, (b.num_envs, 1)), dtype=F)
            m.missed = wp.zeros(b.num_envs, dtype=int)
            self._hands = wp.array(np.tile(self.initial, (b.num_envs, 1, 1)), dtype=V)
            pins = np.zeros(b.nodes, np.int32)
            pins[:, 0], pins[:, -1] = 1, 2
            self._pins = wp.array(pins, dtype=int)
            self.reset()
            self.observe()
            with wp.ScopedCapture(device=b.device) as cap:
                for _ in range(self.substeps):
                    wp.launch(_move, b.num_envs, inputs=[b.s, m, b.n])
                    wp.launch(_pins, b.nodes, inputs=[b.s, m])
                    b.step()
                    wp.launch(_transition, b.nodes, inputs=[b.p, b.s, m, b.n])
                    wp.launch(_tick, 1, inputs=[m])
            self.graph = cap.graph

    def reset(self):
        self.batch.reset()
        self.time = 0.
        self.steps = self.folds = 0
        self.phase = "pull"
        self.events.clear()
        self.samples.clear()
        self.m.tick.zero_()
        self.m.extent.zero_()
        self.m.offset.zero_()
        self.m.packed.zero_()
        self.m.missed.zero_()
        self.m.history.zero_()
        self.diameters = None
        wp.copy(self.m.hands, self._hands)
        wp.copy(self.m.start, self._hands)
        wp.copy(self.batch.s.pin, self._pins)

    def step(self):
        wp.capture_launch(self.graph)
        self.steps += 1
        self.time = self.steps*self.dt
        phase, self.folds, _, _ = self.plan[min(self.steps*self.substeps, len(self.plan)-1)]
        self.phase = PHASES[phase]

    def observe(self, world=0):
        # Host mirrors are used only by the renderer and terminal checks.
        s = self.batch.s
        self.strand.max_grip_error = float(s.grip_error[world:world+1].numpy()[0])
        self.strand.q = s.q[world].numpy().copy()
        self.strand.v = s.v[world].numpy().copy()
        self.strand.rest = s.rest[world].numpy().copy()
        self.hands = self.m.hands[world].numpy().copy()
        pins = s.pin[world].numpy()
        self.held = [np.flatnonzero(pins == i) for i in (1, 2)]

    def verify(self):
        self.observe()
        self.samples.clear()
        self.events.clear()
        extents = self.m.extent.numpy()
        errors = self.batch.s.error.numpy()
        if errors.any():
            e = int(np.flatnonzero(errors)[0])
            raise RuntimeError(f"strand failure in world {e} (flags {errors[e]}, 1=nonfinite, 2=grip, 4=undefined normal)")
        missed = self.m.missed.numpy()
        if missed.any():
            e = int(np.flatnonzero(missed)[0])
            phase, fold, _, _ = self.plan[missed[e]-1]
            h = phase-3
            raise RuntimeError(
                f"{np.count_nonzero(missed)}/{self.num_envs} worlds missed a grasp; "
                f"world {e}, fold {fold+1}, {('handoff', 'catch')[h]} at "
                f"{missed[e]*self.dt/self.substeps:.3f}s: "
                f"{extents[e, fold, h]:.6f} m exceeds {self.m.reach.numpy()[e, h]:.6f} m"
            )
        for f in range(self.folds):
            self.events.append(dict(time_s=self.catches[f], strands=2**(f+1),
                handoff_extent_m=float(extents[0, f, 0]), catch_extent_m=float(extents[0, f, 1])))
        history = self.m.history.numpy()
        saved = self.strand.q, self.time, self.folds, self.held, self.phase, self.hands
        for f, t in enumerate(self.pulls):
            if t > saved[1]+1.e-9:
                break
            self.strand.q = history[f]
            self.time, self.folds, self.phase = t, f, "pull"
            ids = np.arange(0, self.strand.n+1, self.strand.n//(1 << f))
            self.held = [ids[::2], ids[1::2]]
            self.hands = self.m.target.numpy()[:2]
            self.samples.append(self.measure())
        self.strand.q, self.time, self.folds, self.held, self.phase, self.hands = saved
        result = super().verify()
        if self.time+.02 >= self.duration:
            self._check_worlds()
        return result

    def _check_worlds(self):
        s = self.batch.s
        q = s.q.numpy()
        n = self.strand.n
        count = 1 << self.motion["folds"]
        stride = n//count
        radii = np.sqrt(self.strand.volume/(np.pi*np.maximum(
            np.linalg.norm(np.diff(q, axis=1), axis=2), 1.e-8)))
        widths = radii.reshape(self.num_envs, count, stride)
        self.diameters = 2000*np.median(widths[:, :, stride//5:stride-stride//5], axis=2).max(axis=1)
        hands = self.m.hands.numpy()
        pins = np.zeros(n+1, dtype=int)
        pins[::stride] = np.arange(count+1)%2+1
        crosses = (q[:, :-1, 0] < 0) != (q[:, 1:, 0] < 0)
        if not np.all(crosses.sum(axis=1) == count):
            raise RuntimeError("incorrect midplane crossing count")
        e, i = np.where(crosses)
        a = q[e, i]
        d = q[e, i+1]-a
        centres = (a-d*(a[:, 0]/d[:, 0])[:, None]).reshape(self.num_envs, count, 3)
        r = radii[e, i].reshape(self.num_envs, count)
        u, v = np.triu_indices(count, 1)
        gaps = np.linalg.norm(centres[:, u]-centres[:, v], axis=2)-r[:, u]-r[:, v]
        if not (np.all(s.pin.numpy() == pins) and np.all(gaps > -.0025)
                and np.all(self.diameters < self.motion["max_diameter_mm"])
                and np.all(np.linalg.norm(hands[:, 1]-hands[:, 0], axis=1) >= .98*self.motion["pull_span_m"])):
            raise RuntimeError("failed strand grips, spacing, diameter or span")
