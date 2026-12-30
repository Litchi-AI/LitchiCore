"""Tension-controlled binding on a symmetric five-lead harness fixture.

A Panda/Wuji2 pinches a prethreaded tail. Under load the path
is the common external tangent envelope in the central cross-section. Each
equal-tension corner loads one simply supported beam. A local ratchet
retains the last tooth after release.
"""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral

import numpy as np
import warp as wp

from litchisim.engine.backend.custom.beam import SupportedBeam

F = wp.float64
N = 5
THROAT = 0.009
EXIT = 0.013
RIDGE = 0.00019
ANGLE = 2.0 * np.pi / N
CORNER = 2.0 * np.sin(np.pi / N)


@wp.struct
class Fixture:
    length: F
    unloaded: F
    rigidity: F
    slope: F
    pitch: F
    initial: F
    corner: F
    radius: F
    height: F
    cosine: F
    thickness: F
    ridge: F
    width: F
    normal_k: F
    shear_k: F
    drag: F
    weight: F
    bending: F


@wp.func
def _load(p: Fixture, s: F):
    length = p.length - s
    return wp.max(F(0.0), (p.unloaded - length) / (p.slope + length / p.rigidity))


@wp.func
def _radius(p: Fixture, s: F):
    # The unloaded loop has a short slack range. Under load the support
    # radius decreases by C k T = slope T / (5 k).
    slack = wp.max(F(0.0), p.length - s - p.unloaded)
    return p.radius + (slack - p.slope * _load(p, s)) / (F(5.0) * p.corner)


@wp.func
def _tip(p: Fixture, s: F):
    # Positive distance along minus Y. Include the lock's own motion.
    return s + F(0.5) * p.corner * _radius(p, s)


@wp.func
def _free_sag(x: F, length: F, p: Fixture):
    return (
        p.weight
        * x
        * x
        * (F(6.0) * length * length - F(4.0) * length * x + x * x)
        / (F(24.0) * p.bending)
    )


@wp.func
def _normals(path: wp.array2d(dtype=F), k: int, p: Fixture, s: F):
    # Cantilever under gravity with two unilateral compliant contacts.
    # The two skin points need not share a material station.
    end = _tip(p, s)
    length = s - F(EXIT)
    a = length - end - path[k, 1]
    b = length - end - path[k, 4]
    thumb = a >= F(0.0) and a <= length and wp.abs(path[k, 0]) <= p.width * F(0.5)
    index = b >= F(0.0) and b <= length and wp.abs(path[k, 3]) <= p.width * F(0.5)
    z = p.height + p.cosine * _radius(p, s)
    # The upper face includes the pitch-averaged height of the teeth.
    ridge = wp.where(length - a < F(0.004), F(0.0), p.ridge)
    top = z + p.thickness * F(0.5) + ridge - path[k, 2] - _free_sag(a, length, p)
    low = path[k, 5] - z + p.thickness * F(0.5) + _free_sag(b, length, p)
    n0 = F(0.0)
    n1 = F(0.0)
    ca = F(1.0) / p.normal_k + a * a * a / (F(3.0) * p.bending)
    cb = F(1.0) / p.normal_k + b * b * b / (F(3.0) * p.bending)
    if thumb:
        n0 = wp.max(F(0.0), top / ca)
    if index:
        n1 = wp.max(F(0.0), low / cb)
    if thumb and index:
        x = wp.min(a, b)
        cross = x * x * (F(3.0) * wp.max(a, b) - x) / (F(6.0) * p.bending)
        det = ca * cb - cross * cross
        if top * cb + low * cross > F(0.0) and low * ca + top * cross > F(0.0):
            n0 = (top * cb + low * cross) / det
            n1 = (low * ca + top * cross) / det
    return n0, n1


@wp.kernel(enable_backward=False)
def _pull(
    k: int,
    path: wp.array2d(dtype=F),
    mu: wp.array(dtype=F),
    state: wp.array2d(dtype=F),
    force: wp.array(dtype=F),
    p: Fixture,
):
    i = wp.tid()
    seat = wp.max(p.initial, state[i, 0])
    prev = wp.max(seat, state[i, 1])
    # Only the motion of a loaded pair of skin points supplies work.
    # The series shear spring stores the last step's traction. First
    # contact builds preload but cannot recover earlier free-space motion.
    goal = _tip(p, prev)
    if state[i, 4] > F(0.0) and state[i, 5] > F(0.0):
        goal += path[k, 6] + state[i, 6] / p.shear_k
    # Stick trial: solve tip(s) + (tension(s) + drag)/K = goal.
    # Fixed-point iteration contracts by about 0.1 on this five-lead jig.
    s = prev
    for _ in range(8):
        s = wp.max(seat, s + goal - _tip(p, s) - (_load(p, s) + p.drag) / p.shear_k)
    n0, n1 = _normals(path, k, p, s)
    # Coulomb slip. Both real pads have to carry half the pulling force.
    limit = F(2.0) * mu[i] * wp.min(n0, n1)
    allowed = wp.max(F(0.0), limit - p.drag)
    if limit < p.drag:
        s = seat
    elif allowed < _load(p, s):
        # Invert the stretch + beam compliance law at the friction limit.
        s = wp.max(
            seat,
            p.length
            - (p.unloaded - p.slope * allowed) / (F(1.0) + allowed / p.rigidity),
        )
        n0, n1 = _normals(path, k, p, s)
        if F(2.0) * mu[i] * wp.min(n0, n1) < _load(p, s) + p.drag:
            s = seat
    n0, n1 = _normals(path, k, p, s)
    cap = F(2.0) * mu[i] * wp.min(n0, n1)
    tension = _load(p, s)
    traction = wp.clamp(
        (goal - _tip(p, s)) * p.shear_k, F(0.0), wp.min(cap, tension + p.drag)
    )
    force[i] = tension * p.corner
    state[i, 0] = wp.max(seat, wp.floor(s / p.pitch) * p.pitch)
    state[i, 1] = s
    state[i, 2] = tension
    state[i, 3] = wp.max(F(0.0), p.length - s - p.unloaded) / (F(5.0) * p.corner)
    state[i, 4] = n0
    state[i, 5] = n1
    state[i, 6] = traction
    state[i, 7] = cap
    state[i, 8] = wp.max(state[i, 8], traction)
    state[i, 9] = wp.max(state[i, 9], s)


@dataclass
class CrossSection:
    rods: np.ndarray
    points: np.ndarray
    side: np.ndarray
    normal: np.ndarray
    slot: np.ndarray
    travel: float
    seat: float
    tension: float
    radial_force: float
    balance_error: float
    frame: int
    thumb: float
    index: float
    traction: float
    capacity: float
    peak_traction: float
    peak_travel: float


class Cinch:
    """Quasi-static fixture with a single independent radial beam load per world."""

    def __init__(self, cfg, friction=None):
        from .pinch import Pinch

        p = cfg["cinch"]
        self.p = p
        self.dt = float(cfg["sim"]["dt"])
        self.duration = float(cfg["sim"]["duration"])
        self.radius = cfg["rods"]["radius"]
        m = int(p["stations"])
        if cfg["rods"]["count"] != N or m < 5 or m % 2 != 1:
            raise ValueError(
                "the ring fixture requires five rods and an odd station count >= 5"
            )
        if (
            p["tooth_pitch"] <= 0
            or p["initial_tooth"] < 1
            or p["pawl_drag_n"] < 0
            or p["samples_per_tooth"] < 2
            or min(
                p["tail_bending_nm2"],
                p["tail_line_mass_kg_m"],
                p["pad_stiffness_n_m"],
                p["shear_stiffness_n_m"],
                p["width"],
                p["thickness"],
                p["axial_rigidity_n"],
                p["length"],
                self.radius,
            )
            <= 0
        ):
            raise ValueError("invalid pull fixture or strap material")
        self.mid = m // 2
        self.x = np.linspace(-0.5, 0.5, m) * p["span"]
        self.corner_radius = (
            self.radius + 0.5 * p["thickness"] + p["corner_clearance_m"]
        )
        # The lock housing replaces one of the five circular bends.
        self.unloaded = (
            N * CORNER * p["pitch_radius"] + (N - 1) * ANGLE * self.corner_radius
        )
        count = round(p["length"] / p["tooth_pitch"] * p["samples_per_tooth"])
        self.material = np.linspace(0.0, p["length"], count + 1)
        beam = SupportedBeam(
            self.x,
            (0, m - 1),
            bending_rigidity_nm2=p["bending_rigidity_nm2"],
            shear_rigidity_n=p["shear_rigidity_n"],
        )
        loads = beam.uniform_load(p["line_mass_kg_m"] * 9.81)
        self.response = beam.point_load_response(loads, self.mid, device=p["device"])
        self.slope = N * CORNER**2 * self.response.compliance
        self.initial = p["initial_tooth"] * p["tooth_pitch"]
        clearance = self.initial - EXIT - p["grip_inset"]
        slack = p["length"] - self.initial - self.unloaded
        if min(clearance, p["grip_inset"]) < 0.006 or slack < 0:
            raise ValueError("pinch must start on an unloaded, exposed tail")
        height = (
            p["support_z"]
            - self.response.tare.deflection_m[self.mid]
            + self.corner_radius
        )
        radius = p["pitch_radius"] + slack / (N * CORNER)
        start = np.array(
            [
                0.0,
                -0.5 * CORNER * radius - self.initial + p["grip_inset"],
                height + np.cos(0.5 * ANGLE) * radius,
            ]
        )
        self.steps = round(self.duration / self.dt)
        self.end_time = p["motion"][-1][0]
        if friction is None:
            n = cfg["sim"].get("num_envs", 1)
            if isinstance(n, bool) or not isinstance(n, Integral) or n < 1:
                raise ValueError("sim.num_envs must be a positive integer")
            mu = np.asarray(p["pad_friction"], dtype=float)
            if mu.ndim == 0:
                mu = np.full(n, mu.item())
            elif mu.shape != (n,):
                raise ValueError("cinch.pad_friction must be scalar or one value per world")
        else:
            mu = np.asarray(friction, dtype=float)
        if mu.ndim != 1 or not len(mu) or not np.isfinite(mu).all() or np.min(mu) < 0:
            raise ValueError("provide one nonnegative friction coefficient per world")
        self.num_envs = len(mu)
        self.robot = Pinch(p, start, self.dt, self.steps)
        self.beams = self.response.batch(np.zeros(len(mu)), device=p["device"])
        self.friction = wp.array(mu, dtype=F, device=self.beams.device)
        self.state = wp.zeros((len(mu), 10), dtype=F, device=self.beams.device)
        self.path = wp.array(self.robot.pads, dtype=F, device=self.beams.device)
        jig = Fixture()
        jig.length = p["length"]
        jig.unloaded = self.unloaded
        jig.rigidity = p["axial_rigidity_n"]
        jig.slope = self.slope
        jig.pitch = p["tooth_pitch"]
        jig.initial = self.initial
        jig.corner = CORNER
        jig.radius = p["pitch_radius"]
        jig.height = height
        jig.cosine = np.cos(0.5 * ANGLE)
        jig.thickness = p["thickness"]
        jig.ridge = RIDGE / p["samples_per_tooth"]
        jig.width = p["width"]
        jig.normal_k = p["pad_stiffness_n_m"]
        jig.shear_k = p["shear_stiffness_n_m"]
        jig.drag = p["pawl_drag_n"]
        jig.weight = 9.81 * p["tail_line_mass_kg_m"]
        jig.bending = p["tail_bending_nm2"]
        self.pull = wp.launch(
            _pull,
            dim=len(mu),
            device=self.beams.device,
            inputs=[
                0,
                self.path,
                self.friction,
                self.state,
                self.beams.amplitudes,
                jig,
            ],
            record_cmd=True,
        )
        self.reset()

    def reset(self):
        self.beams.amplitudes.zero_()
        self.beams.reset()
        self.state.zero_()
        self.step(0.0)

    def step(self, time_s):
        self.frame = min(round(time_s / self.dt), self.steps)
        self.pull.set_param_by_name("k", self.frame)
        self.pull.launch()
        self.beams.step(1.0)

    def _tail(self, row, slot, points, normal):
        """Reconstruct the same cantilever as the GPU contact solve."""
        length = row[1] - EXIT
        root = slot[1] - EXIT
        ids = np.flatnonzero(self.material > self.p["length"] - length)
        x = root - points[ids, 1]
        B = self.p["tail_bending_nm2"]
        w = self.p["tail_line_mass_kg_m"] * 9.81
        sag = w * x**2 * (6 * length**2 - 4 * length * x + x * x) / (24 * B)
        slope = w * x * (3 * length**2 - 3 * length * x + x * x) / (6 * B)
        for y, force in zip(
            self.robot.pads[self.frame, [1, 4]], (row[4], -row[5]), strict=True
        ):
            a = root - y
            u = np.minimum(a, x)
            sag += force * u**2 * (3 * np.maximum(a, x) - u) / (6 * B)
            slope += force * u * (2 * a - u) / (2 * B)
        # Treat the small-deflection stations as arc coordinates. Shorten
        # the horizontal projection so bending does not add strap material.
        ds, dz = np.diff(x, prepend=0.0), np.diff(sag, prepend=0.0)
        if np.any(abs(slope) >= 1.0) or np.any(abs(dz) > ds):
            raise RuntimeError("tail outside the small-deflection range")
        points[ids, 1] = root - np.cumsum(np.sqrt(ds * ds - dz * dz))
        points[ids, 2] -= sag
        normal[ids, 1] = -slope
        normal[ids, 2] = np.sqrt(1.0 - slope * slope)

    def observe(self, index=0):
        """Reconstruct material coordinates only at observation boundaries."""
        return self.section(self.state[index].numpy(), self.beams.state[index].numpy())

    def section(self, row, data):
        """Reconstruct one section from the two same-world state rows."""
        seat, progress, tension, slack = row[:4]
        load = data[-4]
        vertical = self.response.tare.deflection_m
        radius = self.p["pitch_radius"] - (data[: len(self.x)] - vertical)
        if radius.min() * CORNER <= 2.0 * self.radius:
            raise RuntimeError("actuator stroke would cause inter-rod penetration")
        alpha = (np.arange(N) + 0.5) * ANGLE
        radial = np.stack((-np.sin(alpha), np.cos(alpha)), axis=1)
        rods = np.zeros((N, len(self.x), 3))
        rods[:, :, 0] = self.x
        rods[:, :, 1:] = radial[:, None, :] * radius[None, :, None]
        rods[:, :, 2] += self.p["support_z"] - vertical
        centers = rods[:, self.mid, 1:] + radial * slack
        gap = CORNER * (radius[self.mid] + slack)
        cr = self.corner_radius
        arc = ANGLE * cr
        slot = np.r_[0.0, centers[0] + [0.0, cr]]
        # s advances in the material, so the tooth spacing reflects strain.
        loaded = self.p["length"] - progress
        s = (
            self.material
            + np.minimum(self.material, loaded) * tension / self.p["axial_rigidity_n"]
        )
        edge = np.minimum((s / (gap + arc)).astype(int), N - 1)
        u = s - edge * (gap + arc)
        start = (1 + edge) * ANGLE
        angle = start + np.maximum(0.0, u - gap) / cr * (edge < N - 1)
        normal = np.column_stack([np.zeros(len(s)), -np.sin(angle), np.cos(angle)])
        tangent = np.column_stack([-np.cos(start), -np.sin(start)])
        line = np.where(edge == N - 1, u, np.minimum(u, gap))
        points = normal * cr
        points[:, 1:] += centers[edge] + tangent * line[:, None]
        side = np.tile([-1.0, 0.0, 0.0], (len(s), 1))
        self._tail(row, slot, points, normal)
        return CrossSection(
            rods,
            points,
            side,
            normal,
            slot,
            progress,
            seat,
            tension,
            load,
            data[-1],
            self.frame,
            *row[4:],
        )
