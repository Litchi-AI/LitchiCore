"""Thin viscous batter and a conducting iron plate in plate coordinates."""

import numpy as np
import warp as wp

from litchisim.engine.backend.custom import shallow_water as sw
from litchisim.engine.backend.custom.particle_thermal import ParticleThermalSolver

from .scene import HALF, RAD, THICK, M

RHO = wp.constant(1060.0)
CAPACITY = wp.constant(3600.0)
PLATE_CP = wp.constant(13300.0)
R = wp.constant(RAD * M)
SPAN = wp.constant(HALF)
RIM = wp.constant(THICK * M * 0.5)
STIFFNESS = wp.constant(13.0)
D = wp.float64


@wp.func
def point(i: int, p: sw.Pool):
    return wp.vec2(
        (float(i % p.cols) - 0.5 * float(p.cols - 1)) * p.dx,
        (float(i // p.cols) - 0.5 * float(p.rows - 1)) * p.dx,
    )


@wp.func
def traction(x: wp.vec2, h: float, bed: float, tool: wp.array(dtype=float)):
    # Lower edge centre, horizontal unit vectors and slope of the actual edge.
    u = wp.vec2(tool[3], tool[4])
    n = wp.vec2(u[1], -u[0])
    delta = x - wp.vec2(tool[0], tool[1])
    along = wp.dot(delta, u)
    across = wp.dot(delta, n)
    gap = wp.max(0.0, tool[2] - bed + along * tool[5])
    submerged = wp.max(0.0, h - gap)
    footprint = wp.clamp((SPAN + 0.001 - wp.abs(along)) / 0.002, 0.0, 1.0) * wp.clamp(
        (RIM + 0.00175 - wp.abs(across)) / 0.0035, 0.0, 1.0
    )
    fraction = footprint * submerged / wp.max(h, 1.0e-7)
    vel = wp.vec2(tool[6], tool[7]) + along * wp.vec2(tool[9], tool[10])
    # The blade obstructs flow normal to its edge. Shear along the edge
    # entrains a smaller fraction of the depth-averaged speed.
    v = wp.dot(n, vel) * n + 0.35 * wp.dot(u, vel) * u
    return wp.vec4(v[0], v[1], fraction, footprint * submerged)


@wp.func
def compression(x: wp.vec2, h: float, bed: float, tool: wp.array(dtype=float)):
    delta = x - wp.vec2(tool[0], tool[1])
    u = wp.vec2(tool[3], tool[4])
    along = wp.dot(delta, u)
    across = wp.abs(delta[0] * u[1] - delta[1] * u[0])
    gap = wp.max(0.0, tool[2] - bed + along * tool[5])
    side = wp.clamp((0.0048 - across) / 0.002, 0.0, 1.0)
    ends = wp.clamp((SPAN + 0.00175 - wp.abs(along)) / 0.002, 0.0, 1.0)
    return STIFFNESS * 9.81 * wp.max(0.0, h - gap) * side * ends


@wp.kernel
def couple(
    p: sw.Pool,
    temp: wp.array(dtype=float),
    tool: wp.array(dtype=float),
    wrench: wp.array(dtype=float),
    old: wp.array(dtype=D),
    dt: float,
    viscosity: float,
    setting: wp.array(dtype=float),
):
    i = wp.tid()
    x = point(i, p)
    h = float(p.h[0, i])
    old[i] = p.h[0, i]
    if wp.length(x) > R + 0.004:
        return
    s = p.speed[0, i]
    area = p.dx * p.dx
    bed = p.bed[0, i]
    pressure = compression(x, h, bed, tool)
    v = wp.vec2()
    force = wp.vec3()
    for k in range(2):
        j = i + 1
        if k == 1:
            j = i + p.cols
        h2 = float(p.h[0, j])
        hm = wp.max(h, h2)
        if hm > 1.0e-7:
            xf = (x + point(j, p)) * 0.5
            f = traction(xf, hm, 0.5 * (bed + p.bed[0, j]), tool)
            t = (temp[i] * h + temp[j] * h2) / (h + h2)
            # Bottom shear for slow film flow. The apparent viscosity rises
            # as the batter heats. This is a regularized setting curve.
            mu = viscosity * (
                1.0 + 45.0 * wp.pow(wp.clamp((t - 54.0) / 27.0, 0.0, 1.0), 2.0)
            )
            # The irreversible conversion advects with each portion.
            set_fraction = (setting[i] * h + setting[j] * h2) / (h + h2)
            mu *= 1.0 + 350.0 * set_fraction * set_fraction
            drag = 3.0 * mu / (RHO * wp.max(hm * hm, 1.0e-8))
            sill = wp.max(bed, p.bed[0, j])
            g = 9.81 * (wp.max(h + bed, sill) - wp.max(h2 + p.bed[0, j], sill)) / p.dx
            free = (s[k] + dt * g) / (1.0 + dt * drag)
            # Pressure under the moving blade expels excess volume through
            # the same faces that advect liquid and its sensible heat.
            push = (pressure - compression(point(j, p), h2, p.bed[0, j], tool)) / p.dx
            alpha = 1.0 - wp.exp(-dt * 1250.0 * f[2])
            dv = alpha * (f[k] - free) + dt * push / (1.0 + dt * drag)
            # The shared face update adds the hydrostatic gradient and
            # performs the donor-limited transport in double precision.
            v[k] = free + dv - dt * g
            mobile = wp.where(free + dv > 0.0, h, h2)
            force[k] = -RHO * mobile * area * dv / dt
    p.speed[0, i] = v
    if h > 1.0e-7:
        f = traction(x, h, bed, tool)
        normal = RHO * (9.81 * f[3] + pressure)
        force[2] = normal * area
    if bed > 0.0:
        # Compressible contact with the already set base on the egg pass.
        c = traction(x, bed, 0.0, tool)
        normal_load = 1.1e6 * c[3] * area
        tang = wp.vec2(c[0], c[1])
        slide = -0.24 * normal_load * tang / wp.sqrt(wp.dot(tang, tang) + 0.0001)
        force += wp.vec3(slide[0], slide[1], normal_load)
    if wp.dot(force, force) > 0.0:
        z = tool[2]
        r = wp.vec3(x[0] - tool[0], x[1] - tool[1], bed + 0.5 * h - z)
        torque = wp.cross(r, force)
        for k in range(3):
            wp.atomic_add(wrench, k, force[k])
            wp.atomic_add(wrench, k + 3, torque[k])


@wp.func
def heat_flux(p: sw.Pool, i: int, j: int, k: int, temp: wp.array(dtype=float)):
    a = sw.amount(p, 0, i, j, k)
    return a * D(wp.where(a >= D(0.0), temp[i], temp[j]))


@wp.kernel
def energy(
    p: sw.Pool,
    old: wp.array(dtype=D),
    temp: wp.array(dtype=float),
    out: wp.array(dtype=float),
    plate: wp.array(dtype=float),
    rate: wp.array(dtype=float),
    spill: wp.array(dtype=D),
    dt: float,
):
    i = wp.tid()
    h = p.h[0, i]
    rate[i] = 0.0
    out[i] = 22.0
    if wp.length(point(i, p)) >= R:
        if h > D(0.0):
            wp.atomic_add(spill, 0, h)
            p.h[0, i] = D(0.0)
        return
    if h > D(1.0e-10):
        eth = old[i] * D(temp[i])
        eth -= heat_flux(p, i, i + 1, 0, temp)
        eth -= heat_flux(p, i, i + p.cols, 1, temp)
        eth += heat_flux(p, i - 1, i, 0, temp)
        eth += heat_flux(p, i - p.cols, i, 1, temp)
        t = float(eth / h)
        # Two finite heat capacities exchange energy through contact and a
        # film resistance. Temperatures stop short of bulk boiling.
        cap = RHO * CAPACITY * float(h)
        conductance = 1.0 / (0.00064 + float(h) / 1.48)
        a = 1.0 / cap + 1.0 / PLATE_CP
        q = (plate[i] - t) * (1.0 - wp.exp(-dt * conductance * a)) / a
        q = wp.min(q, cap * wp.max(0.0, 99.0 - t))
        rate[i] = -q / (dt * PLATE_CP)
        out[i] = t + q / cap


def grid(n):
    dx = 0.36 / n
    y, x = np.mgrid[:n, :n]
    return (x - (n - 1) * 0.5) * dx, (y - (n - 1) * 0.5) * dx, dx


class Batter:
    def __init__(
        self,
        n=144,
        rate=1000,
        ml=92.0,
        viscosity=0.49,
        plate_c=168.0,
        diffusivity=1.2e-5,
        device="cuda:0",
    ):
        self.dev = wp.get_device(device)
        self.dt = 1 / rate
        self.mu = viscosity
        self.n = n
        x, y, self.dx = grid(n)
        # A freshly ladled mound, specified by its total volume.
        dome = np.maximum(
            0.0, 1.0 - ((x + 0.012) / 0.056) ** 2 - ((y - 0.007) / 0.060) ** 2
        )
        depth = dome * (ml * 1.0e-6 / (np.sum(dome) * self.dx**2))
        dev = self.dev
        self.pool = p = sw.allocate(1, n, n, self.dx, 0.0, dev)
        p.h.assign(depth.reshape(1, -1))
        p.acceleration.assign(np.array([[0, 0, -9.81]], np.float32))
        count = n * n
        self.tool = wp.zeros(12, dtype=float, device=dev)
        self.load = wp.zeros(6, dtype=float, device=dev)
        self.loss = wp.zeros(1, dtype=D, device=dev)
        self.old = wp.empty(count, dtype=D, device=dev)
        self.t = wp.full(count, 22.0, dtype=float, device=dev)
        self.out = wp.empty_like(self.t)
        self.setting = wp.zeros_like(self.t)
        z = np.where(np.hypot(x, y) < RAD * M, 0.0, -0.1)
        self.xyz = wp.array(
            np.stack([x, y, z], axis=2).reshape(-1, 3).astype(np.float32),
            dtype=wp.vec3,
            device=dev,
        )
        span = 1.35
        alpha = diffusivity * span**2 / (1.0 - 1.0 / span**2) ** 3
        self.plate = plate = ParticleThermalSolver(
            count,
            device=dev,
            initial_temperature=plate_c,
            smoothing_length=span * self.dx,
            diffusivity=alpha,
            max_neighbors=8,
        )
        self.contacts = plate.build_topology(self.xyz)
        self.next = wp.empty_like(plate.temperature)
        self.delta = wp.empty_like(plate.temperature)
        self.graph = None
        if dev.is_cuda and type(self) is Batter:
            with wp.ScopedCapture(device=dev, force_module_load=True) as capture:
                self.launch()
            self.graph = capture.graph

    def launch(self):
        p = self.pool
        plate = self.plate
        dev = self.dev
        self.load.zero_()
        wp.launch(
            couple,
            self.n**2,
            inputs=[
                p,
                self.t,
                self.tool,
                self.load,
                self.old,
                self.dt,
                self.mu,
                self.setting,
            ],
            device=dev,
        )
        sw.step(p, self.dt)
        wp.launch(
            energy,
            self.n**2,
            inputs=[
                p,
                self.old,
                self.t,
                self.out,
                plate.temperature,
                plate.heat_rate,
                self.loss,
                self.dt,
            ],
            device=dev,
        )
        wp.copy(self.t, self.out)
        plate.evaluate(
            self.xyz,
            plate.temperature,
            self.dt,
            topology=self.contacts,
            temperature_out=self.next,
            temperature_delta=self.delta,
        )
        wp.copy(plate.temperature, self.next)

    def step(self, tool):
        self.tool.assign(np.asarray(tool, np.float32))
        if self.graph is not None:
            wp.capture_launch(self.graph)
        else:
            self.launch()
        return self.load.numpy().copy()

    def check(self):
        self.plate.validate()
        if self.pool.invalid.numpy().any():
            raise RuntimeError("Invalid depth or CFL violation")
