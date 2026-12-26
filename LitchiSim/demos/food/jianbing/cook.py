"""Deposit actual jet impacts and cook two finite-capacity layers."""

import numpy as np
import warp as wp

from litchisim.engine.backend.custom import shallow_water as sw
from litchisim.engine.backend.custom import slender_jet as sj

from .batter import CAPACITY, PLATE_CP, RHO, Batter, D, R, couple, heat_flux, point


@wp.kernel
def discharge(jet: sj.Jet, feed: wp.array(dtype=D), clock: wp.array(dtype=int)):
    if feed[6] > D(0.0):
        pos = wp.vec3(float(feed[0]), float(feed[1]), float(feed[2]))
        vel = wp.vec3(float(feed[3]), float(feed[4]), float(feed[5]))
        sj.emit(jet, 0, clock[0], 0, feed[6], pos, vel)
    clock[0] += 1


@wp.kernel
def land(p: sw.Pool, jet: sj.Jet, arrival: wp.array(dtype=D)):
    j = wp.tid()
    volume = jet.amount[0, j]
    if volume <= D(0.0) or jet.inside[0, j] == 0:
        return
    x = jet.position[0, j]
    i = int(x[0] / p.dx + 0.5 * float(p.cols)) + p.cols * int(
        x[1] / p.dx + 0.5 * float(p.rows)
    )
    if x[2] <= float(p.h[0, i]) + p.bed[0, i]:
        jet.amount[0, j] = D(0.0)
        wp.atomic_add(jet.captured, 0, volume)
        # Compact impact footprint, normalized even at the edge of the disk.
        width = wp.clamp(0.009 + 0.003 * wp.abs(jet.velocity[0, j][2]), 0.009, 0.018)
        size = int(wp.ceil(width / p.dx)) + 1
        norm = D(0.0)
        for y in range(-size, size + 1):
            for k in range(-size, size + 1):
                z = i + y * p.cols + k
                if z >= 0 and z < p.cols * p.rows:
                    d = point(z, p) - wp.vec2(x[0], x[1])
                    norm += D(wp.max(0.0, 1.0 - wp.dot(d, d) / (width * width)))
        for y in range(-size, size + 1):
            for k in range(-size, size + 1):
                z = i + y * p.cols + k
                if z >= 0 and z < p.cols * p.rows:
                    d = point(z, p) - wp.vec2(x[0], x[1])
                    f = D(wp.max(0.0, 1.0 - wp.dot(d, d) / (width * width)))
                    if f > D(0.0):
                        wp.atomic_add(arrival, z, volume * f / (norm * D(p.dx * p.dx)))


@wp.kernel
def mix(
    p: sw.Pool,
    arrival: wp.array(dtype=D),
    temp: wp.array(dtype=float),
    gel: wp.array(dtype=float),
):
    i = wp.tid()
    dv = arrival[i]
    if dv > D(0.0):
        h = p.h[0, i]
        f = float(h / (h + dv))
        gel[i] *= f
        temp[i] = 22.0 + f * (temp[i] - 22.0)
        p.h[0, i] += dv


@wp.func
def transported(
    p: sw.Pool, i: int, old: wp.array(dtype=D), value: wp.array(dtype=float)
):
    total = old[i] * D(value[i])
    total -= heat_flux(p, i, i + 1, 0, value)
    total -= heat_flux(p, i, i + p.cols, 1, value)
    total += heat_flux(p, i - 1, i, 0, value)
    total += heat_flux(p, i - p.cols, i, 1, value)
    return float(total / p.h[0, i])


@wp.func
def coagulate(g: float, t: float, dt: float, egg: int):
    start = wp.where(egg == 1, 61.0, 57.0)
    k = wp.where(egg == 1, 0.32, 0.27) * wp.pow(
        wp.clamp((t - start) / 24.0, 0.0, 1.0), 2.0
    )
    return wp.clamp(g + (1.0 - g) * (1.0 - wp.exp(-dt * k)), 0.0, 1.0)


@wp.func
def exchange(a: float, b: float, ca: float, cb: float, path: float, dt: float):
    inv = 1.0 / ca + 1.0 / cb
    q = (a - b) * (1.0 - wp.exp(-dt * inv / path)) / inv
    return wp.min(q, cb * wp.max(0.0, 99.0 - b))


@wp.kernel
def energy(
    p: sw.Pool,
    old: wp.array(dtype=D),
    temp: wp.array(dtype=float),
    out: wp.array(dtype=float),
    gel: wp.array(dtype=float),
    updated: wp.array(dtype=float),
    base: wp.array(dtype=float),
    base_set: wp.array(dtype=float),
    iron: wp.array(dtype=float),
    rate: wp.array(dtype=float),
    loss: wp.array(dtype=D),
    dt: float,
    egg: int,
):
    i = wp.tid()
    rate[i] = 0.0
    out[i] = 22.0
    updated[i] = 0.0
    if wp.length(point(i, p)) >= R:
        if p.h[0, i] > D(0.0):
            wp.atomic_add(loss, 0, p.h[0, i])
            p.h[0, i] = D(0.0)
        return
    bed = p.bed[0, i]
    capacity = RHO * CAPACITY * bed
    if bed > 1.0e-8:
        # Cook the lower layer and take any heat for the upper layer from it.
        q0 = exchange(iron[i], base[i], PLATE_CP, capacity, 0.00064 + bed / 1.48, dt)
        rate[i] = -q0 / (dt * PLATE_CP)
        base[i] += q0 / capacity
        base_set[i] = coagulate(base_set[i], base[i], dt, 0)
    h = float(p.h[0, i])
    if h > 1.0e-10:
        t = transported(p, i, old, temp)
        g = transported(p, i, old, gel)
        cap = RHO * CAPACITY * h
        q = float(0.0)  # noqa: UP018 - mutable Warp local
        if bed > 1.0e-8:
            q = exchange(base[i], t, capacity, cap, 0.00025 + (h + bed) / 1.48, dt)
            base[i] -= q / capacity
        else:
            q = exchange(iron[i], t, PLATE_CP, cap, 0.00064 + h / 1.48, dt)
            rate[i] = -q / (dt * PLATE_CP)
        out[i] = t + q / cap
        updated[i] = coagulate(g, out[i], dt, egg)


class Cook(Batter):
    def __init__(self, *, previous=None, **kw):
        super().__init__(ml=0.0, **kw)
        dev = self.dev
        self.egg = int(previous is not None)
        self.base = wp.full(self.n**2, 22.0, dtype=float, device=dev)
        self.base_set = wp.zeros_like(self.base)
        self.next_set = wp.zeros_like(self.base)
        if previous is not None:
            self.pool.bed.assign(previous["h"].reshape(1, -1).astype(np.float32))
            self.base.assign(previous["T"].ravel())
            self.base_set.assign(previous["g"].ravel())
            self.plate.temperature.assign(previous["iron"].ravel())
        self.jet = sj.allocate(
            1,
            round(0.35 / self.dt),
            dev,
            receiver=0,
            mouth=0.024,
            aperture=0.166,
            bottom=0.0,
            radius=0.166,
            floor=-0.07,
        )
        self.level = wp.full(1, -0.1, dtype=float, device=dev)
        self.zero = wp.zeros((1, 1), dtype=wp.vec3, device=dev)
        self.rot = wp.array(
            np.eye(3, dtype="f").reshape(1, 1, 3, 3), dtype=wp.mat33, device=dev
        )
        self.arrival = wp.zeros_like(self.old)
        self.clock = wp.zeros(1, dtype=int, device=dev)
        self.feed = wp.zeros(7, dtype=D, device=dev)
        # Limit graph setup to the active film, stream and contact kernels.
        for kernel in (energy, couple, sw.faces, sj.advect):
            wp.load_module(kernel.module, device=dev)
        self.graphs = []
        for active in (False, True):
            with wp.ScopedCapture(device=dev, force_module_load=False) as cap:
                self.advance(active)
            self.graphs.append(cap.graph)

    def advance(self, active):
        p = self.pool
        plate = self.plate

        def go(kernel, *args, n=self.n**2):
            wp.launch(kernel, n, inputs=list(args), device=self.dev)

        self.load.zero_()
        if active:
            self.arrival.zero_()
            go(discharge, self.jet, self.feed, self.clock, n=1)
            go(
                sj.advect,
                self.jet,
                self.dt,
                self.zero,
                self.rot,
                self.level,
                n=self.jet.amount.shape,
            )
            go(land, p, self.jet, self.arrival, n=self.jet.amount.shape[1])
            go(mix, p, self.arrival, self.t, self.setting)
        go(
            couple,
            p,
            self.t,
            self.tool,
            self.load,
            self.old,
            self.dt,
            self.mu,
            self.setting,
        )
        sw.step(p, self.dt)
        go(
            energy,
            p,
            self.old,
            self.t,
            self.out,
            self.setting,
            self.next_set,
            self.base,
            self.base_set,
            plate.temperature,
            plate.heat_rate,
            self.loss,
            self.dt,
            self.egg,
        )
        wp.copy(self.setting, self.next_set)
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

    def step(self, tool, feed=None):
        self.tool.assign(np.asarray(tool, "f"))
        if feed is not None:
            self.feed.assign(feed)
        wp.capture_launch(self.graphs[int(feed is not None)])
        return self.load.numpy().copy()

    def state(self):
        return {
            k: v.numpy().reshape(self.n, self.n).copy()
            for k, v in zip(
                ["h", "T", "g", "iron", "base_T", "base_g"],
                [
                    self.pool.h,
                    self.t,
                    self.setting,
                    self.plate.temperature,
                    self.base,
                    self.base_set,
                ],
                strict=True,
            )
        }

    def check(self):
        super().check()
        if self.jet.overflow.numpy()[0] or self.jet.amount.numpy().sum() > 1.0e-12:
            raise RuntimeError("Jet buffer overflow or liquid remaining in flight")
