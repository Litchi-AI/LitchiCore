"""Captured 500 Hz two-arm control, two-way tissue load and drink transport."""

import numpy as np
import warp as wp
from scipy.spatial.transform import Rotation

from litchisim.engine.backend.custom import stock_contact as tissue
from litchisim.engine.backend.custom.moving_stock import MovingStock
from litchisim.engine.backend.custom.stock_topology import (
    Solid,
    Volume,
    relative,
    velocity,
)

from ..meat_transfer import contact as ct
from ..meat_transfer.model import SPAN
from . import arms
from . import dynamics as dyn
from .fruit import START, Fruit
from .liquid import Liquid
from .motion import (
    BOARD,
    CUP_ROT,
    CUTTER,
    DT,
    FPS,
    GLASS,
    GRIP,
    HANDLE,
    HEAD,
    HEIGHT,
    HZ,
    NECK,
    PAPER,
    PAPER_BASE,
    PAPER_HEIGHT,
    PAPER_RADIUS,
    PESTLE,
    RADIUS,
    ROD,
    SPOUT,
    TABLE,
    TWIST,
)
from .wet import buoyancy, express, wet_contact


@wp.kernel
def contact(
    v: Volume,
    b: Solid,
    tools: wp.array[wp.transform],
    toolvel: wp.array[wp.spatial_vector],
    pads: wp.array[wp.transform],
    vel: wp.array[wp.spatial_vector],
    ids: wp.array[int],
    com: wp.array2d[wp.vec3],
    applied: wp.array2d[wp.spatial_vector],
    roll: wp.array2d[wp.vec3],
    slip: wp.array2d[wp.vec3],
    flank: wp.array2d[wp.int8],
    pair: wp.array2d[wp.vec4],
    angle: wp.array2d[wp.vec3],
    wet: wp.array2d[wp.vec3],
    film: wp.array2d[float],
    tack: float,
    drag: float,
    dt: float,
    mu: float,
    steel: float,
    young: float,
    weight: float,
    diag: wp.array2d[float],
    width: int,
    poses: wp.array[wp.transform],
    vels: wp.array[wp.spatial_vector],
    feedback: wp.array[wp.spatial_vector],
    board: wp.vec4,
):
    a, lane = wp.tid()
    for index in range(lane, v.surface_count[a], width):
        k = v.surface[a, index]
        ct.patch_contact(
            a,
            k,
            v,
            b,
            tools,
            toolvel,
            pads,
            vel,
            ids,
            com,
            applied,
            roll,
            slip,
            flank,
            pair,
            angle,
            wet,
            film,
            tack,
            drag,
            dt,
            mu,
            steel,
            young,
            weight,
            diag,
            board,
            TABLE,
        )
        i = v.cells[k]
        j = v.owner[a, i]
        h = v.pitch
        if j >= 0 and v.phi[a, i] <= h * 1.04:
            r = relative(b, j, v.rest[k])
            radius = wp.clamp(v.phi[a, i], 0.27 * h, 0.86 * h)
            x = b.pos[j] + r
            f = wet_contact(
                b.pos[j],
                x,
                velocity(b, j, r),
                radius,
                poses,
                vels,
                a // 2,
                young * h * h / 0.012,
                weight,
                feedback,
            )
            if wp.length_sq(f) > 0.0:
                tissue.accumulate(b, j, r, f)


class Station:
    def __init__(
        self,
        num_envs=1,
        pitch=0.002,
        young=96000.0,
        toughness=24.0,
        mu=0.68,
        steel=0.195,
        tack=20.0,
        drag=350.0,
        substeps=4,
        disable_cut=False,
        juice_ml=10.0,
        nozzle=0.005,
        spread=0.0,
        seed=19,
        **kw,
    ):
        device = wp.get_device()
        if not device.is_cuda:
            raise ValueError("Lemon tea requires CUDA")
        if (
            not 0.0 <= juice_ml <= 15.0
            or not np.isfinite(
                [
                    pitch,
                    young,
                    toughness,
                    mu,
                    steel,
                    tack,
                    drag,
                    juice_ml,
                    nozzle,
                    spread,
                    *kw.values(),
                ]
            ).all()
            or pitch < 0.001
            or pitch > 0.004
            or min(steel, tack, drag, spread) < 0.0
            or substeps < 1
        ):
            raise ValueError("Invalid material, resolution or controller parameter")
        self.worlds = n = num_envs
        self.substeps = substeps
        self.m, self.visuals = arms.build()
        self.reference = path = arms.plan(self.m, **kw)
        self.steps = len(path) - 1
        self.path = wp.array(path, dtype=float)
        self.cmd = wp.array(np.tile(path[0, :16], (n, 1)), dtype=float)
        self.clock = wp.zeros(1, dtype=int)
        self.manual = wp.zeros(n, dtype=int)
        self.user = wp.zeros((n, 16), dtype=float)
        limits = np.c_[
            self.m.jnt_range[arms.hand.JOINTS], np.tile([2.175] * 4 + [2.61] * 3, 2)
        ]
        self.limits = wp.array(np.vstack([limits, [0, 1, 6], [0, 2, 6]]), dtype=wp.vec3)
        links, tips = arms.frames(self.m)
        self.links = wp.array(links, dtype=wp.transform)
        self.tips = wp.array(tips, dtype=wp.transform)
        self.palms = wp.zeros(n * 2, dtype=wp.transform)
        self.pads = wp.zeros(n * 5, dtype=wp.transform)
        self.speed = wp.zeros(n * 5, dtype=wp.spatial_vector)
        self.ids = wp.array(np.arange(5), dtype=int)
        self.centers = wp.zeros((n, 5), dtype=wp.vec3)
        self.applied = wp.zeros((n, 5), dtype=wp.spatial_vector)
        self.grip = wp.array(
            np.c_[
                [GRIP, HANDLE, NECK],
                Rotation.from_matrix([TWIST, CUP_ROT, PESTLE]).as_quat(),
            ],
            dtype=wp.transform,
        )
        homes = np.array([CUTTER, GLASS, ROD])
        self.rack = wp.array(homes, dtype=wp.vec3)
        pose = np.c_[homes, np.tile([0.0, 0.0, 0.0, 1.0], (3, 1))]
        self.initial = wp.array(np.tile(pose, (n, 1)), dtype=wp.transform)
        self.pose = wp.clone(self.initial)
        self.prev = wp.clone(self.pose)
        self.vel = wp.zeros(n * 3, dtype=wp.spatial_vector)
        self.held = wp.zeros(n * 3, dtype=int)
        self.load = wp.zeros(n * 3, dtype=wp.spatial_vector)
        self.wrist = wp.zeros_like(self.load)
        self.exported = wp.zeros(n, dtype=float)
        self.lever = wp.zeros(n, dtype=float)
        self.initial_blade = wp.array(np.tile(pose[[0, 0]], (n, 1)), dtype=wp.transform)
        self.blade = wp.clone(self.initial_blade)
        self.old = wp.clone(self.blade)
        self.velocity = wp.zeros(n * 2, dtype=wp.spatial_vector)
        self.liquid = Liquid(
            n,
            device,
            dt=DT,
            radius=RADIUS,
            height=HEIGHT,
            tap=SPOUT,
            paper=PAPER,
            paper_base=PAPER_BASE,
            paper_height=PAPER_HEIGHT,
            paper_radius=PAPER_RADIUS,
            juice_ml=juice_ml,
            nozzle=nozzle,
            muddler_radius=HEAD,
            floor=TABLE,
        )
        stock = Fruit(pitch)
        starts = np.tile(START, (n, 1, 1))
        starts[1:, 0, :2] += np.random.default_rng(seed).uniform(
            -spread, spread, (n - 1, 2)
        )
        self.g = g = MovingStock(
            worlds=n,
            stock=stock,
            span=SPAN,
            fracture_scale=1.0 + 1.15 * stock.rind.astype("f"),
            placement=starts,
            young=young,
            toughness=toughness,
            mu=mu,
        )
        self.mem = [
            wp.zeros(g.k, dtype=t)
            for t in [wp.vec3, wp.vec3, wp.int8, wp.vec4, wp.vec3, wp.vec3]
        ]
        self.film = wp.zeros((n, 6), dtype=float)
        self.sharp = wp.full(n, int(not disable_cut), dtype=int)
        self.diag = wp.zeros((n, 10), dtype=float)
        self.constants = (
            float(tack),
            float(drag),
            DT / substeps,
            float(mu),
            float(steel),
            float(young),
            1.0 / substeps,
        )
        self.reset()
        with wp.ScopedCapture(device=device) as cap:
            self.advance()
        self.graph = cap.graph

    def drive(self):
        wp.launch(
            dyn.actuate,
            (self.worlds, 2),
            [
                self.clock,
                self.path,
                self.user,
                self.manual,
                self.limits,
                self.cmd,
                self.links,
                self.tips,
                self.palms,
                self.pads,
                self.speed,
                self.centers,
            ],
        )

    def reset(self):
        for a in [
            self.exported,
            self.clock,
            self.manual,
            self.user,
            self.diag,
            self.vel,
            self.held,
            self.load,
            self.wrist,
            self.velocity,
            self.lever,
            self.film,
            self.applied,
            *self.mem,
        ]:
            a.zero_()
        self.liquid.reset()
        self.g.reset()
        wp.copy(self.pose, self.initial)
        wp.copy(self.prev, self.initial)
        wp.copy(self.blade, self.initial_blade)
        self.drive()
        self.speed.zero_()
        self.clock.fill_(1)

    def advance(self):
        self.drive()
        g, n, fluid = self.g, self.worlds, self.liquid
        wp.copy(self.old, self.blade)
        wp.launch(
            dyn.move,
            n * 3,
            [
                self.palms,
                self.grip,
                self.rack,
                self.cmd,
                self.pose,
                self.vel,
                self.held,
                self.prev,
                self.load,
                g.v.probe,
                fluid.force,
                self.blade,
                self.velocity,
                self.wrist,
            ],
        )
        wp.launch(ct.cutting, n, [self.blade, self.sharp, g.v.mask])
        g.carve(self.old, self.blade)
        wp.copy(g.v.mask, self.sharp)
        self.film.zero_()
        self.load.zero_()
        self.applied.zero_()
        fluid.sample.zero_()
        for _ in range(self.substeps):
            g.b.load.zero_()
            g.b.pressure.zero_()
            wp.launch(
                contact,
                g.contacts,
                [
                    g.v,
                    g.b,
                    self.blade,
                    self.velocity,
                    self.pads,
                    self.speed,
                    self.ids,
                    self.centers,
                    self.applied,
                    *self.mem,
                    self.film,
                    *self.constants,
                    self.diag,
                    g.contacts[1],
                    self.pose,
                    self.vel,
                    self.load,
                    wp.vec4(*BOARD),
                ],
            )
            wp.launch(
                tissue.blunt,
                (g.n, 128),
                [g.v, g.b, self.blade, SPAN, g.young, 1.0 / self.substeps, self.diag],
            )
            wp.launch(
                buoyancy,
                g.n,
                [
                    g.b,
                    self.pose,
                    self.vel,
                    fluid.state,
                    fluid.sample,
                    g.density,
                    1.0 / self.substeps,
                    self.load,
                ],
            )
            wp.launch(
                tissue.integrate,
                g.n,
                [g.b, DT / self.substeps, g.young, g.density, self.diag],
            )
        g.relabel()
        wp.launch(
            dyn.couple,
            n,
            [
                self.pose,
                self.vel,
                self.pads,
                self.load,
                fluid.sample,
                fluid.state,
                self.lever,
                self.clock,
            ],
        )
        fluid.advance()
        wp.launch(
            express, n, [g.b, self.pose, fluid.sample, fluid.state, self.exported]
        )

    def step(self, steps=HZ // FPS):
        for _ in range(steps):
            wp.capture_launch(self.graph)
