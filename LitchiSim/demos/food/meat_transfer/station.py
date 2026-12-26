"""One captured CUDA step including torque servo and bilateral load feedback."""

import numpy as np
import warp as wp
from scipy.spatial.transform import Rotation

from litchisim.engine.backend.cuda_mj import CudaMjStep, ImplicitData, reduction_levels
from litchisim.engine.backend.custom import stock_contact as tissue
from litchisim.engine.backend.custom import stock_topology as topo
from litchisim.engine.backend.custom.moving_stock import MovingStock
from litchisim.engine.robot import panda_grasp as hand
from litchisim.engine.robot.panda_pair import guard_blade_contacts, monitor, move, tick

from . import contact as ct
from .meat import PLACEMENT, REST, START, Strips
from .model import SPAN, build, fingers
from .motion import HZ, SECONDS, initialize, plan


@wp.kernel
def commands(
    index: wp.array[int],
    path: wp.array2d[float],
    user: wp.array2d[float],
    mode: wp.array[int],
    limits: wp.array[wp.vec2],
    speeds: wp.array[float],
    dt: float,
    stop: wp.array[int],
    q: wp.array2d[float],
    ref: wp.array2d[float],
):
    e, j = wp.tid()
    if stop[e] != 0:
        ref[e, j] = q[e, j]
        ref[e, j + 14] = 0.0
    elif mode[e] == 0:
        ref[e, j] = path[index[0], j]
        ref[e, j + 14] = path[index[0], j + 14]
    else:
        old = ref[e, j]
        pos = wp.clamp(
            old + wp.clamp(user[e, j], -1.0, 1.0) * speeds[j] * dt,
            limits[j][0],
            limits[j][1],
        )
        ref[e, j] = pos
        ref[e, j + 14] = (pos - old) / dt


@wp.kernel
def log(
    step: wp.array[int],
    probe: wp.array2d[wp.spatial_vector],
    w: wp.array2d[wp.spatial_vector],
    knife: int,
    trace: wp.array2d[wp.spatial_vector],
):
    i = step[0]
    for j in range(3):
        trace[i, j] = probe[0, j]
    trace[i, 3] = w[0, knife]


@wp.kernel
def initial_bounds(stock: topo.Solid):
    j = wp.tid()
    if stock.mass[j] > 0.0:
        topo.update_bounds(stock, j)


class Station:
    def __init__(
        self,
        num_envs=1,
        seconds=SECONDS,
        pitch=0.00225,
        toughness=24.0,
        young=86000.0,
        mu=0.68,
        steel=0.19,
        tack=260.0,
        drag=2400.0,
        substeps=4,
        trace=False,
        disable_cut=False,
        spread=False,
        seed=546,
        **params,
    ):
        if not wp.get_device().is_cuda:
            raise ValueError("Meat transfer requires CUDA")
        if (
            not np.isfinite([seconds, steel, tack, drag, *params.values()]).all()
            or min(steel, tack, drag) < 0
            or not 0.04 <= seconds <= SECONDS
            or substeps < 1
        ):
            raise ValueError(
                "Invalid wet contact, friction, substeps, duration or trajectory parameter"
            )
        self.dt = 1.0 / HZ
        self.worlds = W = num_envs
        self.substeps = substeps
        self.steel = steel
        self.tack, self.drag = float(tack), float(drag)
        self.m, self.visuals, self.speeds = build(self.dt)
        m = self.m
        x = self.targets = plan(m, seconds, **params)
        self.host = d = ImplicitData(m)
        initialize(m, d, x[0, :14])
        self.arm = CudaMjStep(
            m, d, device=str(wp.get_device()), num_envs=W, contacts=52, rows=208
        )
        self.arm.model.body_tree = reduction_levels(m)
        self.board = m.geom("block").id
        self.edge = m.geom("steel").id
        self.hand = hand.Grasp(m, self.arm, (self.board, self.edge))
        self.hand.pose = wp.array(fingers(m), dtype=float)
        self.knife = m.body("cleaver").id
        self.ids = [
            m.body("r_" + name + "_distal").id
            for name in (
                "thumb",
                "index_finger",
                "middle_finger",
                "ring_finger",
                "pinky",
            )
        ]
        self.pads = wp.array(self.ids, dtype=int)
        stock = Strips(pitch)
        placement = START
        if spread:
            # Round the starts to simulation precision before adding the
            # seeded offsets. Lane zero stays at the reference poses.
            placement = np.broadcast_to(START, (W, 2, 3)).astype(np.float32)
            rng = np.random.default_rng(seed)
            placement[1:, :, :2] += rng.uniform(-1.0, 1.0, (W - 1, 2, 2)) * [
                0.0005,
                0.001,
            ]
        self.g = MovingStock(
            worlds=W,
            stock=stock,
            span=SPAN,
            fracture_scale=np.ones(stock.nodes, dtype=np.float32),
            placement=placement,
            young=young,
            toughness=toughness,
            mu=mu,
        )
        self._orient(placement)
        self.rolling_memory = wp.zeros(self.g.k, dtype=wp.vec3)
        self.floor_memory = wp.zeros(self.g.k, dtype=wp.vec3)
        self.wet = wp.zeros(self.g.k, dtype=wp.vec3)
        self.film = wp.zeros((W, 6), dtype=float)
        self.flank = wp.zeros(self.g.k, dtype=wp.int8)
        self.pair_memory = wp.zeros(self.g.k, dtype=wp.vec4)
        self.pair_angle = wp.zeros(self.g.k, dtype=wp.vec3)
        self.sharp = wp.full(W, int(not disable_cut), dtype=int)
        self.path = wp.array(x, dtype=float)
        self.max_load = wp.zeros((W, 2), dtype=float)
        self.i = wp.zeros(1, dtype=int)
        self.stop = wp.zeros(W, dtype=int)
        self.peak = wp.zeros((W, 5), dtype=float)
        self.action = wp.array(np.tile(x[0], (W, 1)), dtype=float)
        self.override = wp.zeros((W, 14), dtype=float)
        self.enabled = wp.zeros(W, dtype=int)
        self.limits = wp.array(m.jnt_range[hand.JOINTS], dtype=wp.vec2)
        self.speed_limit = wp.array(self.speeds, dtype=float)
        initial = np.c_[
            d.site_xpos, Rotation.from_matrix(d.site_xmat.reshape(2, 3, 3)).as_quat()
        ]
        self.prev = wp.array(np.tile(initial, (W, 1)), dtype=wp.transform)
        self.old = wp.clone(self.prev)
        self.now = wp.clone(self.prev)
        self.offsets = wp.zeros(W, dtype=wp.vec3)
        self.toolvel = wp.zeros(W * 2, dtype=wp.spatial_vector)
        self.tmp = wp.zeros_like(self.toolvel)
        P = np.c_[d.xpos[self.ids], d.xquat[self.ids][:, [1, 2, 3, 0]]]
        self.last = wp.array(np.tile(P, (W, 1)), dtype=wp.transform)
        self.pose = wp.clone(self.last)
        self.velocity = wp.zeros(W * len(self.ids), dtype=wp.spatial_vector)
        self.diag = wp.zeros((W, 10), dtype=float)
        self.count = wp.zeros(1, dtype=int)
        self.trace = wp.zeros((len(x), 4), dtype=wp.spatial_vector) if trace else None
        data = self.arm.data
        self.initial = [
            (a, wp.clone(a))
            for a in (
                self.action,
                self.prev,
                self.last,
                data.qfrc_bias,
                data.qacc_warmstart,
                data.qfrc_constraint,
                data.ctrl,
                data.qfrc_applied,
                data.xfrc_applied,
            )
        ]

    def enqueue(self):
        g, d = self.g, self.arm.data
        n, W = self.substeps, self.worlds
        wp.launch(
            commands,
            (W, 14),
            [
                self.i,
                self.path,
                self.override,
                self.enabled,
                self.limits,
                self.speed_limit,
                self.dt,
                self.stop,
                self.hand.q,
                self.action,
            ],
        )
        self.hand.step(self.action)
        self.arm.integrate()
        self.hand.observe()
        wp.launch(
            guard_blade_contacts,
            d.naconmax,
            [
                d.nacon,
                d.contact.worldid,
                d.contact.geom,
                d.contact.dist,
                self.hand.groups,
                self.board,
                self.edge,
                self.diag,
                self.stop,
            ],
        )
        d.xfrc_applied.zero_()
        wp.launch(
            move,
            W * 2,
            [
                d.site_xpos,
                d.site_xmat,
                self.prev,
                self.offsets,
                0.0,
                1.0,
                1.0 / self.dt,
                self.old,
                self.now,
                self.toolvel,
                self.tmp,
            ],
        )
        wp.launch(
            ct.sample_hands,
            len(self.last),
            [
                self.last,
                d.xpos,
                d.xmat,
                self.pads,
                1.0 / self.dt,
                self.pose,
                self.velocity,
            ],
        )
        wp.launch(ct.cutting, W, [self.now, self.sharp, g.v.mask])
        self.film.zero_()
        g.carve(self.old, self.now)
        wp.copy(g.v.mask, self.sharp)
        for _ in range(n):
            g.b.load.zero_()
            g.b.pressure.zero_()
            wp.launch(
                ct.contact,
                g.contacts,
                [
                    g.v,
                    g.b,
                    self.now,
                    self.toolvel,
                    self.pose,
                    self.velocity,
                    self.pads,
                    d.xipos,
                    d.xfrc_applied,
                    self.rolling_memory,
                    self.floor_memory,
                    self.flank,
                    self.pair_memory,
                    self.pair_angle,
                    self.wet,
                    self.film,
                    self.tack,
                    self.drag,
                    self.dt / n,
                    g.mu,
                    self.steel,
                    g.young,
                    1.0 / n,
                    self.diag,
                    g.contacts[1],
                ],
            )
            wp.launch(
                tissue.blunt,
                (g.n, 128),
                [g.v, g.b, self.now, SPAN, g.young, 1.0 / n, self.diag],
            )
            wp.launch(
                tissue.integrate, g.n, [g.b, self.dt / n, g.young, g.density, self.diag]
            )
        g.relabel()
        wp.launch(
            ct.feedback,
            W,
            [
                g.v,
                self.now,
                self.knife,
                d.xipos,
                d.xfrc_applied,
                self.stop,
                self.diag,
                self.max_load,
            ],
        )
        if self.trace is not None:
            wp.launch(
                log, 1, [self.i, g.v.probe, d.xfrc_applied, self.knife, self.trace]
            )
        wp.launch(tick, 1, [self.i])
        wp.launch(
            monitor,
            (W, 14),
            [
                self.hand.q,
                self.hand.v,
                self.hand.u,
                self.limits,
                self.speed_limit,
                self.peak,
                d.nacon,
                self.count,
                1,
            ],
        )
        self.arm.check_step()

    def step(self):
        if self.arm.steps >= len(self.targets):
            raise RuntimeError("Episode ended, call reset()")
        self.arm.step(self.enqueue)

    def _orient(self, placement):
        """Assign each disconnected trimming its own free pose after topology setup."""
        from litchisim.engine.backend.custom.stock_topology import SLOTS

        layout = np.broadcast_to(PLACEMENT, (self.worlds, *PLACEMENT.shape)).copy()
        if placement.ndim == 3:
            layout[:, :, :, :2] += (
                placement[:, :, :2] - START.astype(np.float32)[:, :2]
            )[:, :, None, :] * 1000
        b = self.g.b
        center = b.center.numpy().reshape(self.worlds, 2, SLOTS, 3)
        alive = b.mass.numpy().reshape(self.worlds, 2, SLOTS) > 0
        keys = np.argmin(
            np.linalg.norm(
                center[:, :, :, None, :2] - REST[None, None, None, :, :], axis=4
            ),
            axis=3,
        )
        for i in range(self.worlds):
            for j in range(2):
                assert set(keys[i, j, alive[i, j]]) == set(range(len(REST)))
        poses = np.take_along_axis(layout, keys[:, :, :, None], axis=2).reshape(-1, 4)
        rot = Rotation.from_euler("z", poses[:, 2:3], degrees=True)
        # Rotate each trimming around its own local origin, then place it.
        anchor = np.c_[REST[keys.ravel()], np.zeros(len(poses))]
        loc = rot.apply(center.reshape(-1, 3) - anchor)
        loc[:, :2] += poses[:, :2] * 0.001
        loc[:, 2] += poses[:, 3] * 0.001
        self.start_q = wp.array(rot.as_quat(), dtype=wp.quat)
        self.start_p = wp.array(loc, dtype=wp.vec3)
        wp.copy(b.rot, self.start_q)
        wp.copy(b.pos, self.start_p)
        self._bounds()

    def _bounds(self):
        wp.launch(initial_bounds, self.g.n, [self.g.b])

    def reset(self):
        self.arm.reset()
        self.hand.reset()
        for field in (
            self.rolling_memory,
            self.floor_memory,
            self.flank,
            self.wet,
            self.film,
            self.pair_memory,
            self.pair_angle,
            self.diag,
            self.i,
            self.peak,
            self.max_load,
            self.stop,
            self.override,
            self.enabled,
        ):
            field.zero_()
        for dst, src in self.initial:
            wp.copy(dst, src)
        self.g.reset()
        wp.copy(self.g.b.rot, self.start_q)
        wp.copy(self.g.b.pos, self.start_p)
        self._bounds()
        wp.copy(self.pose, self.last)
        if self.trace is not None:
            self.trace.zero_()
