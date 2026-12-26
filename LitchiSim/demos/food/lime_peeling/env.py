"""MuJoCo Warp arms with reactive fingertip contact on a moving cut field."""

from pathlib import Path

import numpy as np
import torch
import warp as wp

from demos.food.lime_slicing import drive, env
from demos.food.lime_slicing.arms import BOARD
from demos.food.lime_slicing.fruit import FruitWorld
from litchisim.engine.backend.custom.stock_contact import accumulate, f_contact
from litchisim.engine.backend.custom.stock_topology import (
    SLOTS,
    Solid,
    Volume,
    relative,
    velocity,
)
from litchisim.engine.robot import panda_grasp as hand

from . import motion


@wp.kernel
def pose(
    pos: wp.array2d[wp.vec3],
    rot: wp.array2d[wp.mat33],
    targets: wp.array2d[wp.vec3],
    matrices: wp.array2d[wp.mat33],
    ids: wp.array[int],
    origin: wp.array2d[wp.vec3],
    orientation: wp.array2d[wp.mat33],
    tip_axes: wp.array[wp.vec3],
    caps: wp.array2d[wp.vec3],
    axes: wp.array2d[wp.vec3],
):
    e = wp.tid()
    # MJCF sites are ordered by parent body. The free knife is last.
    for a in range(2):
        targets[e, a] = pos[e, 1 - a]
        matrices[e, a] = rot[e, 1 - a]
    for k in range(5):
        i = ids[k]
        caps[e, k] = origin[e, i]
        axes[e, k] = orientation[e, i] * tip_axes[k]


@wp.kernel
def touch(
    v: Volume,
    b: Solid,
    ids: wp.array[int],
    root: int,
    caps: wp.array2d[wp.vec3],
    axes: wp.array2d[wp.vec3],
    com: wp.array2d[wp.vec3],
    tree: wp.array2d[wp.vec3],
    motion: wp.array2d[wp.spatial_vector],
    reaction: wp.array2d[wp.spatial_vector],
    points: wp.array2d[wp.vec3],
    tip_load: wp.array2d[float],
    young: float,
    weight: float,
    diagnostic: wp.array2d[float],
    width: int,
):
    a, lane = wp.tid()
    e = a // 2
    for cursor in range(lane, v.surface_count[a], width):
        k = v.surface[a, cursor]
        i = v.cells[k]
        j = v.owner[a, i]
        if j < 0:
            continue
        r = relative(b, j, v.rest[k])
        x = b.pos[j] + r
        h = v.pitch
        radius = wp.clamp(v.phi[a, i], 0.27 * h, 0.86 * h)
        for u in range(5):
            arm = x - caps[e, u]
            if wp.length_sq(arm) > 0.031 * 0.031:
                continue
            axis = axes[e, u]
            sep = arm - axis * wp.clamp(wp.dot(axis, arm), 0.0, 0.019)
            overlap = radius + 0.008 - wp.length(sep)
            if overlap <= 0.0:
                continue
            # cvel in MuJoCo stores angular and linear velocity at the
            # kinematic tree COM, whereas applied wrenches use each body COM.
            tip = ids[u]
            cv = motion[e, tip]
            vel = wp.spatial_bottom(cv) + wp.cross(
                wp.spatial_top(cv), x - tree[e, root]
            )
            force = f_contact(
                wp.normalize(sep),
                overlap,
                velocity(b, j, r) - vel,
                young * h * h / 0.010,
                1.3,
            )
            accumulate(b, j, r, force)
            f = -force * weight
            wp.atomic_add(
                reaction, e, tip, wp.spatial_vector(f, wp.cross(x - com[e, tip], f))
            )
            wp.atomic_add(
                v.probe, e, 2, wp.spatial_vector(f, wp.cross(x - points[e, 1], f))
            )
            wp.atomic_add(tip_load, e, u, wp.length(f))
            wp.atomic_max(diagnostic, e, 1, overlap)


@wp.kernel
def limit(
    b: Solid,
    load: wp.array2d[float],
    travel: wp.array2d[float],
    probe: wp.array2d[wp.spatial_vector],
    peak: wp.array2d[float],
    stop: wp.array[int],
):
    e = wp.tid()
    f = wp.length(wp.spatial_top(probe[e, 2]))
    peak[e, 1] = wp.max(peak[e, 1], f)
    # Integrate signed yaw only under a loaded multi-finger grasp.
    q = b.rot[2 * e * SLOTS]
    u = wp.quat_rotate(q, wp.vec3(1.0, 0.0, 0.0))
    angle = wp.atan2(u[1], u[0])
    delta = angle - travel[e, 0]
    travel[e, 0] = angle
    n = int(0)
    for k in range(5):
        if load[e, k] > 0.25:
            n += 1
    if n >= 2 and f > 1.0:
        travel[e, 1] += wp.atan2(wp.sin(delta), wp.cos(delta))
    if f > 30.0:
        stop[e] = 1


@wp.kernel
def nominal_origin(
    step: wp.array[int],
    shift: wp.array[wp.vec3],
    origin: wp.array[wp.vec3],
    ref: wp.array[wp.vec3],
):
    # Follow the observed error relative to the nominal press path.
    # Only the first stock is tracked. Leave reset and body poses alone.
    i = 2 * wp.tid() * SLOTS
    ref[i] = origin[i] + shift[step[0]]


class Station(drive.Station):
    tool_count = 1
    patch = 0.0030

    def __init__(
        self,
        *,
        seconds=motion.SECONDS,
        hz=500,
        substeps=8,
        num_envs=1,
        hold=0.0439,
        depth=0.00090,
        turn=71.0,
        radius=0.0245,
        pitch=0.0016,
        trace=False,
        **fruit,
    ):
        if not wp.get_device().is_cuda or num_envs < 1:
            raise ValueError("Use one or more CUDA environments")
        if (
            not 0.04 <= seconds <= motion.SECONDS
            or hz <= 0
            or substeps < 2
            or substeps % 2
            or not np.isfinite([hold, depth, turn, radius]).all()
        ):
            raise ValueError(
                "Check duration, finite commands, servo rate and even substeps"
            )
        self.worlds = num_envs
        self.dt, self.substeps = 1.0 / hz, substeps
        self.m, self.visuals, self.speeds = motion.build(self.dt)
        x, gain, watch, centerline = motion.plan(
            self.m, hz, seconds, depth, hold, turn, radius
        )
        self._hardware(
            x, True, initialize=motion.initialize, names=("tool_body0", "palm1")
        )
        closing = hand.finger_targets(self.m)
        closing[1, 20:] = motion.PRESS
        self.hand.pose = wp.array(closing, dtype=float)
        self.g = FruitWorld(
            worlds=num_envs,
            pitch=pitch,
            stock=motion.Lime(pitch),
            placement=motion.PLACEMENT,
            **fruit,
        )
        self.centerline = wp.array(centerline, dtype=wp.vec3)
        self.reference = wp.clone(self.g.p0)
        self._buffers(x, gain, watch, trace, sites=[1, 0], pads=np.empty((0, 2, 3)))
        self.tip_axes = wp.array(motion.TIP_AXES, dtype=wp.vec3)
        tips = [self.m.body(f"r_{name}_distal").id for name in motion.TIP_NAMES]
        self.tip = wp.array(tips, dtype=int)
        self.tip_ids = tips
        self.travel = wp.zeros((num_envs, 2), dtype=float)
        self.root = int(self.m.body_rootid[tips[0]])
        self.caps = wp.empty((num_envs, 5), dtype=wp.vec3)
        self.axes = wp.empty_like(self.caps)
        self.site = wp.empty_like(self.arm.data.site_xpos)
        self.rot = wp.empty_like(self.arm.data.site_xmat)
        self.tip_load = wp.zeros((num_envs, 5), dtype=float)
        self.reset()

    def _follow(self, g, d):
        wp.launch(
            limit,
            self.worlds,
            [g.b, self.tip_load, self.travel, g.v.probe, self.max_load, self.stop],
        )
        wp.launch(
            nominal_origin, self.worlds, [self.i, self.centerline, g.p0, self.reference]
        )
        wp.launch(
            drive.follow,
            self.worlds,
            [
                self.i,
                self.watch,
                self.reference,
                g.b,
                d.xfrc_applied,
                self.rods,
                g.v.flags,
                self.diag,
                self.dt,
                self.shift,
                self.stop,
                self.max_load,
            ],
        )

    def _move(self, d):
        wp.launch(
            pose,
            self.worlds,
            [
                d.site_xpos,
                d.site_xmat,
                self.site,
                self.rot,
                self.tip,
                d.xpos,
                d.xmat,
                self.tip_axes,
                self.caps,
                self.axes,
            ],
        )
        self._move_tools(self.site, self.rot)
        self.tip_load.zero_()

    def _contact(self, g, d, n):
        super()._contact(g, d, n)
        wp.launch(
            touch,
            g.contacts,
            [
                g.v,
                g.b,
                self.tip,
                self.root,
                self.caps,
                self.axes,
                d.xipos,
                d.subtree_com,
                d.cvel,
                d.xfrc_applied,
                self.site,
                self.tip_load,
                g.young,
                1.0 / n,
                self.diag,
                g.contacts[1],
            ],
        )

    def reset(self):
        super().reset()
        self.travel.zero_()
        self._move(self.arm.data)


class Env(env.Env):
    station_type = Station
    config = Path(__file__).with_name("config.yaml")

    def _task_views(self):
        s = self.station
        self.views.update(
            fingertips=wp.to_torch(s.tip_load),
            p=wp.to_torch(s.site),
            angles=wp.to_torch(s.travel),
        )
        self.digits = torch.as_tensor(s.tip_ids, dtype=torch.long, device=self.device)
        g = s.g.geo
        depth = (1.0 - np.linalg.norm(g.xyz / motion.R, axis=1)) * motion.R.min()
        inside = np.linalg.norm(g.xyz / [0.023, 0.023, 0.031], axis=1) < 1.0

        def cells(mask):
            return torch.as_tensor(g.cells[mask], device=self.device, dtype=torch.long)

        self.skin, self.core = cells(depth < 0.0016), cells(inside)
        self.original = (
            2
            * SLOTS
            * torch.arange(self.num_envs, device=self.device, dtype=torch.int32)
        )[:, None]

    def observe(self):
        obs = super().observe()
        obs["finger_wrench"] = self.wrench.index_select(1, self.digits)
        return obs

    def potential(self, obs):
        # The largest descendant retains its parent ID. Distinguish material
        # recovered as separate peels from material lost to the kerf.
        owner = obs["owner"][:, 0].flatten(1)
        rind = owner.index_select(1, self.skin)
        peeled = (rind != self.original).float().mean(1)
        recovered = (rind > self.original).float().mean(1)
        retained = (owner.index_select(1, self.core) == self.original).float().mean(1)
        pieces = obs["counts"][:, :, 1]
        mass = obs["mass"]
        usable = (mass[:, 0, 1:] >= 0.003).sum(1)
        turned = obs["angles"][:, 1].abs()
        legal = (
            (self.stop == 0)
            & (self.collision == 0)
            & (self.invalid == 0)
            & (self.peak[:, 0] < 1.001)
            & (self.peak[:, 2] <= 0.0)
            & (self.flags[:, :, 1] == 0).all(1)
            & (self.diag[:, 7] == 0.0)
            & torch.isfinite(obs["pos"]).all((1, 2, 3))
        )
        pos = obs["pos"]
        on_board = (
            (
                (pos[..., 0].abs() < BOARD[0])
                & (pos[..., 1].abs() < BOARD[1])
                & (pos[..., 2] > 0.0001)
            )
            | (mass <= 0.0)
        ).all((1, 2))
        settled = (
            (
                (torch.linalg.vector_norm(obs["vel"], dim=-1) < 0.025)
                & (torch.linalg.vector_norm(obs["spin"], dim=-1) < 1.0)
            )
            | (mass <= 0.0)
        ).all((1, 2))
        clear = (
            (obs["p"][:, :, 2] > 0.077).all(1)
            & (obs["fingertips"].sum(1) < 0.01)
            & (obs["hand_load"][:, 0] > 1.0)
        )
        intact = obs["counts"][:, 1, 0] == 0
        ready = (
            legal
            & on_board
            & settled
            & clear
            & intact
            & (peeled >= 0.95)
            & (recovered >= 0.76)
            & (retained >= 0.97)
            & (usable >= 6)
            & (turned > 4.70)
        )
        load = torch.stack(
            [
                torch.linalg.vector_norm(
                    obs["probe"][:, 0, :3] + obs["probe"][:, 1, :3], dim=1
                ),
                torch.linalg.vector_norm(obs["probe"][:, 2, :3], dim=1),
            ],
            dim=1,
        )
        score = (
            0.6 * peeled
            + 0.4 * recovered
            + 0.1 * (turned / 5.4).clamp_max(1.0)
            - 3.0 * (1.0 - retained)
            - 0.5 * (~legal).float()
            - 0.01 * (load[:, 0] - 10.0).clamp_min(0.0)
        )
        return (
            score,
            ready,
            dict(
                pieces=pieces,
                usable=usable,
                legal=legal,
                work=obs["work"],
                stopped=self.stop != 0,
                load=load,
                peeled=peeled,
                recovered=recovered,
                retained=retained,
                rotation=turned,
                settled=settled,
                retracted=clear,
                on_board=on_board,
                untouched=intact,
            ),
        )
