"""Synchronous GPU environment for a two-arm dough shaping task."""

import math
from pathlib import Path

import torch
import warp as wp
import yaml

from .arms import BOARD, FPS
from .drive import Station
from .physics import DX, SKIN


class Env:
    """One batch with normalized joint-speed commands and 25 Hz observations."""

    def __init__(
        self,
        num_envs=1,
        device="cuda:0",
        *,
        disable_cut=False,
        hands=True,
        ungrasp=False,
        roll_only=False,
        **params,
    ):
        self.device = torch.device(device)
        if self.device.type != "cuda" or self.device.index is None:
            raise ValueError("Choose an indexed CUDA device")
        wp.init()
        self.num_envs = num_envs
        self.cuda = torch.cuda.Stream(device=self.device)
        self.stream = wp.stream_from_torch(self.cuda)
        self.roll_only = roll_only
        self.board_center, self.board_half = (0.0, 0.0), BOARD[:2]
        defaults = yaml.safe_load(Path(__file__).with_name("config.yaml").read_text())
        if roll_only:
            if not hands or set(params).intersection(
                {"depth", "close", "yaw", "offset"}
            ):
                raise ValueError(
                    "--roll-only requires hands and does not use cut or pinch targets"
                )
            from . import rolling

            self.board_center, self.board_half = (
                (rolling.CX, rolling.CY),
                rolling.BOARD[:2],
            )
            defaults.update(shear=10.5, flow=2.0, yield_strain=0.145, friction=0.168)
        self.params = defaults | params
        if not all(math.isfinite(v) for v in self.params.values()):
            raise ValueError("Only finite parameters are supported")
        hz, sub = self.params["hz"], self.params["substeps"]
        if (
            type(hz) != int
            or type(sub) != int
            or hz < 500
            or hz % FPS
            or sub < 1
            or hz * sub < 4000
            or num_envs < 1
        ):
            raise ValueError(
                "Positive batch, integer 25 Hz multiple >=500 Hz and material >=4000 Hz required"
            )
        if (
            min(self.params[k] for k in ("shear", "bulk", "toughness", "gap", "close"))
            <= 0
            or min(
                self.params[k] for k in ("flow", "friction", "yield_strain", "depth")
            )
            < 0
        ):
            raise ValueError("Invalid material, contact or tool parameters")
        self.hands = hands
        if hands and not 0.016 <= self.params["close"] <= 0.049:
            raise ValueError(
                "Sharpa Wave opposing finger reference covers half spans from 16 to 49 mm"
            )
        if ungrasp and not hands:
            raise ValueError("Use --ungrasp with --hands")
        self.cuda.wait_stream(torch.cuda.current_stream(self.device))
        with wp.ScopedStream(self.stream):
            self.station = s = Station(
                num_envs=num_envs,
                hands=hands,
                ungrasp=ungrasp,
                roll_only=roll_only,
                **self.params,
            )
            g = s.g
            if disable_cut:
                g.t.cut.zero_()
        torch.cuda.current_stream(self.device).wait_stream(self.cuda)
        self.ticks = hz // FPS
        self.horizon = len(s.targets) // self.ticks
        self.frame = 0
        self.mode = wp.to_torch(s.enabled)
        self.action_space = wp.to_torch(s.override)
        d = s.arm.data
        self.views = {
            key: wp.to_torch(val)
            for key, val in {
                "q": d.qpos,
                "v": d.qvel,
                "u": d.ctrl,
                "act": s.action,
                "p": d.site_xpos,
                "rot": d.site_xmat,
                "x": g.s.x,
                "xd": g.s.v,
                "rest": g.s.rest,
                "field": g.s.field,
                "label": g.labels,
                "spin": g.t.spinner,
                "contact": g.t.loads,
                "limits": s.peak,
                "peak": g.s.peak,
            }.items()
        }
        if hands:
            self.views.update(
                shift=wp.to_torch(s.shift),
                tips=wp.to_torch(g.fingers.h.here),
                grip=wp.to_torch(g.fingers.loads),
                finger_force=wp.to_torch(g.fingers.h.loads),
                rig=wp.to_torch(g.fingers.worst),
            )
        self.wrench = wp.to_torch(d.xfrc_applied)
        self.links = torch.as_tensor(s.ids, dtype=torch.long, device=self.device)
        self.blocked = wp.to_torch(s.blocked)
        self.stop = wp.to_torch(s.stop)
        self.invalid = wp.to_torch(s.arm.invalid)
        self.status = wp.to_torch(g.cut.status)
        rest = wp.to_torch(g.start)[0]
        self.stripe = rest[:, 0].abs() < DX * 0.25
        self.top = rest[:, 2] > 2.0 * DX
        self.rest_height = float(g.pos[:, 2].max()) + SKIN
        self.rest_extent = float(g.pos[:, 1].max() - g.pos[:, 1].min())
        self.center = len(g.pos) // 2
        self.ones = torch.ones_like(self.views["label"])
        self.stable = torch.zeros(num_envs, dtype=torch.long, device=self.device)
        self.contact = torch.zeros((num_envs, 4), device=self.device)
        self.rolled = torch.zeros(num_envs, dtype=torch.bool, device=self.device)
        self.squeezed = torch.zeros_like(self.rolled)
        self.held_throughout = torch.ones_like(self.rolled)
        if hands:
            self.lifted = torch.zeros(
                (num_envs, 2), device=self.device, dtype=torch.bool
            )
            self.used = torch.zeros_like(self.lifted)
        self.last = self.potential(self.observe())[0]

    def observe(self):
        return dict(self.views, w=self.wrench.index_select(1, self.links))

    def reset(self):
        self.cuda.wait_stream(torch.cuda.current_stream(self.device))
        with wp.ScopedStream(self.stream):
            self.station.reset()
        torch.cuda.current_stream(self.device).wait_stream(self.cuda)
        self.frame = 0
        self.held_throughout.fill_(True)
        for x in (self.stable, self.contact, self.rolled, self.squeezed):
            x.zero_()
        if self.hands:
            self.lifted.zero_()
            self.used.zero_()
        obs = self.observe()
        self.last = self.potential(obs)[0]
        return obs

    def potential(self, obs):
        x, lab = obs["x"], obs["label"]
        y, z = x[:, :, 1], x[:, :, 2]
        sizes = torch.zeros_like(lab).scatter_add_(1, lab.long(), self.ones)
        parts = (sizes > 0).sum(1)
        large = (sizes >= lab.shape[1] // 10).sum(1)
        broken = (obs["field"] <= 0.0).sum(1)
        self.contact = torch.maximum(self.contact, obs["contact"])
        height = z[:, 2::3].mean(1) + SKIN
        extent = y.amax(1) - y.amin(1)
        # The intact-sheet task measures retained compression and elongation.
        # The full task needs the original absolute dimensions for its two cuts.
        if self.roll_only:
            self.rolled = (
                (self.contact[:, 0] > 0.5)
                & (height < 0.95 * self.rest_height)
                & (extent > 1.05 * self.rest_extent)
                & (broken == 0)
            )
        else:
            self.rolled |= (
                (self.contact[:, 0] > 0.5)
                & (height < 0.0145)
                & (extent > 0.173)
                & (broken == 0)
            )
        mid = lab == lab[:, self.center, None]
        # Test both gaps along the normal of the requested pair of cuts.
        a = self.params["yaw"]
        proj = y * math.cos(a) - x[:, :, 0] * math.sin(a)

        def low(v, mask):
            return v.masked_fill(~mask, 1.0).amin(1)

        def high(v, mask):
            return v.masked_fill(~mask, -1.0).amax(1)

        axis = (mid * proj).sum(1) / mid.sum(1)
        lower = ~mid & (proj < axis[:, None])
        upper = ~mid & (proj >= axis[:, None])
        gap = torch.minimum(
            low(proj, mid) - high(proj, lower), low(proj, upper) - high(proj, mid)
        )
        gap = torch.where(lower.any(1) & upper.any(1), gap - 2.0 * SKIN, 0.0)
        separate = (parts == 3) & (large == 3) & (gap > 0.004)
        # Check the approach once. Without both slots the reference holds
        # above the work instead of driving the fingers into an intact sheet.
        if self.frame == self.station.approach // self.ticks:
            self.blocked.copy_(~(separate & self.rolled))
        self.squeezed |= self.rolled & separate & (obs["contact"][:, 2:].amin(1) > 0.20)
        # Width of the central material stripe. Measure a valley between
        # two distinct summits after the tools have moved away.
        stripe = mid & self.stripe
        lo, hi = low(y, stripe), high(y, stripe)
        if self.hands and self.frame == self.station.approach // self.ticks:
            dx = (x[:, :, 0] * stripe).sum(1) / stripe.sum(1).clamp(min=1)
            dy = (hi + lo) * 0.5 - self.params["offset"]
            self.views["shift"].copy_(torch.stack([dx, dy], dim=1).clamp(-0.014, 0.014))
        waist = hi - lo + 2.0 * SKIN
        delta = y - ((lo + hi) * 0.5)[:, None]
        crown = stripe & self.top
        ridge = torch.minimum(
            high(z, crown & (delta < -0.004)), high(z, crown & (delta > 0.004))
        )
        bottom = low(z, crown & (delta.abs() <= 0.004))
        relief = (ridge - bottom).clamp(0.0, 0.05)
        folded = (
            (waist < 0.039) & (relief > 0.002) & (ridge > 0.015) & (hi - lo > 0.009)
        )
        extra = {}
        if self.hands:
            # Require simultaneous contact on opposing digits and actual lift.
            # The two passive tools must be set down and released before scoring.
            grip = obs["grip"].view(self.num_envs, 2, 5)
            opposed = (grip[:, :, 0] > 0.2) & (grip[:, :, 1:].amax(2) > 0.2)
            upward = obs["p"][:, :, 2] > 0.044
            self.lifted |= upward & opposed
            self.used |= (
                self.lifted
                & opposed
                & (obs["contact"][:, :2] > 0.2)
                & (grip.sum(2) > 0.5)
            )
            park = obs["p"][:, :, 1]
            stowed = (
                (park[:, 0] < -0.14)
                & (park[:, 1] > 0.14)
                & (obs["p"][:, 0, 2] < 0.022)
                & (obs["p"][:, 1, 2] < 0.002)
            )
            free = (obs["grip"].amax(1) < 0.01) & (obs["finger_force"].amax(1) < 0.01)
            clear = (
                (obs["tips"][:, :, 2].amin(1) > 0.072)
                & free
                & stowed
                & self.used.all(1)
            )
            extra = {
                "held": opposed,
                "lifted": self.lifted,
                "used": self.used,
                "stowed": stowed,
                "released": free,
                "grip_N": grip,
                "shift": obs["shift"],
                "hand_limits": obs["rig"],
            }
        else:
            clear = obs["p"][:, :, 2].amin(1) > 0.072
        peak, limits = obs["peak"], obs["limits"]
        on_board = (
            (x[:, :, 0] - self.board_center[0]).abs().amax(1)
            < self.board_half[0] - SKIN
        ) & ((y - self.board_center[1]).abs().amax(1) < self.board_half[1] - SKIN)
        legal = (
            (limits[:, 0] <= 1.001)
            & (limits[:, 2] <= 0.0)
            & (limits[:, 4] < 1.0)
            & (peak[:, 0] < 0.65)
            & (peak[:, 2] < 1.0)
            & (peak[:, 3] <= 0.0005)
            & (self.status[:, 2] == 0)
            & (self.invalid == 0)
            & (self.stop == 0)
            & torch.isfinite(x).all((1, 2))
        )
        if self.hands:
            rig = obs["rig"]
            legal &= (
                (rig[:, 0] <= 1.001)
                & (rig[:, 2] <= 0.0)
                & (rig[:, 3] < 0.001)
                & (rig[:, 5] < 0.00075)
                & (rig[:, 6] < 0.0005)
                & (rig[:, 7] < 1.0)
            )
        ready = (
            legal
            & on_board
            & separate
            & self.squeezed
            & folded
            & clear
            & (obs["xd"].abs().amax((1, 2)) < 0.02)
        )
        score = (
            0.25 * ((0.0173 - height) / 0.004).clamp(0.0, 1.0)
            + 0.12 * ((extent - 0.144) / 0.045).clamp(0.0, 1.0)
            + 0.12 * (broken / 430.0).clamp(0.0, 1.0)
            + 0.20 * (large - 1).clamp(0, 2) * 0.5
            + 0.12 * separate.float()
            + 0.12 * self.squeezed.float()
            + 0.15 * separate * ((0.070 - waist) / 0.040).clamp(0.0, 1.0)
            + 0.08 * self.squeezed * (relief / 0.005).clamp(0.0, 1.0)
            - 0.3 * (~legal).float()
        )
        if self.roll_only:
            if self.frame:
                self.held_throughout &= opposed.all(1)
            # The shared pin must stay grasped for the entire rolling sequence.
            ready = (
                legal
                & on_board
                & self.rolled
                & (parts == 1)
                & (broken == 0)
                & self.held_throughout
                & (self.frame >= self.horizon - 4)
            )
            score = (
                0.5 * ((0.0173 - height) / 0.004).clamp(0.0, 1.0)
                + 0.5 * ((extent - 0.144) / 0.045).clamp(0.0, 1.0)
                - 0.3 * (~legal).float()
            )
        return (
            score,
            ready,
            {
                **extra,
                "height": height,
                "extent": extent,
                "parts": parts,
                "large": large,
                "broken": broken,
                "rolled": self.rolled,
                "separated": separate,
                "gap": gap,
                "blocked": self.blocked != 0,
                "squeezed": self.squeezed,
                "waist": waist,
                "relief": relief,
                "folded": folded,
                "ridge": ridge,
                "on_board": on_board,
                "legal": legal,
                "clear": clear,
                "stopped": self.stop != 0,
                "contact": obs["contact"],
                "load": torch.linalg.vector_norm(obs["w"][:, :, :3], dim=2),
            },
        )

    @torch.no_grad()
    def step(self, action=None):
        if self.frame >= self.horizon:
            raise RuntimeError("Call reset() before starting another episode")
        if action is None:
            self.mode.zero_()
        else:
            if (
                action.shape != self.action_space.shape
                or action.device != self.device
                or action.dtype != torch.float32
            ):
                raise ValueError(
                    f"Pass a {tuple(self.action_space.shape)} float32 tensor on {self.device}"
                )
            self.action_space.copy_(action)
            self.mode.fill_(1)
        self.cuda.wait_stream(torch.cuda.current_stream(self.device))
        with wp.ScopedStream(self.stream):
            for _ in range(self.ticks):
                self.station.step()
            self.station.g.components()
        torch.cuda.current_stream(self.device).wait_stream(self.cuda)
        self.frame += 1
        obs = self.observe()
        score, ready, info = self.potential(obs)
        self.stable = (self.stable + 1) * ready
        done = self.stable >= 5
        reward = score - self.last + (self.stable == 5).float()
        self.last = score
        done |= self.stop != 0
        timeout = torch.full_like(done, self.frame == self.horizon) & ~done
        info.update(success=self.stable >= 5)
        return obs, reward, done, timeout, info
