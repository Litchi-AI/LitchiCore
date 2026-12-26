"""Synchronous 25 Hz batched control with device-resident contact sensing."""

import torch
import warp as wp

from litchisim.engine.robot.panda_grasp import trim_targets

from .bench import PITCH, TRAVEL
from .station import Station


class Env:
    def __init__(self, num_envs=1, device="cuda:0", *, task="board", **params):
        if task not in ("board", "tv"):
            raise ValueError("Choose board or tv")
        self.tv = task == "tv"
        if "hz" in params:
            raise ValueError("The bench uses a 1 kHz servo")
        self.device = torch.device(device)
        if self.device.type != "cuda" or self.device.index is None:
            raise ValueError("Specify an indexed CUDA device")
        wp.init()
        self.cuda = torch.cuda.Stream(device=self.device)
        self.stream = wp.stream_from_torch(self.cuda)
        self.num_envs = num_envs
        self.ticks = 40
        with wp.ScopedStream(self.stream):
            self.station = s = Station(self.tv, num_envs, **params)
        torch.cuda.current_stream(self.device).wait_stream(self.cuda)
        self.horizon = s.length // self.ticks
        self.frame = 0
        self.trim = wp.to_torch(s.trim)
        self.mode = wp.to_torch(s.mode)
        self.action_space = wp.to_torch(s.user)
        self.grip = wp.to_torch(s.grip)
        self.views = {
            name: wp.to_torch(array)
            for name, array in {
                "q": s.d.qpos,
                "v": s.d.qvel,
                "u": s.d.ctrl,
                "reaction": s.d.qfrc_constraint,
                "load": s.loads,
                "meter": s.meter,
                "history": s.history,
                "stop": s.stop,
                "peak": s.peak,
                "invalid": s.sim.invalid,
                "target": s.target,
                "grip": s.grip,
            }.items()
        }
        self.stable = torch.zeros(num_envs, dtype=torch.int32, device=self.device)
        self.last = self.potential()[0]

    def observe(self):
        return dict(self.views)

    def reset(self):
        self.cuda.wait_stream(torch.cuda.current_stream(self.device))
        with wp.ScopedStream(self.stream):
            self.station.reset()
        torch.cuda.current_stream(self.device).wait_stream(self.cuda)
        self.frame = 0
        self.stable.zero_()
        self.last = self.potential()[0]
        return self.observe()

    def potential(self):
        obs = self.views
        q, v, p, h = obs["q"], obs["v"], obs["peak"], obs["history"]
        angle = q[:, 70]
        legal = (
            (p[:, 0] < 1.001)
            & (p[:, 1] < 0.0001)
            & (p[:, 4] < 1.0)
            & (obs["stop"] == 0)
            & (obs["invalid"] == 0)
        )
        held = (obs["load"][:, 11:13] > 1.0).all(1)
        stable = v[:, -1 if not self.tv else 68].abs() < 0.06
        if self.tv:
            feed, turn = -q[:, 71::2], -q[:, 72::2]
            progress = torch.minimum(
                feed / TRAVEL, turn * (PITCH / (2.0 * torch.pi * TRAVEL))
            ).clamp(0.0, 1.0)
            seats = ((feed - TRAVEL).abs() < 0.00006) & (
                (turn - 2.0 * torch.pi * TRAVEL / PITCH).abs() < 0.15
            )
            drive = (h[:, :2] > 0.012) & (h[:, 2:4] > TRAVEL - 0.0001)
            flat = h[:, 4] > 0.3
            upright = (angle + torch.pi / 2).abs() < 0.012
            ready = flat & upright & (drive & seats).all(1) & (q[:, 63] > 0.15)
            score = (
                0.2 * flat.float()
                + progress.mean(1)
                + 0.2 * (progress.mean(1) * (-angle / 1.571))
                + 0.08 * (angle + 1.57).clamp(0.0, 1.57)
            )
        else:
            flipped = (angle + torch.pi).abs() < 0.016
            valid = (h[:, :2] > 0.18) & (h[:, 2:4] > 0.0)
            clear = (q[:, 56] > 0.270) & (q[:, 64] > 0.215)
            ready = flipped & valid.all(1) & clear
            score = (
                h[:, :2].clamp(0.0, 0.18).sum(1) * 2.0
                - angle / torch.pi * 0.35
                + 0.06 * obs["meter"][:, 2:].clamp(0.0, 0.15).sum(1)
            )
        return (
            score - 0.5 * (~legal).float(),
            ready & legal & stable & held & (h[:, 5] > 0.06),
            {"legal": legal, "held": held},
        )

    @torch.no_grad()
    def step(self, action=None, *, fingers=None):
        if self.frame >= self.horizon:
            raise RuntimeError("Reset before the next episode")
        trim_targets(self.trim, fingers)
        if action is None:
            self.mode.zero_()
            self.grip.fill_(1.0)
        else:
            if (
                action.shape != self.action_space.shape
                or action.device != self.device
                or action.dtype != torch.float32
            ):
                raise ValueError(
                    f"Expected {tuple(self.action_space.shape)} float32 on {self.device}"
                )
            self.action_space.copy_(action)
            self.mode.fill_(1)
            self.grip.copy_(action[:, 15:17].clamp(0.0, 1.0))
        self.cuda.wait_stream(torch.cuda.current_stream(self.device))
        with wp.ScopedStream(self.stream):
            for _ in range(self.ticks):
                self.station.step()
        torch.cuda.current_stream(self.device).wait_stream(self.cuda)
        self.frame += 1
        score, ready, info = self.potential()
        self.stable = (self.stable + 1) * ready
        reward = score - self.last + (self.stable == 5).float()
        self.last = score
        info["success"] = self.stable >= 5
        done = (
            info["success"] | (self.views["stop"] != 0) | (self.views["invalid"] != 0)
        )
        return (
            self.observe(),
            reward,
            done,
            torch.full_like(done, self.frame == self.horizon) & ~done,
            info,
        )
