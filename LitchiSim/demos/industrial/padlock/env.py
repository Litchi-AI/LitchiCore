"""Synchronous 25 Hz batched control with device-resident contact sensing."""

import torch
import warp as wp

from litchisim.engine.robot.panda_grasp import trim_targets

from .model import LIFT, PITCH, TOP
from .station import Station


class Env:
    def __init__(self, num_envs=1, device="cuda:0", **params):
        self.device = torch.device(device)
        if self.device.type != "cuda" or self.device.index is None:
            raise ValueError("Specify an indexed CUDA device")
        wp.init()
        self.cuda = torch.cuda.Stream(device=self.device)
        self.stream = wp.stream_from_torch(self.cuda)
        self.num_envs = num_envs
        self.ticks = 40
        with wp.ScopedStream(self.stream):
            self.station = s = Station(num_envs, **params)
        torch.cuda.current_stream(self.device).wait_stream(self.cuda)
        self.horizon = s.length // self.ticks
        self.frame = 0
        self.trim = wp.to_torch(s.trim)
        self.mode = wp.to_torch(s.mode)
        self.action_space = wp.to_torch(s.user)
        self.views = {
            name: wp.to_torch(array)
            for name, array in {
                "q": s.d.qpos,
                "v": s.d.qvel,
                "u": s.d.ctrl,
                "reaction": s.d.qfrc_constraint,
                "load": s.loads,
                "through": s.through,
                "feedback": s.feedback,
                "pins": s.pins,
                "cut_error": s.mismatch,
                "events": s.events,
                "stop": s.stop,
                "peak": s.peak,
                "invalid": s.sim.invalid,
                "target": s.ref,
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
        q, v, p, h, load, g = [
            obs[k] for k in ("q", "v", "peak", "events", "load", "through")
        ]
        legal = (
            (p[:, 0] < 1.0)
            & (p[:, 12] < 1.001)
            & (p[:, 13] < 0.0001)
            & (p[:, 14] < 1.001)
            & (obs["stop"] == 0)
            & (obs["invalid"] == 0)
        )
        if not self.station.bench:
            return self.handheld_potential(legal)
        locked = (
            (q[:, 57] < 0.0008)
            & (q[:, 56] < 0.0009)
            & (load[:, 7] > 0.25)
            & (q[:, 54].abs() < 0.085)
        )
        threaded = (
            (g[:, 1] < 0.006)
            & (g[:, 4] > 0.82)
            & (g[:, 3] > TOP + 0.004)
            & (g[:, 3] < TOP + 0.040)
            & (g[:, 5] > -0.0016)
        )
        free = (load[:, 1:6].sum(1) < 0.05) & (load[:, 10] < 0.05)
        settled = (v[:, 58:61].norm(dim=1) < 0.025) & (v[:, 61:].norm(dim=1) < 1.2)
        ready = (h[:, 7] > 0.0) & locked & threaded & free & settled & legal
        pinch = load[:, 1:3].amin(1).clamp(0.0, 5.0) / 5.0
        centre = 1.0 - (g[:, 1] / PITCH).clamp(0.0, 1.0)
        score = (
            h[:, :8].sum(1)
            + 0.2 * pinch * (1.0 - h[:, 0])
            + 0.2 * (h[:, 8] / 0.5).clamp(0.0, 1.0)
            + h[:, 2] * (0.3 * centre + 0.2 * centre * (1.0 - q[:, 57] / LIFT))
            - 0.5 * (~legal).float()
        )
        return (
            score,
            ready,
            {
                "legal": legal,
                "locked": locked,
                "threaded": threaded,
                "free": free,
                "settled": settled,
            },
        )

    def handheld_potential(self, legal):
        obs = self.views
        q, v, h, g, load = [obs[k] for k in ("q", "v", "events", "through", "load")]
        opposed = (load[:, 1:3].amin(1) > 0.5) & (load[:, 4:6].amin(1) > 1.0)
        clear = (q[:, 56] > 0.1) & (q[:, 66] > 0.12) & (g[:, 1] < -0.06)
        released = (g[:, 4] > 0.010) & (load[:, 3] < 0.05) & (load[:, 7] < 0.05)
        settled = (v[:, 62].abs() < 0.025) & (v[:, 60].abs() < 1.2)
        ready = (h[:, 7] > 0.5) & opposed & clear & released & settled & legal
        error = (g[:, 0].square() + g[:, 2].square()).sqrt()
        approach = (1.0 - error / 0.035).clamp(0.0, 1.0) * (1.0 - h[:, 2])
        score = (
            h[:, :8].sum(1)
            + 0.2 * opposed.float()
            + 0.3 * approach
            + 0.2 * (h[:, 8] / 0.5).clamp(0.0, 1.0)
            - 0.5 * (~legal).float()
        )
        return (
            score,
            ready,
            dict(
                legal=legal,
                opposed=opposed,
                clear=clear,
                released=released,
                settled=settled,
            ),
        )

    @torch.no_grad()
    def step(self, action=None, *, fingers=None):
        if self.frame >= self.horizon:
            raise RuntimeError("Reset before the next episode")
        trim_targets(self.trim, fingers)
        if action is None:
            self.mode.zero_()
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
        done = info["success"] | ~info["legal"]
        return (
            self.observe(),
            reward,
            done,
            torch.full_like(done, self.frame == self.horizon) & ~done,
            info,
        )
