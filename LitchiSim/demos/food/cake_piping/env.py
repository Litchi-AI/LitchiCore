"""GPU action and observation API for the side piping station."""

from pathlib import Path

import numpy as np
import torch
import warp as wp
import yaml

from .cream import COLUMNS, DX, ROWS
from .drive import Station
from .model import BEARING, FPS, PARK, WALL, N


def vary(q, seed):
    rng = np.random.default_rng(seed)
    q[1:, N : N + 2] += rng.uniform(-0.0006, 0.0006, (len(q) - 1, 2))
    q[1:, BEARING] = rng.uniform(-np.pi, np.pi, len(q) - 1)
    return q


class Env:
    """Integrated dual-arm task, with a 25 Hz control boundary."""

    def __init__(
        self,
        num_envs=1,
        device="cuda:0",
        *,
        seed=None,
        ungrasp=False,
        release=False,
        no_turn=False,
        **overrides,
    ):
        self.params = (
            yaml.safe_load(Path(__file__).with_name("config.yaml").read_text())
            | overrides
        )
        hz = self.params["hz"]
        if (
            type(num_envs) != int
            or num_envs < 1
            or type(hz) != int
            or hz < 750
            or hz % FPS
        ):
            raise ValueError(
                "Positive batch and integer multiple of 25 Hz from 750 Hz required"
            )
        for key, low, high in (
            ("viscosity", 0.6, 12.0),
            ("gap", 0.002, 0.035),
            ("pressure", 0.0, 1.2),
            ("drag", 0.0001, 0.05),
        ):
            if not low <= self.params[key] <= high:
                raise ValueError(f"{key} outside [{low}, {high}]")
        if sum([ungrasp, release, no_turn]) > 1:
            raise ValueError("Choose only one grasp diagnostic")
        self.n = num_envs
        self.device = torch.device(device)
        if self.device.type != "cuda" or self.device.index is None:
            raise ValueError("Expected an indexed CUDA device")
        wp.init()
        self.seed = seed
        self.cuda = torch.cuda.Stream(device=self.device)
        self.stream = wp.stream_from_torch(self.cuda)
        self.cuda.wait_stream(torch.cuda.current_stream(self.device))
        with wp.ScopedStream(self.stream):
            self.station = s = Station(
                self.n,
                **self.params,
                ungrasp=ungrasp,
                release=release,
                turn=not no_turn,
            )
            if seed is not None:
                start = s.rigid.initial_q
                start.assign(vary(start.numpy(), seed))
            s.reset()
        torch.cuda.current_stream(self.device).wait_stream(self.cuda)
        self.ticks = hz // FPS
        self.horizon = s.length // self.ticks
        self.frame = 0
        self.action_space = wp.to_torch(s.command)
        self.override = wp.to_torch(s.active)
        d = s.rigid.data

        self.views = {
            k: wp.to_torch(x)
            for k, x in {
                "q": d.qpos,
                "v": d.qvel,
                "effort": d.ctrl,
                "target": s.target,
                "load": s.loads,
                "peak": s.peak,
                "cream": s.cream.stats,
                "impulse": s.integral,
                "surface": s.cream.surface,
            }.items()
        }
        self.invalid = wp.to_torch(s.rigid.invalid)
        self.home = torch.tensor(PARK, device=self.device, dtype=torch.float32)
        self.initial = wp.to_torch(s.rigid.initial_q)
        self.held_volume = torch.zeros(self.n, device=self.device, dtype=torch.float64)
        self.previous = torch.zeros_like(self.held_volume)
        self.quiet = torch.full((self.n,), 8, device=self.device, dtype=torch.long)
        self.strokes = torch.zeros_like(self.quiet, dtype=torch.long)
        self.hold = torch.zeros_like(self.strokes)
        self.last = self.evaluate()[0]

    def observe(self):
        return dict(self.views, held_volume=self.held_volume, strokes=self.strokes)

    def reset(self):
        self.cuda.wait_stream(torch.cuda.current_stream(self.device))
        with wp.ScopedStream(self.stream):
            self.station.reset()
        torch.cuda.current_stream(self.device).wait_stream(self.cuda)
        self.frame = 0
        for field in (self.held_volume, self.previous, self.strokes, self.hold):
            field.zero_()
        self.quiet.fill_(8)
        self.last = self.evaluate()[0]
        return self.observe()

    def evaluate(self):
        o = self.views
        q, v, f, p, c = o["q"], o["v"], o["load"], o["peak"], o["cream"]
        pan = q[:, N : N + 3]
        held = (f[:, 0] > 0.2) & ((f[:, 1:5] > 0.12).sum(1) >= 2)
        lifted = pan[:, 2] - self.home[2]
        supported = held & (f[:, 6] > 0.45) & (lifted > 0.032) & (f[:, 14] < 0.05)
        touch = f[:, 8:13].amax(1) > 0.15
        self.strokes += touch & (self.quiet >= 8)
        self.quiet.copy_(torch.where(touch, 0, self.quiet + 1))
        self.held_volume += (c[:, 1] - self.previous) * supported
        self.previous.copy_(c[:, 1])
        cells = o["surface"].view(self.n, ROWS, COLUMNS)
        area = cells.sum(dim=1) / DX
        # Material in each angular strip must span a finite cross section.
        coverage = (area >= 0.000009).float().mean(dim=1)
        error = (pan - self.home).norm(dim=1)
        still = (v[:, N : N + 3].abs().amax(1) < 0.012) & (
            v[:, N + 3 : N + 6].abs().amax(1) < 0.5
        )
        released = (f[:, :6].amax(1) < 0.05) & ~touch
        returned = (error < 0.014) & (f[:, 14] > 0.75) & still & released
        angle = self.initial[:, BEARING] - q[:, BEARING]
        legal = (
            (self.invalid == 0)
            & (c[:, 8] < 1.0e-10)
            & (p[:, 0] <= 1.0)
            & (p[:, 3] <= 1.0)
            & (p[:, 1] <= 1.00001)
            & (p[:, 4] <= 1.00001)
            & (p[:, 2] < 0.001)
            & (p[:, 5] < 0.001)
            & (p[:, 6] < 0.002)
            & (p[:, 8] < 0.0015)
            & (p[:, 10] < 0.002)
            & (p[:, 11] < 0.0005)
            & (p[:, 12] < 1.0)
        )
        complete = (
            (coverage >= 0.95)
            & (self.held_volume > 0.000014)
            & (c[:, 2] < 0.000001)
            & (c[:, 9] < 0.011)
            & (angle > 2.0 * np.pi)
            & (self.strokes >= 3)
        )
        ready = complete & returned & legal
        score = (
            0.05 * held
            + 0.1 * supported
            + 0.42 * coverage
            + 0.2 * (self.held_volume.float() / 0.000014).clamp(0, 1)
            + 0.08 * (angle / (2.0 * np.pi)).clamp(0, 1)
            + 0.15 * ready
            - 0.25 * ~legal
            - 0.25 * (c[:, 2].float() / 0.000002).clamp(0, 1)
        )
        return (
            score,
            ready,
            {
                "held": held,
                "supported": supported,
                "load": f,
                "held_volume": self.held_volume,
                "touch": touch,
                "strokes": self.strokes,
                "coverage": coverage,
                "angle": angle,
                "spin": v[:, BEARING - 1],
                "lift": lifted,
                "error": error,
                "returned": returned,
                "released": released,
                "legal": legal,
                "wall": q[:, WALL],
                "impulse": o["impulse"],
                "cream": c,
                "complete": complete,
            },
        )

    @torch.no_grad()
    def step(self, action=None):
        if self.frame >= self.horizon:
            raise RuntimeError("Reset the batch before stepping again")
        if action is None:
            self.override.zero_()
        else:
            if (
                action.shape != self.action_space.shape
                or action.device != self.device
                or action.dtype != torch.float32
            ):
                raise ValueError(
                    f"Expected float32 {tuple(self.action_space.shape)} on {self.device}"
                )
            self.action_space.copy_(action)
            self.override.fill_(1)
        self.cuda.wait_stream(torch.cuda.current_stream(self.device))
        with wp.ScopedStream(self.stream):
            for _ in range(self.ticks):
                self.station.step()
        torch.cuda.current_stream(self.device).wait_stream(self.cuda)
        self.frame += 1
        score, ready, info = self.evaluate()
        self.hold = (self.hold + 1) * ready
        reward = score - self.last + (self.hold == 8).float()
        self.last = score
        success = self.hold >= 8
        info.update(success=success)
        timeout = torch.full_like(success, self.frame == self.horizon) & ~success
        return self.observe(), reward, success, timeout, info
