"""GPU action and observation API for the yarn desk."""

from pathlib import Path

import numpy as np
import torch
import warp as wp
import yaml

from .drive import Station
from .model import BAG, DEST, FPS, LINKS, TOP, H, N, W


def local(p, pose):
    r = p - pose[:, None, :3]
    xyz = -pose[:, None, 4:].expand_as(r)
    cross = 2.0 * torch.linalg.cross(xyz, r)
    return r + pose[:, None, 3:4] * cross + torch.linalg.cross(xyz, cross)


FIRST = N + 7 + 10
DOF = N + 6 + 10


def vary(q, seed):
    rng = np.random.default_rng(seed)
    b = q[:, FIRST:].reshape(len(q), 4, -1)
    n = len(q) - 1
    b[1:, :, :2] += rng.uniform(-0.0015, 0.0015, (n, 4, 2))
    angle = rng.uniform(-0.038, 0.038, (n, 4))
    b[1:, :, 3] = np.cos(angle / 2)
    b[1:, :, 6] = np.sin(angle / 2)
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
        for key, low, high in (("stiffness", 400.0, 2800.0), ("squeeze", 0.0, 1.1)):
            if not low <= self.params[key] <= high:
                raise ValueError(f"{key} outside [{low}, {high}]")
        if ungrasp and release:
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
                self.n, **self.params, grasp=not ungrasp, release=release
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
            }.items()
        }
        assert self.views["q"].shape[1] == FIRST + 4 * (9 + LINKS * 4)
        assert self.views["v"].shape[1] == DOF + 4 * (8 + LINKS * 3)
        self.invalid = wp.to_torch(s.rigid.invalid)
        self.dest = torch.tensor(DEST, device=self.device, dtype=torch.float32)
        self.home = torch.tensor(BAG, device=self.device, dtype=torch.float32)
        self.lifted = torch.zeros((self.n, 4), dtype=torch.bool, device=self.device)
        self.carried = torch.zeros_like(self.lifted)
        self.together = torch.zeros((self.n, 2), dtype=torch.bool, device=self.device)
        self.hold = torch.zeros(self.n, dtype=torch.long, device=self.device)
        self.last = self.evaluate()[0]

    def observe(self):
        return dict(
            self.views, lifted=self.lifted, carried=self.carried, together=self.together
        )

    def reset(self):
        self.cuda.wait_stream(torch.cuda.current_stream(self.device))
        with wp.ScopedStream(self.stream):
            self.station.reset()
        torch.cuda.current_stream(self.device).wait_stream(self.cuda)
        self.frame = 0
        for f in (self.lifted, self.carried, self.together, self.hold):
            f.zero_()
        self.last = self.evaluate()[0]
        return self.observe()

    def evaluate(self):
        o = self.views
        q = o["q"]
        bag = q[:, N : N + 7]
        skeins = q[:, FIRST:].reshape(self.n, 4, -1)
        v = o["v"][:, DOF:].reshape(self.n, 4, -1)
        xyz = skeins[:, :, :3]
        t = local(xyz, bag)
        f, p = o["load"], o["peak"]
        normal = f[:, :20].reshape(self.n, 4, 5)
        held = (normal[:, :, 0] > 0.15) & ((normal[:, :, 1:] > 0.12).sum(2) >= 2)
        above = t[:, :, 2] > TOP + 0.032
        loaded = held & above & (f[:, 20:24] > 0.15)
        inside = (t[:, :, 0].abs() < W) & (t[:, :, 1].abs() < H)
        self.lifted |= loaded & inside
        self.together |= (loaded & self.lifted).reshape(self.n, 2, 2).all(2)
        self.carried |= self.lifted & loaded & (t[:, :, 1] > H + 0.035)
        error = (xyz - self.dest).norm(dim=2)
        placed = (error < 0.023) & (f[:, 28:32] > 0.25) & (xyz[:, :, 2] < 0.031)
        released = (normal.amax((1, 2)) < 0.06) & (f[:, 32:].amax(1) < 0.06)
        still = (v[:, :, :3].abs().amax((1, 2)) < 0.012) & (
            v[:, :, 3:6].abs().amax((1, 2)) < 0.55
        )
        bag_shift = (bag[:, :3] - self.home).norm(dim=1)
        legal = (
            (self.invalid == 0)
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
        delivered = placed & self.carried
        ready = (
            delivered.all(1)
            & self.together.all(1)
            & (bag_shift < 0.025)
            & (bag[:, 4:6].norm(dim=1) < 0.05)
            & released
            & still
            & legal
        )
        score = (
            0.025 * held.float().sum(1)
            + 0.06 * self.lifted.sum(1)
            + 0.08 * self.carried.sum(1)
            + 0.10 * delivered.sum(1)
            + 0.05 * self.together.sum(1)
            + 0.15 * ready
            - 0.25 * ~legal
        )
        return (
            score,
            ready,
            {
                "held": held,
                "lifted": self.lifted,
                "together": self.together,
                "carried": self.carried,
                "lift": xyz[:, :, 2],
                "load": f,
                "squeeze_m": skeins[:, :, 7:9].sum(2),
                "bag_shift": bag_shift,
                "inside": inside & (t[:, :, 2] < TOP),
                "placed": placed,
                "transferred": delivered.sum(1),
                "error": error,
                "legal": legal,
                "still": still,
                "released": released,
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
