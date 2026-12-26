"""GPU action and observation API for the rinsing station."""

from pathlib import Path

import numpy as np
import torch
import warp as wp
import yaml

from .drive import Station
from .model import FPS, RAD, RIM, RX, RY, TRAY, N


def local(p, pose):
    r = p - pose[:, None, :3]
    xyz = -pose[:, None, 4:].expand_as(r)
    cross = 2.0 * torch.linalg.cross(xyz, r)
    return r + pose[:, None, 3:4] * cross + torch.linalg.cross(xyz, cross)


def vary(q, seed):
    """Keep the first world nominal, and displace the pan and contents independently."""
    rng = np.random.default_rng(seed)
    b = q[:, N:].reshape(len(q), 3, 7)
    n = len(q) - 1
    b[1:, :, :2] += rng.uniform(-0.0007, 0.0007, (n, 1, 2))
    b[1:, 1:, :2] += rng.uniform(-0.002, 0.002, (n, 2, 2))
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
        centred=False,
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
        for key, low, high in (("flow_lpm", 0.0, 4.0), ("wet_mu", 0.04, 0.205)):
            if not low <= self.params[key] <= high:
                raise ValueError(f"{key} outside [{low}, {high}]")
        if sum([ungrasp, release, centred]) > 1:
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
                grasp=not ungrasp,
                release=release,
                travel=not centred,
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
        f = s.water.f
        self.views = {
            k: wp.to_torch(x)
            for k, x in {
                "q": d.qpos,
                "v": d.qvel,
                "effort": d.ctrl,
                "target": s.target,
                "load": s.loads,
                "peak": s.peak,
                "water": f.stats,
                "depth": f.pool.h,
                "velocity": f.pool.speed,
                "bed": f.pool.bed,
                "dose": f.coverage,
                "mu": f.mu,
                "jet": f.jet.position,
                "volume": f.jet.amount,
                "phase": f.jet.pulse,
                "jet_velocity": f.jet.velocity,
                "fluid_wrench": d.xfrc_applied,
                "acc": f.acc,
            }.items()
        }

        self.invalid = wp.to_torch(s.rigid.invalid)
        self.pool_flag = wp.to_torch(f.pool.invalid)
        self.overflow = wp.to_torch(f.jet.overflow)
        self.home = torch.tensor(TRAY, device=self.device, dtype=torch.float32)
        self.exposure = torch.zeros(
            (self.n, 2), device=self.device, dtype=torch.float64
        )
        self.previous = torch.zeros_like(self.exposure)
        self.lifted = torch.zeros(self.n, dtype=torch.bool, device=self.device)
        self.safe = torch.ones_like(self.lifted)
        self.hold = torch.zeros(self.n, device=self.device, dtype=torch.long)
        self.last = self.evaluate()[0]

    def observe(self):
        return dict(
            self.views, exposure=self.exposure, lifted=self.lifted, safe=self.safe
        )

    def reset(self):
        self.cuda.wait_stream(torch.cuda.current_stream(self.device))
        with wp.ScopedStream(self.stream):
            self.station.reset()
        torch.cuda.current_stream(self.device).wait_stream(self.cuda)
        self.frame = 0
        for field in (self.exposure, self.previous, self.lifted, self.hold):
            field.zero_()
        self.safe.fill_(True)
        self.last = self.evaluate()[0]
        return self.observe()

    def evaluate(self):
        o = self.views
        q = o["q"]
        v = o["v"]
        pan = q[:, N : N + 7]
        items = q[:, N + 7 :].reshape(self.n, 2, 7)
        centres = local(items[:, :, :3], pan)
        inside = (
            (centres[:, :, 0].abs() < RX - RAD + 0.002)
            & (centres[:, :, 1].abs() < RY - RAD + 0.002)
            & (centres[:, :, 2] > 0.008)
            & (centres[:, :, 2] < RIM)
        )
        f, p, w = o["load"], o["peak"], o["water"]
        normal = f[:, :10].reshape(self.n, 2, 5)
        held = (normal[:, :, 0] > 0.20) & ((normal[:, :, 1:] > 0.15).sum(2) >= 2)
        supported = (
            held.all(1)
            & (f[:, 10:12] > 0.30).all(1)
            & (pan[:, 2] > 0.052)
            & (f[:, 12] < 0.05)
        )
        self.lifted |= supported
        self.exposure += (w[:, 1:3] - self.previous) * supported[:, None]
        self.previous.copy_(w[:, 1:3])
        minimum = o["dose"].amin(2)
        washed = (self.exposure >= 0.000045) & (minimum >= 0.000006)
        error = (pan[:, :3] - self.home).norm(dim=1)
        returned = (error < 0.014) & (pan[:, 4:6].norm(dim=1) < 0.02) & (f[:, 12] > 2.0)
        released = normal.amax((1, 2)) < 0.05
        speed = v[:, N:].reshape(self.n, 3, 6)
        still = (speed[:, :, :3].abs().amax((1, 2)) < 0.018) & (
            speed[:, :, 3:].abs().amax((1, 2)) < 0.55
        )
        self.safe &= inside.all(1) & (pan[:, 4:6].norm(dim=1) < 0.14)
        legal = (
            self.safe
            & (self.invalid == 0)
            & (self.pool_flag == 0)
            & (self.overflow == 0)
            & (w[:, 8] < 1.0e-10)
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
        ready = (
            self.lifted
            & washed.all(1)
            & (w[:, 5] > 0.00012)
            & (w[:, 3] < 0.000002)
            & returned
            & released
            & still
            & legal
        )
        score = (
            0.045 * held.float().sum(1)
            + 0.1 * self.lifted
            + 0.29 * (self.exposure.float() / 0.000045).clamp(0, 1).sum(1)
            + 0.05 * washed.sum(1)
            + 0.16 * ready
            - 0.25 * ~legal
        )
        return (
            score,
            ready,
            {
                "held": held,
                "lifted": self.lifted,
                "supported": supported,
                "load": f,
                "exposure": self.exposure,
                "lift": pan[:, 2],
                "minimum": minimum,
                "washed": washed,
                "centres": centres,
                "inside": inside,
                "error": error,
                "returned": returned,
                "legal": legal,
                "still": still,
                "released": released,
                "water": w,
                "mu": o["mu"],
                "overflow": self.overflow,
                "pool_flag": self.pool_flag,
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
