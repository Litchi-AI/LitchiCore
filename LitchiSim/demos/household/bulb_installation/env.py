"""Synchronous force-limited lamp installation with batched CUDA observations."""

import math
from pathlib import Path

import torch
import warp as wp
import yaml

from .drive import Station
from .model import FPS, LEAD, LENGTH, PLANE, SEAT, SOCKET


class Env:
    """A single CUDA device, 25 Hz controls, 58 joint-speed actions per world."""

    def __init__(
        self,
        num_envs=1,
        device="cuda:0",
        *,
        ungrasp=False,
        release=False,
        powered=True,
        gentle=False,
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
            or hz < 500
            or hz % FPS
        ):
            raise ValueError(
                "Positive batch and integer multiple of 25 Hz from 500 Hz required"
            )
        if not all(
            math.isfinite(z) and (z >= 0 if k == "detent" else z > 0)
            for k, z in self.params.items()
        ):
            raise ValueError("Expected positive finite parameters")
        if abs(self.params["travel"] - 4.0 * math.pi) > 1.0e-6:
            raise ValueError("The shoulder stop requires two turns of remaining travel")
        self.n = num_envs
        self.device = torch.device(device)
        if self.device.type != "cuda" or self.device.index is None:
            raise ValueError("Use an indexed CUDA device")
        if ungrasp and release:
            raise ValueError("Choose one grasp control")
        wp.init()
        self.cuda = torch.cuda.Stream(device=self.device)
        self.stream = wp.stream_from_torch(self.cuda)
        self.cuda.wait_stream(torch.cuda.current_stream(self.device))
        with wp.ScopedStream(self.stream):
            self.station = s = Station(
                num_envs,
                **self.params,
                grasp=not ungrasp,
                withdraw=release,
                gentle=gentle,
            )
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
                "correction": s.delta,
                "relief": s.relief,
            }.items()
        }
        self.invalid = wp.to_torch(s.rigid.invalid)
        self.power = torch.full(
            (self.n,), powered, dtype=torch.bool, device=self.device
        )
        self.claims = torch.zeros((self.n, 4), device=self.device, dtype=torch.bool)
        self.hold = torch.zeros(self.n, device=self.device, dtype=torch.long)
        self.test = torch.zeros_like(self.hold)
        self.last = self.evaluate()[0]

    def observe(self):
        return dict(self.views, power=self.power, events=self.claims)

    def reset(self):
        self.cuda.wait_stream(torch.cuda.current_stream(self.device))
        with wp.ScopedStream(self.stream):
            self.station.reset()
        torch.cuda.current_stream(self.device).wait_stream(self.cuda)
        self.frame = 0
        for f in (self.claims, self.hold, self.test):
            f.zero_()
        self.last = self.evaluate()[0]
        return self.observe()

    def evaluate(self):
        o = self.views
        q, v, f, p = o["q"], o["v"], o["load"], o["peak"]
        normal = f[:, :10].reshape(self.n, 2, 5)
        held = (normal[:, :, 0] > 0.25) & (normal[:, :, 1:].amax(2) > 0.25)
        theta = q[:, 65]
        travel = self.params["travel"]
        seated = (theta >= travel - 0.045) & (
            q[:, 66] > (travel - 0.055) * LEAD / (2.0 * math.pi)
        )
        clearance = SEAT - q[:, 66]
        seated &= clearance.abs() < 0.000035
        rise = q[:, 60] - PLANE
        distance = (
            (q[:, 58] - float(SOCKET[0])).square()
            + (q[:, 59] - float(SOCKET[1])).square()
        ).sqrt()
        # Both matching blade/terminal contact pairs must conduct simultaneously.
        # Opening the supply, loosening the screw or unplugging cuts the circuit.
        connected = (
            (f[:, 10:12].amin(1) > 0.04) & (rise.abs() < 0.002) & (distance < 0.006)
        )
        lit = connected & seated & self.power
        released = normal.amax((1, 2)) < 0.01
        self.claims[:, 0] |= held.all(1) & (v[:, 64] > 0.1) & (theta > 0.3)
        self.claims[:, 1] |= self.claims[:, 0] & seated & held[:, 0] & (rise > 0.026)
        self.test = (self.test + 1) * lit
        self.claims[:, 2] |= self.claims[:, 1] & (self.test >= 4)
        self.claims[:, 3] |= (
            self.claims[:, 2] & ~connected & (rise > LENGTH + 0.006) & held[:, 0]
        )
        legal = (
            (self.invalid == 0)
            & (p[:, 0] <= 1.001)
            & (p[:, 2] == 0.0)
            & (p[:, 3] <= 1.001)
            & (p[:, 5] == 0.0)
            & (p[:, 6] < 0.00005)
            & (p[:, 8] < 0.001)
            & (p[:, 10] < 0.00075)
            & (p[:, 11] < 0.0005)
            & (p[:, 12] < 1.0)
        )
        still = (
            (v[:, 58:61].abs().amax(1) < 0.005)
            & (v[:, 61:65].abs().amax(1) < 0.06)
            & (q[:, 62:64].norm(dim=1) < 0.015)
        )
        ready = self.claims[:, 3] & lit & released & still & legal
        progress = (theta / travel).clamp(0.0, 1.0)
        score = (
            0.06 * held.float().sum(1)
            + 0.35 * progress
            + 0.1 * self.claims[:, 1]
            + 0.13 * seated * (1.0 - distance / 0.16).clamp(0.0, 1.0)
            + 0.1 * self.claims[:, 2]
            + 0.1 * self.claims[:, 3]
            + 0.12 * lit
            + 0.08 * ready
            - 0.25 * ~legal
        )
        return (
            score,
            ready,
            {
                "held": held,
                "seated": seated,
                "lit": lit,
                "connected": connected,
                "released": released,
                "legal": legal,
                "still": still,
                "angle": theta,
                "clearance": clearance,
                "detent_z": f[:, 13],
                "hand_z": f[:, 14],
                "flex": q[:, 69:73],
                "relief": o["relief"],
                "feed": q[:, 66],
                "lift": rise,
                "error": distance,
                "events": self.claims,
                "loads": f,
            },
        )

    @torch.no_grad()
    def step(self, action=None):
        if self.frame >= self.horizon:
            raise RuntimeError("Reset the whole batch before stepping again")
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
