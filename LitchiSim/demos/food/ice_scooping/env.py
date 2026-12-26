"""GPU action and observation API for the ice counter."""

import math
from pathlib import Path

import numpy as np
import torch
import warp as wp
import yaml

from .drive import Station
from .model import COUNT, CUP, FPS, LENGTH, RIM, SCOOP, TRAY, WALL, N


def local(p, pose):
    r = p - pose[:, None, :3]
    xyz = -pose[:, None, 4:].expand_as(r)
    cross = 2.0 * torch.linalg.cross(xyz, r)
    return r + pose[:, None, 3:4] * cross + torch.linalg.cross(xyz, cross)


def vary(q, seed):
    """Randomize all but the first world once at initialization, before reset."""
    rng = np.random.default_rng(seed)
    b = q[:, N:].reshape(len(q), -1, 7)
    n = len(q) - 1
    b[1:, 3:, :2] += rng.uniform(-0.0018, 0.0018, (n, COUNT, 2))
    # Perturb the individual yaw angles of the loose cubes in the reference bin.
    ang = 2 * np.arctan2(b[1:, 3:, 6], b[1:, 3:, 3]) + rng.uniform(
        -0.085, 0.085, (n, COUNT)
    )
    b[1:, 3:, 3] = np.cos(ang * 0.5)
    b[1:, 3:, 6] = np.sin(ang * 0.5)
    b[1:, 1:3, :2] += rng.uniform(-0.00075, 0.00075, (n, 2, 2))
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
        level=False,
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
        if not math.isfinite(self.params["friction"]) or self.params["friction"] <= 0:
            raise ValueError("Ice friction must be positive and finite")
        for key, low, high in (
            ("ice_c", -40, 0),
            ("room_c", 0, 40),
            ("handle_um", 0, 100),
        ):
            if not low <= self.params[key] <= high:
                raise ValueError(f"{key} must be within [{low}, {high}]")
        rest = self.params["rest_s"]
        if (
            type(rest) is not int
            or not 0 <= rest <= 300
            or type(self.params["lubricate"]) is not bool
        ):
            raise ValueError(
                "Expected 0..300 whole idle seconds and a boolean lubrication flag"
            )
        if sum([ungrasp, release, level]) > 1:
            raise ValueError("Select one diagnostic")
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
                self.n, **self.params, grasp=not ungrasp, release=release, tip=not level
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
                "thermal": s.wet.f.thermal,
                "water": s.wet.f.water,
                "film_um": s.wet.f.depth,
                "mu": s.wet.f.mu,
            }.items()
        }
        self.invalid = wp.to_torch(s.rigid.invalid)
        self.home = torch.tensor(
            np.stack((TRAY, CUP, SCOOP)), device=self.device, dtype=torch.float32
        )
        self.flags = torch.zeros((self.n, 3), dtype=torch.bool, device=self.device)
        self.carried = torch.zeros(
            (self.n, COUNT), dtype=torch.bool, device=self.device
        )
        self.poured = torch.zeros_like(self.carried)
        self.hold = torch.zeros(self.n, dtype=torch.long, device=self.device)
        self.prev = torch.zeros(
            (self.n, COUNT, 3), dtype=torch.float32, device=self.device
        )
        self.last = self.evaluate()[0]

    def observe(self):
        return dict(
            self.views, events=self.flags, carried=self.carried, poured=self.poured
        )

    def reset(self):
        self.cuda.wait_stream(torch.cuda.current_stream(self.device))
        with wp.ScopedStream(self.stream):
            self.station.reset()
        torch.cuda.current_stream(self.device).wait_stream(self.cuda)
        self.frame = 0
        for f in (self.flags, self.hold, self.carried, self.poured, self.prev):
            f.zero_()
        self.last = self.evaluate()[0]
        return self.observe()

    def evaluate(self):
        o = self.views
        q = o["q"][:, N:].reshape(self.n, -1, 7)
        v = o["v"][:, N:].reshape(self.n, -1, 6)
        f, p = o["load"], o["peak"]
        normal = f[:, :15].reshape(self.n, 3, 5)
        held = (normal[:, :, 0] > 0.2) & (normal[:, :, 1:].amax(2) > 0.2)
        # Signed sine of pitch, independent of quaternion sign.
        pitch = 2 * (q[:, :3, 3] * q[:, :3, 5] - q[:, :3, 6] * q[:, :3, 4])
        tray, cup, scoop = q[:, :3].unbind(1)
        xyz = q[:, 3:, :3]
        t, c, b = [local(xyz, x) for x in (tray, cup, scoop)]
        in_tray = (
            (t[:, :, 0].abs() < WALL)
            & (t[:, :, 1].abs() < 0.100)
            & (t[:, :, 2] > 0.006)
            & (t[:, :, 2] < 0.054)
        )
        in_cup = (
            (c[:, :, :2].norm(dim=2) < RIM)
            & (c[:, :, 2] > 0.012)
            & (c[:, :, 2] < 0.108)
        )
        in_pan = (
            (b[:, :, 0] > 0.0)
            & (b[:, :, 0] < LENGTH)
            & (b[:, :, 1].abs() < 0.030)
            & (b[:, :, 2] > 0.002)
            & (b[:, :, 2] < 0.044)
        )
        self.flags[:, 0] |= held[:, 0] & (tray[:, 2] > 0.007) & (pitch[:, 0] > 0.05)
        loaded = held[:, 2] & (scoop[:, 2] > 0.115)
        self.carried |= in_pan & loaded[:, None] & (f[:, 24:] > 0.008)
        self.flags[:, 1] |= self.carried.sum(1) >= 4
        self.flags[:, 2] |= held[:, 1] & (cup[:, 2] > 0.070)
        # Interpolate the descending crossing of each centre through the moving rim.
        u = (
            (self.prev[:, :, 2] - 0.108)
            / (self.prev[:, :, 2] - c[:, :, 2]).clamp_min(1.0e-7)
        ).clamp(0.0, 1.0)
        at_rim = torch.lerp(self.prev[:, :, :2], c[:, :, :2], u[:, :, None])
        crossing = (
            (self.prev[:, :, 2] >= 0.108)
            & (c[:, :, 2] < 0.108)
            & (at_rim.norm(dim=2) < RIM)
        )
        pouring = held[:, 1] & held[:, 2] & (cup[:, 2] > 0.060) & (pitch[:, 2] < -0.040)
        self.poured |= self.carried & crossing & pouring[:, None]
        self.prev.copy_(c)
        good = (in_cup & self.poured).sum(1)
        released = normal.amax((1, 2)) < 0.08
        error = (q[:, :3, :3] - self.home).norm(dim=2)
        upright = q[:, :3, 4:6].norm(dim=2).amax(1) < 0.04
        placed = (
            (error.amax(1) < 0.026)
            & (q[:, :3, 2].abs().amax(1) < 0.001)
            & upright
            & (f[:, 22:24].amin(1) > 0.2)
        )
        still = (v[:, :, :3].abs().amax((1, 2)) < 0.012) & (
            v[:, :, 3:].abs().amax((1, 2)) < 0.65
        )
        legal = (
            (self.invalid == 0)
            & (p[:, 0] <= 1.0)
            & (p[:, 3] <= 1.0)
            & (p[:, 1] <= 1.00001)
            & (p[:, 4] <= 1.00001)
            & (p[:, 2] < 0.001)
            & (p[:, 5] < 0.001)
            & (p[:, 6] < 0.002)
            & (p[:, 8] < 0.004)
            & (p[:, 10] < 0.001)
            & (p[:, 11] < 0.0005)
            & (p[:, 12] < 1.0)
        )
        accounted = (in_tray | (in_cup & self.poured)).all(1)
        ready = (
            self.flags.all(1)
            & (good >= 4)
            & accounted
            & released
            & placed
            & still
            & legal
        )
        score = (
            0.05 * held.float().sum(1)
            + 0.1 * self.flags.float().sum(1)
            + 0.2 * (self.carried.sum(1) / 5.0).clamp_max(1.0)
            + 0.3 * (good / 5.0).clamp_max(1.0)
            + 0.2 * ready
            - 0.25 * ~legal
        )
        return (
            score,
            ready,
            {
                "held": held,
                "melt_kg": o["thermal"][:, :, 1].sum(1),
                "water_kg": o["water"].sum(1),
                "ice_mu": o["mu"][:, :COUNT].mean(1),
                "events": self.flags,
                "carried": self.carried,
                "poured": self.poured,
                "tray": in_tray.sum(1),
                "pan": in_pan.sum(1),
                "cup": in_cup.sum(1),
                "transferred": good,
                "accounted": accounted,
                "lift": q[:, :3, 2],
                "pitch": pitch,
                "load": f,
                "error": error,
                "legal": legal,
                "placed": placed,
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
