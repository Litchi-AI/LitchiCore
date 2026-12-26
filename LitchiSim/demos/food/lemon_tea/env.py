"""Batched GPU environment. Observations alias device state until the next step."""

from pathlib import Path

import torch
import warp as wp
import yaml

from litchisim.engine.backend.custom.stock_topology import SLOTS

from .motion import (
    FPS,
    GLASS,
    HEIGHT,
    HZ,
    PAPER,
    PAPER_BASE,
    PAPER_HEIGHT,
    PAPER_RADIUS,
    RADIUS,
)
from .station import Station


class Env:
    def __init__(self, num_envs=1, device="cuda:0", **params):
        self.params = (
            yaml.safe_load(Path(__file__).with_name("config.yaml").read_text()) | params
        )
        self.device = torch.device(device)
        if self.device.type != "cuda" or self.device.index is None:
            raise ValueError("Choose an indexed CUDA device")
        if not isinstance(num_envs, int) or num_envs < 1:
            raise ValueError("Choose a positive integer batch size")
        wp.init()
        self.num_envs = n = num_envs
        self.cuda = torch.cuda.Stream(device=self.device)
        self.stream = wp.stream_from_torch(self.cuda)
        self.cuda.wait_stream(torch.cuda.current_stream(self.device))
        with wp.ScopedStream(self.stream):
            self.station = s = Station(n, **self.params)
        torch.cuda.current_stream(self.device).wait_stream(self.cuda)
        self.frame = 0
        self.ticks = HZ // FPS
        self.horizon = s.steps // self.ticks
        g = s.g
        fluid = s.liquid
        t = wp.to_torch
        self.action_space = t(s.user)
        self.manual = t(s.manual)
        self.home = torch.tensor(GLASS, device=self.device, dtype=torch.float32)
        self.paper = torch.tensor(PAPER, device=self.device, dtype=torch.float32)
        self.views = dict(
            q=t(s.cmd),
            palm=t(s.palms).view(n, 2, 7),
            tool=t(s.pose).view(n, 3, 7),
            twist=t(s.vel).view(n, 3, 6),
            held=t(s.held).view(n, 3),
            wrist=t(s.wrist).view(n, 3, 6),
            contact=t(s.load).view(n, 3, 6),
            probe=t(g.v.probe),
            counts=t(g.v.counts).view(n, 2, 3),
            work=t(g.v.work).view(n, 2, 3),
            mass=t(g.b.mass).view(n, 2, SLOTS),
            sample=t(fluid.sample),
            liquid=t(fluid.state),
            diag=t(s.diag),
        )
        for field in ("pos", "vel", "rot", "spin", "strain", "center"):
            self.views[field] = t(getattr(g.b, field)).view(n, 2, SLOTS, -1)
        self.film = dict(
            tick=t(fluid.tick),
            phi=t(g.v.phi).view(n, 2, *g.geo.dims),
            owner=t(g.v.owner).view(n, 2, *g.geo.dims),
        )
        for name in ("fill", "pour"):
            jet = getattr(fluid, name)
            self.film[name + "_position"] = t(jet.position)
            self.film[name + "_amount"] = t(jet.amount)
        self.initial_mass = self.views["mass"][:, 0].sum(1).clone()
        self.potential = torch.zeros_like(self.initial_mass)
        self.stages = torch.zeros((n, 6), device=self.device, dtype=torch.bool)
        self.presses = torch.zeros_like(self.manual)
        self.pressing = torch.zeros_like(self.manual, dtype=torch.bool)

    def reset(self):
        self.cuda.wait_stream(torch.cuda.current_stream(self.device))
        with wp.ScopedStream(self.stream):
            self.station.reset()
        torch.cuda.current_stream(self.device).wait_stream(self.cuda)
        self.frame = 0
        for a in (self.stages, self.presses, self.pressing, self.potential):
            a.zero_()
        return self.views

    def evaluate(self):
        obs = self.views
        glass = obs["tool"][:, 1]
        a = glass[:, 3:6]
        u = torch.stack(
            (
                2.0 * (a[:, 0] * a[:, 2] + a[:, 1] * glass[:, 6]),
                2.0 * (a[:, 1] * a[:, 2] - a[:, 0] * glass[:, 6]),
                1.0 - 2.0 * a[:, :2].square().sum(1),
            ),
            dim=1,
        )
        d = obs["pos"][:, 0] - glass[:, None, :3]
        height = (d * u[:, None]).sum(2)
        mass = obs["mass"][:, 0]
        in_cup = (
            (height > 0.0)
            & (height < HEIGHT)
            & ((d.square().sum(2) - height.square()) < RADIUS**2)
            & (mass > 0.0)
        )
        fraction = (
            (mass * in_cup).sum(1) + obs["liquid"][:, 8] * 1000.0
        ) / self.initial_mass
        p = obs["pos"][:, 0] - self.paper
        z = p[:, :, 2]
        wall_r = PAPER_BASE + z * ((PAPER_RADIUS - PAPER_BASE) / PAPER_HEIGHT)
        in_paper = (
            (mass > 0.0)
            & (z > 0.0)
            & (z < PAPER_HEIGHT)
            & (p[:, :, :2].square().sum(2) < wall_r.square())
        )
        pieces = (mass > 0.0).sum(1)
        pressure = obs["sample"][:, 13]
        self.presses += (~self.pressing) & (pressure > 2.0)
        self.pressing = (self.pressing & (pressure > 0.35)) | (pressure > 2.0)
        drink = obs["liquid"] * 1.0e6
        returned = (
            ((glass[:, :3] - self.home).square().sum(1) < 0.012**2)
            & (u[:, 2] > 0.98)
            & (obs["held"][:, 1] == 0)
        )
        tests = torch.stack(
            [
                (pieces >= 4) & (obs["work"][:, 0, 0] > 0.0),
                fraction > 0.94,
                (self.presses >= 3) & (drink[:, 8] > 1.0),
                (drink[:, 9] > 175.0) & (drink[:, 5] > 150.0),
                (drink[:, 6] > 175.0) & (drink[:, 13] > 0.7) & (drink[:, 7] < 8.0),
                returned,
            ],
            dim=1,
        )
        self.stages[:, 0] |= tests[:, 0]
        self.stages[:, 1:] |= tests[:, 1:] & self.stages[:, :-1]
        ok = self.stages[:, -1] & (obs["diag"][:, 7] == 0)
        potential = (
            self.stages.float().sum(1)
            + torch.where(self.stages[:, 1], 1.0, fraction) * 0.45
            + drink[:, 6] * 0.001
            - drink[:, 7] * 0.004
        )
        reward = potential - self.potential
        self.potential = potential
        info = dict(
            success=ok,
            pieces=pieces,
            inside=in_cup.sum(1),
            in_paper=in_paper.sum(1),
            outside=((mass > 0.0) & ~(in_cup | in_paper)).sum(1),
            fraction=fraction,
            presses=self.presses,
            stages=self.stages,
        )
        return reward, ok, info

    def advance(self, ticks):
        self.cuda.wait_stream(torch.cuda.current_stream(self.device))
        with wp.ScopedStream(self.stream):
            self.station.step(ticks)
        torch.cuda.current_stream(self.device).wait_stream(self.cuda)

    def step(self, action=None, film=None):
        """Advance one control period. ``film`` samples its own ticks on the way."""
        if self.frame >= self.horizon:
            raise RuntimeError("Reset the completed episode before stepping again")
        if action is not None:
            if (
                action.shape != self.action_space.shape
                or action.device != self.device
                or action.dtype != torch.float32
            ):
                raise ValueError(
                    "Expected float32 [worlds,16] actions on the simulation GPU"
                )
            self.action_space.copy_(action)
        self.manual.fill_(int(action is not None))
        tick = self.frame * self.ticks
        end = tick + self.ticks
        stops = film.ticks[(film.ticks > tick) & (film.ticks <= end)].tolist() if film else []
        for stop in stops:
            self.advance(stop - tick)
            film.expose(self.views | self.film)
            tick = stop
        if tick < end:
            self.advance(end - tick)
        self.frame += 1
        reward, done, info = self.evaluate()
        return (
            self.views,
            reward,
            done,
            torch.full_like(done, self.frame == self.horizon) & ~done,
            info,
        )
