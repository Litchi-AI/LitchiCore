"""Synchronous GPU environment for cutting and carrying on the same blade."""

from pathlib import Path

import torch
import warp as wp
import yaml

from litchisim.engine.backend.custom.stock_topology import SLOTS
from litchisim.engine.robot.panda_grasp import trim_targets

from .model import BED, BOWL, FLOOR, RIM, WALL
from .motion import FPS
from .station import Station


class Env:
    """One batch with normalized joint-speed commands and 25 Hz observations."""

    def __init__(
        self,
        num_envs=1,
        device="cuda:0",
        *,
        disable_cut=False,
        spread=False,
        seed=546,
        **params,
    ):
        self.device = torch.device(device)
        if self.device.type != "cuda" or self.device.index is None:
            raise ValueError("Choose an indexed CUDA device")
        wp.init()
        self.num_envs = num_envs
        self.cuda = torch.cuda.Stream(device=self.device)
        self.stream = wp.stream_from_torch(self.cuda)
        self.params = yaml.safe_load(
            Path(__file__).with_name("config.yaml").read_text()
        ) | dict(params, disable_cut=disable_cut, spread=spread, seed=seed)
        if any(
            self.params[key] <= 0 for key in ("young", "toughness", "pitch", "substeps")
        ):
            raise ValueError("Positive rate, spacing and material parameters required")
        if not isinstance(self.params["substeps"], int):
            raise TypeError("Integer substeps required")
        if not isinstance(num_envs, int) or num_envs < 1:
            raise ValueError("Expected a positive number of worlds")
        if (
            abs(self.params["seconds"] * FPS - round(self.params["seconds"] * FPS))
            > 1.0e-6
        ):
            raise ValueError("Use an integer number of frames at 25 Hz")
        with wp.ScopedStream(self.stream):
            self.station = s = Station(num_envs=num_envs, **self.params)
            g = s.g

        torch.cuda.current_stream(self.device).wait_stream(self.cuda)
        self.ticks = round(1.0 / s.dt / FPS)
        self.horizon = len(s.targets) // self.ticks
        self.frame = 0
        self.mode = wp.to_torch(s.enabled)
        self.action_space = wp.to_torch(s.override)
        self.trim = wp.to_torch(s.hand.trim)
        self.grip = wp.to_torch(s.hand.grip)
        self.hand_load = wp.to_torch(s.hand.load)
        self.collision = wp.to_torch(s.hand.bad)
        self.views = {
            "q": wp.to_torch(s.arm.data.qpos),
            "v": wp.to_torch(s.arm.data.qvel),
            "u": wp.to_torch(s.arm.data.ctrl),
            "act": wp.to_torch(s.action),
            "p": wp.to_torch(s.arm.data.site_xpos),
            "tool": wp.to_torch(s.prev).view(num_envs, 2, 7),
            "probe": wp.to_torch(g.v.probe),
            "counts": wp.to_torch(g.v.counts).view(num_envs, 2, 3),
            "work": wp.to_torch(g.v.work).view(num_envs, 2, 3),
            "phi": wp.to_torch(g.v.phi).view(num_envs, 2, *g.geo.dims),
            "owner": wp.to_torch(g.v.owner).view(num_envs, 2, *g.geo.dims),
            "mass": wp.to_torch(g.b.mass).view(num_envs, 2, SLOTS),
        }
        for name in ("pos", "rot", "vel", "spin", "strain", "center"):
            self.views[name] = wp.to_torch(getattr(g.b, name)).view(
                num_envs, 2, SLOTS, -1
            )
        self.views.update(
            film=wp.to_torch(s.film),
            hand_load=self.hand_load,
            grip=self.grip,
            collision=self.collision,
        )
        self.wrench = wp.to_torch(s.arm.data.xfrc_applied)
        self.peak = wp.to_torch(s.peak)
        self.diag = wp.to_torch(s.diag)
        self.flags = wp.to_torch(g.v.flags).view(num_envs, 2, 2)
        self.stop = wp.to_torch(s.stop)
        self.invalid = wp.to_torch(s.arm.invalid)
        self.links = torch.as_tensor(
            [s.knife, *s.ids], dtype=torch.long, device=self.device
        )
        self.target = torch.tensor(BOWL, dtype=torch.float32, device=self.device)
        self.initial_mass = self.views["mass"].sum((1, 2))
        self.carried = torch.zeros(num_envs, dtype=torch.bool, device=self.device)
        self.views.update(
            # Keep the batch contact count and capacity diagnostics out of
            # per-lane policy observations.
            peak=self.peak[:, :3],
            diagnostic=self.diag,
            stop=self.stop,
            invalid=self.invalid,
            fingers=wp.to_torch(s.pose).view(num_envs, len(s.ids), 7),
        )
        self.stable = torch.zeros(num_envs, dtype=torch.long, device=self.device)
        self.last = self.potential(self.observe())[0]

    def observe(self):
        """CUDA views, live until the next action. Owner IDs index the flattened batch."""
        return dict(self.views, w=self.wrench.index_select(1, self.links))

    def reset(self):
        self.cuda.wait_stream(torch.cuda.current_stream(self.device))
        with wp.ScopedStream(self.stream):
            self.station.reset()
        torch.cuda.current_stream(self.device).wait_stream(self.cuda)
        self.frame = 0
        self.stable.zero_()
        self.carried.zero_()
        obs = self.observe()
        self.last = self.potential(obs)[0]
        return obs

    def potential(self, obs):
        pos, mass = obs["pos"], obs["mass"]
        live = mass > 0.0
        pieces = obs["counts"][:, :, 1]
        usable = (mass >= 0.005).sum(2)
        separated = ((pieces == 8) & (usable == 8)).all(1)
        progress = (1.0 - (usable - 8).abs() / 3.0).mean(1)
        z = pos[..., 2]
        rpm = torch.linalg.vector_norm(obs["spin"], dim=-1)
        speed = torch.linalg.vector_norm(obs["vel"], dim=-1)
        settled = (((speed < 0.025) & (rpm < 1.0)) | ~live).all((1, 2))
        dist = torch.linalg.vector_norm(pos[..., :2] - self.target, dim=-1)
        inside = (
            (z < FLOOR + WALL - 0.006)
            & (z > FLOOR)
            & (dist < BED + (RIM - BED) * (z - FLOOR) / WALL)
        )
        received = (mass * inside).sum((1, 2)) / self.initial_mass
        captured = (inside | ~live).all((1, 2))
        retained = mass.sum((1, 2)) / self.initial_mass
        edge = obs["tool"][:, 0, :3]
        elevated = ((z > 0.047) | ~live).all((1, 2))
        near = torch.linalg.vector_norm(pos - edge[:, None, None, :], dim=-1)
        on_blade = ((near < 0.13) | ~live).all((1, 2)) & (obs["probe"][:, 1, 2] < -0.35)
        legal = (
            (self.peak[:, 0] <= 1.001)
            & (self.peak[:, 2] <= 0.0)
            & (self.flags[:, :, 1] == 0).all(1)
            & (self.diag[:, 7] == 0.0)
            & (self.invalid == 0)
            & (self.stop == 0)
            & (self.collision == 0)
            & torch.isfinite(pos).all((1, 2, 3))
            & (self.hand_load[:, 0] > 1.0)
            & (retained > 0.99)
        )
        self.carried |= legal & separated & elevated & on_blade & (edge[:, 0] < -0.12)
        clear = edge[:, 2] > 0.080
        ready = separated & self.carried & clear & legal & captured & settled
        load = torch.linalg.vector_norm(
            obs["probe"][:, 0, :3] + obs["probe"][:, 1, :3], dim=1
        )
        score = (
            progress
            + 0.6 * self.carried.float()
            + received
            + 0.1 * (-24.0 * near.masked_fill(~live, 1.0).amin((1, 2))).exp()
            - 0.02 * (load - 8.0).clamp_min(0.0)
            - 0.6 * (~legal).float()
        )
        info = {
            "pieces": pieces,
            "usable": usable,
            "legal": legal,
            "received": received,
            "carried": self.carried.clone(),
            "settled": settled,
            "retracted": clear,
            "load": load,
            "stopped": self.stop != 0,
            "retained": retained,
            "work": obs["work"],
            "inside": (inside & live).sum((1, 2)),
            "max_speed": (speed * live).amax((1, 2)),
            "max_spin": (rpm * live).amax((1, 2)),
        }
        return score, ready, info

    @torch.no_grad()
    def step(self, action=None, *, grip=None, fingers=None):
        if self.frame >= self.horizon:
            raise RuntimeError("Call reset() before starting another episode")
        trim_targets(self.trim, fingers)
        if grip is not None:
            if (
                grip.shape != self.grip.shape
                or grip.device != self.device
                or grip.dtype != torch.float32
            ):
                raise ValueError(
                    "Use a CUDA float32 (worlds, 2) closure tensor with articulated hands"
                )
            self.grip.copy_(grip.clamp(0.0, 1.0))
        else:
            self.grip.fill_(1.0)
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
