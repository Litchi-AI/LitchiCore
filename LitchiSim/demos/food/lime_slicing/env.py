"""Synchronous GPU environment for a two-arm citrus slicing task."""

from pathlib import Path

import torch
import warp as wp
import yaml

from litchisim.engine.backend.custom.stock_topology import SLOTS
from litchisim.engine.robot.panda_grasp import trim_targets

from .arms import BOARD, FPS
from .drive import Station


class Env:
    """One batch with normalized joint-speed commands and 25 Hz observations."""

    station_type = Station
    config = Path(__file__).with_name("config.yaml")

    def __init__(self, num_envs=1, device="cuda:0", *, disable_cut=False, **params):
        self.device = torch.device(device)
        if self.device.type != "cuda" or self.device.index is None:
            raise ValueError("Choose an indexed CUDA device")
        wp.init()
        self.num_envs = num_envs
        self.cuda = torch.cuda.Stream(device=self.device)
        self.stream = wp.stream_from_torch(self.cuda)
        self.params = yaml.safe_load(self.config.read_text()) | params
        if any(self.params[key] <= 0 for key in ("young", "toughness", "hz", "pitch")):
            raise ValueError("Positive rate, spacing and material parameters required")
        if any(
            key in self.params and not isinstance(self.params[key], int)
            for key in ("hz", "substeps")
        ):
            raise ValueError("Integer servo rate and substeps required")
        if self.params["hz"] % FPS:
            raise ValueError("Servo Hz must be divisible by 25")
        with wp.ScopedStream(self.stream):
            self.station = s = self.station_type(num_envs=num_envs, **self.params)
            g = s.g
            if disable_cut:
                g.v.mask.zero_()
        torch.cuda.current_stream(self.device).wait_stream(self.cuda)
        self.ticks = round(1.0 / s.dt / FPS)
        self.horizon = len(s.targets) // self.ticks
        self.frame = 0
        self.mode = wp.to_torch(s.enabled)
        self.action_space = wp.to_torch(s.override)
        self.trim = wp.to_torch(s.hand.trim) if s.hand else None
        self.grip = wp.to_torch(s.hand.grip) if s.hand else None
        self.hand_load = wp.to_torch(s.hand.load) if s.hand else None
        self.collision = wp.to_torch(s.hand.bad) if s.hand else None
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
        if self.grip is not None:
            self.views.update(
                hand_load=self.hand_load, grip=self.grip, collision=self.collision
            )
        self.wrench = wp.to_torch(s.arm.data.xfrc_applied)
        self.peak = wp.to_torch(s.peak)
        self.diag = wp.to_torch(s.diag)
        self.flags = wp.to_torch(g.v.flags).view(num_envs, 2, 2)
        self.stop = wp.to_torch(s.stop)
        self.invalid = wp.to_torch(s.arm.invalid)
        self.links = torch.as_tensor(s.ids, dtype=torch.long, device=self.device)
        self._task_views()
        self.stable = torch.zeros(num_envs, dtype=torch.long, device=self.device)
        self.last = self.potential(self.observe())[0]

    def _task_views(self):
        self.goal = torch.tensor([5, 7], dtype=torch.long, device=self.device)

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
        obs = self.observe()
        self.last = self.potential(obs)[0]
        return obs

    def potential(self, obs):
        pos, mass = obs["pos"], obs["mass"]
        live = mass > 0.0
        pieces = obs["counts"][:, :, 1]
        usable = (mass >= 0.003).sum(2)
        # Do not award repeated kerf erosion, shavings or unconnected specks.
        all_on_board = (
            (
                (pos[..., 0].abs() < BOARD[0])
                & (pos[..., 1].abs() < BOARD[1])
                & (pos[..., 2] > 0.0001)
            )
            | ~live
        ).all((1, 2))
        delta = pos - obs["p"][:, 0, None, None, :]
        distance = torch.linalg.vector_norm(delta, dim=-1).masked_fill(~live, 1.0)
        approach = (-30.0 * distance.amin((1, 2))).exp()
        separated = (usable == self.goal) & (pieces == self.goal)
        progress = (1.0 - (usable - self.goal).abs() / (self.goal - 1)).mean(1)
        away = torch.linalg.vector_norm(obs["vel"], dim=-1)
        spin = torch.linalg.vector_norm(obs["spin"], dim=-1)
        settled = ((away < 0.025) & (spin < 1.0) | ~live).all((1, 2))
        legal = (
            (self.peak[:, 0] <= 1.001)
            & (self.peak[:, 2] <= 0.0)
            & (self.flags[:, :, 1] == 0).all(1)
            & (self.diag[:, 7] == 0.0)
            & (self.invalid == 0)
            & (self.stop == 0)
            & torch.isfinite(pos).all((1, 2, 3))
        )
        if self.grip is not None:
            legal &= self.collision == 0
            legal &= (self.hand_load[:, :2] > 1.0).all(1)
        clear = (obs["p"][:, 0, 2] > 0.069) & (obs["p"][:, 1, 2] > 0.104)
        ready = separated.all(1) & clear & legal & all_on_board & settled
        forces = torch.linalg.vector_norm(obs["w"][:, :, :3], dim=2)
        score = (
            progress
            + 0.05 * approach
            - 0.01 * (forces[:, 0] - 12.0).clamp_min(0.0)
            - 0.5 * (~legal).float()
        )
        info = {
            "pieces": pieces,
            "usable": usable,
            "first": separated[:, 0],
            "second": separated[:, 1],
            "legal": legal,
            "on_board": all_on_board,
            "settled": settled,
            "retracted": clear,
            "load": forces,
            "stopped": self.stop != 0,
            "eroded": obs["counts"][:, :, 0],
            "crumbs": obs["counts"][:, :, 2],
            "work": obs["work"],
        }
        return score, ready, info

    @torch.no_grad()
    def step(self, action=None, *, grip=None, fingers=None):
        if self.frame >= self.horizon:
            raise RuntimeError("Call reset() before starting another episode")
        trim_targets(self.trim, fingers)
        if grip is not None:
            if (
                self.grip is None
                or grip.shape != self.grip.shape
                or grip.device != self.device
                or grip.dtype != torch.float32
            ):
                raise ValueError(
                    "Use a CUDA float32 (worlds, 2) closure tensor with articulated hands"
                )
            self.grip.copy_(grip.clamp(0.0, 1.0))
        elif self.grip is not None:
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
